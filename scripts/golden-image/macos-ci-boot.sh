#!/usr/bin/env bash
# Ephemeral macOS 26 CI runner boot agent (invoked by com.homeops.macos-ci-runner LaunchDaemon).
# Discovers the read-only CISEED FAT volume, runs either selftest.sh or GitHub Actions
# runner (--jitconfig as non-root `runner`), streams progress to serial console, and
# always powers off the VM cleanly via `/sbin/shutdown -h now`.
set -uo pipefail

LOG_FILE="/var/log/macos-ci-runner.log"
MOUNT_POINT="/tmp/ciseed"
RUNNER_DIR="/Users/runner/actions-runner"
RUNNER_USER="runner"
MAINTENANCE_MARKER="/etc/macos-ci-maintenance"

touch "$LOG_FILE" 2>/dev/null || true
chmod 0644 "$LOG_FILE" 2>/dev/null || true

# Detect serial console device exposed by vmapple PL011 UART (via /dev/console with serial=3)
# or Virtualization.framework virtio-console (/dev/cu.virtio).
SERIAL_DEV=""
detect_serial_dev() {
    local cand
    for cand in /dev/cu.virtio /dev/cu.debug-console /dev/tty.serial* /dev/cu.serial* /dev/console; do
        if [[ -c "$cand" ]]; then
            if ( : > "$cand" ) 2>/dev/null; then
                SERIAL_DEV="$cand"
                return 0
            fi
        fi
    done
    SERIAL_DEV=""
}

detect_serial_dev

emit_line() {
    local line="$1"
    printf '%s\n' "$line" >> "$LOG_FILE" 2>/dev/null || true
    if [[ -n "$SERIAL_DEV" && -c "$SERIAL_DEV" ]]; then
        printf '%s\r\n' "$line" > "$SERIAL_DEV" 2>/dev/null || true
    fi
    # On QEMU vmapple with serial=3, /dev/console always routes to the PL011 UART.
    if [[ "$SERIAL_DEV" != "/dev/console" && -c /dev/console ]]; then
        printf '%s\r\n' "$line" > /dev/console 2>/dev/null || true
    fi
}

log() {
    local ts
    ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    emit_line "[macos-ci][$ts] $*"
}

stream_output() {
    while IFS= read -r line || [[ -n "$line" ]]; do
        emit_line "$line"
    done
}

# Allow host-side maintenance boots when explicitly armed.
if [[ -f "$MAINTENANCE_MARKER" ]]; then
    log "Maintenance marker $MAINTENANCE_MARKER present; skipping ephemeral CI runner."
    exit 0
fi

SHUTDOWN_ARMED=1
EXIT_RC=0
DID_MOUNT_LOCAL=0

# shellcheck disable=SC2329 # invoked indirectly via EXIT trap
cleanup() {
    local rc=$?
    if [[ "$EXIT_RC" -eq 0 && "$rc" -ne 0 ]]; then
        EXIT_RC=$rc
    fi
    if [[ "$DID_MOUNT_LOCAL" -eq 1 ]]; then
        /sbin/umount "$MOUNT_POINT" 2>/dev/null || true
    fi
    log "Lifecycle complete (exit_code=${EXIT_RC}); syncing disks and shutting down."
    /bin/sync
    sleep 1
    if [[ "$SHUTDOWN_ARMED" -eq 1 ]]; then
        /sbin/shutdown -h now || /sbin/halt -q
    fi
}
trap cleanup EXIT

log "Boot agent started (serial_dev=${SERIAL_DEV:-none}, host=$(hostname), macOS=$(sw_vers -productVersion 2>/dev/null || echo unknown)/$(sw_vers -buildVersion 2>/dev/null || echo unknown))"

find_and_mount_ciseed() {
    local attempt dev fstype volname
    for attempt in $(seq 1 45); do
        if [[ -d /Volumes/CISEED && ( -f /Volumes/CISEED/jitconfig || -f /Volumes/CISEED/selftest.sh ) ]]; then
            SEED_DIR="/Volumes/CISEED"
            log "Found auto-mounted CISEED at $SEED_DIR (attempt $attempt)"
            return 0
        fi

        # Scan all disk partitions and whole disks for MS-DOS/FAT volume named CISEED.
        for dev in /dev/disk[1-9]s[1-9] /dev/disk[1-9]; do
            [[ -b "$dev" ]] || continue
            volname=$(/usr/sbin/diskutil info "$dev" 2>/dev/null | awk -F': *' '/Volume Name:/{print $2; exit}')
            if [[ "$volname" == "CISEED" ]]; then
                local existing_mp
                existing_mp=$(/usr/sbin/diskutil info "$dev" 2>/dev/null | awk -F': *' '/Mount Point:/{print $2; exit}')
                if [[ -n "$existing_mp" && -d "$existing_mp" ]]; then
                    SEED_DIR="$existing_mp"
                    log "Located CISEED on $dev already mounted at $SEED_DIR"
                    return 0
                fi
                if /usr/sbin/diskutil mount readOnly "$dev" >/dev/null 2>&1; then
                    existing_mp=$(/usr/sbin/diskutil info "$dev" 2>/dev/null | awk -F': *' '/Mount Point:/{print $2; exit}')
                    if [[ -n "$existing_mp" && -d "$existing_mp" ]]; then
                        SEED_DIR="$existing_mp"
                        log "Mounted CISEED via diskutil from $dev at $SEED_DIR (attempt $attempt)"
                        return 0
                    fi
                fi
                mkdir -p "$MOUNT_POINT"
                if /sbin/mount -t msdos -o rdonly "$dev" "$MOUNT_POINT" 2>/dev/null; then
                    DID_MOUNT_LOCAL=1
                    SEED_DIR="$MOUNT_POINT"
                    log "Mounted CISEED from $dev at $SEED_DIR (attempt $attempt)"
                    return 0
                fi
            fi
        done

        # Fallback: try mounting any small non-root FAT device that contains jitconfig or selftest.sh.
        for dev in /dev/disk[1-9]s1 /dev/disk[1-9]; do
            [[ -b "$dev" ]] || continue
            fstype=$(/usr/sbin/diskutil info "$dev" 2>/dev/null | awk -F': *' '/Type \(Bundle\):/{print $2; exit}')
            if [[ "$fstype" == "msdos" || "$fstype" == "exfat" ]]; then
                mkdir -p "$MOUNT_POINT"
                if /sbin/mount -t msdos -o rdonly "$dev" "$MOUNT_POINT" 2>/dev/null; then
                    if [[ -f "$MOUNT_POINT/jitconfig" || -f "$MOUNT_POINT/selftest.sh" ]]; then
                        DID_MOUNT_LOCAL=1
                        SEED_DIR="$MOUNT_POINT"
                        log "Mounted CISEED fallback from $dev at $SEED_DIR (attempt $attempt)"
                        return 0
                    fi
                    /sbin/umount "$MOUNT_POINT" 2>/dev/null || true
                fi
            fi
        done

        if (( attempt % 10 == 0 )); then
            log "Waiting for CISEED volume (attempt $attempt/45)..."
        fi
        sleep 1
    done
    return 1
}

wait_for_network() {
    local max_wait="${1:-45}"
    local i ip gw
    for i in $(seq 1 "$max_wait"); do
        ip=$(/usr/sbin/ipconfig getifaddr en0 2>/dev/null || true)
        gw=$(/sbin/route -n get default 2>/dev/null | awk '/gateway:/{print $2; exit}' || true)
        if [[ -n "$ip" && -n "$gw" ]]; then
            log "Network ready: en0=$ip gateway=$gw (${i}s)"
            return 0
        fi
        if (( i == 1 || i % 10 == 0 )); then
            # Trigger DHCP renew on en0 in case interface came up late
            /usr/sbin/ipconfig set en0 DHCP 2>/dev/null || true
            log "Waiting for en0 DHCP/default route (${i}/${max_wait}s)..."
        fi
        sleep 1
    done
    log "WARN: Network not ready after ${max_wait}s (en0=$(/usr/sbin/ipconfig getifaddr en0 2>/dev/null || echo none))"
    return 1
}

guest_uptime_seconds() {
    local boot_sec now_sec up=""
    boot_sec=$(/usr/sbin/sysctl -n kern.boottime 2>/dev/null | awk -F'[=,]' '{gsub(/[^0-9]/, "", $2); print $2}')
    now_sec=$(/bin/date -u +%s 2>/dev/null || true)
    if [[ "$boot_sec" =~ ^[0-9]+$ && "$now_sec" =~ ^[0-9]+$ && "$now_sec" -ge "$boot_sec" ]]; then
        up=$((now_sec - boot_sec))
        if (( up > 86400 )); then
            up=0
        fi
    elif command -v python3 >/dev/null 2>&1; then
        up=$(python3 -c 'import time; print(int(time.clock_gettime(time.CLOCK_MONOTONIC)))' 2>/dev/null || true)
    fi
    if [[ ! "$up" =~ ^[0-9]+$ ]]; then
        up=0
    fi
    printf '%s\n' "$up"
}

parse_http_date_epoch() {
    local hdr="$1"
    local ep=""
    [[ -n "$hdr" ]] || return 1
    ep=$(LC_ALL=C /bin/date -u -j -f "%a, %d %b %Y %H:%M:%S GMT" "$hdr" "+%s" 2>/dev/null || true)
    if [[ ! "$ep" =~ ^[0-9]+$ ]] && command -v python3 >/dev/null 2>&1; then
        ep=$(python3 -c 'import email.utils, sys; print(int(email.utils.parsedate_to_datetime(sys.argv[1]).timestamp()))' "$hdr" 2>/dev/null || true)
    fi
    if [[ "$ep" =~ ^[0-9]+$ && "$ep" -gt 1700000000 ]]; then
        printf '%s\n' "$ep"
        return 0
    fi
    return 1
}

fetch_https_utc_epoch() {
    local hdr="" ep=""
    # Prefer uncached /rate_limit (HTTP 200, Cache-Control: no-cache, 0 rate-limit cost).
    hdr=$(/usr/bin/curl -fsS --max-time 5 -D - -o /dev/null https://api.github.com/rate_limit 2>/dev/null \
        | tr -d '\r' | awk 'tolower($1) == "date:" { sub(/^[^:]*:[[:space:]]*/, ""); print; exit }')
    if ep=$(parse_http_date_epoch "$hdr"); then
        printf '%s\n' "$ep"
        return 0
    fi
    # Fallback to HEAD https://api.github.com (without -f so even HTTP 403 rate-limit still yields a TLS-verified Date header).
    hdr=$(/usr/bin/curl -sSI --max-time 5 https://api.github.com 2>/dev/null \
        | tr -d '\r' | awk 'tolower($1) == "date:" { sub(/^[^:]*:[[:space:]]*/, ""); print; exit }')
    if ep=$(parse_http_date_epoch "$hdr"); then
        printf '%s\n' "$ep"
        return 0
    fi
    return 1
}

apply_utc_epoch() {
    local epoch="$1"
    local spec
    spec=$(LC_ALL=C /bin/date -u -r "$epoch" "+%m%d%H%M%Y.%S" 2>/dev/null || true)
    [[ -n "$spec" ]] || return 1
    /bin/date -u "$spec" >/dev/null 2>&1
}

sync_guest_clock() {
    local before_utc after_utc target_epoch="" clock_src="" host_epoch="" uptime_s=0
    before_utc=$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)

    if target_epoch=$(fetch_https_utc_epoch); then
        clock_src="https-github"
        if ! apply_utc_epoch "$target_epoch"; then
            log "WARN: failed applying UTC clock from ${clock_src} (epoch=${target_epoch})"
            return 1
        fi
    elif [[ -f "$SEED_DIR/host_utc_epoch" ]]; then
        host_epoch=$(tr -dc '0-9' < "$SEED_DIR/host_utc_epoch")
        if [[ "$host_epoch" =~ ^[0-9]+$ && "$host_epoch" -gt 1700000000 ]]; then
            uptime_s=$(guest_uptime_seconds)
            target_epoch=$((host_epoch + uptime_s))
            clock_src="ciseed-host-epoch"
            if apply_utc_epoch "$target_epoch"; then
                local refined_epoch=""
                if refined_epoch=$(fetch_https_utc_epoch); then
                    if apply_utc_epoch "$refined_epoch"; then
                        clock_src="https-github-after-ciseed"
                    fi
                fi
            else
                log "WARN: failed applying UTC clock from ${clock_src} (epoch=${target_epoch})"
                return 1
            fi
        fi
    fi

    if [[ -n "$clock_src" ]]; then
        after_utc=$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)
        log "Synced guest UTC clock: ${before_utc} -> ${after_utc} (source=${clock_src})"
        return 0
    fi
    log "WARN: unable to sync guest UTC clock (current=${before_utc})"
    return 1
}

SEED_DIR=""
if ! find_and_mount_ciseed; then
    log "ERROR: CISEED volume not found after 45s; dumping diskutil list:"
    /usr/sbin/diskutil list 2>&1 | stream_output
    EXIT_RC=2
    exit 2
fi

# shellcheck disable=SC2012 # human-readable diagnostic listing of FAT volume root
log "CISEED contents: $(ls -la "$SEED_DIR" 2>&1 | tr '\n' ' ')"

if [[ -f "$SEED_DIR/selftest.sh" ]]; then
    wait_for_network 30 || true
    log "Found selftest.sh on CISEED; executing..."
    cp "$SEED_DIR/selftest.sh" /tmp/selftest.sh
    chmod 0755 /tmp/selftest.sh
    /bin/bash /tmp/selftest.sh 2>&1 | stream_output
    rc=${PIPESTATUS[0]}
    rm -f /tmp/selftest.sh
    log "SELFTEST_EXIT_CODE=$rc"
    EXIT_RC=$rc
    exit "$rc"
elif [[ -f "$SEED_DIR/jitconfig" ]]; then
    if ! wait_for_network 60; then
        log "ERROR: Network unavailable for GitHub Actions runner."
        EXIT_RC=3
        exit 3
    fi
    sync_guest_clock || true
    JITCONFIG=$(tr -d '\r\n' < "$SEED_DIR/jitconfig")
    if [[ -z "$JITCONFIG" ]]; then
        log "ERROR: CISEED/jitconfig is empty."
        EXIT_RC=4
        exit 4
    fi
    log "Found jitconfig (${#JITCONFIG} bytes); launching ephemeral GitHub Actions runner as $RUNNER_USER..."
    if [[ ! -x "$RUNNER_DIR/run.sh" ]]; then
        log "ERROR: GitHub Actions runner missing at $RUNNER_DIR/run.sh"
        EXIT_RC=5
        exit 5
    fi
    # Run one-shot ephemeral job as non-root `runner` user (never log raw jitconfig).
    /usr/bin/sudo -u "$RUNNER_USER" -H \
        env HOME="/Users/$RUNNER_USER" \
            USER="$RUNNER_USER" \
            LOGNAME="$RUNNER_USER" \
            LANG="${LANG:-en_US.UTF-8}" \
            PATH="/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/Library/Developer/CommandLineTools/usr/bin" \
        /bin/bash -c 'cd "$1" && exec ./run.sh --jitconfig "$2"' _ "$RUNNER_DIR" "$JITCONFIG" \
        2>&1 | stream_output
    rc=${PIPESTATUS[0]}
    log "RUNNER_EXIT_CODE=$rc"
    EXIT_RC=$rc
    exit "$rc"
else
    log "ERROR: CISEED mounted at $SEED_DIR but neither selftest.sh nor jitconfig was found."
    EXIT_RC=6
    exit 6
fi
