#!/usr/bin/env bash
# Ephemeral headless ARM64 macOS 26 / 27 QEMU/KVM CI runner entrypoint for Talos
# Kubernetes on NVIDIA DGX Spark (GB10, 64 KiB host pages, restricted PSA).
set -euo pipefail

log() {
    printf '[macos-qemu-runner] %s\n' "$*"
}

die() {
    printf '[macos-qemu-runner] ERROR: %s\n' "$*" >&2
    exit 2
}

FORWARDED_GUEST_ENV_KEYS=()

# Collect, validate, and deterministically sort GUEST_ENV_<KEY>=<VALUE> entries
# from the process environment into $1 (mode 0600). Populates
# FORWARDED_GUEST_ENV_KEYS with the sorted key names (never values). Removes $1
# if no GUEST_ENV_* vars are present.
collect_guest_env_file() {
    local dest="$1"
    local err_file="${dest}.err"
    local keys_out=""
    local rc=0

    FORWARDED_GUEST_ENV_KEYS=()
    rm -f "$dest" "$err_file"

    keys_out=$(
        umask 077
        python3 - "$dest" <<'PY' 2>"$err_file"
import os
import re
import sys

PREFIX = b"GUEST_ENV_"
KEY_RE = re.compile(rb"\A[A-Za-z_][A-Za-z0-9_]*\Z")
RESERVED_EXACT = {
    b"HOME",
    b"USER",
    b"LOGNAME",
    b"PATH",
    b"SHELL",
    b"TMPDIR",
    b"ACTIONS_RUNNER_INPUT_JITCONFIG",
    b"RUNNER_JITCONFIG",
}
RESERVED_PREFIXES = (b"LD_", b"DYLD_")

dest = sys.argv[1]
entries = {}

for raw_env_key in sorted(os.environb.keys()):
    if not raw_env_key.startswith(PREFIX):
        continue
    raw_val = os.environb[raw_env_key]
    raw_key = raw_env_key[len(PREFIX):]
    if not KEY_RE.fullmatch(raw_key):
        safe_name = (
            raw_key.decode("ascii", errors="backslashreplace")
            .replace("\r", "\\r")
            .replace("\n", "\\n")
        )
        sys.stderr.write(
            f"invalid GUEST_ENV_* key name '{safe_name}' (must match ^[A-Za-z_][A-Za-z0-9_]*$)\n"
        )
        sys.exit(1)
    if raw_key in RESERVED_EXACT or raw_key.startswith(RESERVED_PREFIXES):
        key_str = raw_key.decode("ascii")
        sys.stderr.write(f"reserved/unsafe GUEST_ENV_* key is not allowed: '{key_str}'\n")
        sys.exit(1)
    if b"\r" in raw_val or b"\n" in raw_val or b"\x00" in raw_val:
        key_str = raw_key.decode("ascii")
        sys.stderr.write(f"GUEST_ENV_{key_str} value must not contain CR, LF, or NUL\n")
        sys.exit(1)
    entries[raw_key] = raw_val

if not entries:
    sys.exit(0)

sorted_keys = sorted(entries.keys())
fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    with os.fdopen(fd, "wb") as f:
        for k in sorted_keys:
            f.write(k + b"=" + entries[k] + b"\n")
except BaseException:
    try:
        os.unlink(dest)
    except OSError:
        pass
    raise

for k in sorted_keys:
    sys.stdout.write(k.decode("ascii") + "\n")
PY
    ) || rc=$?

    if (( rc != 0 )); then
        local err_msg=""
        if [[ -f "$err_file" ]]; then
            err_msg=$(tr '\n' ' ' < "$err_file" | sed 's/[[:space:]]*$//')
        fi
        rm -f "$dest" "$err_file"
        die "${err_msg:-failed processing GUEST_ENV_* variables}"
    fi
    rm -f "$err_file"

    if [[ -n "$keys_out" ]]; then
        local k
        while IFS= read -r k; do
            [[ -n "$k" ]] || continue
            FORWARDED_GUEST_ENV_KEYS+=("$k")
        done <<< "$keys_out"
    fi
}

format_guest_env_key_list() {
    local list="" idx
    if (( ${#FORWARDED_GUEST_ENV_KEYS[@]} == 0 )); then
        return 0
    fi
    list="${FORWARDED_GUEST_ENV_KEYS[0]}"
    for (( idx = 1; idx < ${#FORWARDED_GUEST_ENV_KEYS[@]}; idx++ )); do
        list="${list}, ${FORWARDED_GUEST_ENV_KEYS[idx]}"
    done
    printf '%s' "$list"
}

unset_guest_env_vars() {
    local k var
    if (( ${#FORWARDED_GUEST_ENV_KEYS[@]} > 0 )); then
        for k in "${FORWARDED_GUEST_ENV_KEYS[@]}"; do
            unset "GUEST_ENV_${k}"
        done
    fi
    while IFS= read -r var; do
        [[ -n "$var" ]] || continue
        unset "$var"
    done < <(compgen -v GUEST_ENV_ || true)
}

write_synthesized_selftest() {
    local dest="$1"
    cat <<'EOF' > "$dest"
#!/usr/bin/env bash
set -uo pipefail

RUNNER_DIR="/Users/runner/actions-runner"
RUNNER_USER="runner"
SUDO_BIN="/usr/bin/sudo"
GUEST_ENV_KEYS=()
GUEST_ENV_ARGS=()

guest_log() {
    printf '[macos-ci] %s\n' "$*"
}

ensure_network() {
    local max_wait="${1:-30}"
    local i ip gw
    for i in $(seq 1 "$max_wait"); do
        ip=$(/usr/sbin/ipconfig getifaddr en0 2>/dev/null || true)
        gw=$(/sbin/route -n get default 2>/dev/null | awk '/gateway:/{print $2; exit}' || true)
        if [[ -n "$ip" && -n "$gw" ]]; then
            return 0
        fi
        if (( i == 1 || i % 10 == 0 )); then
            /usr/sbin/ipconfig set en0 DHCP 2>/dev/null || true
            guest_log "Waiting for en0 DHCP/default route (${i}/${max_wait}s)..."
        fi
        sleep 1
    done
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
            guest_log "WARN: failed applying UTC clock from ${clock_src} (epoch=${target_epoch})"
            return 1
        fi
    elif [[ -f "$SEED_DIR/host_utc_epoch" ]]; then
        host_epoch=$(tr -dc '0-9' < "$SEED_DIR/host_utc_epoch")
        if [[ "$host_epoch" =~ ^[0-9]+$ && "$host_epoch" -gt 1700000000 ]]; then
            uptime_s=$(guest_uptime_seconds)
            target_epoch=$((host_epoch + uptime_s))
            clock_src="ciseed-host-epoch"
            if apply_utc_epoch "$target_epoch"; then
                # Retry HTTPS once after coarse sync (recovers TLS NotBefore skew on aged golden images).
                local refined_epoch=""
                if refined_epoch=$(fetch_https_utc_epoch); then
                    if apply_utc_epoch "$refined_epoch"; then
                        clock_src="https-github-after-ciseed"
                    fi
                fi
            else
                guest_log "WARN: failed applying UTC clock from ${clock_src} (epoch=${target_epoch})"
                return 1
            fi
        fi
    fi

    if [[ -n "$clock_src" ]]; then
        after_utc=$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)
        guest_log "Synced guest UTC clock: ${before_utc} -> ${after_utc} (source=${clock_src})"
        return 0
    fi
    guest_log "WARN: unable to sync guest UTC clock (current=${before_utc})"
    return 1
}

is_valid_guest_env_key() {
    local key="$1"
    [[ -n "$key" ]] || return 1
    case "$key" in
        [ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_]*) ;;
        *) return 1 ;;
    esac
    case "$key" in
        *[!ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_]*) return 1 ;;
    esac
    return 0
}

is_reserved_guest_env_key() {
    case "$1" in
        HOME|USER|LOGNAME|PATH|SHELL|TMPDIR|ACTIONS_RUNNER_INPUT_JITCONFIG|RUNNER_JITCONFIG|LD_*|DYLD_*)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

guest_env_has_key() {
    local needle="$1"
    local k
    if (( ${#GUEST_ENV_KEYS[@]} == 0 )); then
        return 1
    fi
    for k in "${GUEST_ENV_KEYS[@]}"; do
        if [[ "$k" == "$needle" ]]; then
            return 0
        fi
    done
    return 1
}

load_and_apply_guest_env() {
    local guest_env_file="$1"
    local runner_dir="$2"
    local runner_user="$3"

    GUEST_ENV_KEYS=()
    GUEST_ENV_ARGS=()

    if [[ ! -f "$guest_env_file" ]]; then
        return 0
    fi
    if [[ ! -r "$guest_env_file" ]]; then
        guest_log "ERROR: CISEED/guest.env is not readable."
        return 1
    fi

    local raw_bytes nonul_bytes
    raw_bytes=$(wc -c < "$guest_env_file" | tr -d '[:space:]')
    nonul_bytes=$(LC_ALL=C tr -d '\0' < "$guest_env_file" | wc -c | tr -d '[:space:]')
    if [[ "$raw_bytes" != "$nonul_bytes" ]]; then
        guest_log "ERROR: CISEED/guest.env contains NUL byte(s); refusing to apply."
        return 1
    fi

    local line_no=0 line key val idx found
    while IFS= read -r line || [[ -n "$line" ]]; do
        line_no=$((line_no + 1))
        line="${line//$'\r'/}"
        [[ -n "$line" ]] || continue

        if [[ "$line" != *=* ]]; then
            GUEST_ENV_KEYS=()
            GUEST_ENV_ARGS=()
            guest_log "ERROR: CISEED/guest.env line ${line_no} is missing '=' delimiter."
            return 1
        fi

        key="${line%%=*}"
        val="${line#*=}"

        if ! is_valid_guest_env_key "$key"; then
            GUEST_ENV_KEYS=()
            GUEST_ENV_ARGS=()
            guest_log "ERROR: CISEED/guest.env line ${line_no} has invalid key name."
            return 1
        fi
        if is_reserved_guest_env_key "$key"; then
            GUEST_ENV_KEYS=()
            GUEST_ENV_ARGS=()
            guest_log "ERROR: CISEED/guest.env line ${line_no} uses reserved/unsafe key '${key}'."
            return 1
        fi

        found=0
        for (( idx = 0; idx < ${#GUEST_ENV_KEYS[@]}; idx++ )); do
            if [[ "${GUEST_ENV_KEYS[idx]}" == "$key" ]]; then
                GUEST_ENV_ARGS[idx]="${key}=${val}"
                found=1
                break
            fi
        done
        if [[ "$found" -eq 0 ]]; then
            GUEST_ENV_KEYS+=("$key")
            GUEST_ENV_ARGS+=("${key}=${val}")
        fi
    done < "$guest_env_file"

    if (( ${#GUEST_ENV_KEYS[@]} == 0 )); then
        return 0
    fi

    local env_file="${runner_dir}/.env"
    local tmp_env=""
    tmp_env=$(umask 077 && mktemp "${runner_dir}/.env.tmp.XXXXXX") || {
        GUEST_ENV_KEYS=()
        GUEST_ENV_ARGS=()
        guest_log "ERROR: failed creating temporary runner .env file in ${runner_dir}."
        return 1
    }

    local existing_line existing_key kv
    if ! {
        if [[ -f "$env_file" ]]; then
            while IFS= read -r existing_line || [[ -n "$existing_line" ]]; do
                existing_line="${existing_line%$'\r'}"
                if [[ "$existing_line" == *=* ]]; then
                    existing_key="${existing_line%%=*}"
                    if guest_env_has_key "$existing_key"; then
                        continue
                    fi
                fi
                printf '%s\n' "$existing_line"
            done < "$env_file"
        fi
        for kv in "${GUEST_ENV_ARGS[@]}"; do
            printf '%s\n' "$kv"
        done
    } > "$tmp_env"; then
        rm -f "$tmp_env"
        GUEST_ENV_KEYS=()
        GUEST_ENV_ARGS=()
        guest_log "ERROR: failed writing merged runner .env file."
        return 1
    fi

    if ! chmod 0600 "$tmp_env"; then
        rm -f "$tmp_env"
        GUEST_ENV_KEYS=()
        GUEST_ENV_ARGS=()
        guest_log "ERROR: failed setting mode 0600 on runner .env file."
        return 1
    fi

    local runner_group=""
    runner_group=$(id -gn "$runner_user" 2>/dev/null || true)
    if [[ -n "$runner_group" ]]; then
        if ! chown "${runner_user}:${runner_group}" "$tmp_env"; then
            rm -f "$tmp_env"
            GUEST_ENV_KEYS=()
            GUEST_ENV_ARGS=()
            guest_log "ERROR: failed setting ownership ${runner_user}:${runner_group} on runner .env file."
            return 1
        fi
    else
        if ! chown "$runner_user" "$tmp_env"; then
            rm -f "$tmp_env"
            GUEST_ENV_KEYS=()
            GUEST_ENV_ARGS=()
            guest_log "ERROR: failed setting ownership ${runner_user} on runner .env file."
            return 1
        fi
    fi

    if ! mv -f "$tmp_env" "$env_file"; then
        rm -f "$tmp_env"
        GUEST_ENV_KEYS=()
        GUEST_ENV_ARGS=()
        guest_log "ERROR: failed installing ${env_file}."
        return 1
    fi

    local key_list="${GUEST_ENV_KEYS[0]}"
    for (( idx = 1; idx < ${#GUEST_ENV_KEYS[@]}; idx++ )); do
        key_list="${key_list}, ${GUEST_ENV_KEYS[idx]}"
    done
    guest_log "Applied ${#GUEST_ENV_KEYS[@]} guest env var(s) from CISEED/guest.env: ${key_list}"
    return 0
}

launch_ephemeral_runner() {
    local runner_dir="$1"
    local runner_user="$2"
    local jitconfig="$3"
    # shellcheck disable=SC2016 # positional args expand inside inner /bin/bash -c
    "$SUDO_BIN" -u "$runner_user" -H \
        env HOME="/Users/$runner_user" \
            USER="$runner_user" \
            LOGNAME="$runner_user" \
            LANG="${LANG:-en_US.UTF-8}" \
            PATH="/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/Library/Developer/CommandLineTools/usr/bin" \
            ${GUEST_ENV_ARGS[@]+"${GUEST_ENV_ARGS[@]}"} \
        /bin/bash -c 'cd "$1" && exec ./run.sh --jitconfig "$2"' _ "$runner_dir" "$jitconfig"
}

main() {
    SEED_DIR=""
    local cand
    for cand in /Volumes/CISEED /tmp/ciseed; do
        if [[ -f "$cand/jitconfig" ]]; then
            SEED_DIR="$cand"
            break
        fi
    done
    if [[ -z "$SEED_DIR" ]]; then
        guest_log "ERROR: CISEED/jitconfig not found."
        exit 4
    fi

    if ! ensure_network 30; then
        guest_log "ERROR: Network unavailable for GitHub Actions runner."
        exit 3
    fi

    sync_guest_clock || true

    local jitconfig
    jitconfig=$(tr -d '\r\n' < "$SEED_DIR/jitconfig")
    if [[ -z "$jitconfig" ]]; then
        guest_log "ERROR: CISEED/jitconfig is empty."
        exit 4
    fi
    if [[ ! -x "$RUNNER_DIR/run.sh" ]]; then
        guest_log "ERROR: GitHub Actions runner missing at ${RUNNER_DIR}/run.sh"
        exit 5
    fi

    if ! load_and_apply_guest_env "$SEED_DIR/guest.env" "$RUNNER_DIR" "$RUNNER_USER"; then
        exit 7
    fi

    guest_log "Found jitconfig (${#jitconfig} bytes); launching ephemeral GitHub Actions runner as ${RUNNER_USER}..."
    # Run one-shot ephemeral job as non-root `runner` user (never log raw jitconfig).
    launch_ephemeral_runner "$RUNNER_DIR" "$RUNNER_USER" "$jitconfig"
    local rc=$?
    guest_log "RUNNER_EXIT_CODE=${rc}"
    exit "$rc"
}

if [[ "${BASH_SOURCE[0]:-$0}" == "$0" ]]; then
    main "$@"
fi
EOF
}

build_ciseed_image() {
    local scratch_dir="$1"
    local seed_img="$2"
    local jitconfig="${ACTIONS_RUNNER_INPUT_JITCONFIG:-${RUNNER_JITCONFIG:-}}"
    local selftest="${RUNNER_SELFTEST_SCRIPT:-}"
    if [[ -z "$selftest" && -n "${RUNNER_SELFTEST_SCRIPT_B64:-}" ]]; then
        selftest="$(printf '%s' "$RUNNER_SELFTEST_SCRIPT_B64" | base64 -d)"
    fi

    if [[ -z "$jitconfig" && -z "$selftest" && "${ALLOW_EMPTY_SEED:-0}" != "1" ]]; then
        die "one of ACTIONS_RUNNER_INPUT_JITCONFIG, RUNNER_JITCONFIG, RUNNER_SELFTEST_SCRIPT, or RUNNER_SELFTEST_SCRIPT_B64 is required"
    fi

    local tmp_guest_env="$scratch_dir/tmp/guest.env"
    collect_guest_env_file "$tmp_guest_env"

    local seed_part="$scratch_dir/tmp/seed-part.img"
    local seed_part_sectors=30720 # 15 MiB FAT16 partition inside 16 MiB MBR image
    rm -f "$seed_img" "$seed_part"
    truncate -s 16M "$seed_img"
    sfdisk -q "$seed_img" >/dev/null <<'EOF'
label: dos
unit: sectors
start=2048, size=30720, type=06
EOF
    truncate -s $((seed_part_sectors * 512)) "$seed_part"
    mkfs.vfat -F 16 -n CISEED "$seed_part" >/dev/null

    if [[ -n "$jitconfig" ]]; then
        local tmp_jit="$scratch_dir/tmp/jitconfig"
        ( umask 077; printf '%s' "$jitconfig" > "$tmp_jit" )
        mcopy -i "$seed_part" "$tmp_jit" ::/jitconfig
        rm -f "$tmp_jit"
        log "Populated CISEED:/jitconfig (one-shot ARC/GHA JIT config)"
    fi

    # Always record host UTC epoch on CISEED as an offline/TLS-bootstrap clock fallback.
    local tmp_epoch="$scratch_dir/tmp/host_utc_epoch"
    date -u +%s > "$tmp_epoch"
    mcopy -i "$seed_part" "$tmp_epoch" ::/host_utc_epoch
    rm -f "$tmp_epoch"

    # Forward validated GUEST_ENV_<KEY>=<VALUE> entries into CISEED:/guest.env
    # regardless of whether SELFTEST or JITCONFIG is used.
    if (( ${#FORWARDED_GUEST_ENV_KEYS[@]} > 0 )); then
        mcopy -i "$seed_part" "$tmp_guest_env" ::/guest.env
        rm -f "$tmp_guest_env"
        log "Populated CISEED:/guest.env (${#FORWARDED_GUEST_ENV_KEYS[@]} var(s): $(format_guest_env_key_list))"
    fi

    if [[ -n "$selftest" ]]; then
        local tmp_test="$scratch_dir/tmp/selftest.sh"
        printf '%s\n' "$selftest" > "$tmp_test"
        mcopy -i "$seed_part" "$tmp_test" ::/selftest.sh
        rm -f "$tmp_test"
        log "Populated CISEED:/selftest.sh"
    elif [[ -n "$jitconfig" ]]; then
        # Synthesize CISEED:/selftest.sh so existing golden images (whose baked
        # macos-ci-boot.sh runs selftest.sh as root when present) sync the guest
        # UTC clock and apply CISEED:/guest.env before launching the ephemeral
        # GitHub Actions runner. This prevents macOS timed's persisted
        # golden-image clock state from causing expired OAuth JWT assertions
        # when NTP is slow or blocked, and allows forwarding container env vars
        # without rebuilding the golden image.
        local tmp_test="$scratch_dir/tmp/selftest.sh"
        write_synthesized_selftest "$tmp_test"
        mcopy -i "$seed_part" "$tmp_test" ::/selftest.sh
        rm -f "$tmp_test"
        log "Synthesized CISEED:/selftest.sh (guest UTC clock sync + guest env loader + ephemeral runner launcher)"
    fi

    dd if="$seed_part" of="$seed_img" bs=512 seek=2048 conv=notrunc status=none
    rm -f "$seed_part"
    chmod 0444 "$seed_img"

    # Clear sensitive JIT config and forwarded guest env vars from environment before execing QEMU.
    unset ACTIONS_RUNNER_INPUT_JITCONFIG RUNNER_JITCONFIG
    unset_guest_env_vars
}

trim_aux_if_needed() {
    local src="$1"
    local dst="$2"
    local size
    size=$(stat -Lc '%s' "$src")
    if (( size == 33554432 )); then
        if [[ "$src" != "$dst" ]]; then
            cp "$src" "$dst"
        fi
        return 0
    fi
    # macOS Virtualization.framework VZMacAuxiliaryStorage prepends a 16 KiB
    # (0x4000) header before the 32 MiB HUFA payload (and macOS 27 appends a
    # trailing bplist footer). Auto-extract the exact 32 MiB HUFA slice if found.
    if (( size >= 33570816 )); then
        local magic
        magic=$(dd if="$src" bs=1 skip=16384 count=4 status=none 2>/dev/null || true)
        if [[ "$magic" == "HUFA" ]]; then
            log "Detected untrimmed VZ aux.img (${size} B); extracting 32 MiB HUFA slice"
            dd if="$src" of="${dst}.trim" bs=16384 skip=1 count=2048 status=none
            mv -f "${dst}.trim" "$dst"
            return 0
        fi
    fi
    if [[ "$src" != "$dst" ]]; then
        cp "$src" "$dst"
    fi
}

main() {
[[ "$(uname -s)" == "Linux" && "$(uname -m)" == "aarch64" ]] || \
    die "requires Linux/aarch64 (got $(uname -s)/$(uname -m))"
[[ -r /dev/kvm && -w /dev/kvm ]] || \
    die "/dev/kvm is not readable/writable by uid=$(id -u) gid=$(id -g)"

QEMU_BIN="${QEMU_BIN:-/opt/qemu/bin/qemu-system-aarch64}"
QEMU_IMG="${QEMU_IMG:-/opt/qemu/bin/qemu-img}"
SCRATCH_DIR="${SCRATCH_DIR:-/scratch}"
PCORE_SET="${PCORE_SET:-5-9,15-19}"
VM_CPUS="${VM_CPUS:-4}"
VM_MEMORY_MB="${VM_MEMORY_MB:-16384}"
VM_KVM_CPU="${VM_KVM_CPU:-host,pmu=off}"
VM_NET_MODE="${VM_NET_MODE:-slirp}"
VM_GUEST_MAC="${VM_GUEST_MAC:-52:54:00:76:61:70}"
VM_GFX_DEVICE="${VM_GFX_DEVICE:-none}"
PVG_LAVAPIPE_THREADS="${PVG_LAVAPIPE_THREADS:-1}"
CACHE_HOST="${CACHE_HOST:-macos-ci-cache.macos-ci-cache.svc.cluster.local}"
CACHE_NBD_PORT="${CACHE_NBD_PORT:-10809}"
CACHE_HTTP_PORT="${CACHE_HTTP_PORT:-8080}"
CACHE_WAIT_SECS="${CACHE_WAIT_SECS:-60}"
ARTIFACT_DIR="${ARTIFACT_DIR:-}"

[[ -x "$QEMU_BIN" ]] || die "QEMU binary missing: $QEMU_BIN"
[[ -x "$QEMU_IMG" ]] || die "qemu-img binary missing: $QEMU_IMG"
[[ "$VM_CPUS" =~ ^[1-8]$ ]] || die "VM_CPUS must be an integer 1..8 (got '$VM_CPUS')"
[[ "$VM_MEMORY_MB" =~ ^[1-9][0-9]*$ ]] || die "VM_MEMORY_MB must be a positive integer"

# Keep all mutable state inside /scratch so readOnlyRootFilesystem: true works.
mkdir -p \
    "$SCRATCH_DIR/tmp" \
    "$SCRATCH_DIR/home" \
    "$SCRATCH_DIR/cache" \
    "$SCRATCH_DIR/artifacts" \
    "$SCRATCH_DIR/pvg-logs"

export TMPDIR="$SCRATCH_DIR/tmp"
export HOME="$SCRATCH_DIR/home"
export XDG_CACHE_HOME="$SCRATCH_DIR/cache"
export PVG_VULKAN_LOG_DIR="$SCRATCH_DIR/pvg-logs"

# Put unversioned llvm-dis on PATH if needed by metal2vulkan.
if ! command -v llvm-dis >/dev/null 2>&1; then
    for llvm_bin in /usr/lib/llvm-*/bin; do
        if [[ -x "$llvm_bin/llvm-dis" ]]; then
            export PATH="$llvm_bin:$PATH"
            break
        fi
    done
fi

# --- 1. Resolve golden artifacts (local ARTIFACT_DIR or K8s node-local cache) ---
AVPBOOTER="$SCRATCH_DIR/artifacts/AVPBooter.vmapple2.bin"
CONFIG_JSON="$SCRATCH_DIR/artifacts/config.json"
AUX_RAW="$SCRATCH_DIR/artifacts/aux.img"
AUX_OVERLAY="$SCRATCH_DIR/aux-overlay.qcow2"
DISK_OVERLAY="$SCRATCH_DIR/disk-overlay.qcow2"
DISK_PFLASH_FILE=""

if [[ -n "$ARTIFACT_DIR" ]]; then
    log "Loading golden artifacts from local ARTIFACT_DIR=$ARTIFACT_DIR"
    [[ -f "$ARTIFACT_DIR/AVPBooter.vmapple2.bin" ]] || die "missing $ARTIFACT_DIR/AVPBooter.vmapple2.bin"
    [[ -f "$ARTIFACT_DIR/config.json" ]] || die "missing $ARTIFACT_DIR/config.json"
    [[ -f "$ARTIFACT_DIR/aux.img" ]] || die "missing $ARTIFACT_DIR/aux.img"
    [[ -f "$ARTIFACT_DIR/disk.img" ]] || die "missing $ARTIFACT_DIR/disk.img"

    cp "$ARTIFACT_DIR/AVPBooter.vmapple2.bin" "$AVPBOOTER"
    cp "$ARTIFACT_DIR/config.json" "$CONFIG_JSON"
    trim_aux_if_needed "$ARTIFACT_DIR/aux.img" "$AUX_RAW"
    chmod 0444 "$AVPBOOTER" "$CONFIG_JSON" "$AUX_RAW"

    DISK_PFLASH_FILE="$ARTIFACT_DIR/disk.img"
    "$QEMU_IMG" create -q -f qcow2 -b "$ARTIFACT_DIR/disk.img" -F raw "$DISK_OVERLAY"
    "$QEMU_IMG" create -q -f qcow2 -b "$AUX_RAW" -F raw "$AUX_OVERLAY"
else
    HTTP_BASE="http://${CACHE_HOST}:${CACHE_HTTP_PORT}"
    NBD_URL="nbd://${CACHE_HOST}:${CACHE_NBD_PORT}/disk"

    log "Waiting for node-local cache at ${HTTP_BASE}/healthz (timeout ${CACHE_WAIT_SECS}s)"
    deadline=$((SECONDS + CACHE_WAIT_SECS))
    until curl -fsS --max-time 3 "${HTTP_BASE}/healthz" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
            die "timed out waiting for cache health endpoint: ${HTTP_BASE}/healthz"
        fi
        sleep 1
    done

    log "Fetching AVPBooter.vmapple2.bin, config.json, and aux.img in parallel from ${HTTP_BASE}"
    curl -fsS --max-time 30 -o "$AVPBOOTER" "${HTTP_BASE}/AVPBooter.vmapple2.bin" &
    pid_booter=$!
    curl -fsS --max-time 15 -o "$CONFIG_JSON" "${HTTP_BASE}/config.json" &
    pid_cfg=$!
    curl -fsS --max-time 60 -o "${AUX_RAW}.dl" "${HTTP_BASE}/aux.img" &
    pid_aux=$!
    wait "$pid_booter" || die "failed fetching AVPBooter.vmapple2.bin from ${HTTP_BASE}"
    wait "$pid_cfg" || die "failed fetching config.json from ${HTTP_BASE}"
    wait "$pid_aux" || die "failed fetching aux.img from ${HTTP_BASE}"
    if (( $(stat -Lc '%s' "${AUX_RAW}.dl") == 33554432 )); then
        mv -f "${AUX_RAW}.dl" "$AUX_RAW"
    else
        trim_aux_if_needed "${AUX_RAW}.dl" "$AUX_RAW"
        rm -f "${AUX_RAW}.dl"
    fi
    chmod 0444 "$AVPBOOTER" "$CONFIG_JSON" "$AUX_RAW"

    log "Creating per-pod CoW overlays in ${SCRATCH_DIR} backed by ${NBD_URL}"
    DISK_PFLASH_FILE="$NBD_URL"
    "$QEMU_IMG" create -q -f qcow2 -b "$NBD_URL" -F raw "$DISK_OVERLAY"
    "$QEMU_IMG" create -q -f qcow2 -b "$AUX_RAW" -F raw "$AUX_OVERLAY"
fi

# --- 2. Extract VM ECID from config.json (or MACOS_ECID override) ---
ECID="${MACOS_ECID:-$(python3 - "$CONFIG_JSON" <<'PY'
import base64, json, plistlib, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
raw = cfg.get("ecid") or cfg.get("machineId")
if raw is None:
    raise SystemExit("config.json missing 'ecid' / 'machineId'")
if isinstance(raw, int):
    print(raw)
elif isinstance(raw, str) and raw.isdigit():
    print(raw)
else:
    print(plistlib.loads(base64.b64decode(raw))["ECID"])
PY
)}"
[[ "$ECID" =~ ^[0-9]+$ ]] || die "invalid ECID: $ECID"

# --- 3. Build ephemeral read-only MBR-partitioned FAT16 CISEED image ---
SEED_IMG="$SCRATCH_DIR/seed.img"
build_ciseed_image "$SCRATCH_DIR" "$SEED_IMG"

# --- 4. Configure user-mode networking (restricted-PSA safe, no CAP_NET_ADMIN) ---
NET_ARGS=()
case "$VM_NET_MODE" in
    slirp|user)
        # QEMU SLIRP uses plain pod sockets (no userns/unshare, works cleanly
        # under containerd RuntimeDefault seccomp + restricted PSA).
        # ipv6=off avoids phantom fec0::/64 RA stalls on macOS guests.
        NET_ARGS=(
            -netdev "user,id=net0,ipv6=off"
            -device "virtio-net-pci,netdev=net0,mac=${VM_GUEST_MAC},romfile="
        )
        ;;
    passt)
        command -v passt >/dev/null 2>&1 || die "VM_NET_MODE=passt requires passt"
        NET_ARGS=(
            -netdev "passt,id=net0"
            -device "virtio-net-pci,netdev=net0,mac=${VM_GUEST_MAC},romfile="
        )
        ;;
    none)
        NET_ARGS=(-nic none)
        ;;
    *)
        die "unsupported VM_NET_MODE='$VM_NET_MODE' (valid: slirp, passt, none)"
        ;;
esac

# --- 5. Configure PVG/vmapple runtime flags ---
case "${VMAPPLE_APFS_UNENC_PATCH:-1}" in
    1) export VMAPPLE_APFS_UNENC_PATCH=1 ;;
    0) unset VMAPPLE_APFS_UNENC_PATCH ;;
    *) die "VMAPPLE_APFS_UNENC_PATCH must be 0 or 1" ;;
esac

case "$VM_GFX_DEVICE" in
    pvg-vulkan-mmio)
        if [[ -n "${VK_ICD_FILENAMES:-}" ]]; then
            [[ -f "$VK_ICD_FILENAMES" ]] || die "configured Vulkan ICD missing: $VK_ICD_FILENAMES"
            export VK_ICD_FILENAMES
        elif [[ "${PVG_FORCE_LAVAPIPE:-0}" != "1" \
                && -f /etc/vulkan/icd.d/nvidia_icd.json \
                && -r /dev/nvidia0 && -w /dev/nvidia0 ]]; then
            export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
        else
            export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
            [[ -f "$VK_ICD_FILENAMES" ]] || die "lavapipe ICD missing: $VK_ICD_FILENAMES"
        fi
        if [[ "$VK_ICD_FILENAMES" == *lvp_icd.json ]]; then
            export LP_NUM_THREADS="$PVG_LAVAPIPE_THREADS"
        fi
        if [[ -z "${PVG_VULKAN_GUEST_IMPORT:-}" ]]; then
            if [[ "$VK_ICD_FILENAMES" == *nvidia_icd.json ]]; then
                export PVG_VULKAN_GUEST_IMPORT=on
            else
                export PVG_VULKAN_GUEST_IMPORT=off
            fi
        else
            export PVG_VULKAN_GUEST_IMPORT
        fi
        export PVG_VULKAN_DISPLAY_REFRESH_HZ="${PVG_VULKAN_DISPLAY_REFRESH_HZ:-1}"
        export PVG_VULKAN_HEADLESS_DISCARD_SCANOUT="${PVG_VULKAN_HEADLESS_DISCARD_SCANOUT:-1}"
        log "Using Vulkan ICD: ${VK_ICD_FILENAMES} (guest_import=${PVG_VULKAN_GUEST_IMPORT}, refresh_hz=${PVG_VULKAN_DISPLAY_REFRESH_HZ}, headless_discard_scanout=${PVG_VULKAN_HEADLESS_DISCARD_SCANOUT})"
        # Accepted Tahoe protocol flags (matching boot_nested_kvm_accepted.sh).
        export PVG_VULKAN_TAHOE_PROTOCOL_ECHO="${PVG_VULKAN_TAHOE_PROTOCOL_ECHO:-1}"
        export PVG_VULKAN_TAHOE_EAGER_DEVICE="${PVG_VULKAN_TAHOE_EAGER_DEVICE:-1}"
        export PVG_VULKAN_TAHOE_NATIVE_CAPS_AB="${PVG_VULKAN_TAHOE_NATIVE_CAPS_AB:-1}"
        export PVG_VULKAN_TAHOE_LEGACY_VBL_AB="${PVG_VULKAN_TAHOE_LEGACY_VBL_AB:-1}"
        export PVG_VULKAN_TAHOE_MAPPER_XREG_CENSUS="${PVG_VULKAN_TAHOE_MAPPER_XREG_CENSUS:-1}"
        export PVG_VULKAN_TAHOE_MAPPER_XREG_REMAP="${PVG_VULKAN_TAHOE_MAPPER_XREG_REMAP:-1}"
        export PVG_VULKAN_TAHOE_MAPPER_LAYOUT="${PVG_VULKAN_TAHOE_MAPPER_LAYOUT:-1}"
        export PVG_VULKAN_TAHOE_TYPE9_CENSUS="${PVG_VULKAN_TAHOE_TYPE9_CENSUS:-1}"
        ;;
    none)
        ;;
    *)
        die "unsupported VM_GFX_DEVICE='$VM_GFX_DEVICE' (valid: pvg-vulkan-mmio, none)"
        ;;
esac

# --- 6. Launch patched QEMU pinned strictly to DGX Spark P-cores ---
log "Launching QEMU: pcores=${PCORE_SET} cpus=${VM_CPUS} ram=${VM_MEMORY_MB}M cpu=${VM_KVM_CPU} net=${VM_NET_MODE} gfx=${VM_GFX_DEVICE} ecid=${ECID}"

exec taskset -c "$PCORE_SET" "$QEMU_BIN" \
    -name "macos26-ci-runner" \
    -L "${PVG_QEMU_DATA_DIR:-/usr/share/qemu}" \
    -accel kvm \
    -cpu "$VM_KVM_CPU" \
    -smp "$VM_CPUS" \
    -m "${VM_MEMORY_MB}M" \
    -nodefaults \
    -M "vmapple,uuid=${ECID},gfx-device=${VM_GFX_DEVICE}" \
    -bios "$AVPBOOTER" \
    -drive "file=${AUX_RAW},if=pflash,format=raw,readonly=on" \
    -drive "file=${DISK_PFLASH_FILE},if=pflash,format=raw,readonly=on" \
    -drive "file=${AUX_OVERLAY},if=none,id=aux,format=qcow2,cache=writeback" \
    -drive "file=${DISK_OVERLAY},if=none,id=root,format=qcow2,cache=writeback,discard=unmap,l2-cache-size=16M" \
    -device "vmapple-virtio-blk-pci,variant=aux,drive=aux,romfile=" \
    -device "vmapple-virtio-blk-pci,variant=root,drive=root,romfile=" \
    -drive "file=${SEED_IMG},if=none,id=seed,format=raw,readonly=on" \
    -device "virtio-blk-pci,drive=seed,romfile=" \
    "${NET_ARGS[@]}" \
    -display none \
    -serial stdio \
    -monitor none \
    -no-reboot
}

if [[ "${BASH_SOURCE[0]:-$0}" == "$0" ]]; then
    main "$@"
fi
