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
JITCONFIG="${ACTIONS_RUNNER_INPUT_JITCONFIG:-${RUNNER_JITCONFIG:-}}"
SELFTEST="${RUNNER_SELFTEST_SCRIPT:-}"
if [[ -z "$SELFTEST" && -n "${RUNNER_SELFTEST_SCRIPT_B64:-}" ]]; then
    SELFTEST="$(printf '%s' "$RUNNER_SELFTEST_SCRIPT_B64" | base64 -d)"
fi

if [[ -z "$JITCONFIG" && -z "$SELFTEST" && "${ALLOW_EMPTY_SEED:-0}" != "1" ]]; then
    die "one of ACTIONS_RUNNER_INPUT_JITCONFIG, RUNNER_JITCONFIG, RUNNER_SELFTEST_SCRIPT, or RUNNER_SELFTEST_SCRIPT_B64 is required"
fi

SEED_IMG="$SCRATCH_DIR/seed.img"
SEED_PART="$SCRATCH_DIR/tmp/seed-part.img"
SEED_PART_SECTORS=30720 # 15 MiB FAT16 partition inside 16 MiB MBR image
rm -f "$SEED_IMG" "$SEED_PART"
truncate -s 16M "$SEED_IMG"
sfdisk -q "$SEED_IMG" >/dev/null <<'EOF'
label: dos
unit: sectors
start=2048, size=30720, type=06
EOF
truncate -s $((SEED_PART_SECTORS * 512)) "$SEED_PART"
mkfs.vfat -F 16 -n CISEED "$SEED_PART" >/dev/null

if [[ -n "$JITCONFIG" ]]; then
    tmp_jit="$SCRATCH_DIR/tmp/jitconfig"
    ( umask 077; printf '%s' "$JITCONFIG" > "$tmp_jit" )
    mcopy -i "$SEED_PART" "$tmp_jit" ::/jitconfig
    rm -f "$tmp_jit"
    log "Populated CISEED:/jitconfig (one-shot ARC/GHA JIT config)"
fi

# Always record host UTC epoch on CISEED as an offline/TLS-bootstrap clock fallback.
tmp_epoch="$SCRATCH_DIR/tmp/host_utc_epoch"
date -u +%s > "$tmp_epoch"
mcopy -i "$SEED_PART" "$tmp_epoch" ::/host_utc_epoch
rm -f "$tmp_epoch"

if [[ -n "$SELFTEST" ]]; then
    tmp_test="$SCRATCH_DIR/tmp/selftest.sh"
    printf '%s\n' "$SELFTEST" > "$tmp_test"
    mcopy -i "$SEED_PART" "$tmp_test" ::/selftest.sh
    rm -f "$tmp_test"
    log "Populated CISEED:/selftest.sh"
elif [[ -n "$JITCONFIG" ]]; then
    # Synthesize CISEED:/selftest.sh so existing golden images (whose baked
    # macos-ci-boot.sh runs selftest.sh as root when present) sync the guest
    # UTC clock before launching the ephemeral GitHub Actions runner. This
    # prevents macOS timed's persisted golden-image clock state from causing
    # expired OAuth JWT assertions when NTP is slow or blocked.
    tmp_test="$SCRATCH_DIR/tmp/selftest.sh"
    cat <<'EOF' > "$tmp_test"
#!/usr/bin/env bash
set -uo pipefail

RUNNER_DIR="/Users/runner/actions-runner"
RUNNER_USER="runner"

SEED_DIR=""
for cand in /Volumes/CISEED /tmp/ciseed; do
    if [[ -f "$cand/jitconfig" ]]; then
        SEED_DIR="$cand"
        break
    fi
done
if [[ -z "$SEED_DIR" ]]; then
    printf '[macos-ci] ERROR: CISEED/jitconfig not found.\n'
    exit 4
fi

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
            printf '[macos-ci] Waiting for en0 DHCP/default route (%s/%ss)...\n' "$i" "$max_wait"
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
            printf '[macos-ci] WARN: failed applying UTC clock from %s (epoch=%s)\n' "$clock_src" "$target_epoch"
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
                printf '[macos-ci] WARN: failed applying UTC clock from %s (epoch=%s)\n' "$clock_src" "$target_epoch"
                return 1
            fi
        fi
    fi

    if [[ -n "$clock_src" ]]; then
        after_utc=$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)
        printf '[macos-ci] Synced guest UTC clock: %s -> %s (source=%s)\n' "$before_utc" "$after_utc" "$clock_src"
        return 0
    fi
    printf '[macos-ci] WARN: unable to sync guest UTC clock (current=%s)\n' "$before_utc"
    return 1
}

if ! ensure_network 30; then
    printf '[macos-ci] ERROR: Network unavailable for GitHub Actions runner.\n'
    exit 3
fi

sync_guest_clock || true

JITCONFIG=$(tr -d '\r\n' < "$SEED_DIR/jitconfig")
if [[ -z "$JITCONFIG" ]]; then
    printf '[macos-ci] ERROR: CISEED/jitconfig is empty.\n'
    exit 4
fi
if [[ ! -x "$RUNNER_DIR/run.sh" ]]; then
    printf '[macos-ci] ERROR: GitHub Actions runner missing at %s/run.sh\n' "$RUNNER_DIR"
    exit 5
fi

printf '[macos-ci] Found jitconfig (%s bytes); launching ephemeral GitHub Actions runner as %s...\n' "${#JITCONFIG}" "$RUNNER_USER"
# Run one-shot ephemeral job as non-root `runner` user (never log raw jitconfig).
/usr/bin/sudo -u "$RUNNER_USER" -H \
    env HOME="/Users/$RUNNER_USER" \
        USER="$RUNNER_USER" \
        LOGNAME="$RUNNER_USER" \
        LANG="${LANG:-en_US.UTF-8}" \
        PATH="/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/Library/Developer/CommandLineTools/usr/bin" \
    /bin/bash -c 'cd "$1" && exec ./run.sh --jitconfig "$2"' _ "$RUNNER_DIR" "$JITCONFIG"
rc=$?
printf '[macos-ci] RUNNER_EXIT_CODE=%s\n' "$rc"
exit "$rc"
EOF
    mcopy -i "$SEED_PART" "$tmp_test" ::/selftest.sh
    rm -f "$tmp_test"
    log "Synthesized CISEED:/selftest.sh (guest UTC clock sync + ephemeral runner launcher)"
fi

dd if="$SEED_PART" of="$SEED_IMG" bs=512 seek=2048 conv=notrunc status=none
rm -f "$SEED_PART"
chmod 0444 "$SEED_IMG"

# Clear sensitive JIT config from environment before execing QEMU.
unset ACTIONS_RUNNER_INPUT_JITCONFIG RUNNER_JITCONFIG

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
        export PVG_VULKAN_DISPLAY_REFRESH_HZ="${PVG_VULKAN_DISPLAY_REFRESH_HZ:-15}"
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
