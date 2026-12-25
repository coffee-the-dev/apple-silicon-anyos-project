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

if [[ -n "$SELFTEST" ]]; then
    tmp_test="$SCRATCH_DIR/tmp/selftest.sh"
    printf '%s\n' "$SELFTEST" > "$tmp_test"
    mcopy -i "$SEED_PART" "$tmp_test" ::/selftest.sh
    rm -f "$tmp_test"
    log "Populated CISEED:/selftest.sh"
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
