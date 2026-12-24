#!/usr/bin/env bash
# End-to-end helper to build a fresh ARM64 macOS golden VM image (26.5.2 / 25F84 or 27.2.1 / 26B131)
# on an Apple Silicon Mac using Virtualization.framework (no Apple binaries stored in git).
#
# Usage:
#   ./build-golden-image.sh --work-dir /tmp/macos27-build --macos-version 27.2.1 --step install
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

MACOS_VERSION="26.5.2"
WORK_DIR=""
IPSW_PATH=""
DISK_GB=64
CPUS=6
RAM_GB=8
MAC_ADDR="52:54:00:76:61:70"
NFS_SERVER="${NFS_SERVER:-}"
NFS_SUBDIR=""
XCODE_APP=""
STEP="all"

usage() {
    cat <<EOF
Usage: $(basename "$0") --work-dir <dir> [options]

Options:
  --work-dir <dir>        Working directory OUTSIDE any git repository (required)
  --macos-version <ver>   Supported preset: 26.5.2 (25F84) or 27.2.1 (26B131) (default: 26.5.2)
  --ipsw <path>           Local UniversalMac IPSW (downloads preset URL if omitted)
  --disk-gb <N>           Sparse raw disk.img size in GiB (default: 64)
  --cpus <N>              vCPU count during install/build (default: 6)
  --ram-gb <N>            RAM in GiB during install/build (default: 8)
  --mac <addr>            Pinned VirtIO NIC MAC (default: 52:54:00:76:61:70)
  --nfs-server <host>     Cluster NFS server IP/host (required for --step stage; or set NFS_SERVER)
  --nfs-subdir <path>     NFS export subdir (default: macos-ci/macos26-golden or macos-ci/macos27-golden)
  --xcode-app <path>      Optional host Xcode.app path to share read-only and bake during provisioning
  --step <name>           One of: compile, install, export, stage, all (default: all)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --macos-version) MACOS_VERSION="$2"; shift 2 ;;
        --ipsw) IPSW_PATH="$2"; shift 2 ;;
        --disk-gb) DISK_GB="$2"; shift 2 ;;
        --cpus) CPUS="$2"; shift 2 ;;
        --ram-gb) RAM_GB="$2"; shift 2 ;;
        --mac) MAC_ADDR="$2"; shift 2 ;;
        --nfs-server) NFS_SERVER="$2"; shift 2 ;;
        --nfs-subdir) NFS_SUBDIR="$2"; shift 2 ;;
        --xcode-app) XCODE_APP="$2"; shift 2 ;;
        --step) STEP="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$MACOS_VERSION" in
    26.5.2|26)
        PRESET_NAME="UniversalMac_26.5.2_25F84_Restore.ipsw"
        PRESET_URL="https://updates.cdn-apple.com/2026SpringFCS/fullrestores/140-24263/B95838F0-6815-4F0B-A039-156526C081AD/UniversalMac_26.5.2_25F84_Restore.ipsw"
        PRESET_SHA256="065abd295a1a456a46c1155217eab92ee95816520ec9aeed83f249f074f68a04"
        DEFAULT_SUBDIR="macos-ci/macos26-golden"
        ;;
    27.2.1|27.2|27)
        PRESET_NAME="UniversalMac_27.2.1_26B131_Restore.ipsw"
        PRESET_URL="https://updates.cdn-apple.com/2026FallFCS/c202a724-db7e-4d56-917b-110aa0226507/UniversalMac_27.2.1_26B131_Restore.ipsw"
        PRESET_SHA256="233e85a09887579d47d0b195e7db72be7f204261059c6946f719acf6b300814f"
        DEFAULT_SUBDIR="macos-ci/macos27-golden"
        if [[ "$DISK_GB" -eq 64 && -n "$XCODE_APP" ]]; then
            DISK_GB=80
        fi
        ;;
    *)
        echo "Unsupported --macos-version '$MACOS_VERSION' (expected 26.5.2 or 27.2.1)" >&2
        exit 2
        ;;
esac

NFS_SUBDIR="${NFS_SUBDIR:-$DEFAULT_SUBDIR}"

[[ -n "$WORK_DIR" ]] || { usage >&2; exit 2; }
[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || {
    echo "Must run on an Apple Silicon Mac (Darwin arm64)." >&2; exit 1
}

mkdir -p "$WORK_DIR"
if git -C "$WORK_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "REFUSING to use a work directory inside a git repository: $WORK_DIR" >&2
    exit 1
fi

BIN="$WORK_DIR/vmapple-vm"
VM_DIR="$WORK_DIR/vm"
OUT_DIR="$WORK_DIR/golden-artifacts"

compile_tool() {
    echo "=== Compiling and signing vmapple-vm (Virtualization.framework) ==="
    swiftc -O -framework Virtualization -framework Vision -framework AppKit \
        "$SCRIPT_DIR/vmapple-vm.swift" -o "$BIN"
    codesign --sign - --entitlements "$SCRIPT_DIR/vz.entitlements" --force "$BIN"
}

install_vm() {
    [[ -x "$BIN" ]] || compile_tool
    if [[ -z "$IPSW_PATH" ]]; then
        IPSW_PATH="$WORK_DIR/$PRESET_NAME"
        if [[ ! -f "$IPSW_PATH" ]]; then
            echo "=== Downloading official macOS $MACOS_VERSION IPSW ($PRESET_NAME) ==="
            curl -fL --retry 5 --retry-delay 3 -C - -o "$IPSW_PATH" "$PRESET_URL"
        fi
        echo "=== Verifying IPSW SHA-256 ==="
        actual=$(python3 - "$IPSW_PATH" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
        h.update(ch)
print(h.hexdigest())
PY
)
        [[ "$actual" == "$PRESET_SHA256" ]] || {
            echo "IPSW SHA-256 mismatch: got $actual expected $PRESET_SHA256" >&2; exit 1
        }
    fi
    "$BIN" install \
        --ipsw "$IPSW_PATH" \
        --dir "$VM_DIR" \
        --disk-gb "$DISK_GB" \
        --cpus "$CPUS" \
        --ram-gb "$RAM_GB" \
        --mac "$MAC_ADDR"
    echo ""
    echo "Base install complete in $VM_DIR."
    echo "Next steps (see README.md for VNC automation via vnc_ctl.py):"
    echo "  1. Boot VM with --vnc-port 5905, complete Setup Assistant creating admin user 'runner' (decline FileVault)."
    echo "  2. Shut down and boot with --recovery --vnc-port 5905, open Utilities -> Terminal, run 'csrutil disable', then 'shutdown -h now'."
    echo "  3. Boot VM normally with --share <staging>:staging${XCODE_APP:+ --share \"$XCODE_APP:xcodeapp:ro\"}, run 'provision-guest.sh' as root (set XCODE_APP_SRC=/var/tmp/xcodeapp when baking Xcode.app)."
    echo "  4. Export QEMU-ready golden artifacts: $0 --work-dir $WORK_DIR --macos-version $MACOS_VERSION --step export"
    echo "  5. Stage to cluster NFS: $0 --work-dir $WORK_DIR --macos-version $MACOS_VERSION --nfs-server <NFS_IP> --step stage"
}

case "$STEP" in
    compile)
        compile_tool
        ;;
    install)
        install_vm
        ;;
    export)
        "$SCRIPT_DIR/export-artifacts.sh" --vm-dir "$VM_DIR" --out-dir "$OUT_DIR"
        ;;
    stage)
        [[ -n "$NFS_SERVER" ]] || { echo "ERROR: --nfs-server (or NFS_SERVER env) is required for --step stage" >&2; exit 2; }
        "$SCRIPT_DIR/stage-to-nfs.sh" --artifacts-dir "$OUT_DIR" --nfs-server "$NFS_SERVER" --subdir "$NFS_SUBDIR"
        ;;
    all)
        compile_tool
        install_vm
        ;;
    *)
        echo "Unknown step: $STEP" >&2
        exit 2
        ;;
esac
