#!/usr/bin/env bash
# Create a 16 MiB MBR-partitioned FAT volume labeled CISEED on macOS (matching
# the QEMU runner's CISEED contract: root files `selftest.sh` and/or `jitconfig`).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: make-ciseed.sh --out <seed.img> [--selftest <file>] [--jitconfig <file>] [--size-mb 16]
EOF
}

OUT=""
SELFTEST=""
JITCONFIG=""
SIZE_MB=16

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --selftest) SELFTEST="$2"; shift 2 ;;
        --jitconfig) JITCONFIG="$2"; shift 2 ;;
        --size-mb) SIZE_MB="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$OUT" ]] || { usage >&2; exit 2; }
[[ -n "$SELFTEST" || -n "$JITCONFIG" ]] || { echo "Provide --selftest and/or --jitconfig" >&2; exit 2; }

rm -f "$OUT"
dd if=/dev/zero of="$OUT" bs=1m count="$SIZE_MB" status=none

DEV=""
MNT=""
cleanup() {
    if [[ -n "$DEV" ]]; then
        hdiutil detach "$DEV" -force >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

DEV=$(hdiutil attach -imagekey diskimage-class=CRawDiskImage -nomount "$OUT" | awk '{print $1; exit}')
[[ -n "$DEV" ]] || { echo "Failed to attach raw image $OUT" >&2; exit 1; }

# MBR partition table with single FAT16 (MS-DOS) partition labeled CISEED
diskutil eraseDisk MS-DOS CISEED MBRFormat "$DEV" >/dev/null

PART="${DEV}s1"
MNT=$(diskutil info "$PART" | awk -F': *' '/Mount Point:/{print $2; exit}')
if [[ -z "$MNT" || ! -d "$MNT" ]]; then
    diskutil mount "$PART" >/dev/null
    MNT=$(diskutil info "$PART" | awk -F': *' '/Mount Point:/{print $2; exit}')
fi
[[ -n "$MNT" && -d "$MNT" ]] || { echo "Failed to mount $PART" >&2; exit 1; }

if [[ -n "$SELFTEST" ]]; then
    cp "$SELFTEST" "$MNT/selftest.sh"
fi
if [[ -n "$JITCONFIG" ]]; then
    cp "$JITCONFIG" "$MNT/jitconfig"
fi

sync
ls -la "$MNT"
diskutil unmount "$PART" >/dev/null
hdiutil detach "$DEV" >/dev/null
DEV=""
echo "Created CISEED image: $OUT"
