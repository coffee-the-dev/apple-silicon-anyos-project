#!/usr/bin/env bash
# Export QEMU-ready golden artifacts from a finalized Virtualization.framework VM directory:
#   - disk.img (sparse copy of the 64 GiB raw image)
#   - aux.img (trimmed of VZ's leading 0x4000 / 16 KiB header -> exact 33554432 B = 32 MiB)
#   - AVPBooter.vmapple2.bin (paired from host Virtualization.framework)
#   - config.json (ECID base64 plist compatible with boot_nested_kvm.sh)
#   - checksums.sha512 (basename-only SHA-512 sums, written last)
#
# NEVER point --out inside any git repository!
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: export-artifacts.sh --vm-dir <dir> --out-dir <dir> [--avpbooter <path>]
EOF
}

VM_DIR=""
OUT_DIR=""
AVPBOOTER="/System/Library/Frameworks/Virtualization.framework/Versions/A/Resources/AVPBooter.vmapple2.bin"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --vm-dir) VM_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --avpbooter) AVPBOOTER="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$VM_DIR" && -n "$OUT_DIR" ]] || { usage >&2; exit 2; }
[[ -f "$VM_DIR/disk.img" && -f "$VM_DIR/aux.img" && -f "$VM_DIR/config.json" ]] || {
    echo "Missing disk.img, aux.img, or config.json in $VM_DIR" >&2; exit 1
}
[[ -f "$AVPBOOTER" ]] || { echo "Missing AVPBooter: $AVPBOOTER" >&2; exit 1; }

# Refuse exporting inside a git worktree
mkdir -p "$OUT_DIR"
if git -C "$OUT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "REFUSING to export Apple proprietary artifacts inside a git repository: $OUT_DIR" >&2
    exit 1
fi

# Verify config.json ECID parser compatibility with boot_nested_kvm.sh
ecid=$(python3 - "$VM_DIR/config.json" <<'PY'
import base64, json, plistlib, sys
encoded = json.load(open(sys.argv[1], encoding="utf-8"))["ecid"]
print(plistlib.loads(base64.b64decode(encoded))["ECID"])
PY
)
[[ "$ecid" =~ ^[0-9]+$ ]] || { echo "Invalid ECID parsed from config.json: $ecid" >&2; exit 1; }
echo "Verified config.json ECID: $ecid"

# Verify AVPBooter.vmapple2.bin has exactly one aligned 24000000 Hz timebase constant
python3 - "$AVPBOOTER" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
hits = [off for off in range(0, len(data)-3, 4) if struct.unpack_from("<I", data, off)[0] == 24000000]
assert len(hits) == 1, f"Expected 1 aligned 24000000 Hz constant in AVPBooter, found {len(hits)}: {hits}"
assert len(data) <= 0x100000, f"AVPBooter too large: {len(data)}"
print(f"Verified AVPBooter.vmapple2.bin ({len(data)} bytes, timebase constant at {hex(hits[0])})")
PY

rm -f "$OUT_DIR/disk.img" "$OUT_DIR/aux.img" "$OUT_DIR/AVPBooter.vmapple2.bin" "$OUT_DIR/config.json" "$OUT_DIR/checksums.sha512"

# APFS clonefile (instant, sparse-preserving) or regular copy across volumes
cp -c "$VM_DIR/disk.img" "$OUT_DIR/disk.img" 2>/dev/null || cp "$VM_DIR/disk.img" "$OUT_DIR/disk.img"
cp "$AVPBOOTER" "$OUT_DIR/AVPBooter.vmapple2.bin"
cp "$VM_DIR/config.json" "$OUT_DIR/config.json"

# Extract exact 32 MiB (33554432 B) HUFA payload from Virtualization.framework aux.img
# (VZ prepends a 0x4000 header and on macOS 27+ appends a trailing TCES/BANK/HKDT section).
python3 - "$VM_DIR/aux.img" "$OUT_DIR/aux.img" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
TARGET = 33554432  # 32 MiB
if len(data) == TARGET and data[:4] == b"HUFA":
    payload = data
    print("aux.img is already raw 32 MiB HUFA payload.")
elif len(data) >= 0x4000 + TARGET and data[0x4000:0x4004] == b"HUFA":
    payload = data[0x4000:0x4000 + TARGET]
    print(f"Extracted 32 MiB HUFA slice from VZ aux.img ({len(data)} -> {len(payload)} bytes, dropped 0x4000 header and {len(data) - 0x4000 - TARGET} trailing bytes).")
else:
    raise SystemExit(f"ERROR: Unexpected aux.img layout (size={len(data)}, head={data[:4]!r}, at_0x4000={data[0x4000:0x4004]!r})")
with open(dst, "wb") as f:
    f.write(payload)
PY

final_aux_size=$(stat -f%z "$OUT_DIR/aux.img")
[[ "$final_aux_size" -eq 33554432 ]] || { echo "ERROR: Trimmed aux.img size is $final_aux_size" >&2; exit 1; }

chmod 0444 "$OUT_DIR/disk.img" "$OUT_DIR/aux.img" "$OUT_DIR/AVPBooter.vmapple2.bin" "$OUT_DIR/config.json"

echo "Computing SHA-512 checksums..."
(
    cd "$OUT_DIR"
    python3 - <<'PY' > checksums.sha512.tmp
import hashlib
for name in ["disk.img", "aux.img", "AVPBooter.vmapple2.bin", "config.json"]:
    h = hashlib.sha512()
    with open(name, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    print(f"{h.hexdigest()}  {name}")
PY
    chmod 0444 checksums.sha512.tmp
    mv -f checksums.sha512.tmp checksums.sha512
)

cat "$OUT_DIR/checksums.sha512"
ls -lh "$OUT_DIR"
