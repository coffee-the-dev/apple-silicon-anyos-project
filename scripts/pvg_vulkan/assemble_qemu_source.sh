#!/usr/bin/env bash
# Assemble a complete, patched QEMU source tree in a build workdir from:
#   1. vendor/qemu-upstream/          (pinned upstream QEMU submodule)
#   2. vendor/keycodemapdb/           (pinned QEMU keycodemapdb subproject submodule)
#   3. vendor/pvg-vulkan/qemu-device/ (repository-owned PVG/HVF overlay files)
#   4. patches/qemu-upstream/*.patch  (ordered repository patch queue)
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/pvg_vulkan/assemble_qemu_source.sh <dest-qemu-dir>

Assembles a clean, patched QEMU source tree in <dest-qemu-dir> from the pinned
vendor/qemu-upstream and vendor/keycodemapdb submodules, overlays the
repository-owned device files in vendor/pvg-vulkan/qemu-device/, and applies
patches/qemu-upstream/*.patch in lexical order without modifying any submodule.

Environment:
  PVG_PROJECT_ROOT  Repository root (default: inferred from script location).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "assemble-qemu-source: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -ne 1 ]]; then
    usage >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=${PVG_PROJECT_ROOT:-$(cd -- "$script_dir/../.." && pwd)}
upstream="$repo_root/vendor/qemu-upstream"
keycodemapdb="$repo_root/vendor/keycodemapdb"
qemu_device="$repo_root/vendor/pvg-vulkan/qemu-device"
patches_dir="$repo_root/patches/qemu-upstream"
dest=$1

command -v rsync >/dev/null || {
    echo "assemble-qemu-source: rsync is required" >&2
    exit 2
}
command -v patch >/dev/null || {
    echo "assemble-qemu-source: patch is required" >&2
    exit 2
}

if [[ ! -f $upstream/configure || ! -f $upstream/target/arm/kvm.c || ! -f $upstream/plugins/core.c ]]; then
    echo "assemble-qemu-source: vendor/qemu-upstream submodule is not initialized" >&2
    echo "assemble-qemu-source: run 'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1'" >&2
    exit 2
fi
if [[ ! -f $keycodemapdb/tools/keymap-gen || ! -f $keycodemapdb/data/keymaps.csv ]]; then
    echo "assemble-qemu-source: vendor/keycodemapdb submodule is not initialized" >&2
    echo "assemble-qemu-source: run 'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1'" >&2
    exit 2
fi
if [[ ! -f $qemu_device/hw/display/pvg-vulkan-mmio.c ]]; then
    echo "assemble-qemu-source: missing QEMU device overlay directory: $qemu_device" >&2
    exit 2
fi

mkdir -p "$dest"
dest_real=$(cd -- "$dest" && pwd -P)
upstream_real=$(cd -- "$upstream" && pwd -P)
if [[ $dest_real == "$upstream_real" ]]; then
    echo "assemble-qemu-source: refusing to modify vendor/qemu-upstream submodule in-place: $dest_real" >&2
    exit 2
fi

# 1. Copy the pristine upstream QEMU source into <dest> (preserving <dest>/build/
#    for incremental rebuilds and stripping submodule .git metadata).
rsync -a --delete --exclude=/.git --exclude=/build/ "$upstream/" "$dest_real/"

# 2. Populate subprojects/keycodemapdb/ from the pinned submodule so QEMU's meson
#    configure works deterministically offline without downloading from gitlab.
mkdir -p "$dest_real/subprojects/keycodemapdb"
rsync -a --delete --exclude=/.git "$keycodemapdb/" "$dest_real/subprojects/keycodemapdb/"

# 3. Overlay repository-owned PVG display device and HVF entitlement files.
rsync -a "$qemu_device/" "$dest_real/"

# 4. Apply repository patches in deterministic lexical order with zero fuzz.
[[ -d $patches_dir ]] || {
    echo "assemble-qemu-source: patches directory missing: $patches_dir" >&2
    exit 1
}

shopt -s nullglob
LC_ALL=C patches=("$patches_dir"/*.patch)
if [[ ${#patches[@]} -eq 0 ]]; then
    echo "assemble-qemu-source: no patch files found in $patches_dir" >&2
    exit 1
fi

for patch_file in "${patches[@]}"; do
    patch_name=$(basename -- "$patch_file")
    echo "[assemble-qemu-source] applying: $patch_name"
    patch -d "$dest_real" -p1 -F 0 -f -N -V none < "$patch_file"
done

printf 'assemble-qemu-source: PASS dest=%s\n' "$dest_real"
