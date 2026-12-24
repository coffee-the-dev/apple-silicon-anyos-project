#!/usr/bin/env bash
# Assemble a complete, patched QEMU source tree in a build workdir by
# overlaying ONLY the omitted upstream files (target/ and 9 core.{c,h} files)
# from the pinned vendor/qemu-upstream submodule onto a copy of
# vendor/pvg-vulkan/vendor/qemu/, then applying patches/qemu-upstream/*.patch.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/pvg_vulkan/assemble_qemu_source.sh [--allow-in-place] <dest-qemu-dir>

Overlays missing target/ and core.{c,h} files from vendor/qemu-upstream into
<dest-qemu-dir> without overwriting any files already present in
vendor/pvg-vulkan/vendor/qemu/, then applies patches/qemu-upstream/*.patch.

Environment:
  PVG_PROJECT_ROOT  Repository root (default: inferred from script location).
EOF
}

allow_in_place=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --allow-in-place)
            allow_in_place=1
            shift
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
patches_dir="$repo_root/patches/qemu-upstream"
dest=$1

[[ -d $dest && -f $dest/configure ]] || {
    echo "assemble-qemu-source: destination is not a QEMU source directory: $dest" >&2
    exit 2
}

dest_real=$(cd -- "$dest" && pwd -P)
repo_qemu_real=$(cd -- "$repo_root/vendor/pvg-vulkan/vendor/qemu" && pwd -P)
if [[ $allow_in_place != 1 && -e $repo_root/.git && $dest_real == "$repo_qemu_real" ]]; then
    echo "assemble-qemu-source: refusing to modify tracked git tree in-place: $dest_real" >&2
    echo "assemble-qemu-source: copy vendor/pvg-vulkan/ to a build workdir first (or pass --allow-in-place)" >&2
    exit 2
fi

command -v rsync >/dev/null || {
    echo "assemble-qemu-source: rsync is required" >&2
    exit 2
}
command -v patch >/dev/null || {
    echo "assemble-qemu-source: patch is required" >&2
    exit 2
}

if [[ ! -f $upstream/target/arm/kvm.c || ! -f $upstream/plugins/core.c ]]; then
    echo "assemble-qemu-source: vendor/qemu-upstream submodule is not initialized" >&2
    echo "assemble-qemu-source: run 'git submodule update --init --depth 1'" >&2
    exit 2
fi

# 1. Overlay target/ from vendor/qemu-upstream without overwriting any files
#    already present in vendor/pvg-vulkan/vendor/qemu/.
mkdir -p "$dest_real/target"
rsync -a --ignore-existing "$upstream/target/" "$dest_real/target/"

# 2. Overlay the 9 upstream core.{c,h} files omitted by the original unanchored
#    .gitignore rule, again never overwriting files already present in $dest.
omitted_core_files=(
    hw/acpi/core.c
    hw/cpu/core.c
    hw/i2c/core.c
    hw/i3c/core.c
    hw/ide/core.c
    hw/sd/core.c
    hw/usb/core.c
    include/hw/cpu/core.h
    plugins/core.c
)
for rel in "${omitted_core_files[@]}"; do
    src="$upstream/$rel"
    dst="$dest_real/$rel"
    [[ -f $src ]] || {
        echo "assemble-qemu-source: missing upstream file: $src" >&2
        exit 1
    }
    if [[ ! -e $dst ]]; then
        mkdir -p "$(dirname -- "$dst")"
        cp -p "$src" "$dst"
    fi
done

# 3. Apply repository patches for submodule-sourced files in deterministic order.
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
    if patch -d "$dest_real" -p1 -R -f --dry-run -r /dev/null < "$patch_file" >/dev/null 2>&1; then
        echo "[assemble-qemu-source] already applied: $patch_name"
    else
        echo "[assemble-qemu-source] applying: $patch_name"
        patch -d "$dest_real" -p1 -f -N -V none < "$patch_file"
    fi
done

printf 'assemble-qemu-source: PASS dest=%s\n' "$dest_real"
