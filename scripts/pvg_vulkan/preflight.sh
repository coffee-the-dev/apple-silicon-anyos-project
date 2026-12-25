#!/usr/bin/env bash
# Verify the repository-owned PVG-to-Vulkan source, submodules, and patch queues.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/pvg_vulkan/preflight.sh

Validates the repository-owned PVG/Vulkan crate, pinned upstream submodules
(QEMU, keycodemapdb, metal2vulkan), and ordered patch queues without modifying
any tracked files.

Environment:
  PVG_VULKAN_CARGO_CHECK=1  Also assemble metal2vulkan into a temp dir and run
                            the Linux Vulkan Rust cargo check.
EOF
}

if [[ ${1:-} == '--help' ]]; then
    usage
    exit 0
fi
if [[ $# -ne 0 ]]; then
    usage >&2
    exit 2
fi

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
pvg="$repo_root/vendor/pvg-vulkan"
qemu_device="$pvg/qemu-device"
qemu_upstream="$repo_root/vendor/qemu-upstream"
keycodemapdb="$repo_root/vendor/keycodemapdb"
m2v_upstream="$repo_root/vendor/metal2vulkan-upstream"
qemu_patches_dir="$repo_root/patches/qemu-upstream"
m2v_patches_dir="$repo_root/patches/metal2vulkan"

require_file() {
    [[ -f $1 ]] || {
        echo "preflight: required source missing: $1" >&2
        exit 1
    }
}
require() {
    local needle=$1 file=$2
    grep -Fq -- "$needle" "$file" || {
        echo "preflight: expected seam missing: $needle ($file)" >&2
        exit 1
    }
}

if [[ ! -f $qemu_upstream/configure || ! -f $qemu_upstream/target/arm/kvm.c || ! -f $qemu_upstream/plugins/core.c ]]; then
    echo "preflight: upstream QEMU submodule is not initialized: $qemu_upstream" >&2
    echo "preflight: run 'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1'" >&2
    exit 1
fi
if [[ ! -f $keycodemapdb/tools/keymap-gen || ! -f $keycodemapdb/data/keymaps.csv ]]; then
    echo "preflight: keycodemapdb submodule is not initialized: $keycodemapdb" >&2
    echo "preflight: run 'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1'" >&2
    exit 1
fi
if [[ ! -f $m2v_upstream/Cargo.toml || ! -f $m2v_upstream/src/lib.rs ]]; then
    echo "preflight: upstream metal2vulkan submodule is not initialized: $m2v_upstream" >&2
    echo "preflight: run 'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1'" >&2
    exit 1
fi

for pdir in "$qemu_patches_dir" "$m2v_patches_dir"; do
    [[ -d $pdir ]] || {
        echo "preflight: required patches directory missing: $pdir" >&2
        exit 1
    }
    shopt -s nullglob
    patch_files=("$pdir"/*.patch)
    if [[ ${#patch_files[@]} -eq 0 ]]; then
        echo "preflight: no patches found in $pdir" >&2
        exit 1
    fi
done

require_file "$pvg/Cargo.toml"
require_file "$pvg/LICENSE"
require_file "$m2v_upstream/Cargo.toml"
require_file "$m2v_upstream/LICENSE"
require_file "$qemu_upstream/configure"
require_file "$qemu_upstream/LICENSE"
require_file "$qemu_upstream/dump/Kconfig"
require_file "$qemu_upstream/include/hw/firmware/smbios.h"
require_file "$qemu_upstream/ui/icons/qemu_16x16.png"
require_file "$qemu_device/hw/display/pvg-vulkan-mmio.c"
require_file "$qemu_device/hw/display/pvg-vulkan-pci.c"
require_file "$qemu_device/hw/display/pvg-vulkan-dirty.c"
require_file "$qemu_device/hw/display/pvg-vulkan-dirty.h"
require_file "$qemu_device/hw/display/pvg-vulkan-shim.c"
require_file "$qemu_device/hw/display/pvg-vulkan-shim.h"
require_file "$qemu_device/accel/hvf/entitlements-private.plist"

require 'backend-vulkan' "$pvg/crates/pvg-vulkan/Cargo.toml"
require 'path = "../../../metal2vulkan"' "$pvg/crates/pvg-vulkan/Cargo.toml"
require 'MTL_FORMAT_RG16_UINT: u16 = 0x3f' "$pvg/crates/pvg-vulkan/src/contract/pixel_format.rs"
require 'TexelLayout::Rg16Uint => vk::Format::R16G16_UINT' "$pvg/crates/pvg-vulkan/src/backend/vulkan/translate/pixel.rs"
require 'draw_pipeline_descriptor_bytes' "$pvg/crates/pvg-vulkan/src/runtime/draw/mod.rs"
require 'PVG_VULKAN_TAHOE_ORACLE_CAPS_AB' "$pvg/crates/pvg-vulkan/src/runtime/drain/mod.rs"
require 'pvg-vulkan-mmio' "$qemu_device/hw/display/pvg-vulkan-mmio.c"
require 'vmapple' "$qemu_upstream/hw/vmapple/vmapple.c"

if [[ ${PVG_VULKAN_CARGO_CHECK:-0} == 1 ]]; then
    check_tmp=$(mktemp -d)
    trap 'rm -rf "$check_tmp"' EXIT
    rsync -a --exclude=/target/ --exclude=/vendor/qemu/ "$pvg/" "$check_tmp/pvg-vulkan/"
    PVG_PROJECT_ROOT="$repo_root" bash "$repo_root/scripts/pvg_vulkan/assemble_metal2vulkan_source.sh" "$check_tmp/metal2vulkan"
    (
        cd "$check_tmp/pvg-vulkan"
        cargo check -p pvg-vulkan --no-default-features --features backend-vulkan,host-window
    )
fi

printf 'preflight: PASS repository-owned PVG/Vulkan source and upstream submodules\n'
