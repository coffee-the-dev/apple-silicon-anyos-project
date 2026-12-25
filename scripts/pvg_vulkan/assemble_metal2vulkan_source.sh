#!/usr/bin/env bash
# Assemble a patched metal2vulkan source tree in a build workdir from:
#   1. vendor/metal2vulkan-upstream/  (pinned steelbrain/metal2vulkan submodule)
#   2. patches/metal2vulkan/*.patch   (ordered repository patch queue)
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/pvg_vulkan/assemble_metal2vulkan_source.sh <dest-metal2vulkan-dir>

Copies the pinned vendor/metal2vulkan-upstream submodule into
<dest-metal2vulkan-dir> (excluding .git, target/, and unused validation corpus
LFS ledgers) and applies patches/metal2vulkan/*.patch in lexical order without
modifying the submodule worktree.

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
            echo "assemble-metal2vulkan-source: unknown option: $1" >&2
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
upstream="$repo_root/vendor/metal2vulkan-upstream"
patches_dir="$repo_root/patches/metal2vulkan"
dest=$1

command -v rsync >/dev/null || {
    echo "assemble-metal2vulkan-source: rsync is required" >&2
    exit 2
}
command -v patch >/dev/null || {
    echo "assemble-metal2vulkan-source: patch is required" >&2
    exit 2
}

if [[ ! -f $upstream/Cargo.toml || ! -f $upstream/src/lib.rs ]]; then
    echo "assemble-metal2vulkan-source: vendor/metal2vulkan-upstream submodule is not initialized" >&2
    echo "assemble-metal2vulkan-source: run 'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1'" >&2
    exit 2
fi

mkdir -p "$dest"
dest_real=$(cd -- "$dest" && pwd -P)
upstream_real=$(cd -- "$upstream" && pwd -P)
if [[ $dest_real == "$upstream_real" ]]; then
    echo "assemble-metal2vulkan-source: refusing to modify vendor/metal2vulkan-upstream submodule in-place: $dest_real" >&2
    exit 2
fi

# Copy upstream metal2vulkan while preserving any incremental target/ directory
# and skipping unused validation corpus LFS files (~542 MiB when smudged).
rsync -a --delete \
    --exclude=/.git \
    --exclude=/target/ \
    --exclude='/validation/corpus/*.jsonl' \
    "$upstream/" "$dest_real/"

[[ -d $patches_dir ]] || {
    echo "assemble-metal2vulkan-source: patches directory missing: $patches_dir" >&2
    exit 1
}

shopt -s nullglob
LC_ALL=C patches=("$patches_dir"/*.patch)
if [[ ${#patches[@]} -eq 0 ]]; then
    echo "assemble-metal2vulkan-source: no patch files found in $patches_dir" >&2
    exit 1
fi

for patch_file in "${patches[@]}"; do
    patch_name=$(basename -- "$patch_file")
    echo "[assemble-metal2vulkan-source] applying: $patch_name"
    patch -d "$dest_real" -p1 -F 0 -f -N -V none < "$patch_file"
done

printf 'assemble-metal2vulkan-source: PASS dest=%s\n' "$dest_real"
