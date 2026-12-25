# syntax=docker/dockerfile:1.7
# Multi-stage ARM64 container image for running ephemeral headless macOS 26
# build VMs on Talos Linux / DGX Spark (64 KiB host pages, unprivileged KVM).
#
# Build:
#   GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1
#   docker buildx build --platform linux/arm64 -t ghcr.io/coffee-the-dev/macos-qemu-runner:v0.3.1-metal .
#
# Contains ZERO Apple proprietary binaries, firmware, or disk images.

FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    PATH=/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
      binutils \
      build-essential \
      ca-certificates \
      clang \
      curl \
      git \
      libfdt-dev \
      libglib2.0-dev \
      libpixman-1-dev \
      libslirp-dev \
      libssl-dev \
      nettle-dev \
      ninja-build \
      patch \
      pkg-config \
      python3 \
      python3-venv \
      rsync \
      zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Install stable Rust toolchain for building pvg-vulkan + metal2vulkan staticlib.
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable \
    && rustc --version && cargo --version

WORKDIR /src
COPY patches/ /src/patches/
COPY scripts/ /src/scripts/
COPY vendor/ /src/vendor/

# Validate all repository seams and submodules, then assemble the complete
# patched QEMU and metal2vulkan source trees from pinned upstream submodules
# plus patches/{qemu-upstream,metal2vulkan}/ and vendor/pvg-vulkan/qemu-device/.
RUN bash /src/scripts/pvg_vulkan/preflight.sh && \
    bash /src/scripts/pvg_vulkan/assemble_qemu_source.sh /src/vendor/pvg-vulkan/vendor/qemu && \
    bash /src/scripts/pvg_vulkan/assemble_metal2vulkan_source.sh /src/vendor/metal2vulkan && \
    rm -rf /src/vendor/qemu-upstream /src/vendor/keycodemapdb /src/vendor/metal2vulkan-upstream

# Build patched qemu-system-aarch64 (KVM + vmapple + pvg-vulkan/vulkan + slirp)
# plus qemu-img and qemu-nbd tools for CoW overlay creation & cache serving.
RUN --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/opt/cargo/git \
    cd /src/vendor/pvg-vulkan && \
    QEMU_ENABLE_TOOLS=1 \
    QEMU_ENABLE_SLIRP=1 \
    QEMU_BUILD_NO_KVM_CHECK=1 \
    scripts/qemu-build/qemu-build.sh --target aarch64 --backend vulkan

# Stage binaries and verify 64 KiB ELF LOAD segment alignment + libnettle/libslirp linkage.
RUN <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
install -d /opt/qemu/bin /opt/qemu/share/qemu
install -m 0755 \
  /src/vendor/pvg-vulkan/vendor/qemu/build/qemu-system-aarch64 \
  /src/vendor/pvg-vulkan/vendor/qemu/build/qemu-img \
  /src/vendor/pvg-vulkan/vendor/qemu/build/qemu-nbd \
  /opt/qemu/bin/
strip --strip-unneeded /opt/qemu/bin/qemu-system-aarch64 \
  /opt/qemu/bin/qemu-img /opt/qemu/bin/qemu-nbd
ldd /opt/qemu/bin/qemu-system-aarch64 | grep 'libnettle' >/dev/null
ldd /opt/qemu/bin/qemu-system-aarch64 | grep 'libslirp' >/dev/null
python3 - <<'PY'
import subprocess
bins = ["/opt/qemu/bin/qemu-system-aarch64", "/opt/qemu/bin/qemu-img", "/opt/qemu/bin/qemu-nbd"]
for b in bins:
    out = subprocess.check_output(["readelf", "-lW", b], text=True)
    loads = [line.split()[-1] for line in out.splitlines() if line.strip().startswith("LOAD")]
    assert loads, f"No LOAD segments in {b}"
    for a in loads:
        assert int(a, 0) >= 0x10000, f"{b}: LOAD align {a} < 0x10000"
    print(f"PASS: {b} ({len(loads)} LOAD segments, aligns={loads})")
PY
/opt/qemu/bin/qemu-system-aarch64 -accel help | grep -qi kvm
/opt/qemu/bin/qemu-system-aarch64 -M help | grep -qi vmapple
/opt/qemu/bin/qemu-system-aarch64 -device vmapple-virtio-blk-pci,help >/dev/null
EOF


FROM ubuntu:24.04 AS runtime

LABEL org.opencontainers.image.source="https://github.com/coffee-the-dev/apple-silicon-anyos-project" \
      org.opencontainers.image.description="Headless ARM64 QEMU/KVM vmapple runner for ephemeral macOS 26 CI VMs (no Apple binaries)" \
      org.opencontainers.image.licenses="GPL-2.0-or-later"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      binutils \
      ca-certificates \
      curl \
      dosfstools \
      fdisk \
      libegl1 \
      libfdt1 \
      libglib2.0-0t64 \
      libnettle8t64 \
      libpixman-1-0 \
      libslirp0 \
      libvulkan1 \
      libx11-6 \
      libxext6 \
      llvm \
      mesa-vulkan-drivers \
      mtools \
      passt \
      python3 \
      qemu-system-data \
      spirv-tools \
      util-linux \
      vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

# Ensure unversioned llvm-dis is on PATH for metal2vulkan shader translation.
RUN if ! command -v llvm-dis >/dev/null 2>&1; then \
      for d in /usr/lib/llvm-*/bin; do \
        if [ -x "$d/llvm-dis" ]; then \
          ln -s "$d/llvm-dis" /usr/local/bin/llvm-dis; \
          break; \
        fi; \
      done; \
    fi && \
    command -v llvm-dis >/dev/null && \
    command -v spirv-val >/dev/null

COPY --from=builder /opt/qemu/ /opt/qemu/
RUN ln -s /opt/qemu/bin/qemu-system-aarch64 /usr/local/bin/qemu-system-aarch64 && \
    ln -s /opt/qemu/bin/qemu-img /usr/local/bin/qemu-img && \
    ln -s /opt/qemu/bin/qemu-nbd /usr/local/bin/qemu-nbd

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

# Verify runtime ELF linkage and 64 KiB LOAD alignment on binaries + all linked libs.
RUN <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import os, re, subprocess
bins = [
    "/opt/qemu/bin/qemu-system-aarch64",
    "/opt/qemu/bin/qemu-img",
    "/opt/qemu/bin/qemu-nbd",
    "/usr/bin/vulkaninfo",
]
extra_libs = [
    "/usr/lib/aarch64-linux-gnu/libEGL.so.1",
    "/usr/lib/aarch64-linux-gnu/libX11.so.6",
    "/usr/lib/aarch64-linux-gnu/libXext.so.6",
]
checked = set()
for b in bins + extra_libs:
    ldd = subprocess.check_output(["ldd", b], text=True)
    assert "not found" not in ldd, f"Missing lib for {b}:\n{ldd}"
    targets = [b] + re.findall(r"=>\s+(/\S+)", ldd)
    for t in targets:
        real = os.path.realpath(t)
        if real in checked:
            continue
        checked.add(real)
        out = subprocess.check_output(["readelf", "-lW", real], text=True)
        loads = [line.split()[-1] for line in out.splitlines() if line.strip().startswith("LOAD")]
        assert loads, f"No LOAD segments in {real}"
        for a in loads:
            assert int(a, 0) >= 0x10000, f"{real}: LOAD align {a} < 0x10000"
print(f"PASS: verified 64 KiB ELF LOAD alignment on {len(checked)} binaries/libraries")
PY
/opt/qemu/bin/qemu-system-aarch64 --version
/opt/qemu/bin/qemu-img --version
/opt/qemu/bin/qemu-nbd --version
EOF

# Non-root runner identity (UID/GID 10001) for restricted PSA pods.
RUN groupadd --gid 10001 runner && \
    useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin runner && \
    install -d -o 10001 -g 10001 -m 0755 /scratch

USER 10001:10001
WORKDIR /scratch
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
