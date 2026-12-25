# macOS 26 / 27 virtual machine on non-Apple ARM64 (QEMU/KVM + Metal-to-Vulkan)

This repository is an end-to-end QEMU/KVM + paravirtual Metal-to-Vulkan stack
for running **arm64 macOS 26 (Tahoe) and macOS 27** guests on non-Apple ARM64
Linux hosts—including **64 KiB host-page NVIDIA DGX Spark (GB10) / Talos
Kubernetes** CI nodes and Google Cloud Axion bare metal.

> **Upstream lineage:** Forked from
> [`medfa12/apple-silicon-anyos-project`](https://github.com/medfa12/apple-silicon-anyos-project)
> and built on upstream open-source work by **Anees Iqbal (`steelbrain`)**
> ([`metal2vulkan`](https://github.com/steelbrain/metal2vulkan),
> [`reims-vgpu`](https://github.com/steelbrain/reims-vgpu),
> [`qemu-reims-vgpu`](https://github.com/steelbrain/qemu-reims-vgpu)) and the
> **QEMU Project** ([`qemu/qemu`](https://github.com/qemu/qemu)). See
> [Credits & Upstream Attribution](#credits--upstream-attribution) below.

The guest is unchanged: there is no replacement macOS graphics driver and no
custom kext to install. The stack adapts QEMU and Linux KVM to XNU's
assumptions, then runs macOS's built-in `AppleParavirtGPU` driver and translates
its Metal command streams and AIR shaders to Vulkan (hardware NVIDIA Vulkan ICD
or Mesa lavapipe).

No Apple software is included. You must supply your own licensed macOS image,
firmware (`AVPBooter.vmapple2.bin`), AUX/NVRAM state, and VM identity files.

## What this fork adds

Building on `medfa12/apple-silicon-anyos-project` (`59fd73a`), this fork adds:

- **64 KiB host-page & Talos Kubernetes ARM64 CI runner support**
  ([`docs/kubernetes-spark-ci.md`](docs/kubernetes-spark-ci.md)):
  - 64 KiB-aligned `vmapple` RAM/ROM/GICv3 slots and `qemu_real_host_page_size()`
    dirty-log alignment for NVIDIA DGX Spark (GB10, `7.3.10-talos-64k`).
  - Automatic PSCI 1.1 capping on Linux 6.13+/7.x hosts, host `CNTFRQ_EL0`
    propagation + synchronous ADT `timebase-frequency` patching, `KVM_EXIT_ARM_NISV`
    GICv3 handling, dynamic `bdif` disk sizing, and ascending PCI capability
    chaining (`x-ascending-capabilities=on`) for **macOS 26.5.2 (`25F84`)** and
    **macOS 27.2.1 (`26B131`)**.
  - Containerized multi-stage ARM64 runner (`Dockerfile`, `docker/entrypoint.sh`)
    compatible with `restricted` Pod Security Admission (UID `10001`, read-only
    rootfs, P-core `taskset` pinning, NBD/HTTP CoW overlays, `CISEED` ephemeral
    GitHub Actions runner bootstrap) plus reproducible macOS golden-image scripts
    (`scripts/golden-image/`).
- **Hardware NVIDIA Vulkan (Blackwell) & Metal compute acceleration**:
  - Automatic Vulkan ICD selection (`nvidia_icd.json` with lavapipe fallback),
    headless PVG Vulkan controls, GPU compute buffer residency/witness cache,
    off-lock pipeline prewarming, and synchronous dirty-page harvesting.
  - `metal2vulkan` SPIR-V lowering fixes preserving FP16 denorms / `NoContraction`
    semantics and promoting small immutable constant arrays to workgroup memory.
  - Fast ARM64 KVM boot (~30s cold boot to userland) via single-register HVC
    fast-paths, realistic `CCSIDR_EL1` cache geometry, and parallelized cache
    fetching.
- **Un-vendored submodules + clean patch queues**:
  - Upstream QEMU (`vendor/qemu-upstream`), `keycodemapdb`
    (`vendor/keycodemapdb`), and `steelbrain/metal2vulkan`
    (`vendor/metal2vulkan-upstream`) are pinned as shallow Git submodules with
    auditable patch queues under `patches/` instead of vendoring multi-million-line
    upstream copies (and fixing the broken Git LFS checkout failure from the
    original vendored `metal2vulkan` corpus).

## What the stack solves

Before macOS can boot or draw anything on a non-Apple ARM64 KVM host, the
machine and CPU layer must bridge Apple Silicon assumptions that upstream QEMU
`vmapple` does not handle:

- AVPBooter-to-XNU firmware, DeviceTree (`ADT`), and memory handoff;
- Apple vendor hypercalls (`0xC1000000..+0x100`) via `KVM_ARM_VM_SMCCC_FILTER`;
- privileged instruction, debug-exception, and `CCSIDR_EL1` compatibility
  expected by XNU;
- pointer-authentication (PAC) key sharing across secondary vCPUs on
  `PSCI_0_2_FN64_CPU_ON`;
- `KVM_EXIT_ARM_NISV` emulation for GICv3 accesses KVM cannot decode directly;
- host timer-frequency adaptation (`CNTFRQ_EL0`) and PMU configuration;
- `vmapple` storage (`bdif`), NVRAM (`aux`), AES completion IRQ, PCI, UART, and
  RTC devices.

On the graphics side, because Apple's private `ParavirtualizedGraphics.framework`
only exists on macOS hosts, the paravirtual GPU stack supplies the host side:

1. QEMU `pvg-vulkan-mmio` / `pvg-vulkan-pci` devices speaking to macOS's
   built-in `AppleParavirtGPU` driver;
2. resource, paging, and command-queue decoding (`vendor/pvg-vulkan/`);
3. Metal AIR → SPIR-V shader translation (`vendor/metal2vulkan-upstream/` +
   `patches/metal2vulkan/`);
4. Vulkan render, compute, tile, depth/stencil, texture, synchronization, and
   presentation execution (hardware Vulkan ICD or Mesa lavapipe);
5. completion stamps, display interrupts, and optional QEMU VNC surface.

```text
Apple AVPBooter + user-supplied VM identity
        |
QEMU vmapple + ARM64 KVM/device patches (vendor/qemu-upstream + patches/qemu-upstream)
        |
Linux KVM on non-Apple ARM64 (DGX Spark 64 KiB / Axion 4 KiB)
        |
macOS 26 / 27 kernel, drivers, launchd, and userland
        |
AppleParavirtGPU.kext (built into macOS)
        |
pvg-vulkan QEMU device (vendor/pvg-vulkan/qemu-device)
        |
PVG decoder, resource manager & Vulkan engine (vendor/pvg-vulkan/crates)
        |
Metal AIR -> SPIR-V translator (vendor/metal2vulkan-upstream + patches/metal2vulkan)
        |
Host Vulkan ICD (NVIDIA hardware Vulkan or Mesa lavapipe)
```

## What you must supply

The repository deliberately excludes all Apple-proprietary inputs:

| Input | What it is | How to obtain it |
|---|---|---|
| `AVPBooter.vmapple2.bin` | Apple's arm64 VM booter | Copy from `/System/Library/Frameworks/Virtualization.framework/Versions/A/Resources/` on an Apple Silicon Mac you control. |
| `disk.img` | Installed arm64 macOS system disk | Create from a UniversalMac IPSW you are licensed to use (see [`scripts/golden-image/README.md`](scripts/golden-image/README.md) or Apple's `Virtualization.framework`). |
| `aux.img` | Paired 32 MiB raw `HUFA` AUX/NVRAM state | Extracted from the same VM's `VZMacAuxiliaryStorage`. Never mix across disks. |
| `config.json` | VM identity containing the ECID | Keep with the VM (or pass numeric `MACOS_ECID`). |

Do not publish or redistribute any Apple firmware, disk images, or VM identity
files.

## Clone & Initialize Submodules

Clone the repository and fetch the three pinned shallow upstream submodules
(`GIT_LFS_SKIP_SMUDGE=1` avoids downloading ~542 MiB of unused offline
`metal2vulkan` validation corpus ledgers):

```bash
git clone https://github.com/coffee-the-dev/apple-silicon-anyos-project.git
cd apple-silicon-anyos-project
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1
```

## Build

### Option A: Containerized ARM64 CI Runner (DGX Spark / Talos Kubernetes)

See [`docs/kubernetes-spark-ci.md`](docs/kubernetes-spark-ci.md) for the full
DGX Spark (64 KiB) / Talos Kubernetes deployment guide. To build the ARM64
runner image locally:

```bash
docker buildx build --platform linux/arm64 \
  -t ghcr.io/coffee-the-dev/macos-qemu-runner:local .
```

The `Dockerfile` validates all submodules (`scripts/pvg_vulkan/preflight.sh`),
assembles patched QEMU (`scripts/pvg_vulkan/assemble_qemu_source.sh`) and
`metal2vulkan` (`scripts/pvg_vulkan/assemble_metal2vulkan_source.sh`) trees,
compiles `qemu-system-aarch64`, `qemu-img`, and `qemu-nbd` with the Vulkan
backend, and verifies 64 KiB ELF `LOAD` segment alignment.

### Option B: Bare-Metal ARM64 Ubuntu 24.04 Host

Install host dependencies:

```bash
bash scripts/setup-ubuntu-arm64.sh
```

Verify KVM and Vulkan access (log out and back in if added to the `kvm` group):

```bash
test -r /dev/kvm && test -w /dev/kvm && echo "KVM ready"
vulkaninfo --summary
```

Assemble and build the translator, PVG device staticlib, and QEMU into
`$HOME/pvg-live-src`:

```bash
bash scripts/build-linux-arm64.sh
```

The final executable is written to:

```text
$HOME/pvg-live-src/pvg-vulkan/vendor/qemu/build/qemu-system-aarch64
```

## Run (Bare-Metal Snapshot Profile)

Stage your read-only artifacts:

```bash
mkdir -p "$HOME/anyos-artifacts"
cp /your/path/{AVPBooter.vmapple2.bin,disk.img,aux.img,config.json} "$HOME/anyos-artifacts/"
chmod 0444 "$HOME/anyos-artifacts/"{AVPBooter.vmapple2.bin,disk.img,aux.img,config.json}
```

Launch using the snapshot-only wrapper (defaults: 6 GiB hugepage RAM, 1 vCPU,
`-cpu host,pmu=off`, loopback VNC on `127.0.0.1:5900`):

```bash
bash scripts/run-linux-arm64.sh
```

Common overrides:

```bash
MACOS_ECID=123456789 \
MACOS_CPUS=4 \
PVG_LAVAPIPE_THREADS=2 \
MACOS_RAM=8G \
ANYOS_ARTIFACT_ROOT=/data/macos-vm \
PVG_RUN_ROOT=/data/pvg-runs \
bash scripts/run-linux-arm64.sh
```

Stop safely and verify read-only disk/AUX integrity:

```bash
MACOS_DISK="$HOME/anyos-artifacts/disk.img" \
MACOS_AUX="$HOME/anyos-artifacts/aux.img" \
bash scripts/pvg_vulkan/stop_nested_kvm.sh "$HOME/pvg-live-runs/YYYYMMDD-HHMMSS"
```

## Troubleshooting

- **`/dev/kvm` permission denied**: `sudo usermod -aG kvm "$USER"` and re-login.
- **`KVM_RUN` returns `EINVAL`**: keep `-cpu host,pmu=off` (`VM_KVM_CPU=host,pmu=off`).
- **Submodule not initialized**: run `GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1` and re-run `bash scripts/pvg_vulkan/preflight.sh`.
- **Hugepage allocation fails on bare-metal launcher**: check `grep -E 'HugePages|Hugepagesize' /proc/meminfo` (container CI pods on 64 KiB hosts use anonymous RAM instead of hugepages).
- **Black display**: verify `serial.log` reached `iBootStage2`/userland, check `pvg-vulkan-fail.log`, and ensure `disk.img`, `aux.img`, `AVPBooter.vmapple2.bin`, and `config.json` all belong to the same VM.

## Repository layout

```text
README.md                                this guide
Dockerfile                               multi-stage ARM64 container for K8s/Spark CI runners
docker/entrypoint.sh                     restricted-PSA P-core-pinned QEMU/KVM CI entrypoint
docs/kubernetes-spark-ci.md              DGX Spark (64 KiB) + Talos Kubernetes CI runner guide
patches/qemu-upstream/                   ordered QEMU patches over vendor/qemu-upstream (b8337166)
patches/metal2vulkan/                    ordered patches over vendor/metal2vulkan-upstream (1b013834bc)
scripts/golden-image/                    reproducible macOS 26.5.2 / 27.2.1 VM builder scripts
scripts/setup-ubuntu-arm64.sh            Ubuntu 24.04 arm64 host dependency setup
scripts/build-linux-arm64.sh             clean preflight, source assembly, and QEMU/Vulkan build
scripts/run-linux-arm64.sh               snapshot-only bare-metal launch profile
scripts/pvg_vulkan/                      preflight, QEMU/metal2vulkan assembly, launch & stop tools
vendor/pvg-vulkan/                       PVG/Vulkan Rust workspace + QEMU device overlay (qemu-device/)
vendor/qemu-upstream/                    git submodule -> qemu/qemu @ b8337166 (shallow)
vendor/keycodemapdb/                     git submodule -> qemu-project/keycodemapdb @ f5772a62 (shallow)
vendor/metal2vulkan-upstream/            git submodule -> steelbrain/metal2vulkan @ 1b013834bc (shallow)
```

## Credits & Upstream Attribution

This project stands on the work of the following upstream projects and authors:

| Project | Author / Maintainer | Upstream Repository | Role in This Stack | License |
|---|---|---|---|---|
| **apple-silicon-anyos-project** | `medfa12` (`apple-silicon-anyos`) | [`medfa12/apple-silicon-anyos-project`](https://github.com/medfa12/apple-silicon-anyos-project) | Direct upstream base (`59fd73a`): ARM64 Linux KVM `vmapple` bring-up, AES/GICv3/debug-exception boot fixes, and integrated non-Apple ARM renderer stack. | `GPL-2.0` |
| **metal2vulkan** | Anees Iqbal (`steelbrain`) | [`steelbrain/metal2vulkan`](https://github.com/steelbrain/metal2vulkan) | Metal AIR / LLVM IR → Vulkan SPIR-V translator (pinned submodule at `1b013834bc` + `patches/metal2vulkan/`). | `LGPL-3.0-or-later` (upstream dual `GPL-2.0-or-later OR LGPL-3.0-or-later`) |
| **reims-vgpu** | Anees Iqbal (`steelbrain`) | [`steelbrain/reims-vgpu`](https://github.com/steelbrain/reims-vgpu) | Original upstream architecture and Rust PVG/Vulkan implementation from which `vendor/pvg-vulkan/` (`crates/pvg-vulkan{,-paging,-wire,-efi}`) was derived and adapted. | `GPL-2.0-or-later OR LGPL-3.0-or-later` |
| **qemu-reims-vgpu** | Anees Iqbal (`steelbrain`) | [`steelbrain/qemu-reims-vgpu`](https://github.com/steelbrain/qemu-reims-vgpu) | Original QEMU `vmapple` HVF & PVG device integration (`pvg-vulkan-{mmio,pci,dirty,shim}`) carried in `vendor/pvg-vulkan/qemu-device/` and `patches/qemu-upstream/`. | `GPL-2.0-or-later` |
| **QEMU** (`vmapple` & `keycodemapdb`) | QEMU Project & `vmapple` contributors | [`qemu/qemu`](https://github.com/qemu/qemu), [`qemu-project/keycodemapdb`](https://gitlab.com/qemu-project/keycodemapdb) | Core ARM64 hypervisor, `vmapple` machine blueprint, and keymap generator (pinned submodules at `b8337166` and `f5772a62`). | `GPL-2.0` (`keycodemapdb`: `BSD-2-Clause` / `GPL-2.0-or-later`) |

## License and independence

Each component retains its own license:

- Repository root & QEMU patches: **GNU GPL v2.0** (`LICENSE`, `vendor/qemu-upstream/COPYING`).
- `vendor/pvg-vulkan/`: **GPL-2.0-or-later / LGPL-3.0-or-later** (`vendor/pvg-vulkan/LICENSE` and per-crate `Cargo.toml` manifests), derived from `steelbrain/reims-vgpu`.
- `vendor/metal2vulkan-upstream/` + `patches/metal2vulkan/`: **LGPL-3.0-or-later** (`vendor/metal2vulkan-upstream/LICENSE`, upstream `steelbrain/metal2vulkan`).

This is an independent clean-room interoperability project. It is not
affiliated with, sponsored by, or endorsed by Apple, NVIDIA, or the QEMU
project. macOS, Metal, Apple Silicon, and related names are trademarks of their
respective owners.
