# Ephemeral ARM64 macOS 26 / 27 CI Runners on Talos Kubernetes (NVIDIA DGX Spark)

This document describes the containerized QEMU/KVM runtime for running ephemeral, headless ARM64 **macOS 26.5.2 (`25F84`)** and **macOS 27.2.1 (`26B131`)** GitHub Actions (ARC `gha-runner-scale-set`) build VMs inside unprivileged (`restricted` PSA, UID `10001`, read-only rootfs) Kubernetes pods on **NVIDIA DGX Spark (GB10)** Talos Linux nodes.

> **No Apple proprietary binaries or images are included in this repository or container image.** Users must supply their own licensed `AVPBooter.vmapple2.bin`, `disk.img`, trimmed `aux.img`, and `config.json` via cluster-private storage.

## Hardware & 64 KiB Host Kernel Adaptations

Target node profile: NVIDIA DGX Spark (GB10, 10 Cortex-X925 P-cores `5-9,15-19` + 10 Cortex-A725 E-cores `0-4,10-14`), Talos Linux (`7.3.10-talos-64k`, 64 KiB host pages, THP `[never]`, `/dev/kvm` exposed via `generic-device-plugin` as `squat.ai/kvm`).

Key QEMU/KVM changes in this repository:

1. **64 KiB KVM memory slot & dirty-log safety:**
   - All `vmapple` RAM/ROM slots (`VMAPPLE_FIRMWARE`, `VMAPPLE_CONFIG`, `VMAPPLE_MEM`) and GICv3 regions (`VMAPPLE_GIC_DIST`, `VMAPPLE_GIC_REDIST`) are 64 KiB aligned (`0x10000`). `mach_vmapple_init()` rejects unaligned guest RAM sizes under KVM.
   - `hw/display/pvg-vulkan-dirty.c` aligns dirty-log reset spans outward to `qemu_real_host_page_size()` so `KVM_CLEAR_DIRTY_LOG` works accurately when guest pages (16 KiB) are smaller than host pages (64 KiB).
   - PCI devices pass `romfile=` to prevent sub-64 KiB option-ROM memory slots.
   - Non-hugepage anonymous RAM (`-m <MB>M`) is used directly (`THP=[never]`, zero hugepage pre-allocation required).
   - `Dockerfile` verifies `readelf -lW` `LOAD` segment alignment `>= 0x10000` on `qemu-system-aarch64`, `qemu-img`, and `qemu-nbd`.
2. **ARM64 KVM `vmapple` bring-up (`patches/qemu-upstream/0001-arm-kvm-vmapple-spark.patch` -> `target/arm/kvm.c`, plus `hw/vmapple/aes.c`, `hw/vmapple/vmapple.c`, `hw/intc/arm_gicv3_kvm.c`):**
   - Propagates the host's real `CNTFRQ_EL0` into `cpu->gt_cntfrq_hz` so `vmapple_firmware_init()` patches `AVPBooter`'s 24 MHz timebase constant AND `vmapple_kvm_patch_adt_timebase()` patches `DeviceTree.vma2macosap`'s `/cpus/cpu*/timebase-frequency` (`24000000` -> host `CNTFRQ_EL0`, e.g. `1000000000 Hz` on GB10) via resident-page `mincore()` scan plus a synchronous first-Apple-HVC hook before XNU's `pe_identify_machine()`.
   - Automatically caps `KVM_REG_ARM_PSCI_VERSION` to PSCI `1.1` for `vmapple` on newer Linux kernels (6.13+/7.x default to PSCI 1.3, which macOS `ApplePSCI` rejects), enabling full multi-vCPU bring-up alongside `KVM_ARM_VM_SMCCC_FILTER` (`PSCI_0_2_FN64_CPU_ON` PAC key sharing across all 10 Pointer Authentication registers and Apple vendor HVC `0xC1000000..+0x100` forwarding).
   - Emulates `KVM_EXIT_ARM_NISV` (ISV=0 AArch64 indexed/pair/SIMD MMIO loads/stores) and dispatches in-kernel GICv3 accesses to `kvm_arm_gicv3_nisv_access()`, using `start_exclusive()` on `-EBUSY` so peer vCPUs are parked safely outside `KVM_RUN` without spinning or BQL deadlocks.
   - Applies the `hw/vmapple/aes.c` builtin-key & payload-complete FIFO drain fixes so `CMD_FLAG` completion interrupts are never lost.
   - Reports the dynamic `blk_getlength() / BDRV_SECTOR_SIZE` sector count in `hw/vmapple/bdif.c` (`REG_NEXT_DEVICE`) instead of hardcoding 64 GiB so larger golden disks (such as 80 GiB macOS 27.2.1 + Xcode 27.3) pass `iBootStage1` GPT size checks.
   - Enables `x-ascending-capabilities=on` (`hw/pci/pci.c` + `vmapple_compat_defaults[]`) so PCI capability lists walk strictly forward (`0x40 -> 0x50 -> 0x60 -> 0x70 -> 0x84 -> 0x98`), preventing macOS 27's `AppleVirtIOPCITransport` from spinning infinitely on QEMU's default descending capability chain.
   - Matches early-XNU `ml_set_interrupts_enabled_with_debug` panic and DAIF-check sites (including generalized `mrs xR, daif` register encoding and single-hop `b` trampolines) for **macOS 26.5 (`25F71`), macOS 26.5.2 (`25F84`), and macOS 27.2.1 (`26B131`)**, plus the identical 6-word `apfs_mount_crypto_check` unencrypted-Data gate (`VMAPPLE_APFS_UNENC_PATCH=1`).
   - Adds headless `gfx-device=none` (RAZ/WI stub MMIO windows, default for CI pods to avoid `IOMFB`/`AppleParavirtGPU` GPU-restart crashes and lavapipe overhead) while keeping `pvg-vulkan-mmio` (`-display none`, `LP_NUM_THREADS=1`) available as opt-in.
   - Honors `PVG_VULKAN_LOG_DIR` in `crates/pvg-vulkan/src/observe/sink.rs` for `readOnlyRootFilesystem: true` compatibility.
3. **Homogeneous P-core pinning & unprivileged networking:**
   - `docker/entrypoint.sh` pins QEMU strictly to Cortex-X925 P-cores via `taskset -c "${PCORE_SET:-5-9,15-19}"`.
   - User-mode networking supports QEMU SLIRP (`VM_NET_MODE=slirp`, default — uses ordinary pod sockets with zero `unshare`/userns requirements under `RuntimeDefault` seccomp + `restricted` PSA) and `passt` (`VM_NET_MODE=passt`).

## Container Image

Initialize the pinned upstream submodules (`vendor/qemu-upstream` @ `b8337166`,
`vendor/keycodemapdb` @ `f5772a62`, and `vendor/metal2vulkan-upstream` @
`1b013834bc`), then build natively for `linux/arm64` (`Dockerfile` runs
`scripts/pvg_vulkan/assemble_qemu_source.sh` and
`scripts/pvg_vulkan/assemble_metal2vulkan_source.sh` to assemble patched QEMU
and `metal2vulkan` trees without modifying any submodule):

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1
docker buildx build --platform linux/arm64 \
  -t ghcr.io/coffee-the-dev/macos-qemu-runner:v0.3.1-metal .
```

The runtime image runs as non-root `10001:10001` with `/scratch` writable (`emptyDir`), and bundles `qemu-system-aarch64`, `qemu-img`, `qemu-nbd`, `python3`, `curl`, `passt`, `taskset`, `sfdisk`, `mkfs.vfat`, `mcopy`, Mesa lavapipe, `llvm-dis`, and `spirv-val`.

## Artifact Cache & `CISEED` Contract

In Kubernetes, runner pods stay strictly `restricted`-PSA (zero `hostPath`) by reading the node-local NVMe golden image cache through a same-node `internalTrafficPolicy: Local` Service (`macos-ci-cache-26` / `macos-ci-cache-27`, or default alias `macos-ci-cache.macos-ci-cache.svc.cluster.local`):

- **NBD (`:10809/disk`)**: read-only `disk.img` backing a fast per-pod CoW overlay `/scratch/disk-overlay.qcow2` (and direct read-only `if=pflash` for iBoot).
- **HTTP (`:8080`)**: read-only fetch of `AVPBooter.vmapple2.bin`, `config.json`, and trimmed 32 MiB `aux.img` (auto-trimmed if a raw `VZMacAuxiliaryStorage` `HUFA` payload is detected), with a per-pod CoW overlay `/scratch/aux-overlay.qcow2`.
- **`CISEED` volume**: ephemeral 16 MiB MBR-partitioned FAT16 image (`/scratch/seed.img`) attached read-only via modern `virtio-blk-pci`, containing:
  - `/jitconfig` from `ACTIONS_RUNNER_INPUT_JITCONFIG` (ARC native) or `RUNNER_JITCONFIG`,
  - `/guest.env` from any validated `GUEST_ENV_<KEY>=<VALUE>` container environment variables (applied to `$RUNNER_DIR/.env` and the runner process environment; values are never logged), and/or
  - `/selftest.sh` from `RUNNER_SELFTEST_SCRIPT` or `RUNNER_SELFTEST_SCRIPT_B64`.

Guest serial output (`pl011` UART) streams directly to container `stdout` (`-serial stdio`), and `-no-reboot` exits cleanly when macOS runs `/sbin/shutdown -h now`.

## Environment Variables (`docker/entrypoint.sh`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CACHE_HOST` | `macos-ci-cache.macos-ci-cache.svc.cluster.local` | Node-local cache Service host |
| `CACHE_NBD_PORT` | `10809` | Read-only `qemu-nbd` port (`disk` export) |
| `CACHE_HTTP_PORT` | `8080` | Read-only HTTP port for `AVPBooter`, `config.json`, `aux.img` |
| `ARTIFACT_DIR` | *(unset)* | Optional local directory override (skips NBD/HTTP cache) |
| `PCORE_SET` | `5-9,15-19` | `taskset` CPU list (DGX Spark Cortex-X925 P-cores) |
| `VM_CPUS` | `4` | Guest vCPU count (`1`–`8`) |
| `VM_MEMORY_MB` | `16384` | Guest RAM in MiB (must be 64 KiB aligned) |
| `VM_KVM_CPU` | `host,pmu=off` | QEMU `-cpu` argument |
| `VM_NET_MODE` | `slirp` | `slirp` (default, `RuntimeDefault`-seccomp safe), `passt`, or `none` |
| `VM_GUEST_MAC` | `52:54:00:76:61:70` | Fixed guest `en0` VirtIO NIC MAC address |
| `VM_GFX_DEVICE` | `none` | `none` (default, headless stub MMIO for CI) or `pvg-vulkan-mmio` (opt-in Vulkan/lavapipe) |
| `PVG_LAVAPIPE_THREADS` | `1` | `LP_NUM_THREADS` (only used when `VM_GFX_DEVICE=pvg-vulkan-mmio`) |
| `VMAPPLE_APFS_UNENC_PATCH` | `1` | Enable unencrypted Data volume APFS gate patch (`25F84` and `26B131`) |
| `ACTIONS_RUNNER_INPUT_JITCONFIG` | *(unset)* | ARC one-shot JIT runner config written to `CISEED:/jitconfig` |
| `RUNNER_JITCONFIG` | *(unset)* | Fallback JIT config variable |
| `RUNNER_SELFTEST_SCRIPT` | *(unset)* | Optional test script written to `CISEED:/selftest.sh` |
| `RUNNER_SELFTEST_SCRIPT_B64` | *(unset)* | Base64-encoded variant of `RUNNER_SELFTEST_SCRIPT` |
| `GUEST_ENV_<KEY>` | *(unset)* | Generic host-to-guest env forwarding: strips `GUEST_ENV_`, validates `<KEY>` (`^[A-Za-z_][A-Za-z0-9_]*$`, rejecting reserved/unsafe keys and CR/LF/NUL values), writes sorted `KEY=VALUE` lines to `CISEED:/guest.env`, and unsets `GUEST_ENV_*` before launching QEMU (e.g. `GUEST_ENV_FOO=bar`) |

## Golden Image Builder Scripts

Reproducible Apple Silicon host scripts for creating fresh **macOS 26.5.2 (`25F84`)** or **macOS 27.2.1 (`26B131`)** golden VM images with `Virtualization.framework`, provisioning CLT + GitHub Actions Runner + ephemeral `CISEED` `LaunchDaemon`, trimming `aux.img` to the exact 32 MiB `HUFA` payload, and staging to private cluster NFS live in [`scripts/golden-image/`](../scripts/golden-image/README.md).

