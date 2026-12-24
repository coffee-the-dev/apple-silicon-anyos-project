# ARM64 macOS 26 (Tahoe) Golden VM Image Builder

Reproducible tooling for building a fresh **macOS 26.5.2 (build `25F84`)** ARM64 golden VM image on an Apple Silicon Mac using Apple's `Virtualization.framework`, exporting QEMU `vmapple`-compatible artifacts, and staging them onto private cluster NFS.

> **Security & Licensing Rule:** NEVER commit or store Apple proprietary binaries or VM artifacts (`AVPBooter*`, `disk.img`, `aux.img`, `config.json`, IPSWs) inside any git repository or public container image. Always set `--work-dir` outside every git worktree.

## Why macOS 26.5.2 (`25F84`)?

`vendor/pvg-vulkan/vendor/qemu/hw/vmapple/vmapple.c` carries exact KVM early-XNU compatibility signatures (`vmapple_mlsie_string_adds`) for builds `25F71` (26.5) and `25F84` (26.5.2) as well as the opt-in `VMAPPLE_APFS_UNENC_PATCH=1` gate for an unencrypted `25F84` Data volume.

## Artifacts Produced (Private NFS Only)

| File | Description |
| :--- | :--- |
| `disk.img` | 64 GiB sparse raw APFS disk image with macOS 26.5.2 (`25F84`), unencrypted Data volume, SIP/AMFI disabled, Apple Command Line Tools, GitHub Actions Runner (`osx-arm64`), and `com.homeops.macos-ci-runner` `LaunchDaemon`. |
| `aux.img` | Exact **32 MiB (`33,554,432` bytes)** raw `HUFA` AUX/NVRAM slice extracted from `Virtualization.framework`'s `VZMacAuxiliaryStorage` (`[0x4000..0x2004000)` — strips both the leading 16 KiB VZ header and any trailing macOS 27 `TCES`/`BANK`/`HKDT` footer). |
| `AVPBooter.vmapple2.bin` | Paired Apple Silicon VM booter copied from the build host's `/System/Library/Frameworks/Virtualization.framework/Versions/A/Resources/AVPBooter.vmapple2.bin` (verified to contain a single aligned `24000000` Hz timebase constant for KVM timebase patching). |
| `config.json` | VM identity containing `ecid` (base64 `VZMacMachineIdentifier.dataRepresentation` plist parsed by `boot_nested_kvm.sh` / `entrypoint.sh`), `hardwareModel`, pinned NIC MAC (`52:54:00:76:61:70`), and OS version metadata. |
| `checksums.sha512` | Basename-only SHA-512 sums for all four files above, moved into place **last** so the Spark NVMe cache sync DaemonSet only consumes complete sets. |

## Scripts

- `vmapple-vm.swift` + `vz.entitlements`: Zero-dependency Swift CLI using Apple's `Virtualization.framework` (`install`, `boot`, `--recovery`, `--vnc-port`, `--extra-disk`, `--share`, `ocr`).
- `vnc_ctl.py`: Zero-dependency Python 3 RFB 3.8 VNC client (DES VNC Auth, raw framebuffer PNG capture, click/key/type automation) for driving Setup Assistant and RecoveryOS headlessly.
- `provision-guest.sh`: Guest root provisioning script (verifies SIP/AMFI/APFS, sets `nvram boot-args="serial=3 -v keepsyms=1 amfi_get_out_of_my_way=1"`, configures passwordless `sudo` for `runner`, disables sleep/Spotlight/auto-updates, installs Apple Command Line Tools and official GitHub Actions Runner `osx-arm64`, installs the `LaunchDaemon`, cleans caches).
- `macos-ci-boot.sh` + `com.homeops.macos-ci-runner.plist`: Ephemeral boot `LaunchDaemon` that logs milestones to `/var/log/macos-ci-runner.log` and the `vmapple` serial console, locates and mounts the read-only FAT `CISEED` volume, executes either `selftest.sh` or `actions-runner/run.sh --jitconfig ...` as non-root `runner`, and always shuts down cleanly via `/sbin/shutdown -h now`.
- `make-ciseed.sh`: Builds a 16 MiB MBR-partitioned FAT `CISEED` volume on macOS for local `Virtualization.framework` smoke testing.
- `export-artifacts.sh`: Extracts the exact 32 MiB `HUFA` `aux.img`, pairs `AVPBooter.vmapple2.bin`, validates `config.json` ECID + `AVPBooter` timebase constant, sets `0444`, and writes `checksums.sha512`.
- `stage-to-nfs.sh`: Streams the sparse `disk.img` (zero-block skipping + gzip) and companion artifacts onto private cluster NFS (`--nfs-server <nfs-server-ip>`, `/nfs/macos-ci/macos26-golden/`) via a temporary Kubernetes uploader pod, verifies `sha512sum -c checksums.sha512` on NFS, sets `0444`, and atomically moves `checksums.sha512` last.
- `build-golden-image.sh`: Top-level orchestrator for compiling, installing, exporting, and staging.

## Quick Start (on an Apple Silicon Mac)

```bash
WORK=/Users/$USER/.cache/macos26-vm-build

# 1. Compile vmapple-vm and install macOS 26.5.2 (25F84) into a 64 GiB sparse disk
./build-golden-image.sh --work-dir "$WORK" --step install

# 2. Boot and complete Setup Assistant via VNC (create admin user `runner`, decline FileVault)
# 3. Shut down, boot with --recovery, open Utilities -> Terminal, run `csrutil disable`, shut down
# 4. Boot normally with --share <staging>:staging and run `sudo bash provision-guest.sh`
# 5. Locally verify ephemeral CISEED selftest on a CoW clone (cp -c) of the VM

# 6. Export QEMU-ready artifacts (trims aux.img to 32 MiB HUFA, pairs AVPBooter, writes checksums.sha512)
./build-golden-image.sh --work-dir "$WORK" --step export

# 7. Stage onto private cluster NFS with verified SHA-512
NFS_SERVER=<nfs-server-ip> ./build-golden-image.sh --work-dir "$WORK" --step stage
```
