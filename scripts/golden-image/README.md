# ARM64 macOS 26 / 27 Golden VM Image Builder

Reproducible tooling for building fresh **macOS 26.5.2 (build `25F84`)** or **macOS 27.2.1 (build `26B131`)** ARM64 golden VM images on an Apple Silicon Mac using Apple's `Virtualization.framework`, exporting QEMU `vmapple`-compatible artifacts, and staging them onto private cluster NFS.

> **Security & Licensing Rule:** NEVER commit or store Apple proprietary binaries or VM artifacts (`AVPBooter*`, `disk.img`, `aux.img`, `config.json`, IPSWs) inside any git repository or public container image. Always set `--work-dir` outside every git worktree.

## Supported macOS Presets

| `--macos-version` | Build | Default NFS Subdir | Notes |
| :--- | :--- | :--- | :--- |
| `26.5.2` (default) | `25F84` | `macos-ci/macos26-golden` | Matched against `vmapple.c` (`25F84` `mlsie` + `VMAPPLE_APFS_UNENC_PATCH=1`) |
| `27.2.1` | `26B131` | `macos-ci/macos27-golden` | Matched against macOS 27 `AVPBooter.vmapple2.bin` + `26B131` `vmapple.c` adaptation |

## Artifacts Produced (Private NFS Only)

| File | Description |
| :--- | :--- |
| `disk.img` | 64 GiB sparse raw APFS disk image with unencrypted Data volume (`FileVault: No`), SIP/AMFI disabled, Apple Command Line Tools, GitHub Actions Runner (`osx-arm64`), and `com.homeops.macos-ci-runner` `LaunchDaemon`. |
| `aux.img` | Exact **32 MiB (`33,554,432` bytes)** raw `HUFA` AUX/NVRAM slice extracted from `Virtualization.framework`'s `VZMacAuxiliaryStorage` (`[0x4000..0x2004000)` — strips both the leading 16 KiB VZ header and any trailing macOS 27 `TCES`/`BANK`/`HKDT` footer). |
| `AVPBooter.vmapple2.bin` | Paired Apple Silicon VM booter copied from the build host's `/System/Library/Frameworks/Virtualization.framework/Versions/A/Resources/AVPBooter.vmapple2.bin` (verified to contain a single aligned `24000000` Hz timebase constant for KVM timebase patching). |
| `config.json` | VM identity containing `ecid` (base64 `VZMacMachineIdentifier.dataRepresentation` plist parsed by `boot_nested_kvm.sh` / `entrypoint.sh`), `hardwareModel`, pinned NIC MAC (`52:54:00:76:61:70`), and OS version metadata. |
| `checksums.sha512` | Basename-only SHA-512 sums for all four files above, moved into place **last** so the Spark NVMe cache sync DaemonSet only consumes complete sets. |

## Scripts

- `vmapple-vm.swift` + `vz.entitlements`: Zero-dependency Swift CLI using Apple's `Virtualization.framework` (`install`, `boot`, `--recovery`, `--vnc-port`, `--extra-disk`, `--share`, `ocr`).
- `vnc_ctl.py`: Zero-dependency Python 3 RFB 3.8 VNC client (DES VNC Auth, raw framebuffer PNG capture, click/key/type automation) for driving Setup Assistant and RecoveryOS headlessly.
- `provision-guest.sh`: Guest root provisioning script (verifies SIP/AMFI/APFS, sets `nvram boot-args="serial=3 -v keepsyms=1 amfi_get_out_of_my_way=1"`, configures passwordless `sudo` for `runner`, disables sleep/Spotlight/auto-updates, installs Apple Command Line Tools and official GitHub Actions Runner `osx-arm64`, installs the `LaunchDaemon`, cleans caches).
- `macos-ci-boot.sh` + `com.homeops.macos-ci-runner.plist`: Ephemeral boot `LaunchDaemon` that logs milestones to `/var/log/macos-ci-runner.log` and the `vmapple` serial console, locates and mounts the read-only FAT `CISEED` volume, executes either `selftest.sh` or `actions-runner/run.sh --jitconfig ...` as non-root `runner`, and always shuts down cleanly via `/sbin/shutdown -h now`.
- `make-ciseed.sh`: Builds a 16 MiB MBR-partitioned FAT16 `CISEED` volume on macOS for local `Virtualization.framework` smoke testing.
- `export-artifacts.sh`: Extracts the exact 32 MiB `HUFA` `aux.img`, pairs `AVPBooter.vmapple2.bin`, validates `config.json` ECID + `AVPBooter` timebase constant, sets `0444`, and writes `checksums.sha512`.
- `stage-to-nfs.sh`: Streams the sparse `disk.img` (zero-block skipping + gzip) and companion artifacts onto private cluster NFS via a temporary Kubernetes uploader pod, verifies `sha512sum -c checksums.sha512` on NFS, sets `0444`, and atomically moves `checksums.sha512` last.
- `build-golden-image.sh`: Top-level orchestrator supporting `--macos-version 26.5.2` and `--macos-version 27.2.1`, plus optional `--xcode-app /Applications/Xcode.app` (shares host `Xcode.app` read-only via `virtiofs` and defaults disk size to 80 GiB on 27.2.1; no Xcode binaries ever enter git).

## Quick Start (on an Apple Silicon Mac)

```bash
WORK=/Users/$USER/.cache/macos27-vm-build

# 1. Compile vmapple-vm and install macOS 27.2.1 (26B131) into an 80 GiB sparse disk (when baking Xcode.app)
./build-golden-image.sh --work-dir "$WORK" --macos-version 27.2.1 --xcode-app /Applications/Xcode.app --step install

# 2. Boot and complete Setup Assistant via VNC (create admin user `runner`, decline FileVault)
# 3. Shut down, boot with --recovery, open Utilities -> Terminal, run `csrutil disable`, shut down
# 4. (If baking Xcode.app) archive it once into staging to avoid Apple virtiofs ELOOP on .framework symlinks:
#    tar -cf "$WORK/staging/Xcode.tar" -C /Applications Xcode.app
#    Boot normally with --share "$WORK/staging:staging" and run:
#    sudo XCODE_APP_SRC=/var/tmp/stg/Xcode.tar bash provision-guest.sh
# 5. Locally verify ephemeral CISEED selftest on a CoW clone (cp -c) of the VM

# 6. Export QEMU-ready artifacts (trims aux.img to 32 MiB HUFA, pairs AVPBooter, writes checksums.sha512)
./build-golden-image.sh --work-dir "$WORK" --macos-version 27.2.1 --step export

# 7. Stage onto private cluster NFS with verified SHA-512
./build-golden-image.sh --work-dir "$WORK" --macos-version 27.2.1 --nfs-server "$NFS_SERVER" --step stage
```
