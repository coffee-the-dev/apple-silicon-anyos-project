#!/usr/bin/env bash
# Runs inside the macOS 26.5.2 (25F84) ARM64 guest as root (via SSH or virtiofs share)
# after Setup Assistant and RecoveryOS SIP/AMFI disable have completed.
set -euo pipefail

RUNNER_USER="${RUNNER_USER:-runner}"
RUNNER_VERSION="${RUNNER_VERSION:-2.339.1}"
RUNNER_TARBALL="${RUNNER_TARBALL:-}"
BOOT_SCRIPT_SRC="${BOOT_SCRIPT_SRC:-}"
LAUNCHDAEMON_SRC="${LAUNCHDAEMON_SRC:-}"
XCODE_APP_SRC="${XCODE_APP_SRC:-}"
DISABLE_SSH_AT_END="${DISABLE_SSH_AT_END:-1}"

log() { printf '[provision-guest] %s\n' "$*"; }

[[ $(id -u) -eq 0 ]] || { echo "Must run as root" >&2; exit 1; }

log "=== 1. Verifying guest OS, SIP, AMFI, serial, and APFS encryption ==="
sw_vers
uname -a
csrutil status || true
nvram boot-args || true
ls -la /dev/cu.* /dev/tty.* /dev/console 2>/dev/null || true
diskutil apfs list

log "=== 2. Ensuring boot-args and non-interactive system settings ==="
# Set required boot-args (already set in RecoveryOS; verify/ensure exact flags)
nvram boot-args="serial=3 -v keepsyms=1 amfi_get_out_of_my_way=1"
nvram boot-args

touch /var/db/.AppleSetupDone

# Passwordless sudo for runner user (CI tool installs, xcode-select, etc.)
install -d -m 0755 /etc/sudoers.d
cat > /etc/sudoers.d/runner <<EOF
${RUNNER_USER} ALL=(ALL) NOPASSWD: ALL
EOF
chmod 0440 /etc/sudoers.d/runner
chown root:wheel /etc/sudoers.d/runner
visudo -cf /etc/sudoers.d/runner

# Headless CI tuning: no sleep, no Spotlight indexing, no auto-updates, automount disks before login
pmset -a sleep 0 displaysleep 0 disksleep 0 powernap 0 autorestart 0 2>/dev/null || true
mdutil -a -i off 2>/dev/null || true
softwareupdate --schedule off 2>/dev/null || true
defaults write /Library/Preferences/SystemConfiguration/autodiskmount AutomountDisksWithoutUserLogin -bool true
defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticCheckEnabled -bool false
defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticDownload -bool false
defaults write /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall -bool false
defaults write /Library/Preferences/com.apple.SoftwareUpdate ConfigDataInstall -bool false
defaults write /Library/Preferences/com.apple.CrashReporter DialogType -string "none"

# Ensure en0 uses DHCP cleanly
networksetup -setdhcp "Ethernet" 2>/dev/null || true

log "=== 3. Installing Apple Command Line Tools ==="
if [[ ! -x /Library/Developer/CommandLineTools/usr/bin/clang ]]; then
    touch /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress
    clt_label=$(softwareupdate -l 2>&1 \
        | awk -F'Label: ' '/\* Label: Command Line Tools/{print $2}' \
        | sort -V \
        | tail -n 1)
    if [[ -z "$clt_label" ]]; then
        clt_label=$(softwareupdate -l 2>&1 \
            | awk -F': ' '/Command Line Tools/{print $2}' \
            | sed 's/^[* ]*//' \
            | sort -V \
            | tail -n 1)
    fi
    log "Found CLT softwareupdate label: ${clt_label:-<none>}"
    if [[ -n "$clt_label" ]]; then
        softwareupdate -i "$clt_label" --verbose
    else
        echo "ERROR: Could not find Command Line Tools via softwareupdate -l" >&2
        rm -f /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress
        exit 1
    fi
    rm -f /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress
fi

xcode-select -s /Library/Developer/CommandLineTools
log "Verifying Command Line Tools:"
xcode-select -p
clang --version
git --version
swift --version
make --version

if [[ -n "$XCODE_APP_SRC" && ( -f "$XCODE_APP_SRC" || -d "$XCODE_APP_SRC" ) ]]; then
    log "=== 3b. Installing Xcode.app from $XCODE_APP_SRC ==="
    rm -rf /Applications/Xcode.app
    if [[ -f "$XCODE_APP_SRC" ]]; then
        # Archive (.tar / .tar.gz) avoids virtiofs ELOOP errors on macOS .framework symlinks
        tar -xf "$XCODE_APP_SRC" -C /Applications
    else
        ditto "$XCODE_APP_SRC" /Applications/Xcode.app
    fi
    chown -R root:wheel /Applications/Xcode.app
    xattr -dr com.apple.quarantine /Applications/Xcode.app 2>/dev/null || true
    xcode-select -s /Applications/Xcode.app/Contents/Developer
    xcodebuild -license accept
    xcodebuild -runFirstLaunch
    log "Verifying Xcode.app:"
    xcode-select -p
    xcodebuild -version
    clang --version
    swift --version
fi

log "=== 4. Installing GitHub Actions Runner v${RUNNER_VERSION} ==="
RUNNER_HOME="/Users/${RUNNER_USER}"
RUNNER_DIR="${RUNNER_HOME}/actions-runner"
mkdir -p "$RUNNER_DIR"
if [[ -n "$RUNNER_TARBALL" && -f "$RUNNER_TARBALL" ]]; then
    tar -xzf "$RUNNER_TARBALL" -C "$RUNNER_DIR"
else
    tmp_tar="/tmp/actions-runner-osx-arm64-${RUNNER_VERSION}.tar.gz"
    curl -fL --retry 3 -o "$tmp_tar" \
        "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-osx-arm64-${RUNNER_VERSION}.tar.gz"
    tar -xzf "$tmp_tar" -C "$RUNNER_DIR"
    rm -f "$tmp_tar"
fi
chown -R "${RUNNER_USER}:staff" "$RUNNER_DIR"
# Clear quarantine xattrs so Gatekeeper/AMFI never prompts
xattr -dr com.apple.quarantine "$RUNNER_DIR" 2>/dev/null || true

log "Verifying GitHub Actions Runner binary:"
sudo -u "$RUNNER_USER" -H "${RUNNER_DIR}/bin/Runner.Listener" --version

log "=== 5. Installing LaunchDaemon and ephemeral CI boot script ==="
install -d -m 0755 /usr/local/libexec
install -m 0755 -o root -g wheel "$BOOT_SCRIPT_SRC" /usr/local/libexec/macos-ci-boot.sh
install -m 0644 -o root -g wheel "$LAUNCHDAEMON_SRC" /Library/LaunchDaemons/com.homeops.macos-ci-runner.plist
plutil -lint /Library/LaunchDaemons/com.homeops.macos-ci-runner.plist

# Make sure maintenance marker is NOT present in golden image
rm -f /etc/macos-ci-maintenance

log "=== 6. Cleaning temporary files and hardening golden image ==="
if [[ "$DISABLE_SSH_AT_END" == "1" ]]; then
    systemsetup -f -setremotelogin off 2>/dev/null || launchctl disable system/com.openssh.sshd 2>/dev/null || true
fi

rm -rf /tmp/.com.apple.dt.* /tmp/actions-runner-*.tar.gz /tmp/selftest.sh \
    /var/log/macos-ci-runner*.log \
    "${RUNNER_HOME}/.bash_history" "${RUNNER_HOME}/.zsh_history" \
    /var/root/.bash_history /var/root/.zsh_history \
    /Library/Caches/com.apple.SoftwareUpdate/* 2>/dev/null || true

sync
log "Provisioning complete! Ready for clean shutdown."
