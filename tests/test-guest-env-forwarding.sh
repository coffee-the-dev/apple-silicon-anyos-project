#!/usr/bin/env bash
# Self-contained test suite for host-to-guest GUEST_ENV_<KEY> forwarding
# across docker/entrypoint.sh, synthesized CISEED:/selftest.sh, and
# scripts/golden-image/macos-ci-boot.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENTRYPOINT="$REPO_ROOT/docker/entrypoint.sh"
BOOT_SCRIPT="$REPO_ROOT/scripts/golden-image/macos-ci-boot.sh"

# Prefer /bin/bash for guest script tests so macOS hosts exercise bash 3.2.
GUEST_BASH="/bin/bash"
if [[ ! -x "$GUEST_BASH" ]]; then
    GUEST_BASH="$(command -v bash)"
fi

TMP_ROOT="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_ROOT"
}
trap cleanup EXIT

PASS_COUNT=0
fail() {
    printf 'FAIL: %s\n' "$*" >&2
    exit 1
}

pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf 'PASS: %s\n' "$*"
}

assert_eq() {
    local actual="$1"
    local expected="$2"
    local msg="$3"
    if [[ "$actual" != "$expected" ]]; then
        printf 'FAIL: %s\n  expected: <%s>\n  actual:   <%s>\n' "$msg" "$expected" "$actual" >&2
        exit 1
    fi
}

assert_contains() {
    local haystack="$1"
    local needle="$2"
    local msg="$3"
    if [[ "$haystack" != *"$needle"* ]]; then
        printf 'FAIL: %s (missing <%s>)\n  output:\n%s\n' "$msg" "$needle" "$haystack" >&2
        exit 1
    fi
}

assert_not_contains() {
    local haystack="$1"
    local needle="$2"
    local msg="$3"
    if [[ "$haystack" == *"$needle"* ]]; then
        printf 'FAIL: %s (unexpectedly leaked <%s>)\n  output:\n%s\n' "$msg" "$needle" "$haystack" >&2
        exit 1
    fi
}

file_mode_octal() {
    local path="$1"
    if stat -f '%Lp' "$path" >/dev/null 2>&1; then
        stat -f '%Lp' "$path"
    else
        stat -c '%a' "$path"
    fi
}

file_owner_name() {
    local path="$1"
    if stat -f '%Su' "$path" >/dev/null 2>&1; then
        stat -f '%Su' "$path"
    else
        stat -c '%U' "$path"
    fi
}

# --- 1. Syntax checks ---
bash -n "$ENTRYPOINT" "$BOOT_SCRIPT"
"$GUEST_BASH" -n "$ENTRYPOINT" "$BOOT_SCRIPT"
pass "bash -n on docker/entrypoint.sh and scripts/golden-image/macos-ci-boot.sh"

# Create stub bin directory for sfdisk, mkfs.vfat, and mcopy so build_ciseed_image
# runs end-to-end without requiring Linux FAT tooling.
STUB_BIN="$TMP_ROOT/stub-bin"
mkdir -p "$STUB_BIN"

cat <<'EOF' > "$STUB_BIN/sfdisk"
#!/usr/bin/env bash
cat >/dev/null
EOF

cat <<'EOF' > "$STUB_BIN/mkfs.vfat"
#!/usr/bin/env bash
exit 0
EOF

cat <<'EOF' > "$STUB_BIN/mcopy"
#!/usr/bin/env bash
set -euo pipefail
# Invoked as: mcopy -i <image> <src> ::/<name>
src="$3"
dst="${4#::/}"
mkdir -p "$MCOPY_CAPTURE_DIR"
mode=""
if stat -f '%Lp' "$src" >/dev/null 2>&1; then
    mode=$(stat -f '%Lp' "$src")
else
    mode=$(stat -c '%a' "$src")
fi
printf '%s\n' "$mode" > "$MCOPY_CAPTURE_DIR/${dst}.mode"
cp "$src" "$MCOPY_CAPTURE_DIR/$dst"
EOF

chmod 0755 "$STUB_BIN/sfdisk" "$STUB_BIN/mkfs.vfat" "$STUB_BIN/mcopy"

# Create mock sudo that verifies `-u <user> -H` and execs the wrapped command.
MOCK_SUDO="$TMP_ROOT/mock-sudo"
cat <<'EOF' > "$MOCK_SUDO"
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != "-u" || -z "${2:-}" || "${3:-}" != "-H" ]]; then
    printf 'mock-sudo: unexpected args: %s\n' "$*" >&2
    exit 99
fi
shift 3
exec "$@"
EOF
chmod 0755 "$MOCK_SUDO"

# --- 2. Host-side JITCONFIG mode: valid GUEST_ENV_* forwarding, sorting, masking, unset ---
JIT_SCRATCH="$TMP_ROOT/jit-scratch"
JIT_CAPTURE="$TMP_ROOT/jit-capture"
mkdir -p "$JIT_SCRATCH/tmp" "$JIT_CAPTURE"

# shellcheck disable=SC2016 # intentional literal metacharacters to verify zero shell expansion
SPECIAL_VAL='spaces = "double" '\''single'\'' $HOME $(uname) `id` \n * ?'
SPACED_VAL='  padded value with %s and \\  '
SECRET_ALPHA="secret_alpha_token_98765"

jit_log=$(
    PATH="$STUB_BIN:$PATH" \
    MCOPY_CAPTURE_DIR="$JIT_CAPTURE" \
    ACTIONS_RUNNER_INPUT_JITCONFIG="dummy-jit-token-value" \
    GUEST_ENV_FOO="bar" \
    GUEST_ENV_KEYS="keys_collision_test_value" \
    GUEST_ENV_NUM="48" \
    GUEST_ENV_SPACED="$SPACED_VAL" \
    GUEST_ENV_SPECIAL="$SPECIAL_VAL" \
    GUEST_ENV_EMPTY="" \
    GUEST_ENV_ALPHA="$SECRET_ALPHA" \
    GUEST_ENV_UNSET_CHECK="will_be_cleared" \
    bash -c '
        set -euo pipefail
        source "$1"
        build_ciseed_image "$2" "$2/seed.img"
        # Verify sensitive vars are unset after build_ciseed_image.
        if [[ -n "${ACTIONS_RUNNER_INPUT_JITCONFIG+x}" ]]; then
            echo "LEAKED_JITCONFIG" >&2
            exit 1
        fi
        if [[ -n "${GUEST_ENV_KEYS+x}" ]]; then
            echo "LEAKED_GUEST_ENV_KEYS" >&2
            exit 1
        fi
        if env | grep -q "^GUEST_ENV_"; then
            echo "LEAKED_GUEST_ENV_VAR" >&2
            exit 1
        fi
    ' _ "$ENTRYPOINT" "$JIT_SCRATCH"
)

assert_contains "$jit_log" "Populated CISEED:/guest.env (8 var(s): ALPHA, EMPTY, FOO, KEYS, NUM, SPACED, SPECIAL, UNSET_CHECK)" "host log lists count and sorted keys"
assert_not_contains "$jit_log" "$SECRET_ALPHA" "host log must not leak secret value"
assert_not_contains "$jit_log" "keys_collision_test_value" "host log must not leak KEYS value"
assert_not_contains "$jit_log" "$SPACED_VAL" "host log must not leak spaced value"
assert_not_contains "$jit_log" "$SPECIAL_VAL" "host log must not leak special value"
assert_not_contains "$jit_log" "will_be_cleared" "host log must not leak value"
assert_not_contains "$jit_log" "bar" "host log must not leak FOO value"
assert_not_contains "$jit_log" "48" "host log must not leak NUM value"

[[ -f "$JIT_CAPTURE/guest.env" ]] || fail "CISEED:/guest.env not populated in JITCONFIG mode"
[[ -f "$JIT_CAPTURE/selftest.sh" ]] || fail "CISEED:/selftest.sh not synthesized in JITCONFIG mode"
[[ ! -e "$JIT_SCRATCH/tmp/guest.env" ]] || fail "temporary guest.env was not deleted after mcopy"
assert_eq "$(cat "$JIT_CAPTURE/guest.env.mode")" "600" "temporary guest.env written with mode 0600"

expected_guest_env=$(printf 'ALPHA=%s\nEMPTY=\nFOO=bar\nKEYS=keys_collision_test_value\nNUM=48\nSPACED=%s\nSPECIAL=%s\nUNSET_CHECK=will_be_cleared\n' "$SECRET_ALPHA" "$SPACED_VAL" "$SPECIAL_VAL")
actual_guest_env=$(cat "$JIT_CAPTURE/guest.env")
assert_eq "$actual_guest_env" "$expected_guest_env" "CISEED:/guest.env contents match sorted verbatim KEY=VALUE"

# Verify synthesized selftest.sh syntax under guest bash (3.2 on macOS)
"$GUEST_BASH" -n "$JIT_CAPTURE/selftest.sh"
pass "host JITCONFIG mode populates sorted 0600 CISEED:/guest.env, logs keys only, and unsets GUEST_ENV_*"

# --- 3. Host-side SELFTEST mode also populates CISEED:/guest.env ---
ST_SCRATCH="$TMP_ROOT/st-scratch"
ST_CAPTURE="$TMP_ROOT/st-capture"
mkdir -p "$ST_SCRATCH/tmp" "$ST_CAPTURE"

st_log=$(
    PATH="$STUB_BIN:$PATH" \
    MCOPY_CAPTURE_DIR="$ST_CAPTURE" \
    RUNNER_SELFTEST_SCRIPT="echo custom-selftest" \
    GUEST_ENV_ZEBRA="zval" \
    GUEST_ENV_ALPHA="aval" \
    bash -c '
        set -euo pipefail
        source "$1"
        build_ciseed_image "$2" "$2/seed.img"
        if env | grep -q "^GUEST_ENV_"; then
            echo "LEAKED_GUEST_ENV_VAR" >&2
            exit 1
        fi
    ' _ "$ENTRYPOINT" "$ST_SCRATCH"
)

assert_contains "$st_log" "Populated CISEED:/guest.env (2 var(s): ALPHA, ZEBRA)" "SELFTEST mode logs guest.env keys"
assert_not_contains "$st_log" "zval" "SELFTEST mode does not leak values"
assert_not_contains "$st_log" "aval" "SELFTEST mode does not leak values"
[[ -f "$ST_CAPTURE/guest.env" ]] || fail "CISEED:/guest.env not populated in SELFTEST mode"
assert_eq "$(cat "$ST_CAPTURE/guest.env")" "$(printf 'ALPHA=aval\nZEBRA=zval')" "SELFTEST mode guest.env contents"
assert_eq "$(cat "$ST_CAPTURE/selftest.sh")" "echo custom-selftest" "SELFTEST mode keeps custom selftest.sh"
pass "host SELFTEST mode also populates CISEED:/guest.env and unsets GUEST_ENV_*"

# --- 4. Host-side with zero GUEST_ENV_* variables ---
EMPTY_SCRATCH="$TMP_ROOT/empty-scratch"
EMPTY_CAPTURE="$TMP_ROOT/empty-capture"
mkdir -p "$EMPTY_SCRATCH/tmp" "$EMPTY_CAPTURE"

empty_log=$(
    PATH="$STUB_BIN:$PATH" \
    MCOPY_CAPTURE_DIR="$EMPTY_CAPTURE" \
    ACTIONS_RUNNER_INPUT_JITCONFIG="dummy-jit" \
    bash -c '
        set -euo pipefail
        source "$1"
        build_ciseed_image "$2" "$2/seed.img"
    ' _ "$ENTRYPOINT" "$EMPTY_SCRATCH"
)
[[ ! -e "$EMPTY_CAPTURE/guest.env" ]] || fail "guest.env should not be created when no GUEST_ENV_* vars exist"
assert_not_contains "$empty_log" "guest.env" "no guest.env log when no GUEST_ENV_* vars exist"
pass "host skips CISEED:/guest.env cleanly when no GUEST_ENV_* vars are set"

# --- 5. Host-side validation rejects invalid keys, reserved keys, and CR/LF values ---
assert_host_rejects() {
    local desc="$1"
    local env_assignment="$2"
    local secret_sentinel="$3"
    local out=""
    local rc=0

    # shellcheck disable=SC2016 # inner bash -c expands positional arguments
    out=$(
        env "$env_assignment" bash -c '
            set -euo pipefail
            source "$1"
            collect_guest_env_file "$2"
        ' _ "$ENTRYPOINT" "$TMP_ROOT/reject.env" 2>&1
    ) || rc=$?

    if (( rc == 0 )); then
        fail "expected host rejection for $desc, but succeeded"
    fi
    if [[ -e "$TMP_ROOT/reject.env" ]]; then
        fail "reject.env should not exist after failed validation ($desc)"
    fi
    assert_not_contains "$out" "$secret_sentinel" "host rejection ($desc) must not leak value"
}

assert_host_rejects "invalid leading digit key" "GUEST_ENV_1BAD=secret_1bad" "secret_1bad"
assert_host_rejects "invalid hyphen key" "GUEST_ENV_A-B=secret_hyphen" "secret_hyphen"
assert_host_rejects "empty key" "GUEST_ENV_=secret_empty_key" "secret_empty_key"
assert_host_rejects "invalid dot key" "GUEST_ENV_A.B=secret_dot" "secret_dot"
assert_host_rejects "reserved HOME" "GUEST_ENV_HOME=/secret/home" "/secret/home"
assert_host_rejects "reserved USER" "GUEST_ENV_USER=secret_user" "secret_user"
assert_host_rejects "reserved LOGNAME" "GUEST_ENV_LOGNAME=secret_logname" "secret_logname"
assert_host_rejects "reserved PATH" "GUEST_ENV_PATH=/secret/bin" "/secret/bin"
assert_host_rejects "reserved SHELL" "GUEST_ENV_SHELL=/secret/sh" "/secret/sh"
assert_host_rejects "reserved TMPDIR" "GUEST_ENV_TMPDIR=/secret/tmp" "/secret/tmp"
assert_host_rejects "reserved ACTIONS_RUNNER_INPUT_JITCONFIG" "GUEST_ENV_ACTIONS_RUNNER_INPUT_JITCONFIG=secret_jit1" "secret_jit1"
assert_host_rejects "reserved RUNNER_JITCONFIG" "GUEST_ENV_RUNNER_JITCONFIG=secret_jit2" "secret_jit2"
assert_host_rejects "reserved LD_*" "GUEST_ENV_LD_PRELOAD=/secret/lib.so" "/secret/lib.so"
assert_host_rejects "reserved LD_ exact prefix" "GUEST_ENV_LD_=secret_ld_bare" "secret_ld_bare"
assert_host_rejects "reserved DYLD_*" "GUEST_ENV_DYLD_INSERT_LIBRARIES=/secret/lib.dylib" "/secret/lib.dylib"
assert_host_rejects "reserved DYLD_ exact prefix" "GUEST_ENV_DYLD_=secret_dyld_bare" "secret_dyld_bare"
assert_host_rejects "LF in value" $'GUEST_ENV_MULTI=line1\nsecret_lf_line2' "secret_lf_line2"
assert_host_rejects "CR in value" $'GUEST_ENV_CR=part1\rsecret_cr_part2' "secret_cr_part2"
pass "host rejects invalid keys, all reserved keys, and CR/LF values without leaking values"

# --- 6. Guest-side tests for BOTH synthesized selftest.sh AND scripts/golden-image/macos-ci-boot.sh ---
CURRENT_USER="$(id -un)"

run_guest_suite() {
    local label="$1"
    local script_path="$2"
    local work="$TMP_ROOT/guest-${label}"
    local runner_dir="$work/runner"
    local runner_fresh="$work/runner-fresh"
    mkdir -p "$runner_dir" "$runner_fresh"

    # Fake ./run.sh that records its received env vars and args to a capture file.
    local fake_run="$runner_dir/run.sh"
    cat <<'EOF' > "$fake_run"
#!/usr/bin/env bash
set -euo pipefail
out_file="$PWD/captured-child.txt"
{
    printf 'ARGS=%s\n' "$*"
    printf 'ALPHA=%s\n' "${ALPHA-__UNSET__}"
    printf 'EMPTY=%s (set=%s)\n' "${EMPTY-__UNSET__}" "${EMPTY+yes}"
    printf 'FOO=%s\n' "${FOO-__UNSET__}"
    printf 'KEYS=%s\n' "${KEYS-__UNSET__}"
    printf 'NUM=%s\n' "${NUM-__UNSET__}"
    printf 'SPACED=%s\n' "${SPACED-__UNSET__}"
    printf 'SPECIAL=%s\n' "${SPECIAL-__UNSET__}"
} > "$out_file"
EOF
    chmod 0755 "$fake_run"
    cp "$fake_run" "$runner_fresh/run.sh"

    # Pre-seed $RUNNER_DIR/.env with unrelated lines, comments, prefix-similar key, and duplicate FOO.
    cat <<'EOF' > "$runner_dir/.env"
# Existing runner environment
EXISTING_KEEP=keep me with spaces = 1
FOO_EXTRA=do_not_remove_prefix_match
FOO=stale_first
BACKSLASH_KEEP=a\nb\tc
FOO=stale_second
EOF

    # 6a. Merge into existing .env and launch runner child process via mock sudo + env.
    local guest_log_out=""
    # shellcheck disable=SC2016 # inner bash -c expands positional arguments
    guest_log_out=$(
        "$GUEST_BASH" -c '
            set -uo pipefail
            source "$1"
            if declare -F emit_line >/dev/null 2>&1; then
                emit_line() { printf "%s\n" "$1"; }
            fi
            SUDO_BIN="$2"
            load_and_apply_guest_env "$3" "$4" "$5"
            launch_ephemeral_runner "$4" "$5" "test-jit-token"
        ' _ "$script_path" "$MOCK_SUDO" "$JIT_CAPTURE/guest.env" "$runner_dir" "$CURRENT_USER"
    )

    assert_contains "$guest_log_out" "Applied 8 guest env var(s) from CISEED/guest.env: ALPHA, EMPTY, FOO, KEYS, NUM, SPACED, SPECIAL, UNSET_CHECK" "$label logs only count and key names"
    assert_not_contains "$guest_log_out" "$SECRET_ALPHA" "$label log must not leak secret value"
    assert_not_contains "$guest_log_out" "keys_collision_test_value" "$label log must not leak KEYS value"
    assert_not_contains "$guest_log_out" "$SPACED_VAL" "$label log must not leak spaced value"
    assert_not_contains "$guest_log_out" "$SPECIAL_VAL" "$label log must not leak special value"
    assert_not_contains "$guest_log_out" "bar" "$label log must not leak FOO value"
    assert_not_contains "$guest_log_out" "48" "$label log must not leak NUM value"

    assert_eq "$(file_mode_octal "$runner_dir/.env")" "600" "$label sets mode 0600 on merged .env"
    assert_eq "$(file_owner_name "$runner_dir/.env")" "$CURRENT_USER" "$label sets owner on merged .env"

    local expected_merged
    expected_merged=$(printf '%s\n%s\n%s\n%s\n%s\n' \
        '# Existing runner environment' \
        'EXISTING_KEEP=keep me with spaces = 1' \
        'FOO_EXTRA=do_not_remove_prefix_match' \
        'BACKSLASH_KEEP=a\nb\tc' \
        "$expected_guest_env")
    assert_eq "$(cat "$runner_dir/.env")" "$expected_merged" "$label preserves unrelated .env lines and replaces duplicate FOO cleanly"

    local expected_child
    expected_child=$(printf 'ARGS=--jitconfig test-jit-token\nALPHA=%s\nEMPTY= (set=yes)\nFOO=bar\nKEYS=keys_collision_test_value\nNUM=48\nSPACED=%s\nSPECIAL=%s\n' "$SECRET_ALPHA" "$SPACED_VAL" "$SPECIAL_VAL")
    assert_eq "$(cat "$runner_dir/captured-child.txt")" "$expected_child" "$label passes verbatim env vars and jitconfig to runner child process"

    # 6b. Creating .env from scratch when absent, plus CRLF + duplicate keys in guest.env.
    local crlf_env="$work/crlf-guest.env"
    printf 'FOO=first\r\nNUM=48\r\n\r\nFOO=second\r\n' > "$crlf_env"
    # shellcheck disable=SC2016 # inner bash -c expands positional arguments
    "$GUEST_BASH" -c '
        set -uo pipefail
        source "$1"
        if declare -F emit_line >/dev/null 2>&1; then
            emit_line() { printf "%s\n" "$1"; }
        fi
        load_and_apply_guest_env "$2" "$3" "$4"
    ' _ "$script_path" "$crlf_env" "$runner_fresh" "$CURRENT_USER" >/dev/null

    assert_eq "$(file_mode_octal "$runner_fresh/.env")" "600" "$label sets mode 0600 on new .env"
    assert_eq "$(cat "$runner_fresh/.env")" "$(printf 'FOO=second\nNUM=48')" "$label strips CR and deduplicates guest.env keys"

    # 6c. Absent guest.env is a clean no-op and launches runner under bash 3.2 set -uo pipefail.
    rm -f "$runner_fresh/captured-child.txt"
    # shellcheck disable=SC2016 # inner bash -c expands positional arguments
    "$GUEST_BASH" -c '
        set -uo pipefail
        source "$1"
        if declare -F emit_line >/dev/null 2>&1; then
            emit_line() { printf "%s\n" "$1"; }
        fi
        SUDO_BIN="$2"
        load_and_apply_guest_env "$3" "$4" "$5"
        launch_ephemeral_runner "$4" "$5" "no-env-jit"
    ' _ "$script_path" "$MOCK_SUDO" "$work/does-not-exist.env" "$runner_fresh" "$CURRENT_USER" >/dev/null
    assert_contains "$(cat "$runner_fresh/captured-child.txt")" "ARGS=--jitconfig no-env-jit" "$label launches runner cleanly without guest.env"

    # 6d. Guest-side defense-in-depth rejects invalid/reserved/malformed/NUL guest.env files
    # without modifying $RUNNER_DIR/.env or leaking values.
    local before_env
    before_env=$(cat "$runner_fresh/.env")

    local bad_case bad_file bad_out bad_rc
    for bad_case in \
        "invalid_1bad:1BAD=secret_g1" \
        "invalid_hyphen:A-B=secret_g2" \
        "reserved_path:PATH=secret_g3" \
        "reserved_dyld:DYLD_INSERT_LIBRARIES=secret_g4" \
        "reserved_ld:LD_PRELOAD=secret_g5" \
        "reserved_jit:ACTIONS_RUNNER_INPUT_JITCONFIG=secret_g6" \
        "missing_eq:MALFORMED_SECRET_G7"; do
        local name="${bad_case%%:*}"
        local payload="${bad_case#*:}"
        bad_file="$work/bad-${name}.env"
        printf '%s\n' "$payload" > "$bad_file"
        bad_rc=0
        # shellcheck disable=SC2016 # inner bash -c expands positional arguments
        bad_out=$(
            "$GUEST_BASH" -c '
                set -uo pipefail
                source "$1"
                if declare -F emit_line >/dev/null 2>&1; then
                    emit_line() { printf "%s\n" "$1"; }
                fi
                load_and_apply_guest_env "$2" "$3" "$4"
            ' _ "$script_path" "$bad_file" "$runner_fresh" "$CURRENT_USER" 2>&1
        ) || bad_rc=$?
        if (( bad_rc == 0 )); then
            fail "$label failed to reject bad guest.env case: $name"
        fi
        assert_not_contains "$bad_out" "secret_g" "$label bad case ($name) leaked value"
        assert_not_contains "$bad_out" "MALFORMED_SECRET_G7" "$label bad case ($name) leaked raw line"
    done

    # NUL byte rejection
    bad_file="$work/bad-nul.env"
    printf 'FOO=secret\0nul\n' > "$bad_file"
    bad_rc=0
    # shellcheck disable=SC2016 # inner bash -c expands positional arguments
    bad_out=$(
        "$GUEST_BASH" -c '
            set -uo pipefail
            source "$1"
            if declare -F emit_line >/dev/null 2>&1; then
                emit_line() { printf "%s\n" "$1"; }
            fi
            load_and_apply_guest_env "$2" "$3" "$4"
        ' _ "$script_path" "$bad_file" "$runner_fresh" "$CURRENT_USER" 2>&1
    ) || bad_rc=$?
    if (( bad_rc == 0 )); then
        fail "$label failed to reject NUL byte in guest.env"
    fi
    assert_not_contains "$bad_out" "secret" "$label NUL rejection leaked value"

    # Unreadable guest.env rejection (skip only if running as root where chmod 000 stays readable)
    if [[ "$(id -u)" -ne 0 ]]; then
        bad_file="$work/bad-unreadable.env"
        printf 'FOO=secret_unreadable\n' > "$bad_file"
        chmod 000 "$bad_file"
        bad_rc=0
        # shellcheck disable=SC2016 # inner bash -c expands positional arguments
        bad_out=$(
            "$GUEST_BASH" -c '
                set -uo pipefail
                source "$1"
                if declare -F emit_line >/dev/null 2>&1; then
                    emit_line() { printf "%s\n" "$1"; }
                fi
                load_and_apply_guest_env "$2" "$3" "$4"
            ' _ "$script_path" "$bad_file" "$runner_fresh" "$CURRENT_USER" 2>&1
        ) || bad_rc=$?
        chmod 0600 "$bad_file"
        if (( bad_rc == 0 )); then
            fail "$label failed to reject unreadable guest.env"
        fi
        assert_contains "$bad_out" "not readable" "$label unreadable guest.env logs clear error"
        assert_not_contains "$bad_out" "secret_unreadable" "$label unreadable rejection leaked value"
    fi

    assert_eq "$(cat "$runner_fresh/.env")" "$before_env" "$label did not modify .env on rejected guest.env"
    pass "guest suite ($label) passed end-to-end under $GUEST_BASH"
}

run_guest_suite "synthesized-selftest" "$JIT_CAPTURE/selftest.sh"
run_guest_suite "macos-ci-boot" "$BOOT_SCRIPT"

printf '\nALL %d CHECKS PASSED\n' "$PASS_COUNT"
