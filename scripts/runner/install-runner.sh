#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail
umask 022

# Installs the self-hosted GitHub Actions runner of Axiumine/aximem on the GPU machine, locked down. Run it as root, from a
# checkout of the repository (it copies its helper files from beside itself). Everything it does is described in
# docs/ci-runner.md: the user, the sandbox of the unit, the egress guard, what a job can reach, how to turn it off.
#
#   install-runner.sh install  [options]   install or update; safe to run again
#   install-runner.sh rollback [--all] [--purge] [--token-file FILE]
#                                          undo the last install (--all: every install); --purge also removes the user, its
#                                          directory and, with a removal token, the registration at GitHub
#   install-runner.sh status               what is installed and running
#
# Options of install:
#   --dry-run              print everything it would do, change nothing, and check only what can be checked without root
#   --qdrant-env-file FILE a file with AXIMEM_TEST_QDRANT_URL=... and AXIMEM_TEST_QDRANT_API_KEY=... lines, for example the
#                          .env of a clone. The two values are copied into /etc/aximem-ci/runner.env (0640 root:aximem-ci)
#                          and are never printed. Not needed on a second run: the installed file is kept.
#   --token-file FILE      the one-time registration token (gh api -X POST repos/OWNER/REPO/actions/runners/registration-token
#                          --jq .token); the file is deleted after it is read. Also --token-stdin, or the variable
#                          AXIMEM_CI_REGISTRATION_TOKEN. The token is never put on a command line, never written to a disk
#                          (only to a root-only file in /run for the seconds the registration takes) and never logged.
#   --no-register          install and start the guard but do not register the runner (run again with a token later)
#   --no-start             write everything, enable nothing
#   --reregister           register again although the runner is registered (replaces it at GitHub)
#   --repo OWNER/REPO      default Axiumine/aximem
#   --runner-name NAME     default pcgio-gpu
#   --label LABEL          the one label added to the default ones (self-hosted, Linux, X64); default pcgio-gpu
#   --state-dir DIR        default /var/lib/aximem-ci (the runner, its work directory and the caches: about 25 GiB)
#   --memory-max SIZE      MemoryMax of the unit, default 24G (this PC has 59 GiB and the live services come first)
#   --qdrant-ip IP         default: what the host of the Qdrant URL resolves to
#   --dns IP               default: the first nameserver of /etc/resolv.conf (must not be a loopback address)
#   --runner-tarball FILE  use this file instead of downloading the pinned release (its sha256 is still checked)
#   --root DIR             test mode: write under DIR instead of /, and skip everything that needs the real system

# ---- what is pinned -------------------------------------------------------------------------------------------------------
# The runner release. Bump both together, in a pull request, after reading the release notes; the runner does not update itself.
RUNNER_VERSION="2.338.2"
RUNNER_SHA256="baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40"
RUNNER_URL="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz"

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_USER="aximem-ci"
LIBEXEC=/usr/local/libexec/aximem-ci
CONF_DIR=/etc/aximem-ci
UNIT_DIR=/etc/systemd/system
BACKUP_ROOT=/var/backups/aximem-ci

COMMAND=""
DRY_RUN=0
ROOT=""
REPO="Axiumine/aximem"
RUNNER_NAME="pcgio-gpu"
LABEL="pcgio-gpu"
STATE_DIR="/var/lib/aximem-ci"
MEMORY_MAX="24G"
QDRANT_ENV_FILE=""
QDRANT_IP=""
DNS_IP=""
TOKEN_FILE=""
TOKEN_STDIN=0
REGISTER=1
START=1
REREGISTER=0
TARBALL=""
ALL=0
PURGE=0

PROBLEMS=()
BACKUP_DIR=""
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
TOKEN=""
TEMP_DIRS=()

die() {
    echo "install-runner.sh: $*" >&2
    exit 1
}
say() { printf '%s\n' "$*"; }
p() { printf '%s%s' "$ROOT" "$1"; }
mock() { [ -n "$ROOT" ]; }
# true when nothing may be changed on this machine: a dry run, or the test mode, in which only files under $ROOT are written.
real() { [ "$DRY_RUN" -eq 0 ] && ! mock; }
problem() { PROBLEMS+=("$*"); }

cleanup() {
    local dir
    for dir in "${TEMP_DIRS[@]+"${TEMP_DIRS[@]}"}"; do
        [ -n "$dir" ] && rm -rf -- "${dir:?}"
    done
    rm -f -- "$(p /run/aximem-ci/registration.env)" 2>/dev/null || true
}
trap cleanup EXIT

# A system command: run on the real machine, printed otherwise.
sys() {
    if real; then
        "$@"
    else
        say "  would run: $*"
    fi
}

# ---- arguments ------------------------------------------------------------------------------------------------------------
parse_arguments() {
    COMMAND="${1:-}"
    [ -n "$COMMAND" ] || die "usage: install-runner.sh install|rollback|status [options] (see the top of the file)"
    shift
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --dry-run) DRY_RUN=1 ;;
            --token-stdin) TOKEN_STDIN=1 ;;
            --no-register) REGISTER=0 ;;
            --no-start) START=0 ;;
            --reregister) REREGISTER=1 ;;
            --all) ALL=1 ;;
            --purge) PURGE=1 ;;
            --qdrant-env-file | --token-file | --repo | --runner-name | --label | --state-dir | --memory-max | --qdrant-ip | \
                --dns | --runner-tarball | --root)
                [ "$#" -ge 2 ] || die "$1 needs a value"
                case "$1" in
                    --qdrant-env-file) QDRANT_ENV_FILE="$2" ;;
                    --token-file) TOKEN_FILE="$2" ;;
                    --repo) REPO="$2" ;;
                    --runner-name) RUNNER_NAME="$2" ;;
                    --label) LABEL="$2" ;;
                    --state-dir) STATE_DIR="$2" ;;
                    --memory-max) MEMORY_MAX="$2" ;;
                    --qdrant-ip) QDRANT_IP="$2" ;;
                    --dns) DNS_IP="$2" ;;
                    --runner-tarball) TARBALL="$2" ;;
                    --root) ROOT="${2%/}" ;;
                    *) ;;
                esac
                shift
                ;;
            *) die "unknown option '$1'" ;;
        esac
        shift
    done
    [[ "$REPO" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "--repo must be OWNER/REPO"
    [[ "$RUNNER_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "--runner-name has a character that is not allowed"
    [[ "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]] || die "--label has a character that is not allowed"
    [[ "$MEMORY_MAX" =~ ^[0-9]+[KMGT]?$ ]] || die "--memory-max must look like 24G"
    case "$STATE_DIR" in
        /home | /home/* | /root | /root/* | /media | /media/* | /mnt | /mnt/*)
            die "--state-dir must not be under /home, /root, /media or /mnt: the unit hides those from the runner"
            ;;
        /*) ;;
        *) die "--state-dir must be an absolute path" ;;
    esac
}

# ---- files, backup and manifest ----------------------------------------------------------------------------------------
manifest_file() { p "$BACKUP_ROOT/manifest"; }

# Sets BACKUP_DIR and starts this run's section of the manifest. Never call it in a command substitution or a pipeline:
# the variable would be set in a subshell and the run would be announced again at the next call.
ensure_backup_dir() {
    if [ -z "$BACKUP_DIR" ]; then
        BACKUP_DIR="$(p "$BACKUP_ROOT/$RUN_STAMP")"
        mkdir -p "$BACKUP_DIR/files"
        chmod 0700 "$(p "$BACKUP_ROOT")" "$BACKUP_DIR"
        printf 'run %s\n' "$RUN_STAMP" >>"$(manifest_file)"
    fi
}

record() {
    if [ "$DRY_RUN" -eq 0 ]; then
        ensure_backup_dir
        printf '%s\n' "$*" >>"$(manifest_file)"
    fi
}

# write_file DESTINATION MODE OWNER:GROUP  (the content comes from stdin)
write_file() {
    local destination="$1" mode="$2" owner="$3" target temp saved
    target="$(p "$destination")"
    temp="$(mktemp)"
    TEMP_DIRS+=("$temp")
    cat >"$temp"
    if [ -e "$target" ] && cmp -s "$temp" "$target" && [ "$(stat -c %a "$target")" = "${mode#0}" ]; then
        say "  unchanged  $destination"
        return
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
        say "  would write $destination (mode $mode, $owner)"
        return
    fi
    mkdir -p "$(dirname "$target")"
    ensure_backup_dir
    if [ -e "$target" ]; then
        saved="$BACKUP_DIR/files$destination"
        mkdir -p "$(dirname "$saved")"
        cp -p -- "$target" "$saved"
        record "replaced $destination $saved"
    else
        record "created $destination"
    fi
    install -m "$mode" "$temp" "$target"
    mock || chown "$owner" "$target"
    say "  wrote      $destination"
}

make_dir() {
    local destination="$1" mode="$2" owner="$3"
    if [ "$DRY_RUN" -eq 1 ]; then
        [ -d "$(p "$destination")" ] || say "  would make $destination"
        return
    fi
    if [ ! -d "$(p "$destination")" ]; then
        mkdir -p "$(p "$destination")"
        ensure_backup_dir
        record "dir $destination"
    fi
    chmod "$mode" "$(p "$destination")"
    mock || chown "$owner" "$(p "$destination")"
}

# ---- reading what the owner hands over ------------------------------------------------------------------------------------
# The value of NAME in a KEY=value file, without sourcing it: the last line, with one pair of quotes removed.
env_value() {
    local file="$1" name="$2" value
    value="$(grep -E "^${name}=" "$file" 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
    value="${value#\"}"
    value="${value%\"}"
    value="${value#\'}"
    value="${value%\'}"
    printf '%s' "$value"
}

read_token() {
    if [ -n "$TOKEN_FILE" ]; then
        [ -r "$TOKEN_FILE" ] || die "cannot read the token file $TOKEN_FILE"
        TOKEN="$(tr -d '[:space:]' <"$TOKEN_FILE")"
        [ "$DRY_RUN" -eq 1 ] || rm -f -- "$TOKEN_FILE" # one-time token: consumed
    elif [ "$TOKEN_STDIN" -eq 1 ]; then
        TOKEN="$(tr -d '[:space:]')"
    elif [ -n "${AXIMEM_CI_REGISTRATION_TOKEN:-}" ]; then
        TOKEN="$(printf '%s' "$AXIMEM_CI_REGISTRATION_TOKEN" | tr -d '[:space:]')"
        unset AXIMEM_CI_REGISTRATION_TOKEN
    fi
    if [ -n "$TOKEN" ] && ! [[ "$TOKEN" =~ ^[A-Za-z0-9_=-]{16,}$ ]]; then
        die "the registration token does not look like one (letters, digits, - and _, at least 16 characters)"
    fi
}

ipv4() { [[ "$1" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; }

# ---- preconditions ----------------------------------------------------------------------------------------------------------
need_command() {
    command -v "$1" >/dev/null 2>&1 || [ -x "/usr/sbin/$1" ] || problem "the command '$1' is missing ($2)"
}

check_system() {
    local libraries tool
    # The test mode (--root) runs none of the system tools, so it asks for none of them; a real install and a dry run ask for all.
    for tool in sha256sum tar install getent find bash; do
        need_command "$tool" "coreutils, tar, libc-bin, findutils, bash"
    done
    mock && return 0
    if [ "$(id -u)" -ne 0 ] && [ "$DRY_RUN" -eq 0 ]; then
        problem "run it as root (sudo $0 ...)"
    fi
    [ -d /run/systemd/system ] || problem "systemd is not the init system of this machine"
    for tool in curl setpriv pasta ip git; do
        need_command "$tool" "apt install curl util-linux passt iproute2 git"
    done
    need_command nft "apt install nftables"
    need_command systemctl "systemd"
    need_command systemd-analyze "systemd"
    [ -x /usr/bin/pasta ] || problem "/usr/bin/pasta is missing: the units start it by that path (apt install passt)"
    [ -x /usr/bin/setpriv ] || problem "/usr/bin/setpriv is missing (util-linux)"
    [ -x /usr/bin/bash ] || problem "/usr/bin/bash is missing"
    libraries="$(/sbin/ldconfig -p 2>/dev/null || ldconfig -p 2>/dev/null || true)"
    case "$libraries" in
        *libssl.so*) ;;
        *) problem "libssl is not installed: the runner needs it (apt install libssl3)" ;;
    esac
    if [ -r /proc/sys/user/max_user_namespaces ] && [ "$(cat /proc/sys/user/max_user_namespaces)" = 0 ]; then
        problem "user namespaces are disabled (user.max_user_namespaces = 0): pasta cannot make the namespace of the runner"
    fi
    if [ -r /proc/sys/kernel/apparmor_restrict_unprivileged_userns ] &&
        [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns)" = 1 ]; then
        problem "kernel.apparmor_restrict_unprivileged_userns = 1 stops pasta from making a user namespace"
    fi
    compgen -G "/dev/nvidia[0-9]*" >/dev/null || problem "no /dev/nvidia0: this machine has no NVIDIA GPU or its driver is not loaded"
    [ -c /dev/net/tun ] || problem "/dev/net/tun is missing: pasta needs it"
}

check_secrets_and_network() {
    local url host
    if [ -n "$QDRANT_ENV_FILE" ]; then
        [ -r "$QDRANT_ENV_FILE" ] || problem "cannot read $QDRANT_ENV_FILE"
    elif [ ! -e "$(p "$CONF_DIR/runner.env")" ]; then
        problem "no Qdrant settings: pass --qdrant-env-file FILE (a file with AXIMEM_TEST_QDRANT_URL and AXIMEM_TEST_QDRANT_API_KEY)"
    fi
    url="$(qdrant_value AXIMEM_TEST_QDRANT_URL)"
    if [ -n "$url" ]; then
        [[ "$url" =~ ^https://[A-Za-z0-9.-]+(:[0-9]+)?/?$ ]] || problem "AXIMEM_TEST_QDRANT_URL must be an https URL with a host name, got '$url'"
        host="${url#https://}"
        host="${host%%/*}"
        host="${host%%:*}"
        if [ -z "$QDRANT_IP" ]; then
            QDRANT_IP="$(getent ahostsv4 "$host" 2>/dev/null | awk 'NR==1 {print $1}' || true)"
        fi
        [ -n "$QDRANT_IP" ] || problem "the host of the Qdrant URL ($host) does not resolve: pass --qdrant-ip"
    else
        problem "AXIMEM_TEST_QDRANT_URL is not set in the Qdrant settings"
    fi
    [ -z "$QDRANT_IP" ] || ipv4 "$QDRANT_IP" || problem "the Qdrant address '$QDRANT_IP' is not an IPv4 address"
    [ -n "$(qdrant_value AXIMEM_TEST_QDRANT_API_KEY)" ] || problem "AXIMEM_TEST_QDRANT_API_KEY is not set in the Qdrant settings"
    if [ -z "$DNS_IP" ]; then
        DNS_IP="$(awk '$1 == "nameserver" && $2 !~ /^127\./ && $2 ~ /^[0-9.]+$/ {print $2; exit}' "${AXIMEM_CI_RESOLV_CONF:-/etc/resolv.conf}" 2>/dev/null || true)"
    fi
    if [ -z "$DNS_IP" ]; then
        problem "/etc/resolv.conf names no resolver outside loopback (a stub on 127.0.0.53 is not reachable from the namespace): pass --dns IP"
    fi
    [ -z "$DNS_IP" ] || ipv4 "$DNS_IP" || problem "the resolver '$DNS_IP' is not an IPv4 address"
    case "$DNS_IP" in
        127.*) problem "the resolver $DNS_IP is on loopback: the namespace of the runner has a loopback of its own and cannot reach it" ;;
        *) ;;
    esac
}

# The value of a Qdrant setting: from the file that was handed over, else from the installed runner.env.
qdrant_value() {
    local name="$1" value=""
    if [ -n "$QDRANT_ENV_FILE" ] && [ -r "$QDRANT_ENV_FILE" ]; then
        value="$(env_value "$QDRANT_ENV_FILE" "$name")"
    fi
    if [ -z "$value" ] && [ -r "$(p "$CONF_DIR/runner.env")" ]; then
        value="$(env_value "$(p "$CONF_DIR/runner.env")" "$name")"
    fi
    printf '%s' "$value"
}

check_account() {
    local groups
    if mock || ! getent passwd "$RUNNER_USER" >/dev/null 2>&1; then
        return
    fi
    groups="$(id -nG "$RUNNER_USER")"
    case " $groups " in
        *" docker "* | *" sudo "* | *" wheel "* | *" root "* | *" adm "* | *" disk "* | *" lxd "* | *" libvirt "*)
            problem "the user $RUNNER_USER exists and is in a privileged group ($groups): remove it from them first"
            ;;
        *) ;;
    esac
    [ "$(getent passwd "$RUNNER_USER" | cut -d: -f7)" = /usr/sbin/nologin ] ||
        problem "the user $RUNNER_USER exists with a login shell: it must be /usr/sbin/nologin"
}

check_disk() {
    local parent free
    parent="$(p "$STATE_DIR")"
    while [ ! -d "$parent" ]; do parent="$(dirname "$parent")"; done
    free="$(df --output=avail -BG "$parent" | tail -n 1 | tr -dc '0-9')"
    [ "${free:-0}" -ge 40 ] || problem "only ${free:-0} GiB free under $parent, 40 GiB are needed (runner, caches, models, engines)"
}

check_sources() {
    local file
    for file in guard.sh run-runner.sh register.sh job-started.sh job-completed.sh check-runner.sh \
        units/sandbox.conf units/aximem-ci-guard.service units/aximem-ci-runner.service.in \
        units/aximem-ci-register.service.in units/aximem-ci-check.service.in; do
        [ -r "$HERE/$file" ] || problem "$HERE/$file is missing: run the installer from a complete checkout"
    done
    if [ -n "$TARBALL" ] && [ ! -r "$TARBALL" ]; then
        problem "cannot read $TARBALL"
    fi
}

report_problems() {
    if [ "${#PROBLEMS[@]}" -gt 0 ]; then
        echo "install-runner.sh: the preconditions are not met:" >&2
        printf '  - %s\n' "${PROBLEMS[@]}" >&2
        exit 1
    fi
    say "preconditions: all met"
}

# ---- units ---------------------------------------------------------------------------------------------------------------
device_allow_lines() {
    local device found=0
    for device in /dev/nvidia[0-9]*; do
        [ -e "$device" ] || continue
        printf 'DeviceAllow=%s rw\n' "$device"
        found=1
    done
    [ "$found" -eq 1 ] || printf 'DeviceAllow=/dev/nvidia0 rw\n'
}

render_unit() {
    local template="$1" sandbox text
    sandbox="$(sed '1,/^$/d' "$HERE/units/sandbox.conf")" # without its header block
    text="$(<"$HERE/units/$template")"
    text="${text//@SANDBOX@/$sandbox}"
    text="${text//@DEVICE_ALLOW@/$(device_allow_lines)}"
    text="${text//@STATE@/$STATE_DIR}"
    text="${text//@QDRANT_IP@/$QDRANT_IP}"
    text="${text//@DNS_IP@/$DNS_IP}"
    text="${text//@MEMORY_MAX@/$MEMORY_MAX}"
    printf '%s\n' "$text"
}

# ---- install ------------------------------------------------------------------------------------------------------------------
make_account() {
    if mock || [ "$DRY_RUN" -eq 1 ]; then
        say "  would create the group and the user $RUNNER_USER (system, no login, no sudo, home $STATE_DIR/home)"
        return
    fi
    if ! getent group "$RUNNER_USER" >/dev/null; then
        groupadd --system "$RUNNER_USER"
        record "group $RUNNER_USER"
    fi
    if ! getent passwd "$RUNNER_USER" >/dev/null; then
        useradd --system --gid "$RUNNER_USER" --home-dir "$STATE_DIR/home" --no-create-home --shell /usr/sbin/nologin \
            --comment "Aximem CI runner" "$RUNNER_USER"
        record "user $RUNNER_USER"
    fi
    passwd --lock "$RUNNER_USER" >/dev/null
    say "  user       $RUNNER_USER ($(id -u "$RUNNER_USER")): no login, password locked"
}

make_directories() {
    local owner="$RUNNER_USER:$RUNNER_USER" sub
    make_dir "$LIBEXEC" 0755 root:root
    make_dir "$CONF_DIR" 0750 "root:$RUNNER_USER"
    make_dir "$STATE_DIR" 0750 "$owner"
    for sub in home cache data config runner; do
        make_dir "$STATE_DIR/$sub" 0700 "$owner"
    done
    make_dir "$BACKUP_ROOT" 0700 root:root
}

fetch_runner() {
    local tarball="$TARBALL" workdir expected="$RUNNER_SHA256" actual
    mock && expected="${AXIMEM_CI_RUNNER_SHA256:-$RUNNER_SHA256}"
    if [ -e "$(p "$STATE_DIR/runner/.aximem-ci-version")" ] &&
        [ "$(cat "$(p "$STATE_DIR/runner/.aximem-ci-version")")" = "$RUNNER_VERSION" ]; then
        say "  unchanged  runner $RUNNER_VERSION is already unpacked"
        return
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
        say "  would download $RUNNER_URL (sha256 $RUNNER_SHA256), check it and unpack it into $STATE_DIR/runner"
        return
    fi
    workdir="$(mktemp -d)"
    TEMP_DIRS+=("$workdir")
    if [ -z "$tarball" ]; then
        tarball="$workdir/runner.tar.gz"
        curl --fail --silent --show-error --location --proto '=https' --tlsv1.2 --output "$tarball" "$RUNNER_URL"
    fi
    actual="$(sha256sum "$tarball" | cut -d' ' -f1)"
    [ "$actual" = "$expected" ] || die "the runner archive has sha256 $actual, the pinned value is $expected: not unpacking it"
    mkdir -p "$(p "$STATE_DIR/runner")"
    tar -xzf "$tarball" -C "$(p "$STATE_DIR/runner")"
    printf '%s\n' "$RUNNER_VERSION" >"$(p "$STATE_DIR/runner/.aximem-ci-version")"
    mock || chown -R "$RUNNER_USER:$RUNNER_USER" "$STATE_DIR/runner"
    record "unpacked $STATE_DIR/runner $RUNNER_VERSION"
    say "  unpacked   runner $RUNNER_VERSION (sha256 checked) into $STATE_DIR/runner"
}

write_manifest() {
    local runner content
    runner="$(p "$STATE_DIR/runner")"
    [ -d "$runner/bin" ] || return 0
    # The files a job could change to leave a different runner behind. The runner writes none of them while it works; the hook
    # job-started.sh checks this list before every job.
    content="$(cd "$runner" && find bin externals -type f -print0 | sort -z | xargs -0 sha256sum
        for file in config.sh env.sh run.sh safe_sleep.sh run-helper.sh.template; do
            [ -f "$file" ] && sha256sum "$file"
        done)"
    write_file "$LIBEXEC/runner.sha256" 0644 root:root <<<"$content"
}

install_helpers() {
    local file
    for file in guard.sh run-runner.sh register.sh job-started.sh job-completed.sh check-runner.sh; do
        write_file "$LIBEXEC/$file" 0755 root:root <"$HERE/$file"
    done
}

write_settings() {
    local port url
    url="$(qdrant_value AXIMEM_TEST_QDRANT_URL)"
    port="${url##*:}"
    [[ "$port" =~ ^[0-9]+$ ]] || port=443
    write_file "$CONF_DIR/net.conf" 0644 root:root <<EOF
# Read by guard.sh (aximem-ci-guard.service). Written by install-runner.sh.
RUNNER_USER=$RUNNER_USER
QDRANT_IP=$QDRANT_IP
QDRANT_PORT=$port
DNS_IP=$DNS_IP
EOF
    # The key: copied from the file that was handed over (or kept from the installed file), never printed.
    write_file "$CONF_DIR/runner.env" 0640 "root:$RUNNER_USER" <<EOF
# Environment of every job on the runner (EnvironmentFile of the units). Root-owned, group-readable, never in a repository.
# The key is the one of the Qdrant cluster: see "Known risks" in docs/ci-runner.md before widening who can trigger a job.
AXIMEM_TEST_QDRANT_URL=$(qdrant_value AXIMEM_TEST_QDRANT_URL)
AXIMEM_TEST_QDRANT_API_KEY=$(qdrant_value AXIMEM_TEST_QDRANT_API_KEY)
EOF
}

write_units() {
    local unit
    write_file "$UNIT_DIR/aximem-ci-guard.service" 0644 root:root <"$HERE/units/aximem-ci-guard.service"
    for unit in runner register check; do
        write_file "$UNIT_DIR/aximem-ci-$unit.service" 0644 root:root <<<"$(render_unit "aximem-ci-$unit.service.in")"
    done
}

verify_units() {
    real || return 0
    local unit
    for unit in guard runner register check; do
        systemd-analyze verify "$UNIT_DIR/aximem-ci-$unit.service" 2>&1 | sed 's/^/  systemd-analyze: /' || true
    done
}

register_runner() {
    [ "$REGISTER" -eq 1 ] || { say "  skipped    registration (--no-register)"; return; }
    if [ -e "$(p "$STATE_DIR/runner/.runner")" ] && [ "$REREGISTER" -eq 0 ]; then
        say "  unchanged  the runner is already registered (use --reregister to replace it)"
        return
    fi
    [ -n "$TOKEN" ] || { say "  skipped    registration: no token given (use --token-file, or run again with one)"; return; }
    if ! real; then
        say "  would register the runner $RUNNER_NAME with the labels self-hosted,Linux,X64,$LABEL at https://github.com/$REPO"
        return
    fi
    install -d -m 0755 -o root -g root /run/aximem-ci
    (
        umask 077
        {
            printf 'AXIMEM_CI_TASK=register\n'
            printf 'ACTIONS_RUNNER_INPUT_TOKEN=%s\n' "$TOKEN"
            printf 'AXIMEM_CI_REPO_URL=https://github.com/%s\n' "$REPO"
            printf 'AXIMEM_CI_RUNNER_NAME=%s\n' "$RUNNER_NAME"
            printf 'AXIMEM_CI_LABELS=%s\n' "$LABEL"
        } >/run/aximem-ci/registration.env
    )
    TOKEN=""
    if systemctl start aximem-ci-register.service; then
        say "  registered the runner $RUNNER_NAME at https://github.com/$REPO"
    else
        journalctl -u aximem-ci-register.service -n 30 -o cat --no-pager >&2 || true
        rm -f /run/aximem-ci/registration.env
        die "the registration failed (the token is valid for one hour and one use: ask for a new one)"
    fi
    rm -f /run/aximem-ci/registration.env
}

start_units() {
    if [ "$START" -eq 0 ]; then
        say "  skipped    enabling the units (--no-start)"
        return
    fi
    sys systemctl daemon-reload
    sys systemctl enable --now aximem-ci-guard.service
    real && { /usr/local/libexec/aximem-ci/guard.sh check && say "  the egress guard is loaded"; }
    register_runner
    if real && [ ! -e "$(p "$STATE_DIR/runner/.runner")" ]; then
        say "  not started: the runner is not registered yet"
        return
    fi
    sys systemctl enable --now aximem-ci-runner.service
    record "enabled aximem-ci-guard.service aximem-ci-runner.service"
}

do_install() {
    check_system
    check_account
    check_sources
    check_disk
    check_secrets_and_network
    report_problems
    read_token
    say "installing the CI runner $RUNNER_VERSION for $REPO (state $STATE_DIR)"
    say "  the runner will reach: Qdrant at $QDRANT_IP (TCP $(qdrant_value AXIMEM_TEST_QDRANT_URL | sed 's/.*://; s#/.*##')), the resolver $DNS_IP (port 53), the public Internet; nothing else"
    make_account
    make_directories
    fetch_runner
    write_manifest
    install_helpers
    write_settings
    write_units
    verify_units
    start_units
    if real && [ "$START" -eq 1 ] && [ -e "$STATE_DIR/runner/.runner" ]; then
        say
        say "running the connectivity proof (check-runner.sh) as the runner:"
        "$HERE/check-runner.sh" || say "the proof FAILED: read the lines above before relying on the runner"
    fi
    say
    say "done. Next: docs/ci-runner.md (what to expect, how to turn it off). Backups: $BACKUP_ROOT"
}

# ---- rollback and status -------------------------------------------------------------------------------------------------------
do_rollback() {
    local manifest lines run_start line action rest path saved
    manifest="$(manifest_file)"
    [ -r "$manifest" ] || die "no manifest at $manifest: nothing to roll back"
    lines="$(grep -n '^run ' "$manifest" | cut -d: -f1)"
    run_start="$(printf '%s\n' "$lines" | tail -n 1)"
    [ -n "$run_start" ] || die "the manifest $manifest names no run: nothing to roll back"
    [ "$ALL" -eq 1 ] && run_start=1
    say "rolling back from line $run_start of $manifest"
    if real; then
        systemctl disable --now aximem-ci-runner.service aximem-ci-guard.service 2>/dev/null || true
        if [ "$PURGE" -eq 1 ] && [ -n "$TOKEN_FILE" ] && [ -e "$STATE_DIR/runner/.runner" ]; then
            read_token
            install -d -m 0755 /run/aximem-ci
            (umask 077; printf 'AXIMEM_CI_TASK=remove\nACTIONS_RUNNER_INPUT_TOKEN=%s\n' "$TOKEN" >/run/aximem-ci/registration.env)
            systemctl start aximem-ci-register.service || say "could not remove the registration: delete it in the repository settings"
            rm -f /run/aximem-ci/registration.env
        fi
    fi
    while IFS= read -r line; do
        action="${line%% *}"
        rest="${line#* }"
        case "$action" in
            replaced)
                path="${rest%% *}"
                saved="${rest#* }"
                if [ "$DRY_RUN" -eq 1 ]; then say "  would restore $path"; else cp -p -- "$saved" "$(p "$path")" && say "  restored   $path"; fi
                ;;
            created)
                if [ "$DRY_RUN" -eq 1 ]; then say "  would remove $rest"; else rm -f -- "$(p "$rest")" && say "  removed    $rest"; fi
                ;;
            *) ;;
        esac
    done < <(tail -n +"$run_start" "$manifest" | tac)
    sys systemctl daemon-reload
    if [ "$PURGE" -eq 1 ]; then
        purge
    else
        say "kept: the user $RUNNER_USER, $STATE_DIR (the runner, its caches) and the registration at GitHub; --purge removes the first two"
    fi
}

purge() {
    if real; then
        userdel "$RUNNER_USER" 2>/dev/null || true
        groupdel "$RUNNER_USER" 2>/dev/null || true
        rm -rf -- "${STATE_DIR:?}"
        rm -rf -- "${CONF_DIR:?}"
        rm -rf -- "${LIBEXEC:?}"
    else
        say "  would remove the user $RUNNER_USER, $STATE_DIR, $CONF_DIR and $LIBEXEC"
    fi
    say "the runner may still be listed at https://github.com/$REPO/settings/actions/runners: delete it there if it is"
}

do_status() {
    say "pinned runner: $RUNNER_VERSION"
    if [ -e "$(p "$STATE_DIR/runner/.aximem-ci-version")" ]; then
        say "installed:     $(cat "$(p "$STATE_DIR/runner/.aximem-ci-version")")"
    else
        say "installed:     nothing under $STATE_DIR/runner"
    fi
    if [ -e "$(p "$STATE_DIR/runner/.runner")" ]; then say "registered:    yes"; else say "registered:    no"; fi
    if ! mock; then
        local unit
        for unit in aximem-ci-guard aximem-ci-runner; do
            say "$unit: $(systemctl is-active "$unit.service" 2>/dev/null || true), $(systemctl is-enabled "$unit.service" 2>/dev/null || true)"
        done
        "$LIBEXEC/guard.sh" check 2>&1 && say "egress guard:  loaded" || true
    fi
}

parse_arguments "$@"
case "$COMMAND" in
    install) do_install ;;
    rollback) do_rollback ;;
    status) do_status ;;
    *) die "unknown command '$COMMAND' (install, rollback or status)" ;;
esac
