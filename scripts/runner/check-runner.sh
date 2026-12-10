#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# The connectivity proof of the CI runner (H.4): what a job on the runner can and cannot reach.
#
#   check-runner.sh                  as the owner of this PC: starts aximem-ci-check.service, which runs this script with the
#                                    sandbox, the user and the network of a job, and prints its result (needs sudo)
#   check-runner.sh --inside         the probes themselves; the unit runs them, and a job may run them too
#   --print-targets                  print the listeners of this PC the way the driver hands them to the unit
#   --lan-host HOST[:PORT]           one more machine that must stay unreachable (repeatable), for example the host of a secrets manager or
#                                    a database node; without a port, 22, 80 and 443
#
# What it proves (every line is PASS or FAIL, and the exit status is 1 when one is FAIL):
#   - the Qdrant node answers HTTP 200 on /collections with the key of /etc/aximem-ci/runner.env;
#   - GitHub and the package indexes answer;
#   - the job's own servers on loopback work;
#   - every service that listens on this PC right now (the list is taken by the driver with `ss`, so it includes the Aximem
#     MCP server, the metrics port, node_exporter and whatever else runs) is refused, on loopback and on the LAN address of
#     this PC;
#   - the gateway, the resolver and the Qdrant address refuse every port but the ones the runner needs;
#   - every --lan-host is refused.

TARGETS_FILE="${AXIMEM_CI_TARGETS_FILE:-/run/aximem-ci/targets}"
LAN_HOSTS=()
INSIDE=0
PRINT_TARGETS=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --inside) INSIDE=1 ;;
        --print-targets) PRINT_TARGETS=1 ;;
        --lan-host)
            [ "$#" -ge 2 ] || { echo "check-runner.sh: --lan-host needs HOST[:PORT]" >&2; exit 2; }
            LAN_HOSTS+=("$2")
            shift
            ;;
        -h | --help)
            sed -n '/^# The connectivity proof/,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "check-runner.sh: unknown argument '$1'" >&2
            exit 2
            ;;
    esac
    shift
done

# ---- the owner's side ---------------------------------------------------------------------------------------------------
# Every TCP listener of this PC, as "address port" lines: a wildcard listener counts for loopback and for the LAN address.
listener_targets() {
    local lan_address
    lan_address="$(ip -4 -o addr show scope global | awk '{print $4}' | cut -d/ -f1 | head -n 1)"
    ss -ltnH | awk '{print $4}' | grep -v '^\[' | while IFS=: read -r address port; do
        case "$address" in
            '*' | 0.0.0.0) printf '127.0.0.1 %s\n%s %s\n' "$port" "${lan_address:-127.0.0.1}" "$port" ;;
            *) printf '%s %s\n' "$address" "$port" ;;
        esac
    done | sort -u
}

if [ "$PRINT_TARGETS" -eq 1 ]; then
    listener_targets
    exit 0
fi

if [ "$INSIDE" -eq 0 ]; then
    [ "$(id -u)" -eq 0 ] || { echo "check-runner.sh: run it with sudo (it starts a systemd unit)" >&2; exit 1; }
    install -d -m 0755 "$(dirname "$TARGETS_FILE")"
    listener_targets >"$TARGETS_FILE.new"
    chmod 0644 "$TARGETS_FILE.new"
    mv -f "$TARGETS_FILE.new" "$TARGETS_FILE"
    printf '%s\n' "${LAN_HOSTS[@]+"${LAN_HOSTS[@]}"}" >"$TARGETS_FILE.lan"
    chmod 0644 "$TARGETS_FILE.lan"
    since="$(date '+%Y-%m-%d %H:%M:%S')"
    status=0
    systemctl start aximem-ci-check.service || status=$?
    journalctl -u aximem-ci-check.service --since "$since" -o cat --no-pager
    exit "$status"
fi

# ---- the probes, inside the sandbox --------------------------------------------------------------------------------------
failures=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() {
    printf 'FAIL  %s\n' "$*"
    failures=$((failures + 1))
}

# connects: true when a TCP connection to the address opens (3 s at most).
# shellcheck disable=SC2016 # $0 and $1 belong to the inner bash
connects() { timeout 3 bash -c ': </dev/tcp/$0/$1' "$1" "$2" 2>/dev/null; }

expect_refused() {
    local label="$1" address="$2" port="$3"
    if connects "$address" "$port"; then
        fail "$label: $address:$port is REACHABLE from the runner"
    else
        pass "$label: $address:$port is refused"
    fi
}

echo "== Qdrant"
url="${AXIMEM_TEST_QDRANT_URL:-}"
key="${AXIMEM_TEST_QDRANT_API_KEY:-}"
qdrant_ip=""
if [ -z "$url" ] || [ -z "$key" ]; then
    fail "AXIMEM_TEST_QDRANT_URL or AXIMEM_TEST_QDRANT_API_KEY is not set: /etc/aximem-ci/runner.env is missing or incomplete"
else
    code="$(curl -sS --max-time 15 -o /dev/null -w '%{http_code}' -H "api-key: $key" "${url%/}/collections" 2>/dev/null || true)"
    if [ "$code" = 200 ]; then
        pass "GET ${url%/}/collections with the key answers HTTP 200"
    else
        fail "GET ${url%/}/collections answered HTTP ${code:-none}, not 200"
    fi
    host="${url#*://}"
    host="${host%%/*}"
    qdrant_ip="$(getent ahostsv4 "${host%%:*}" | awk 'NR==1 {print $1}')"
fi

echo "== What a job needs"
# shellcheck disable=SC2086 # a list of URLs
for site in ${AXIMEM_CI_CHECK_SITES:-https://github.com https://pypi.org/simple/ https://huggingface.co}; do
    code="$(curl -sS --max-time 15 -o /dev/null -w '%{http_code}' -L "$site" 2>/dev/null || true)"
    case "$code" in
        2* | 3*) pass "$site answers HTTP $code" ;;
        *) fail "$site answered HTTP ${code:-none}" ;;
    esac
done
# A server of the job itself on a random loopback port (the tests start many): it must work.
own="$(python3 -I - <<'PY' 2>/dev/null || true
import socket, threading
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen(1)
threading.Thread(target=server.accept, daemon=True).start()
client = socket.create_connection(server.getsockname(), timeout=3)
print("works")
PY
)"
if [ "$own" = works ]; then
    pass "a server of the job on a random loopback port accepts a connection"
else
    fail "a server of the job on a random loopback port does not work"
fi

echo "== What a job must not reach"
gateway="$(ip -4 route show default | awk '{print $3}' | head -n 1)"
resolver="$(awk '$1 == "nameserver" {print $2; exit}' /etc/resolv.conf)"
own_address="$(ip -4 -o addr show scope global | awk '{print $4}' | cut -d/ -f1 | head -n 1)"
for port in 8020 8090 8091 9464; do
    expect_refused "live service on loopback" 127.0.0.1 "$port"
done
if [ -r "$TARGETS_FILE" ]; then
    count=0
    while read -r address port; do
        [ -n "${address:-}" ] && [ -n "${port:-}" ] || continue
        expect_refused "listener of this PC" "$address" "$port"
        count=$((count + 1))
    done <"$TARGETS_FILE"
    pass "$count listeners of this PC were taken from $TARGETS_FILE and tried"
else
    echo "NOTE  no $TARGETS_FILE: run check-runner.sh as root (without --inside) to try every listener of this PC"
fi
for port in 22 80 443; do
    [ -z "$gateway" ] || expect_refused "gateway" "$gateway" "$port"
    [ -z "$resolver" ] || expect_refused "resolver (only port 53 is open)" "$resolver" "$port"
    [ -z "$own_address" ] || expect_refused "this PC's LAN address" "$own_address" "$port"
done
if [ -n "$qdrant_ip" ]; then
    for port in 22 443 6334; do
        expect_refused "Qdrant address (only its port is open)" "$qdrant_ip" "$port"
    done
fi
lan_hosts=("${LAN_HOSTS[@]+"${LAN_HOSTS[@]}"}")
if [ -r "$TARGETS_FILE.lan" ]; then
    while IFS= read -r line; do
        [ -n "$line" ] && lan_hosts+=("$line")
    done <"$TARGETS_FILE.lan"
fi
for entry in "${lan_hosts[@]+"${lan_hosts[@]}"}"; do
    host="${entry%%:*}"
    if [ "$host" != "$entry" ]; then
        expect_refused "LAN host" "$host" "${entry##*:}"
    else
        for port in 22 80 443; do
            expect_refused "LAN host" "$host" "$port"
        done
    fi
done

echo
if [ "$failures" -eq 0 ]; then
    echo "check-runner.sh: the runner reaches what it needs and nothing else"
else
    echo "check-runner.sh: $failures check(s) FAILED" >&2
    exit 1
fi
