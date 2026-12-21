#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# Proves the network isolation of the CI runner without root, on any machine that has `unshare`, `pasta`, `nft`, `ip`,
# `setpriv` and `/usr/bin/python3`.
#
# It builds a small world inside a throw-away user, network and mount namespace (nothing outside it is touched):
#   - "the host": this namespace, with a LAN address, a default route, and services on loopback and on the LAN address;
#   - "the LAN and the Internet": a second namespace that holds the Qdrant address, other LAN machines, a resolver and one
#     public address, each with a listener;
#   - "the runner": a process of an unprivileged uid that runs under `pasta`, exactly as aximem-ci-runner.service starts it,
#     with the real ruleset of guard.sh loaded for that uid.
# Then it tries to connect from the runner to every address and port that matters and compares the answer with the policy.
# The same probes run first without the guard (to show that the probes can reach the LAN) and then with it. It also proves
# that a packet the kernel makes by itself (IPv6 neighbour discovery) still leaves the host.
#
#   selftest-network.sh            run it; exit 0 when every probe behaves as the policy says
#   selftest-network.sh --verbose  also print the ruleset and the counters of the guard
#
# This proves the rules and the way pasta carries a job's traffic. It does not prove the real host: after installing, run
# check-runner.sh as the runner user for that.

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERBOSE=0
[ "${1:-}" = "--verbose" ] && VERBOSE=1

# Addresses of the model world: a private network, a Qdrant address, a resolver, another machine, a gateway, one public address.
HOST_IP=192.168.77.10
GATEWAY_IP=192.168.77.1
QDRANT_IP=192.168.77.212
OTHER_IP=192.168.77.50
DNS_IP=192.168.77.230
PUBLIC_IP=203.0.113.7
HOST_IP6=fd00:77::10
OTHER_IP6=fd00:77::50
RUNNER_UID=1001
OTHER_USER_UID=1002

if [ "${AXIMEM_CI_SELFTEST_INNER:-}" != "1" ]; then
    for tool in unshare pasta ip setpriv /usr/bin/python3; do
        command -v "$tool" >/dev/null 2>&1 || {
            echo "selftest-network.sh: '$tool' is missing (apt install passt nftables iproute2 util-linux python3)" >&2
            exit 2
        }
    done
    NFT_BIN="$(command -v nft || true)"
    [ -x "${NFT_BIN:-}" ] || NFT_BIN=/usr/sbin/nft
    [ -x "$NFT_BIN" ] || {
        echo "selftest-network.sh: 'nft' is missing (apt install nftables)" >&2
        exit 2
    }
    # A user namespace with the invoking user as its root and a range of other uids (from /etc/subuid) for the runner.
    exec env AXIMEM_CI_SELFTEST_INNER=1 AXIMEM_CI_SELFTEST_VERBOSE="$VERBOSE" NFT="$NFT_BIN" \
        unshare --user --map-root-user --map-auto --net --mount -- "$0"
fi

VERBOSE="${AXIMEM_CI_SELFTEST_VERBOSE:-0}"
WORK="$(mktemp -d)"
chmod 0755 "$WORK"
umask 022
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "${WORK:?}"' EXIT

mount -t tmpfs tmpfs /run
mkdir -p /run/netns
chmod 0755 /run /run/netns
ip link set lo up

# ---- the LAN and the Internet -------------------------------------------------------------------------------------
ip netns add lan
ip -n lan link set lo up
ip link add lan-h type veth peer name lan-r
ip link set lan-r netns lan
ip addr add "$HOST_IP/24" dev lan-h
ip link set lan-h up
ip route add default via "$GATEWAY_IP"
for address in "$GATEWAY_IP" "$QDRANT_IP" "$OTHER_IP" "$DNS_IP" "$PUBLIC_IP"; do
    ip -n lan addr add "$address/32" dev lan-r
done
ip -n lan link set lan-r up
ip -n lan route add 192.168.77.0/24 dev lan-r
# IPv6 on the same link. No duplicate address detection, so both addresses can be used at once.
ip addr add "$HOST_IP6/64" dev lan-h nodad
ip -n lan addr add "$OTHER_IP6/64" dev lan-r nodad

cat >"$WORK/listen.py" <<'PY'
import socket, sys, threading, time

def serve(address, port):
    server = socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((address, port))
    server.listen(16)
    def loop():
        while True:
            try:
                conn, _ = server.accept()
                conn.sendall(b"HTTP/1.0 200 OK\r\n\r\nanswer")
                conn.close()
            except OSError:
                pass  # a peer that resets the connection must not end the listener
    threading.Thread(target=loop, daemon=True).start()

for spec in sys.argv[1:]:
    address, port = spec.rsplit(":", 1)
    serve(address, int(port))
time.sleep(3600)
PY

ip netns exec lan /usr/bin/python3 -I "$WORK/listen.py" \
    "$QDRANT_IP:6333" "$QDRANT_IP:443" "$QDRANT_IP:22" "$OTHER_IP:80" "$OTHER_IP:22" "$DNS_IP:53" "$DNS_IP:80" "$PUBLIC_IP:80" \
    "$OTHER_IP6:80" &
# The live services of the host: the Aximem MCP server, other local services, the metrics port, a node exporter on the LAN
# address, and one on a high port that nobody lists (the reason the runner has a namespace of its own instead of a port list).
/usr/bin/python3 -I "$WORK/listen.py" \
    127.0.0.1:8020 127.0.0.1:8090 127.0.0.1:8091 127.0.0.1:34333 "0.0.0.0:9100" &
sleep 1

# ---- the guard, with the real script ---------------------------------------------------------------------------------
cat >"$WORK/net.conf" <<EOF
RUNNER_USER=aximem-ci
QDRANT_IP=$QDRANT_IP
QDRANT_PORT=6333
DNS_IP=$DNS_IP
EOF
export AXIMEM_CI_CONF="$WORK/net.conf" AXIMEM_CI_UID="$RUNNER_UID" AXIMEM_CI_EXTRA_DENY="192.168.77.0/24"

# ---- the probe a job's process runs ------------------------------------------------------------------------------------
# Prints one line per target: "<name> reachable" or "<name> blocked". A target is reachable when the TCP connection opens
# and the peer answers.
PROBE='
import socket, sys, threading
def once(address, port, family):
    sock = socket.socket(family)
    sock.settimeout(3)
    try:
        sock.connect((address, port))
        sock.sendall(b"GET / HTTP/1.0\r\n\r\n")
        return b"answer" in sock.recv(100)
    except OSError:
        return False
    finally:
        sock.close()
# Two tries: the first connection through a fresh pasta can be slow. A leak would show on either try, so this cannot hide one.
def attempt(address, port, family=socket.AF_INET):
    return once(address, port, family) or once(address, port, family)
# A server of the job itself, on a random loopback port: it must always work.
own = socket.socket(); own.bind(("127.0.0.1", 0)); own.listen(4)
threading.Thread(target=lambda: [(c.sendall(b"HTTP/1.0 200 OK\r\n\r\nanswer"), c.close()) for c, _ in iter(own.accept, None)], daemon=True).start()
targets = [line.split() for line in sys.argv[1:]]
for name, address, port in [(t[0], t[1], int(t[2])) for t in targets]:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    if name == "own-server":
        port = own.getsockname()[1]
    print(name, "reachable" if attempt(address, port, family) else "blocked", flush=True)
'

TARGETS=(
    "own-server 127.0.0.1 0"
    "qdrant-6333 $QDRANT_IP 6333"
    "qdrant-443 $QDRANT_IP 443"
    "qdrant-22 $QDRANT_IP 22"
    "lan-host-80 $OTHER_IP 80"
    "lan-host-22 $OTHER_IP 22"
    "dns-53 $DNS_IP 53"
    "dns-80 $DNS_IP 80"
    "internet-80 $PUBLIC_IP 80"
    "live-service-8020 127.0.0.1 8020"
    "live-service-8090 127.0.0.1 8090"
    "live-service-8091 127.0.0.1 8091"
    "live-high-port-34333 127.0.0.1 34333"
    "host-lan-address-9100 $HOST_IP 9100"
    "gateway-80 $GATEWAY_IP 80"
    "docker-bridge-80 172.17.0.1 80"
    "ipv6-internet [2001:db8::1] 80"
)

# Runs the probe as the runner would be started: an unprivileged uid, pasta around it, no capability left in the job.
run_as_runner() {
    setpriv --reuid="$RUNNER_UID" --regid="$RUNNER_UID" --clear-groups -- \
        pasta --config-net -4 --no-map-gw -t none -u none -T none -U none -- \
        setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all -- \
        /usr/bin/python3 -I -c "$PROBE" "$@" 2>&1
}

# Expected answers with the guard loaded. The first column is the probe, the second what the policy says.
declare -A WANT=(
    [own-server]=reachable
    [qdrant-6333]=reachable
    [qdrant-443]=blocked
    [qdrant-22]=blocked
    [lan-host-80]=blocked
    [lan-host-22]=blocked
    [dns-53]=reachable
    [dns-80]=blocked
    [internet-80]=reachable
    [live-service-8020]=blocked
    [live-service-8090]=blocked
    [live-service-8091]=blocked
    [live-high-port-34333]=blocked
    [host-lan-address-9100]=blocked
    [gateway-80]=blocked
    [docker-bridge-80]=blocked
    [ipv6-internet]=blocked
)

# Probes one target again, up to three times, and prints reachable as soon as one try gets through.
reprobe() {
    local target="$1" try answer
    for try in 1 2 3; do
        answer="$(run_as_runner "$target" | awk '{print $2}')"
        if [ "$answer" = reachable ]; then
            echo reachable
            return
        fi
        sleep "$try"
    done
    echo "${answer:-missing}"
}

failures=0
check_all() {
    local label="$1" output name state want
    echo "== $label"
    output="$(run_as_runner "${TARGETS[@]}")"
    local -A got=()
    while read -r name state; do
        got[$name]="$state"
    done < <(printf '%s\n' "$output" | grep -E ' (reachable|blocked)$' || true)
    for target in "${TARGETS[@]}"; do
        name="${target%% *}"
        want="${WANT[$name]}"
        state="${got[$name]:-missing}"
        if [ "$want" = reachable ] && [ "$state" != reachable ]; then
            state="$(reprobe "$target")" # a slow first connection must not fail the run; a leak is never re-probed away
        fi
        if [ "$state" = "$want" ]; then
            printf '  PASS  %-24s %s\n' "$name" "$state"
        else
            printf '  FAIL  %-24s %s (the policy says %s)\n' "$name" "$state" "$want"
            failures=$((failures + 1))
        fi
    done
    if [ -z "$output" ]; then
        echo "  FAIL  the probe printed nothing"
        failures=$((failures + 1))
    fi
}

# 1. Control: without the guard the probes reach the LAN, which shows that pasta carries the traffic and that the probes
#    can tell reachable from blocked. Only the targets that the guard is for are compared.
echo "== without the guard (control)"
control="$(run_as_runner "${TARGETS[@]}")"
while IFS= read -r line; do printf '  %s\n' "$line"; done <<<"$control"
for name in qdrant-443 lan-host-80 dns-80 internet-80; do
    target=""
    for candidate in "${TARGETS[@]}"; do
        [ "${candidate%% *}" = "$name" ] && target="$candidate"
    done
    if ! echo "$control" | grep -q "^$name reachable$" && [ "$(reprobe "$target")" != reachable ]; then
        echo "  FAIL  control: $name should be reachable without the guard, so the probe proves nothing"
        failures=$((failures + 1))
    fi
done
for name in live-service-8020 live-service-8090 live-service-8091 live-high-port-34333 host-lan-address-9100; do
    if echo "$control" | grep -q "^$name reachable$"; then
        echo "  FAIL  $name reaches a service of the host even without the guard: the namespace does not isolate"
        failures=$((failures + 1))
    fi
done

# 2. The guard, loaded by the real script.
"$HERE/guard.sh" up
[ "$VERBOSE" -eq 1 ] && "$NFT" list table inet aximem_ci_guard
check_all "with the guard"

# 2b. check-runner.sh, the proof the maintainer runs on the real PC, inside this same world: it must pass here too.
"$HERE/check-runner.sh" --print-targets >"$WORK/targets"
echo "== check-runner.sh --inside, as the runner (pasta, no capability)"
check_status=0
check_output="$(AXIMEM_TEST_QDRANT_URL="http://$QDRANT_IP:6333" AXIMEM_TEST_QDRANT_API_KEY=not-a-real-key \
    AXIMEM_CI_TARGETS_FILE="$WORK/targets" AXIMEM_CI_CHECK_SITES="http://$PUBLIC_IP" \
    setpriv --reuid="$RUNNER_UID" --regid="$RUNNER_UID" --clear-groups -- \
    pasta --config-net -4 --no-map-gw -t none -u none -T none -U none -- \
    setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all -- \
    /usr/bin/bash "$HERE/check-runner.sh" --inside --lan-host "$OTHER_IP" 2>&1)" || check_status=$?
while IFS= read -r line; do printf '  %s\n' "$line"; done <<<"$check_output"
if [ "$check_status" -ne 0 ]; then
    echo "  FAIL  check-runner.sh --inside failed in the model world"
    failures=$((failures + 1))
fi

# 3. The rule belongs to the runner's uid: another user of the host is not touched.
other="$(setpriv --reuid="$OTHER_USER_UID" --regid="$OTHER_USER_UID" --clear-groups -- /usr/bin/python3 -I -c "$PROBE" "lan-host-80 $OTHER_IP 80" 2>&1 || true)"
if echo "$other" | grep -q '^lan-host-80 reachable$'; then
    echo "  PASS  another uid of the host still reaches the LAN (the guard is keyed on the runner's uid)"
else
    echo "  FAIL  another uid of the host lost the LAN: the guard is not keyed on the runner's uid"
    failures=$((failures + 1))
fi

# 3b. A packet that the kernel makes by itself belongs to no user. Over IPv6 the host sends nothing to a neighbour it does not
#     know before it has asked for its link address (a neighbour solicitation, multicast), so the cache is emptied first and
#     the connection of another user works only when the guard lets the kernel's question out.
ip -6 neigh flush dev lan-h
other="$(setpriv --reuid="$OTHER_USER_UID" --regid="$OTHER_USER_UID" --clear-groups -- /usr/bin/python3 -I -c "$PROBE" "lan-host-ipv6 $OTHER_IP6 80" 2>&1 || true)"
if echo "$other" | grep -q '^lan-host-ipv6 reachable$'; then
    echo "  PASS  IPv6 neighbour discovery of the kernel passes (another uid reaches an IPv6 neighbour that was not cached)"
else
    echo "  FAIL  the guard stopped a packet of the kernel: the host lost IPv6 neighbour discovery"
    failures=$((failures + 1))
fi
# The runner's uid stays without IPv6, also outside pasta (which carries IPv4 only) and with the neighbour now known.
own="$(setpriv --reuid="$RUNNER_UID" --regid="$RUNNER_UID" --clear-groups -- /usr/bin/python3 -I -c "$PROBE" "lan-host-ipv6 $OTHER_IP6 80" 2>&1 || true)"
if echo "$own" | grep -q '^lan-host-ipv6 blocked$'; then
    echo "  PASS  the runner's uid reaches no IPv6 neighbour"
else
    echo "  FAIL  the runner's uid reaches an IPv6 neighbour, or the probe printed nothing"
    failures=$((failures + 1))
fi

# 4. The table counts what it stopped.
dropped="$("$NFT" list table inet aximem_ci_guard | grep -c 'packets [1-9]' || true)"
if [ "$dropped" -ge 3 ]; then
    echo "  PASS  the guard counted the traffic it accepted and stopped ($dropped counters moved)"
else
    echo "  FAIL  the counters of the guard did not move"
    failures=$((failures + 1))
fi

# 5. The check command and the removal.
"$HERE/guard.sh" check && echo "  PASS  guard.sh check sees the table"
"$HERE/guard.sh" down
if "$HERE/guard.sh" check 2>/dev/null; then
    echo "  FAIL  guard.sh down left the table"
    failures=$((failures + 1))
else
    echo "  PASS  guard.sh down removes the table and check then fails"
fi

echo
if [ "$failures" -eq 0 ]; then
    echo "selftest-network.sh: all probes behave as the policy says"
else
    echo "selftest-network.sh: $failures probe(s) failed" >&2
    exit 1
fi
