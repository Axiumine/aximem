#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# Egress guard of the Aximem CI runner: the nft table `inet aximem_ci_guard`, keyed on the uid of the runner user.
#
# Why the uid: the runner starts inside a user and network namespace made by `pasta` (see docs/ci-runner.md), so every
# connection a job makes leaves the host through one process of the runner user. This table decides where that process may
# connect. It is the same pattern as the `aximem_guard` table that protects the metrics port, and it is loaded by a
# oneshot unit (aximem-ci-guard.service) that this script serves.
#
# The table hooks the output of the whole host, so it has two chains: `output` sends the packets of the runner uid to
# `runner`, which holds the policy, and leaves every other packet alone.
#
#   guard.sh render   print the ruleset
#   guard.sh up       load it, replacing the table when it is already loaded
#   guard.sh down     remove the table
#   guard.sh check    exit 0 only when the table is loaded
#
# What the runner user may reach, in the order the rules read:
#   1. replies of connections it opened;
#   2. the Qdrant node address, TCP, on the Qdrant port only;
#   3. the DNS resolver, port 53 only;
#   4. nothing that is local to this host (its own addresses, loopback, broadcast, multicast) and nothing over IPv6;
#   5. nothing in a private, link-local, shared or reserved IPv4 range, and nothing in a network the host is attached to;
#   6. everything else (the public Internet: GitHub, the package indexes, the model hubs).
#
# Configuration: NAME=value lines in /etc/aximem-ci/net.conf, read here and never sourced:
#   RUNNER_USER   the user the runner runs as (default aximem-ci)
#   QDRANT_IP     the IPv4 address of the Qdrant node or its virtual address
#   QDRANT_PORT   its port (default 6333)
#   DNS_IP        the IPv4 address of the resolver that /etc/resolv.conf names
# For the tests and the self-test: AXIMEM_CI_CONF (another file), AXIMEM_CI_UID (the uid, instead of looking RUNNER_USER up),
# AXIMEM_CI_EXTRA_DENY (CIDRs separated by spaces, instead of the networks that `ip route` shows) and NFT (the nft binary).

CONF="${AXIMEM_CI_CONF:-/etc/aximem-ci/net.conf}"
NFT="${NFT:-/usr/sbin/nft}"
TABLE="aximem_ci_guard"

# Never routable on the Internet, or not meant to be reached from a job: this host's LAN, the Docker bridges, the other
# machines of the maintainer's networks. 224.0.0.0/3 is multicast and the reserved class E.
STATIC_DENY="0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12 192.0.0.0/24 192.168.0.0/16 198.18.0.0/15 224.0.0.0/3"

die() {
    echo "guard.sh: $*" >&2
    exit 1
}

# The value of NAME in the configuration file: the last `NAME=value` line, value checked against a pattern that holds no
# shell syntax. The file is root's, but a typo must not become a command.
conf_value() {
    local name="$1" default="${2-}" line value
    value="$default"
    if [ -r "$CONF" ]; then
        while IFS= read -r line || [ -n "$line" ]; do
            case "$line" in
                "$name="*) value="${line#"$name"=}" ;;
                *) ;;
            esac
        done <"$CONF"
    fi
    case "$value" in
        *[!A-Za-z0-9._:/-]*) die "$CONF: $name has a character that is not allowed" ;;
        *) ;;
    esac
    printf '%s' "$value"
}

ipv4_ok() {
    [[ "$1" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]] || return 1
    local octet
    for octet in "${BASH_REMATCH[@]:1}"; do
        [ "$octet" -le 255 ] || return 1
    done
}

cidr_ok() {
    local address="${1%/*}" bits="${1#*/}"
    [ "$address" != "$1" ] || return 1
    ipv4_ok "$address" || return 1
    [[ "$bits" =~ ^[0-9]{1,2}$ ]] && [ "$bits" -le 32 ]
}

# The IPv4 networks this host is attached to (a LAN, the Docker bridges): a job must reach none of them, whatever their
# addresses, even a range that is not private.
attached_networks() {
    if [ -n "${AXIMEM_CI_EXTRA_DENY+set}" ]; then
        # shellcheck disable=SC2086 # word splitting is the point: a list of CIDRs
        printf '%s\n' $AXIMEM_CI_EXTRA_DENY
        return
    fi
    local prefix
    ip -4 route show scope link | while read -r prefix _; do
        case "$prefix" in
            default) ;;
            */*) printf '%s\n' "$prefix" ;;
            *) printf '%s/32\n' "$prefix" ;;
        esac
    done
}

runner_uid() {
    if [ -n "${AXIMEM_CI_UID:-}" ]; then
        printf '%s' "$AXIMEM_CI_UID"
        return
    fi
    local user
    user="$(conf_value RUNNER_USER aximem-ci)"
    id -u -- "$user" 2>/dev/null || die "the user $user does not exist"
}

join_elements() {
    local first=1 item
    for item in "$@"; do
        if [ "$first" -eq 1 ]; then first=0; else printf ', '; fi
        printf '%s' "$item"
    done
}

render() {
    local uid qdrant_ip qdrant_port dns_ip
    uid="$(runner_uid)"
    [[ "$uid" =~ ^[0-9]+$ ]] && [ "$uid" -gt 0 ] || die "the runner uid must be a positive number, got '$uid'"
    qdrant_ip="$(conf_value QDRANT_IP)"
    qdrant_port="$(conf_value QDRANT_PORT 6333)"
    dns_ip="$(conf_value DNS_IP)"
    ipv4_ok "$qdrant_ip" || die "$CONF: QDRANT_IP must be an IPv4 address"
    ipv4_ok "$dns_ip" || die "$CONF: DNS_IP must be an IPv4 address"
    [[ "$qdrant_port" =~ ^[0-9]{1,5}$ ]] && [ "$qdrant_port" -ge 1 ] && [ "$qdrant_port" -le 65535 ] ||
        die "$CONF: QDRANT_PORT must be a port number"

    local -a attached=()
    local item
    while IFS= read -r item; do
        [ -n "$item" ] || continue
        cidr_ok "$item" || die "not an IPv4 network: $item"
        attached+=("$item")
    done < <(attached_networks)

    local static_elements attached_elements
    # shellcheck disable=SC2086 # STATIC_DENY is a list of CIDRs
    static_elements="$(join_elements $STATIC_DENY)"
    printf 'table inet %s {}\n' "$TABLE"
    printf 'delete table inet %s\n' "$TABLE"
    printf 'table inet %s {\n' "$TABLE"
    printf '\tset deny4 {\n\t\ttype ipv4_addr\n\t\tflags interval\n\t\tauto-merge\n\t\telements = { %s }\n\t}\n' "$static_elements"
    if [ "${#attached[@]}" -gt 0 ]; then
        attached_elements="$(join_elements "${attached[@]}")"
        printf '\tset attached4 {\n\t\ttype ipv4_addr\n\t\tflags interval\n\t\tauto-merge\n\t\telements = { %s }\n\t}\n' "$attached_elements"
    else
        printf '\tset attached4 {\n\t\ttype ipv4_addr\n\t\tflags interval\n\t\tauto-merge\n\t}\n'
    fi
    # Jump on a match, never accept on a mismatch. A packet that the kernel sends by itself (IPv6 neighbour discovery,
    # MLD, ICMP errors, some echo replies) has no socket that belongs to a user: `meta skuid` cannot be read, so no
    # comparison with it matches, `!=` included. A rule `skuid != runner, accept` would let such a packet fall through to
    # the drops below, and the whole host would lose IPv6.
    cat <<EOF
	chain output {
		type filter hook output priority -10; policy accept;
		meta skuid $uid jump runner
	}
	chain runner {
		ct state established,related accept
		ip daddr $qdrant_ip tcp dport $qdrant_port counter accept comment "Qdrant"
		ip daddr $dns_ip udp dport 53 counter accept comment "DNS"
		ip daddr $dns_ip tcp dport 53 counter accept comment "DNS"
		fib daddr type { local, broadcast, multicast, anycast } counter drop comment "this host, loopback, broadcast, multicast"
		meta nfproto ipv6 counter drop comment "IPv4 only"
		ip daddr @deny4 counter reject with icmp type admin-prohibited comment "private, link-local, shared, reserved"
		ip daddr @attached4 counter reject with icmp type admin-prohibited comment "a network of this host"
		counter accept comment "the Internet"
	}
}
EOF
}

case "${1:-}" in
    render)
        render
        ;;
    up)
        render >/dev/null # a bad configuration must fail before the old table is touched
        render | "$NFT" -f -
        ;;
    down)
        "$NFT" delete table inet "$TABLE" 2>/dev/null || true
        ;;
    check)
        "$NFT" list table inet "$TABLE" >/dev/null 2>&1 || die "the table inet $TABLE is not loaded: the runner would have no egress guard"
        ;;
    *)
        die "usage: guard.sh render|up|down|check"
        ;;
esac
