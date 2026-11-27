#!/bin/bash
set -euo pipefail

# Atomically refresh TCP 4701 restriction without any unprotected window:
# build SIMLOCK-4701-TMP and insert it at INPUT 1 BEFORE flushing SIMLOCK-4701.
# Uses -w 5 to serialize against concurrent Docker xtables updates and safely
# recovers if a prior run was interrupted while SIMLOCK-4701-TMP was active.
apply_chain() {
  local tool="$1" allow_docker="$2"
  local chain="SIMLOCK-4701" tmp="SIMLOCK-4701-TMP"

  populate() {
    local c="$1"
    "$tool" -w 5 -N "$c" 2>/dev/null || "$tool" -w 5 -F "$c"
    "$tool" -w 5 -A "$c" -i lo -j ACCEPT
    if [ "$allow_docker" = "1" ]; then
      "$tool" -w 5 -A "$c" -i docker0 -s 172.17.0.0/16 -j ACCEPT
    fi
    "$tool" -w 5 -A "$c" -j DROP
  }

  # If a previous interrupted run left TMP guarding INPUT, do not flush TMP while live:
  # jump straight to rebuilding main chain, swap it in, then clean up TMP.
  if ! "$tool" -w 5 -C INPUT -p tcp --dport 4701 -j "$tmp" 2>/dev/null; then
    populate "$tmp"
    "$tool" -w 5 -I INPUT 1 -p tcp --dport 4701 -j "$tmp"
  fi

  # Rebuild main chain while TMP is guarding port 4701
  while "$tool" -w 5 -C INPUT -p tcp --dport 4701 -j "$chain" 2>/dev/null; do
    "$tool" -w 5 -D INPUT -p tcp --dport 4701 -j "$chain"
  done
  populate "$chain"

  # Swap main chain in at position 1, then remove temporary chain
  "$tool" -w 5 -I INPUT 1 -p tcp --dport 4701 -j "$chain"
  while "$tool" -w 5 -C INPUT -p tcp --dport 4701 -j "$tmp" 2>/dev/null; do
    "$tool" -w 5 -D INPUT -p tcp --dport 4701 -j "$tmp"
  done
  "$tool" -w 5 -F "$tmp" 2>/dev/null || true
  "$tool" -w 5 -X "$tmp" 2>/dev/null || true
}

apply_chain iptables 1
if command -v ip6tables >/dev/null 2>&1; then
  apply_chain ip6tables 0
fi
