#!/bin/bash
set -euo pipefail

# Atomically refresh TCP 4701 restriction without any unprotected window:
# build SIMLOCK-4701-TMP and insert it at INPUT 1 BEFORE flushing SIMLOCK-4701.
apply_chain() {
  local tool="$1" allow_docker="$2"
  local chain="SIMLOCK-4701" tmp="SIMLOCK-4701-TMP"

  "$tool" -N "$tmp" 2>/dev/null || "$tool" -F "$tmp"
  "$tool" -A "$tmp" -i lo -j ACCEPT
  if [ "$allow_docker" = "1" ]; then
    "$tool" -A "$tmp" -i docker0 -s 172.17.0.0/16 -j ACCEPT
  fi
  "$tool" -A "$tmp" -j DROP

  # Activate temporary chain first so INPUT is never unguarded during rebuild
  while "$tool" -C INPUT -p tcp --dport 4701 -j "$tmp" 2>/dev/null; do
    "$tool" -D INPUT -p tcp --dport 4701 -j "$tmp"
  done
  "$tool" -I INPUT 1 -p tcp --dport 4701 -j "$tmp"

  # Rebuild main chain while TMP is guarding port 4701
  while "$tool" -C INPUT -p tcp --dport 4701 -j "$chain" 2>/dev/null; do
    "$tool" -D INPUT -p tcp --dport 4701 -j "$chain"
  done
  "$tool" -N "$chain" 2>/dev/null || "$tool" -F "$chain"
  "$tool" -A "$chain" -i lo -j ACCEPT
  if [ "$allow_docker" = "1" ]; then
    "$tool" -A "$chain" -i docker0 -s 172.17.0.0/16 -j ACCEPT
  fi
  "$tool" -A "$chain" -j DROP

  # Swap main chain in at position 1, then remove temporary chain
  "$tool" -I INPUT 1 -p tcp --dport 4701 -j "$chain"
  while "$tool" -C INPUT -p tcp --dport 4701 -j "$tmp" 2>/dev/null; do
    "$tool" -D INPUT -p tcp --dport 4701 -j "$tmp"
  done
  "$tool" -F "$tmp"
  "$tool" -X "$tmp"
}

apply_chain iptables 1
if command -v ip6tables >/dev/null 2>&1; then
  apply_chain ip6tables 0
fi
