#!/bin/bash
set -euo pipefail
iptables -N SIMLOCK-4701 2>/dev/null || iptables -F SIMLOCK-4701
iptables -A SIMLOCK-4701 -i lo -j ACCEPT
iptables -A SIMLOCK-4701 -i docker0 -s 172.17.0.0/16 -j ACCEPT
iptables -A SIMLOCK-4701 -j DROP
while iptables -C INPUT -p tcp --dport 4701 -j SIMLOCK-4701 2>/dev/null; do
  iptables -D INPUT -p tcp --dport 4701 -j SIMLOCK-4701
done
iptables -I INPUT 1 -p tcp --dport 4701 -j SIMLOCK-4701
