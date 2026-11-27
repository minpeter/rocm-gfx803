#!/bin/bash
set -u
export PATH="/Users/dev/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export SIMLOCK_HOME="/Users/dev/.simlock"

# Wait up to 90s for CoreSimulator / simdiskimaged to mount at least one available iOS runtime.
# Each probe is bounded by a 10s timeout so a hung xcrun cannot block boot indefinitely.
ready=0
for i in $(seq 1 30); do
  if /usr/bin/python3 -c '
import json, subprocess, sys
p = subprocess.run(["/usr/bin/xcrun", "simctl", "list", "-j", "runtimes"], capture_output=True, text=True, timeout=10)
if p.returncode != 0:
    sys.exit(1)
runtimes = json.loads(p.stdout).get("runtimes", [])
ok = any(r.get("isAvailable") and "iOS" in str(r.get("name", "")) for r in runtimes)
sys.exit(0 if ok else 1)
' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 3
done

if [ "$ready" -ne 1 ]; then
  printf '%s [simlock-worker-launch] WARN: CoreSimulator iOS runtime not ready after 90s; starting worker anyway\n' "$(date -u +%FT%TZ)" >&2
fi

# Reap stale simulator agent-device reclaim lock ONLY when no simulator daemon is alive
# (explicitly ignore the separate --simlock-role=phones daemon).
LOCK="$SIMLOCK_HOME/agent-device/daemon.reclaim.lock"
JSON="$SIMLOCK_HOME/agent-device/daemon.json"
if [ -e "$LOCK" ]; then
  alive=0
  if [ -f "$JSON" ]; then
    pid=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid",""))' "$JSON" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      alive=1
    fi
  fi
  if [ "$alive" -eq 0 ]; then
    if /bin/ps -ww -eo args= | /usr/bin/grep -F "agent-device/dist/src/internal/daemon.js" | /usr/bin/grep -v -F -- "--simlock-role=phones" >/dev/null 2>&1; then
      alive=1
    fi
  fi
  if [ "$alive" -eq 0 ]; then
    printf '%s [simlock-worker-launch] Removing stale agent-device reclaim lock\n' "$(date -u +%FT%TZ)" >&2
    rm -f "$LOCK" "$SIMLOCK_HOME/agent-device"/daemon-startup-phases-*.jsonl
  fi
fi

exec /usr/local/bin/node /Users/dev/.local/opt/simlock/dist/daemon/main.js
