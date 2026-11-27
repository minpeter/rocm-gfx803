#!/bin/bash
set -u
export PATH="/Users/dev/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export SIMLOCK_HOME="/Users/dev/.simlock"

# Wait up to 90s for CoreSimulator / simdiskimaged to finish mounting runtimes
for i in $(seq 1 30); do
  if /usr/bin/xcrun simctl list -j runtimes >/dev/null 2>&1; then
    break
  fi
  sleep 3
done

# Reap stale agent-device reclaim lock ONLY when no agent-device simulator daemon is alive
LOCK="$SIMLOCK_HOME/agent-device/daemon.reclaim.lock"
JSON="$SIMLOCK_HOME/agent-device/daemon.json"
if [ -e "$LOCK" ]; then
  alive=0
  if [ -f "$JSON" ]; then
    pid=$(/usr/bin/python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"pid\",\"\"))" "$JSON" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      alive=1
    fi
  fi
  if [ "$alive" -eq 0 ] && ! /usr/bin/pgrep -f "agent-device/dist/src/internal/daemon.js" >/dev/null 2>&1; then
    rm -f "$LOCK" "$SIMLOCK_HOME/agent-device"/daemon-startup-phases-*.jsonl
  fi
fi

exec /usr/local/bin/node /Users/dev/.local/opt/simlock/dist/daemon/main.js
