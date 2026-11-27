#!/bin/bash
set -u
export PATH="/Users/dev/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export SIMLOCK_HOME="/Users/dev/.simlock"

# Wait up to a true monotonic 90s deadline (using bash's monotonic $SECONDS) for CoreSimulator /
# simdiskimaged to mount an available iOS runtime. Each probe and sleep is bounded by remaining time.
SECONDS=0
ready=0
while :; do
  REM=$(( 90 - SECONDS ))
  [ "$REM" -gt 0 ] || break
  TO=$(( REM < 10 ? REM : 10 ))
  if /usr/bin/python3 - "$TO" <<'PY' >/dev/null 2>&1
import json, subprocess, sys
to = int(sys.argv[1])
p = subprocess.run(["/usr/bin/xcrun", "simctl", "list", "-j", "runtimes"], capture_output=True, text=True, timeout=to)
if p.returncode != 0:
    sys.exit(1)
runtimes = json.loads(p.stdout).get("runtimes", [])
ok = any(r.get("isAvailable") and "iOS" in str(r.get("name", "")) for r in runtimes)
sys.exit(0 if ok else 1)
PY
  then
    ready=1
    break
  fi
  REM=$(( 90 - SECONDS ))
  [ "$REM" -gt 0 ] || break
  sleep $(( REM < 3 ? REM : 3 ))
done

if [ "$ready" -ne 1 ]; then
  printf '%s [simlock-worker-launch] WARN: CoreSimulator iOS runtime not ready after 90s; starting worker anyway\n' "$(date -u +%FT%TZ)" >&2
fi

# Reap stale simulator agent-device reclaim lock ONLY when no simulator daemon is alive
# (verify cmdline to avoid PID-reuse false positives, avoid grep self-match, and ignore --simlock-role=phones).
LOCK="$SIMLOCK_HOME/agent-device/daemon.reclaim.lock"
JSON="$SIMLOCK_HOME/agent-device/daemon.json"
if [ -e "$LOCK" ]; then
  alive=0
  if [ -f "$JSON" ]; then
    pid=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid",""))' "$JSON" 2>/dev/null || true)
    if [ -n "$pid" ] && /bin/ps -ww -p "$pid" -o args= 2>/dev/null | /usr/bin/grep -F "agent-device/dist/src/internal/daemon.js" | /usr/bin/grep -v -F -- "--simlock-role=phones" >/dev/null 2>&1; then
      alive=1
    fi
  fi
  if [ "$alive" -eq 0 ]; then
    if /bin/ps -ww -eo args= | /usr/bin/awk '/agent-device\/dist\/src\/internal\/daemon\.js/ && !/--simlock-role=phones/ && !/awk/ {found=1} END {exit !found}'; then
      alive=1
    fi
  fi
  if [ "$alive" -eq 0 ]; then
    printf '%s [simlock-worker-launch] Removing stale agent-device reclaim lock\n' "$(date -u +%FT%TZ)" >&2
    rm -f "$LOCK" "$SIMLOCK_HOME/agent-device"/daemon-startup-phases-*.jsonl
  fi
fi

exec /usr/local/bin/node /Users/dev/.local/opt/simlock/dist/daemon/main.js
