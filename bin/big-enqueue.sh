#!/bin/bash
# After convert-big.sh produces a GGUF, smoke-test the native llama-server decision engine (LlamaServedEngine over
# /v1/systemone) and, if the smoke passes, append the CPU-queue line so di-cpu-queue.sh picks it up.
# usage: big-enqueue.sh <name> <port> <gguf> <label>
set -u
NAME=$1; PORT=$2; GGUF=$3; LABEL=$4
LOG=/tmp/${NAME}-smoke.log
until [ -s "$GGUF" ] && [ ! -e "$GGUF.tmp" ]; do sleep 120; done
echo "$(date -u +%FT%TZ) gguf ready: $(du -h "$GGUF" | cut -f1)"
# the smoke loads the whole model next to whatever the CPU queue is running: wait for MemAvailable >= file + 4 GB
NEED=$(( $(stat -c %s "$GGUF") / 1024 + 4*1024*1024 ))
until [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -ge "$NEED" ]; do sleep 300; done
echo "$(date -u +%FT%TZ) memory ok ($(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GB avail), smoke start"
cd /tmp
SMOKE_NAME=$NAME SMOKE_PORT=$PORT setsid ~/decision-index/.venv/bin/python /tmp/darwin-smoke.py > "$LOG" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) smoke exit $?"
cat "$LOG" | cut -c1-400
if grep -q SMOKE-DONE "$LOG" && ! grep -q "^$LABEL|" ~/di-cpu-queue.txt; then
  echo "$LABEL|/home/<USER>/di-engines/srv|srv_engine:LlamaServedEngine|12|--option script=/home/<USER>/di-engines/$NAME/$NAME-cpu.sh --option base_url=http://127.0.0.1:$PORT --option model=$NAME --option log=/tmp/di-served-$NAME.log" >> ~/di-cpu-queue.txt
  echo "$(date -u +%FT%TZ) ENQUEUED $LABEL"
else
  echo "$(date -u +%FT%TZ) SMOKE-FAILED $LABEL (not enqueued)"
fi
