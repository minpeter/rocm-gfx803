#!/bin/bash
# Per-model download+benchmark bakeoff orchestrator.
#
# Launch detached so it survives terminal disconnects and always restores the API service:
#   systemd-run --user --unit=stt-bakeoff --description="8GB Korean STT Model Bakeoff" \
#     --property=ExecStopPost="/usr/bin/systemctl --user start korean-asr-api.service" \
#     /bin/bash /path/to/rocm-gfx803/asr/bakeoff/run_all_detached.sh
#
# Overridable environment variables:
#   BAKEOFF_DIR       Working directory with rate_1.0.wav, rate_1.0.txt, models.json (default: script dir)
#   APP_DIR           Server/runtime dir holding venv/ (default: ../server)
#   VENV_DIR          Virtualenv path inside ROCm chroot (default: $APP_DIR/venv)
#   ROCM10_ROOT       ROCm 10.1 rootfs path (default: $HOME/rocm10/rootfs; ROOTFS also accepted)
#   ROCM10_CHROOT     rocm10-chroot wrapper path (default: <repo>/rocm/rocm10-chroot; CHROOT also accepted)
#   PY                Python executable inside chroot (default: $VENV_DIR/bin/python)
#   HF_HOME           HuggingFace cache directory (default: $HOME/.cache/huggingface)
#   ASR_SERVICE       User systemd service paused during GPU benchmarks (default: korean-asr-api.service)
#   ASR_HEALTH_URL    Health endpoint verified on restore (default: http://127.0.0.1:8787/health)
#   BAKEOFF_VRAM_USED DRM sysfs VRAM counter (default: /sys/class/drm/card0/device/mem_info_vram_used)
set -u

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BAKEOFF_DIR="${BAKEOFF_DIR:-$SCRIPT_DIR}"
APP_DIR="${APP_DIR:-$SCRIPT_DIR/../server}"
VENV_DIR="${VENV_DIR:-$APP_DIR/venv}"
ROOTFS="${ROOTFS:-${ROCM10_ROOT:-$HOME/rocm10/rootfs}}"
CHROOT="${CHROOT:-${ROCM10_CHROOT:-$REPO_ROOT/rocm/rocm10-chroot}}"
export ROCM10_ROOT="$ROOTFS" ROCM10_CHROOT="$CHROOT"
PY="${PY:-$VENV_DIR/bin/python}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
ASR_SERVICE="${ASR_SERVICE:-korean-asr-api.service}"
ASR_HEALTH_URL="${ASR_HEALTH_URL:-http://127.0.0.1:8787/health}"
VRAM_USED="${BAKEOFF_VRAM_USED:-/sys/class/drm/card0/device/mem_info_vram_used}"

cd "$BAKEOFF_DIR" || exit 1
rm -f DONE.flag
mkdir -p dlstate
rm -f dlstate/*
COMPLETE=0

# 1) already downloaded -> benchmark first
FIRST=(Qwen3-ASR-0.6B whisper-large-v3-turbo SenseVoiceSmall)
# 2) rest, smaller/faster first (covers all 17 models in models.json)
REST=(whisper-small whisper-small-komixv2 whisper-medium-komixv2 whisper-medium whisper-large-v3-turbo-korean-lqa-1500
      whisper-large-v3-turbo-korean-imtak nemotron-3.5-asr-streaming-0.6b Qwen3-ASR-1.7B qwen3_asr_1.7b_ko
      qwen3_asr_1.7b_ko_beta BuzzASR-korean whisper-medium-korean-500ksteps whisper-large-v3 whisper-large-v2)

health() {
  local code=000
  for _ in $(seq 1 60); do
    code=$(curl -s -o /dev/null -m 3 -w '%{http_code}' "$ASR_HEALTH_URL")
    [ "$code" = "200" ] && return 0
    sleep 5
  done
  return 1
}

restore() {
  local rc=$?
  local ok=0
  echo "[$(date +%T)] EXIT trap: starting $ASR_SERVICE (rc=$rc complete=$COMPLETE)"
  systemctl --user start "$ASR_SERVICE" || true
  if health; then ok=1; else ok=0; fi
  echo "[$(date +%T)] /health ok=$ok"
  if [ "$COMPLETE" = 1 ] && [ "$ok" = 1 ]; then
    { echo "finished=$(date -Is)"; echo "health_ok=$ok"; echo "exit_rc=$rc"; } > DONE.flag
  fi
}
trap restore EXIT
trap 'exit 143' TERM INT HUP

stop_api() {
  local v=0
  systemctl --user stop "$ASR_SERVICE"
  for _ in $(seq 1 60); do
    v=$(cat "$VRAM_USED" 2>/dev/null || echo 0)
    [ "$v" -lt 524288000 ] && break
    sleep 2
  done
  echo "vram after stop: $v"
}

bench() {
  BAKEOFF_DIR="$BAKEOFF_DIR" APP_DIR="$APP_DIR" VENV_DIR="$VENV_DIR" ASR_VENV_PYTHON="$PY" HF_HOME="$HF_HOME" \
    python3 -u "$SCRIPT_DIR/run_bench.py" run "$1" 2>&1 \
    | grep --line-buffered -vE "^(ok|skipped|error|timeout|oom) "
}

echo "[$(date +%T)] === phase 1: already-downloaded models ==="
stop_api
for k in "${FIRST[@]}"; do bench "$k"; done
systemctl --user start "$ASR_SERVICE"

# background downloader: sequential, resumable, long HF timeouts; marks dlstate/<key>.done
(
  for k in "${REST[@]}"; do
    APP_DIR="$APP_DIR" VENV_DIR="$VENV_DIR" "$SCRIPT_DIR/chroot_run.sh" \
      HF_HOME="$HF_HOME" HF_HUB_ETAG_TIMEOUT=60 HF_HUB_DOWNLOAD_TIMEOUT=120 \
      BAKEOFF_MODELS_JSON="$BAKEOFF_DIR/models.json" -- \
      "$PY" -u "$SCRIPT_DIR/dl_fast.py" "$k" 2>&1 \
      | grep --line-buffered -vE "^Fetching|MIOpen|bashrc|^\s*$" \
      | sed "s/^/[dl] /"
    touch "dlstate/$k.done"
  done
) &
DLPID=$!

echo "[$(date +%T)] === phase 2: per-model download -> benchmark ==="
for k in "${REST[@]}"; do
  while [ ! -e "dlstate/$k.done" ]; do sleep 5; done
  echo "[$(date +%T)] --- $k downloaded, benchmarking"
  stop_api
  bench "$k"      # run_bench marks 'skipped' itself if weights incomplete
  systemctl --user start "$ASR_SERVICE"
done
wait "$DLPID"
BAKEOFF_DIR="$BAKEOFF_DIR" python3 "$SCRIPT_DIR/run_bench.py" aggregate >/dev/null 2>&1
echo "[$(date +%T)] === all models processed ==="
COMPLETE=1
