#!/usr/bin/env bash
# Pause/resume my CPU-only TRELLIS reference so it never overlaps a GPU run whose time is optimization evidence.
while true; do
  p=$(pgrep -f 'build-cpu-avx2/.*trellis-cli' | head -1)
  [ -z "$p" ] && { echo "GUARD_DONE $(date -u +%T)"; exit 0; }
  if pgrep -f 'scripts/run_idol.py|run_hunyuan.py paint|run_hunyuan.py shape work/out-rx570am/opt-hier|gemm_attn_bench.py|paint_render_check.py|scripts/splat2mesh.py' > /dev/null; then
    [ "$(ps -o stat= -p $p | cut -c1)" != T ] && kill -STOP $p && echo "GUARD stop $(date -u +%T)"
  else
    [ "$(ps -o stat= -p $p | cut -c1)" = T ] && kill -CONT $p && echo "GUARD cont $(date -u +%T)"
  fi
  sleep 15
done
