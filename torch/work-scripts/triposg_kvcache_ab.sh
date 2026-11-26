#!/usr/bin/env bash
# lane rx570-all-models: ONE opt-in TripoSG per-mesh latent-cache A/B (lead GO 2026-11-06, delivery 5bb68aaa), at the
# END of the existing queue (after trellis-diag and every earlier job of this lane), then the shared queue lock, the
# idle gate and a fresh health gate; deadline 3600 s; no retries. The criterion was fixed before the run, in
# evidence/triposg_kvcache_acceptance.md on the workstation. The default runner, third_party and the defaults stay as
# they are. Placed at work/out-rx570am/triposg_kvcache_ab.sh, next to triposg_kvcache_ab.py.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/triposg-kvcache; mkdir -p $O/character $O/logs
until grep -q -E 'trellis-diag done|STOP' work/out-rx570am/trellis-diag/logs/queue.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(chain6|fixtures_hier|paint_probe5|triposr_char_current|trellis_diag)\.sh' > /dev/null; do
  sleep 60
done
cp -p work/out-rx570am/character/input.png $O/character/input.png
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/logs/health_gate.log 2>&1
if [ "$(grep -c '"ok": true' $O/logs/health_gate.log)" -lt 7 ] || grep -q '"ok": false' $O/logs/health_gate.log; then
  echo "=== $(date -u +%T) triposg-kvcache NOT run: health gate failed (see logs/health_gate.log)" >> $O/logs/queue7.log
  exit 1
fi
echo "=== $(date -u +%T) health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)" >> $O/logs/queue7.log
echo "=== $(date -u +%T) triposg-kvcache start (character) vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
timeout -k 60 3600 scripts/rocm-chroot 10 env .venv10/bin/python work/out-rx570am/triposg_kvcache_ab.py $O character \
  > $O/logs/triposg_kvcache.log 2>&1
rc=$?
echo "=== $(date -u +%T) triposg-kvcache done rc=$rc vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
