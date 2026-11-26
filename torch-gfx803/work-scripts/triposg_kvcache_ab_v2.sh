#!/usr/bin/env bash
# lane rx570-all-models: the ONE opt-in TripoSG per-mesh latent-cache A/B (lead GO 2026-11-06, delivery 5bb68aaa), now
# behind the launch-safety guard (delivery 967bc284). It replaces triposg_kvcache_ab.sh, which had the fresh health gate
# but no prior-failure check. Every existing gate is kept: the same wait (trellis-diag done|STOP, no earlier lane script),
# the queue lock, the idle gate, the fresh sgemm health gate (now through guard_health) and the 3600 s deadline; no
# retries. Added: guard_prior before the lock and again under it; the job runs inside guard_job (ledger START/END/FAULT).
# Criterion fixed before the run: evidence/triposg_kvcache_acceptance.md (workstation).
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
O=work/out-rx570am/triposg-kvcache; mkdir -p $O/character $O/logs
until grep -q -E 'trellis-diag done|STOP' work/out-rx570am/trellis-diag/logs/queue.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(chain6|fixtures_hier|paint_probe5|triposr_char_current|trellis_diag)\.sh' > /dev/null; do
  sleep 60
done
why=$(guard_prior) || { echo "=== $(date -u +%T) triposg-kvcache NOT run: $why" >> $O/logs/queue7.log; exit 1; }
cp -p work/out-rx570am/character/input.png $O/character/input.png
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(guard_prior) || { echo "=== $(date -u +%T) triposg-kvcache NOT run: $why" >> $O/logs/queue7.log; exit 1; }
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
guard_health $O/logs triposg-kvcache \
  || { echo "=== $(date -u +%T) triposg-kvcache NOT run: health gate failed (see logs/health_gate.log)" >> $O/logs/queue7.log; exit 1; }
echo "=== $(date -u +%T) health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)" >> $O/logs/queue7.log
echo "=== $(date -u +%T) triposg-kvcache start (character) vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
guard_job triposg-kvcache timeout -k 60 3600 scripts/rocm-chroot 10 env .venv10/bin/python work/out-rx570am/triposg_kvcache_ab.py \
  $O character > $O/logs/triposg_kvcache.log 2>&1
rc=$?
echo "=== $(date -u +%T) triposg-kvcache done rc=$rc vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
exit "$rc"
