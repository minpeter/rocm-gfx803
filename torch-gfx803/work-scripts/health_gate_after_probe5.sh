#!/usr/bin/env bash
# lane rx570-all-models: ONE post-fault fresh-process health gate (paint-probe5 illegal memory access 08:52Z), run after the
# already-started TripoSR character rerun finishes. It uses the queue lock, the idle gate and bakeoff/sgemm_check.py (7
# repeated-call GPU-vs-CPU checks, no model). It qualifies the TripoSR output and the GPU state, and nothing more.
# No retry. A failure stops here and gets reported.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/health-after-probe5; mkdir -p $O
until grep -q 'triposr-char-current done' work/out-rx570am/triposr-char-current/queue.out 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/triposr_char_current\.sh' > /dev/null; do sleep 15; done
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) health gate start vram=$(cat $b/mem_info_vram_used)" >> $O/queue.log
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/health_gate.log 2>&1
rc=$?
ok=$(grep -c '"ok": true' $O/health_gate.log); bad=$(grep -c '"ok": false' $O/health_gate.log)
echo "=== $(date -u +%T) health gate done rc=$rc ok=$ok bad=$bad" >> $O/queue.log
