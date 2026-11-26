#!/usr/bin/env bash
# lane rx570-all-models: approved ablation - ONLY q8/tex_flow_512.gguf (HF ilintar/trellis2-gguf @ a57397bd) swapped into a
# task-owned model dir; every other model file is the existing q4 bundle (symlinks), same prebuilt Vulkan binary,
# character input, seed 42, --res 512, and run_trellis.py's command/timing (only MODELS points elsewhere). One run.
set -u
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/trellis-q8flow; mkdir -p $O/weights $O/models $O/character $O/logs
log() { echo "=== $(date -u +%T) $*" >> $O/logs/queue7.log; }
REV=a57397bd3d351599d9729fc144b3f87c3f87d65b
WANT=389a2cbdda59d53b21e5989650d9d36b7ac603266eaef06712cd07a9fc377210
F=$O/weights/tex_flow_512.q8.gguf
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 28 ] || { log "STOP: only ${avail}G free (need >= 25G after a 1.3G download)"; exit 1; }
if [ ! -f $F ]; then
  log "download start q8/tex_flow_512.gguf @$REV"
  curl -fL --retry 3 --retry-delay 10 -o $F.part "https://huggingface.co/ilintar/trellis2-gguf/resolve/$REV/q8/tex_flow_512.gguf" > $O/logs/download.log 2>&1 \
    || { log "STOP: download failed (see logs/download.log)"; rm -f $F.part; exit 1; }
  mv $F.part $F
fi
GOT=$(sha256sum $F | cut -c1-64)
[ "$GOT" = "$WANT" ] || { log "STOP: sha256 mismatch $GOT != $WANT"; exit 1; }
log "sha256 ok $GOT ($(stat -c %s $F) bytes)"
for f in weights/trellis2-gguf/q4/*.gguf; do b=$(basename $f); [ "$b" = tex_flow_512.gguf ] && continue; ln -sfn "$PWD/$f" $O/models/$b; done
ln -sfn "$PWD/$F" $O/models/tex_flow_512.gguf
cp -p work/out-rx570am/character/input.png $O/character/input.png
{ echo "binary $(sha256sum third_party/trellis-vulkan/trellis-cli | cut -c1-64)"; for f in $O/models/*.gguf; do echo "$(basename $f) -> $(readlink -f $f) $(sha256sum $(readlink -f $f) | cut -c1-64)"; done; echo "input $(sha256sum $O/character/input.png | cut -c1-64)"; } > $O/identities.txt
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
log "trellis-q8flow start (character)"
timeout -k 60 14400 python3 -c "import sys; sys.path.insert(0, 'scripts'); import run_trellis as r; r.MODELS = '$PWD/$O/models'; r.main('vulkan', '$O', ['character'], ['--res', '512'])" > $O/logs/trellis.log 2>&1
log "trellis-q8flow done rc=$?"
