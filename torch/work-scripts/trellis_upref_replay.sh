#!/usr/bin/env bash
cd ~/torch-gfx803 || exit 1
R=work/out-rx570am; A=$R/trellis-replay; U=$R/trellis-upref; L=$R/trellis-upref-latents; D=$R/trellis-upref-replay
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$D" ] || [ -L "$D" ]; then
  echo "$(date -u +%FT%TZ) trellis-upref-replay refused: $D already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$D" && mkdir $D/logs $D/replays || exit 2
log() { echo "=== $(date -u +%T) $*" >> $D/logs/queue.log; }
stop() { log "STOP: $*"; exit 1; }
b=/sys/class/drm/card0/device
if pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null || pgrep -f '^bash (scripts/gpu-queue|work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|trellis_upref|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run))\.sh' > /dev/null \
   || [ "$(cat $b/gpu_busy_percent)" -gt 5 ] || [ "$(cat $b/mem_info_vram_used)" -ge 1073741824 ]; then
  stop "a GPU job or lane launcher is running; this CPU job must not overlap it"
fi
grep -q 'stage U done' $U/logs/queue.log || stop "stage U has not finished"
cli=$(find $A/build-cpu-avx2 -name trellis-cli -type f | head -1); [ -x "$cli" ] || stop "no stage A trellis-cli binary"
[ "binary $(sha256sum < "$cli")" = "$(head -1 $A/logs/source.txt)" ] || stop "stage A binary differs from its recorded hash"
(cd $L && md5sum -c --quiet latents.md5) || stop "upstream latents do not match latents.md5"
replay() {
  mkdir -p $D/replays/$1; log "replay $1 start"
  env TRELLIS_DECODE_ONLY=$A/dumps/$2 TRELLIS_REPLAY_OUT=$D/replays/$1 TRELLIS_REPLAY_LATENT=$3 VK_ICD_FILENAMES=/nonexistent.json \
    /usr/bin/time -v -o $D/logs/time_replay_$1.txt nice -n 19 $cli $A/dumps/$2/input.png $D/replays/$1/unused.glb \
    --models weights/trellis2-gguf/q4 --backend CPU -t 12 -v > $D/logs/replay_$1.log 2>&1
  rc=$?; log "replay $1 done rc=$rc"; [ $rc = 0 ] || stop "replay $1 failed"
}
replay U_toilet toilet $L/toilet.f32
replay U_char character $L/char.f32
log "stage UR done"
