#!/usr/bin/env bash
# lane rx570-all-models: TRELLIS.2 texture-latent dump + decoder-only replay, CPU ONLY.
# PREPARED FOR REVIEW; nothing runs until lead approval. Review packet: evidence/trellis_replay_review.md.
# Runs on llm-lab from ~/torch-gfx803 in two stages, with a workstation step between them:
#   bash work/out-rx570am/trellis_replay.sh A   build, 2 dump runs, the 2 own-latent replays
#   (workstation) tools/trellis_replay_tools.py match/negate on the fetched dumps; push the 3 latents + latents.md5
#   bash work/out-rx570am/trellis_replay.sh B   the 3 synthetic-latent replays (checked against latents.md5)
cd ~/torch-gfx803 || exit 1
R=work/out-rx570am; D=$R/trellis-replay; S=$D/src; B=$D/build-cpu-avx2; STAGE=${1:-}
log() { echo "=== $(date -u +%T) $*" >> $D/logs/queue.log; }
stop() { log "STOP: $*"; exit 1; }
replay() {  # name dumpdir [latent]
  mkdir -p $D/replays/$1; log "replay $1 start"
  env TRELLIS_DECODE_ONLY=$D/dumps/$2 TRELLIS_REPLAY_OUT=$D/replays/$1 ${3:+TRELLIS_REPLAY_LATENT=$3} VK_ICD_FILENAMES=/nonexistent.json \
    /usr/bin/time -v -o $D/logs/time_replay_$1.txt nice -n 19 $cli $D/dumps/$2/input.png $D/replays/$1/unused.glb \
    --models weights/trellis2-gguf/q4 --backend CPU -t 12 -v > $D/logs/replay_$1.log 2>&1
  rc=$?; log "replay $1 done rc=$rc"; [ $rc = 0 ] || stop "replay $1 failed"
}
if [ "$STAGE" = B ]; then
  grep -q 'stage A done' $D/logs/queue.log 2>/dev/null || { echo "stage A not done" >&2; exit 2; }
  cli=$(find $B -name trellis-cli -type f | head -1); [ -x "$cli" ] || stop "no trellis-cli binary"
  (cd $D/replays && md5sum -c --quiet latents.md5) || stop "synthetic latents do not match latents.md5"
  replay R2_character_toiletmoments character $D/replays/char_toiletmoments.f32
  replay R3_toilet_charmoments toilet $D/replays/toilet_charmoments.f32
  replay N1_toilet_negated toilet $D/replays/toilet_negated.f32
  log "stage B done"; exit 0
fi
[ "$STAGE" = A ] || { echo "usage: trellis_replay.sh A|B" >&2; exit 2; }
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$D" ] || [ -L "$D" ]; then
  echo "$(date -u +%FT%TZ) trellis-replay refused: $D already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$D" && mkdir $D/logs $D/dumps $D/replays || exit 2
[ "$(git -C third_party/trellis.cpp rev-parse HEAD)" = 6851891d706e2e26a8bb9dd99f28de851d68b64d ] \
  && [ "$(git -C third_party/trellis.cpp status --porcelain | wc -l)" = 0 ] || stop "pinned source is not 6851891 clean"
printf '%s  %s\n' 20b208e402db907c6800dd4ad486a0d6e927e4511a6ff87fb51049794988927b weights/trellis2-gguf/q4/tex_dec.gguf \
  fff7bca6418ad607b8b9ff24034ff63f591d0a9b72f308960bffd6f5cd17390b weights/trellis2-gguf/q4/tex_flow_512.gguf > $D/logs/weights.sha256
nice -n 19 ionice -c3 sha256sum -c $D/logs/weights.sha256 > $D/logs/weights.check 2>&1 || stop "q4 texture weights differ from the recorded sha256"
rsync -a --exclude='build*/' --exclude='.git/' third_party/trellis.cpp/ $S/
(cd $S && patch -p1 --forward < ../../trellis-diag/stats-only.patch && patch -p1 --forward < ../../trellis_replay.patch) \
  > $D/logs/patch.log 2>&1 || stop "patch failed (logs/patch.log)"
[ "$(sha256sum < $S/src/trellis_cli.cpp | cut -c1-64)" = "$(cat $R/trellis_replay.cli.sha256)" ] || stop "patched source hash mismatch"
nice -n 19 cmake -S $S -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON \
  -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_CCACHE=OFF > $D/logs/build.log 2>&1 \
  && nice -n 19 cmake --build $B -j 12 --target trellis-cli >> $D/logs/build.log 2>&1 || stop "build failed (logs/build.log)"
cli=$(find $B -name trellis-cli -type f | head -1); [ -x "$cli" ] || stop "no trellis-cli binary"
{ echo "binary $(sha256sum < $cli)"; sha256sum $S/src/trellis_cli.cpp $R/trellis_replay.patch $R/trellis-diag/stats-only.patch; } \
  > $D/logs/source.txt
for n in toilet character; do
  mkdir -p $D/dumps/$n
  cp -p $R/trellis-diag/$n/input.png $D/dumps/$n/input.png
  [ "$(md5sum < $D/dumps/$n/input.png)" = "$(md5sum < $R/trellis-diag/$n/input.png)" ] || stop "$n input differs from the stats run"
  log "$n dump start"; t0=$(date +%s)
  TRELLIS_DUMP_DIR=$D/dumps/$n VK_ICD_FILENAMES=/nonexistent.json /usr/bin/time -v -o $D/logs/time_dump_$n.txt nice -n 19 $cli \
    $D/dumps/$n/input.png $D/dumps/$n/trellis_cpu.glb --models weights/trellis2-gguf/q4 --seed 42 -v --res 512 --backend CPU -t 12 \
    --dump-bg > $D/logs/$n.dump.log 2>&1
  rc=$?; log "$n dump done rc=$rc seconds=$(( $(date +%s) - t0 ))"; [ $rc = 0 ] || stop "$n dump run failed"
  cmp -s $D/dumps/$n/trellis_cpu.ply $R/trellis-diag/$n/trellis_cpu.ply || stop "$n dump-run PLY differs from the stats run"
done
replay R0_toilet_own toilet
replay R1_character_own character
log "stage A done"
