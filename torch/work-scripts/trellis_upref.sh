#!/usr/bin/env bash
# lane rx570-all-models: TRELLIS.2 texture-flow INPUT dumps for the upstream CPU reference (owner GO 2026-11-06), CPU ONLY.
# Builds stage A's patched source plus tools/trellis_upref_dump.patch into its own tree, then runs the same q4 CPU dump
# command as stage A for character, then toilet, with TRELLIS_UPSTREAM_DUMP_DIR also set. Fidelity gate: each run's
# texlat_pre_denorm.f32 must be byte-identical to stage A's dump and its PLY to the stats run's, or the reference is
# invalid and the run stops. One attempt; the output root refuses a second invocation.
# Usage: bash work/out-rx570am/trellis_upref.sh
cd ~/torch-gfx803 || exit 1
R=work/out-rx570am; D=$R/trellis-upref; S=$D/src; B=$D/build-cpu-avx2; A=$R/trellis-replay
log() { echo "=== $(date -u +%T) $*" >> $D/logs/queue.log; }
stop() { log "STOP: $*"; exit 1; }
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$D" ] || [ -L "$D" ]; then
  echo "$(date -u +%FT%TZ) trellis-upref refused: $D already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$D" && mkdir $D/logs $D/dumps || exit 2
b=/sys/class/drm/card0/device
if pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null || pgrep -f '^bash (scripts/gpu-queue|work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run))\.sh' > /dev/null \
   || [ "$(cat $b/gpu_busy_percent)" -gt 5 ] || [ "$(cat $b/mem_info_vram_used)" -ge 1073741824 ]; then
  stop "a GPU job or lane launcher is running; this CPU job must not overlap it"
fi
grep -q 'stage B done' $A/logs/queue.log || stop "TRELLIS replay stage B has not finished"
[ "$(sha256sum < $R/trellis_upref_dump.patch | cut -c1-64)" = 2a02ae7963b92ae3ecc54f3147f512b594a7f7ed8d4473ff0dee941773c10424 ] \
  || stop "trellis_upref_dump.patch is not the reviewed bytes"
printf '%s  %s\n' 20b208e402db907c6800dd4ad486a0d6e927e4511a6ff87fb51049794988927b weights/trellis2-gguf/q4/tex_dec.gguf \
  fff7bca6418ad607b8b9ff24034ff63f591d0a9b72f308960bffd6f5cd17390b weights/trellis2-gguf/q4/tex_flow_512.gguf > $D/logs/weights.sha256
nice -n 19 ionice -c3 sha256sum -c $D/logs/weights.sha256 > $D/logs/weights.check 2>&1 || stop "q4 texture weights differ from the recorded sha256"
[ "$(sha256sum < $A/src/src/trellis_cli.cpp | cut -c1-64)" = c4e78a519f87afd933c5e330d5297fa1c5f16891de6bb095fb5a97382416eeea ] \
  || stop "stage A source is not the reviewed patched source"
rsync -a --exclude='build*/' $A/src/ $S/
(cd $S && patch -p1 --forward < ../../trellis_upref_dump.patch) > $D/logs/patch.log 2>&1 || stop "patch failed (logs/patch.log)"
[ "$(sha256sum < $S/src/trellis_cli.cpp | cut -c1-64)" = f5b6d94b20d94439b66c26ecc668000358bc5ca46eeb75548140e09cbacaa792 ] \
  || stop "patched source hash mismatch"
nice -n 19 cmake -S $S -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON \
  -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_CCACHE=OFF > $D/logs/build.log 2>&1 \
  && nice -n 19 cmake --build $B -j 12 --target trellis-cli >> $D/logs/build.log 2>&1 || stop "build failed (logs/build.log)"
cli=$(find $B -name trellis-cli -type f | head -1); [ -x "$cli" ] || stop "no trellis-cli binary"
{ echo "binary $(sha256sum < $cli)"; sha256sum $S/src/trellis_cli.cpp $R/trellis_upref_dump.patch; } > $D/logs/source.txt
for n in character toilet; do
  mkdir -p $D/dumps/$n
  cp -p $R/trellis-diag/$n/input.png $D/dumps/$n/input.png
  [ "$(md5sum < $D/dumps/$n/input.png)" = "$(md5sum < $A/dumps/$n/input.png)" ] || stop "$n input differs from stage A"
  log "$n dump start"; t0=$(date +%s)
  TRELLIS_DUMP_DIR=$D/dumps/$n TRELLIS_UPSTREAM_DUMP_DIR=$D/dumps/$n VK_ICD_FILENAMES=/nonexistent.json \
    /usr/bin/time -v -o $D/logs/time_dump_$n.txt nice -n 19 $cli \
    $D/dumps/$n/input.png $D/dumps/$n/trellis_cpu.glb --models weights/trellis2-gguf/q4 --seed 42 -v --res 512 --backend CPU -t 12 \
    --dump-bg > $D/logs/$n.dump.log 2>&1
  rc=$?; log "$n dump done rc=$rc seconds=$(( $(date +%s) - t0 ))"; [ $rc = 0 ] || stop "$n dump run failed"
  cmp -s $D/dumps/$n/texlat_pre_denorm.f32 $A/dumps/$n/texlat_pre_denorm.f32 || stop "fidelity: $n texlat_pre_denorm differs from stage A"
  cmp -s $D/dumps/$n/trellis_cpu.ply $R/trellis-diag/$n/trellis_cpu.ply || stop "fidelity: $n PLY differs from the stats run"
  log "$n fidelity ok (texlat and PLY byte-identical)"
done
log "stage U done"
