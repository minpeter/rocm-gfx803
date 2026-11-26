#!/usr/bin/env bash
# lane rx570-all-models, lead-approved TRELLIS.2 boundary diagnostic: a stats-only instrumented CPU build from a
# task-owned copy of third_party/trellis.cpp at 6851891 (work/out-rx570am/trellis-diag/stats-only.patch adds one helper
# and four per-channel stats calls: texture latent before/after TEX_STD/TEX_MEAN, decoder output before the clamp and
# after it), built with the earlier build-cpu-avx2 options (ccache off), then ONE toilet control and ONE character run,
# 512 / seed 42 / q4 bundle / --dump-bg, CPU backend, -t 12, nice 19, the earlier CPU run's settings. It starts only
# after this lane's queued GPU and CPU work (incl. the HIP-runtime logging probe), so it overlaps no baseline timing. A failing patch, build or preflight
# stops before any long inference. No GPU, no weight/config/gain change, no retries. Originals are not touched.
# Runs on llm-lab from ~/torch-gfx803: bash work/out-rx570am/trellis_diag.sh
cd ~/torch-gfx803 || exit 1
D=work/out-rx570am/trellis-diag; mkdir -p $D/logs $D/toilet $D/character
log() { echo "=== $(date -u +%T) $*" >> $D/logs/queue.log; }
log "trellis-diag waiting for the queued work"
until grep -q -E 'fixtures-hier done|STOP' work/out-rx570am/fixtures-hier/logs/queue7.log 2>/dev/null \
   && grep -q -E 'paint-probe4 (done|NOT run)' work/out-rx570am/paint-probe4/logs/queue7.log 2>/dev/null \
   && grep -q -E 'paint-probe5 (done|NOT run)|STOP' work/out-rx570am/paint-probe5/logs/queue7.log 2>/dev/null \
   && grep -q 'triposr-char-current done' work/out-rx570am/triposr-char-current/queue.out 2>/dev/null \
   && grep -q 'hunyuan-cpu done' work/out-rx570am/hyfridge-cpu/logs/queue7.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(chain[1-6]|fixtures_hier|paint_probe4|paint_probe5|triposr_char_current)\.sh' > /dev/null \
   && ! pgrep -f '^bash scripts/gpu-queue-7.sh' > /dev/null; do sleep 60; done
S=$D/src; B=$D/build-cpu-avx2
rsync -a --delete --exclude='build*/' --exclude='.git/' third_party/trellis.cpp/ $S/
{ echo "upstream $(git -C third_party/trellis.cpp rev-parse HEAD) dirty_files=$(git -C third_party/trellis.cpp status --porcelain | wc -l)"
  echo "before $(sha256sum < $S/src/trellis_cli.cpp)"; } > $D/logs/source.txt
(cd $S && patch -p1 --forward < ../stats-only.patch) > $D/logs/patch.log 2>&1 || { log "STOP: patch failed (logs/patch.log)"; exit 1; }
echo "after  $(sha256sum < $S/src/trellis_cli.cpp)" >> $D/logs/source.txt
diff -u third_party/trellis.cpp/src/trellis_cli.cpp $S/src/trellis_cli.cpp > $D/logs/applied.diff
nice -n 19 cmake -S $S -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON \
  -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_CCACHE=OFF > $D/logs/build.log 2>&1 \
  && nice -n 19 cmake --build $B -j 12 --target trellis-cli >> $D/logs/build.log 2>&1 \
  || { log "STOP: build failed (logs/build.log)"; exit 1; }
cli=$(find $B -name trellis-cli -type f | head -1)
[ -x "$cli" ] || { log "STOP: no trellis-cli binary"; exit 1; }
echo "binary $cli $(sha256sum < $cli)" >> $D/logs/source.txt
cp -p work/out10/toilet/input.png $D/toilet/input.png
cp -p work/out-rx570am/character/input.png $D/character/input.png
md5sum $D/*/input.png >> $D/logs/source.txt
# preflight: the binary runs on this CPU and writes the cutout (--bg-only stops after preprocessing, no model runs)
VK_ICD_FILENAMES=/nonexistent.json nice -n 19 $cli $D/toilet/input.png $D/toilet/preflight.glb --models weights/trellis2-gguf/q4 \
  --seed 42 -v --res 512 --backend CPU -t 12 --bg-only > $D/logs/preflight.log 2>&1
[ -f $D/toilet/preflight_cutout.png ] || { log "STOP: preflight failed (logs/preflight.log)"; exit 1; }
log "patch, build and preflight ok"
for n in toilet character; do
  log "$n start"; start=$(date +%s)
  VK_ICD_FILENAMES=/nonexistent.json nice -n 19 $cli $D/$n/input.png $D/$n/trellis_cpu.glb --models weights/trellis2-gguf/q4 \
    --seed 42 -v --res 512 --backend CPU -t 12 --dump-bg > $D/logs/$n.log 2>&1
  log "$n done rc=$? seconds=$(( $(date +%s) - start ))"
done
log "trellis-diag done"
