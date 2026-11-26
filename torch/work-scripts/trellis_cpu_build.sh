#!/usr/bin/env bash
# CPU-only trellis.cpp (no AVX-512: the prebuilt libggml-cpu faults on vpbroadcastq %rax,%xmm0, an EVEX/AVX-512VL form,
# on this Zen 2 VM), then the character on the CPU backend for a reference texture. CPU only, nice 19, never the GPU.
cd ~/torch-gfx803/third_party/trellis.cpp || exit 1
B=build-cpu-avx2
nice -n 19 cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DGGML_AVX512=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_CUDA=OFF > ../../work/out-rx570am/cpu_trellis/logs/cmake.log 2>&1 \
  && nice -n 19 cmake --build $B -j 12 --target trellis-cli >> ../../work/out-rx570am/cpu_trellis/logs/cmake.log 2>&1
echo "BUILD_RC=$?" >> ../../work/out-rx570am/cpu_trellis/logs/cmake.log
cd ~/torch-gfx803; O=work/out-rx570am/cpu_trellis; cli=$(find third_party/trellis.cpp/$B -name trellis-cli -type f | head -1)
[ -x "$cli" ] || { echo "TRELLIS_CPU_EXIT=nobinary" >> $O/logs/trellis_cpu2.log; exit 1; }
start=$(date +%s)
VK_ICD_FILENAMES=/nonexistent.json nice -n 19 $cli $O/character/input.png $O/character/trellis_cpu.glb --models weights/trellis2-gguf/q4 \
  --seed 42 -v --res 512 --backend CPU -t 12 > $O/logs/trellis_cpu2.log 2>&1
echo "TRELLIS_CPU_EXIT=$? seconds=$(( $(date +%s) - start ))" >> $O/logs/trellis_cpu2.log
