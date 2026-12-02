#!/usr/bin/env bash
# GPU queue 7 (lane 3d-bakeoff-rocm10): this lane's model runs on the ROCm 10.1 rootfs, one at a time, each starting
# only once no other GPU job runs. Outputs in work/out10/<name>/, per-job logs and the step log in work/out10/logs/.
#   setsid nohup bash scripts/gpu-queue-7.sh <job>... > /dev/null 2>&1 < /dev/null &
#   jobs: sgemm triposr sf3d instantmesh spar3d triposg (run in the given order); N="microwave" limits the objects,
#   also (lane rx570-all-models): segment (BiRefNet: $O/photos/<name>.png -> $O/<name>/input.png), hunyuan (shape),
#   hunyuan-paint, idol (splat, IDOL_STEPS default 50), splat2mesh, trellis (trellis.cpp Vulkan on the host,
#   TRELLIS_FLAGS default "--res 512"), tests (tests/test_ops.py and tests/verify_torch.py), paint-check
#   (bakeoff/paint_check.py: paint's rasterizer, DINOv2-giant and RealESRGAN on the GPU against the CPU),
#   TIMEOUT=<s> caps each job (default 4 h), JOB_ENV="X=1 Y=2" adds environment, OUT10=<dir> writes elsewhere
#   (CPU-vs-GPU stage checks). Several invocations serialise on one lock in work/out10/logs.
TORCH_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)" && cd "$TORCH_DIR" || exit 1
O=${OUT10:-work/out10}; L=$O/logs; N=${N:-"microwave toilet fridge"}
mkdir -p "$L"
for n in $N; do mkdir -p "$O/$n"; [ -f "$O/$n/input.png" ] || cp "work/out/$n/input.png" "$O/$n/"; done
vram() { cat /sys/class/drm/card*/device/mem_info_vram_used | head -1; }
busy() { cat /sys/class/drm/card*/device/gpu_busy_percent | head -1; }
step() { echo "=== $(date +%T) $* vram=$(vram) busy=$(busy)" | tee -a "$L/queue7.log"; }
# The chrooted jobs of every lane show up as "<venv>/bin/python scripts/..." processes; the sysfs counters also
# catch GPU work outside a venv (trellis.cpp Vulkan, Blender). Three idle readings 20 s apart, so a chained queue
# script that polls every 10 s and is about to start is seen first.
gpu_idle() {
  ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(busy)" -le 5 ] && [ "$(vram)" -lt 1073741824 ]
}
wait_gpu() {
  local calm=0
  while [ $calm -lt 3 ]; do
    if gpu_idle; then calm=$((calm + 1)); else calm=0; fi
    sleep 20
  done
}
mkdir -p work/out10/logs
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
for job in "$@"; do
  case $job in
    sgemm|segment|splat2mesh|trellis|tests) ;;
    hunyuan) cmd=(env GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python scripts/run_hunyuan.py shape) ;;
    hunyuan-paint) cmd=(.venv7/bin/python scripts/run_hunyuan.py paint) ;;
    paint-check) cmd=(.venv7/bin/python bakeoff/paint_check.py) ;;
    # Idol samples without the rocBLAS sgemm shim (this process only): the shim's own GEMM kernels made its fp16 attention
    # about 2.6x slower; 50 steps took 6,508 s instead of 9,204 s at the same peak VRAM, and the TSDF mesh matched the shim
    # run's within its resampling floor with silhouette IoU >= 0.994 (rx570-all-models evidence/idol_noshim_accept.json).
    idol) cmd=(env LD_PRELOAD= PYTHONPATH="$PWD:$PWD/third_party/idol-sdk" .venv/bin/python scripts/run_idol.py splat
               "$PWD/weights/dinov3-vith16plus") ;;
    triposr) cmd=(env PYTHONPATH="$PWD:$PWD/third_party/TripoSR" .venv/bin/python scripts/run_triposr.py) ;;
    triposg) cmd=(.venv10/bin/python scripts/run_triposg.py) ;;
    sf3d) cmd=(.venv-sf3d/bin/python scripts/run_sf3d.py) ;;
    instantmesh|instantmesh-recon) cmd=(.venv-im/bin/python scripts/run_instantmesh.py) ;;  # -recon: own log
    spar3d) cmd=(.venv-spar3d/bin/python scripts/run_spar3d.py) ;;
    *) step "unknown job $job"; continue ;;
  esac
  step "$job waiting"
  wait_gpu
  step "$job start ($N)"
  if [ "$job" = sgemm ]; then
    timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > "$L/sgemm_shim.log" 2>&1
    step "sgemm shim rc=$?"
    timeout -k 30 600 scripts/rocm-chroot 10 env LD_PRELOAD= .venv/bin/python bakeoff/sgemm_check.py \
      > "$L/sgemm_noshim.log" 2>&1
    step "sgemm noshim rc=$?"
    continue
  fi
  case $job in
    segment)
      photos=(); for n in $N; do photos+=("$O/photos/$n.png"); done
      timeout -k 30 1800 scripts/rocm-chroot 10 env PYTHONPATH="$PWD:$PWD/third_party/idol-sdk" .venv/bin/python \
        scripts/run_idol.py segment "$O" "${photos[@]}" > "$L/segment.log" 2>&1
      rc=$?; sync; step "segment done rc=$rc"; continue ;;
    splat2mesh)
      rc=0
      for n in $N; do
        timeout -k 30 3600 scripts/rocm-chroot 10 .venv/bin/python scripts/splat2mesh.py "$O/$n/splat.ply" "$O/$n" \
          >> "$L/splat2mesh.log" 2>&1 || rc=$?
      done
      sync; step "splat2mesh done rc=$rc"; continue ;;
    trellis)
      # shellcheck disable=SC2086
      timeout -k 60 "${TIMEOUT:-14400}" python3 scripts/run_trellis.py vulkan "$O" $N -- ${TRELLIS_FLAGS:---res 512} \
        > "$L/trellis.log" 2>&1
      rc=$?; sync; step "trellis done rc=$rc"; continue ;;
    tests)
      timeout -k 30 1800 scripts/rocm-chroot 10 env PYTHONPATH="$PWD" .venv/bin/python tests/test_ops.py \
        > "$L/test_ops.log" 2>&1
      step "tests test_ops rc=$?"
      timeout -k 30 1800 scripts/rocm-chroot 10 env PYTHONPATH="$PWD" .venv/bin/python tests/verify_torch.py \
        > "$L/verify_torch.log" 2>&1
      step "tests verify_torch rc=$?"; continue ;;
  esac
  # shellcheck disable=SC2086
  timeout -k 60 "${TIMEOUT:-14400}" scripts/rocm-chroot 10 env ${JOB_ENV:-} "${cmd[@]}" "$O" $N > "$L/$job.log" 2>&1
  rc=$?
  sync  # a VM fault 18 s after a job once left its last outputs as 0-byte files (unflushed page cache)
  step "$job done rc=$rc"
done
step "QUEUE7_DONE $*"
