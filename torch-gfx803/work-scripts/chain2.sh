#!/usr/bin/env bash
# lane rx570-all-models, after chain1: paint stage checks, Hunyuan paint (character + toilet), tests, the Hunyuan fridge
# GPU control at the CPU control's reduced settings, then Idol (50 steps) + TSDF on the character.
cd ~/torch-gfx803 || exit 1
q7() {  # lane rx570-all-models guard: run a queue job only with OUT10 set inside this lane's output root
  case "${OUT10:-}" in
    work/out-rx570am|work/out-rx570am/*) bash scripts/gpu-queue-7.sh "$@" ;;
    *) echo "refusing gpu-queue-7.sh $*: OUT10='${OUT10:-<unset>}' is outside work/out-rx570am" >&2; return 2 ;;
  esac
}
while pgrep -f '^bash work/out-rx570am/chain1.sh' > /dev/null; do sleep 20; done
until [ -f weights/RealESRGAN_x4plus.pth ] && [ -f weights/dinov2-giant/.verified ]; do sleep 30; done
export OUT10=work/out-rx570am
N="character toilet" q7 paint-check hunyuan-paint
N=character q7 tests
OUT10=work/out-rx570am/hyfridge-gpu N=fridge JOB_ENV="HUNYUAN_STEPS=20 HUNYUAN_OCTREE=192" q7 hunyuan
N=character q7 idol splat2mesh
echo "CHAIN2_DONE $(date -u +%T)" >> work/out-rx570am/logs/queue7.log
