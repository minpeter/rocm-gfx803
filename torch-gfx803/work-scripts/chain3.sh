#!/usr/bin/env bash
# lane rx570-all-models, after chain2: advertised runner knobs never run on gfx803 before, on the character.
cd ~/torch-gfx803 || exit 1
q7() {  # lane rx570-all-models guard: run a queue job only with OUT10 set inside this lane's output root
  case "${OUT10:-}" in
    work/out-rx570am|work/out-rx570am/*) bash scripts/gpu-queue-7.sh "$@" ;;
    *) echo "refusing gpu-queue-7.sh $*: OUT10='${OUT10:-<unset>}' is outside work/out-rx570am" >&2; return 2 ;;
  esac
}
while pgrep -f '^bash work/out-rx570am/chain2.sh' > /dev/null; do sleep 20; done
K=work/out-rx570am/knobs
for v in spar3d-iso-cuda instantmesh-fc-cpu trellis-default hunyuan-dmc hunyuan-mc; do
  mkdir -p "$K/$v/character"; cp -p work/out-rx570am/character/input.png "$K/$v/character/input.png"
done
OUT10=$K/spar3d-iso-cuda N=character JOB_ENV="SPAR3D_ISO=cuda" q7 spar3d
OUT10=$K/instantmesh-fc-cpu N=character \
  JOB_ENV="INSTANTMESH_FC_DEVICE=cpu INSTANTMESH_MV=work/out-rx570am/{name}/instantmesh_mv.png" q7 instantmesh-recon
OUT10=$K/trellis-default N=character TRELLIS_FLAGS=" " q7 trellis
OUT10=$K/hunyuan-dmc N=character JOB_ENV="HUNYUAN_STEPS=20 HUNYUAN_OCTREE=192 HUNYUAN_MC=dmc" q7 hunyuan
OUT10=$K/hunyuan-mc N=character JOB_ENV="HUNYUAN_STEPS=20 HUNYUAN_OCTREE=192" q7 hunyuan
echo "CHAIN3_DONE $(date -u +%T)" >> work/out-rx570am/logs/queue7.log
