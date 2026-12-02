#!/usr/bin/env bash
# lane rx570-all-models, after chain3: TripoSR with the DEVICE-aware runner (fixtures + character, current source),
# InstantMesh's single-process default (INSTANTMESH_STAGE=all) on the GPU, TripoSG's fridge through the hierarchical
# decoder at the default 50 steps (same CPU-seeded latents as the flash-decoded fixture), SPAR3D from its own points.
cd ~/torch-gfx803 || exit 1
q7() {  # lane rx570-all-models guard: run a queue job only with OUT10 set inside this lane's output root
  case "${OUT10:-}" in
    work/out-rx570am|work/out-rx570am/*) bash scripts/gpu-queue-7.sh "$@" ;;
    *) echo "refusing gpu-queue-7.sh $*: OUT10='${OUT10:-<unset>}' is outside work/out-rx570am" >&2; return 2 ;;
  esac
}
while pgrep -f '^bash work/out-rx570am/chain3.sh' > /dev/null; do sleep 20; done
K=work/out-rx570am/knobs
OUT10=work/out-rx570am N="microwave toilet fridge character" q7 triposr
mkdir -p $K/instantmesh-single/character $K/triposg-hier9/fridge $K/spar3d-points/character
cp -p work/out-rx570am/character/input.png $K/instantmesh-single/character/
cp -p work/out-rx570am/character/input.png $K/spar3d-points/character/
cp -p work/out/fridge/input.png $K/triposg-hier9/fridge/
OUT10=$K/instantmesh-single N=character TIMEOUT=1800 q7 instantmesh
OUT10=$K/triposg-hier9 N=fridge JOB_ENV="TRIPOSG_DECODERS=hierarchical:9" q7 triposg
OUT10=$K/spar3d-points N=character JOB_ENV="SPAR3D_POINTS=work/out-rx570am/character/spar3d_points.ply" q7 spar3d
echo "CHAIN4_DONE $(date -u +%T)" >> work/out-rx570am/logs/queue7.log
