#!/usr/bin/env bash
# lane rx570-all-models: InstantMesh reconstruction again with the axis fix (app.py's (y, z, x) reorder before
# save_glb's flip), from each run's own multiview: the three fixtures (work/out10) and the character.
cd ~/torch-gfx803 || exit 1
q7() {  # lane rx570-all-models guard: run a queue job only with OUT10 set inside this lane's output root
  case "${OUT10:-}" in
    work/out-rx570am|work/out-rx570am/*) bash scripts/gpu-queue-7.sh "$@" ;;
    *) echo "refusing gpu-queue-7.sh $*: OUT10='${OUT10:-<unset>}' is outside work/out-rx570am" >&2; return 2 ;;
  esac
}
F=work/out-rx570am/instantmesh-fixed
for n in microwave toilet fridge; do mkdir -p $F/$n; cp -p work/out/$n/input.png $F/$n/input.png; done
OUT10=$F N="microwave toilet fridge" JOB_ENV="INSTANTMESH_MV=work/out10/{name}/instantmesh_mv.png" q7 instantmesh-recon
cp -p work/out-rx570am/character/instantmesh.glb work/out-rx570am/character/instantmesh_axisbug.glb
cp -p work/out-rx570am/character/instantmesh_timing.json work/out-rx570am/character/instantmesh_axisbug_timing.json
OUT10=work/out-rx570am N=character JOB_ENV="INSTANTMESH_MV=work/out-rx570am/{name}/instantmesh_mv.png" q7 instantmesh-recon
echo "CHAIN5_DONE $(date -u +%T)" >> work/out-rx570am/logs/queue7.log
