#!/usr/bin/env bash
# lane rx570-all-models: character runs through the shared GPU queue (each invocation waits for an idle GPU)
cd ~/torch-gfx803 || exit 1
q7() {  # lane rx570-all-models guard: run a queue job only with OUT10 set inside this lane's output root
  case "${OUT10:-}" in
    work/out-rx570am|work/out-rx570am/*) bash scripts/gpu-queue-7.sh "$@" ;;
    *) echo "refusing gpu-queue-7.sh $*: OUT10='${OUT10:-<unset>}' is outside work/out-rx570am" >&2; return 2 ;;
  esac
}
export OUT10=work/out-rx570am N=character
q7 triposr sf3d spar3d
JOB_ENV="INSTANTMESH_STAGE=diffusion" q7 instantmesh
JOB_ENV="INSTANTMESH_MV=work/out-rx570am/{name}/instantmesh_mv.png" q7 instantmesh-recon
q7 triposg trellis hunyuan
echo "CHAIN1_DONE $(date -u +%T)" >> work/out-rx570am/logs/queue7.log
