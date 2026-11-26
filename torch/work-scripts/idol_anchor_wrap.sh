#!/usr/bin/env bash
# lane rx570-all-models: the one wrapper of the Idol CPU anchor's run scripts, a script file instead of a `bash -c` body.
# The go starts
#   nohup bash work/out-rx570am/idol_anchor_wrap.sh <gpu|cpu> >> work/out-rx570am/idol-anchor-<part>.launch.out 2>&1 < /dev/null
# It runs that part once and appends exactly one EXIT=<rc> line after the run's IDOLA_RESULT line.
cd ~/torch-gfx803 || { printf 'IDOLA_RESULT outcome=INVALID rc=65 reason=no_repo at=-\nEXIT=65\n'; exit 65; }
case ${1:-} in
  gpu|cpu) ;;
  *) printf 'IDOLA_RESULT outcome=INVALID rc=64 reason=usage at=-\nEXIT=64\n'; exit 64 ;;
esac
bash "work/out-rx570am/idol_anchor_$1_run.sh"
rc=$?
echo "EXIT=$rc"
exit "$rc"
