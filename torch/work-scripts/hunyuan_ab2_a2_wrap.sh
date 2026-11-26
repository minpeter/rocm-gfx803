#!/usr/bin/env bash
# lane rx570-all-models: the one wrapper of hunyuan_ab2_a2_run.sh, a script file instead of a `bash -c` body. The go starts
#   nohup bash work/out-rx570am/hunyuan_ab2_a2_wrap.sh >> work/out-rx570am/hunyuan-ab2-a2.launch.out 2>&1 < /dev/null
# It runs the sequence once and appends exactly one EXIT=<rc> line after the run's HAB2_RESULT line.
cd ~/torch-gfx803 || { printf 'HAB2_RESULT outcome=INVALID rc=65 reason=no_repo at=-\nEXIT=65\n'; exit 65; }
bash work/out-rx570am/hunyuan_ab2_a2_run.sh
rc=$?
echo "EXIT=$rc"
exit "$rc"
