#!/usr/bin/env bash
cd ~/torch-gfx803 || exit 1
R=work/out-rx570am; O=$R/triposg-b-apply
TP=third_party/TripoSG; IU=$TP/triposg/inference_utils.py
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) triposg-b-apply refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || exit 2
F=$O/receipt.txt
log() { echo "$*" >> "$F"; }
stop() { log "STOP: $*"; exit 1; }
log "triposg-b-apply $(date -u +%FT%TZ)"
pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && stop "a .venv python process is running"
LAUNCHERS='^bash (scripts/gpu-queue|([^ ]*/)?work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|trellis_upref|trellis_upref_replay|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run|hunyuan_ab_run|triposg_hier9_nowrap_run|paint_probe6_run|triposg_b_llmlab_apply)\.sh)'
lineage() { local p=$1; while [ -n "$p" ] && [ "$p" -gt 1 ]; do echo "$p"; p=$(ps -o ppid= -p "$p" | tr -d ' '); done; }
mine=$(lineage $$)
competing=""
for pid in $(pgrep -f "$LAUNCHERS"); do
  ps -p "$pid" > /dev/null || continue
  grep -qx "$pid" <<< "$mine" && continue
  lineage "$pid" | grep -qx "$$" && continue
  competing="$competing $pid"
done
[ -n "$competing" ] && stop "a queue or lane launcher is running (pids:$competing)"
pin() { [ "$(md5sum < "$1" | cut -c1-32)" = "$2" ] || stop "$1 md5 is not $2"; }
pin scripts/fetch-hard.sh 67ff6cf2bf0e8772e038e54b020e16d5
pin patches/TripoSG.patch 7fa5d2fe656d1b02b9077087bcfd7f1f
pin patches/TripoSG-indexput-B.patch 969d4a116a8cfc026771a048b3c4e767
[ "$(git -C $TP rev-parse HEAD)" = fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c ] || stop "TripoSG HEAD is not fc5c409"
log "before: $(md5sum $TP/scripts/image_process.py $IU $TP/triposg/pipelines/pipeline_triposg.py | tr '\n' ' ')"
before=$(md5sum < $IU | cut -c1-32)
case $before in
  3623fb0c69e4c80e3950c417ec7d99ab|d141618246d210600c59b180836c2bdd) ;;
  *) stop "inference_utils.py md5 $before is neither the pre-integration nor the integrated bytes" ;;
esac
cp -p $IU $O/inference_utils.before.py
sed -n '/^apply_patch() {/,/^}/p' scripts/fetch-hard.sh > $O/helper.sh
grep -E '^(git -C TripoSG checkout|apply_patch TripoSG )' scripts/fetch-hard.sh > $O/step.sh
[ "$(wc -l < $O/step.sh)" = 3 ] || stop "the TripoSG step in fetch-hard.sh is not the reviewed 3 lines"
{ echo 'set -euo pipefail'; cat $O/helper.sh $O/step.sh; } > $O/triposg_step.sh
(cd third_party && bash "../$O/triposg_step.sh") >> "$F" 2>&1 || stop "apply step failed"
after=$(md5sum < $IU | cut -c1-32)
[ "$after" = d141618246d210600c59b180836c2bdd ] || stop "inference_utils.py md5 after the step is $after"
pin $TP/scripts/image_process.py f72677121ad711001845467dda72b243
pin $TP/triposg/pipelines/pipeline_triposg.py 804ddfdd4176b37ead4b35face2965f8
python3 - $O/inference_utils.before.py $IU >> "$F" 2>&1 <<'EOF' || stop "source contract failed"
import ast
import sys


def top(path):
    tree = ast.parse(open(path).read())
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}


a, b = top(sys.argv[1]), top(sys.argv[2])
changed = sorted(k for k in a if k in b and a[k] != b[k])
flash_same = a['flash_extract_geometry'] == b['flash_extract_geometry']
print('source contract: flash_extract_geometry', 'unchanged' if flash_same else 'CHANGED', 'changed', changed)
sys.exit(0 if flash_same and changed in ([], ['hierarchical_extract_geometry']) else 1)
EOF
(cd third_party && bash "../$O/triposg_step.sh") >> "$F" 2>&1 || stop "idempotent rerun failed"
[ "$(md5sum < $IU | cut -c1-32)" = d141618246d210600c59b180836c2bdd ] || stop "the rerun changed inference_utils.py"
log "after: $(md5sum $TP/scripts/image_process.py $IU $TP/triposg/pipelines/pipeline_triposg.py | tr '\n' ' ')"
log "APPLY DONE"
