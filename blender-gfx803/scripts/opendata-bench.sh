#!/usr/bin/env bash
# Blender Open Data benchmark on the RX 570, with the official launcher, Blender build, benchmark script and scenes:
# only the environment from scripts/blender-gfx803 is added (HIP shim, gfx803 kernel compile settings), so the score
# is comparable with https://opendata.blender.org (sum of the scenes' samples per minute = a device's "Median Score").
#
# Usage: scripts/opendata-bench.sh [-b <blender version>] [-n <runs>] [-o <out dir>] [scene ...]
#   defaults: -b 5.0.0 (newest the launcher offers), -n 2, scenes monster junkshop classroom, out ./opendata-<date>
#   The wrapper's switches apply as usual, e.g. CYCLES_GFX803_TUNED=0, CYCLES_HIP_ADAPTIVE_COMPILE=0.
# Each scene runs on its own (a failing scene keeps the others' results), first once unmeasured to compile and cache
# its kernels (adaptive kernels differ per scene), then <runs> times; the summary takes each scene's median.
# Results are not submitted (the launcher's --submit is for unmodified setups).
set -euo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
ver=5.0.0 runs=2 out=""
while getopts b:n:o: o; do
  case $o in b) ver=$OPTARG ;; n) runs=$OPTARG ;; o) out=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))
if [ $# -gt 0 ]; then scenes=("$@"); else scenes=(monster junkshop classroom); fi
out="${out:-$PWD/opendata-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$out"

ldir="${OPENDATA_LAUNCHER_DIR:-$HOME/.local/opt/blender-benchmark-launcher}"
lver=3.3.0
cli="$ldir/benchmark-launcher-cli"
if [ ! -x "$cli" ]; then
  mkdir -p "$ldir"
  curl -sfL "https://download.blender.org/release/BlenderBenchmark2.0/launcher/benchmark-launcher-cli-$lver-linux.tar.gz" |
    tar xz -C "$ldir"
fi
retry() { for i in 1 2 3 4 5; do "$@" > /dev/null && return 0; sleep $((i * 5)); done; return 1; }
retry "$cli" blender download "$ver"
retry "$cli" scenes download -b "$ver" "${scenes[@]}"
blender=$(ls "${XDG_CACHE_HOME:-$HOME/.cache}"/blender-benchmark-launcher/blender-versions/*/blender-"$ver"-linux-x64/blender | head -1)
export BLENDER="$blender"

{
  echo "date: $(date -Is)"
  echo "blender: $ver ($blender)"
  echo "launcher: $lver"
  echo "repo: $(git -C "$here" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$here" diff --quiet 2>/dev/null || echo ' (dirty)')"
  for v in CYCLES_GFX803_TUNED CYCLES_HIP_ADAPTIVE_COMPILE CYCLES_GFX803_HIPCC CYCLES_GFX803_RUNTIME \
           HSA_NO_SCRATCH_RECLAIM CYCLES_CONCURRENT_STATES_FACTOR CYCLES_HIP_EXTRA_CFLAGS; do
    echo "$v=${!v-<default>}"
  done
} | tee "$out/config.txt"

bench() {  # scene, tag
  "$here/scripts/blender-gfx803" --exec "$cli" benchmark -b "$ver" --device-type HIP --json -v 3 "$1" \
    > "$out/$1.$2.json" 2> "$out/$1.$2.log"
}
for s in "${scenes[@]}"; do
  echo "== $s: warm-up (kernel compile)"
  bench "$s" warm || echo "   warm-up failed: see $out/$s.warm.log"
  for r in $(seq 1 "$runs"); do
    echo "== $s: run $r"
    bench "$s" "run$r" || echo "   failed: see $out/$s.run$r.log"
  done
done

python3 -I - "$out" "${scenes[@]}" <<'EOF' | tee "$out/summary.txt"
import json, statistics, sys
from pathlib import Path
out, scenes = Path(sys.argv[1]), sys.argv[2:]
total, complete = 0.0, True
for s in scenes:
    spm = []
    for f in sorted(out.glob(f'{s}.run*.json')):
        try:
            for r in json.loads(f.read_text() or '[]'):
                spm.append(r['stats']['samples_per_minute'])
        except (ValueError, KeyError) as e:
            print(f'{f.name}: unreadable ({e})')
    if spm:
        m = statistics.median(spm)
        total += m
        print(f'{s:10s} {m:9.2f} samples/min  (runs: {", ".join(f"{x:.2f}" for x in spm)})')
    else:
        complete = False
        print(f'{s:10s}    failed')
print(f'{"score":10s} {total:9.2f}' + ('' if complete else '  (incomplete: failed scenes count as 0)'))
EOF
