#!/bin/bash
# GPU-tier downloads for the new-model survey (GGUFs + config dirs). Idempotent.
dl() { url=$1; f=$2; [ -s "$f" ] && { echo "skip $f"; return; }; mkdir -p "$(dirname "$f")"; echo "$(date -u +%FT%TZ) start $f"; aria2c -q -c -x 8 -s 8 -k 8M --file-allocation=none --max-tries=20 --retry-wait=5 -o "$f.part" "$url" && mv "$f.part" "$f" && echo "$(date -u +%FT%TZ) done $f $(du -h $f | cut -f1)"; }
H=https://huggingface.co
M=$HOME/models
cd $M
# StartLux GGUFs (4B Q8 first = first lane)
dl $H/startlux-models/StartLux-Decision-v1.1-4B-Instant-GGUF/resolve/main/StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf StartLux-Decision-v1.1-4B-Instant-Q8_0.gguf
dl $H/mradermacher/OneJev1.6-9B-GGUF/resolve/main/OneJev1.6-9B.Q4_K_M.gguf OneJev1.6-9B.Q4_K_M.gguf
dl $H/startlux-models/StartLux-Decision-v1.1-9B-Instant-GGUF/resolve/main/StartLux-Decision-v1.1-9B-Instant-Q4_K_M.gguf StartLux-Decision-v1.1-9B-Instant-Q4_K_M.gguf
dl $H/mradermacher/OneJev1.6-4B-GGUF/resolve/main/OneJev1.6-4B.Q8_0.gguf OneJev1.6-4B.Q8_0.gguf
dl $H/mradermacher/cerno-9b-GGUF/resolve/main/cerno-9b.Q4_K_M.gguf cerno-9b.Q4_K_M.gguf
dl $H/mradermacher/cerno-4b-GGUF/resolve/main/cerno-4b.Q8_0.gguf cerno-4b.Q8_0.gguf
dl $H/startlux-models/StartLux-Decision-v1.1-2B-Instant-GGUF/resolve/main/StartLux-Decision-v1.1-2B-Instant-Q8_0.gguf StartLux-Decision-v1.1-2B-Instant-Q8_0.gguf
dl $H/startlux-models/StartLux-Decision-v1.1-0.8B-Instant-GGUF/resolve/main/StartLux-Decision-v1.1-0.8B-Instant-Q8_0.gguf StartLux-Decision-v1.1-0.8B-Instant-Q8_0.gguf
dl $H/mradermacher/OneJev1.6-0.8B-GGUF/resolve/main/OneJev1.6-0.8B.Q8_0.gguf OneJev1.6-0.8B.Q8_0.gguf
dl $H/Leptos-ai/Aurelis-2B/resolve/main/aurelis-2b-q8_0.gguf aurelis-2b-q8_0.gguf
# config-only dirs (no safetensors)
for s in 4B 9B 2B 0.8B; do
  hf download startlux-models/StartLux-Decision-v1.1-$s-Instant --exclude "*.safetensors" --local-dir $M/hf/startlux-v1.1-$s >/dev/null 2>&1 && echo "done cfg startlux $s" || echo "FAIL cfg startlux $s"
done
hf download Leptos-ai/Aurelis-2B --exclude "*.gguf" --local-dir $M/hf/aurelis-2b >/dev/null 2>&1 && echo "done cfg aurelis" || echo "FAIL cfg aurelis"
for r in apertixai/cerno-9b apertixai/cerno-4b; do
  n=$(basename $r)
  hf download $r --exclude "*.safetensors" --local-dir $M/hf/$n >/dev/null 2>&1 && echo "done cfg $n" || echo "FAIL cfg $n"
done
echo "$(date -u +%FT%TZ) GPU-GGUF-DONE"
# full-weight repos needing conversion/engine work
hf download corners-ai/CoCo-Decision-2.4-4B --local-dir $M/hf/coco-decision-2.4-4b >/dev/null 2>&1 && echo "done coco2.4" || echo "FAIL coco2.4"
hf download sthanika-ai/Sieve-2B-v3 --local-dir $M/hf/sieve-2b-v3 >/dev/null 2>&1 && echo "done sieve-2b-v3" || echo "FAIL sieve-2b-v3"
hf download victorbennett/Verdin-4B --local-dir $M/hf/verdin-4b >/dev/null 2>&1 && echo "done verdin" || echo "FAIL verdin"
echo "$(date -u +%FT%TZ) ALL-DONE"
