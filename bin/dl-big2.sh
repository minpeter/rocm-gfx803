#!/bin/bash
cd ~/models
# wait for dl-big1 to finish so we do not split the uplink
while pgrep -f "bin/dl-big1.sh" >/dev/null; do sleep 30; done
dl() { url=$1; out=$2; [ -s "$out" ] && { echo "skip $out"; return; }; echo "$(date -u +%FT%TZ) start $out"; aria2c -q -c -x 8 -s 8 -k 8M --file-allocation=none --max-tries=20 --retry-wait=5 -o "$out.part" "$url" && mv "$out.part" "$out" && echo "$(date -u +%FT%TZ) done $out $(du -h $out | cut -f1)"; }
dl https://huggingface.co/mradermacher/Quyet-1.0-Large-GGUF/resolve/main/Quyet-1.0-Large.Q4_K_M.gguf Quyet-1.0-Large.Q4_K_M.gguf
echo ALL-DONE
