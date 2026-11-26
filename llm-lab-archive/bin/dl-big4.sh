#!/bin/bash
cd ~/models/hf/darwin-27b-ztc
while pgrep -f "bin/dl-big3.sh" >/dev/null; do sleep 30; done
R=https://huggingface.co/FINAL-Bench/Darwin-27B-ZTC/resolve/main
dl() { f=$1; [ -s "$f" ] && { echo "skip $f"; return; }; mkdir -p "$(dirname "$f")"; echo "$(date -u +%FT%TZ) start $f"; aria2c -q -c -x 8 -s 8 -k 8M --file-allocation=none --max-tries=20 --retry-wait=5 -o "$f.part" "$R/$f" && mv "$f.part" "$f" && echo "$(date -u +%FT%TZ) done $f $(du -h $f | cut -f1)"; }
for f in README.md autojev/__init__.py autojev/model.py autojev/types.py chat_template.jinja config.json decision_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json ztc_engine.py ztc_server.py; do dl $f; done
for i in $(seq -w 1 11); do dl model-000$i-of-00011.safetensors; done
echo ALL-DONE
