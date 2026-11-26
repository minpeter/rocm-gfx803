#!/bin/bash
dl() { url=$1; f=$2; [ -s "$f" ] && { echo "skip $f"; return; }; mkdir -p "$(dirname "$f")"; echo "$(date -u +%FT%TZ) start $f"; aria2c -q -c -x 8 -s 8 -k 8M --file-allocation=none --max-tries=20 --retry-wait=5 -o "$f.part" "$url" && mv "$f.part" "$f" && echo "$(date -u +%FT%TZ) done $f $(du -h $f | cut -f1)"; }
cd ~/models/hf/darwin-27b-ztc
dl https://huggingface.co/FINAL-Bench/Darwin-27B-ZTC/resolve/main/readout.safetensors readout.safetensors
cd ~/models/hf/matilda-jev-v1.5
R=https://huggingface.co/Maincode/matilda-jev-v1.5/resolve/main
for f in README.md chat_template.jinja config.json decision_config.json readout.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json preprocessor_config.json processor_config.json configuration_matilda_jev.py modeling_matilda_jev.py processing_matilda_jev.py tokenization_matilda_jev.py predict.py; do dl $R/$f $f; done
while pgrep -f "bin/dl-big4.sh" >/dev/null; do sleep 30; done
for i in $(seq -w 1 11); do dl $R/model-000$i-of-00011.safetensors model-000$i-of-00011.safetensors; done
echo ALL-DONE
