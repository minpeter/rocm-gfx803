#!/usr/bin/env bash
# resumable HF download: dl.sh <repo> <file>
set -u
cd ~/models
for i in $(seq 1 60); do
  curl -fL -sS --speed-limit 100000 --speed-time 30 -C - -o "$2" "https://huggingface.co/$1/resolve/main/$2" && { echo "OK $2"; exit 0; }
  echo "retry $i ($2)"; sleep 5
done
exit 1
