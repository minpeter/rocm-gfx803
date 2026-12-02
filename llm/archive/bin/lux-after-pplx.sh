#!/bin/bash
# wait for the pplx GPU lane, then release the Lux rerun (it waits on CHAIN-EXIT in /tmp/pplx-chain.log)
while ! grep -q GPU-PPLX-DONE /tmp/di-gpu-pplx.log 2>/dev/null; do sleep 60; done
sleep 20
echo "CHAIN-EXIT 0 (pplx lane done, manual release $(date -u +%FT%TZ))" >> /tmp/pplx-chain.log
exec bash ~/bin/lux-rerun.sh
