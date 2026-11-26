#!/bin/bash
# full-weight repos needing conversion/engine work (hf CLI from the kit venv; PATH lacks it over ssh)
HF=$HOME/decision-index/.venv/bin/hf
M=$HOME/models/hf
$HF download Leptos-ai/Aurelis-2B --exclude "*.gguf" --local-dir $M/aurelis-2b >/dev/null 2>&1 && echo "$(date -u +%FT%TZ) done cfg aurelis" || echo "FAIL cfg aurelis"
$HF download corners-ai/CoCo-Decision-2.4-4B --local-dir $M/coco-decision-2.4-4b >/dev/null 2>&1 && echo "$(date -u +%FT%TZ) done coco2.4" || echo "FAIL coco2.4"
$HF download sthanika-ai/Sieve-2B-v3 --local-dir $M/sieve-2b-v3 >/dev/null 2>&1 && echo "$(date -u +%FT%TZ) done sieve-2b-v3" || echo "FAIL sieve-2b-v3"
$HF download victorbennett/Verdin-4B --local-dir $M/verdin-4b >/dev/null 2>&1 && echo "$(date -u +%FT%TZ) done verdin" || echo "FAIL verdin"
echo "$(date -u +%FT%TZ) ALL-DONE"
