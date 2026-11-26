#!/usr/bin/env bash
# lane rx570-all-models: TRELLIS.2 decoder precision replay, stage F (fetch). Network and disk only: no GPU, no model run.
#   bash work/out-rx570am/trellis_decq_fetch.sh     (on llm-lab from ~/torch-gfx803; started once by
#                                                    tools/trellis_decq_go.sh fetch; takes no arguments)
# Fetches exactly two files of HF ilintar/trellis2-gguf at the pinned commit a57397bd3d351599d9729fc144b3f87c3f87d65b:
#   q8/tex_dec.gguf             881,344,576 B  -> work/out-rx570am/trellis-decq-weights/q8/tex_dec.gguf
#   tex_dec.gguf (repo root)    948,713,888 B  -> work/out-rx570am/trellis-decq-weights/f16/tex_dec.gguf
# (GGUF headers read 2026-11-11: q8 has 40 F16, 66 Q8_0 and 178 F32 tensors; the root file has 106 F16 and 178 F32, no
# quantized tensor.) The shared weights/ tree is not touched.
# - Refusals before anything is created: the weights dir exists, or the lane dir is not an owned real directory.
# - Before each download: the free bytes of the lane dir's filesystem minus every byte still to fetch must stay at or
#   above the 25 GiB floor (26,843,545,600 B).
# - Each file is written to <dir>/tex_dec.gguf.part (created exclusively), its size and sha256 are checked, it is
#   hard-linked to tex_dec.gguf (which fails if that exists), the .part name is removed and the file is made 0444.
# - Any failure appends "STOP: <reason>" to logs/fetch.log, keeps every byte already written, retries nothing beyond
#   curl's own 3 retries of transient errors, and exits 1. FETCH DONE is the last log line only after both files verify
#   again in place (sha256sum -c into logs/weights.check).
set -u
cd ~/torch-gfx803 || exit 1
R=work/out-rx570am
W=$R/trellis-decq-weights
URL=https://huggingface.co/ilintar/trellis2-gguf/resolve/a57397bd3d351599d9729fc144b3f87c3f87d65b
FLOOR=26843545600
Q8_BYTES=881344576
Q8_SHA=88b4fced46455e02f316664d5c43584a311921dd9a1cdc1b7b7d981cca9214d4
F16_BYTES=948713888
F16_SHA=858d1e0079254e1d1f0596d7fa3a747d21bfe80f83d810e735a1e0b9db550322
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$W" ] || [ -L "$W" ]; then
  echo "$(date -u +%FT%TZ) trellis-decq-fetch refused: $W exists or $R is not an owned directory" >&2
  exit 2
fi
mkdir "$W" && mkdir "$W/logs" "$W/q8" "$W/f16" || exit 2
log() { echo "=== $(date -u +%T) $*" >> "$W/logs/fetch.log"; }
stop() { log "STOP: $*"; exit 1; }
num() { case $1 in '' | *[!0-9]*) return 1 ;; esac; }
command -v curl > /dev/null || stop "curl is missing"
fetch() { # src dir bytes sha256 bytes-still-to-fetch
  local part=$W/$2/tex_dec.gguf.part final=$W/$2/tex_dec.gguf avail size got
  avail=$(df -B1 --output=avail "$R" | tail -n 1 | tr -d ' ')
  num "$avail" || stop "free space of $R is unreadable"
  [ $((avail - $5)) -ge "$FLOOR" ] || stop "free $avail B minus $5 B still to fetch is below the floor $FLOOR B"
  (set -C; : > "$part") 2> /dev/null || stop "$part exists"
  log "fetch $1 start free=$avail"
  curl --fail --location --silent --show-error --retry 3 --retry-delay 10 --connect-timeout 20 -o "$part" "$URL/$1" \
    2>> "$W/logs/fetch.log" || stop "curl failed for $1"
  size=$(stat -c %s "$part")
  [ "$size" = "$3" ] || stop "$1 has $size B, expected $3"
  got=$(nice -n 19 ionice -c3 sha256sum < "$part" | cut -c1-64)
  [ "$got" = "$4" ] || stop "$1 has sha256 $got, expected $4"
  ln "$part" "$final" || stop "cannot link $final"
  { rm -- "$part" && chmod 0444 "$final"; } || stop "cannot finish $final"
  log "fetch $1 done bytes=$size sha256=$got"
}
fetch q8/tex_dec.gguf q8 "$Q8_BYTES" "$Q8_SHA" $((Q8_BYTES + F16_BYTES))
fetch tex_dec.gguf f16 "$F16_BYTES" "$F16_SHA" "$F16_BYTES"
printf '%s  %s\n' "$Q8_SHA" "$W/q8/tex_dec.gguf" "$F16_SHA" "$W/f16/tex_dec.gguf" > "$W/logs/weights.sha256"
nice -n 19 ionice -c3 sha256sum --strict -c "$W/logs/weights.sha256" > "$W/logs/weights.check" 2>&1 \
  || stop "a fetched file no longer matches its sha256"
log "free after: $(df -B1 --output=avail "$R" | tail -n 1 | tr -d ' ') B"
log "FETCH DONE"
