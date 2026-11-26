#!/usr/bin/env bash
# lane rx570-all-models: TRELLIS.2 decoder precision replay, stage R: 8 decode-only replays, CPU ONLY, no flow run.
#   bash work/out-rx570am/trellis_decq_replay.sh    (on llm-lab from ~/torch-gfx803; started once by
#                                                    tools/trellis_decq_go.sh replay; takes no arguments)
# The stage A replay binary (pinned sha256) decodes the 4 preserved latents (R0/R1: stage A's own texlat_pre_denorm.f32;
# U_toilet/U_char: the stage U upstream latents) through each fetched decoder: q8 R0, U_toilet, R1, U_char, then the
# same for f16. Settings equal stage A's and stage UR's q4 replays (CPU backend, 12 threads, nice 19, no Vulkan ICD);
# only --models changes. Rules: evidence/trellis_decq_acceptance.md.
# - Refusals before anything is created: the output dir exists, or the lane dir is not an owned real directory.
# - Refusals before any decode (STOP line, exit 1): a GPU job or lane launcher running, unreadable GPU sysfs, GPU busy
#   above 5 % or VRAM at or above 1 GiB, MemAvailable below 6 GiB, free space below the 25 GiB floor + 512 MiB, stage F
#   not ended with FETCH DONE, any pinned input (both decoders, the dumps, the latents) differing from its sha256 in
#   logs/inputs.sha256, or not exactly one stage A trellis-cli with the pinned sha256.
# - logs/source.txt records the binary hash and the verified input pins; each replay logs one start and one done rc line;
#   a nonzero rc stops the stage (STOP line, exit 1). REPLAY DONE is the last line only after all 8 replays exit 0.
set -u
cd ~/torch-gfx803 || exit 1
R=work/out-rx570am
A=$R/trellis-replay
L=$R/trellis-upref-latents
W=$R/trellis-decq-weights
D=$R/trellis-decq-replay
BIN_SHA=f754c158e19652f110b605331c4ba57c256bd63841cc7206728b886dd7e6c752
FLOOR=26843545600
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$D" ] || [ -L "$D" ]; then
  echo "$(date -u +%FT%TZ) trellis-decq-replay refused: $D exists or $R is not an owned directory" >&2
  exit 2
fi
mkdir "$D" && mkdir "$D/logs" "$D/replays" || exit 2
log() { echo "=== $(date -u +%T) $*" >> "$D/logs/queue.log"; }
stop() { log "STOP: $*"; exit 1; }
num() { case $1 in '' | *[!0-9]*) return 1 ;; esac; }
if pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null \
  || pgrep -f '^bash (scripts/gpu-queue[^ ]*|work/out-rx570am/(chain[0-9]*|fixtures_hier[0-9]*|hier_check[0-9]*|paint_v2[^ /]*|trellis_(diag|replay|upref)[^ /]*|triposg[^ /]*|triposr[^ /]*))\.sh' > /dev/null; then
  stop "a GPU job or lane launcher is running; this CPU job must not overlap it"
fi
b=/sys/class/drm/card0/device
busy=$(cat "$b/gpu_busy_percent" 2> /dev/null)
vram=$(cat "$b/mem_info_vram_used" 2> /dev/null)
{ num "$busy" && num "$vram"; } || stop "GPU sysfs is unreadable"
[ "$busy" -le 5 ] && [ "$vram" -lt 1073741824 ] || stop "GPU busy=$busy vram=$vram: this CPU job must not overlap a GPU job"
mem=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
num "$mem" && [ "$mem" -ge 6291456 ] || stop "MemAvailable ${mem:-unreadable} kB is below 6 GiB"
avail=$(df -B1 --output=avail "$R" | tail -n 1 | tr -d ' ')
num "$avail" && [ "$avail" -ge $((FLOOR + 536870912)) ] || stop "free ${avail:-unreadable} B is below the floor + 512 MiB"
tail -n 1 "$W/logs/fetch.log" 2> /dev/null | grep -qE '^=== [0-9]{2}:[0-9]{2}:[0-9]{2} FETCH DONE$' \
  || stop "stage F has not ended with FETCH DONE"
cat > "$D/logs/inputs.sha256" << 'EOF'
88b4fced46455e02f316664d5c43584a311921dd9a1cdc1b7b7d981cca9214d4  work/out-rx570am/trellis-decq-weights/q8/tex_dec.gguf
858d1e0079254e1d1f0596d7fa3a747d21bfe80f83d810e735a1e0b9db550322  work/out-rx570am/trellis-decq-weights/f16/tex_dec.gguf
3833d2213a4af77b69f0a12cec577c39cd7ceda7ab6679ef126c656d556b95e7  work/out-rx570am/trellis-replay/dumps/toilet/tcoords.i32
429a0a399c4f75a51242c7eff6f3a47b1909f9e8b79513f3eec185e296daebfd  work/out-rx570am/trellis-replay/dumps/toilet/tsubs.bin
3b8c60e64fb6bbea1ed1d906887f9256ea7a46d5a83a10badd4f3c633f2268a2  work/out-rx570am/trellis-replay/dumps/toilet/texlat_pre_denorm.f32
725be76a7c0c9251c2a9ec6fbe33782922151918d3f263c7d32a9a86d4dc4a9f  work/out-rx570am/trellis-replay/dumps/toilet/input.png
d8b4b225ea0e028011e35197a1ca59765ed9eb63409b197996d9b4605b575717  work/out-rx570am/trellis-replay/dumps/character/tcoords.i32
cd9ffeb07f43c3bf6ad7852175533428c2840210b8c6a4710f22f74a9bb91a64  work/out-rx570am/trellis-replay/dumps/character/tsubs.bin
c5c5471390dfa790f4ca7b40ddd298d29ff5326717f4f8d73fba647c2a472c5b  work/out-rx570am/trellis-replay/dumps/character/texlat_pre_denorm.f32
1eba662f7f52aa42b728c5199d06ef2ba379bdd6ae05d5fb34f20819fee45aaa  work/out-rx570am/trellis-replay/dumps/character/input.png
27f010b34d6746257d023bfdd78973c0787180a571abe7cd6fa219e7b9c9d884  work/out-rx570am/trellis-upref-latents/toilet.f32
6868d018ea513fb1700b2f90b564d09e7f09bd45ecd6496e90126ca25f76c62d  work/out-rx570am/trellis-upref-latents/char.f32
EOF
nice -n 19 ionice -c3 sha256sum --strict -c "$D/logs/inputs.sha256" > "$D/logs/inputs.check" 2>&1 \
  || stop "a pinned input differs from its sha256 (logs/inputs.check)"
mapfile -t clis < <(find "$A/build-cpu-avx2" -name trellis-cli -type f)
[ "${#clis[@]}" = 1 ] && [ -x "${clis[0]}" ] || stop "expected exactly one executable stage A trellis-cli, found ${#clis[@]}"
cli=${clis[0]}
[ "$(sha256sum < "$cli" | cut -c1-64)" = "$BIN_SHA" ] || stop "the stage A binary differs from its pinned sha256"
{
  echo "binary $(sha256sum < "$cli")"
  cat "$D/logs/inputs.sha256"
} > "$D/logs/source.txt"
replay() { # name decoder dump [latent]
  mkdir "$D/replays/$1" || stop "cannot create replays/$1"
  log "replay $1 start"
  env TRELLIS_DECODE_ONLY="$A/dumps/$3" TRELLIS_REPLAY_OUT="$D/replays/$1" ${4:+"TRELLIS_REPLAY_LATENT=$4"} \
    VK_ICD_FILENAMES=/nonexistent.json /usr/bin/time -v -o "$D/logs/time_replay_$1.txt" nice -n 19 "$cli" \
    "$A/dumps/$3/input.png" "$D/replays/$1/unused.glb" --models "$W/$2" --backend CPU -t 12 -v > "$D/logs/replay_$1.log" 2>&1
  rc=$?
  log "replay $1 done rc=$rc"
  [ "$rc" = 0 ] || stop "replay $1 failed"
}
for dec in q8 f16; do
  replay "${dec}_R0_toilet_own" "$dec" toilet
  replay "${dec}_U_toilet" "$dec" toilet "$L/toilet.f32"
  replay "${dec}_R1_character_own" "$dec" character
  replay "${dec}_U_char" "$dec" character "$L/char.f32"
done
log "REPLAY DONE"
