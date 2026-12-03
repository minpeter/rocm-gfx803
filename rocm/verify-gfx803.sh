#!/usr/bin/env bash
# Verify host and ROCm 10.1 chroot health on AMD Polaris (gfx803).
# Peak GPU test VRAM stays well under 256 MiB (safe alongside running GPU services).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ROCM10_CHROOT_EXPLICIT="${ROCM10_CHROOT:+1}"
CHROOT_CMD="${ROCM10_CHROOT:-$SCRIPT_DIR/rocm10-chroot}"
export ROCM10_ROOT="${ROCM10_ROOT:-$HOME/rocm10/rootfs}"
ROCR_R800_LIB="${ROCR_R800_LIB:-${ROCR10_PREFIX:-$HOME/rocm10/rocr-gfx803}/lib}"
CHROOT_LD_PRELOAD="${CHROOT_LD_PRELOAD-/opt/rocm/lib/libgfx803_sgemm_shim.so}"

HOST_ONLY=0; CHECK_R800=0; JSON_OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --host-only)  HOST_ONLY=1 ;;
    --check-r800) CHECK_R800=1 ;;
    --json)
      shift
      [ $# -gt 0 ] || { echo "Error: --json requires a file path (or - for stdout)" >&2; exit 2; }
      JSON_OUT="$1"
      ;;
    --json=*)     JSON_OUT="${1#--json=}" ;;
    -h|--help)    echo "Usage: $(basename "$0") [--host-only] [--check-r800] [--json <path>]"; exit 0 ;;
    *)            echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ -n "$ROCM10_CHROOT_EXPLICIT" ] && [ ! -x "$CHROOT_CMD" ]; then
  echo "Error: ROCM10_CHROOT is not executable: $CHROOT_CMD" >&2
  exit 1
fi

PASS=0; WARN=0; FAIL=0
RESULTS_TMP=""
if [ -n "$JSON_OUT" ]; then
  RESULTS_TMP="$(mktemp /tmp/verify_gfx803_XXXXXX.tsv)"
  trap 'rm -f "$RESULTS_TMP"' EXIT
fi
record_result() {
  [ -n "$RESULTS_TMP" ] || return 0
  printf '%s\t%s\n' "$1" "$(printf '%s' "$2" | tr '\t\r\n' '   ')" >> "$RESULTS_TMP"
}
ok()   { PASS=$((PASS + 1)); record_result "pass" "$*"; printf '[PASS] %s\n' "$*"; }
warn() { WARN=$((WARN + 1)); record_result "warn" "$*"; printf '[WARN] %s\n' "$*"; }
fail() { FAIL=$((FAIL + 1)); record_result "fail" "$*"; printf '[FAIL] %s\n' "$*"; }
run_step() {
  local label="$1" out rc=0; shift
  out="$("$@" 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ]; then ok "$label: $(printf '%s' "$out" | tail -n 1)"
  else fail "$label (exit $rc): $(printf '%s' "$out" | tail -n 3 | tr '\n' ' ')"; fi
}

RUN_START="$(date '+%Y-%m-%d %H:%M:%S')"
echo "=== Host checks ==="
krel="$(uname -r)"
case "$krel" in
  6.13.*|6.14.*) warn "Kernel $krel: known KFD segfault regressions on gfx803 (use <=6.12 or >=6.15)" ;;
  7.0.*)         ok "Kernel $krel (rocm10-chroot sets GPU_PINNED_MIN_XFER_SIZE=4096; PR #12/#13 adds h2d-staged-copy)" ;;
  *)             ok "Kernel $krel" ;;
esac

if [ -r /dev/kfd ] && [ -w /dev/kfd ] && [ -r /dev/dri/renderD128 ] && [ -w /dev/dri/renderD128 ]; then
  ok "Device access: /dev/kfd and /dev/dri/renderD128 readable/writable"
else fail "Device access: missing rw permission on /dev/kfd or /dev/dri/renderD128"; fi

groups_pad=" $(id -Gn) "
if [[ "$groups_pad" == *" render "* && "$groups_pad" == *" video "* ]]; then
  ok "Groups: user in render and video"
elif [ "$(id -u)" -eq 0 ]; then
  ok "Groups: running as root (direct /dev/kfd and /dev/dri access)"
else warn "Groups: user should belong to render and video (current: $(id -Gn))"; fi

atomics_found=0
for link in /sys/class/kfd/kfd/topology/nodes/*/io_links/0/properties; do
  [ -r "$link" ] || continue; atomics_found=1
  node_id="$(basename "$(dirname "$(dirname "$(dirname "$link")")")")"
  flags="$(awk '$1 == "flags" { print $2 }' "$link")"
  if [ -n "$flags" ] && [ $((flags & 12)) -eq 0 ]; then
    ok "KFD PCIe AtomicOps (node$node_id): 32-bit & 64-bit enabled (flags=$flags)"
  else warn "KFD PCIe AtomicOps (node$node_id): atomics restricted (flags=${flags:-unknown})"; fi
done
[ "$atomics_found" -eq 1 ] || warn "KFD topology io_links not found under /sys/class/kfd"

drm_found=0
for dev in /sys/class/drm/card*/device; do
  [ -r "$dev/mem_info_vram_total" ] || continue
  drm_found=1; card="$(basename "$(dirname "$dev")")"
  if [ -r "$dev/pp_dpm_mclk" ]; then
    max_mclk="$(awk '{ gsub(/[^0-9]/, "", $2); if ($2 + 0 > m) m = $2 + 0 } END { print m + 0 }' "$dev/pp_dpm_mclk")"
    if [ "$max_mclk" -gt 1750 ]; then warn "VRAM MCLK ($card): max ${max_mclk} MHz > 1750 MHz (mining-VBIOS marginality)"
    else ok "VRAM MCLK ($card): max ${max_mclk} MHz (<= 1750 MHz)"; fi
  fi
  used_b="$(cat "$dev/mem_info_vram_used")"; total_b="$(cat "$dev/mem_info_vram_total")"
  ok "VRAM ($card): $((used_b / 1048576)) MiB used / $((total_b / 1048576)) MiB total ($(((total_b - used_b) / 1048576)) MiB free)"
done
[ "$drm_found" -eq 1 ] || warn "No AMD DRM card with mem_info_vram_total found"

if [ -r /sys/module/pcie_aspm/parameters/policy ]; then
  aspm_raw="$(cat /sys/module/pcie_aspm/parameters/policy)"
  aspm_cur="$(printf '%s' "$aspm_raw" | sed -n 's/.*\[\([^]]*\)\].*/\1/p')"
  case "$aspm_cur" in
    powersave|powersupersave) warn "PCIe ASPM policy: [$aspm_cur] (consider default/performance if GPU stalls)" ;;
    *)                        ok "PCIe ASPM policy: [${aspm_cur:-$aspm_raw}]" ;;
  esac
else warn "PCIe ASPM policy sysfs node unavailable"; fi

if [ -x /opt/rocm/bin/rocminfo ]; then
  rinfo="$(/opt/rocm/bin/rocminfo 2>/dev/null || true)"
  if [[ "$rinfo" == *gfx803* && "$rinfo" == *KERNEL_DISPATCH* ]]; then
    ok "Host rocminfo: gfx803 agent with KERNEL_DISPATCH"
  else fail "Host rocminfo: gfx803 / KERNEL_DISPATCH not detected"; fi
else warn "Host /opt/rocm/bin/rocminfo not installed"; fi

IN_CONTAINER=0
if [ "$HOST_ONLY" -eq 0 ] && [ ! -d "$ROCM10_ROOT/opt/rocm" ] && [ -x /opt/venv/bin/python ] && [ -d /opt/rocm ]; then
  IN_CONTAINER=1
fi

if [ "$IN_CONTAINER" -eq 0 ] && [ -e /usr/lib/x86_64-linux-gnu/libxml2.so.16 ]; then
  if [ -e /opt/rocm/lib/llvm/lib/libxml2.so.2 ]; then ok "Ubuntu 26.04 libxml2.so.2 shim present"
  else warn "Ubuntu 26.04 host missing /opt/rocm/lib/llvm/lib/libxml2.so.2 shim"; fi
fi

if [ "$HOST_ONLY" -eq 0 ] && { [ "$IN_CONTAINER" -eq 1 ] || { [ -d "$ROCM10_ROOT/opt/rocm" ] && [ -x "$CHROOT_CMD" ]; }; }; then
  if [ "$IN_CONTAINER" -eq 1 ]; then
    echo "=== ROCm 10.1 container checks ==="
    rocm_runner=(env)
  else
    echo "=== ROCm 10.1 chroot checks ==="
    rocm_runner=("$CHROOT_CMD" env)
  fi
  chroot_env=(
    "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-8.0.3}"
    "ROC_ENABLE_PRE_VEGA=${ROC_ENABLE_PRE_VEGA:-1}"
    "TORCH_BLAS_PREFER_HIPBLASLT=${TORCH_BLAS_PREFER_HIPBLASLT:-0}"
    "ROCM_PATH=/opt/rocm"
  )
  if [ -n "$CHROOT_LD_PRELOAD" ]; then
    if { [ "$IN_CONTAINER" -eq 1 ] && [ -e "$CHROOT_LD_PRELOAD" ]; } \
      || [ -e "$ROCM10_ROOT$CHROOT_LD_PRELOAD" ] \
      || { [[ "$CHROOT_LD_PRELOAD" == /opt/rocm/lib/* ]] && compgen -G "$ROCM10_ROOT/opt/rocm/core-*/lib/${CHROOT_LD_PRELOAD#/opt/rocm/lib/}" >/dev/null; } \
      || { [ "$IN_CONTAINER" -eq 0 ] && sudo -n chroot "$ROCM10_ROOT" /usr/bin/test -e "$CHROOT_LD_PRELOAD" 2>/dev/null; }; then
      chroot_env+=("LD_PRELOAD=$CHROOT_LD_PRELOAD")
    else
      warn "CHROOT_LD_PRELOAD not found: $CHROOT_LD_PRELOAD (running without LD_PRELOAD)"
    fi
  fi

  run_step "PyTorch + SGEMM shim + GEMM/H2D/D2H/Conv2d" "${rocm_runner[@]}" "${chroot_env[@]}" /opt/venv/bin/python - <<'PY'
import os, torch
preload = os.environ.get("LD_PRELOAD", "")
assert not preload or os.path.exists(preload), f"LD_PRELOAD missing: {preload}"
assert torch.cuda.is_available(), "torch.cuda unavailable"
dev, archs = torch.cuda.get_device_name(0), torch.cuda.get_arch_list()
torch.manual_seed(0)
# Cover tiny/non-aligned shapes (Small-GEMM regressions) and large shapes with immediate SGEMM->HGEMM cross-type checks.
shapes = [
    (1, 1, 1), (3, 5, 7), (15, 31, 33), (33, 65, 17), (127, 255, 63),
    (512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (1024, 64, 1024),
]
for m, k, n in shapes:
    a, b = torch.randn(m, k), torch.randn(k, n); r32 = a.double() @ b.double()
    e32 = ((a.cuda() @ b.cuda()).cpu().double() - r32).abs().max().item() / max(r32.abs().max().item(), 1e-9)
    a16, b16 = a.half(), b.half(); r16 = a16.double() @ b16.double()
    e16 = ((a16.cuda() @ b16.cuda()).cpu().double() - r16).abs().max().item() / max(r16.abs().max().item(), 1e-9)
    assert e32 < 1e-4 and e16 < 5e-3, f"GEMM {m}x{k}x{n}: e32={e32} e16={e16}"
buf = torch.arange(4096, dtype=torch.float32); g = buf.cuda()
assert torch.equal(g[13:1037].cpu(), buf[13:1037]) and torch.equal(buf[17:1041].cuda().cpu(), buf[17:1041])
conv, inp = torch.nn.Conv2d(16, 16, 3, padding=1).cuda().eval(), torch.randn(2, 16, 32, 32, device="cuda")
with torch.no_grad():
    ref = conv(inp).cpu()
    for _ in range(5): assert torch.equal(conv(inp).cpu(), ref)
print(f"torch {torch.__version__} (HIP {torch.version.hip}), {dev} {archs}, {len(shapes)} GEMM shapes/H2D/D2H/Conv2d OK")
PY

  run_step "PyTorch LayerNorm & RMSNorm (fp32/fp16, 64..1280)" "${rocm_runner[@]}" "${chroot_env[@]}" /opt/venv/bin/python - <<'PY'
import torch, torch.nn.functional as F
torch.manual_seed(0)
max_e32, max_e16 = 0.0, 0.0
# Guards against gfx803 silent 28-48% LayerNorm/RMSNorm corruption at widths >= 256 (contiguous and unaligned strided views).
for w in (64, 320, 640, 768, 1024, 1280):
    wide = torch.randn(128, w + 3) * 2
    weight, bias = torch.randn(w), torch.randn(w)
    for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 3e-3)):
        wd, bd, wg = weight.to(dtype).cuda(), bias.to(dtype).cuda(), wide.to(dtype).cuda()
        for off in (0, 3):
            xc = wide.to(dtype)[:, off:off + w]
            xg = wg[:, off:off + w]
            for name, ref, got in (
                ("layer_norm", F.layer_norm(xc.float(), (w,), weight.float(), bias.float()), F.layer_norm(xg, (w,), wd, bd)),
                ("rms_norm", F.rms_norm(xc.float(), (w,), weight.float(), 1e-6), F.rms_norm(xg, (w,), wd, 1e-6)),
            ):
                err = ((got.float().cpu() - ref).abs().max() / ref.abs().max()).item()
                assert err < tol, f"{name} w={w} {dtype} off={off}: err={err:.2e}"
                if dtype == torch.float32: max_e32 = max(max_e32, err)
                else: max_e16 = max(max_e16, err)
print(f"LayerNorm & RMSNorm 64..1280 OK (max_fp32={max_e32:.2e}, max_fp16={max_e16:.2e})")
PY

  run_step "Interleaved Conv2d switching & sort-TopK" "${rocm_runner[@]}" "${chroot_env[@]}" /opt/venv/bin/python - <<'PY'
import sys, torch, torch.nn as nn
torch.manual_seed(42)
# 1. Interleaved Conv2d/ConvTranspose2d state-poisoning probe (MIOpen coherence across 50 switches).
monitor = nn.Conv2d(64, 64, 1).cuda().eval()
xm = torch.randn(1, 64, 16, 16, device="cuda")
convs = [
    nn.Conv2d(32, 32, 3, padding=1).cuda().eval(),
    nn.Conv2d(32, 64, 3, stride=2, padding=1).cuda().eval(),
    nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1).cuda().eval(),
]
xs = [
    torch.randn(1, 32, 32, 32, device="cuda"),
    torch.randn(1, 32, 32, 32, device="cuda"),
    torch.randn(1, 64, 8, 8, device="cuda"),
]
with torch.no_grad():
    base = monitor(xm).clone()
    max_drift = 0.0
    for _ in range(50):
        for c, x in zip(convs, xs):
            c(x)
        max_drift = max(max_drift, (base - monitor(xm)).abs().max().item())
assert max_drift < 1e-6, f"interleaved Conv2d drift={max_drift:.2e}"
# 2. Verify GPU torch.sort-backed TopK path (used by gfx803_ops to avoid unpatched aten::topk page-0 VM fault).
for shape, k, dim in (((2, 4), 2, -1), ((8, 64), 5, -1), ((32000,), 50, 0)):
    x = torch.randn(shape)
    rv, ri = torch.topk(x, k, dim=dim, largest=True, sorted=True)
    sv, si = torch.sort(x.cuda(), dim=dim, descending=True, stable=True)
    d = dim % x.ndim
    gv, gi = sv.narrow(d, 0, k).cpu(), si.narrow(d, 0, k).cpu()
    assert torch.equal(gv, rv) and torch.equal(torch.gather(x, d, gi), rv), f"sort-topk mismatch {shape}"
# 3. If gfx803_ops autoload is active (turnkey image), verify direct torch.topk([2, 4], 2) succeeds on GPU!
extra = ""
if "gfx803_ops" in sys.modules:
    x = torch.randn(2, 4)
    rv, ri = torch.topk(x, 2, dim=-1)
    gv, gi = torch.topk(x.cuda(), 2, dim=-1)
    assert torch.equal(gv.cpu(), rv) and torch.equal(gi.cpu(), ri)
    extra = ", gfx803_ops autoload torch.topk OK"
print(f"50x interleaved Conv2d max_drift={max_drift:.2e}, sort-TopK parity OK{extra}")
PY

  run_step "torch.linalg (qr/cholesky/svd)" "${rocm_runner[@]}" "${chroot_env[@]}" /opt/venv/bin/python - <<'PY'
import torch
torch.manual_seed(0); x = torch.randn(64, 64, device="cuda")
q, r = torch.linalg.qr(x); assert torch.allclose(q @ r, x, atol=1e-4, rtol=1e-4)
spd = x.T @ x + 64.0 * torch.eye(64, device="cuda")
L = torch.linalg.cholesky(spd); assert torch.allclose(L @ L.T, spd, atol=1e-3, rtol=1e-3)
u, s, vh = torch.linalg.svd(x); assert torch.allclose(u @ torch.diag(s) @ vh, x, atol=1e-4, rtol=1e-4)
print("qr, cholesky, svd allclose OK")
PY

  # shellcheck disable=SC2016
  run_step "Triton FP16 tl.dot" "${rocm_runner[@]}" "${chroot_env[@]}" bash -euc '
    tmp="$(mktemp /tmp/triton_canary_XXXXXX.py)"; trap "rm -f \"$tmp\"" EXIT
    cat > "$tmp" <<'\''PY'\''
import torch, triton, triton.language as tl
@triton.jit
def dot_k(ap, bp, cp, sam, sak, sbk, sbn, scm, scn, B: tl.constexpr):
    m, n, k = tl.arange(0, B), tl.arange(0, B), tl.arange(0, B)
    a, b = tl.load(ap + m[:, None]*sam + k[None, :]*sak), tl.load(bp + k[:, None]*sbk + n[None, :]*sbn)
    tl.store(cp + m[:, None]*scm + n[None, :]*scn, tl.dot(a, b).to(tl.float16))
torch.manual_seed(0)
a, b = torch.randn(32, 32, device="cuda", dtype=torch.float16), torch.randn(32, 32, device="cuda", dtype=torch.float16)
c = torch.empty_like(a)
dot_k[(1,)](a, b, c, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1), B=32)
err = (c.float() - (a.float() @ b.float()).half().float()).abs().max().item()
assert err < 1e-2, f"triton err={err}"; print(f"triton {triton.__version__} tl.dot FP16 max_err={err:.2e}")
PY
    /opt/venv/bin/python "$tmp"'

  run_step "ORT MIGraphXExecutionProvider" "${rocm_runner[@]}" "${chroot_env[@]}" /opt/venv/bin/python - <<'PY'
import json, os, re, tempfile, numpy as np, onnxruntime as ort
def vi(n):
    o = bytearray()
    while n > 0x7F: o.append((n & 0x7F) | 0x80); n >>= 7
    o.append(n); return bytes(o)
fv = lambda k, v: vi((k << 3) | 0) + vi(v)
fb = lambda k, b: (lambda d: vi((k << 3) | 2) + vi(len(d)) + d)(b.encode() if isinstance(b, str) else b)
ti = lambda n, ds: fb(1, n) + fb(2, fb(1, fv(1, 1) + fb(2, b"".join(fb(1, fv(1, d)) for d in ds))))
gr = fb(1, fb(1, "A") + fb(1, "B") + fb(2, "Y") + fb(4, "MatMul")) + fb(2, "g") + fb(11, ti("A", [16, 16])) + fb(11, ti("B", [16, 16])) + fb(12, ti("Y", [16, 16]))
mdl = fv(1, 7) + fb(7, gr) + fb(8, fb(1, "") + fv(2, 13))
with tempfile.TemporaryDirectory() as td:
    so = ort.SessionOptions(); so.enable_profiling = True; so.profile_file_prefix = os.path.join(td, "p")
    sess = ort.InferenceSession(mdl, sess_options=so, providers=["MIGraphXExecutionProvider"])
    a, b = np.random.default_rng(0).standard_normal((2, 16, 16)).astype(np.float32)
    y = sess.run(None, {"A": a, "B": b})[0]
    eps = {e.get("args", {}).get("provider") for e in json.load(open(sess.end_profiling()))}
    err = float(np.max(np.abs(y - (a @ b))))
    assert "MIGraphXExecutionProvider" in eps and err < 1e-4, f"eps={eps} err={err}"
vh = open("/opt/rocm/include/migraphx/version.h").read() if os.path.exists("/opt/rocm/include/migraphx/version.h") else ""
mgx = ".".join(re.findall(r"MIGRAPHX_VERSION_(?:MAJOR|MINOR|PATCH)\s+(\d+)", vh)) or "unknown"
print(f"ort {ort.__version__}, MIGraphX {mgx}, EP verified, max_err={err:.2e}")
PY

  run_step "vLLM import & CLI" "${rocm_runner[@]}" "${chroot_env[@]}" bash -euc 'test -x /opt/venv/bin/vllm && /opt/venv/bin/python -c "import vllm; print(f\"vllm {vllm.__version__} (/opt/venv/bin/vllm present)\")"'

  # Non-breaking inventory of bundled Polaris acceleration stack (custom HIP libs + pre-baked MIOpen FindDB).
  accel_has() {
    local pat m
    for pat in "$@"; do
      while IFS= read -r m; do
        [ -e "$m" ] && return 0
      done < <(compgen -G "$pat" || true)
    done
    return 1
  }
  accel_root=""
  [ "$IN_CONTAINER" -eq 0 ] && accel_root="$ROCM10_ROOT"
  accel_found=(); accel_missing=(); accel_custom_n=0
  if [ "$IN_CONTAINER" -eq 1 ]; then
    accel_sgemm_pats=(/opt/rocr-r800/lib/libgfx803_sgemm_shim.so /opt/rocm/lib/libgfx803_sgemm_shim.so '/opt/rocm/core-*/lib/libgfx803_sgemm_shim.so')
    accel_miopen_pats=(/opt/rocm/share/miopen/db/gfx803_32.HIP.fdb.txt '/opt/rocm/core-*/share/miopen/db/gfx803_32.HIP.fdb.txt')
  else
    accel_sgemm_pats=("$accel_root/opt/rocr-r800/lib/libgfx803_sgemm_shim.so" "$ROCR_R800_LIB/libgfx803_sgemm_shim.so" "$SCRIPT_DIR/sgemm-shim/libgfx803_sgemm_shim.so" "$accel_root/opt/rocm/lib/libgfx803_sgemm_shim.so" "$accel_root/opt/rocm/core-*/lib/libgfx803_sgemm_shim.so")
    accel_miopen_pats=("$accel_root/opt/rocm/share/miopen/db/gfx803_32.HIP.fdb.txt" "$accel_root/opt/rocm/core-*/share/miopen/db/gfx803_32.HIP.fdb.txt" "$SCRIPT_DIR/miopen-db/gfx803_32.HIP.fdb.txt")
  fi
  if accel_has "${accel_sgemm_pats[@]}"; then accel_found+=("libgfx803_sgemm_shim.so"); else accel_missing+=("libgfx803_sgemm_shim.so"); fi
  for accel_lib in libgfx803_flash_attn.so libgfx803_w4a16.so libgfx803_fused_ops.so; do
    if [ "$IN_CONTAINER" -eq 1 ]; then
      accel_lib_pats=("/opt/rocr-r800/lib/$accel_lib" "/opt/rocm/lib/$accel_lib" "/opt/venv/lib/python*/site-packages/gfx803_ops/$accel_lib")
    else
      accel_lib_pats=("$accel_root/opt/rocr-r800/lib/$accel_lib" "$ROCR_R800_LIB/$accel_lib" "$accel_root/opt/rocm/lib/$accel_lib" "$accel_root/opt/venv/lib/python*/site-packages/gfx803_ops/$accel_lib" "$SCRIPT_DIR/../torch/gfx803_ops/$accel_lib")
    fi
    if accel_has "${accel_lib_pats[@]}"; then
      accel_found+=("$accel_lib"); accel_custom_n=$((accel_custom_n + 1))
    else
      accel_missing+=("$accel_lib")
    fi
  done
  if accel_has "${accel_miopen_pats[@]}"; then
    accel_found+=("gfx803_32.HIP.fdb.txt"); accel_custom_n=$((accel_custom_n + 1))
  else
    accel_missing+=("gfx803_32.HIP.fdb.txt")
  fi
  accel_join_csv() {
    local out="" item
    for item in "$@"; do
      out="${out:+$out, }$item"
    done
    printf '%s' "$out"
  }
  accel_found_str="$(accel_join_csv "${accel_found[@]+"${accel_found[@]}"}")"
  accel_missing_str="$(accel_join_csv "${accel_missing[@]+"${accel_missing[@]}"}")"
  if [ "$accel_custom_n" -gt 0 ]; then
    if [ "${#accel_missing[@]}" -eq 0 ]; then
      ok "Polaris acceleration stack: ${#accel_found[@]}/5 present (${accel_found_str})"
    else
      ok "Polaris acceleration stack: ${#accel_found[@]}/5 present (${accel_found_str}; absent: ${accel_missing_str})"
    fi
  else
    warn "Polaris acceleration stack: ${#accel_found[@]}/5 present (${accel_found_str:-none}; missing: ${accel_missing_str}) — upstream rootfs without bundled Polaris accel libs"
  fi

  if [ "$CHECK_R800" -eq 1 ]; then
    r800_dir=""
    if [ "$IN_CONTAINER" -eq 1 ] && [ -e /opt/rocr-r800/lib/libhsa-runtime64.so.1 ]; then
      r800_dir="/opt/rocr-r800/lib"
    elif [ -e "$ROCM10_ROOT/opt/rocr-r800/lib/libhsa-runtime64.so.1" ]; then
      r800_dir="/opt/rocr-r800/lib"
    elif [ -e "$ROCR_R800_LIB/libhsa-runtime64.so.1" ]; then
      r800_dir="$ROCR_R800_LIB"
    fi
    if [ -n "$r800_dir" ]; then
      # shellcheck disable=SC2016
      run_step "r800 addrlib image/texture support" "${rocm_runner[@]}" \
        HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-8.0.3}" \
        ROC_ENABLE_PRE_VEGA="${ROC_ENABLE_PRE_VEGA:-1}" \
        ROCM_PATH=/opt/rocm \
        LD_LIBRARY_PATH="$r800_dir" bash -euc '
        tmp="$(mktemp -d /tmp/r800_probe_XXXXXX)"; trap "rm -rf \"$tmp\"" EXIT
        cat > "$tmp/p.c" <<'\''C'\''
#include <stdio.h>
#include <hip/hip_runtime_api.h>
int main(void) {
  int img = 0, tex2d = 0; hipArray_t arr = NULL;
  hipError_t e1 = hipDeviceGetAttribute(&img, hipDeviceAttributeImageSupport, 0);
  hipError_t e2 = hipDeviceGetAttribute(&tex2d, hipDeviceAttributeMaxTexture2DWidth, 0);
  hipChannelFormatDesc d = hipCreateChannelDesc(32, 0, 0, 0, hipChannelFormatKindFloat);
  hipError_t e3 = hipMallocArray(&arr, &d, 16, 16, hipArrayDefault); if (arr) hipFreeArray(arr);
  printf("imageSupport=%d maxTex2D=%d hipMallocArray=%d\n", img, tex2d, (int)e3);
  return (e1 == hipSuccess && img == 1 && e2 == hipSuccess && tex2d > 0 && e3 == hipSuccess) ? 0 : 1;
}
C
        gcc -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include "$tmp/p.c" -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -o "$tmp/p" && "$tmp/p"'
    else fail "r800 addrlib check: $ROCR_R800_LIB/libhsa-runtime64.so.1 not found (build with rocm/build-rocr10.sh)"; fi
  fi
elif [ "$HOST_ONLY" -eq 1 ]; then
  echo "=== ROCm 10.1 chroot checks skipped (--host-only) ==="
elif [ "$CHECK_R800" -eq 1 ]; then
  if [ ! -d "$ROCM10_ROOT/opt/rocm" ]; then
    fail "ROCm 10.1 rootfs missing at $ROCM10_ROOT (--check-r800 requires the ROCm 10.1 rootfs; pull with rocm/oci_pull.py and build r800 ROCr with rocm/build-rocr10.sh)"
  else
    fail "ROCm 10.1 chroot helper not executable at $CHROOT_CMD (--check-r800 requires rocm/rocm10-chroot; pull rootfs with rocm/oci_pull.py and build r800 ROCr with rocm/build-rocr10.sh)"
  fi
else
  if [ ! -d "$ROCM10_ROOT/opt/rocm" ]; then
    warn "ROCm 10.1 chroot skipped: rootfs not found at $ROCM10_ROOT"
  else
    warn "ROCm 10.1 chroot skipped: helper not executable at $CHROOT_CMD"
  fi
fi

echo "=== Kernel log delta ==="
if klog="$(journalctl -k --since "$RUN_START" --no-pager 2>/dev/null)"; then
  if printf '%s\n' "$klog" | grep -iE 'amdgpu.*(GPU reset|ring .* timeout|VM fault|page fault|error)' >/dev/null; then
    fail "New amdgpu errors in journalctl since $RUN_START"
  else ok "No new amdgpu resets/timeouts/VM faults since $RUN_START"; fi
elif [ "$IN_CONTAINER" -eq 1 ]; then
  printf '[INFO] Kernel log delta skipped inside container (run journalctl -k on host)\n'
elif dmesg >/dev/null 2>&1; then warn "journalctl unavailable; dmesg readable without run-delta filtering"
else warn "Kernel log unreadable (need adm group or root)"; fi
printf '=== Summary: %d passed, %d warnings, %d failed ===\n' "$PASS" "$WARN" "$FAIL"
if [ -n "$JSON_OUT" ]; then
  python3 - "$RESULTS_TMP" "$JSON_OUT" "$RUN_START" "$krel" "$PASS" "$WARN" "$FAIL" "$HOST_ONLY" "$CHECK_R800" <<'PY'
import datetime, json, os, platform, sys
tsv_path, out_path, run_start, kernel, p, w, f, host_only, check_r800 = sys.argv[1:]
checks = []
with open(tsv_path, encoding="utf-8") as fh:
    for line in fh:
        status, _, msg = line.rstrip("\n").partition("\t")
        name, sep, detail = msg.partition(": ")
        checks.append({"status": status, "check": name if sep else msg, "detail": detail if sep else ""})
os_name = ""
if os.path.exists("/etc/os-release"):
    for line in open("/etc/os-release", encoding="utf-8"):
        if line.startswith("PRETTY_NAME="):
            os_name = line.split("=", 1)[1].strip().strip('"')
            break
doc = {
    "schema": "minpeter/rocm-gfx803/verify-v1",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "run_start_local": run_start,
    "host": {"os": os_name, "kernel": kernel, "arch": platform.machine()},
    "flags": {"host_only": bool(int(host_only)), "check_r800": bool(int(check_r800))},
    "summary": {"passed": int(p), "warnings": int(w), "failed": int(f)},
    "checks": checks,
}
payload = json.dumps(doc, indent=2) + "\n"
if out_path == "-":
    sys.stdout.write(payload)
else:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(payload)
PY
fi
[ "$FAIL" -eq 0 ]
