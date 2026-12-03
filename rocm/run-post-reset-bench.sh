#!/usr/bin/env bash
# Turnkey post-GPU-reset live verification & benchmark suite for AMD Polaris (gfx803).
# Runs gfx803 guard first to guarantee a healthy SMU/KFD state, then executes:
#   1. Full 19-check hardware & ROCm 10.1 + r800 + 5-item acceleration stack verifier
#   2. Wave64 W4A16 INT4 packed GEMV benchmark (examples/08_w4a16_int4_llm_bench.py)
#   3. Wave64 Split-KV FlashDecoding & D=128 SDPA benchmark (examples/09_flash_decoding_bench.py)
#   4. 1-line HF optimize_model() demo & GPU decode benchmark (examples/10_hf_model_autopatch_demo.py)
#   5. Zero-JIT native HIP fused ops (RMSNorm/LayerNorm/SwiGLU/RoPE) GB/s microbenchmark
#   6. 3DGS native_trainer_v3 selftest (verifying -99.2% v_fma_f32 / 0 HW_REG_MODE build)
#   7. Rust CLI v0.5 `gfx803 bench --json` (schema cli-bench-v2)
#
# Usage:
#   bash rocm/run-post-reset-bench.sh [output_log_path]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

OUT_LOG="${1:-${REPO_ROOT}/post-reset-rx570-bench-$(date +%Y%m%d-%H%M%S).log}"
CLI_BIN="${REPO_ROOT}/cli/target/release/gfx803"

exec > >(tee "$OUT_LOG") 2>&1

echo "=== Polaris (gfx803) Post-Reset Full Live Benchmark Suite ==="
echo "Timestamp: $(date -Iseconds)"
echo "Commit:    $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Log file:  $OUT_LOG"
echo ""

echo "=== [0/7] Preflight GPU Guard ==="
if [ -x "$CLI_BIN" ]; then
  if ! "$CLI_BIN" guard; then
    echo ""
    echo "ABORT: gfx803 guard reported GPU contention or active amdgpu SMC/BACO fault."
    echo "See docs/GPU_RECOVERY_PLAYBOOK.md for safe recovery steps before running GPU benchmarks."
    exit 2
  fi
else
  echo "WARN: $CLI_BIN not built; skipping gfx803 guard (build via: cargo build --manifest-path cli/Cargo.toml --release)"
fi

echo ""
echo "=== [1/7] Full Hardware, ROCm 10.1, r800 & Acceleration Stack Verifier ==="
bash rocm/verify-gfx803.sh --check-r800

echo ""
echo "=== [2/7] Wave64 W4A16 INT4 GEMV Benchmark (08_w4a16_int4_llm_bench.py) ==="
./rocm/rocm-run python3 examples/08_w4a16_int4_llm_bench.py

echo ""
echo "=== [3/7] Wave64 Split-KV FlashDecoding & D=128 SDPA (09_flash_decoding_bench.py) ==="
./rocm/rocm-run python3 examples/09_flash_decoding_bench.py

echo ""
echo "=== [4/7] 1-Line HF optimize_model() Auto-Patch GPU Demo (10_hf_model_autopatch_demo.py) ==="
./rocm/rocm-run python3 examples/10_hf_model_autopatch_demo.py

echo ""
echo "=== [5/7] Zero-JIT Native HIP Fused Ops Bandwidth Microbenchmark ==="
./rocm/rocm-run python3 -c '
import time, torch
import gfx803_ops

def bench(name, fn, bytes_moved, iters=100, warm=15):
    for _ in range(warm):
        out = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    gbps = bytes_moved / dt / 1e9
    print(f"  {name:30s}: {dt*1e3:6.3f} ms | {gbps:6.1f} GB/s")
    return out

x = torch.randn(4096, 2048, device="cuda", dtype=torch.float16)
w = torch.ones(2048, device="cuda", dtype=torch.float16)
b = torch.zeros(2048, device="cuda", dtype=torch.float16)
g = torch.randn(4096, 5504, device="cuda", dtype=torch.float16)
u = torch.randn(4096, 5504, device="cuda", dtype=torch.float16)
rx = torch.randn(1, 32, 1024, 128, device="cuda", dtype=torch.float16)
cos = torch.randn(1024, 64, device="cuda", dtype=torch.float16)
sin = torch.randn(1024, 64, device="cuda", dtype=torch.float16)

print(f"Native fused_ops library: {gfx803_ops._fused_ops.library_path()}")
with torch.no_grad():
    bench("RMSNorm  (4096x2048 fp16)",   lambda: gfx803_ops.fused_rms_norm(x, w),       2 * x.numel() * 2)
    bench("LayerNorm(4096x2048 fp16)",   lambda: gfx803_ops.fused_layer_norm(x, w, b),  2 * x.numel() * 2)
    bench("SwiGLU   (4096x5504 fp16)",   lambda: gfx803_ops.fused_swiglu(g, u),         3 * g.numel() * 2)
    bench("RoPE     (1x32x1024x128)",    lambda: gfx803_ops.fused_rope(rx, cos, sin),   2 * rx.numel() * 2)
'

echo ""
echo "=== [6/7] Native HIP 3DGS v3 Selftest (-99.2% v_fma_f32 build) ==="
if [ -x 3dgs-hip/native_trainer_v3/hip_3dgs_v3 ]; then
  ./3dgs-hip/native_trainer_v3/hip_3dgs_v3 --mode selftest
else
  echo "SKIP: 3dgs-hip/native_trainer_v3/hip_3dgs_v3 not built (build via: make -C 3dgs-hip/native_trainer_v3)"
fi

echo ""
echo "=== [7/7] Rust CLI v0.5 cli-bench-v2 JSON Receipt ==="
if [ -x "$CLI_BIN" ]; then
  "$CLI_BIN" bench --json
fi

echo ""
echo "=== Kernel Fault Check (last 10m) ==="
journalctl -k --since "10 minutes ago" --no-pager | grep -iE "vm_fault|page fault|gpu reset|ring .* timeout|last message was failed" | tail -n 10 || echo "ZERO_AMDGPU_FAULTS"
echo "=== DONE — saved to $OUT_LOG ==="
