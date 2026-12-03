#!/usr/bin/env bash
# Polaris (gfx803) Kernel ISA & Register-Spill Regression Gate (100% CPU-only)
#
# Compiles both shipped custom HIP libraries targeting gfx803 into a temporary
# directory and enforces hard Polaris ISA invariants:
#   1. Zero VGPR spills across every emitted kernel
#   2. Zero SGPR spills across every emitted kernel
#   3. Zero scratch bytes/lane across every emitted kernel
#   4. Zero v_fma_f32 instructions (Polaris gfx803 runs v_fma_f32 at 1/16 rate!)
#   5. Non-zero v_mac_f32 instructions (full-rate 1-cycle Polaris FMA path)
#
# Usage:
#   ./rocm/rocm-run --no-sgemm-shim bash rocm/check-kernel-isa.sh
#   ROCM_PATH=/opt/rocm bash rocm/check-kernel-isa.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HIPCC="${HIPCC:-${ROCM_PATH}/bin/hipcc}"
OBJCOPY="${OBJCOPY:-${ROCM_PATH}/llvm/bin/llvm-objcopy}"
BUNDLER="${BUNDLER:-${ROCM_PATH}/llvm/bin/clang-offload-bundler}"
OBJDUMP="${OBJDUMP:-${ROCM_PATH}/llvm/bin/llvm-objdump}"

for tool in "$HIPCC" "$OBJCOPY" "$BUNDLER" "$OBJDUMP"; do
  if [ ! -x "$tool" ]; then
    echo "ERROR: required ROCm toolchain binary not found or not executable: $tool" >&2
    exit 1
  fi
done

TMPDIR_ISA="$(mktemp -d "${TMPDIR:-/tmp}/gfx803-isa-gate.XXXXXX")"
trap 'rm -rf "$TMPDIR_ISA"' EXIT

BUNDLE_TARGET="hip-amdgcn-amd-amdhsa--gfx803"
OVERALL_STATUS=0
SUMMARY_ROWS=()

audit_hip_target() {
  local label="$1"
  local src_rel="$2"
  local extra_cxx="$3"
  local extra_ld="$4"

  local src="${REPO_ROOT}/${src_rel}"
  if [ ! -f "$src" ]; then
    echo "ERROR: source file not found: $src" >&2
    OVERALL_STATUS=1
    return
  fi

  local out_so="${TMPDIR_ISA}/${label}.so"
  local remark_log="${TMPDIR_ISA}/${label}.remarks.log"
  local fatbin="${TMPDIR_ISA}/${label}.fatbin"
  local hsaco="${TMPDIR_ISA}/${label}.hsaco"
  local disasm="${TMPDIR_ISA}/${label}.s"

  echo "==> Compiling ${src_rel} (--offload-arch=gfx803, kernel-resource-usage)..."
  local -a cxx_flags=(
    -O3 -Wall -Wextra -fPIC -shared
    --offload-arch=gfx803
    -Rpass-analysis=kernel-resource-usage
    "-I${ROCM_PATH}/include"
  )
  if [ -n "$extra_cxx" ]; then
    # shellcheck disable=SC2206
    local -a extra_cxx_arr=($extra_cxx)
    cxx_flags+=("${extra_cxx_arr[@]}")
  fi

  local -a ld_flags=("-L${ROCM_PATH}/lib")
  if [ -n "$extra_ld" ]; then
    # shellcheck disable=SC2206
    local -a extra_ld_arr=($extra_ld)
    ld_flags+=("${extra_ld_arr[@]}")
  fi

  if ! "$HIPCC" "${cxx_flags[@]}" "$src" -o "$out_so" "${ld_flags[@]}" >"$remark_log" 2>&1; then
    cat "$remark_log" >&2
    echo "ERROR [${label}]: hipcc compilation failed" >&2
    OVERALL_STATUS=1
    return
  fi

  # Parse -Rpass-analysis=kernel-resource-usage remarks for every emitted kernel.
  local parse_out
  parse_out="$(awk '
    /Function Name:/ {
      if (in_fn) {
        if (!saw_vgpr_spill || !saw_sgpr_spill || !saw_scratch) {
          incomplete++
        }
      }
      fn = $0
      sub(/^.*Function Name:[[:space:]]*/, "", fn)
      kernels++
      in_fn = 1
      saw_vgpr_spill = 0
      saw_sgpr_spill = 0
      saw_scratch = 0
      next
    }
    in_fn && /TotalSGPRs:/ {
      v = $NF + 0
      if (v > max_sgpr) max_sgpr = v
      next
    }
    in_fn && /[[:space:]]VGPRs:/ {
      v = $NF + 0
      if (v > max_vgpr) max_vgpr = v
      next
    }
    in_fn && /ScratchSize \[bytes\/lane\]:/ {
      v = $NF + 0
      saw_scratch = 1
      if (v > max_scratch) max_scratch = v
      if (v > 0) {
        scratch_fail++
        printf "FAIL_DETAIL %s ScratchSize=%d\n", fn, v
      }
      next
    }
    in_fn && /SGPRs? Spill:/ {
      v = $NF + 0
      saw_sgpr_spill = 1
      if (v > max_sgpr_spill) max_sgpr_spill = v
      if (v > 0) {
        sgpr_spill_fail++
        printf "FAIL_DETAIL %s SGPR_Spill=%d\n", fn, v
      }
      next
    }
    in_fn && /VGPRs? Spill:/ {
      v = $NF + 0
      saw_vgpr_spill = 1
      if (v > max_vgpr_spill) max_vgpr_spill = v
      if (v > 0) {
        vgpr_spill_fail++
        printf "FAIL_DETAIL %s VGPR_Spill=%d\n", fn, v
      }
      next
    }
    END {
      if (in_fn && (!saw_vgpr_spill || !saw_sgpr_spill || !saw_scratch)) {
        incomplete++
      }
      printf "SUMMARY %d %d %d %d %d %d %d %d %d %d\n", \
        kernels+0, max_vgpr+0, max_sgpr+0, \
        max_vgpr_spill+0, max_sgpr_spill+0, max_scratch+0, \
        vgpr_spill_fail+0, sgpr_spill_fail+0, scratch_fail+0, incomplete+0
    }
  ' "$remark_log")"

  local detail_lines
  detail_lines="$(printf '%s\n' "$parse_out" | grep '^FAIL_DETAIL ' || true)"
  if [ -n "$detail_lines" ]; then
    echo "    Offending kernels in ${label}:" >&2
    printf '%s\n' "$detail_lines" | sed 's/^FAIL_DETAIL /      - /' >&2
  fi

  local summary_line
  summary_line="$(printf '%s\n' "$parse_out" | grep '^SUMMARY ')"
  local _tag kernels max_vgpr max_sgpr max_vgpr_spill max_sgpr_spill max_scratch
  local vgpr_fail sgpr_fail scratch_fail incomplete
  read -r _tag kernels max_vgpr max_sgpr max_vgpr_spill max_sgpr_spill max_scratch \
    vgpr_fail sgpr_fail scratch_fail incomplete <<< "$summary_line"

  # Extract .hip_fatbin, unbundle gfx803 HSACO, and disassemble.
  "$OBJCOPY" --dump-section ".hip_fatbin=${fatbin}" "$out_so" /dev/null
  "$BUNDLER" -unbundle -type=o -targets="$BUNDLE_TARGET" -input="$fatbin" -output="$hsaco"
  "$OBJDUMP" -d --mcpu=gfx803 "$hsaco" > "$disasm"

  local fma_count mac_count
  fma_count="$(grep -Ec '(^|[[:space:]])v_fma_f32([[:space:]_]|$)' "$disasm" || true)"
  mac_count="$(grep -Ec '(^|[[:space:]])v_mac_f32([[:space:]_]|$)' "$disasm" || true)"

  local target_status="PASS"
  local -a reasons=()

  if [ "$kernels" -eq 0 ]; then
    target_status="FAIL"
    reasons+=("no kernels parsed from remarks")
  fi
  if [ "$incomplete" -ne 0 ]; then
    target_status="FAIL"
    reasons+=("${incomplete} kernel(s) missing spill/scratch remarks")
  fi
  if [ "$vgpr_fail" -ne 0 ] || [ "$max_vgpr_spill" -ne 0 ]; then
    target_status="FAIL"
    reasons+=("VGPR spill detected (max=${max_vgpr_spill}, count=${vgpr_fail})")
  fi
  if [ "$sgpr_fail" -ne 0 ] || [ "$max_sgpr_spill" -ne 0 ]; then
    target_status="FAIL"
    reasons+=("SGPR spill detected (max=${max_sgpr_spill}, count=${sgpr_fail})")
  fi
  if [ "$scratch_fail" -ne 0 ] || [ "$max_scratch" -ne 0 ]; then
    target_status="FAIL"
    reasons+=("ScratchSize > 0 detected (max=${max_scratch} B/lane, count=${scratch_fail})")
  fi
  if [ "$fma_count" -ne 0 ]; then
    target_status="FAIL"
    reasons+=("v_fma_f32 count=${fma_count} (must be 0 on Polaris gfx803)")
  fi
  if [ "$mac_count" -eq 0 ]; then
    target_status="FAIL"
    reasons+=("v_mac_f32 count=0 (expected > 0)")
  fi

  if [ "$target_status" != "PASS" ]; then
    OVERALL_STATUS=1
    echo "ERROR [${label}]: ${reasons[*]}" >&2
  fi

  SUMMARY_ROWS+=("$(printf '%-24s %7d %8d %8d %10d %10d %11d %9d %9d  %s' \
    "$label" "$kernels" "$max_vgpr" "$max_sgpr" \
    "$max_vgpr_spill" "$max_sgpr_spill" "$max_scratch" \
    "$fma_count" "$mac_count" "$target_status")")
}

audit_hip_target \
  "gfx803_sgemm_shim" \
  "rocm/sgemm-shim/gfx803_sgemm_shim.hip" \
  "" \
  "-lrocblas -ldl"

audit_hip_target \
  "flash_attn_gfx803" \
  "torch/gfx803_ops/csrc/flash_attn_gfx803.hip" \
  "-ffp-contract=off" \
  ""

audit_hip_target \
  "w4a16_gemv_gfx803" \
  "torch/gfx803_ops/csrc/w4a16_gemv_gfx803.hip" \
  "-ffp-contract=off" \
  ""

audit_hip_target \
  "fused_ops_gfx803" \
  "torch/gfx803_ops/csrc/fused_ops_gfx803.hip" \
  "-ffp-contract=off -fno-hip-fp32-correctly-rounded-divide-sqrt" \
  ""

echo ""
echo "Polaris (gfx803) ISA & Register-Spill Regression Gate Summary"
echo "============================================================================================================="
printf '%-24s %7s %8s %8s %10s %10s %11s %9s %9s  %s\n' \
  "Target" "Kernels" "MaxVGPR" "MaxSGPR" "VGPRSpill" "SGPRSpill" "ScratchB/L" "v_fma_f32" "v_mac_f32" "Gate"
echo "-------------------------------------------------------------------------------------------------------------"
for row in "${SUMMARY_ROWS[@]}"; do
  echo "$row"
done
echo "============================================================================================================="

if [ "$OVERALL_STATUS" -ne 0 ]; then
  echo "RESULT: FAILED — Polaris gfx803 ISA / register-spill invariant violated." >&2
  exit 1
fi

echo "RESULT: PASSED — 0 VGPR spills, 0 SGPR spills, 0 scratch, 0 v_fma_f32, full-rate v_mac_f32 verified."
exit 0
