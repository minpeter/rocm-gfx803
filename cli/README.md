# `gfx803` — Zero-Dependency Rust CLI

A single ~473 KB stripped Linux x86_64 binary written in pure Rust (`std` only, **zero external crates**) for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590) hardware diagnostics, runtime inspection, GPU benchmarking, and live workload execution.

## Quick Install

Install the latest prebuilt `gfx803-linux-x86_64` binary (with automatic SHA-256 verification against `SHA256SUMS.txt`):

```sh
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh
```

Optional flags and environment variables:

```sh
# Custom install directory or pinned release tag
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh \
  | sh -s -- --prefix /usr/local/bin --version v2026.12.2

# Or via environment variables (defaults: PREFIX=$HOME/.local/bin, VERSION=latest)
PREFIX="$HOME/.local/bin" VERSION="latest" sh cli/install.sh
```

Or download `gfx803-linux-x86_64` directly from [GitHub Releases](https://github.com/minpeter/rocm-gfx803/releases).

## Build & Test

```bash
cargo test --manifest-path cli/Cargo.toml
cargo clippy --manifest-path cli/Cargo.toml --all-targets -- -D warnings
cargo build --manifest-path cli/Cargo.toml --release
# Output: cli/target/release/gfx803 (~473 KB)
```

## Commands (`v0.2.0`)

| Command | Description |
|---|---|
| `gfx803 doctor [--json] [--strict]` | Native Rust hardware & kernel diagnostics: Linux kernel regression check (`6.13–6.14`, `7.0`), `/dev/kfd` & `/dev/dri/renderD*` RW access, KFD topology (`gfx_target_version=80003`, `simd_count`, `io_links/0` PCIe 32/64-bit AtomicOps flags), VRAM usage & mining-VBIOS MCLK (`>1750 MHz`) detection, PCIe ASPM policy, and ROCm 10.1 rootfs + `r800` addrlib detection |
| `gfx803 info [--rootfs PATH]` | Compact single-screen summary of host OS/kernel, Polaris GPU + VRAM, and ROCm 10.1 runtime versions (`torch`, `HIP`, `triton`, `onnxruntime`, `vllm`, `gfx803_ops`, and live `r800` addrlib `imageSupport` status) |
| `gfx803 bench [--rootfs PATH] [--json]` | Quick Polaris GPU benchmark inside ROCm 10.1 measuring `2048^3` FP16 HGEMM TFLOPS, `2048^3` FP32 SGEMM TFLOPS, 16 MB H2D/D2H bandwidth (GB/s), and `[2, 4] k=2` `torch.topk` latency (human table or `--json`) |
| `gfx803 run [--rootfs PATH] <cmd...>` | Launches any command inside ROCm 10.1 (`rocm/rocm-run` or native in-container) with `gfx803` env, `r800` ROCr, SGEMM shim, and `gfx803_ops` autoload |
| `gfx803 verify [args...]` | Runs the 18-check hardware + ROCm 10.1 + `r800` verification suite (`--check-r800`, `--json <file>`, `--host-only`) |
| `gfx803 pull [--image R] [--tag T] [--dest DIR]` | Pulls the turnkey GHCR OCI rootfs without a Docker daemon (`rocm/oci_pull.py`) |
| `gfx803 examples [--list \| --all \| NAME]` | Lists or runs the live GPU workloads in [`../examples/`](../examples/README.md) |

## Live Output Samples (RX 570 8 GiB / Ubuntu 26.04.1 / Linux 7.0.0-44-generic)

### `gfx803 doctor`

```text
=== gfx803 doctor v0.2.0 (Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic) ===
[PASS] Linux kernel: 7.0.0-44-generic (use PR #13 native h2d-staged-copy or GPU_PINNED_MIN_XFER_SIZE=4096)
[PASS] Device access: /dev/kfd and /dev/dri/renderD128 readable/writable
[PASS] KFD node1 (polaris10): gfx_target_version=80003, simd_count=128, PCIe_AtomicOps=32-bit & 64-bit enabled (flags=1)
[PASS] VRAM MCLK (card0): max 1750 MHz, active 300 MHz (<= 1750 MHz)
[PASS] VRAM (card0): 506 MiB used / 8192 MiB total (7686 MiB free)
[PASS] PCIe ASPM policy: [default]
[PASS] ROCm 10.1 rootfs: /home/minpeter/rocm10/rootfs (r800_addrlib=true)
=== Summary: 7 passed, 0 warnings, 0 failed ===
```

### `gfx803 info`

```text
=== gfx803 info v0.2.0 ===
Host OS       : Ubuntu 26.04.1 LTS (x86_64)
Kernel        : 7.0.0-44-generic
Polaris GPU   : AMD Radeon RX 570 Series (polaris10, gfx803, 128 SIMDs)
VRAM          : 8192 MiB total (508 MiB used, 7684 MiB free, card0)
Runtime       : /home/minpeter/rocm10/rootfs-pr13
PyTorch       : 2.14.0+gitd70fd61
HIP           : 7.16.26385
Triton        : 3.8.0+git675c5987
ONNX Runtime  : 1.29.0+gfx803
vLLM          : 0.29.0+gfx803
gfx803_ops    : 0.1.0 (loaded)
r800 addrlib  : enabled (imageSupport=1, /opt/rocr-r800/lib)
```

### `gfx803 bench`

```text
=== gfx803 bench v0.2.0 (AMD Radeon RX 570 Series | Linux 7.0.0-44-generic) ===
Runtime: torch 2.14.0+gitd70fd61 | HIP 7.16.26385

Benchmark                 Result              Latency
------------------------------------------------------
FP16 HGEMM (2048^3)       2.90 TFLOPS         5.93 ms
FP32 SGEMM (2048^3)       0.57 TFLOPS        30.17 ms
H2D Copy (16 MB)          8.30 GB/s           2.02 ms
D2H Copy (16 MB)          1.68 GB/s           9.99 ms
torch.topk ([2, 4] k=2)   PASS                64.4 us
```
