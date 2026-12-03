# `gfx803` — Zero-Dependency Rust CLI

A single ~513 KB stripped Linux x86_64 binary written in pure Rust (`std` only, **zero external crates**) for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590) hardware diagnostics, GPU DPM clock/power profile control, runtime inspection, GPU benchmarking, hardware report generation, and live workload execution.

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

## Zero-Clone Standalone Usage (Automatic Docker Fallback)

Since **`v0.3.0`**, installing `gfx803` via `cli/install.sh` works **without cloning the git repository**. For `run`, `verify`, `info`, `bench`, and `report`, `gfx803` automatically resolves the execution backend in order:

1. **In-container** (`/opt/rocm` and `/opt/venv/bin/python` present) → runs natively.
2. **Explicit Docker image** (`--image <IMAGE>` or `--pytorch215`) → runs via `docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render -v "$PWD:/work" -w /work <image> ...` (adds `-it` only for interactive TTY `gfx803 run`).
3. **Local cloned repo + OCI rootfs** (`rocm/rocm-run` + `opt/venv/bin/python` under `--rootfs`, `$ROCM10_ROOT`, or `~/rocm10/rootfs`) → runs via `rocm/rocm-run` / `rocm/verify-gfx803.sh`.
4. **Automatic Docker fallback** (`docker` in `PATH`) → runs seamlessly against `$GFX803_IMAGE` (default: `ghcr.io/minpeter/rocm-gfx803:latest`).

```sh
# Zero-clone quickstart (uses Docker automatically if no local rootfs/repo is present)
gfx803 doctor
gfx803 info
gfx803 bench
gfx803 report
gfx803 verify --check-r800
gfx803 run python -c "import torch; print(torch.cuda.get_device_name(0))"

# Opt into the PyTorch 2.15 container image with a single flag
gfx803 info --pytorch215
gfx803 bench --pytorch215
gfx803 run --pytorch215 python train.py

# Or specify a custom image via flag or environment variable
gfx803 report --image ghcr.io/minpeter/rocm-gfx803:latest
GFX803_IMAGE=ghcr.io/minpeter/rocm-gfx803:pytorch2.15 gfx803 verify --check-r800
```

## Build & Test

```bash
cargo test --manifest-path cli/Cargo.toml
cargo clippy --manifest-path cli/Cargo.toml --all-targets -- -D warnings
cargo build --manifest-path cli/Cargo.toml --release
# Output: cli/target/release/gfx803 (~513 KB)
```

## Commands (`v0.4.0`)

| Command | Description |
|---|---|
| `gfx803 doctor [--json] [--strict]` | Native Rust hardware & kernel diagnostics: Linux kernel regression check (`6.13–6.14`, `7.0`), `/dev/kfd` & `/dev/dri/renderD*` RW access, KFD topology (`gfx_target_version=80003`, `simd_count`, `io_links/0` PCIe 32/64-bit AtomicOps flags), VRAM usage & mining-VBIOS MCLK (`>1750 MHz`) detection, PCIe ASPM policy, and ROCm 10.1 rootfs + `r800` addrlib detection |
| `gfx803 perf [status \| high \| auto] [--card cardN] [--json]` | Inspects `/sys/class/drm/card*/device/power_dpm_force_performance_level`, active/max `pp_dpm_sclk` & `pp_dpm_mclk` clocks (table or `--json`), and switches DPM performance level between `high` (locked peak clocks for benchmarks) and `auto` (with sudo/udev hints on permission denied) |
| `gfx803 info [--rootfs PATH] [--image IMG \| --pytorch215]` | Compact single-screen summary of host OS/kernel, Polaris GPU + VRAM, and ROCm 10.1 runtime versions (`torch`, `HIP`, `triton`, `onnxruntime`, `vllm`, `gfx803_ops`, and live `r800` addrlib `imageSupport` status) |
| `gfx803 bench [--rootfs PATH] [--image IMG \| --pytorch215] [--json]` | Quick Polaris GPU benchmark inside ROCm 10.1 measuring `2048^3` FP16 HGEMM TFLOPS, `2048^3` FP32 SGEMM TFLOPS, 16 MB H2D/D2H bandwidth (GB/s), and `[2, 4] k=2` `torch.topk` latency (human table or `--json`) |
| `gfx803 report [--rootfs PATH] [--image IMG \| --pytorch215]` | Collects host `doctor` summary, `info` runtime versions, and live `bench` metrics into a copy-pasteable GitHub Markdown Hardware Verification Report with a direct issue submission link |
| `gfx803 run [--rootfs PATH] [--image IMG \| --pytorch215] <cmd...>` | Launches any command inside ROCm 10.1 (native in-container, `rocm/rocm-run`, or zero-clone Docker fallback) with `gfx803` env, `r800` ROCr, SGEMM shim, and `gfx803_ops` autoload |
| `gfx803 verify [--rootfs PATH] [--image IMG \| --pytorch215] [args...]` | Runs the 18-check hardware + ROCm 10.1 + `r800` verification suite (`--check-r800`, `--json <file>`, `--host-only`; invokes `verify-gfx803` inside container in Docker fallback mode) |
| `gfx803 pull [--image R] [--tag T] [--dest DIR]` | Pulls the turnkey GHCR OCI rootfs without a Docker daemon (`rocm/oci_pull.py`) |
| `gfx803 examples [--list \| --all \| NAME]` | Lists or runs the live GPU workloads in [`../examples/`](../examples/README.md) |

## Live Output Samples (RX 570 8 GiB / Ubuntu 26.04.1 / Linux 7.0.0-44-generic)

### `gfx803 doctor`

```text
=== gfx803 doctor v0.3.0 (Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic) ===
[PASS] Linux kernel: 7.0.0-44-generic (use PR #13 native h2d-staged-copy or GPU_PINNED_MIN_XFER_SIZE=4096)
[PASS] Device access: /dev/kfd and /dev/dri/renderD128 readable/writable
[PASS] KFD node1 (polaris10): gfx_target_version=80003, simd_count=128, PCIe_AtomicOps=32-bit & 64-bit enabled (flags=1)
[PASS] VRAM MCLK (card0): max 1750 MHz, active 300 MHz (<= 1750 MHz)
[PASS] VRAM (card0): 471 MiB used / 8192 MiB total (7721 MiB free)
[PASS] PCIe ASPM policy: [default]
[PASS] ROCm 10.1 rootfs: /home/minpeter/rocm10/rootfs (r800_addrlib=true)
=== Summary: 7 passed, 0 warnings, 0 failed ===
```

### `gfx803 perf`

```text
=== gfx803 perf v0.4.0 ===
Card     PCI ID   DPM Level   SCLK (active / max)   MCLK (active / max)   Writable
-----------------------------------------------------------------------------------
card0    0x67df   auto        300 / 1250 MHz        300 / 1750 MHz        no (root)

Tip: run `sudo gfx803 perf high` before benchmarking to lock peak clocks, and `sudo gfx803 perf auto` afterwards.
```

Lock peak clocks before running benchmarks or MIOpen tuning, then restore `auto`:

```sh
sudo gfx803 perf high
gfx803 perf status --json
sudo gfx803 perf auto
```

### `gfx803 info`

```text
=== gfx803 info v0.3.0 ===
Host OS       : Ubuntu 26.04.1 LTS (x86_64)
Kernel        : 7.0.0-44-generic
Polaris GPU   : AMD Radeon RX 570 Series (polaris10, gfx803, 128 SIMDs)
VRAM          : 8192 MiB total (508 MiB used, 7684 MiB free, card0)
Runtime       : /home/minpeter/rocm10/rootfs
PyTorch       : 2.14.0+gitd70fd61
HIP           : 7.16.26385
Triton        : 3.8.0+git675c5987
ONNX Runtime  : 1.29.0+gfx803
vLLM          : 0.29.0+gfx803
gfx803_ops    : 0.1.0 (loaded)
r800 addrlib  : enabled (imageSupport=1)
```

### `gfx803 bench`

```text
=== gfx803 bench v0.3.0 (AMD Radeon RX 570 Series | Linux 7.0.0-44-generic) ===
Runtime: torch 2.14.0+gitd70fd61 | HIP 7.16.26385

Benchmark                 Result              Latency
------------------------------------------------------
FP16 HGEMM (2048^3)       2.89 TFLOPS         5.94 ms
FP32 SGEMM (2048^3)       0.57 TFLOPS        30.16 ms
H2D Copy (16 MB)         10.25 GB/s           1.64 ms
D2H Copy (16 MB)          1.61 GB/s          10.41 ms
torch.topk ([2, 4] k=2)   PASS                67.4 us
```

### `gfx803 report`

```markdown
### AMD Polaris (gfx803) Hardware Verification Report

Generated by `gfx803 report v0.3.0` (host doctor: 7 passed, 0 warnings, 0 failed)

#### Environment & Hardware

| Field | Value |
|---|---|
| OS | Ubuntu 26.04.1 LTS (x86_64) |
| Kernel | `7.0.0-44-generic` |
| GPU | AMD Radeon RX 570 Series (polaris10, gfx803, 128 SIMDs) |
| VRAM | 8192 MiB total (637 MiB used, 7555 MiB free, card0) |
| PCIe AtomicOps | 32-bit & 64-bit enabled (flags=1) |
| MCLK | max 1750 MHz, active 300 MHz (<= 1750 MHz) |
| ASPM | `[default]` |
| Runtime | `/home/minpeter/rocm10/rootfs` |
| PyTorch | `2.14.0+gitd70fd61` |
| HIP | `7.16.26385` |
| `r800 addrlib` | enabled (imageSupport=1) |

#### Live Benchmark

| Benchmark | Result | Latency |
|---|---|---|
| FP16 HGEMM (`2048^3`) | 2.89 TFLOPS | 5.94 ms |
| FP32 SGEMM (`2048^3`) | 0.57 TFLOPS | 30.16 ms |
| H2D Copy (16 MB) | 10.25 GB/s | 1.64 ms |
| D2H Copy (16 MB) | 1.61 GB/s | 10.41 ms |
| `torch.topk` (`[2, 4] k=2`) | PASS | 67.4 us |

Submit at: https://github.com/minpeter/rocm-gfx803/issues/new?template=hardware-report.yml
```
