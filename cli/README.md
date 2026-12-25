# `gfx803` — Zero-Dependency Rust CLI (`v0.5.0`)

A single ~532 KB stripped Linux x86_64 binary written in pure Rust (`std` only, **zero external crates**) for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590) hardware diagnostics, real-time sysfs/hwmon GPU monitoring (`top`), shared-GPU safety preflight (`guard`), GPU DPM clock/power profile control (`perf`), MIOpen FindDB tuning & export (`tune`), runtime inspection (`info`), v2 GPU benchmarking (`bench`), hardware report generation (`report`), and live workload execution (`run` / `verify`).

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

Installing `gfx803` via `cli/install.sh` works **without cloning the git repository**. Host-native commands (`doctor`, `top`, `guard`, `perf`) read Linux sysfs/proc directly with zero ROCm/Docker dependency. For ROCm-hosted commands (`run`, `verify`, `info`, `bench`, `report`), `gfx803` automatically resolves the execution backend in order:

1. **In-container** (`/opt/rocm` and `/opt/venv/bin/python` present) → runs natively.
2. **Explicit Docker image** (`--image <IMAGE>` or `--pytorch215`) → runs via `docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render -v "$PWD:/work" -w /work <image> ...` (adds `-it` only for interactive TTY `gfx803 run`).
3. **Local cloned repo + OCI rootfs** (`rocm/rocm-run` + `opt/venv/bin/python` under `--rootfs`, `$ROCM10_ROOT`, or `~/rocm10/rootfs`) → runs via `rocm/rocm-run` / `rocm/verify-gfx803.sh`.
4. **Automatic Docker fallback** (`docker` in `PATH`) → runs seamlessly against `$GFX803_IMAGE` (default: `ghcr.io/minpeter/rocm-gfx803:latest`).

```sh
# Host-native diagnostics, monitoring, and preflight (zero ROCm/KFD ioctl required)
gfx803 doctor
gfx803 top --once
gfx803 guard --min-free-mib 2048

# Zero-clone ROCm runtime quickstart (uses Docker automatically if no local rootfs/repo is present)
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
cargo fmt --manifest-path cli/Cargo.toml --check
cargo clippy --manifest-path cli/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path cli/Cargo.toml
cargo build --manifest-path cli/Cargo.toml --release
# Output: cli/target/release/gfx803 (~532 KB stripped, zero external crates)
```

> **Experimental Blood Port (Archived on `feat/blood-port-rocm-gfx803`):** A 100%-parity pure-Blood (`blood 0.0.22`) port of all 12 modules (`cli/src/*.blood`, 49 unit tests, 50/50 parity checks, lossless non-UTF-8 child env via `RawCommand`/`EnvMap`, automated CI parity job, and `install.sh --variant blood` cutover preview flag) is preserved on this branch alongside the Rust baseline for benchmarking and future Blood 1.0+ re-evaluation. Production builds and releases remain on Rust. See [`docs/BLOOD_PORT_EVALUATION.md`](../docs/BLOOD_PORT_EVALUATION.md) and `make -C cli parity` / `make -C cli bench`.

## Commands (`v0.5.0`)

| Command | Description |
|---|---|
| `gfx803 doctor [--json] [--strict]` | Native Rust hardware & kernel diagnostics: Linux kernel regression check (`6.13–6.14`, `7.0`), `/dev/kfd` & `/dev/dri/renderD*` RW access, KFD topology (`gfx_target_version=80003`, `simd_count`, `io_links/0` PCIe 32/64-bit AtomicOps flags), VRAM usage & mining-VBIOS MCLK (`>1750 MHz`) detection, PCIe ASPM policy, and ROCm 10.1 rootfs + `r800` addrlib detection |
| `gfx803 top [--once] [--interval-ms N] [--card cardN] [--json]` | **New in v0.5.0.** Zero-dependency real-time Polaris GPU monitor reading `/sys/class/drm/card*/device/*` + `hwmon*` and kernel health — **no `rocm-smi` or `/dev/kfd` ioctl required**. Displays GPU name, PCI ID/slot, VRAM bar/MiB/%, `gpu_busy_percent`, active/max SCLK & MCLK, DPM performance level, temperature (°C), fan RPM, power draw (W), `devcoredump`, and `amdgpu` SMC/BACO fault status. Automatically skips wedged SMC mailbox reads when an active SMC fault is detected. (`--json` schema: `minpeter/rocm-gfx803/cli-top-v1`) |
| `gfx803 guard [--min-free-mib N] [--json]` | **New in v0.5.0.** Shared-GPU safety preflight before launching heavy ROCm/PyTorch jobs. Checks free VRAM vs `--min-free-mib` (default `2048` MiB), competing GPU processes via `/proc` (`qemu-system`, `vllm`, `llama-server`, `ollama`, `blender`, `comfyui`, or open `/dev/kfd` & `/dev/dri/renderD*` fds), `devcoredump` presence, and `amdgpu` SMC/BACO/IB/VM faults. Exits `0` if safe, `2` if warnings/contention/fault detected with actionable fixes (e.g. `GFX803_SDPA_AUTOLOAD=1`). (`--json` schema: `minpeter/rocm-gfx803/cli-guard-v1`) |
| `gfx803 perf [status \| high \| auto] [--card cardN] [--json]` | Inspects `/sys/class/drm/card*/device/power_dpm_force_performance_level`, active/max `pp_dpm_sclk` & `pp_dpm_mclk` clocks (table or `--json`), and switches DPM performance level between `high` (locked peak clocks for benchmarks) and `auto` (with sudo/udev hints on permission denied) |
| `gfx803 tune [--quick \| --exhaustive \| --check \| --export-fdb [OUT]]` | **New in v0.5.0.** Wraps `rocm/tune-miopen-gfx803.sh` (forwarding `--quick`, `--exhaustive`, `--check`, `--rootfs`, `--dtypes`, `--cu`, `--seed-db`) and `rocm/miopen-db/ufdb_to_fdb.py` (with `--export-fdb [OUT]` converting `~/.config/miopen/gfx803_*.ufdb.txt` into system `.fdb.txt` format) |
| `gfx803 info [--rootfs PATH] [--image IMG \| --pytorch215]` | Compact single-screen summary of host OS/kernel, Polaris GPU + VRAM, and ROCm 10.1 runtime versions (`torch`, `HIP`, `triton`, `onnxruntime`, `vllm`, `gfx803_ops`, and live `r800` addrlib `imageSupport` status) |
| `gfx803 bench [--rootfs PATH] [--image IMG \| --pytorch215] [--json]` | **Upgraded to `cli-bench-v2` in v0.5.0.** Polaris GPU benchmark inside ROCm 10.1 measuring `2048^3` FP16 HGEMM, `2048^3` FP32 SGEMM, **`1x4096 -> 4096` FP16 decode GEMV (`ms`, `GB/s`)**, **`256x256x8192` FP16 Split-K GEMM (`TFLOPS`, `ms`)**, **`L=4096` causal FP16 FlashAttention-2 (`ms`, `peak_mib`, `TFLOPS` via `gfx803_ops.install_sdpa(half=True)`)**, 16 MB H2D/D2H PCIe bandwidth, and `[2, 4] k=2` `torch.topk` latency & correctness |
| `gfx803 report [--rootfs PATH] [--image IMG \| --pytorch215]` | Collects host `doctor` summary, `info` runtime versions, and live `bench v2` metrics into a copy-pasteable GitHub Markdown Hardware Verification Report with a direct issue submission link |
| `gfx803 run [--rootfs PATH] [--image IMG \| --pytorch215] <cmd...>` | Launches any command inside ROCm 10.1 (native in-container, `rocm/rocm-run`, or zero-clone Docker fallback) with `gfx803` env, `r800` ROCr, SGEMM shim, and `gfx803_ops` autoload |
| `gfx803 verify [--rootfs PATH] [--image IMG \| --pytorch215] [args...]` | Runs the 18-check hardware + ROCm 10.1 + `r800` verification suite (`--check-r800`, `--json <file>`, `--host-only`; invokes `verify-gfx803` inside container in Docker fallback mode) |
| `gfx803 pull [--image R] [--tag T] [--dest DIR]` | Pulls the turnkey GHCR OCI rootfs without a Docker daemon (`rocm/oci_pull.py`) |
| `gfx803 examples [--list \| --all \| NAME]` | Lists or runs the live GPU workloads in [`../examples/`](../examples/README.md) |

## Examples (`v0.5.0`)

### `gfx803 top`

```sh
# Live 1 Hz ANSI dashboard (TTY redraw; plain snapshots when piped)
gfx803 top

# Single snapshot or 2 Hz JSON stream
gfx803 top --once
gfx803 top --once --json
gfx803 top --interval-ms 500 --json
```

Sample text output:

```text
=== gfx803 top v0.5.0 | amdgpu health: OK ===

[card0] AMD Radeon RX 470/480/570/580/590 (Polaris 10) (polaris10) (PCI 1002:67DF @ 0000:01:00.0)
  VRAM        : [######------------------] 2048 / 8192 MiB (25.0% used, 6144 MiB free)
  GPU Busy    : 68%                      DPM Level : high
  SCLK        : 1250 / 1250 MHz          MCLK      : 1750 / 1750 MHz
  Temp / Fan  : 61.5 C       / 1920 RPM  Power     : 112.4 W
```

### `gfx803 guard`

```sh
# Gate a heavy PyTorch/vLLM job on >= 4 GiB free VRAM and healthy GPU state
gfx803 guard --min-free-mib 4096 && gfx803 run python train.py

# Machine-readable preflight check (exit 0 = safe, exit 2 = warnings/contention/fault)
gfx803 guard --json
```

### `gfx803 tune`

```sh
# Dry-run MIOpen FindDB audit (zero GPU compute)
gfx803 tune --check

# Quick warmup of common ResNet / UNet / SD Conv2d shapes into ~/.config/miopen/
gfx803 tune --quick

# Deep SEARCH_DB_UPDATE pass
gfx803 tune --exhaustive

# Export ~/.config/miopen/gfx803_*.ufdb.txt -> system FindDB .fdb.txt format
gfx803 tune --export-fdb /tmp/gfx803_32.HIP.fdb.txt
```

### `gfx803 bench` (`cli-bench-v2`)

```sh
gfx803 bench
gfx803 bench --json
```

```text
=== gfx803 bench v0.5.0 (AMD Radeon RX 570 Series | Linux 7.0.0-44-generic) ===
Runtime: torch 2.14.0+gitd70fd61 | HIP 7.16.26385

Benchmark                        Result                      Latency
--------------------------------------------------------------------
FP16 HGEMM (2048^3)              4.21 TFLOPS                 4.08 ms
FP32 SGEMM (2048^3)              3.95 TFLOPS                 4.35 ms
FP16 GEMV (1x4096 -> 4096)       183.40 GB/s                0.183 ms
FP16 Split-K (256x256x8192)      3.30 TFLOPS                0.325 ms
FP16 FlashAttn (L=4096 causal)   1.53 TF | 16.0 MiB         11.20 ms
H2D Copy (16 MB)                 10.25 GB/s                  1.64 ms
D2H Copy (16 MB)                 1.61 GB/s                  10.41 ms
torch.topk ([2, 4] k=2)          PASS                        67.4 us
```

### `gfx803 perf`

```sh
sudo gfx803 perf high
gfx803 perf status --json
sudo gfx803 perf auto
```

## Modular Source Layout (`cli/src/`)

- [`main.rs`](src/main.rs) — CLI entrypoint, dispatch, version & help formatting
- [`sysfs.rs`](src/sysfs.rs) — Linux DRM/KFD/hwmon sysfs readers & `amdgpu` kernel fault parser
- [`doctor.rs`](src/doctor.rs) — Native hardware & kernel compatibility checks
- [`top.rs`](src/top.rs) — Real-time Polaris GPU monitor (`cli-top-v1`)
- [`guard.rs`](src/guard.rs) — Shared-GPU preflight safety guard (`cli-guard-v1`)
- [`perf.rs`](src/perf.rs) — GPU DPM performance level & SCLK/MCLK clock control (`cli-perf-v1`)
- [`tune.rs`](src/tune.rs) — MIOpen FindDB tuning & `.ufdb.txt` → `.fdb.txt` export wrapper
- [`bench.rs`](src/bench.rs) — Polaris v2 benchmark harness & renderer (`cli-bench-v2`)
- [`info.rs`](src/info.rs) — Host + ROCm 10.1 runtime version summary
- [`report.rs`](src/report.rs) — Copy-pasteable GitHub Markdown hardware verification report
- [`runtime.rs`](src/runtime.rs) — `run`, `verify`, `pull`, and `examples` orchestration
- [`util.rs`](src/util.rs) — Shared JSON/Markdown escaping, backend resolution, and runtime flag parsing
