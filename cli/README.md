# `gfx803` — Zero-Dependency Rust CLI

A single ~410 KB stripped Linux x86_64 binary written in pure Rust (`std` only, **zero external crates**) for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590) diagnostics, runtime launch, and live GPU example execution.

## Build & Test

```bash
cargo test --manifest-path cli/Cargo.toml
cargo clippy --manifest-path cli/Cargo.toml --all-targets -- -D warnings
cargo build --manifest-path cli/Cargo.toml --release
# Output: cli/target/release/gfx803 (~409 KB)
```

Or download the prebuilt `gfx803-linux-x86_64` binary directly from [GitHub Releases](https://github.com/minpeter/rocm-gfx803/releases).

## Commands

| Command | Description |
|---|---|
| `gfx803 doctor [--json] [--strict]` | Native Rust hardware & kernel diagnostics: Linux kernel regression check (`6.13–6.14`, `7.0`), `/dev/kfd` & `/dev/dri/renderD*` RW access, KFD topology (`gfx_target_version=80003`, `simd_count`, `io_links/0` PCIe 32/64-bit AtomicOps flags), VRAM usage & mining-VBIOS MCLK (`>1750 MHz`) detection, PCIe ASPM policy, and ROCm 10.1 rootfs + `r800` addrlib detection |
| `gfx803 run [--rootfs PATH] <cmd...>` | Launches any command inside ROCm 10.1 (`rocm/rocm-run` or native in-container) with `gfx803` env, `r800` ROCr, SGEMM shim, and `gfx803_ops` autoload |
| `gfx803 verify [args...]` | Runs the 18-check hardware + ROCm 10.1 + `r800` verification suite (`--check-r800`, `--json <file>`, `--host-only`) |
| `gfx803 pull [--image R] [--tag T] [--dest DIR]` | Pulls the turnkey GHCR OCI rootfs without a Docker daemon (`rocm/oci_pull.py`) |
| `gfx803 examples [--list \| --all \| NAME]` | Lists or runs the 5 live GPU workloads in [`../examples/`](../examples/README.md) |

## Live Output Sample (RX 570 8 GiB / Ubuntu 26.04.1 / Linux 7.0.0-44-generic)

```text
=== gfx803 doctor v0.1.0 (Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic) ===
[PASS] Linux kernel: 7.0.0-44-generic (use PR #13 native h2d-staged-copy or GPU_PINNED_MIN_XFER_SIZE=4096)
[PASS] Device access: /dev/kfd and /dev/dri/renderD128 readable/writable
[PASS] KFD node1 (polaris10): gfx_target_version=80003, simd_count=128, PCIe_AtomicOps=32-bit & 64-bit enabled (flags=1)
[PASS] VRAM MCLK (card0): max 1750 MHz, active 300 MHz (<= 1750 MHz)
[PASS] VRAM (card0): 506 MiB used / 8192 MiB total (7686 MiB free)
[PASS] PCIe ASPM policy: [default]
[PASS] ROCm 10.1 rootfs: /home/minpeter/rocm10/rootfs (r800_addrlib=true)
=== Summary: 7 passed, 0 warnings, 0 failed ===
```
