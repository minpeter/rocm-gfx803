# `gfx803` CLI — Blood Port & Rust Baseline Evaluation

> **Decision (2026-12-25):** **Keep Rust (`cli/src/*.rs`) as the production CLI stack.** Preserve the 100%-parity Blood port (`cli/src/*.blood`, `cli/package.blood`, `cli/scripts/parity.py`, `cli/Makefile`) on the experimental branch `feat/blood-port-rocm-gfx803` as a reproducible benchmark baseline, and re-evaluate once Blood reaches 1.0 stability.

## 1. Experiment Scope & Environment

We ported the entire zero-dependency `gfx803` v0.5.0 CLI (all 12 modules, 14 subcommands, all JSON schemas `cli-doctor-v1` / `cli-top-v1` / `cli-guard-v1` / `cli-perf-v1` / `cli-bench-v2`, Linux `/sys`/`/proc` probing, and unit tests) to **Blood** using pure `std.sys`/`std.os` with zero C/FFI shims, and benchmarked it head-to-head against the Rust release baseline on live AMD Polaris (`gfx803`) hardware.

| Item | Detail |
|---|---|
| Host hardware | AMD Polaris (`gfx803`) Linux 7.0 workstation (`/dev/kfd`, `/dev/dri/card0`, `/dev/dri/renderD128`) |
| Rust toolchain | `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0` (`opt-level = "z"`, `lto = true`, `codegen-units = 1`, `strip = true`, `panic = "abort"`) |
| Blood toolchain | `blood 0.0.22 (#22a8a91f, store vintage #97d9c993)` |
| Parity status | **50 / 50** read-only CLI, offline error, `SIGPIPE`, and sleep-safety checks passed (`cli/scripts/parity.py`), **49 / 49** Blood unit tests (including lossless non-UTF-8 child env pass-through), **0** `blood lint` / `--dead` findings, **39 / 39** Rust unit tests |
| Hardware safety | Zero GPU-mutating commands (`perf high`/`auto`, `tune --quick`/`--exhaustive`, live `bench`/`report`) were executed against live hardware; write paths were verified exclusively via synthetic `MemFs` / `TempDir` unit tests |

## 2. Measured Comparison (Rust Baseline vs Blood)

### 2.1 Binary Size & Dynamic Dependencies

| Build | Stripped Size | Delta vs Rust | Dynamic Libraries (`ldd`) |
|---|---:|---:|---|
| Rust `--release` (`opt-level="z"`, LTO, `panic="abort"`) | `544,512 B` (`531.8 KiB`) | baseline | `libc.so.6`, `libgcc_s.so.1` |
| Blood `--release --opt z --lto full` | `631,408 B` (`616.6 KiB`) | `+16.0%` | **`libc.so.6` only** |
| Blood `--release` (`-O3`) | `887,728 B` (`866.9 KiB`) | `+63.0%` | **`libc.so.6` only** |

### 2.2 Runtime Latency, Peak RSS & Per-Run CPU (Read-Only Subcommands)

Measured via Python `time.perf_counter()` (cold first run + 5 warmups + hot repeated runs), `/usr/bin/time -v` (median Peak RSS across 5 runs), and aggregated `os.times()` child `user + sys` CPU time across 20–100 invocations.

| Command | Cold (Rust / Blood `-Oz` / `-O3`) | Hot Median (Rust / Blood `-Oz` / `-O3`) | Peak RSS (Rust / Blood `-Oz` / `-O3`) | Per-Run CPU `user+sys` (Rust / Blood `-Oz` / `-O3`) |
|---|---:|---:|---:|---:|
| `version` (`N=100`) | `5.35` / `8.24` / **`2.41`** ms | `7.10` / **`4.07`** / `4.39` ms | `2,272` / `2,304` / `2,416` KiB | `3.2` / `1.7` / **`1.1`** ms |
| `help` (`N=100`) | `1.79` / `2.65` / **`1.21`** ms | `5.76` / **`4.16`** / `4.84` ms | `2,300` / **`2,140`** / `2,428` KiB | `2.1` / **`1.9`** / **`1.9`** ms |
| `perf status --json` (`N=60`) | `3.94` / `9.15` / **`1.63`** ms | `5.65` / **`4.48`** / `5.63` ms | `2,260` / `2,312` / `2,440` KiB | `2.8` / `2.6` / **`2.2`** ms |
| `doctor --json` (`N=60`) | `174.2` / **`56.2`** / `78.9` ms | `67.45` / `93.18` / **`64.23`** ms | `2,124` / **`2,120`** / `2,300` KiB | **`6.9`** / `9.7` / `16.7` ms |
| `top --once --json` (`N=20`) | `35.6` / `36.1` / **`17.0`** ms | `42.50` / `44.54` / **`39.91`** ms | `17,492` / `17,504` / `17,504` KiB | `15.0` / `21.0` / **`14.0`** ms |
| `guard --json` (`N=20`) | `397.7` / `401.8` / **`162.3`** ms | `375.80` / **`269.88`** / `314.54` ms | `17,528` / `17,544` / `17,496` KiB | `184.0` / **`167.5`** / `191.5` ms |

*(Note: `top --once --json` and `guard --json` invoke `journalctl -k`, which dominates the ~17.5 MiB combined `/usr/bin/time -v` peak RSS for both binaries.)*

### 2.3 Build Efficiency (Time, Compiler CPU/RAM & Disk Usage)

| Scenario | Wall Time | Compiler CPU (`user + sys`) | Compiler Peak RSS | Disk Usage |
|---|---:|---:|---:|---:|
| Rust clean `--release` (`-Oz`, LTO) | `47.61 s` | **`10.44 s`** (`9.19 u + 1.25 s`) | **`216.8 MiB`** | **`0.6 MiB`** (`cli/target/`, `8.9 MiB` w/ tests) |
| Rust incremental `--release` (1-line edit in `main.rs`) | `101.99 s` | `13.72 s` (`10.63 u + 3.09 s`) | `214.5 MiB` | `0.6 MiB` (`cli/target/`) |
| Blood clean `--release --opt z --lto full` (cold cache) | `92.47 s` | `18.38 s` (`15.76 u + 2.62 s`) | `346.2 MiB` | `96.2 MiB` (`.blood/`) + global `~/.cache/blood` (`439 MiB`) |
| Blood clean `--release --opt z --lto full` (warm cache, fresh `--db`) | `60.39 s` | `17.42 s` (`16.03 u + 1.39 s`) | `350.0 MiB` | `96.2 MiB` (`.blood/`) |
| Blood incremental `--release --opt z --lto full` (1-line edit in `main.blood`) | `49.83 s` | `16.10 s` (`14.56 u + 1.54 s`) | `231.6 MiB` | `137 MiB` (`.blood/` w/ tests) |
| Blood incremental `--release` (`-O3`, 1-line edit in `main.blood`) | **`18.52–19.01 s`** | **`2.31–3.64 s`** | **`197.6–290.6 MiB`** | shared `.blood/` + `~/.cache/blood` |
| Blood incremental `--dev` (1-line edit in `main.blood`) | `27.15 s` | `7.89 s` (`5.26 u + 2.63 s`) | `266.1 MiB` | shared `.blood/` + `~/.cache/blood` |
| Blood incremental `blood check` (1-line edit) | `21.31 s` | `11.87 s` | `932.7 MiB` | shared `.blood/` |

## 3. Why We Keep Rust in Production (For Now)

1. **Runtime delta is below perceptible impact**: Blood edges out Rust by 1–3 ms on micro-subcommands (`version`, `help`, `perf status`) and ~28% on `guard --json` median, while `doctor --json` uses slightly less CPU in Rust. Real end-to-end latency for `top`/`guard`/`info`/`bench`/`report` is dominated by `journalctl` and ROCm Python/Docker rather than CLI overhead.
2. **Project scale does not match Blood's sweet spot**: `gfx803` is a 12-file, zero-external-crate binary. Rust clean builds already use only `10.44 s` CPU, `216.8 MiB` peak RAM, and `<9 MiB` disk. Blood's full-LTO clean build takes ~1.8× more CPU (`18.38 s`), ~1.6× more RAM (`346 MiB`), and >15× more local project store (`96–137 MiB` in `.blood/` plus `439 MiB` in `~/.cache/blood`).
3. **Pre-alpha toolchain & host-compatibility risk**: Blood `0.0.22` explicitly warns of breaking changes before 1.0 and requires `Clang 16+` and Haswell/Zen+ CPUs by default (`BLOOD_CPU=generic` for older hosts). Polaris (`gfx803`) users frequently run older workstations/homelabs where zero-crate Rust builds and reproducible CI/Nix packaging are materially safer.

### Where Blood Shined in This Port

- **Effect/service test isolation**: `provide { std.sys.MemFs }`, `std.sys.Clock.Test`, and `std.sys.Env.Test` enabled pure in-memory `/sys`, `/proc`, timer, and environment tests without touching host state, while linear `std.r#test.TempDir` and `std.os.Fd` statically enforced cleanup on every exit path.
- **Zero-warning static checks**: `blood lint` and `blood lint --dead --entry gfx803.main` immediately caught empty `catch` swallows, unmarked `Copy` structs, swappable string/bool parameter lists, and dead helpers (`0` lint findings).
- **Incremental non-LTO rebuilds & test caching**: `blood build --release` (`-O3`) rebuilt a 1-line edit in `2.31–3.64 s` CPU (vs `13.72 s` for Rust LTO release), and `blood test` skipped unchanged cached tests.
- **Minimal dynamic linkage**: `libc.so.6` only (no `libgcc_s.so.1`).

### Blood `0.0.22` Parity Notes & Cutover Readiness

- **Lossless non-UTF-8 child environment (pure Blood, zero C FFI)**: `build_env_map_with_override` uses `std.sys.Env.vars_bytes()` + `std.sys.EnvMap` + `std.sys.RawCommand` (`std.sys.run_raw_inherit` / `std.sys.run_bytes_batch`) to override `ROCM10_ROOT` while preserving arbitrary raw non-UTF-8 host environment bytes verbatim across `execve`, matching Rust's `Command::env` without any C FFI shim (verified by both `Env.Test` and live POSIX child-process unit tests).
- **Manual `SIGPIPE` management**: Unlike Rust's runtime (which ignores `SIGPIPE` at startup), Blood leaves `SIGPIPE` at `SIG_DFL` by default; `cli/src/main.blood` explicitly calls `std.sys.Process.ignore_sigpipe()` at startup and `spawn_inherit` / `spawn_inherit_raw` set `reset_sigpipe: true` in `SpawnOptions` for inherited children.
- **CI & installer cutover readiness**:
  - `.github/workflows/ci.yml` includes the `blood-cli-parity` job, which installs SHA-256-verified Blood `0.0.22` (`BLOOD_TOOLCHAIN_AUTO=0`, `BLOOD_CPU=generic`), runs `make -C cli test-blood`, builds both release binaries, and executes the 50-case `cli/scripts/parity.py` suite.
  - `.github/workflows/release-assets.yml` keeps production tag releases on Rust (`gfx803-linux-x86_64`) by default, with an opt-in `workflow_dispatch` `include_blood_cli` boolean to build/stage `gfx803-blood-linux-x86_64` for cutover dry-runs.
  - `cli/install.sh` keeps Rust as the default (`--variant rust` -> `gfx803-linux-x86_64`) and supports `--variant blood` / `VARIANT=blood` (`gfx803-blood-linux-x86_64`) for clean cutover testing.

## 4. Re-Evaluation Criteria (Blood 1.0+)

Reconsider promoting Blood to the primary `gfx803` CLI when:
- Blood reaches 1.0 with stable language/stdlib compatibility guarantees and prebuilt Linux CI/Nix packaging.
- Full-LTO `-Oz` stripped binary size reaches parity with or improves on Rust (`<= 530 KiB`) without requiring a >100 MiB per-project store.

## 5. Reproducing Parity & Benchmarks on This Branch

```bash
# Run both Rust (39 tests) and Blood (49 tests + check + lint + dead-code check) suites
make -C cli test-all

# Verify 50/50 read-only CLI, offline error, SIGPIPE, and sleep-safety parity
make -C cli parity

# Run read-only runtime & RSS benchmark comparison
make -C cli bench
```
