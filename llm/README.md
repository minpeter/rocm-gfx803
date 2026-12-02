# GPU-Accelerated LLM Serving on AMD RX 570 8GB (`gfx803`)

Production scripts, systemd user service templates, local source patches, and sizing guides for serving LLMs on an **AMD Radeon RX 570 8GB (Polaris 10 / `gfx803`)** on Ubuntu 26.04.1 LTS (`workstation`, Linux 7.0).

Two complementary GPU-accelerated serving paths are provided:

- **Path A — Mesa RADV Vulkan `llama.cpp` (Recommended for Quantized GGUF)**: Fast native GGUF serving and benchmarking via Mesa RADV Vulkan (`renderD128`), avoiding Polaris's missing HIP `v_dot4` (`dp4a`) ISA and coexisting cleanly with ROCm 10.1 and `macbox`.
- **Path B — ROCm 10.1 Chroot `vLLM` (`v0.29.0+gfx803`)**: Continuous-batching FP16 OpenAI-compatible serving for Hugging Face checkpoints inside `~/rocm10/rootfs` using [`../rocm/rocm10-chroot`](../rocm/rocm10-chroot) and Schaka's Polaris `.hip` kernels.

---

## Directory Layout

```text
llm/
├── README.md                                  # This guide (Vulkan llama.cpp, ROCm 10.1 vLLM, 8 GiB sizing, patches & archive)
├── build-llama-vulkan.sh                      # Builds llama.cpp (-DGGML_VULKAN=ON) & verifies RADV POLARIS10 device enumeration
├── run-llama-vulkan.sh                        # OpenAI-compatible Vulkan llama-server launcher tuned for RX 570 8GB
├── run-vllm.sh                                # ROCm 10.1 chroot vLLM (v0.29.0+gfx803) OpenAI-compatible launcher
├── bench-llm.sh                               # Reproducible llama-bench wrapper (Vulkan RX 570 vs CPU baseline on pp512/tg128)
├── systemd/
│   ├── llama-vulkan.service.template          # User systemd unit template for Vulkan llama-server
│   └── vllm-gfx803.service.template           # User systemd unit template for ROCm 10.1 chroot vLLM
├── patches/                                   # 6 files: REPOS.txt, ik_llama.cpp/llama.cpp/decision-index patches, dg-readout.cpp
└── archive/                                   # Retired Proxmox VM 130 (llm-lab, Ubuntu 24.04) read-only reference archive
    ├── bin/                                   # 66 historical benchmark, queue, download & quantization scripts
    ├── system/                                # 5 files: retired llama-server units, sanitized dotfiles, models-inventory.txt
    └── misc/                                  # 18 files across 4 archived experiments (blender-bench, bw, kb360, maru60-coupon)
```

---

## Path A — Mesa RADV Vulkan `llama.cpp` (Recommended for Quantized GGUF)

### Why Vulkan Beats HIP on Polaris (`gfx803`)

Polaris (GCN 3 / `gfx803`) lacks the hardware `v_dot4` (`dp4a`) and `v_add3_u32` instructions that `llama.cpp`'s quantized HIP/MMQ kernels rely on, forcing multi-instruction `v_mul_i32_i24` software emulation under ROCm HIP. Using **Mesa RADV Vulkan** (`GGML_VULKAN=ON`):

- Avoids Polaris's `v_dot4` HIP/MMQ penalty for 4-bit/8-bit quantized GGUF models.
- Runs directly on `/dev/dri/renderD128` via Mesa RADV without KFD/ROCm runtime overhead or ROCm 7.1 library conflicts.
- Coexists cleanly alongside ROCm 10.1 chroot workloads (such as [`../asr/README.md`](../asr/README.md)) and Mesa-based [`../macbox/README.md`](../macbox/README.md) virtualized GPU services.

### 1. Build `llama.cpp` with Vulkan (`build-llama-vulkan.sh`)

[`build-llama-vulkan.sh`](build-llama-vulkan.sh) checks required build prerequisites (`cmake`, `g++`/`c++`, `glslc`, `libvulkan-dev`, `spirv-headers`; `ninja-build` is optional and recommended, falling back to Make if absent), shallow-clones `ggml-org/llama.cpp` into `$HOME/src/llama.cpp` if absent, compiles `llama-server`, `llama-cli`, and `llama-bench` with `-DGGML_VULKAN=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release`, and runs a zero-VRAM `--list-devices` verification.

```bash
# Install prerequisites on Ubuntu 24.04 / 26.04 (if not already present)
sudo apt update && sudo apt install -y cmake build-essential glslc libvulkan-dev spirv-headers ninja-build

# Build into $HOME/src/llama.cpp/build-vulkan (override via LLAMA_DIR / BUILD_DIR / JOBS / INSTALL_BIN_DIR)
bash llm/build-llama-vulkan.sh
```

#### Live-Verified RX 570 Device Detection (`workstation`, Ubuntu 26.04.1 LTS)

Captured from `build-llama-vulkan.sh` and `vulkaninfo --summary` on the RX 570 8GB:

```text
# llama-server --list-devices
Vulkan0: AMD Radeon RX 570 Series (RADV POLARIS10) (8192 MiB, 2859 MiB free)

# vulkaninfo --summary (excerpt)
GPU0: AMD Radeon RX 570 Series (RADV POLARIS10)
driverName = radv
driverInfo = Mesa 26.0.8-1ubuntu0.3
apiVersion = 1.4.335
```

> The `2859 MiB free` figure above reflects live verification while an active ASR evaluation sweep simultaneously held ~5.3 GiB on the same card — confirming zero-disturbance coexistence.

### 2. Launch OpenAI-Compatible Server (`run-llama-vulkan.sh`)

[`run-llama-vulkan.sh`](run-llama-vulkan.sh) starts `llama-server` on the RX 570 with defaults tuned for 8 GiB VRAM (`HOST=127.0.0.1`, `PORT=8080`, `NGL=99`, `CTX_SIZE=8192`, `THREADS=8`, `FLASH_ATTN=on`, `GGML_VK_VISIBLE_DEVICES=0`, `--jinja`):

```bash
# Basic launch (auto-detects $HOME/src/llama.cpp/build-vulkan/bin/llama-server or PATH)
bash llm/run-llama-vulkan.sh /path/to/model.gguf

# Override defaults or forward extra llama-server flags
PORT=8081 CTX_SIZE=16384 ALIAS=local-llm bash llm/run-llama-vulkan.sh /path/to/model.gguf --cache-type-k q8_0 --cache-type-v q8_0
```

Quick OpenAI API check (matching the `PORT=8081` / `ALIAS=local-llm` launch above):

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-llm","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

### 3. Benchmark Vulkan GPU vs. CPU (`bench-llm.sh`)

[`bench-llm.sh`](bench-llm.sh) runs reproducible `llama-bench` sweeps on `pp512` / `tg128` (`REPS=3`, `THREADS=8`, Markdown output), comparing Vulkan RX 570 (`-ngl 99 -fa 1`) against the CPU baseline (`-ngl 0 -fa 1`):

```bash
# Vulkan RX 570 vs CPU baseline
bash llm/bench-llm.sh /path/to/model.gguf

# GPU-only sweep (skips CPU baseline)
bash llm/bench-llm.sh --gpu-only /path/to/model.gguf
```

### 4. Systemd User Service (`llama-vulkan.service.template`)

Install [`systemd/llama-vulkan.service.template`](systemd/llama-vulkan.service.template) as a user unit (requires `render` and `video` group membership):

```bash
mkdir -p ~/.config/systemd/user
cp llm/systemd/llama-vulkan.service.template ~/.config/systemd/user/llama-vulkan.service
# Edit ExecStart and MODEL in ~/.config/systemd/user/llama-vulkan.service
systemctl --user daemon-reload
systemctl --user enable --now llama-vulkan.service
```

---

## Path B — ROCm 10.1 Chroot `vLLM` (`v0.29.0+gfx803`)

For FP16 Hugging Face checkpoints and continuous-batching serving, [`../rocm/README.md`](../rocm/README.md) provides a Docker-free ROCm 10.1 rootfs (`~/rocm10/rootfs`, pulled from `Schaka/rocm-gfx803`) with `/opt/venv/bin/vllm` preinstalled, backed by Schaka's Polaris `.hip` kernels and `libgfx803_sgemm_shim.so`.

### Live-Verified Chroot `vLLM` Runtime

```bash
rocm/rocm10-chroot env \
  PYTHONPATH=/opt/rocm/share/amd_smi \
  ROC_ENABLE_PRE_VEGA=1 \
  HSA_OVERRIDE_GFX_VERSION=8.0.3 \
  /opt/venv/bin/vllm --version
# 0.29.0+gfx803
```

### 1. Launch `vLLM` (`run-vllm.sh`)

[`run-vllm.sh`](run-vllm.sh) invokes `/opt/venv/bin/vllm serve` inside [`../rocm/rocm10-chroot`](../rocm/rocm10-chroot) with all required Polaris workarounds preconfigured:

- `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so`: loads the `gfx803` SGEMM shim inside `/opt/rocm/lib` (override via `CHROOT_LD_PRELOAD`; ambient host `LD_PRELOAD` is not inherited into the chroot).
- `GPU_PINNED_MIN_XFER_SIZE=4096`: mitigates Linux 7.0 KFD H2D hangs on the `8fdcf7b1` rootfs (see [`../rocm/README.md`](../rocm/README.md#4-linux-70-kfd-h2d-hang-mitigation-and-rootfs-upgrade-path)).
- `PYTHONPATH=/opt/rocm/share/amd_smi`: exposes `amdsmi` inside `rocm10-chroot`'s clean `env -i` environment so vLLM detects the ROCm platform.
- `VLLM_USE_TRITON_FLASH_ATTN=0`, `HSA_OVERRIDE_GFX_VERSION=8.0.3`, `ROC_ENABLE_PRE_VEGA=1`, `TORCH_BLAS_PREFER_HIPBLASLT=0`.
- RX 570 8GB defaults: `HOST=127.0.0.1`, `PORT=8000`, `DTYPE=float16`, `GPU_MEM_UTIL=0.85`, `MAX_MODEL_LEN=4096`, `ENFORCE_EAGER=1` (`--enforce-eager`). Optional `HF_HOME`, `HF_HUB_CACHE`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HIP_VISIBLE_DEVICES`, and `ROCR_VISIBLE_DEVICES` are forwarded when set.

```bash
# Serve a Hugging Face model ID or local checkpoint path visible under $HOME
bash llm/run-vllm.sh Qwen/Qwen2.5-3B-Instruct

# Coexistence mode (lower VRAM ceiling and context length)
GPU_MEM_UTIL=0.30 MAX_MODEL_LEN=2048 bash llm/run-vllm.sh Qwen/Qwen2.5-0.5B-Instruct
```

### 2. OpenAI API Test

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-3B-Instruct","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

### 3. Systemd User Service (`vllm-gfx803.service.template`)

Install [`systemd/vllm-gfx803.service.template`](systemd/vllm-gfx803.service.template) as a user unit:

```bash
mkdir -p ~/.config/systemd/user
cp llm/systemd/vllm-gfx803.service.template ~/.config/systemd/user/vllm-gfx803.service
# Edit ExecStart and MODEL in ~/.config/systemd/user/vllm-gfx803.service
systemctl --user daemon-reload
systemctl --user enable --now vllm-gfx803.service
```

> **Notes**:
> - `rocm/rocm10-chroot` uses `sudo` (`cp`, `tee`, and `unshare --mount ... chroot ...`), so non-interactive systemd startup requires passwordless `sudo` for those commands (or running as a root system unit).
> - For gated Hugging Face checkpoints, store `HF_TOKEN=...` in a `chmod 600 ~/.config/vllm.env` file and uncomment `EnvironmentFile=-%h/.config/vllm.env` in the unit rather than embedding tokens directly.

---

## 8 GiB VRAM Model Sizing & Hybrid MoE Guide

The RX 570 provides **8,192 MiB** of GDDR5 VRAM. Match your model class and backend to the available VRAM budget:

| Scenario | VRAM Budget | Recommended Backend & Models | Practical Settings |
|---|---|---|---|
| **Coexistence** (alongside ASR / `macbox` / Blender) | **~1.5 – 2.5 GiB** | **Vulkan `llama.cpp`**: 0.5B–3B dense (`Q4_K_M` / `Q8_0` GGUF)<br>**vLLM FP16**: 0.5B–1.5B | `CTX_SIZE=4096` (`llama.cpp`), or `GPU_MEM_UTIL=0.25–0.30` / `MAX_MODEL_LEN=2048` (`vLLM`) |
| **Dedicated RX 570** (other GPU services paused) | **~5.0 – 7.0 GiB** | **Vulkan `llama.cpp`**: 7B–9B dense (`Q4_K_M` / `UD-Q4_K_XL` GGUF)<br>**vLLM FP16**: ~3B dense | Full GPU offload `-ngl 99 -fa on`, `CTX_SIZE=8192–16384` (see retired `Qwen3-8B` config in [`archive/system/llama-server-8b.service`](archive/system/llama-server-8b.service)) |
| **Large Sparse MoE** (26B–35B total, A3B/A4B active) | **System RAM + optional partial GPU offload** | **CPU / Hybrid `ik_llama.cpp`**: `Q4_0` repack (`-rtr`) + fused MoE | 12+ CPU threads, `-rtr -rea off -fa on`, `GGML_VK_VISIBLE_DEVICES=99` for pure CPU or selective layer offload (see [`patches/ik_llama.cpp.patch`](patches/ik_llama.cpp.patch) and [`archive/system/llama-server.service`](archive/system/llama-server.service)) |

> Check real-time VRAM availability before loading larger models:
> ```bash
> cat /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_vram_total
> ```

---

## Local Source Patches (`patches/`)

[`patches/`](patches/) preserves 6 local diffs, helpers, and pinned upstream commit SHAs extracted from our `llama.cpp` / `ik_llama.cpp` / `decision-index` checkouts (upstream remotes and commits are recorded in [`patches/REPOS.txt`](patches/REPOS.txt)):

| File | Target Upstream & Pinned Commit | Purpose |
|---|---|---|
| [`patches/REPOS.txt`](patches/REPOS.txt) | `ik_llama.cpp`, `ggml-org/llama.cpp`, `danielhanchen/llama.cpp`, `Xunzhuo/llama.cpp`, `decision-index`, `S1MB`, `umr` | Pinned upstream remote URLs and base commit SHAs for all local patches and reference repos. |
| [`patches/ik_llama.cpp.patch`](patches/ik_llama.cpp.patch) | `ikawrakow/ik_llama.cpp` (`d4fbf59`) | Local patch for `ik_llama.cpp` CPU/hybrid MoE (`-rtr` Q4_0x8 repack + fused MoE). |
| [`patches/llama.cpp-dg.patch`](patches/llama.cpp-dg.patch) | `danielhanchen/llama.cpp` (`6a7388a`) | Local diff against `llama.cpp-dg`. |
| [`patches/dg-readout.cpp`](patches/dg-readout.cpp) | `danielhanchen/llama.cpp` (`6a7388a`) | Companion readout helper for `llama.cpp-dg`. |
| [`patches/llama.cpp-decision2-c9f597487.patch`](patches/llama.cpp-decision2-c9f597487.patch) | `Xunzhuo/llama.cpp` (`c9f597487`) | Local patch on `decision2` candidate-head GGUF inference branch. |
| [`patches/decision-index.patch`](patches/decision-index.patch) | `apolinario/decision-index` (`f5a6e4f`) | Local patch for `decision-index` evaluation runner. |

---

## Retired VM 130 `llm-lab` Archive (`archive/`)

[`archive/`](archive/) is the read-only historical archive of former Proxmox VE **VM 130 (`llm-lab`, Ubuntu 24.04)** captured before migrating RX 570 passthrough to `workstation` (VM 1053, Ubuntu 26.04.1 LTS). Files here target the retired VM 130 layout and are kept strictly for reference and reproducibility:

| Directory | Contents | Description |
|---|---|---|
| [`archive/bin/`](archive/bin/) | 66 shell & Python scripts | Historical LLM serving/benchmark harnesses (`llama-server-cpu`, `ik-cpu.sh`, `llm-bench.sh`, `agent-bench.sh`, `spec-bench.sh`, `clef-*`, `hybrid-diag.sh`), `decision-index`/`S1MB` queue runners (`di-*`, `s1-*`, `dm-*`, `sieve-chain.sh`), and model download/quantization helpers (`dl*.sh`, `convert-big.sh`, `requant-exps.sh`, `gguf-meta.py`). |
| [`archive/system/`](archive/system/) | 5 files | Retired systemd units ([`llama-server.service`](archive/system/llama-server.service) for `ik_llama.cpp` CPU 12T `-rtr` `Qwen3.6-35B-A3B` and [`llama-server-8b.service`](archive/system/llama-server-8b.service) for Vulkan RX 570 `-ngl 99` `Qwen3-8B`), sanitized shell dotfiles (`dot-bashrc`, `dot-profile`), and [`models-inventory.txt`](archive/system/models-inventory.txt) (526 GiB GGUF/HF model inventory snapshot). |
| [`archive/misc/`](archive/misc/) | 18 files (4 folders) | Standalone archived experiments preserved as-is: `blender-bench/` (Blender Open Data queue runner & logs), `bw/` (OpenMP STREAM host memory bandwidth microbenchmark `stream.c`), `kb360/` (multi-view keyboard capture/segmentation/matting scripts), and `maru60-coupon/` (Cycles HIP coupon render script & receipt). |
