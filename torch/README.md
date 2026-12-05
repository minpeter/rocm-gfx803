# PyTorch 2.14 on gfx803 (ROCm 10.1 Chroot & 3D Inference)

Run PyTorch models on AMD Polaris (`gfx803`: RX 470/480/570/580/590). Official ROCm/PyTorch wheels dropped `gfx803` support. Built on top of a community `gfx803` ROCm 10.1 + PyTorch 2.14 rootfs, this module replaces CUDA-only paths to run and benchmark image-to-3D models — centered on the primary `Idol` vs. `TripoSR` comparison documented below, and extended with ports, patches, and bakeoff runners for `Hunyuan3D-2.1`, `TripoSG`, `InstantMesh`, `SF3D`, and `SPAR3D` under [`patches/`](patches/), [`scripts/`](scripts/), and [`bakeoff/`](bakeoff/).

> [!NOTE]
> **Module Status & Context**: **Active** module usable on a Linux host with an AMD Polaris (`gfx803`) GPU via `scripts/rocm-chroot 10` (which wraps `../rocm/rocm10-chroot` and restores the `gfx803` environment and rocBLAS SGEMM shim). Tested on Ubuntu 26.04.1 LTS (and earlier on Ubuntu 24.04) with RX 570 8GB PCIe passthrough. Shared ROCm setup, chroot, and OCI pull utilities live in [`../rocm/`](../rocm/README.md) (`../rocm/rocm10-chroot`, `../rocm/oci_pull.py`).

Target machine: Linux host (Ubuntu 24.04 / 26.04 LTS) with RX 570 8GB GPU passthrough. For GPU passthrough, KFD, and host ROCm runtime setup, follow [`../rocm/README.md`](../rocm/README.md) and steps 1–2 of [`../blender/README.md`](../blender/README.md).

## Progress

| Step | Status | Details |
|---|---|---|
| 1. PyTorch for `gfx803` | Done | Default turnkey runtime uses the ROCm 10.1 + PyTorch 2.14 (`PYTORCH_ROCM_ARCH=gfx803`) rootfs (`get_arch_list()`=`['gfx803']`, `fp16` `2.2 TFLOPS`, `fp32` `1.3 TFLOPS`). In addition, a **complete live-verified `PyTorch 2.15.0+gfx803` + `torchvision 0.29.2+gfx803` + `torchaudio 2.11.1+gfx803` wheel trio** is built cleanly via [`scripts/build-pytorch-2.15.sh`](scripts/build-pytorch-2.15.sh) + [`scripts/build-vision-audio-2.15.sh`](scripts/build-vision-audio-2.15.sh) + 3 patches in [`patches/pytorch-2.15/`](patches/pytorch-2.15/) (Wave64 `C10_WARP_SIZE=64`, rocBLAS `torch._int_mm`, native C++ `TensorTopK` sort fallback, OpenBLAS+LAPACK; published on GitHub Releases and verified on RX 570 with `GFX803_OPS_AUTOLOAD=0` and zero AMDGPU VM faults). |
| 2. Missing / faulty GPU ops | Done | `gfx803_ops` implements `torchvision::deform_conv2d` via `grid_sample` + `im2col` matmul (max rel err `8e-7`), routes `F.scaled_dot_product_attention` through our native Polaris Wave64 HIP FlashAttention-2 kernel (`libgfx803_flash_attn.so`, `install_sdpa()` / `GFX803_SDPA_AUTOLOAD=1`, with query-block `chunked_sdpa` fallback), exports Polaris Wave64 Triton fused ops (`fused_rms_norm`, `fused_swiglu`, `fused_rope`), and registers a GPU `torch.sort`-backed `aten::topk` / `aten::topk.values` CUDA dispatch override on ROCm builds to avoid the unpatched ROCm 10.1 / PyTorch 2.14 page-0 VM fault (`hipErrorIllegalAddress`, `Schaka/rocm-gfx803` PR #8) on small inputs like `[2, 4], k=2` while preserving `bool`/non-contiguous/`out=` and `AutogradCUDA` backward parity (`tests/test_ops.py`). |
| 3. Idol port | Done | See "Idol" below. |
| 4. TripoSR port | Done | See "TripoSR" below. |
| 5. Bakeoff comparison | Done | See "Comparison Results" below. |

`SAM 3D Objects` requires 32GB VRAM and was not attempted on an 8GB card. For the initial `Idol` vs. `TripoSR` comparison, Hugging Face weights for Stable Fast 3D (`SF3D`) were gated (login + license acceptance), so `TripoSR` (MIT, ungated) was chosen first as the direct-mesh baseline. Additional ports, patches, and bakeoff runners for `Hunyuan3D-2.1`, `TripoSG`, `InstantMesh`, `SF3D`, and `SPAR3D` are also included under [`patches/`](patches/), [`scripts/`](scripts/), and [`bakeoff/`](bakeoff/).

## Usage (ROCm 10.1 Chroot)

```sh
python3 ../rocm/oci_pull.py schaka/rocm-migraphx-ort-torch-builder latest-gfx803 ~/rocm10/rootfs   # rootfs (one-time)
scripts/fetch-third-party.sh                                                   # idol-sdk, TripoSR + patches/
scripts/rocm-chroot 10 bash scripts/setup-env.sh                               # .venv (links rootfs torch via .pth)
R="scripts/rocm-chroot 10 env PYTHONPATH=$PWD:$PWD/third_party/idol-sdk:$PWD/third_party/TripoSR ${HF_TOKEN:+HF_TOKEN=$HF_TOKEN}"
$R .venv/bin/python scripts/fetch-weights.py                                   # requires HF_TOKEN for gated Idol encoders
$R .venv/bin/python tests/test_ops.py
$R .venv/bin/python scripts/run_idol.py segment work/out photo.jpg             # work/out/photo/input.png (RGBA)
$R .venv/bin/python scripts/run_idol.py splat facebook/dinov3-vith16plus-pretrain-lvd1689m work/out photo
$R .venv/bin/python scripts/splat2mesh.py work/out/photo/splat.ply work/out/photo
$R .venv/bin/python scripts/run_triposr.py work/out photo
```

`../rocm/rocm10-chroot` clears the environment with `env -i`; `scripts/rocm-chroot 10` wraps it to restore `HSA_OVERRIDE_GFX_VERSION=8.0.3`, `ROC_ENABLE_PRE_VEGA=1`, `TORCH_BLAS_PREFER_HIPBLASLT=0`, `ROCM_PATH=/opt/rocm`, and `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so` automatically. Pass additional variables (such as `PYTHONPATH` or `HF_TOKEN`) via `env X=Y`. Requires `sudo`.

## Environment (`scripts/setup-env.sh`)

- The rootfs `/opt/venv` (PyTorch 2.14 `gfx803`) is itself a venv, so `--system-site-packages` does not expose it. The setup script creates `.venv` and drops a `.pth` file pointing to `/opt/venv/lib/python3.12/site-packages`.
- The rootfs `pip-constraints.txt` pins `torch`/`torchvision`/`numpy` so pip never replaces them with official wheels (which lack `gfx803`). `tensordict` demands an exact release `torch` version that does not match the git build, so it is installed with `--no-deps`.

## `gfx803_ops` — Native FlashAttention-2, `GFX803_SDPA_AUTOLOAD=1`, & Fused Wave64 Ops

`gfx803_ops` ([`gfx803_ops/__init__.py`](gfx803_ops/__init__.py)) provides drop-in Polaris (`gfx803`) kernels and workarounds with zero `libtorch` C++ ABI coupling:

- **Native HIP Wave64 FlashAttention-2 & Split-KV FlashDecoding (`gfx803_ops._flash_attn`, `install_sdpa()`)**:
  - Loads `libgfx803_flash_attn.so` (34 zero-spill kernels) via `ctypes` and dispatches directly on the active HIP stream for CUDA `fp16`/`fp32` inference tensors (`D <= 128`, `dropout_p == 0`, supporting causal masking, GQA, broadcastable `bool`/`fp16`/`fp32` `attn_mask`, and non-contiguous transposed views in `O(N)` VRAM):
    - **Long-context prefill (`L=8192`, FP16)**: `D=64` causal **`35.05 ms`** (`1.96 TFLOPS`, **`8.70×` faster** & **`308×` less VRAM** vs `305.1 ms / 4,936 MiB` Math SDPA), `D=64` full **`63.58 ms`** (`2.16 TFLOPS`), `D=128` causal **`83.91 ms`** (`1.64 TFLOPS`, `120 MiB`).
    - **Split-KV FlashDecoding (`Sq=1`, FP16)**: Llama-3 GQA `32/8×128, Skv=8192` **`0.357 ms`** (**`19.64×`** vs Math `7.007 ms`, **`16.84×`** vs FA2, **`94.0 GB/s`**, `64 MiB`, `err 2.16e-05`); MHA `8/8×64, Skv=8192` **`0.237 ms`** (**`26.76×`** vs FA2, `70.8 GB/s`).
  - Unsupported shapes/dtypes, `dropout_p > 0`, or active autograd fall back cleanly to query-block `chunked_sdpa` or upstream PyTorch SDPA. Set `GFX803_DISABLE_NATIVE_FLASH_ATTN=1` (or `GFX803_DISABLE_FLASH_DECODE=1`) to force the fallback path.
- **Zero-patch SDPA autoload (`GFX803_SDPA_AUTOLOAD=1`)**:
  - [`_gfx803_ops_autoload.py`](_gfx803_ops_autoload.py) installs a zero-overhead `sys.meta_path` post-import hook (`GFX803_OPS_AUTOLOAD=1` by default).
  - Setting **`GFX803_SDPA_AUTOLOAD=1`** (default `0` for backwards compatibility; enabled by default in [`../rocm/compose.comfyui.yml`](../rocm/compose.comfyui.yml)) automatically calls `gfx803_ops.install_sdpa(half=True)` as soon as `torch` finishes importing, giving ComfyUI and Hugging Face / `diffusers` workloads native Wave64 FlashAttention-2 with zero model patches.
- **Wave64 W4A16 INT4 GEMV (`gfx803_ops._w4a16`) & 1-Line `gfx803_ops.optimize_model()`**:
  - Loads `libgfx803_w4a16.so` (10 zero-spill kernels, MaxVGPR 64 = 4 waves/SIMD) via `ctypes` for on-the-fly INT4 nibble dequantization + `v_mac_f32` GEMV (`group_size ∈ {32, 64, 128}`, symmetric/asymmetric): live RX 570 7B `M=1` decode hits **`2.28×`** faster on FFN Down (`0.485 → 0.213 ms`, **`109.5 GB/s`**), **`1.83×`** FFN Up (`90.1 GB/s`), **`1.49×`** Attn (`68.8 GB/s`), and **`3.88×`** weight VRAM compression (`cos > 0.9999`).
  - `gfx803_ops.optimize_model(model, quantize="w4a16")` automatically quantizes linear layers (preserving `lm_head`), fuses RMSNorm layers, and installs native HIP FlashAttention-2 in one call — measured **`1.93×`** decode speedup (`167.5 → 323.0 tok/s`, `5.970 → 3.096 ms/tok`), **`2.44×`** smaller allocated VRAM (`376.1 → 154.3 MB`, weights `3.11×`), `cos_sim = 0.994544`.
- **Zero-JIT Native HIP Wave64 Fused Ops (`gfx803_ops._fused_ops`)**:
  - Loads `libgfx803_fused_ops.so` (16 zero-spill kernels, MaxVGPR 60 = 10 waves/SIMD, **0 ms JIT cold-start**) with automatic Triton/PyTorch fallback:
    - `gfx803_ops.fused_swiglu(gate, up)`: **`180.6 GB/s`** (`0.749 ms`, `4096×5504` FP16 — **80.6% GDDR5 peak**).
    - `gfx803_ops.fused_rms_norm(x, weight, eps=1e-6)`: **`162.6 GB/s`** (`0.206 ms`, `4096×2048` FP16).
    - `gfx803_ops.fused_layer_norm(x, weight, bias, eps=1e-5)`: **`159.5 GB/s`** (`0.210 ms`, `4096×2048` FP16).
    - `gfx803_ops.fused_rope(x, cos, sin)`: **`156.9 GB/s`** (`0.107 ms`, `1×32×1024×128` FP16).
  - All helpers transparently fall back to exact FP32-accumulated PyTorch on CPU, active autograd (`requires_grad` under `torch.is_grad_enabled()`), unsupported shapes/dtypes, or `GFX803_DISABLE_NATIVE_FUSED_OPS=1` / `GFX803_DISABLE_TRITON_OPS=1`.
- **CPU-only verification**: `PYTHONPATH=torch python3 -m unittest discover -s torch/tests -p test_ops.py` (or `PYTHONPATH=torch python3 torch/tests/test_ops.py --cpu-only`) validates `fused_rms_norm`, `fused_swiglu`, `fused_rope`, `GFX803_SDPA_AUTOLOAD=1`, and `_flash_attn` fallback guards without touching a GPU.

## Weights (`scripts/fetch-weights.py`)

`scripts/fetch-weights.py` downloads weights directly from their official upstream Hugging Face repositories:

| Model / Component | Official Hugging Face Repo | Access |
|---|---|---|
| Idol | `speridlabs/idol` | Public |
| TripoSR | `stabilityai/TripoSR` | Public |
| DINOv3 ViT-H+/16 (Idol encoder) | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | Gated (Meta license) |
| FLUX.2-dev VAE (Idol encoder) | `black-forest-labs/FLUX.2-dev` (`vae/` subfolder) | Gated (BFL license) |

For gated models (including `stabilityai/stable-fast-3d` and `stabilityai/stable-point-aware-3d` in `scripts/fetch-sf3d.sh` and `scripts/fetch-spar3d.sh`), accept the upstream license on Hugging Face and authenticate with `huggingface-cli login` or pass `HF_TOKEN=<token>`. If you already have an official local Meta DINOv3 `.pth` checkpoint, `scripts/convert-dinov3.py <checkpoint.pth> <out_dir>` converts it to `transformers` format and verifies output parity against reference token values.

## Idol (`patches/idol-sdk.patch`, idol-sdk `4702a7f`)

Idol is pure PyTorch with no custom CUDA extensions. Changes made:

- Disabled CUDA-only paths in `optimize` (`torch.compile`, cuDNN attention, TF32) when `torch.version.hip` is set, keeping only conditional/unconditional batching. SDPA falls back to the math path because `gfx803` has no flash or memory-efficient kernels.
- Encoders: `gfx803` lacks native `bf16` hardware, so DINOv3 and the FLUX.2 VAE run in `fp32`. Since everything does not fit in 8GB (`encoder_offload`), encoders stay on CPU and move to GPU only during encoding while the denoiser, decoder, and BiRefNet offload to CPU. A single DINOv3 `4,101`-token × `20`-head attention score matrix is `1.3GB` in `fp32`.
- CPU encoding is avoided: on this rootfs PyTorch build's CPU path, a single DINOv3 pass did not finish in over 10 minutes (while `llama-server` on the same VM was using 12 CPU threads).
- Load order: encoders are instantiated before GPU models. `diffusers` calls `torch.cuda.empty_cache()` during VAE loading; if a GPU model has already left cached blocks behind, the ROCm 10.1 fork's `hipFree` spins forever in `sched_yield` (confirmed with `py-spy --native`, no fault in `dmesg`). Does not reproduce in isolation.
- Made encoder repo IDs, subfolders, and dtypes configurable via arguments (for local caches or alternate checkpoints).
- BiRefNet (background removal) calls `torchvision.ops.deform_conv2d`, so it requires `gfx803_ops`.
- Attention (largest cost): the denoiser runs joint self-attention over `8,192` latent + ~`8,200` conditioning ≈ `16,400` tokens across `26` blocks at batch `2` (CFG). `gfx803` has no flash/mem-efficient SDPA kernels (`No available kernel`), and the math path needs a `34GB` score matrix. `gfx803_ops.install_sdpa()` replaces `F.scaled_dot_product_attention` with query-block chunked attention:

  | Method (`B2·H16·L16384·D64`, 1 call) | Time | Error vs. fp32 |
  |---|---|---|
  | fp32 blocks | 6.6s | baseline |
  | fp16 matmul + fp32 softmax | 3.8s | 7e-4 |
  | **all fp16 (adopted)** | **2.6s** | 7e-4 |
  | Triton flash attention (hand-written, `64×32` block best) | 12.9s | 5e-4 |

  Triton runs on `gfx803`, but without MFMA instructions `tl.dot` is slow (`0.17 TFLOPS`), so it was discarded. The fp16 block path uses rocBLAS fp16 GEMM (`2.2 TFLOPS`).
- fp16 attention pitfall: DINOv3 `q`/`k` are unnormalized, so fp16 scores overflowed to all-NaN features and 50 minutes of sampling produced NaN cameras. Now `q` is pre-scaled, and any block that produces `inf` is recomputed in `fp32`. DINOv3 features reach cosine similarity `1.000` vs. `fp32` with max relative error `0.55%`. `run_idol.py` aborts immediately if camera or Gaussian positions contain NaN.
- Speed: ~`128s` per sampling step. Default `50` steps takes ~`107` min/object, so the comparison used `IDOL_STEPS=25` (~`54` min/object). The model card notes reducing steps slightly reduces fine detail. Peak VRAM: `4.3GB`.

## Splat to Mesh (`scripts/splat2mesh.py`)

- Renderer: `gsplat` and `diff-gaussian-rasterization` are CUDA extensions, so we implement pure-PyTorch EWA splatting directly. It builds `(gaussian, pixel)` pairs, sorts by pixel and depth, and computes transmittance via per-pixel segmented cumulative sums. On a synthetic sphere (`radius 0.5`), median depth error is `0.0076` (`0.5%` of distance ~`1.5`).
- TSDF: renders color and depth from `48` viewpoints on a sphere (`512px`) and fuses them in PyTorch into a `256³` voxel grid. Background pixels carve empty space so the resulting mesh is watertight. Marching cubes uses `PyMCubes`. Open3D `0.20`'s `ScalableTSDFVolume` integrated nothing even given a valid single view and was not used.
- Poisson (reference): Open3D screened Poisson (`depth 9`) on Gaussian centers with opacity > `0.2`, using the shortest axis as the normal, dropping the bottom `5%` density vertices.
- Timing on RX 570: TSDF `33–42s`, Poisson `20–25s`.

## Comparison Results (3 Test Photos, RX 570)

Inputs: 3 test photos — microwave (`9227`), toilet (`9895`), and black cabinet (`9314`) — cropped with backgrounds removed by BiRefNet into one shared RGBA input per object (for the cabinet, the upper-left projector and shelf were removed with `scripts/clean_mask.py`). All renders use identical Blender Cycles lighting and camera (`20°` elevation), aligning each model's input view to `0°` and stepping by `90°` ([`bakeoff/summarize_bakeoff.sh`](bakeoff/summarize_bakeoff.sh)).

| Object | Mesh | Time (s) | Triangles | Watertight | IoU (Model Cam) | IoU (Box-Aligned) | IoU (Best of 72 Views) |
|---|---|---|---|---|---|---|---|
| Microwave | A Idol→TSDF | 3,300 | 1,210,328 | Yes | 0.54 | 0.88 | 0.84 |
| | A' Idol→Poisson | 3,279 | 823,371 | No | 0.52 | 0.86 | 0.83 |
| | B TripoSR | 15.6 | 190,892 | No | 0.88 | 0.99 | 0.85 |
| Toilet | A Idol→TSDF | 3,297 | 494,560 | Yes | 0.73 | 0.92 | 0.80 |
| | A' Idol→Poisson | 3,285 | 1,037,648 | No | 0.74 | 0.91 | 0.80 |
| | B TripoSR | 13.2 | 109,824 | Yes | 0.86 | 0.94 | 0.91 |
| Cabinet | A Idol→TSDF | 3,292 | 874,100 | Yes | 0.62 | 0.93 | 0.95 |
| | A' Idol→Poisson | 3,280 | 1,039,377 | No | 0.63 | 0.93 | 0.94 |
| | B TripoSR | 13.1 | 148,420 | No | 0.75 | 0.97 | 0.95 |

Times exclude model loading (Idol `18s`, TripoSR `12s`). Peak VRAM: Idol `4.2–4.3GB`, TripoSR `2.95GB`.

Verdict (visual turntable inspection): `Idol→TSDF` is better on all three objects. Objects stand upright with plausible proportions and back faces, preserving colors (stickers, white control panel, handles). `TripoSR` assumes a `0°` elevation input view, so elevated photos produce tilted geometry with flattened backs, and the toilet lid and seat fuse into one mass. Conversely, `TripoSR` reconstructs directly in the input camera frame — yielding higher input-view silhouette IoU — and runs `200×` faster. Because IoU only measures the visible silhouette, it inverted the 3D quality ranking. Under Idol's predicted camera, the silhouette shape is accurate (box-aligned `0.88–0.93`) while scale and translation are offset `[Hypothesis: camera radius / FoV convention mismatch]`.

Known TSDF issues: white pinhole artifacts on the microwave's dark glass door and dents on the back (dark, semi-transparent splats get carved as background). Poisson exhibits more holes and blotches on the same geometry and is not watertight.

## TripoSR (`patches/TripoSR.patch`, TripoSR `107cefd`)

- Replaced the sole CUDA extension `torchmcubes` with `PyMCubes` (CPU). Because `PyMCubes` returns vertices in array-index order, removed the `[2, 1, 0]` axis flip that `torchmcubes` required.
- Deferred `rembg` import so it is only loaded when background removal is requested (the bakeoff feeds the same RGBA crops used by Idol).
