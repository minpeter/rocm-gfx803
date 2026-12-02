# ROCm on AMD Polaris 10 (`gfx803` / RX 570)

Runtime patches, upstream commit pins, and setup notes for running both **host ROCm 6.4.4** (Ubuntu 26.04.1 LTS / Linux 7.0) and the **ROCm 10.1 (`Schaka/rocm-gfx803`) rootfs** with restored `r800` addrlib image support on an **AMD Radeon RX 570 8GB (`gfx803`)**.

## Contents

```text
rocm/
├── README.md                  # Host ROCm 6.4.4 (Ubuntu 26.04 fixes), ROCm 7.1 coexistence, ROCm 10.1 rootfs & r800 ROCr build
├── UPSTREAM.txt               # Pinned upstream commits for ROCm/rocm-systems, ROCm/ROCR-Runtime (6.4.4), and Schaka/rocm-gfx803
├── rocm-systems-gfx803.patch  # Combined 18-file patch (+608/-112) on ROCm/rocm-systems@7da43026 (fork patches + restored r800 addrlib)
├── setup-rocm.sh              # Installs & pins AMD ROCm 6.4.4 HIP runtime + compiler (idempotent on Ubuntu 24.04 & 26.04)
├── oci_pull.py                # Docker-free GHCR OCI rootfs puller (parallel 64 MB resumable HTTP ranges + sha256 verify)
├── rocm10-chroot              # Private mount-namespace chroot wrapper (unshare -m) for the ROCm 10.1 rootfs
├── rocm10-bin/
│   └── hipcc                  # Runs ROCm 10.1 hipcc (LLVM 24) via rocm10-chroot for host ROCm 6.4.4 / COV4 builds
└── build-rocr10.sh            # Builds custom libhsa-runtime64.so (with r800 addrlib) inside the ROCm 10.1 rootfs -> ~/rocm10/rocr-gfx803
```

---

## 1. Host ROCm 6.4.4 on Ubuntu 26.04.1 LTS (`workstation`, Linux 7.0)

Host HIP workloads (Blender 5.2.2 LTS Cycles HIP, standalone HIP kernels) use **AMD ROCm 6.4.4** `noble` userspace packages paired with Ubuntu's in-tree `amdgpu`/`amdkfd` kernel driver (no DKMS).

### Installation & Pinning

Run [`setup-rocm.sh`](setup-rocm.sh) (idempotent on both Ubuntu 24.04 and Ubuntu 26.04):

- Adds AMD's `https://repo.radeon.com/rocm/apt/6.4.4 noble main` APT repository with pin priority `600` (`/etc/apt/preferences.d/rocm-pin-600`).
- Installs `hip-runtime-amd`, `hipcc`, `rocm-llvm`, `rocm-device-libs`, `rocminfo`, `rocm-smi-lib`, and `hip-dev` into `/opt/rocm-6.4.4` (`/opt/rocm -> /etc/alternatives/rocm -> /opt/rocm-6.4.4`).
- Adds `$USER` to the `render` and `video` groups.

### Required Ubuntu 26.04 Compatibility Fixes (Verified Live on `workstation`)

Ubuntu 26.04 ships GCC 16 and `libxml2-16`, requiring two fixes for ROCm 6.4.4 `noble` packages (both automated by `rocm/setup-rocm.sh`):

1. **C++ standard library headers for `hipcc`**:
   ```bash
   sudo apt install libstdc++-16-dev
   ```
   Without `libstdc++-16-dev`, `hipcc` (LLVM 19) cannot locate host C++ headers when GCC 16 is the active system toolchain.
2. **`libxml2.so.2` SONAME shim for `rocm-llvm`**:
   ```bash
   sudo ln -sf /usr/lib/x86_64-linux-gnu/libxml2.so.16 /opt/rocm-6.4.4/lib/llvm/lib/libxml2.so.2
   ```
   ROCm 6.4.4's `rocm-llvm` links against `libxml2.so.2`, whereas Ubuntu 26.04 provides `libxml2.so.16`.

Verify the host runtime:

```bash
/opt/rocm/bin/rocminfo | grep -E "Name: +gfx|Marketing Name"
# Name:                    gfx803
# Marketing Name:          AMD Radeon RX 570 Series
```

### Coexistence with System ROCm 7.1 (`libhsa-runtime64.so.1.18.0`)

Ubuntu 26.04 can have distro ROCm 7.1 libraries installed (`libhsa-runtime64-1` `7.1.0+dfsg-0ubuntu9` → `/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1.18.0`). **Upstream ROCm 7.1 rejects `gfx803`'s legacy doorbell and fails on Polaris 10.**

To avoid silent fallback or HSA initialization failure:
- Bind `gfx803` binaries and shims explicitly to **`/opt/rocm-6.4.4/lib`** (via `RPATH`/`RUNPATH`, e.g., `-Wl,-rpath,/opt/rocm-6.4.4/lib`, as done in [`../blender/workstation-5.2/hip_gfx803_shim.c`](../blender/workstation-5.2/hip_gfx803_shim.c)).
- Isolate any dynamically loaded plugins that carry `DT_NEEDED: libamdhip64.so.7` (such as Blender's bundled `libOpenImageDenoise_device_hip.so*`, moved to `lib-gfx803/disabled/` by [`../blender/workstation-5.2/rebuild_gfx803.sh`](../blender/workstation-5.2/rebuild_gfx803.sh)). If a plugin pulls system ROCm 7.1 HSA into the process link-map before ROCm 6.4.4 loads, subsequent Cycles/HIP device discovery fails.

---

## 2. ROCm 10.1 (`Schaka/rocm-gfx803`) Rootfs + Custom `r800` Addrlib ROCr

For PyTorch 2.x/3D inference, modern `hipcc` (AMD clang 24), MIOpen/rocBLAS/MIOpen-enabled AI stacks, and ROCm 10.1 runtime testing, we run the [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803) Ubuntu 26.04 OCI image unpacked as an unprivileged rootfs (no Docker required).

### Pulling the Rootfs (`oci_pull.py`)

[`oci_pull.py`](oci_pull.py) pulls OCI layers from GHCR using parallel 64 MiB resumable HTTP range requests with SHA-256 verification and unpacks them directly without Docker:

```bash
python3 rocm/oci_pull.py \
  schaka/rocm-migraphx-ort-torch-builder \
  latest-gfx803 \
  ~/rocm10/rootfs
```

### Running Inside the Rootfs (`rocm10-chroot` & `rocm10-bin/hipcc`)

[`rocm10-chroot`](rocm10-chroot) uses `sudo unshare --mount --propagation private` so `/proc`, `/sys`, `/dev`, `/run`, `/tmp`, and `$HOME` bind mounts exist **only** inside a private mount namespace for that command and never leak into host systemd `PrivateTmp`/`ProtectHome` namespaces.

Standard `gfx803` environment inside the ROCm 10.1 rootfs (PyTorch / rocBLAS / MIOpen workloads):

```bash
rocm/rocm10-chroot env \
  HSA_OVERRIDE_GFX_VERSION=8.0.3 \
  ROC_ENABLE_PRE_VEGA=1 \
  TORCH_BLAS_PREFER_HIPBLASLT=0 \
  LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so \
  rocminfo
```

- `HSA_OVERRIDE_GFX_VERSION=8.0.3` / `ROC_ENABLE_PRE_VEGA=1`: enable Polaris 10 agent discovery and legacy pre-Vega paths.
- `TORCH_BLAS_PREFER_HIPBLASLT=0`: keep PyTorch on `rocBLAS` instead of unsupported `hipBLASLt`.
- `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so`: loads the fork's `gfx803` SGEMM shim inside `/opt/rocm/lib`.
- [`rocm10-bin/hipcc`](rocm10-bin/hipcc): thin wrapper invoking `/opt/rocm/bin/hipcc` (AMD clang 24) through `rocm10-chroot` so host ROCm 6.4.4 workloads can compile COV4 kernels with ROCm 10.1's newer compiler by prepending `rocm/rocm10-bin` to `PATH`.

### Rebuilding `libhsa-runtime64` with Restored `r800` Addrlib (`build-rocr10.sh`)

ROCm 7+ removed addrlib's `r800` backend (`siaddrlib.cpp`, `ciaddrlib.cpp`, `egbaddrlib.cpp`) from ROCr's image extension. On `gfx803`, `ImageManagerKv` then fails every HSA image dimension query with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, causing CLR to disable image/texture support (breaking Blender Cycles textures and HIP/OpenCL image apps).

[`build-rocr10.sh`](build-rocr10.sh) reproduces the exact `Schaka/rocm-gfx803` (`8fdcf7b1`) patch stack on `ROCm/rocm-systems@7da43026`, copies `r800` addrlib back from `ROCm/ROCR-Runtime@rocm-6.4.4`, builds `libhsa-runtime64.so` inside the ROCm 10.1 rootfs (invoking `rocm/rocm10-chroot` alongside itself), and installs it to **`~/rocm10/rocr-gfx803`** without modifying the rootfs's own `/opt/rocm`.

Prerequisites inside `~/rocm10/rootfs`: `cmake`, `ninja-build`, `pkg-config`, `xxd`, `libdrm-dev`, `libnuma-dev`, `libelf-dev`.

```bash
bash rocm/build-rocr10.sh
```

To use the rebuilt ROCr inside `rocm10-chroot`, prepend `~/rocm10/rocr-gfx803/lib` to `LD_LIBRARY_PATH`:

```bash
rocm/rocm10-chroot env \
  LD_LIBRARY_PATH="$HOME/rocm10/rocr-gfx803/lib:/opt/rocm/lib" \
  HSA_NO_SCRATCH_RECLAIM=1 \
  HSA_DISABLE_FRAGMENT_ALLOCATOR=0 \
  ...
```

- `HSA_NO_SCRATCH_RECLAIM=1`: prevents repeated scratch reallocation stalls between large- and small-scratch kernels.
- `HSA_DISABLE_FRAGMENT_ALLOCATOR=0`: re-enables ROCr's 2 MiB fragment allocator (disabled by default in the fork's `va-reuse-defer` patch for PyTorch caching allocator safety), restoring full bandwidth for small-BO SoA workloads such as Blender Cycles.
