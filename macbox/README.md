# macOS Tahoe (`macbox` / `reims-vgpu`) + Simlock on RX 570 (`gfx803`)

Production configuration, patches, and benchmark findings for running **macOS Tahoe 26.7.3 (`25G342`, x86_64)** + **Xcode 26.6** + **iOS 26.5 Simulator Pool** + **Unified Simlock Gateway (Android 35 + iOS 26.5)** alongside Linux ROCm 10.1 / Blender on a single shared **PowerColor AMD RX 570 8GB (Polaris 10 / `gfx803`)** inside Proxmox VE VM `workstation`.

## Contents

```text
macbox/
├── README.md                              # Architecture, Council R1->R2 tuning, benchmarks, and hardware limits
├── patches/
│   ├── macbox-rx570-t3hub.patch           # Diff on 0xdaniell/macbox (5fbe5f5): RX 570 profile, expo-device-hub 0.26.1, upstream Reims build support
│   ├── reims-vgpu-linux70-shmem.patch     # Allow Linux >= 6.13 when shmem_enabled=[never]/[deny] (reims-ctl/src/runtime.rs)
│   ├── qemu-linux70-no-collapse.patch     # Skip MADV_COLLAPSE on Linux < 7.2 to prevent AMD udmabuf corruption (reims-vgpu#185)
│   └── patch-vtwait-25g342.py             # Legacy OpenCore VtWaitPatch.kext patcher (only needed on older apple-gfx-pci builds)
├── config/
│   ├── macbox.env                         # 12 vCPU / 24 GiB / MACBOX_COHERENT=on / MACBOX_VIDEO=off
│   ├── vm.toml                            # Active VM config
│   └── live.conf                          # Legacy -macbox RADV live switches (reference)
├── guest/
│   ├── simlock-worker-launch.sh           # Guest LaunchAgent preflight wrapper (CoreSimulator iOS runtime readiness + safe stale lock cleanup)
│   ├── simlock-config.template.json       # Guest ~/.simlock/config.json template (6 Mbps, 30 fps, maxDimension 900 native 402x874 stream)
│   └── com.callstack.simlock.worker.plist # Guest LaunchAgent plist referencing simlock-worker-launch.sh
└── systemd/
    ├── 99-macbox.conf                     # /etc/sysctl.d/99-macbox.conf (vm.max_map_count=2097152 for 24 GiB VM)
    ├── macbox.service                     # ~/.config/systemd/user/macbox.service (90s Docker readiness loop + 300s graceful stop)
    ├── udmabuf-tmpfiles.conf              # /etc/tmpfiles.d/udmabuf.conf (reboot-persistent list_limit=16384, size_limit_mb=1024 for CONFIG_UDMABUF=y)
    ├── simlock-port-firewall.sh           # /usr/local/sbin/simlock-port-firewall.sh (atomic zero-lapse IPv4 lo+docker0, IPv6 lo only)
    └── simlock-port-firewall.service      # /etc/systemd/system/simlock-port-firewall.service (Before=docker.service)
```

## Key Patches & Tuning Applied

### 0. Phase 3: Upstream Reims `bef77deaf` + `metal2vulkan fc9c9991` on Linux 7.0 (Zero 4x4 Noise + Native VA-API + Native XR10)
Upgrading from `0xdaniell/macbox`'s pinned `2026-11-09` build (`reims-vgpu 7198fe60` + `metal2vulkan 0db5825a`) to our forked `2026-11-26` upstream stack (**+13,171 commits** across `reims-vgpu bef77deaf` + `metal2vulkan fc9c9991`) completely eliminated the upstream 4×4 colored blocky noise and purple color corruption on iOS 26.5 Liquid Glass wallpapers, enabled native `XR10` wide-color support on RX 570, and moved VA-API hardware encode/decode natively into `ReimsGraphics.kext` (no `VtWaitPatch.kext` binary patch required).

**Critical Linux 7.0 AMD Fix (`reims-vgpu#185`, Linux `5bf888673e0d`)**:
- Upstream `reims-vgpu` requires Linux `>= 7.2` because QEMU's `host_memory_backend_collapse()` calls `MADV_COLLAPSE` to force 2 MiB shmem huge pages even when `shmem_enabled=[never]`; on Linux 6.11–7.1, `udmabuf` builds malformed scatterlists over 2 MiB shmem folios, causing `amdgpu` to write to wrong guest RAM pages (instant APFS kernel panic).
- Our two minimal patches (committed in `minpeter/reims-vgpu` & `minpeter/qemu-reims-vgpu` branch `rx570-linux70`, and auto-applied by `minpeter/macbox` branch `rx570-polaris` during `macbox build --upstream`):
  1. `patches/qemu-linux70-no-collapse.patch`: skips `MADV_COLLAPSE` in `backends/hostmem.c` on Linux `< 7.2` (pure 4 KiB pages for safe `udmabuf`) and allows Linux `>= 6.13` in `reims-graphics-pci.c` when `shmem_enabled` is `[never]`/`[deny]`.
  2. `patches/reims-vgpu-linux70-shmem.patch`: matching `shmem_enabled=[never]/[deny]` + Linux `>= 6.13` guard in `crates/reims-ctl/src/runtime.rs`.
- **Verified Live Results**:
  - **iOS 26.5 Home Screen Wallpaper (2x zoomed)**: **0** 4×4 blocks, **0** speckles, true Apple blue/turquoise Liquid Glass restored.
  - **Native `ReimsGraphics.kext` VA-API HW Video**: `222/222` frames written directly by the GPU into the RX 570 VA-API encoder (`0.805 ms` avg, `0` CPU uploads), `32/32` HW VA-API decodes (`0` failed), full touch-overlay MP4 recording works without warnings.
  - **Simlock Live Stream Upgrade** (`guest/simlock-config.template.json`): raised from `1500 kbps / 720px` to **`6000 kbps / 30 fps / maxDimension 900`** (native `402×874`, zero downscale blur, zero 1.5 Mbps rate-control pumping).
  - **Forks**: [`minpeter/macbox`](https://github.com/minpeter/macbox) (`rx570-polaris`), [`minpeter/reims-vgpu`](https://github.com/minpeter/reims-vgpu) (`rx570-linux70`), [`minpeter/qemu-reims-vgpu`](https://github.com/minpeter/qemu-reims-vgpu) (`rx570-linux70`), [`minpeter/metal2vulkan`](https://github.com/minpeter/metal2vulkan).

### 1. Required RX 570 (`Polaris 10` / RADV) Metal Capability Mask (Legacy `-macbox` Build)
In `vm.toml` `[extra_env]`:
```toml
REIMS_VGPU_NON_APPLE_GPU = "families,tile,imageblocks,rog,xr10"
```
- **Required** to prevent `MTLPixelFormatRGB10A8_2P_XR10` fatal crash on Polaris 10.
- Never include `fbread` (`WindowServer` crashes when memoryless render targets cannot read back).

### 2. Hardware VA-API VideoToolbox (H.264 / HEVC) + M2 Scaler on RX 570
- Mesa 26.2.4 `radeonsi` (`polaris10`) exposes VA-API `VAEntrypointEncSlice` + `VAEntrypointVLD` for both H.264 and HEVC up to 4096x4096 on `/dev/dri/renderD128`.
- `reims-ctl` enables `apple-videotoolbox-pci` + `apple-m2scaler-pci` by default when `video_acceleration` is omitted (`true`) in `vm.toml` — keep `MACBOX_VIDEO=off` in `macbox.env` to avoid duplicate QEMU device ID `'video'`.
- OpenCore's `VtWaitPatch.kext` (unsigned Mach-O, no `LC_CODE_SIGNATURE`) rejected macOS `26.7.3 (25G342)` (`VtWaitPagesRejected = 1`) because its 3-slot `kPageDigests` table (`0x12c0`, `0x12e0`, `0x1300`) did not include `25G342`'s VideoToolbox convert page SHA-256:
  - `dyld_shared_cache_x86_64h` offset: `0x15481000`
  - SHA-256: `6974c5ec449c3b240640455766a669be340dc280a23708efa4dc0bf303d335ee`
- Patch slot #2 (`0x1300..0x1320`) using `patches/patch-vtwait-25g342.py`:
  - Validates 64-bit Mach-O magic (`0xfeedfacf`), verifies the full 32-byte original slot #2 digest (`1b0be51263c69f03d5cd0a2af4d6c44f1b7efdbc8038dbe032810cc541b82a47`) before writing, writes the backup outside `.kext` (`~/VtWaitPatch.orig`), and commits via temp file + `fsync` + atomic `os.replace`.
- Verified in guest kernel after reboot:
  - `VtWaitConvertPageSeen = 1`, `VtWaitPagesPatched = 1`, `VtWaitPagesRejected = 0`
  - `AppleVideoToolboxParavirtualizationDriver` & `AppleM2ScalerParavirtDriver`: registered, matched, active.

### 3. Census-Free RX 570 Pipeline Profile (Council Round 1 -> Phase 2)
On Polaris 10 (`gfx803`), Mesa RADV does **not** expose `VK_EXT_host_image_copy`, so QEMU's `REIMS_VGPU_CENSUS` / `REIMS_VGPU_COHERENT` write-protect trap path cannot activate `surface_coherent` — instead, keeping it enabled on a 24 GiB VM created an unused 24 GiB `userfaultfd` KVM memory alias that directly caused a fatal `UDMABUF_CREATE_LIST failed: Cannot allocate memory (os error 12)` QEMU crash and coincided with an XNU `pmap_page_protect()` panic (`Kernel-2026-11-27-122126.panic`).

`patches/macbox-rx570-t3hub.patch` now splits hardware-dependent Coherent traps (`gpu_has_host_image_copy()`) from the Polaris/RADV pipeline switches:

1. **Census-free on GPUs without `VK_EXT_host_image_copy`**:
   - Sets `surface_coherent=0` and unsets `REIMS_VGPU_CENSUS`, `REIMS_VGPU_COHERENT`, `REIMS_VGPU_CENSUS_FLUSH_MS` on RX 570 while retaining all working pipeline switches (`REIMS_VGPU_PIPELINE_EXEC`, `REIMS_VGPU_IRQ_MODERATE`, `REIMS_VGPU_STAGED_PAGE_UP`, `REIMS_VGPU_STAGED_ZERO`, `REIMS_VGPU_GROUPED=1`, `surface_lazy`, `inline_lazy`, `inline_checks`).
   - Cold boot time dropped to **~52s** with zero `userfaultfd` KVM alias overhead.
2. **KVM in-kernel IRQ/doorbell bypass (`APPLE_GFX_IRQFD=1`, `APPLE_GFX_IOEVENTFD=1`)**:
   - Eliminates QEMU BQL bottom-half interrupt overhead (`x-irq-stats: irqfd=17773, bh=0, armed=1`).
   - Folds **56%** of guest doorbells directly in KVM (`x-db-stats: kicks=26984, folded=15280, attached=1`).
3. **RADV `udmabuf` submit & scheduler bottleneck elimination**:
   - Profiling `/proc/<qemu>/task/*/stat` revealed `metal2vulkan-sc` spent **70% of its CPU in kernel `amdgpu_cs_ioctl`** (`90%` total CPU) submitting ~2,360 small batches/s over `udmabuf` imports.
   - Enabled 4 verified RADV `DriverFact`s in `live.conf` (gated on AMD `0x1002`):
     `facts_on=SubmissionsWithoutSignalsMerge,DontCareStoreIsOneOfMetals,SampledFetchRecoversCodes,PointerImportsFollowTheirAddress`
   - Enabled RADV batch grouping (`group_keep=1`, `group_events=1`, `group_wake=1`, `group_deadline_us=500`), Mesa async submit thread (`MESA_VK_ENABLE_SUBMIT_THREAD=1`), and Reims render-lowering worker (`REIMS_VGPU_RENDER_LOWERING=worker`).
   - Result: `metal2vulkan-sc` dropped from **90.0% CPU (70% kernel sys) -> 37.3% CPU (28% kernel sys)**, `CPU 0/KVM` dropped from **82% -> 60.8%**, and `m2v groups` batching improved from **1.91–1.99 -> 3.01–3.94 batches/submit** with zero `CallRefused` or hangs.
4. **1x iOS Simulator `surface_lazy` coverage (`surface_lazy_min_texels=300000`)**:
   - Default `surface_lazy` threshold (`400,000` texels) excluded `1x` iOS Simulator framebuffers (`402x874 = 351,348` texels). Lowering `surface_lazy_min_texels=300000` brought freshly booted `1x` simulator framebuffers under `surface_lazy` (`taken 92,843`, main surfaces `~25,100 taken / ~350 copy-in` = **98.6% copy-in elimination**).
5. **Removed `view_render_direct=1`**:
   - Dropped after audit identified a strong `Arc` ownership cycle in `view_shadow.rs` and repeatability A/B showed negligible gain (`44.6 vs 44.7 fps`).
6. **Raised & reboot-persisted host `udmabuf` limits** (`systemd/udmabuf-tmpfiles.conf`):
   - Because Ubuntu 26.04 compiles `CONFIG_UDMABUF=y` as built-in (ignoring `/etc/modprobe.d/`), limits (`list_limit=16384`, `size_limit_mb=1024`) are persisted via `/etc/tmpfiles.d/udmabuf.conf` (`systemd-tmpfiles --create`) to prevent `ENOMEM` across host reboots.
7. **Do NOT enable** `ShadowCopyBackDispatchFaster`, `ShadowCopyInDispatchFaster`, or `RowCopiesDispatchFaster` on RADV Polaris 10 — measured regression (`42.6 -> 38.1 fps`; RADV native DMA copy commands outperform compute-shader copies on Polaris).
8. **Known baseline note**: macOS Tahoe's desktop Aerial wallpaper (`Hevc 3840x2160 P010VideoRange` decode at login) occasionally emits baseline `InvalidResource` / `gpuRestart` events under heavy host load (`load avg ~30`, observed both before and after Phase 2; `0` `.gpuRestart` events during actual iOS Simulator `GlassBench` stress runs).

### 4. `expo-device-hub@0.26.1` Intel x86_64 Build Fix
Included in `patches/macbox-rx570-t3hub.patch` for `src/guest/bin/build-serve-sim-x86.sh`:
- Patches all `Sources/CoreDeviceShim/*.S` files (including `CoreDeviceDisplayStateTrampoline.S`) with x86_64 local jump thunks.
- Updates `H264Encoder.swift` regex to match both `returning: nil` and `returning: .failed`.

### 5. Service Reliability, Cold-Boot Recovery & Firewall Hardening
- **`systemd/macbox.service`**: Removed invalid user-unit system target ordering, added `ExecStartPre` loop waiting up to 90s for `docker info`, and raised `TimeoutStopSec=300` for clean macOS ACPI shutdown.
- **`guest/simlock-worker-launch.sh`** & **`guest/com.callstack.simlock.worker.plist`**: Waits up to 90s (10s per-probe timeout) for at least one `isAvailable` iOS runtime in `xcrun simctl list -j runtimes` (logging a warning on expiry), and safely cleans stale `agent-device/daemon.reclaim.lock` only when no simulator `agent-device` daemon is alive (ignoring `--simlock-role=phones`). Verified hands-free on cold boot (`macbox-ios: connected`, `iPhone 17 Pro (1x)` warm pool `ready`).
- **`systemd/simlock-port-firewall.sh` & `.service`**: Restricts Simlock Gateway TCP `4701` on both IPv4 (`lo` + `docker0 172.17.0.0/16`) and IPv6 (`lo` only) using an atomic `SIMLOCK-4701-TMP` swap (zero unprotected window during reapplication), ordered `Before=docker.service`.
- **VM Sizing**: `12 vCPU / 24 GiB RAM` (`vm.max_map_count = 2097152`), `6` concurrent iOS Simlock capacity (`20 GiB` budget), warm pools `Pixel 9` (Android 35) + `iPhone 17 Pro (1x)` (iOS 26.5, slim mode).

## Measured Benchmarks (RX 570 8GB, Mesa 26.2.4, macOS 26.7.3, iOS 26.5)

### Phase 1 (Base VA-API + Initial Pipeline Tuning, Idle Host)
| Benchmark | Before (Defaults / SW) | After Phase 1 (Idle Host) | Delta |
|---|---|---|---|
| **VideoToolbox H.264 720p (60 frames)** | CPU SW encode | **VA-API HW** (`0.25 ms` copy + `8.66 ms` enc, `115.5 fps` backend) | `UsingHardwareAcceleratedVideoEncoder=1` |
| **VideoToolbox HEVC 720p (60 frames)** | CPU SW encode | **VA-API HW** (`0.26 ms` copy + `6.68 ms` enc, `149.8 fps` backend) | `UsingHardwareAcceleratedVideoEncoder=1` |
| **Live iOS 26.5 Sim Recording (`VTEncoderXPCService`)** | ~615 MB RSS / ~75% CPU | **9.1 MB RSS / 0.0% CPU** (VA-API HEVC 402x874) | **67x less RAM, 0% CPU** |
| **`GlassBench` 1x (`402x874`) Liquid Glass FPS** | **27.3 fps** (`p50 36.5 ms`, `p99 50.4 ms`) | **45.3–47.4 fps** (`p50 20.8–21.6 ms`, `p99 25.7–27.9 ms`) | **+66% to +73% FPS, -41% p50** |

### Phase 2 (Council R1 Optimizations — Under Heavy Contended Host Load `28–33` with 3x Blender + `clang-19`)
| Metric | Phase 1 (Before Council Fixes) | Phase 2 (Census-Free + RADV + IRQFD + Worker) | Delta |
|---|---|---|---|
| **`metal2vulkan-sc` Scheduler Thread CPU** | **90.0% CPU** (**70% kernel `sys`**) | **37.3% CPU** (**28% kernel `sys`**) | **-58.5% CPU, -42 pp kernel sys** |
| **`CPU 0/KVM` Thread CPU** | **82.0% CPU** | **60.8% CPU** | **-25.9% CPU** |
| **KVM IRQ / Doorbell Offload (`QMP`)** | QEMU BQL BHs (`irqfd=false`) | **`irqfd=17773, bh=0`**, **`folded=15280/26984 (56%)`** | **0 BQL BHs, 56% doorbells folded** |
| **RADV Submit Batching (`m2v groups`)** | `1.91–1.99` batches/submit | **`3.01–3.94` batches/submit** | **~1.8x larger batches** |
| **`1x` Simulator (`402x874`) `surface_lazy`** | Excluded (`< 400k` texels) | **Active (`92,843` taken, ~98.6% copy-in skip)** | **Near-zero framebuffer copy-in** |
| **`GlassBench` 1x Under Host Load `28–33`** | **10.1–18.1 fps** (`gt50ms` spikes) | **43.3 fps** (`p50 22.5 ms`, `max 44.1 ms`, `gt50ms=0`) | **+139% to +328% FPS under load** |
| **QEMU 24 GiB `userfaultfd` Census Alias** | Active (`UDMABUF_CREATE_LIST ENOMEM` crash) | **Disabled (`surface_coherent=0`)** | **Crash eliminated, ~52s cold boot** |

### Round 4: Upstream `reims-vgpu bef77deaf` + `metal2vulkan fc9c9991` Deep Performance Pass
Built cleanly via `./macbox build --upstream` (`qemu/20261127-074620-edb6e9a5c-upstream`) with 4 targeted upstream patches (`src/patches/upstream-{reims,qemu}/`), host CPU scheduling isolation, macOS desktop trimming, and 60 fps VA-API streaming:

| Metric | Before (stock `bef77deaf` + `30fps/6Mbps`) | After (optimized `edb6e9a5c` + `60fps/8Mbps`) | Delta / Verified Result |
|---|---|---|---|
| **Guest Idle `AppleUserHIDDrivers` CPU** | **40–113% CPU** (24 ms empty USB HID reports) | **`0.0% CPU`** (`0:02.17` cumulative over 24 min) | **Eliminated (~1 full vCPU saved)** (`usb-kbd.x-ignore-idle=on`) |
| **KVM Memslot Churn (`pool mapped / back`)** | **334 mapped / 327 returned** (29 min, `RELEASE_DELAY=5s`) | **42 mapped / 19 returned** (24 min incl. 1x+2x bench, `120s`) | **-87% maps / -94% unmaps** (`pool.rs` `RELEASE_DELAY=120s`) |
| **RADV Submit Thread (`m2v-submit`)** | **17% CPU (`15%` kernel `sys`)** | **Offloaded (`reims-vgpu.grap 2.0% / 0.5% sys`)** | **Async RADV ioctl** (`MESA_VK_ENABLE_SUBMIT_THREAD=1`) |
| **4K Aerial Wallpaper `NoModifier` Copies** | Active (`3840×2160` NV12 copies + `WallpaperAerial`) | **`0` occurrences** (`WindowServer 0.0%`, `85 MB RSS`) | **Static `Black.png` desktop** (`trim-desktop-overhead.sh`) |
| **Guest Idle Available RAM** | ~13 GiB unused | **`21.6–22.1 GiB / 24.0 GiB` available** (`0 B` swap) | **~8+ GiB freed** |
| **Host Contention Protection** | Default Docker weight (`1024`) | **`--cpu-shares 4096`** (`MACBOX_CPU_SHARES=4096`) | **4× CPU weight vs Blender/builds** |
| **`GlassBench` 1x (`402×874`) under Load `37–49`** | 5–12 fps (during 4× Blender contention) | **`25.8 fps`** (`p50 37.3 ms`, `max 77.6 ms`, `gt100ms=0`) | **2–5× higher FPS under heavy load** |
| **Simlock iOS Stream (`macbox-ios`)** | `30 fps / 6000 kbps / maxDim 900` | **`60 fps / 8000 kbps / maxDim 1800`** | **2× frame cadence (`0.946 ms/frame` avg over 3,341 GPU VA-API frames)** |
| **Simlock Android Stream (`workstation-android`)** | `30 fps / 1500 kbps / maxDim 720` | **`60 fps / 6000 kbps / maxDim 1200`** | **2× FPS, 4× bitrate, crisp resolution** |
| **Stability (`panics` / `gpuRestart`)** | 0 | **0 panics, 0 `gpuRestart`** | **Rock solid** |

> Note on `2x` Retina (`804×1748`) vs `1x` (`402×874`): Under heavy concurrent host GPU/CPU load (`4×` Blender), `iPhone 17 Pro (1x)` remains the optimal warm-pool default (`25.8 fps` smooth), while `iPhone 17 Pro (2x)` stays registered in CoreSimulator & Simlock (`maxDimension: 1800`) for on-demand native Retina leasing whenever crisp high-DPI visual checks are needed.

## Hardware Limits & Architectural Alternatives (Verified via Mesa/RADV & Community Research)

### True Polaris 10 (`gfx803`) Limits under `reims-vgpu` + RADV
Verified via `vulkaninfo` (including `RADV_PERFTEST=hic`) on Mesa 26.2.4:
1. **No `VK_EXT_host_image_copy`** — RADV `addrlib` only enables HIC on GFX10+ (experimental GFX9), never GFX8/Polaris. Therefore `surface_coherent` cannot perform host trap sync, so the census/coherent KVM alias is explicitly disabled on Polaris.
2. **No `VK_EXT_fragment_shader_interlock` / `VK_EXT_rasterization_order_attachment_access`** — Polaris 10 ISA lacks hardware pixel interlock (requires Vega/GFX9 or RDNA2+).
3. **No `VK_EXT_image_drm_format_modifier`** — RADV exposes modifiers only on GFX9+.

### Two Ways to Push Higher on the Exact Same Hardware (Architectural Trade-offs)
1. **L1 Bare-Metal KVM (Eliminate Nested KVM)**
   - Currently `macbox` runs inside Proxmox VM `workstation` (L2 nested AMD-V KVM on Threadripper PRO 3945WX, `kvm_amd.avic=N`).
   - Running `macbox` on L1 bare-metal Linux removes nested VM-exit / NPT overhead on `apple-gfx-pci` doorbells and IRQs.
2. **Direct VFIO RX 570 Passthrough to a Proxmox macOS VM (Native Metal)**
   - Confirmed directly inside macOS Tahoe `26.7.3 (25G342)`: `/System/Library/Extensions/AMDRadeonX4000.kext` (`AMDEllesmereGraphicsAccelerator`) and `AMD9500Controller.kext` still list PCI ID **`0x67DF1002`** (RX 570/580) alongside `AMDMTLBronzeDriver.bundle` and `AMDRadeonVADriver2.bundle`.
   - With Proxmox VFIO (`proxmox/rx570-4100.rom`), `MacPro7,1` SMBIOS, `WhateverGreen` (handling Tahoe connector-patch quirks) / OCLP 3.0+, `vendor-reset` (Polaris reset bug), and an HDMI dummy plug, RX 570 achieves **~95–100% native Metal** with zero Metal->Vulkan overhead.
   - **Trade-off**: Exclusively binds RX 570 to macOS — `workstation` Linux loses RX 570 for simultaneous ROCm 10.1 / Blender HIP / Android Vulkan. Keep `reims-vgpu` (`macbox`) whenever GPU sharing with Linux is required.

## Quick Reproduction Runbook

```bash
# 1. Clone 0xdaniell/macbox at base commit 5fbe5f5 and apply RX 570 + expo-device-hub patch
git clone https://github.com/0xdaniell/macbox.git ~/github.com/0xdaniell/macbox
git -C ~/github.com/0xdaniell/macbox checkout 5fbe5f5086810e642d778e64fc5bd5eccafa130a
git -C ~/github.com/0xdaniell/macbox apply /path/to/rocm-gfx803/macbox/patches/macbox-rx570-t3hub.patch

# 2. Install host kernel tuning (vm.max_map_count + built-in udmabuf tmpfiles)
sudo install -m 0644 macbox/systemd/99-macbox.conf /etc/sysctl.d/99-macbox.conf
sudo sysctl --system
sudo install -m 0644 macbox/systemd/udmabuf-tmpfiles.conf /etc/tmpfiles.d/udmabuf.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/udmabuf.conf

# 3. Install host firewall (TCP 4701 -> IPv4 lo+docker0, IPv6 lo) & user systemd service
sudo install -m 0755 macbox/systemd/simlock-port-firewall.sh /usr/local/sbin/simlock-port-firewall.sh
sudo install -m 0644 macbox/systemd/simlock-port-firewall.service /etc/systemd/system/simlock-port-firewall.service
sudo systemctl daemon-reload && sudo systemctl enable --now simlock-port-firewall.service

install -Dm 0644 macbox/config/macbox.env ~/.config/macbox/macbox.env
install -Dm 0644 macbox/systemd/macbox.service ~/.config/systemd/user/macbox.service
systemctl --user daemon-reload && systemctl --user enable macbox.service

# 4. Build & create VM, ensure REIMS_VGPU_NON_APPLE_GPU in vm.toml, then start
~/github.com/0xdaniell/macbox/macbox build
~/github.com/0xdaniell/macbox/macbox create
# Verify vm.toml [extra_env] includes REIMS_VGPU_NON_APPLE_GPU = "families,tile,imageblocks,rog,xr10"
~/github.com/0xdaniell/macbox/macbox up

# 5. Inside macOS guest (26.7.3 / 25G342): patch VtWaitPatch.kext on OpenCore EFI & reboot once
scp macbox/patches/patch-vtwait-25g342.py macbox:/tmp/
ssh macbox 'sudo diskutil mount /dev/disk0s1 && sudo python3 /tmp/patch-vtwait-25g342.py /Volumes/EFI/EFI/OC/Kexts/VtWaitPatch.kext/Contents/MacOS/VtWaitPatch'
# Reboot guest once, then verify: ioreg -l | grep -E "VtWait(ConvertPageSeen|PagesPatched|PagesRejected)"

# 6. Inside macOS guest: install cold-boot-safe Simlock worker launcher & LaunchAgent
scp macbox/guest/simlock-worker-launch.sh macbox:~/.local/bin/simlock-worker-launch.sh
scp macbox/guest/com.callstack.simlock.worker.plist macbox:~/Library/LaunchAgents/com.callstack.simlock.worker.plist
ssh macbox 'chmod 0755 ~/.local/bin/simlock-worker-launch.sh && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.callstack.simlock.worker.plist'
```
