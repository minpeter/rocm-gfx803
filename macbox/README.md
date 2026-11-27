# macOS Tahoe (`macbox` / `reims-vgpu`) + Simlock on RX 570 (`gfx803`)

Production configuration, patches, and benchmark findings for running **macOS Tahoe 26.7.3 (`25G342`, x86_64)** + **Xcode 26.6** + **iOS 26.5 Simulator Pool** + **Unified Simlock Gateway (Android 35 + iOS 26.5)** alongside Linux ROCm 10.1 / Blender on a single shared **PowerColor AMD RX 570 8GB (Polaris 10 / `gfx803`)** inside Proxmox VE VM `workstation`.

## Contents

```text
macbox/
├── README.md                              # Architecture, tuning, benchmarks, and research notes
├── patches/
│   ├── macbox-rx570-t3hub.patch           # Diff on 0xdaniell/macbox (5fbe5f5): SubmissionsWithoutSignalsMerge + expo-device-hub 0.26.1
│   └── patch-vtwait-25g342.py             # Reproducible binary patcher for VtWaitPatch.kext (macOS 26.7.3 / 25G342)
├── config/
│   ├── macbox.env                         # 12 vCPU / 24 GiB / MACBOX_COHERENT=on / MACBOX_VIDEO=off
│   ├── vm.toml                            # REIMS_VGPU_NON_APPLE_GPU="families,tile,imageblocks,rog,xr10", video_acceleration active
│   └── live.conf                          # metal2vulkan live switches (incl. SubmissionsWithoutSignalsMerge + view_render_direct=1)
└── systemd/
    ├── macbox.service                     # ~/.config/systemd/user/macbox.service
    ├── simlock-port-firewall.sh           # /usr/local/sbin/simlock-port-firewall.sh (TCP 4701 -> lo + docker0 only)
    └── simlock-port-firewall.service      # /etc/systemd/system/simlock-port-firewall.service
```

## Key Patches & Tuning Applied

### 1. Required RX 570 (`Polaris 10` / RADV) Metal Capability Mask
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
- Patch slot #2 (`0x1300..0x1320`) using `patches/patch-vtwait-25g342.py`.
- Verified in guest kernel after reboot:
  - `VtWaitConvertPageSeen = 1`, `VtWaitPagesPatched = 1`, `VtWaitPagesRejected = 0`
  - `AppleVideoToolboxParavirtualizationDriver` & `AppleM2ScalerParavirtDriver`: registered, matched, active.

### 3. `MACBOX_COHERENT=on` + RADV Pipeline & Scheduler Tuning
- Setting `MACBOX_COHERENT=on` enables 8 pipeline switches that `MACBOX_COHERENT=auto` normally restricts to Intel Arrow Lake:
  - `REIMS_VGPU_PIPELINE_EXEC`, `REIMS_VGPU_IRQ_MODERATE`, `REIMS_VGPU_STAGED_PAGE_UP`, `REIMS_VGPU_STAGED_ZERO`, `REIMS_VGPU_GROUPED=1`, `surface_lazy`, `inline_lazy`, `inline_checks`.
- Patched `macbox` (`patches/macbox-rx570-t3hub.patch`) so `facts_on=SubmissionsWithoutSignalsMerge` persists on RX 570 (otherwise `REIMS_VGPU_GROUPED=1` falls back to 1 `vkQueueSubmit` per batch and saturates the `metal2vulkan` scheduler thread).
- Added `view_render_direct=1` in `live.conf` to avoid ~2,400/s Liquid Glass `A8Unorm -> R8Unorm` render shadow copies.
- **Do NOT enable** `ShadowCopyBackDispatchFaster`, `ShadowCopyInDispatchFaster`, or `RowCopiesDispatchFaster` on RADV Polaris 10 — measured regression (`42.6 -> 38.1 fps`; RADV native DMA copy commands are faster than compute-shader copies on Polaris).

### 4. `expo-device-hub@0.26.1` Intel x86_64 Build Fix
Included in `patches/macbox-rx570-t3hub.patch` for `src/guest/bin/build-serve-sim-x86.sh`:
- Patches all `Sources/CoreDeviceShim/*.S` files (including `CoreDeviceDisplayStateTrampoline.S`) with x86_64 local jump thunks.
- Updates `H264Encoder.swift` regex to match both `returning: nil` and `returning: .failed`.

### 5. VM Sizing & Unified Simlock Gateway
- `12 vCPU / 24 GiB RAM` (`vm.max_map_count = 2097152` supports up to `24G` = `1,654,784` maps).
- Simlock Gateway listens on `0.0.0.0:4701`, restricted via `systemd/simlock-port-firewall.sh` to `lo` and `docker0` (`172.17.0.0/16`).
- `macbox` guest reaches host gateway at `ws://<HOST_LAN_IP>:4701` (`passt` host alias).
- Warm pools: 1x `Pixel 9` (Android 35) + 1x `iPhone 17 Pro (1x)` (iOS 26.5, slim mode).

## Measured Benchmarks (RX 570 8GB, Mesa 26.2.4, macOS 26.7.3, iOS 26.5)

| Benchmark | Before (Defaults / SW) | After (RX 570 Tuned) | Delta |
|---|---|---|---|
| **VideoToolbox H.264 720p (60 frames)** | CPU SW encode | **VA-API HW** (`0.25 ms` copy + `8.66 ms` enc, `115.5 fps` backend) | `UsingHardwareAcceleratedVideoEncoder=1` |
| **VideoToolbox HEVC 720p (60 frames)** | CPU SW encode | **VA-API HW** (`0.26 ms` copy + `6.68 ms` enc, `149.8 fps` backend) | `UsingHardwareAcceleratedVideoEncoder=1` |
| **Live iOS 26.5 Sim Recording (`VTEncoderXPCService`)** | ~615 MB RSS / ~75% CPU | **9.1 MB RSS / 0.0% CPU** (VA-API HEVC 402x874) | **67x less RAM, 0% CPU** |
| **`GlassBench` 1x (`402x874`) Liquid Glass FPS** | **27.3 fps** (`p50 36.5 ms`, `p99 50.4 ms`) | **45.3–47.4 fps** (`p50 20.8–21.6 ms`, `p99 25.7–27.9 ms`) | **+66% to +73% FPS, -41% p50** |
| **Simlock iOS Capacity / Warm Open** | 4 concurrent / cold boot | **6 concurrent (20 GiB budget)** / **~6s warm open** | Ready for multi-agent |

## Hardware Limits & Architectural Alternatives (Verified via Mesa/RADV & Community Research)

### True Polaris 10 (`gfx803`) Limits under `reims-vgpu` + RADV
Verified via `vulkaninfo` (including `RADV_PERFTEST=hic`) on Mesa 26.2.4:
1. **No `VK_EXT_host_image_copy`** — RADV `addrlib` only enables HIC on GFX10+ (experimental GFX9), never GFX8/Polaris. Therefore `surface_coherent` cannot perform host trap sync (`coherent false/false`), though all other `MACBOX_COHERENT=on` pipeline switches work and deliver the +66–73% FPS gain.
2. **No `VK_EXT_fragment_shader_interlock` / `VK_EXT_rasterization_order_attachment_access`** — Polaris 10 ISA lacks hardware pixel interlock (requires Vega/GFX9 or RDNA2+).
3. **No `VK_EXT_image_drm_format_modifier`** — RADV exposes modifiers only on GFX9+.

### Two Ways to Push Higher on the Exact Same Hardware (Architectural Trade-offs)
1. **L1 Bare-Metal KVM (Eliminate Nested KVM)**
   - Currently `macbox` runs inside Proxmox VM `workstation` (L2 nested AMD-V KVM on Threadripper PRO 3945WX, `kvm_amd.avic=N`).
   - Running `macbox` on L1 bare-metal Linux removes nested VM-exit / NPT overhead on `apple-gfx-pci` doorbells and IRQs.
2. **Direct VFIO RX 570 Passthrough to a Proxmox macOS VM (Native Metal)**
   - Confirmed directly inside macOS Tahoe `26.7.3 (25G342)`: `/System/Library/Extensions/AMDRadeonX4000.kext` (`AMDEllesmereGraphicsAccelerator`) and `AMD9500Controller.kext` still list PCI ID **`0x67DF1002`** (RX 570/580) alongside `AMDMTLBronzeDriver.bundle` and `AMDRadeonVADriver2.bundle`.
   - With Proxmox VFIO (`proxmox/rx570-4100.rom`), `MacPro7,1` SMBIOS, `WhateverGreen` (handling Tahoe connector-patch quirks) / OCLP 3.0+, `vendor-reset` (Polaris reset bug), and an HDMI dummy plug, RX 570 achieves **~95–100% native Metal** with zero Metal→Vulkan overhead.
   - **Trade-off**: Exclusively binds RX 570 to macOS — `workstation` Linux loses RX 570 for simultaneous ROCm 10.1 / Blender HIP / Android Vulkan. Keep `reims-vgpu` (`macbox`) whenever GPU sharing with Linux is required.
