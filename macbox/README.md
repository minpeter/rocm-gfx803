# macOS Tahoe (`macbox` / `reims-vgpu`) + Simlock on Shared RX 570 (`gfx803`)

Production configuration, pinned upstream patches, and verified benchmarks for running **macOS Tahoe 26.7.3 (`25G342`, x86_64)** + **Xcode 26.6** + **iOS 26.5 Simulator Pool** + **Unified Simlock Gateway (`0.8.0`: Android 35 + iOS 26.5)** alongside Linux ROCm 10.1 / Blender Cycles HIP on a single shared **PowerColor AMD RX 570 8GB (Polaris 10 / `gfx803`)** inside Proxmox VE VM `workstation` (Ubuntu 26.04.1 LTS, Linux `7.0.0-44-generic`, 24 vCPU on Threadripper PRO 3945WX, 128 GiB RAM).

## Contents

```text
macbox/
├── README.md                                  # Active pinned upstream stack, reliability/performance fixes, benchmarks, hardware limits, and runbook
├── patches/
│   ├── macbox-rx570-t3hub.patch               # Diff on 0xdaniell/macbox (5fbe5f5): pinned upstream build, macbox.slice, discard=ignore, expo-device-hub 0.26.1
│   ├── reims-vgpu-linux70-shmem.patch         # Allow Linux >= 6.13 when shmem_enabled AND all per-size hugepages-*/shmem_enabled mTHP knobs are disabled
│   ├── reims-vgpu-pool-release-delay-120s.patch # pool.rs: HEADROOM=128 MiB (8x16 MiB) + RELEASE_DELAY=120s to eliminate KVM memslot thrashing
│   ├── qemu-linux70-no-collapse.patch         # Skip MADV_COLLAPSE on Linux < 7.2 (#ifdef CONFIG_LINUX) + full shmem THP/mTHP guard (reims-vgpu#185)
│   ├── qemu-usb-kbd-ignore-idle.patch         # Port usb-kbd.x-ignore-idle=on to upstream qemu-reims-vgpu (eliminates 40-113% AppleUserHIDDrivers CPU)
│   └── patch-vtwait-25g342.py                 # [Legacy Archive Only] OpenCore VtWaitPatch.kext patcher for old apple-gfx-pci (-macbox) builds
├── config/
│   ├── macbox.env                             # Active host config: 12 vCPU / 16 GiB / macbox.slice / discard=ignore
│   ├── vm.toml                                # Active VM config (MESA_VK_ENABLE_SUBMIT_THREAD=1, usb-kbd.x-ignore-idle=on)
│   ├── simlock-host-android.template.json     # Host ~/.simlock/config.json template (workstation-android, Pixel 9 API 35, 60 fps / 6000 kbps)
│   └── live.conf                              # [Legacy Archive Only] Old -macbox RADV live switches (unused on --upstream)
├── guest/
│   ├── simlock-worker-launch.sh               # Guest LaunchAgent preflight (true monotonic 90s iOS runtime wait + PID-verified safe stale lock cleanup)
│   ├── simlock-config.template.json           # Guest ~/.simlock/config.json template (8000 kbps, 60 fps, maxDimension 1800, 1x slim warmPool)
│   ├── trim-desktop-overhead.sh               # Guest desktop trim (4K Aerial -> Black.png, animations/Siri/SoftwareUpdate off, sudo -n safe)
│   └── com.callstack.simlock.worker.plist     # Guest LaunchAgent plist referencing simlock-worker-launch.sh
└── systemd/
    ├── macbox.slice                           # /etc/systemd/system/macbox.slice (top-level CPUWeight=400, IOWeight=500, MemoryLow=18G vs user.slice=100)
    ├── 99-macbox.conf                         # /etc/sysctl.d/99-macbox.conf (vm.max_map_count=2097152)
    ├── macbox.service                         # ~/.config/systemd/user/macbox.service (90s Docker readiness loop + 300s graceful stop)
    ├── android-gpu-desktop.service            # ~/.config/systemd/user/android-gpu-desktop.service (headless sway + rootless Xwayland :20 on renderD128)
    ├── mac-sim-idle.service                   # ~/.config/systemd/user/mac-sim-idle.service (shut down idle pool simulators after 15m, SSH master safe)
    ├── mac-sim-idle.timer                     # ~/.config/systemd/user/mac-sim-idle.timer (every 5m trigger for mac-sim-idle.service)
    ├── com.callstack.simlock.gateway.service.template   # Template for host ~/.config/systemd/user/com.callstack.simlock.gateway.service
    ├── com.callstack.simlock.worker.service.template    # Template for host ~/.config/systemd/user/com.callstack.simlock.worker.service
    ├── com.callstack.simlock.worker-kvm.conf.template   # Drop-in template for worker.service.d/kvm.conf (`sg kvm` ExecStart override for /dev/kvm)
    ├── udmabuf-tmpfiles.conf                  # /etc/tmpfiles.d/udmabuf.conf (reboot-persistent list_limit=16384, size_limit_mb=1024 for CONFIG_UDMABUF=y)
    ├── simlock-port-firewall.sh               # /usr/local/sbin/simlock-port-firewall.sh (iptables -w 5, crash-safe atomic swap, IPv4 lo+docker0, IPv6 lo)
    └── simlock-port-firewall.service          # /etc/systemd/system/simlock-port-firewall.service (Before=docker.service)
```

---

## Active Production Architecture (Pinned Upstream Reims + Polaris 10)

### 1. Pinned Upstream `reims-vgpu` + `metal2vulkan` + `qemu-reims-vgpu`
- **Pinned Base Commits**:
  - `reims-vgpu`: `bef77deafdf4d057a06133743fbb872c180395e0` (pinned via `UPSTREAM_REIMS_REF` in `minpeter/macbox/src/versions.env`; `--latest` optionally floats to `master`).
  - `metal2vulkan`: `fc9c99916d18c502a47df65394274e8531c3d413` (locked via `reims-vgpu/Cargo.lock`).
  - `qemu-reims-vgpu` submodule: `b057a987fe` (with `upstream-qemu/` patches auto-applied by `build-reims.sh --upstream`).
  - **Forks**: [`minpeter/macbox`](https://github.com/minpeter/macbox) (`rx570-polaris`), [`minpeter/reims-vgpu`](https://github.com/minpeter/reims-vgpu) (`rx570-linux70`), [`minpeter/qemu-reims-vgpu`](https://github.com/minpeter/qemu-reims-vgpu) (`rx570-linux70`), [`minpeter/metal2vulkan`](https://github.com/minpeter/metal2vulkan).
- **Why Upstream Replaced Legacy `-macbox` (`7198fe60`)**:
  - Completely eliminated the 4×4 colored blocky noise and purple wallpaper corruption on iOS 26.5 Liquid Glass wallpapers (2× zoom verified: `0` blocks, `0` speckles).
  - Native `XR10` wide-color support and native VA-API hardware VideoToolbox built directly into `ReimsGraphics.kext` (no `REIMS_VGPU_NON_APPLE_GPU`, no `VtWaitPatch.kext`, no `live.conf` required or read on `--upstream`).

### 2. Linux 7.0 AMD `udmabuf` Safety Invariant (`reims-vgpu#185`)
- On Linux 6.11–7.1 (before kernel commit `5bf888673e0d`), `udmabuf` over 2 MiB or mTHP shmem folios produces malformed scatterlists on AMD GPUs, causing silent guest RAM corruption / APFS panics.
- Upstream QEMU called `MADV_COLLAPSE` even when `shmem_enabled=[never]`.
- Our two hardened patches enforce the safety invariant cleanly on Ubuntu 26.04 Linux 7.0:
  1. [`patches/qemu-linux70-no-collapse.patch`](patches/qemu-linux70-no-collapse.patch): skips `MADV_COLLAPSE` on Linux `< 7.2` (guarded by `#ifdef CONFIG_LINUX`), verified live via `ShmemPmdMapped: 0 kB`, and verifies **both** top-level `/sys/kernel/mm/transparent_hugepage/shmem_enabled` (`[never]`/`[deny]`) **and** every per-size `/sys/kernel/mm/transparent_hugepage/hugepages-*/shmem_enabled` (`[never]`/`[deny]`/`[inherit]`) before allowing Linux `>= 6.13`.
  2. [`patches/reims-vgpu-linux70-shmem.patch`](patches/reims-vgpu-linux70-shmem.patch): matching top-level + per-size mTHP verification in `crates/reims-ctl/src/runtime.rs` with actionable diagnostics.

### 3. CPU, Memory, Storage & Pool Optimizations
1. **True Cgroup v2 Contention Isolation (`systemd/macbox.slice`)**:
   - Docker containers default to `/system.slice/docker-*.scope`. Because `/system.slice` (`cpu.weight=100`) and `/user.slice` (`cpu.weight=100`, where Blender/builds/Android run) are top-level siblings, `--cpu-shares 4096` alone could not out-prioritize `user.slice`.
   - Placing the `macbox` container in top-level **`--cgroup-parent macbox.slice`** (`CPUWeight=400`, `IOWeight=500`, `MemoryLow=18G`) gives macOS a true **4:1 (`80%`)** scheduling share against `user.slice` alone (or `400/600 ≈ 67%` if `system.slice` is also saturated) and protects QEMU's preallocated memfd RAM from host swap eviction (`memory.swap.current=0`).
2. **Right-Sized Guest RAM (`24 GiB` → `16 GiB`)**:
   - macOS has no balloon driver, so preallocated `24 GiB` memfd held `24.35 GiB` PSS permanently even while macOS left `21+ GiB` unused and the host swapped `9.9 GiB`.
   - Right-sizing to **`16 GiB`** (`MACBOX_MEMORY=16G`, `16.13–16.34 GiB` PSS) immediately returns **~8 GiB** to the host while keeping **`13.3 GiB / 16.0 GiB` (83%)** available inside macOS with a warm iOS 26.5 simulator running (`0` throttled pages, `0 B` swap, pressure normal).
3. **Zero Idle USB HID Polling (`patches/qemu-usb-kbd-ignore-idle.patch`)**:
   - Ports `-global usb-kbd.x-ignore-idle=on` to upstream `qemu-reims-vgpu` (`hw/usb/dev-hid.c`), dropping guest `com.apple.AppleUserHIDDrivers` from **40–113% CPU → `0.0%` CPU**.
4. **KVM Memslot Pool Hysteresis (`patches/reims-vgpu-pool-release-delay-120s.patch`)**:
   - Raises Shared pool `HEADROOM` from `64 MiB` → **`128 MiB`** (8 × 16 MiB pieces) and `RELEASE_DELAY` from `5 s` → **`120 s`** in `crates/reims-vgpu/src/pool.rs`, cutting KVM memslot churn from **334 mapped / 327 returned** (29 min) → **13 mapped / 0 returned** (boot + full `GlassBench`).
5. **NVMe TRIM Stall Avoidance (`MACBOX_DISK_DISCARD=ignore`)**:
   - Upstream `reims-vgpu/docs/qemu.md` documented 7.7–13.7 s NVMe write stall waves triggered by `discard=unmap` TRIM bursts on `qcow2`. Overriding `-set drive.disk.discard=ignore` with `cache=none` eliminates TRIM stall waves during CoreSimulator boot/clones.
6. **Guest Desktop Trimming (`guest/trim-desktop-overhead.sh`)**:
   - Replaces macOS Tahoe's animated 4K Aerial desktop wallpaper (`3840×2160` NV12 `NoModifier` copies) with static `Black.png` (`4k_nomod=0`, `WindowServer 0.2% CPU`), removes the legacy SW-encoder stream throttle LaunchAgent, and disables desktop animations, Siri, crash dialogs, and `SoftwareUpdate` background checks (`sudo -n` safe).
7. **60 fps Hardware VA-API Streaming (`guest/simlock-config.template.json`)**:
   - RX 570 VA-API encodes **3,341 consecutive GPU-written frames at `0.946 ms` avg** (`0` CPU uploads).
   - `macbox-ios` streams at **`60 fps / 8000 kbps / maxDimension 1800`** (native `402×874` on default `1x` slim warmPool, and native `804×1748` Retina when leasing `iPhone 17 Pro (2x)` on demand).
   - `workstation-android` streams at **`60 fps / 6000 kbps / maxDimension 1200`**.
8. **Host & Guest Reliability Hardening**:
   - `systemd/udmabuf-tmpfiles.conf`: persists `list_limit=16384`, `size_limit_mb=1024` for built-in `CONFIG_UDMABUF=y`.
   - `systemd/simlock-port-firewall.sh`: uses `iptables -w 5` / `ip6tables -w 5` with crash-safe atomic `SIMLOCK-4701-TMP` swap (`IPv4 lo + docker0`, `IPv6 lo` only), ordered `Before=docker.service`.
   - `guest/simlock-worker-launch.sh`: true monotonic 90s CoreSimulator iOS runtime wait + PID-cmdline-verified, grep-self-match-free stale lock cleanup.
   - `expo-device-hub@0.26.1` Intel x86_64 fix included in `patches/macbox-rx570-t3hub.patch`.

---

## Verified Benchmarks (Shared RX 570 8GB, Mesa 26.2.4 in `macbox:run` / host Mesa 26.0.8, macOS 26.7.3, iOS 26.5)

### Active Production Stack (`qemu/20261127-083913-33f670938-upstream`, Pinned `bef77deaf` + `fc9c9991`)

| Metric | Stock `bef77deaf` Baseline | Tuned Production Stack | Verified Result |
|---|---|---|---|
| **Cold Boot to SSH** | ~31–52 s | **`14 s`** | **~2–3× faster boot** |
| **Host Cgroup v2 Placement** | `/system.slice/docker-*.scope` (`100` vs `user.slice 100`) | **`/macbox.slice/docker-*.scope`** (`CPUWeight=400`, `IOWeight=500`, `MemoryLow=18G`) | **True 4:1 CPU weight vs `user.slice`** |
| **QEMU Host Memory (PSS)** | `24.35 GiB` (`24 GiB` prealloc) | **`16.13–16.34 GiB`** (`16 GiB` prealloc, **`13.3 GiB / 16.0 GiB`** available in guest) | **~8 GiB RAM returned to host** |
| **Linux 7.0 `udmabuf` Safety** | `ShmemPmdMapped: 0` (top-level check only) | **`ShmemPmdMapped: 0 kB`** (top-level + all `hugepages-*/shmem_enabled` mTHP verified) | **0 panics, 0 `gpuRestart`** |
| **Guest Idle `AppleUserHIDDrivers` CPU** | **40–113% CPU** (24 ms empty HID polls) | **`0.0% CPU`** (`0:00.61` cumulative) | **~1 full vCPU saved** |
| **KVM Memslot Churn (`pool mapped/back`)** | **334 / 327** (29 min, `64 MiB / 5s`) | **`13 / 0`** (boot + bench) / **`40 / 26`** (12.5m incl. post-120s cooldown) | **Burst thrashing eliminated** |
| **4K Aerial Wallpaper `NoModifier` Copies** | Active (`3840×2160` NV12 copies) | **`0`** (`WindowServer 0.2% CPU`) | **Static `Black.png` desktop** |
| **`GlassBench` 1x (`402×874`) FPS** | 5–12 fps (heavy load) | **`27.1 fps`** (`p50 35.7 ms`, `p99 57.6 ms`, `max 65.0 ms`, `gt100ms=0`, host load `12–15`) | **Smooth, zero >100 ms stalls** |
| **Native `ReimsGraphics.kext` VA-API Encode** | `30 fps / 6000 kbps / maxDim 900` | **`60 fps / 8000 kbps / maxDim 1800`** (`3,341` GPU frames @ **`0.946 ms`** avg, `0` CPU uploads) | **2× frame cadence, native 1x & 2x** |

> **Note on `MESA_VK_ENABLE_SUBMIT_THREAD=1`**: Offloads `amdgpu_cs_ioctl` off `m2v-submit` onto Mesa's submit thread (useful for reducing submission-thread stalls; whole-QEMU CPU remains the authoritative total metric).
> **Note on `2x` Retina (`804×1748`)**: Polaris 10 reports `float16=false` and lacks `VK_EXT_fragment_shader_interlock`, so `1x` (`402×874`) stays the default warmPool target while `iPhone 17 Pro (2x)` remains registered in CoreSimulator/Simlock for on-demand native Retina (`maxDimension: 1800`) inspection.

---

## Hardware Limits & Architectural Ceilings (Verified on Polaris 10 `gfx803`)

1. **No `VK_EXT_host_image_copy`, `VK_EXT_fragment_shader_interlock`, or `VK_EXT_image_drm_format_modifier`** in Mesa RADV on GFX8/Polaris (`float16=false`, 256 MiB visible VRAM BAR).
2. **L2 Nested KVM, `+invtsc` Enabled, and 4 KiB NPT Pages on Linux 7.0**:
   - **`+invtsc` is enabled end-to-end** on Proxmox VE (`../proxmox/pve-cpu-models.conf` / `qm set 1053 --cpu custom-host-invtsc`), exposing `nonstop_tsc` to L1 Ubuntu (`workstation`) and `TSCI` to L2 macOS XNU (`macbox`), and reducing nested `qemu.log` `invtsc` warnings from **`12 → 0`**.
   - **`kvm_amd.avic=N` remains intentionally off** on the Zen 2 Proxmox host for nested KVM interrupt stability.
   - **4 KiB memfd NPT on Linux `< 7.2`**: Staying on Ubuntu's Linux `7.0` kernel (keeping ROCm KFD / Proxmox stability) skips `MADV_COLLAPSE` until an official Ubuntu kernel `>= 7.2` (or distro backport of `5bf888673e0d`, tracked in `rocm-gfx803#1`) arrives, at which point 2 MiB huge pages resume automatically without code changes (+10–15% nested NPT efficiency).
   - Exclusive VFIO RX 570 passthrough to macOS (native `AMDRadeonX4000.kext` `0x67DF1002`) would give ~95–100% native Metal, but forfeits simultaneous Linux ROCm 10.1 / Blender HIP / Android Vulkan sharing.

### Verified Concurrency Ceiling & `slim` vs `full` Mode

Measured on **12C/24T Threadripper PRO 3945WX + RX 570 8GB**:

- **Bottleneck order**:
  1. **CPU** (12 physical cores + nested L2 KVM + `metal2vulkan` command translation) is the **#1 bottleneck**.
  2. **RX 570 VCE H.264 hardware encoder** at 60 fps is the **#2 bottleneck** under multi-stream load.
  3. **RAM** (`12.5–13.6 GiB / 16 GiB` free inside the macOS guest) and **VRAM** (`~0.85 GiB / 8 GiB` used) are **NOT** bottlenecks.

| Workload | Verified Practical Concurrency |
|---|---|
| iOS `slim` 1x (`402×874`) | **3–4** simulators |
| iOS `full` 1x (`402×874`) | **2–3** simulators |
| iOS 3x Retina | **1–2** simulators |
| Android Pixel 9 API 35 (`-gpu host`) | **4–6** emulators |
| Combined iOS + Android | **5–6** total devices |

- **`slim` vs `full` mode**: `slim` mode intentionally disables `widgets` (`com.apple.chronod`) to cut background Simulator CPU overhead. Blank home-screen widget boxes in `slim` mode are **expected behavior**, not a GPU or `reims-vgpu` rendering bug; switching a simulator to `full` mode restores Maps/Calendar widgets.

---

## Host Android GPU Acceleration & Simlock Gateway/Worker

In addition to `macbox.service`, the `workstation` host runs the unified Simlock gateway (`0.8.0`), Android worker, GPU-accelerated headless Xwayland display, and idle simulator reaper as user systemd units:

- **`systemd/android-gpu-desktop.service`** (optional, for GPU-accelerated Android emulators): Invokes a user-provided local launcher script at `%h/.local/bin/android-gpu-desktop` (not shipped in this repository) that starts a headless `sway` compositor on `/dev/dri/renderD128` (`WLR_BACKENDS=headless`, `WLR_RENDERER=gles2`, `WLR_DRM_DEVICES=/dev/dri/renderD128`) with a rootless `Xwayland :20` display so Android emulators launched with `DISPLAY=:20 -gpu host` render on the RX 570 instead of silently falling back to CPU software rendering (without touching any physical monitor). Skip this unit if you only run `macbox` / iOS simulators; to use it, install your launcher script to `~/.local/bin/android-gpu-desktop` (`chmod 0755`) so it exports the `WLR_*` variables above and execs `sway` with a minimal headless config (`xwayland enable` + `Xwayland :20`), then enable the user unit.
- **`systemd/mac-sim-idle.service` + `systemd/mac-sim-idle.timer`**: Fires every 5 minutes and shuts down idle `mac-sim` pool simulators after `MAC_SIM_IDLE_MINUTES=15` (`MAC_SIM_SSH_MASTER=no` ensures systemd never tears down an active SSH ControlMaster shared by agent commands).
- **`systemd/com.callstack.simlock.gateway.service.template`** & **`systemd/com.callstack.simlock.worker.service.template`**: Clean user unit templates for the host Simlock gateway (`ws://127.0.0.1:4701`) and `workstation-android` worker (replace `<NODE_BIN_DIR>` with your host Node.js binary directory, and configure `config/simlock-host-android.template.json` with `/home/<USER>` and `<SIMLOCK_WORKER_TOKEN>` replaced).
- **`systemd/com.callstack.simlock.worker-kvm.conf.template`**: Drop-in (`~/.config/systemd/user/com.callstack.simlock.worker.service.d/kvm.conf`) wrapping `ExecStart` with `/usr/bin/sg kvm -c ...` (using the same `<NODE_BIN_DIR>` placeholder) so Android emulators always inherit `/dev/kvm` access even if the `systemd --user` instance started before adding the user to the `kvm` group.

---

## Troubleshooting: Shared RX 570 GPU Reset / RADV IOSurface Stride Corruption

Because the RX 570 (`gfx803`) is shared simultaneously with Linux Vulkan and ROCm KFD workloads, an external heavy GPU workload (such as `spirula`, `brush_app`, or a misbehaving compute/Vulkan shader) can occasionally trigger an `amdgpu ring gfx` timeout and BACO GPU reset.

- **Symptoms**: After an `amdgpu` GPU reset, the already-running `reims-vgpu` / Mesa RADV `POLARIS10` context inside `macbox` can exhibit scanline-corrupted IOSurface stride output and Simlock streaming/command timeouts.
- **Recovery**: Restart `macbox` cleanly once the GPU reset completes so `reims-vgpu` recreates its Vulkan device and IOSurface pool:
  ```bash
  systemctl --user restart macbox.service
  ```

---

## Coexisting with ROCm Compute (`ring gfx timeout` / BACO Guard)

When `macbox` (`qemu-system-x86` running `reims-vgpu` + VA-API H.264 VCE streaming) shares a single 8 GiB RX 570 (`gfx803`) with Linux ROCm KFD compute jobs, unguarded VRAM spikes trigger a hard Polaris BACO reset failure cascade:

1. **Failure Cascade**:
   - Active `qemu-system-x86` vGPU + VCE hardware encode context holds live Vulkan/VA-API buffers alongside a ROCm compute job allocating **`>4.5 GiB` VRAM** (for example, materialized `O(L²)` math SDPA).
   - Memory/command-queue contention stalls the graphics ring: `amdgpu: ring gfx timeout`.
   - `amdgpu` attempts a BACO GPU reset while VCE is active: `suspend of IP block <vce_v3_0> failed -22`.
   - Post-reset ring bring-up fails: `IB test failed on gfx (-110)`, wedging the GPU until a host reboot / PCI reset.
2. **Pre-Flight Contention Check (`gfx803 guard`)**:
   - Before launching heavy ROCm compute or benchmarks on a shared workstation, run `gfx803 guard` to detect active GPU contenders (`qemu-system-x86` / `macbox`, active VCE/Vulkan clients, and current VRAM headroom) before submitting KFD queues:
     ```bash
     gfx803 guard
     ```
   - If a heavy multi-GiB compute run is needed while `macbox` is active, pause or stop `macbox.service` first (`systemctl --user stop macbox.service`) so VCE (`vce_v3_0`) is completely idle before saturating VRAM.
3. **Eliminating Attention VRAM Spikes (`GFX803_SDPA_AUTOLOAD=1`)**:
   - Standard PyTorch math SDPA materializes the full `O(L²)` attention matrix (`4,936 MiB` at `L=8192`), which single-handedly crosses the `>4.5 GiB` danger threshold on an 8 GiB shared Polaris card.
   - Enabling our native HIP Wave64 FlashAttention-2 forward kernel via **`GFX803_SDPA_AUTOLOAD=1`** cuts `L=8192` SDPA VRAM from **`4,936 MiB → 16 MiB`** (308× reduction), keeping shared-GPU compute comfortably inside safe VRAM headroom alongside `macbox`:
     ```bash
     GFX803_SDPA_AUTOLOAD=1 ./rocm/rocm-run python3 your_workload.py
     ```

---

## Quick Reproduction Runbook (Active Pinned Upstream Stack)

```bash
# 1. Clone our rx570-polaris fork of macbox (or apply patches/macbox-rx570-t3hub.patch to 0xdaniell/macbox@5fbe5f5)
git clone -b rx570-polaris https://github.com/minpeter/macbox.git ~/github.com/0xdaniell/macbox

# 2. Install host kernel limits (vm.max_map_count + built-in udmabuf tmpfiles)
sudo install -m 0644 macbox/systemd/99-macbox.conf /etc/sysctl.d/99-macbox.conf
sudo sysctl --system
sudo install -m 0644 macbox/systemd/udmabuf-tmpfiles.conf /etc/tmpfiles.d/udmabuf.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/udmabuf.conf

# 3. Install top-level cgroup v2 slice (CPUWeight=400 vs user.slice=100, MemoryLow=18G)
sudo install -m 0644 macbox/systemd/macbox.slice /etc/systemd/system/macbox.slice
sudo systemctl daemon-reload && sudo systemctl start macbox.slice

# 4. Install host firewall (TCP 4701 -> IPv4 lo+docker0, IPv6 lo) & user systemd service
sudo install -m 0755 macbox/systemd/simlock-port-firewall.sh /usr/local/sbin/simlock-port-firewall.sh
sudo install -m 0644 macbox/systemd/simlock-port-firewall.service /etc/systemd/system/simlock-port-firewall.service
sudo systemctl daemon-reload && sudo systemctl enable --now simlock-port-firewall.service

install -Dm 0644 macbox/config/macbox.env ~/.config/macbox/macbox.env
~/github.com/0xdaniell/macbox/macbox init   # creates run/mac, SSH key, and ~/.ssh/config entry (keeps macbox.env)
install -Dm 0644 macbox/systemd/macbox.service ~/.config/systemd/user/macbox.service
systemctl --user daemon-reload && systemctl --user enable macbox.service

# 5. Build pinned upstream Reims (bef77deaf + metal2vulkan fc9c9991 + upstream-{reims,qemu} patches), create & start VM
~/github.com/0xdaniell/macbox/macbox build --upstream
~/github.com/0xdaniell/macbox/macbox create
~/github.com/0xdaniell/macbox/macbox up
# After initial macOS installation completes, switch system disk from AHCI to NVMe:
# ~/github.com/0xdaniell/macbox/macbox down && ~/github.com/0xdaniell/macbox/macbox disk nvme && ~/github.com/0xdaniell/macbox/macbox up

# 6. Inside macOS guest: trim 4K Aerial wallpaper / desktop bloat & install Simlock worker LaunchAgent
scp macbox/guest/trim-desktop-overhead.sh macbox:~/.local/bin/trim-desktop-overhead.sh
scp macbox/guest/simlock-worker-launch.sh macbox:~/.local/bin/simlock-worker-launch.sh
scp macbox/guest/com.callstack.simlock.worker.plist macbox:~/Library/LaunchAgents/com.callstack.simlock.worker.plist
# Copy macbox/guest/simlock-config.template.json to ~/.simlock/config.json and replace <HOST_LAN_IP> and <SIMLOCK_WORKER_TOKEN>
ssh macbox 'chmod 0755 ~/.local/bin/trim-desktop-overhead.sh ~/.local/bin/simlock-worker-launch.sh \
  && ~/.local/bin/trim-desktop-overhead.sh \
  && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.callstack.simlock.worker.plist'
```

---

## Legacy Archive Reference (`7198fe60-macbox` Build — Superseded)

The files `patches/patch-vtwait-25g342.py` and `config/live.conf` are kept **for historical reference only** for the superseded `0xdaniell/macbox` `2026-11-09` (`reims-vgpu 7198fe60` + `apple-gfx-pci`) build, which required `REIMS_VGPU_NON_APPLE_GPU = "families,tile,imageblocks,rog,xr10"` and OpenCore `VtWaitPatch.kext` slot #2 patching for macOS `25G342` (`dyld_shared_cache_x86_64h` offset `0x15481000`, SHA-256 `6974c5ec449c3b240640455766a669be340dc280a23708efa4dc0bf303d335ee`). None of those legacy workarounds are active or needed on the current `--upstream` (`ReimsGraphics.kext`) production stack.
