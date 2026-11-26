# llm-lab-rx570-archive

Archive of custom RX 570 (`gfx803` / Polaris 10) driver/runtime patches, scripts, benchmarks, and system configuration from Proxmox VM `llm-lab` (VM 130, `<LAN_IP>`, Ubuntu 24.04) prior to retiring VM 130 and consolidating the RX 570 GPU into `workstation` (VM 1053).

## Contents

| Path | Description |
| --- | --- |
| `rocr-src10-gfx803/rocm-systems-gfx803.patch` | Custom 18-file patch (+608/-112) against `ROCm/rocm-systems` (`7da43026e4`) enabling ROCm 10.1 (`rocclr` + `rocr-runtime` / `libhsakmt`) on `gfx803` |
| `rocr-src10-gfx803/UPSTREAM.txt` | Exact upstream git commits for `ROCm/rocm-systems`, `ROCm/ROCR-Runtime`, and `Schaka/rocm-gfx803` |
| `blender-gfx803/` | Blender Cycles HIP-on-gfx803 shim (`shim/hipshim.c`), build/setup scripts (`build-rocr10.sh`, `setup-rocm.sh`, `blender-gfx803`, `rocm10-chroot`, kernel tools), tests, and benchmark README |
| `torch-gfx803/` | PyTorch-on-gfx803 custom ops (`gfx803_ops/`), model patches (`Hunyuan3D-2.1`, `TripoSG`, `TripoSR`, `InstantMesh`, `idol-sdk`), bakeoff & runner scripts, and `work-scripts/` |
| `patches/` | Local patches from `ik_llama.cpp`, `llama.cpp-dg` (+ `dg-readout.cpp`), `llama.cpp-decision2` (commit `c9f597487`), `decision-index`, plus `REPOS.txt` commit inventory |
| `bin/` | Benchmark, evaluation, quantization, and model download scripts from `~/bin` |
| `misc/` | `bw/stream.c`, `kb360/*.py`, `maru60-coupon/render.py`, `blender-bench/` scripts & results |
| `system/` | `llama-server.service`, `llama-server-8b.service`, shell rc files, Proxmox VM 130 config (`pve-vm-130.conf`), PVE VFIO modprobe config (`pve-modprobe.conf`), RX 570 VBIOS (`rx570-4100.rom`), and `models-inventory.txt` |

## Reproducing RX 570 (`gfx803`) Passthrough on Proxmox VE

1. **PVE Host VFIO** (already configured on `pve` `<PROXMOX_HOST_IP>`, see `system/pve-modprobe.conf`):
   - `options vfio-pci ids=1002:67df,1002:aaf0 disable_vga=1`
   - VBIOS stored at `/usr/share/kvm/rx570-4100.rom` (also archived in `system/rx570-4100.rom`).
2. **Proxmox VM Config (CRITICAL for ROCm KFD AtomicOps)**:
   - Use `machine: q35`
   - Pass **function `.0` only** (do **not** pass HDMI audio `.1` multifunction) with `pcie=1`:
     ```
     hostpci0: 0000:41:00.0,pcie=1,romfile=rx570-4100.rom
     ```
   - QEMU enables PCIe Root Port AtomicOps completer only for single-function devices; otherwise KFD rejects the GPU with `PCI rejects atomics`.
3. **Guest OS Requirements**:
   - `linux-firmware` (provides `/lib/firmware/amdgpu/polaris10_*.bin*`), `amdgpu` kernel module, `mesa-vulkan-drivers`
   - User in `render` and `video` groups (`sudo usermod -aG render,video $USER`)

## Not Archived (Large / Redownloadable Artifacts)

- `~/models` (~698 GB of GGUF weights — full file listing recorded in `system/models-inventory.txt`)
- `~/rocm6`, `~/rocm7`, `~/rocm10` rootfs chroots, Python `.venv*`, `~/torch-gfx803/weights`, `~/.cache`
- `/opt/resolve`, `/opt/rocm-6.4.4`
