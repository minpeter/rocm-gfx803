# rocm-gfx803

Unified repository for AMD Polaris (`gfx803` / PowerColor RX 570 8GB) across:
- ROCm 6.4.4 host & ROCm 10.1 (`r800` addrlib) runtime patches
- Blender Cycles HIP (5.2.2 LTS zero-wrapper COV4 setup)
- PyTorch 3D inference ops/patches
- Native zero-PyTorch ROCm HIP 3DGS / 2DGS trainer (`3dgs-hip/`)
- Korean ASR OpenAI-compatible server + Triton wave64 engine & 17-model 8GB STT bakeoff (`asr/`)
- `macbox` / `reims-vgpu` macOS Tahoe + VA-API VideoToolbox + Android GPU headless Xwayland + Simlock (`macbox/`)
- Proxmox VE VFIO passthrough & VM 1053 (`workstation`) `+invtsc` config (`proxmox/`)
- Retired `llm-lab` VM archive (`llm-lab-archive/`)

## Structure

```text
rocm-gfx803/
├── rocm/             # Host ROCm 6.4.4 (Ubuntu 26.04 fixes), ROCm 7.1 coexistence, ROCm 10.1 18-file patch (+608/-112), build-rocr10.sh
├── blender/          # Blender Cycles HIP on gfx803 (llm-lab wrapper + workstation-5.2/ zero-wrapper $ORIGIN/lib COV4 setup)
├── torch/            # PyTorch on gfx803 (gfx803_ops, Hunyuan3D-2.1/TripoSG/TripoSR/InstantMesh/Idol patches, bakeoff & scripts)
├── 3dgs-hip/         # Zero-PyTorch native HIP 3DGS/2DGS trainer (wave64, AbsGS, PPISP-lite, <760 MiB VRAM), 3D hull pruner & benchmarks
├── asr/              # OpenAI-compatible Korean ASR server (Qwen3-ASR 1.7B/0.6B Triton wave64 FP16 engine, BACO recovery) & 17-model bakeoff
├── macbox/           # macOS Tahoe 26.7.3 (reims-vgpu) + RX 570 VA-API VideoToolbox, RADV tuning, Android GPU desktop, Simlock units
├── proxmox/          # PVE host VFIO modprobe, custom-host-invtsc CPU model, active VM 1053 (workstation) & retired VM 130 (sanitized)
└── llm-lab-archive/  # llama.cpp/ik_llama.cpp/decision-index patches, ~/bin scripts, systemd units, models inventory
```

## Proxmox VE RX 570 (`gfx803`) Passthrough Notes

See [`proxmox/README.md`](proxmox/README.md) for the full `llm-lab` (VM 130) → `workstation` (VM 1053, Ubuntu 26.04.1 LTS) migration, `custom-host-invtsc`, and nested KVM notes.

1. **PVE Host VFIO** (`proxmox/pve-modprobe.conf`):
   - `options vfio-pci ids=1002:67df,1002:aaf0 disable_vga=1`
   - Dump your card's own RX 570 VBIOS to `/usr/share/kvm/rx570-4100.rom` on the PVE host (vendor firmware `.rom` binaries are intentionally not stored in git).
2. **VM Config (CRITICAL for ROCm KFD AtomicOps)**:
   - `machine: q35`
   - Pass **function `.0` only** (single-function, without HDMI audio `.1`) with `pcie=1`:
     ```text
     hostpci0: 0000:41:00.0,pcie=1,romfile=rx570-4100.rom
     ```
   - Passing multifunction disables QEMU's PCIe Root Port AtomicOps completer and causes KFD to reject the GPU (`PCI rejects atomics`).
3. **Guest Linux Requirements**:
   - `linux-firmware` (`/lib/firmware/amdgpu/polaris10_*.bin*`), `amdgpu`, `mesa-vulkan-drivers`
   - User in `render` and `video` groups (`sudo usermod -aG render,video $USER`)
