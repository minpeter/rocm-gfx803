# rocm-gfx803

Unified private repository for AMD Polaris (`gfx803` / PowerColor RX 570) ROCm 10.1 runtime patches, Blender Cycles HIP, PyTorch 3D inference ops/patches, `macbox` / `reims-vgpu` macOS Tahoe + VA-API VideoToolbox + Simlock tuning, Proxmox VE VFIO passthrough config, and the `llm-lab` VM retirement archive.

## Structure

```text
rocm-gfx803/
├── rocm/             # Custom ROCm 10.1 (ROCm/rocm-systems) 18-file patch (+608/-112), upstream refs, build-rocr10.sh
├── blender/          # Blender Cycles HIP on gfx803 (llm-lab wrapper + workstation-5.2/ zero-wrapper $ORIGIN/lib COV4 setup)
├── torch/            # PyTorch on gfx803 (gfx803_ops, Hunyuan3D-2.1/TripoSG/TripoSR/InstantMesh/Idol patches, bakeoff & scripts)
├── macbox/           # macOS Tahoe 26.7.3 (reims-vgpu) + RX 570 VA-API VideoToolbox (VtWaitPatch 25G342), RADV tuning, Simlock
├── proxmox/          # PVE VM 130 config, host VFIO modprobe config, RX 570 VBIOS (rx570-4100.rom)
└── llm-lab-archive/  # llama.cpp/ik_llama.cpp/decision-index patches, ~/bin scripts, systemd units, models inventory
```

## Proxmox VE RX 570 (`gfx803`) Passthrough Notes

1. **PVE Host VFIO** (`proxmox/pve-modprobe.conf`):
   - `options vfio-pci ids=1002:67df,1002:aaf0 disable_vga=1`
   - VBIOS on PVE host: `/usr/share/kvm/rx570-4100.rom` (archived in `proxmox/rx570-4100.rom`)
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
