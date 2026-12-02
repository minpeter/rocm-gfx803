# Proxmox VE Host & VM Config for AMD RX 570 (`gfx803`) VFIO Passthrough

Host VFIO binding, custom CPU model (`+invtsc`), and sanitized QEMU/KVM VM configs for passing through a **PowerColor AMD Radeon RX 570 8GB (Polaris 10 / `gfx803`)** on a **Threadripper PRO 3945WX** Proxmox VE 9.x host (`pve`).

## Contents

```text
proxmox/
├── README.md                    # VFIO passthrough rules, llm-lab -> workstation migration, +invtsc & AVIC notes
├── pve-modprobe.conf            # Host /etc/modprobe.d/ VFIO & blacklist config (1002:67df, 1002:aaf0)
├── pve-cpu-models.conf          # Host /etc/pve/virtual-guest/cpu-models.conf (host-invtsc)
├── pve-vm-1053-workstation.conf # Active VM 1053 (workstation, Ubuntu 26.04.1 LTS; MAC/UUID/IP/sshkeys redacted)
└── pve-vm-130.conf              # [Retired] Former VM 130 (llm-lab, Ubuntu 24.04; MAC/UUID/IP redacted)
```

> Vendor VBIOS `.rom` binaries are intentionally omitted from git; dump your own card's VBIOS to `/usr/share/kvm/rx570-4100.rom` on the PVE host.

---

## 1. Host VFIO Passthrough (`pve-modprobe.conf` & VBIOS)

On the Proxmox VE host (`pve`):

1. **Bind both GPU and HDMI audio PCI IDs to `vfio-pci`** (see [`pve-modprobe.conf`](pve-modprobe.conf)):
   ```text
   blacklist amdgpu
   options vfio-pci ids=1002:67df,1002:aaf0 disable_vga=1
   softdep amdgpu pre: vfio-pci
   softdep snd_hda_intel pre: vfio-pci
   ```
   - `1002:67df` = AMD Radeon RX 570 (`0000:41:00.0`, GPU)
   - `1002:aaf0` = Ellesmere HDMI Audio (`0000:41:00.1`, kept bound to `vfio-pci` on the host so `snd_hda_intel` does not touch the card)
2. **Dump & install your card's VBIOS** to `/usr/share/kvm/rx570-4100.rom` on the PVE host (e.g. via `echo 1 > /sys/bus/pci/devices/0000:41:00.0/rom && cat /sys/bus/pci/devices/0000:41:00.0/rom > /usr/share/kvm/rx570-4100.rom && echo 0 > /sys/bus/pci/devices/0000:41:00.0/rom`) so OVMF/QEMU cleanly initializes Polaris 10 across VM reboots.

---

## 2. Critical Single-Function `.0` Rule (ROCm KFD AtomicOps)

In the VM config (`machine: q35`), pass **only function `.0`** (single-function, **without** `.1` HDMI audio / `all-functions`) with `pcie=1`:

```text
machine: q35
hostpci0: 0000:41:00.0,pcie=1,romfile=rx570-4100.rom
```

- **Why this is mandatory for ROCm**: Linux's `amdkfd` requires PCIe AtomicOps (`32bit` / `64bit` completer) on the upstream PCIe Root Port. The physical Threadripper PRO host root port supports `Routing+ 32bit+ 64bit+`, **but QEMU only enables PCIe Root Port AtomicOps Completer for single-function devices**.
- Passing multifunction (`0000:41:00` / `all-functions=1`) disables Root Port AtomicOps inside QEMU and causes guest KFD to drop the GPU with `PCI rejects atomics`.

---

## 3. VM Migration: Retired `llm-lab` (VM 130) → Active `workstation` (VM 1053)

The RX 570 was migrated from the dedicated retired `llm-lab` VM to the primary `workstation` VM so Blender Cycles HIP, ROCm 6.4.4 / 10.1, PyTorch 3D/ASR, Android `-gpu host`, and `macbox` (`reims-vgpu`) all share the single GPU simultaneously.

| Field | Retired `llm-lab` (`pve-vm-130.conf`) | Active `workstation` (`pve-vm-1053-workstation.conf`) |
|---|---|---|
| **VMID** | `130` (retired) | **`1053`** (active) |
| **Guest OS** | Ubuntu 24.04 LTS | **Ubuntu 26.04.1 LTS** (Linux `7.0.0-44-generic`) |
| **PVE Host Stack** | Proxmox VE 9.x | **Proxmox VE 9.3.0** (`pve-qemu-kvm 11.1.3-4`, `proxmox-kernel-7.0.14-30-pve` / `7.0.14-31-pve`) |
| **vCPU / Topology** | 16 vCPU (`cpu: host`, `numa: 1`) | **24 vCPU** on Threadripper PRO 3945WX (`cpu: custom-host-invtsc`, `numa: 1`) |
| **Memory** | 48 GiB (`balloon: 0`) | **128 GiB** (`131072 MiB`, `balloon: 0`) |
| **Machine / BIOS** | `q35` / `ovmf` | **`q35`** / **`ovmf`** |
| **GPU Passthrough** | `0000:41:00.0,pcie=1,romfile=rx570-4100.rom` | **`0000:41:00.0,pcie=1,romfile=rx570-4100.rom`** |

---

## 4. Enabling `+invtsc` on Proxmox 9.x (`custom-host-invtsc`)

By default, `cpu: host` in Proxmox VE masks `invtsc` (Invariant TSC) to keep live migration possible. For nested virtualization (`macbox` macOS Tahoe L2 KVM inside `workstation` L1 KVM), masking `invtsc` caused QEMU to emit 12 `invtsc` capability warnings per boot and prevented macOS XNU from seeing an invariant TSC (`TSCI`).

Since VM `1053` has physical GPU passthrough and is pinned to this single node, enabling `+invtsc` via a custom Proxmox CPU model is completely safe:

1. Create `/etc/pve/virtual-guest/cpu-models.conf` on the PVE host (archived in [`pve-cpu-models.conf`](pve-cpu-models.conf)):
   ```text
   cpu-model: host-invtsc
       flags +invtsc
       reported-model host
   ```
2. Assign the custom model to VM `1053` and cold-restart the VM:
   ```bash
   qm set 1053 --cpu custom-host-invtsc
   ```
3. **Verified end-to-end effect**:
   - **L1 Linux (`workstation`)**: `/proc/cpuinfo` exposes `nonstop_tsc`.
   - **L2 macOS XNU (`macbox`)**: `machdep.cpu.extfeatures` exposes `TSCI`.
   - **Nested QEMU (`macbox` `qemu.log`)**: `invtsc` warnings dropped from **`12 → 0`**.

---

## 5. Why `kvm_amd.avic=N` Remains Intentionally Disabled

On the Proxmox host (`pve`, AMD Zen 2 Threadripper PRO 3945WX), kernel module parameters are verified as:

- `/sys/module/kvm_amd/parameters/nested` = **`1`** (required for L2 KVM: `macbox` macOS VM + Android KVM emulators inside `workstation`)
- `/sys/module/kvm_amd/parameters/avic` = **`N`** (intentionally kept off)

AMD Zen 2 AVIC (Advanced Virtual Interrupt Controller) interacts poorly with nested SVM/KVM interrupt injection and passthrough MSI/x2APIC delivery, risking L2 guest stalls and interrupt delivery regressions. Keeping `kvm_amd.avic=N` preserves rock-solid nested KVM stability for `workstation` (`macbox` + Android emulators).

---

## 6. Host & Guest Hardware Diagnostics

After booting the guest with VFIO passthrough, verify these three hardware checks (automated inside the guest by [`../rocm/verify-gfx803.sh`](../rocm/verify-gfx803.sh) and documented in full in [`../rocm/README.md`](../rocm/README.md#6-host-diagnostics-hardware-traps-and-linux-kernel-compatibility)):

1. **Guest KFD PCIe AtomicOps (`sysfs`)**:
   ```bash
   grep -H '^flags' /sys/class/kfd/kfd/topology/nodes/*/io_links/0/properties
   ```
   Confirm bits 2 (`0x4`, `NO_ATOMICS_32_BIT`) and 3 (`0x8`, `NO_ATOMICS_64_BIT`) are clear (`(flags & 12) == 0`; verified `flags 1` on `workstation`). If set, re-check the single-function `.0` passthrough rule in [Section 2](#2-critical-single-function-0-rule-rocm-kfd-atomicops).
2. **Host PCIe ASPM (BIOS / UEFI)**:
   Passing `pcie_aspm=off` on the Proxmox host kernel command line alone can be ignored if the motherboard's ACPI FADT withholds OS ASPM control, leaving firmware-programmed L0s/L1 bits active on the physical root port and GPU. Disable PCIe ASPM in the PVE host BIOS/UEFI (or clear bits `0..1` of `CAP_EXP+10.w` via `setpci` on both root port and GPU endpoint) if you see VFIO or compute stalls.
3. **Guest Stock VBIOS VRAM MCLK (`pp_dpm_mclk ≤ 1750 MHz`)**:
   ```bash
   cat /sys/class/drm/card*/device/pp_dpm_mclk
   ```
   Confirm the highest VRAM DPM state is `≤ 1750 MHz` (verified `1750Mhz` stock ceiling on `workstation`). Secondhand Polaris cards flashed with 2000–2100 MHz mining VBIOSes frequently suffer intermittent VM faults and unrecoverable compute hangs under ROCm.

For Linux kernel compatibility, Linux 7.0 KFD H2D hang mitigation, and full runtime verification (`bash rocm/verify-gfx803.sh --host-only`), see [`../rocm/README.md`](../rocm/README.md).
