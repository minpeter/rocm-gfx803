# AMD Polaris (`gfx803`) GPU Recovery & Shared-GPU Playbook

Battle-tested diagnostics, root causes, prevention controls, and recovery procedures for **AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590)** running on **Linux 7.0** and **Proxmox VE VFIO passthrough** with shared compute/display workloads.

---

## 1. Diagnosing Healthy vs. Wedged GPU Safely (Zero `D`-State Hang)

When a Polaris GPU's **SMC/SMU firmware mailbox** wedges after a failed reset, naive probing tools (`rocm-smi`, `rocminfo`, `sensors`, or reading `pp_dpm_sclk` / `gpu_busy_percent` directly) issue synchronous SMU mailbox requests or `/dev/kfd` ioctls and can block indefinitely in uninterruptible sleep (**`D`-state**).

Always start with **read-only, zero-ioctl** host checks:

```bash
# 1. Shared-GPU safety preflight (skips SMC mailbox sysfs reads — never hangs in D-state)
gfx803 guard --json

# 2. Live sysfs/hwmon snapshot (auto-skips wedged SMC reads when kernel faults are active)
gfx803 top --once

# 3. Check kernel ring buffer for amdgpu fault signatures and devcoredump presence
journalctl -k -n 120 --no-pager | grep -iE 'amdgpu|vce_v3_0|last message was failed|IB test|ring .* timeout|VM fault|BACO'
ls -l /sys/class/drm/card*/device/devcoredump/data 2>/dev/null || echo "no devcoredump"
```

### Healthy vs. Fault Kernel Signatures (`journalctl -k`)

| Log Signature | `gfx803` Health Label | Severity | What Happened |
|---|---|---|---|
| *(none)*, `devcoredump=false`, `guard` exit `0` | `OK` | Healthy | GPU, KFD, and SMC mailbox are responsive; safe to launch workloads. |
| `VM fault` / `GPU fault detected` / `page fault` | `VM_FAULT` | Soft (often recoverable) | Bad GPU virtual address (e.g. unpatched `aten::topk` page-0 `TC4` fault or mining VBIOS VRAM corruption). Process dies with `hipErrorIllegalAddress`; GPU usually survives if no SMC fault follows. |
| `ring gfx timeout` / `ring gfx_0.0.0 timeout` | `BACO_RESET` | High | Compute/graphics command stream hung past TDR timeout; `amdgpu` triggers GPU reset. |
| `suspend of IP block <vce_v3_0> failed -22` | `BACO_RESET` | **Critical** | VCE v3.0 encode block refused suspend (`-EINVAL`) during reset teardown, breaking the Polaris BACO reset path. |
| `IB test failed on gfx (-110)` | `IB_TEST_FAILED` | **Wedged** | Post-reset Indirect Buffer self-test timed out (`-ETIMEDOUT`); graphics/compute rings are dead. |
| `last message was failed ret is 0` *(often line-wrapped after `amdgpu 0000:xx:00.0:`)* | `SMC_FAULT` | **Wedged** | Polaris SMC/SMU firmware mailbox stopped responding. **Stop submitting GPU jobs and do not run `rocm-smi`/`rocminfo`** — reset/reboot is required. |

> **Rule #0:** Once `SMC_FAULT` or `IB_TEST_FAILED` appears, **do not** launch new ROCm/PyTorch/Vulkan jobs or `rocm-smi` probes. Additional callers will pile up in `D`-state and slow down a clean shutdown.

---

## 2. Why `vce_v3_0` `-22` Breaks BACO Reset on a Shared GPU — and How to Prevent It

### Root Cause
Polaris 10 (`gfx803` / Ellesmere) relies on **BACO** (*Bus Active, Chip Off*) to recover from a GPU ring timeout. When a single 8 GiB RX 570 is shared simultaneously between:
- a display / virtual-GPU / multimedia client (e.g., nested `qemu-system-x86_64` / `macbox` using OpenGL, Vulkan, or VA-API), **and**
- heavy ROCm / PyTorch VRAM workloads (large attention matrices, unquantized FP16 weights, or multi-service overcommit),

a VRAM OOM or eviction stall can hang the `gfx` ring (`ring gfx timeout`). `amdgpu` then invokes `amdgpu_device_gpu_recover()` and attempts to suspend every IP block prior to BACO:
1. **`vce_v3_0` fails suspend with `-22` (`-EINVAL`)** because the active multimedia/VCE block cannot cleanly quiesce mid-fault.
2. The aborted teardown leaves the **SMU/SMC firmware wedged** (`last message was failed ret is 0`).
3. Post-reset ring bring-up fails with **`IB test failed on gfx (-110)`**, permanently wedging `/dev/kfd` and `/dev/dri/renderD128` until a full PCIe/VM/host reset re-POSTs the card.

### Prevention Controls (Verified in This Repo)
1. **Gate every heavy job with `gfx803 guard`:**
   ```bash
   gfx803 guard --min-free-mib 4096 && gfx803 run python train.py
   ```
   `gfx803 guard` exits `2` before any HIP context is created if free VRAM is below threshold, if a competing consumer (`qemu-system`, `vllm`, `llama-server`, `ollama`, `blender`, `comfyui`, or open `/dev/kfd` & `/dev/dri/renderD*` fds) is active, or if a `devcoredump`/SMC fault is present.
2. **Enable native Polaris Wave64 FlashAttention-2 (`GFX803_SDPA_AUTOLOAD=1`):**
   - Drops `L=8192` causal FP16 SDPA VRAM from **`4,936 MiB → 16.0 MiB`** (**`308×`** less VRAM, **`7.99×`** faster: `305.1 ms → 38.2 ms`), eliminating the #1 cause of sudden OOM-driven ring timeouts on 8 GiB cards.
3. **Shrink model weights with `W4A16Linear` (`gfx803_ops`):**
   - Packs FP16 linear weights into 4-bit nibbles (`group_size=128`) for **~3.88×** weight VRAM compression (`torch/gfx803_ops/_w4a16.py`), keeping multi-service stacks comfortably inside 8 GiB.
4. **Pause competing VMs / GPU daemons before heavy compute sweeps:**
   - Pause or stop `macbox` (`qemu-system-x86_64`), ComfyUI, Blender, or `llama-server` before running large training/benchmark runs. Leave **`≥ 1.5–2.0 GiB`** VRAM headroom whenever two services coexist (e.g. `compose.open-webui-stack.yml`: `~4.5 GiB` 7B-Q4 + `~1.6 GiB` Qwen3-ASR-0.6B = `~6.1 GiB / 8.0 GiB`).
5. **Keep Linux 7.0 KFD / SDMA guards active:**
   - Leave `HSA_ENABLE_SDMA` unset/`0` (SDMA triggers hangs on Polaris/VFIO), keep default `GPU_STAGING_BUFFER_SIZE=1`, and keep `GPU_PINNED_MIN_XFER_SIZE=4096` (or use `ghcr.io/minpeter/rocm-gfx803:latest` with native CLR `h2d-staged-copy`).

---

## 3. Clean Recovery Procedures

### Step 0 — Quiesce GPU Consumers
Stop user-space GPU processes/containers first so no client immediately re-opens `/dev/kfd` or `/dev/dri/renderD128`:
```bash
# Stop compose stacks or GPU services
docker compose -f rocm/compose.open-webui-stack.yml down 2>/dev/null || true
# Check remaining GPU fd holders (safe /proc scan, zero GPU ioctl)
gfx803 guard --json
```

If **only a soft `VM_FAULT`** occurred (no `SMC_FAULT`, no `IB_TEST_FAILED`, and `gfx803 top --once` still reads live SCLK/MCLK/temp):
```bash
# Optional: clear stale devcoredump after inspecting it
echo 1 | sudo tee /sys/class/drm/card*/device/devcoredump/data >/dev/null
```
Then restart the crashed process/container and skip to [Post-Recovery Verification](#post-recovery-verification).

If **`SMC_FAULT`**, **`vce_v3_0 failed -22`**, or **`IB_TEST_FAILED`** is present, follow Procedure A or B below.

---

### Procedure A — Bare-Metal Linux Host
Once the Polaris SMC mailbox is wedged, `rmmod amdgpu` and sysfs `reset` rarely succeed cleanly because open DRM/KFD refs or the wedged SMU block driver unbind. Perform a clean host reboot so system firmware re-POSTs the GPU:

```bash
sync
sudo systemctl reboot
```
- If shutdown stalls waiting on a `D`-state process holding `/dev/kfd`, wait for systemd's stop timeout (typically 90 s) or use a clean BMC/IPMI reset after `sync`.
- If the card still shows `SMC_FAULT` after a warm reboot, perform a **full cold power cycle** (power off for 10 seconds so PCIe 3.3V/12V rails drain completely, then power on).

---

### Procedure B — Proxmox VE VFIO Passthrough Guest
*(Example: VM `1053` `workstation` on PVE host `pve` passing through `0000:41:00.0,pcie=1,romfile=rx570-4100.rom`)*

1. **Prefer full guest `poweroff` + `qm start` over warm `reboot`:**
   A warm reboot inside the guest can keep the VFIO device open across reset; stopping the QEMU process completely forces `vfio-pci` to release and reset the PCIe endpoint, and makes OVMF reload `romfile=rx570-4100.rom` cleanly.
   ```bash
   # Inside guest (if SSH is responsive):
   sync && sudo systemctl poweroff

   # Or from the Proxmox VE host:
   qm shutdown 1053 --timeout 60
   ```
2. **If guest shutdown hangs on `D`-state `amdgpu` threads:**
   Run `sync` in the guest (if reachable), then stop the VM from the PVE host:
   ```bash
   qm stop 1053
   ```
3. **Optional PCIe reset on the PVE host while the VM is stopped:**
   Confirm both GPU (`1002:67df`) and HDMI audio (`1002:aaf0`) remain bound to `vfio-pci`, trigger a clean host PCIe function reset, and start the VM:
   ```bash
   lspci -nnk -s 41:00
   echo 1 > /sys/bus/pci/devices/0000:41:00.0/reset
   qm start 1053
   ```
   *(If `echo 1 > .../reset` returns an error or the guest still fails to initialize `amdgpu` on boot, perform a host suspend-to-RAM cycle or cold-reboot the PVE host to clear the wedged Polaris SMU.)*

---

### Post-Recovery Verification
After the host or VFIO guest comes back up, verify healthy SMU/KFD/ROCm state before restarting workloads:

```bash
# 1. Confirm live telemetry, devcoredump=false, amdgpu health: OK
gfx803 top --once

# 2. Confirm guard passes and run full ROCm + r800 addrlib + kernel log delta verification
gfx803 guard && bash rocm/verify-gfx803.sh --check-r800
```

Expected healthy outcome:
- `gfx803 top --once`: `amdgpu health: OK`, `devcoredump=false`, non-zero SCLK/MCLK/temp readings.
- `gfx803 guard`: exit code `0`.
- `verify-gfx803.sh --check-r800`: `0 failed`, `imageSupport=1`, and `No new amdgpu resets/timeouts/VM faults`.

---

## 4. Hardware & Kernel Quick-Fix Lookup Table

| Issue | Detection Command / Signal | Symptom | Verified Fix |
|---|---|---|---|
| **Mining VBIOS MCLK (`> 1750 MHz`)** | `cat /sys/class/drm/card*/device/pp_dpm_mclk`<br>(`gfx803 doctor` / `verify-gfx803.sh` warns if max `> 1750 MHz`) | Intermittent GPU VM faults, `s_waitcnt vmcnt(0)` hangs, random compute corruption under GDDR5 strap overclock (`2000–2100 MHz`). | **Short-term:** cap active DPM MCLK state (`≤ 1750 MHz`) via `pp_dpm_mclk` / `gfx803 perf`.<br>**Permanent:** flash stock OEM VBIOS (`≤ 1750 MHz` max MCLK). |
| **PCIe AtomicOps Disabled (`(flags & 12) != 0`)** | `grep -H '^flags' /sys/class/kfd/kfd/topology/nodes/*/io_links/0/properties`<br>(`flags & 12` must be `0`; kernel logs `amdkfd: PCI rejects atomics`) | `rocminfo` does not list `gfx803`; `torch.cuda.is_available()` is `False` even though `amdgpu` DRM works. | **Proxmox VFIO:** pass **single-function `.0` ONLY** (`hostpci0: 0000:41:00.0,pcie=1,romfile=rx570-4100.rom`, **no** `.1` HDMI audio / `all-functions=1`), while keeping `1002:aaf0` bound to `vfio-pci` on the PVE host (see [`proxmox/README.md`](../proxmox/README.md)).<br>**Bare-metal:** move card to a CPU-direct PCIe x16 slot (avoid non-atomic PCH/switch slots). |
| **PCIe ASPM (`powersave` / `powersupersave`)** | `cat /sys/module/pcie_aspm/parameters/policy` | Random VFIO/compute stalls or PCIe link recovery timeouts under bursty load. | Disable PCIe ASPM in motherboard **BIOS/UEFI** (`pcie_aspm=off` alone can be ignored if ACPI FADT withholds OS control), or clear L0s/L1 bits `0..1` of `CAP_EXP+10.w` via `setpci` on root port & GPU endpoint. |
| **Linux 6.13–6.14 KFD Bug / Linux 7.0 Pinned H2D Hang** | `uname -r`<br>(`verify-gfx803.sh` host check) | `/dev/kfd` segfaults on `6.13–6.14`; pinned H2D queue-eviction hang on Linux `7.0` (`8fdcf7b1`). | Use kernel `≤ 6.12` or `≥ 6.15` / `7.0`. On Linux `7.0`, set `GPU_PINNED_MIN_XFER_SIZE=4096` or use `ghcr.io/minpeter/rocm-gfx803:latest` (includes native CLR `h2d-staged-copy`). |
| **PyTorch `aten::topk` Page-0 VM Fault** | `VM fault at page 0` on `TC4` (`hipErrorIllegalAddress`) on small `torch.topk` calls (e.g. `[2, 4], k=2`) | Process crashes and leaves `devcoredump` on unpatched PyTorch `2.14`. | Keep `GFX803_OPS_AUTOLOAD=1` (`gfx803_ops` GPU `torch.sort`-backed `aten::topk` override) or upgrade to `ghcr.io/minpeter/rocm-gfx803:pytorch2.15`. |
