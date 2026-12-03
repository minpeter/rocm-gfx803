use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::util::read_trimmed;

#[derive(Debug, Clone, Default)]
pub struct KfdGpuNode {
    pub node_id: String,
    pub gfx_target_version: u32,
    pub simd_count: u32,
    pub iolink_flags: Option<u32>,
    pub marketing_name: String,
}

pub fn parse_kfd_properties(node_id: &str, content: &str) -> KfdGpuNode {
    let mut node = KfdGpuNode {
        node_id: node_id.to_string(),
        ..Default::default()
    };
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val) = parts.next() else { continue };
        match key {
            "gfx_target_version" => {
                if let Ok(v) = val.parse::<u32>() {
                    node.gfx_target_version = v;
                }
            }
            "simd_count" => {
                if let Ok(v) = val.parse::<u32>() {
                    node.simd_count = v;
                }
            }
            _ => {}
        }
    }
    node
}

/// Parses KFD `io_links/*/properties` `flags` field.
/// In Linux `amdkfd`: bit 2 (0x4) = NO_ATOMICS_32_BIT, bit 3 (0x8) = NO_ATOMICS_64_BIT.
/// Returns `(atomics_32_ok, atomics_64_ok, raw_flags)`.
pub fn parse_kfd_iolink_flags(content: &str) -> Option<(bool, bool, u32)> {
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("flags") {
            if let Some(val) = parts.next().and_then(|v| v.parse::<u32>().ok()) {
                return Some(((val & 0x4) == 0, (val & 0x8) == 0, val));
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DpmClockInfo {
    pub active_mhz: Option<u32>,
    pub min_mhz: Option<u32>,
    pub max_mhz: Option<u32>,
    pub states: usize,
}

/// Parses `/sys/class/drm/card*/device/pp_dpm_sclk` (or `pp_dpm_mclk`) into `DpmClockInfo`.
pub fn parse_pp_dpm_sclk(content: &str) -> DpmClockInfo {
    let mut info = DpmClockInfo::default();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_active = trimmed.ends_with('*');
        for tok in trimmed.split_whitespace() {
            if let Some(num_str) = tok.strip_suffix("Mhz").or_else(|| tok.strip_suffix("MHz")) {
                if let Ok(mhz) = num_str.parse::<u32>() {
                    info.states += 1;
                    info.min_mhz = Some(info.min_mhz.map_or(mhz, |cur| cur.min(mhz)));
                    info.max_mhz = Some(info.max_mhz.map_or(mhz, |cur| cur.max(mhz)));
                    if is_active {
                        info.active_mhz = Some(mhz);
                    }
                }
            }
        }
    }
    info
}

/// Parses `/sys/class/drm/card*/device/pp_dpm_mclk` and returns `(max_mhz, active_mhz)`.
pub fn parse_pp_dpm_mclk(content: &str) -> (Option<u32>, Option<u32>) {
    let info = parse_pp_dpm_sclk(content);
    (info.max_mhz, info.active_mhz)
}

pub fn discover_kfd_gpu_nodes_at(base: &Path) -> Vec<KfdGpuNode> {
    let mut nodes = Vec::new();
    let Ok(entries) = fs::read_dir(base) else {
        return nodes;
    };
    let mut dirs: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    dirs.sort();
    for dir in dirs {
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let props_path = dir.join("properties");
        let Ok(props) = fs::read_to_string(&props_path) else {
            continue;
        };
        let mut node = parse_kfd_properties(name, &props);
        if node.simd_count > 0 {
            node.marketing_name = read_trimmed(&dir.join("name")).unwrap_or_default();
            if let Ok(iolink_props) = fs::read_to_string(dir.join("io_links/0/properties")) {
                if let Some((_, _, flags)) = parse_kfd_iolink_flags(&iolink_props) {
                    node.iolink_flags = Some(flags);
                }
            }
            nodes.push(node);
        }
    }
    nodes
}

pub fn discover_kfd_gpu_nodes() -> Vec<KfdGpuNode> {
    discover_kfd_gpu_nodes_at(Path::new("/sys/class/kfd/kfd/topology/nodes"))
}

pub fn find_amd_drm_cards_at(drm_root: &Path) -> Vec<(String, PathBuf)> {
    let mut cards = Vec::new();
    let Ok(entries) = fs::read_dir(drm_root) else {
        return cards;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = path.join("device");
        if read_trimmed(&dev.join("vendor")).as_deref() == Some("0x1002") {
            cards.push((name.to_string(), dev));
        }
    }
    cards
}

pub fn find_amd_drm_cards() -> Vec<(String, PathBuf)> {
    find_amd_drm_cards_at(Path::new("/sys/class/drm"))
}

pub fn polaris_pci_name(device_id: &str) -> &'static str {
    match device_id.to_ascii_lowercase().as_str() {
        "0x67df" => "AMD Radeon RX 470/480/570/580/590 (Polaris 10)",
        "0x67ef" => "AMD Radeon RX 460/560 (Polaris 11)",
        "0x67ff" => "AMD Radeon RX 560 (Polaris 21)",
        "0x699f" => "AMD Radeon RX 550 (Polaris 12)",
        "0x67c0" | "0x67c4" | "0x67c7" => "AMD Radeon Pro WX 7100/5100 (Polaris 10)",
        "0x67e0" | "0x67e3" | "0x67e8" => "AMD Radeon Pro WX 4100/4130 (Polaris 11)",
        _ => "AMD Radeon GPU",
    }
}

pub fn parse_uevent_field(content: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    for line in content.lines() {
        if let Some(val) = line.strip_prefix(&prefix) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HwmonTelemetry {
    pub temp_c: Option<f64>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f64>,
}

/// Reads temperature (`temp1_input` mC), fan speed (`fan1_input` RPM), and power draw
/// (`power1_average` or fallback `power1_input` in uW) from `dev/hwmon/hwmon*`.
pub fn read_hwmon_telemetry(dev: &Path) -> HwmonTelemetry {
    let mut out = HwmonTelemetry::default();
    let hwmon_root = dev.join("hwmon");
    let Ok(entries) = fs::read_dir(&hwmon_root) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    dirs.sort();

    for dir in dirs {
        if out.temp_c.is_none() {
            if let Some(raw) = read_trimmed(&dir.join("temp1_input")) {
                if let Ok(millideg) = raw.parse::<i64>() {
                    out.temp_c = Some(millideg as f64 / 1000.0);
                }
            }
        }
        if out.fan_rpm.is_none() {
            if let Some(raw) = read_trimmed(&dir.join("fan1_input")) {
                if let Ok(rpm) = raw.parse::<u32>() {
                    out.fan_rpm = Some(rpm);
                }
            }
        }
        if out.power_w.is_none() {
            let raw_pw = read_trimmed(&dir.join("power1_average"))
                .or_else(|| read_trimmed(&dir.join("power1_input")));
            if let Some(raw) = raw_pw {
                if let Ok(uw) = raw.parse::<u64>() {
                    out.power_w = Some(uw as f64 / 1_000_000.0);
                }
            }
        }
    }
    out
}

pub fn has_devcoredump(dev: &Path) -> bool {
    dev.join("devcoredump/data").exists()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelFaultStatus {
    pub smc_fault: bool,
    pub ib_test_failed: bool,
    pub vm_fault: bool,
    pub baco_reset: bool,
    pub total_fault_lines: usize,
    pub recent_faults: Vec<String>,
}

impl KernelFaultStatus {
    pub fn has_any_fault(&self) -> bool {
        self.smc_fault || self.ib_test_failed || self.vm_fault || self.baco_reset
    }

    pub fn summary_label(&self) -> &'static str {
        if self.smc_fault {
            "SMC_FAULT"
        } else if self.ib_test_failed {
            "IB_TEST_FAILED"
        } else if self.vm_fault {
            "VM_FAULT"
        } else if self.baco_reset {
            "BACO_RESET"
        } else {
            "OK"
        }
    }
}

/// Parses kernel log output (`journalctl -k` or `dmesg`) for Polaris `amdgpu` SMC/BACO/IB/VM faults.
pub fn parse_kernel_amdgpu_faults(log: &str) -> KernelFaultStatus {
    let mut status = KernelFaultStatus::default();
    let lines: Vec<&str> = log.lines().collect();
    let mut prev_is_amdgpu = false;

    for raw in lines {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        let mentions_amdgpu = lower.contains("amdgpu");
        // Note: Linux 7.0 amdgpu prints `amdgpu 0000:01:00.0:\n    last message was failed ret is 0`
        // across two lines, so allow continuation lines immediately following an amdgpu header.
        let relevant = mentions_amdgpu || prev_is_amdgpu;
        prev_is_amdgpu = mentions_amdgpu;

        if !relevant {
            continue;
        }

        let mut matched = false;
        if lower.contains("last message was failed")
            || lower.contains("failed to send message")
            || lower.contains("smc") && lower.contains("failed")
        {
            status.smc_fault = true;
            matched = true;
        }
        if lower.contains("ib test failed") || lower.contains("ring test failed") {
            status.ib_test_failed = true;
            matched = true;
        }
        if lower.contains("vm fault")
            || lower.contains("gpu fault detected")
            || lower.contains("page fault")
        {
            status.vm_fault = true;
            matched = true;
        }
        if (lower.contains("baco") && (lower.contains("fail") || lower.contains("reset")))
            || lower.contains("gpu reset failed")
            || lower.contains("gpu recovery")
        {
            status.baco_reset = true;
            matched = true;
        }

        if matched {
            status.total_fault_lines += 1;
            let entry = trimmed.to_string();
            if status.recent_faults.len() < 5 && !status.recent_faults.contains(&entry) {
                status.recent_faults.push(entry);
            }
        }
    }

    status
}

/// Probes recent kernel messages for `amdgpu` fault signals without touching `/dev/kfd` or the GPU.
pub fn probe_kernel_amdgpu_faults() -> KernelFaultStatus {
    if let Ok(out) = Command::new("journalctl")
        .args(["-k", "-n", "120", "--no-pager"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            return parse_kernel_amdgpu_faults(&text);
        }
    }
    if let Ok(out) = Command::new("dmesg").output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let tail: Vec<&str> = text.lines().rev().take(120).collect();
            let ordered: String = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
            return parse_kernel_amdgpu_faults(&ordered);
        }
    }
    KernelFaultStatus::default()
}

#[derive(Debug, Clone, PartialEq)]
pub struct CardTelemetry {
    pub card: String,
    pub gpu_name: String,
    pub pci_id: String,
    pub pci_slot: Option<String>,
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
    pub vram_free_mib: Option<u64>,
    pub vram_used_pct: Option<f64>,
    pub gpu_busy_percent: Option<u32>,
    pub sclk: DpmClockInfo,
    pub mclk: DpmClockInfo,
    pub dpm_level: Option<String>,
    pub temp_c: Option<f64>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f64>,
    pub devcoredump: bool,
    pub smc_reads_skipped: bool,
}

/// Reads telemetry for a single DRM card from sysfs.
/// When `skip_smc_reads` is true (e.g. active SMC/BACO fault detected in kernel log),
/// only driver-memory sysfs files (PCI ID, VRAM, devcoredump) are read so the CLI
/// never blocks in D-state waiting on a wedged SMC mailbox.
pub fn read_card_telemetry(
    card: &str,
    dev: &Path,
    kfd_name: Option<&str>,
    skip_smc_reads: bool,
) -> CardTelemetry {
    let device_id = read_trimmed(&dev.join("device")).unwrap_or_else(|| "unknown".to_string());
    let uevent = fs::read_to_string(dev.join("uevent")).ok();
    let pci_slot = uevent
        .as_deref()
        .and_then(|u| parse_uevent_field(u, "PCI_SLOT_NAME"));
    let pci_id = uevent
        .as_deref()
        .and_then(|u| parse_uevent_field(u, "PCI_ID"))
        .unwrap_or_else(|| format!("1002:{}", device_id.trim_start_matches("0x")));

    let product = read_trimmed(&dev.join("product_name")).filter(|s| !s.is_empty());
    let gpu_name = match (product, kfd_name.filter(|s| !s.is_empty())) {
        (Some(p), _) => p,
        (None, Some(kfd)) => format!("{} ({kfd})", polaris_pci_name(&device_id)),
        (None, None) => polaris_pci_name(&device_id).to_string(),
    };

    let vram_used_bytes =
        read_trimmed(&dev.join("mem_info_vram_used")).and_then(|s| s.parse::<u64>().ok());
    let vram_total_bytes =
        read_trimmed(&dev.join("mem_info_vram_total")).and_then(|s| s.parse::<u64>().ok());

    let (vram_used_mib, vram_total_mib, vram_free_mib, vram_used_pct) =
        match (vram_used_bytes, vram_total_bytes) {
            (Some(u), Some(t)) => {
                let u_mib = u / (1024 * 1024);
                let t_mib = t / (1024 * 1024);
                let f_mib = t_mib.saturating_sub(u_mib);
                let pct = if t > 0 {
                    Some((u as f64 / t as f64) * 100.0)
                } else {
                    Some(0.0)
                };
                (Some(u_mib), Some(t_mib), Some(f_mib), pct)
            }
            _ => (None, None, None, None),
        };

    let devcoredump = has_devcoredump(dev);

    let (gpu_busy_percent, sclk, mclk, dpm_level, hwmon) = if skip_smc_reads {
        (
            None,
            DpmClockInfo::default(),
            DpmClockInfo::default(),
            None,
            HwmonTelemetry::default(),
        )
    } else {
        let busy = read_trimmed(&dev.join("gpu_busy_percent")).and_then(|s| s.parse::<u32>().ok());
        let sclk = read_trimmed(&dev.join("pp_dpm_sclk"))
            .map(|s| parse_pp_dpm_sclk(&s))
            .unwrap_or_default();
        let mclk = read_trimmed(&dev.join("pp_dpm_mclk"))
            .map(|s| parse_pp_dpm_sclk(&s))
            .unwrap_or_default();
        let level = read_trimmed(&dev.join("power_dpm_force_performance_level"));
        let hwmon = read_hwmon_telemetry(dev);
        (busy, sclk, mclk, level, hwmon)
    };

    CardTelemetry {
        card: card.to_string(),
        gpu_name,
        pci_id,
        pci_slot,
        vram_used_mib,
        vram_total_mib,
        vram_free_mib,
        vram_used_pct,
        gpu_busy_percent,
        sclk,
        mclk,
        dpm_level,
        temp_c: hwmon.temp_c,
        fan_rpm: hwmon.fan_rpm,
        power_w: hwmon.power_w,
        devcoredump,
        smc_reads_skipped: skip_smc_reads,
    }
}

pub fn summarize_host_gpu_and_vram(runtime_device_name: Option<&str>) -> (String, String) {
    let nodes = discover_kfd_gpu_nodes();
    let gpu_summary = if let Some(node) = nodes.first() {
        let arch = if node.gfx_target_version == 80003 || node.gfx_target_version == 80300 {
            "gfx803".to_string()
        } else {
            format!("gfx_target={}", node.gfx_target_version)
        };
        match runtime_device_name {
            Some(name) if !name.is_empty() => format!(
                "{name} ({}, {arch}, {} SIMDs)",
                node.marketing_name, node.simd_count
            ),
            _ => format!(
                "{} ({arch}, {} SIMDs)",
                node.marketing_name, node.simd_count
            ),
        }
    } else if let Some(name) = runtime_device_name {
        name.to_string()
    } else {
        "none detected".to_string()
    };

    let cards = find_amd_drm_cards();
    let vram_summary = cards
        .first()
        .and_then(|(card, dev)| {
            let used = read_trimmed(&dev.join("mem_info_vram_used"))
                .and_then(|s| s.parse::<u64>().ok())?;
            let total = read_trimmed(&dev.join("mem_info_vram_total"))
                .and_then(|s| s.parse::<u64>().ok())?;
            let u_mib = used / (1024 * 1024);
            let t_mib = total / (1024 * 1024);
            let free_mib = t_mib.saturating_sub(u_mib);
            Some(format!(
                "{t_mib} MiB total ({u_mib} MiB used, {free_mib} MiB free, {card})"
            ))
        })
        .unwrap_or_else(|| "unknown".to_string());

    (gpu_summary, vram_summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gfx803-sysfs-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_parse_kfd_properties_polaris() {
        let sample = "\
cpu_cores_count 0
simd_count 32
mem_banks_count 1
caches_count 46
capability 1
gfx_target_version 80003
";
        let node = parse_kfd_properties("1", sample);
        assert_eq!(node.node_id, "1");
        assert_eq!(node.simd_count, 32);
        assert_eq!(node.gfx_target_version, 80003);
    }

    #[test]
    fn test_parse_kfd_iolink_flags() {
        assert_eq!(
            parse_kfd_iolink_flags("type 2\nflags 1\n"),
            Some((true, true, 1))
        );
        assert_eq!(parse_kfd_iolink_flags("flags 5\n"), Some((false, true, 5)));
        assert_eq!(
            parse_kfd_iolink_flags("flags 13\n"),
            Some((false, false, 13))
        );
        assert_eq!(parse_kfd_iolink_flags("type 2\n"), None);
    }

    #[test]
    fn test_parse_pp_dpm_mclk() {
        let sample = "\
0: 300Mhz
1: 1000Mhz *
2: 1750Mhz
";
        assert_eq!(parse_pp_dpm_mclk(sample), (Some(1750), Some(1000)));
    }

    #[test]
    fn test_parse_pp_dpm_mclk_mining_vbios() {
        let sample = "0: 300Mhz\n1: 2050Mhz *\n";
        assert_eq!(parse_pp_dpm_mclk(sample), (Some(2050), Some(2050)));
    }

    #[test]
    fn test_parse_pp_dpm_sclk() {
        let sample = "\
0: 300Mhz *
1: 588Mhz 
2: 952Mhz 
3: 1046Mhz 
4: 1112Mhz 
5: 1174Mhz 
6: 1215Mhz 
7: 1250Mhz 
";
        let info = parse_pp_dpm_sclk(sample);
        assert_eq!(
            info,
            DpmClockInfo {
                active_mhz: Some(300),
                min_mhz: Some(300),
                max_mhz: Some(1250),
                states: 8,
            }
        );

        let peak = "0: 300MHz\n7: 1250MHz *\n";
        let peak_info = parse_pp_dpm_sclk(peak);
        assert_eq!(peak_info.active_mhz, Some(1250));
        assert_eq!(peak_info.max_mhz, Some(1250));
        assert_eq!(peak_info.states, 2);

        let empty = parse_pp_dpm_sclk("");
        assert_eq!(empty, DpmClockInfo::default());
    }

    #[test]
    fn test_parse_kernel_amdgpu_faults() {
        let clean = "Dec 03 18:00:00 host kernel: amdgpu 0000:01:00.0: initialized cleanly\n";
        let st_clean = parse_kernel_amdgpu_faults(clean);
        assert!(!st_clean.has_any_fault());
        assert_eq!(st_clean.summary_label(), "OK");

        // Multi-line Linux 7.0 journalctl format
        let smc = "\
Dec 03 18:23:32 workstation kernel: amdgpu 0000:01:00.0:
                                    last message was failed ret is 0
";
        let st_smc = parse_kernel_amdgpu_faults(smc);
        assert!(st_smc.smc_fault);
        assert!(st_smc.has_any_fault());
        assert_eq!(st_smc.summary_label(), "SMC_FAULT");
        assert_eq!(st_smc.total_fault_lines, 1);

        let mixed = "\
amdgpu 0000:01:00.0: amdgpu: IB test failed on gfx (-110)
amdgpu 0000:01:00.0: GPU fault detected: 147 0x00000000 VM fault
amdgpu 0000:01:00.0: BACO reset failed
";
        let st_mix = parse_kernel_amdgpu_faults(mixed);
        assert!(st_mix.ib_test_failed);
        assert!(st_mix.vm_fault);
        assert!(st_mix.baco_reset);
        assert_eq!(st_mix.total_fault_lines, 3);
    }

    #[test]
    fn test_read_card_telemetry_synthetic_sysfs() {
        let root = make_temp_dir("card0");
        let dev = root.join("card0/device");
        let hwmon = dev.join("hwmon/hwmon3");
        fs::create_dir_all(&hwmon).unwrap();

        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev.join("device"), "0x67df\n").unwrap();
        fs::write(
            dev.join("uevent"),
            "DRIVER=amdgpu\nPCI_ID=1002:67DF\nPCI_SLOT_NAME=0000:01:00.0\n",
        )
        .unwrap();
        fs::write(
            dev.join("mem_info_vram_used"),
            format!("{}\n", 1024u64 * 1024 * 1024),
        )
        .unwrap();
        fs::write(
            dev.join("mem_info_vram_total"),
            format!("{}\n", 8192u64 * 1024 * 1024),
        )
        .unwrap();
        fs::write(dev.join("gpu_busy_percent"), "42\n").unwrap();
        fs::write(dev.join("power_dpm_force_performance_level"), "high\n").unwrap();
        fs::write(dev.join("pp_dpm_sclk"), "0: 300Mhz\n7: 1250Mhz *\n").unwrap();
        fs::write(dev.join("pp_dpm_mclk"), "0: 300Mhz\n2: 1750Mhz *\n").unwrap();
        fs::write(hwmon.join("temp1_input"), "54000\n").unwrap();
        fs::write(hwmon.join("fan1_input"), "1650\n").unwrap();
        fs::write(hwmon.join("power1_average"), "78500000\n").unwrap();

        let cards = find_amd_drm_cards_at(&root);
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].0, "card0");

        let tel = read_card_telemetry("card0", &dev, Some("polaris10"), false);
        assert_eq!(tel.pci_id, "1002:67DF");
        assert_eq!(tel.pci_slot.as_deref(), Some("0000:01:00.0"));
        assert!(tel.gpu_name.contains("Polaris 10"));
        assert_eq!(tel.vram_used_mib, Some(1024));
        assert_eq!(tel.vram_total_mib, Some(8192));
        assert_eq!(tel.vram_free_mib, Some(7168));
        assert_eq!(tel.gpu_busy_percent, Some(42));
        assert_eq!(tel.sclk.active_mhz, Some(1250));
        assert_eq!(tel.mclk.active_mhz, Some(1750));
        assert_eq!(tel.dpm_level.as_deref(), Some("high"));
        assert!((tel.temp_c.unwrap() - 54.0).abs() < 1e-6);
        assert_eq!(tel.fan_rpm, Some(1650));
        assert!((tel.power_w.unwrap() - 78.5).abs() < 1e-6);
        assert!(!tel.devcoredump);
        assert!(!tel.smc_reads_skipped);

        // Verify power1_input fallback and skip_smc_reads mode
        fs::remove_file(hwmon.join("power1_average")).unwrap();
        fs::write(hwmon.join("power1_input"), "31200000\n").unwrap();
        let hw = read_hwmon_telemetry(&dev);
        assert!((hw.power_w.unwrap() - 31.2).abs() < 1e-6);

        let tel_skip = read_card_telemetry("card0", &dev, Some("polaris10"), true);
        assert_eq!(tel_skip.vram_free_mib, Some(7168));
        assert_eq!(tel_skip.gpu_busy_percent, None);
        assert_eq!(tel_skip.temp_c, None);
        assert!(tel_skip.smc_reads_skipped);

        let _ = fs::remove_dir_all(&root);
    }
}
