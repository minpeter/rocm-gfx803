use std::fs;
use std::path::Path;
use std::process::ExitCode;

use crate::sysfs::{
    discover_kfd_gpu_nodes, find_amd_drm_cards, probe_kernel_amdgpu_faults, read_card_telemetry,
    CardTelemetry, KernelFaultStatus,
};
use crate::util::{json_escape, opt_u64_json};

pub const DEFAULT_MIN_FREE_MIB: u64 = 2048;

const KNOWN_GPU_CONSUMERS: &[&str] = &[
    "qemu-system",
    "vllm",
    "llama-server",
    "llama-cli",
    "ollama",
    "blender",
    "comfyui",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardArgs {
    pub min_free_mib: u64,
    pub as_json: bool,
    pub help: bool,
}

impl Default for GuardArgs {
    fn default() -> Self {
        Self {
            min_free_mib: DEFAULT_MIN_FREE_MIB,
            as_json: false,
            help: false,
        }
    }
}

pub fn parse_guard_args(args: &[String]) -> Result<GuardArgs, String> {
    let mut parsed = GuardArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                parsed.as_json = true;
                i += 1;
            }
            "--min-free-mib" => {
                if i + 1 >= args.len() {
                    return Err("--min-free-mib requires an integer value (MiB)".to_string());
                }
                let val = args[i + 1]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --min-free-mib value: '{}'", args[i + 1]))?;
                parsed.min_free_mib = val;
                i += 2;
            }
            arg if arg.starts_with("--min-free-mib=") => {
                let raw = &arg["--min-free-mib=".len()..];
                let val = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --min-free-mib value: '{raw}'"))?;
                parsed.min_free_mib = val;
                i += 1;
            }
            "-h" | "--help" => {
                parsed.help = true;
                return Ok(parsed);
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }
    Ok(parsed)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuProcessInfo {
    pub pid: u32,
    pub comm: String,
    pub cmdline: String,
    pub reason: String,
}

fn exe_basename(arg0: &str) -> &str {
    arg0.rsplit('/').next().unwrap_or(arg0)
}

fn matches_exe_name(name: &str, needle: &str) -> bool {
    name == needle
        || name.starts_with(&format!("{needle}-"))
        || name.starts_with(&format!("{needle}."))
        || (needle == "qemu-system" && name.starts_with("qemu-system"))
}

fn match_known_gpu_consumer(comm: &str, argv: &[String]) -> Option<&'static str> {
    let comm_l = comm.to_ascii_lowercase();
    let arg0_base = argv
        .first()
        .map(|s| exe_basename(s).to_ascii_lowercase())
        .unwrap_or_default();

    if let Some(&needle) = KNOWN_GPU_CONSUMERS
        .iter()
        .find(|&&n| matches_exe_name(&comm_l, n) || matches_exe_name(&arg0_base, n))
    {
        return Some(needle);
    }

    if comm_l.starts_with("python") || arg0_base.starts_with("python") {
        for arg in argv.iter().skip(1) {
            let arg_l = arg.to_ascii_lowercase();
            let base = exe_basename(&arg_l);
            if base == "vllm"
                || arg_l.starts_with("vllm.")
                || arg_l.contains("/vllm/")
                || arg_l.ends_with("/vllm")
            {
                return Some("vllm");
            }
            if base == "comfyui"
                || arg_l.contains("/comfyui/")
                || arg_l.ends_with("/comfyui")
                || base.starts_with("comfyui")
            {
                return Some("comfyui");
            }
        }
    }

    None
}

fn read_proc_argv(path: &Path) -> Vec<String> {
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

fn format_cmdline_preview(argv: &[String]) -> String {
    let joined = argv.join(" ");
    if joined.len() > 160 {
        let mut truncated: String = joined.chars().take(157).collect();
        truncated.push_str("...");
        truncated
    } else {
        joined
    }
}

fn scan_proc_gpu_fds(fd_dir: &Path) -> Option<String> {
    let Ok(entries) = fs::read_dir(fd_dir) else {
        return None;
    };
    for entry in entries.flatten() {
        if let Ok(target) = fs::read_link(entry.path()) {
            let s = target.to_string_lossy();
            if s == "/dev/kfd" || s.starts_with("/dev/dri/renderD") {
                return Some(format!("fd:{s}"));
            }
        }
    }
    None
}

/// Scans `proc_root` (`/proc` or a synthetic test fixture) for running processes
/// holding `/dev/kfd`, `/dev/dri/renderD*`, or matching known GPU workloads.
pub fn scan_gpu_processes_at(proc_root: &Path, self_pid: u32) -> Vec<GpuProcessInfo> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir(proc_root) else {
        return found;
    };

    let mut pids: Vec<u32> = entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .filter(|&pid| pid != self_pid)
        .collect();
    pids.sort_unstable();

    for pid in pids {
        let dir = proc_root.join(pid.to_string());
        let comm = fs::read_to_string(dir.join("comm"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let argv = read_proc_argv(&dir.join("cmdline"));

        let mut reasons = Vec::new();
        if let Some(matched) = match_known_gpu_consumer(&comm, &argv) {
            reasons.push(format!("proc:{matched}"));
        }
        if let Some(fd_reason) = scan_proc_gpu_fds(&dir.join("fd")) {
            reasons.push(fd_reason);
        }

        if !reasons.is_empty() {
            found.push(GpuProcessInfo {
                pid,
                comm,
                cmdline: format_cmdline_preview(&argv),
                reason: reasons.join(", "),
            });
        }
    }

    found
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardSeverity {
    Warn,
    Fail,
}

impl GuardSeverity {
    pub fn as_str(&self) -> &'static str {
        match self {
            GuardSeverity::Warn => "warn",
            GuardSeverity::Fail => "fail",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            GuardSeverity::Warn => "WARN",
            GuardSeverity::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardFinding {
    pub severity: GuardSeverity,
    pub category: String,
    pub message: String,
    pub recommendation: String,
}

#[derive(Debug, Clone)]
pub struct GuardReport {
    pub safe: bool,
    pub exit_code: u8,
    pub min_free_mib: u64,
    pub cards: Vec<CardTelemetry>,
    pub gpu_processes: Vec<GpuProcessInfo>,
    pub kernel_health: KernelFaultStatus,
    pub findings: Vec<GuardFinding>,
    pub recommendations: Vec<String>,
}

fn push_unique_rec(recs: &mut Vec<String>, rec: &str) {
    if !recs.iter().any(|r| r == rec) {
        recs.push(rec.to_string());
    }
}

pub fn evaluate_guard(
    min_free_mib: u64,
    cards: Vec<CardTelemetry>,
    gpu_processes: Vec<GpuProcessInfo>,
    kernel_health: KernelFaultStatus,
) -> GuardReport {
    let mut findings = Vec::new();
    let mut recommendations = Vec::new();

    if cards.is_empty() {
        let rec =
            "Verify an AMD Polaris GPU (vendor 0x1002) is bound to amdgpu under /sys/class/drm/."
                .to_string();
        findings.push(GuardFinding {
            severity: GuardSeverity::Fail,
            category: "gpu_presence".to_string(),
            message: "No AMD (0x1002) DRM card detected under /sys/class/drm/.".to_string(),
            recommendation: rec.clone(),
        });
        push_unique_rec(&mut recommendations, &rec);
    }

    for c in &cards {
        match (c.vram_free_mib, c.vram_used_mib, c.vram_total_mib) {
            (Some(free), Some(used), Some(total)) if free < min_free_mib => {
                let rec = "Set GFX803_SDPA_AUTOLOAD=1 (drops SDPA VRAM from 4.9 GiB -> 16 MiB), lower batch/context size, or pause competing GPU workloads.".to_string();
                findings.push(GuardFinding {
                    severity: GuardSeverity::Fail,
                    category: "vram_headroom".to_string(),
                    message: format!(
                        "{} has only {} MiB free ({} / {} MiB used), below --min-free-mib {}",
                        c.card, free, used, total, min_free_mib
                    ),
                    recommendation: rec.clone(),
                });
                push_unique_rec(&mut recommendations, &rec);
            }
            (None, _, _) => {
                let rec =
                    "Ensure amdgpu sysfs mem_info_vram_* attributes are readable.".to_string();
                findings.push(GuardFinding {
                    severity: GuardSeverity::Warn,
                    category: "vram_headroom".to_string(),
                    message: format!("{}: VRAM usage metrics unavailable from sysfs", c.card),
                    recommendation: rec.clone(),
                });
                push_unique_rec(&mut recommendations, &rec);
            }
            _ => {}
        }

        if c.devcoredump {
            let rec = "Inspect or clear /sys/class/drm/<card>/device/devcoredump/data; if ROCm hangs, reboot host to recover the Polaris GPU cleanly.".to_string();
            findings.push(GuardFinding {
                severity: GuardSeverity::Fail,
                category: "devcoredump".to_string(),
                message: format!(
                    "{}: GPU devcoredump present (/sys/class/drm/{}/device/devcoredump/data)",
                    c.card, c.card
                ),
                recommendation: rec.clone(),
            });
            push_unique_rec(&mut recommendations, &rec);
        }
    }

    if !gpu_processes.is_empty() {
        let proc_list: Vec<String> = gpu_processes
            .iter()
            .take(5)
            .map(|p| format!("{} (pid {}, {})", p.comm, p.pid, p.reason))
            .collect();
        let rec = "Pause or stop competing GPU workloads before launching heavy ROCm/PyTorch jobs, or set GFX803_SDPA_AUTOLOAD=1 to minimize VRAM footprint.".to_string();
        findings.push(GuardFinding {
            severity: GuardSeverity::Warn,
            category: "gpu_contention".to_string(),
            message: format!(
                "{} active GPU consumer process(es) detected: {}",
                gpu_processes.len(),
                proc_list.join("; ")
            ),
            recommendation: rec.clone(),
        });
        push_unique_rec(&mut recommendations, &rec);
    }

    if kernel_health.has_any_fault() {
        let mut flags = Vec::new();
        if kernel_health.smc_fault {
            flags.push("SMC fault (last message was failed)");
        }
        if kernel_health.ib_test_failed {
            flags.push("IB test failed");
        }
        if kernel_health.vm_fault {
            flags.push("VM fault");
        }
        if kernel_health.baco_reset {
            flags.push("BACO/GPU reset");
        }
        let rec = "Do NOT launch new ROCm/KFD workloads while amdgpu SMC/BACO faults are active; reboot host (or power-cycle PCIe device) to restore healthy SMU/KFD state.".to_string();
        findings.push(GuardFinding {
            severity: GuardSeverity::Fail,
            category: "amdgpu_fault".to_string(),
            message: format!(
                "Kernel amdgpu fault signal(s) detected: {} ({} log match(es))",
                flags.join(", "),
                kernel_health.total_fault_lines
            ),
            recommendation: rec.clone(),
        });
        push_unique_rec(&mut recommendations, &rec);
    }

    let safe = findings.is_empty();
    let exit_code = if safe { 0 } else { 2 };

    GuardReport {
        safe,
        exit_code,
        min_free_mib,
        cards,
        gpu_processes,
        kernel_health,
        findings,
        recommendations,
    }
}

pub fn format_guard_text(report: &GuardReport) -> String {
    let verdict = if report.safe {
        "SAFE (ready to launch)"
    } else {
        "UNSAFE (warnings/contention/fault detected)"
    };
    let mut out = format!(
        "=== gfx803 guard v{} — {verdict} ===\n\
         VRAM threshold : >= {} MiB free\n",
        env!("CARGO_PKG_VERSION"),
        report.min_free_mib,
    );

    for c in &report.cards {
        let vram = match (c.vram_used_mib, c.vram_total_mib, c.vram_free_mib) {
            (Some(u), Some(t), Some(f)) => {
                format!("{f} MiB free ({u} / {t} MiB used)")
            }
            _ => "unavailable".to_string(),
        };
        out.push_str(&format!(
            "Card {} ({}) : {vram}, devcoredump={}\n",
            c.card, c.pci_id, c.devcoredump
        ));
    }

    out.push_str(&format!(
        "GPU processes  : {} detected\n",
        report.gpu_processes.len()
    ));
    for p in &report.gpu_processes {
        out.push_str(&format!(
            "  - pid={} comm={} [{}] {}\n",
            p.pid, p.comm, p.reason, p.cmdline
        ));
    }

    out.push_str(&format!(
        "amdgpu health  : {}\n",
        report.kernel_health.summary_label()
    ));

    if report.findings.is_empty() {
        out.push_str("\n[PASS] All shared-GPU preflight checks passed (exit 0).\n");
    } else {
        out.push('\n');
        for f in &report.findings {
            out.push_str(&format!(
                "[{}] {}: {}\n",
                f.severity.label(),
                f.category,
                f.message
            ));
        }
        out.push_str("\nRecommendations:\n");
        for r in &report.recommendations {
            out.push_str(&format!("  * {r}\n"));
        }
    }

    out
}

pub fn format_guard_json(report: &GuardReport) -> String {
    let any_devcoredump = report.cards.iter().any(|c| c.devcoredump);
    let mut out = format!(
        "{{\n\
         \x20\x20\"schema\": \"minpeter/rocm-gfx803/cli-guard-v1\",\n\
         \x20\x20\"cli_version\": \"{}\",\n\
         \x20\x20\"safe\": {},\n\
         \x20\x20\"exit_code\": {},\n\
         \x20\x20\"min_free_mib\": {},\n\
         \x20\x20\"amdgpu_health\": {{\n\
         \x20\x20\x20\x20\"label\": \"{}\",\n\
         \x20\x20\x20\x20\"smc_fault\": {},\n\
         \x20\x20\x20\x20\"ib_test_failed\": {},\n\
         \x20\x20\x20\x20\"vm_fault\": {},\n\
         \x20\x20\x20\x20\"baco_reset\": {},\n\
         \x20\x20\x20\x20\"devcoredump\": {any_devcoredump},\n\
         \x20\x20\x20\x20\"recent_fault_count\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"cards\": [",
        env!("CARGO_PKG_VERSION"),
        report.safe,
        report.exit_code,
        report.min_free_mib,
        report.kernel_health.summary_label(),
        report.kernel_health.smc_fault,
        report.kernel_health.ib_test_failed,
        report.kernel_health.vm_fault,
        report.kernel_health.baco_reset,
        report.kernel_health.total_fault_lines,
    );

    if !report.cards.is_empty() {
        out.push('\n');
        for (i, c) in report.cards.iter().enumerate() {
            let comma = if i + 1 < report.cards.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{ \"card\": \"{}\", \"pci_id\": \"{}\", \"vram_used_mib\": {}, \"vram_total_mib\": {}, \"vram_free_mib\": {}, \"devcoredump\": {} }}{comma}\n",
                json_escape(&c.card),
                json_escape(&c.pci_id),
                opt_u64_json(c.vram_used_mib),
                opt_u64_json(c.vram_total_mib),
                opt_u64_json(c.vram_free_mib),
                c.devcoredump,
            ));
        }
        out.push_str("  ],\n");
    } else {
        out.push_str("],\n");
    }

    out.push_str("  \"gpu_processes\": [");
    if !report.gpu_processes.is_empty() {
        out.push('\n');
        for (i, p) in report.gpu_processes.iter().enumerate() {
            let comma = if i + 1 < report.gpu_processes.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "    {{ \"pid\": {}, \"comm\": \"{}\", \"reason\": \"{}\", \"cmdline\": \"{}\" }}{comma}\n",
                p.pid,
                json_escape(&p.comm),
                json_escape(&p.reason),
                json_escape(&p.cmdline),
            ));
        }
        out.push_str("  ],\n");
    } else {
        out.push_str("],\n");
    }

    out.push_str("  \"findings\": [");
    if !report.findings.is_empty() {
        out.push('\n');
        for (i, f) in report.findings.iter().enumerate() {
            let comma = if i + 1 < report.findings.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "    {{ \"severity\": \"{}\", \"category\": \"{}\", \"message\": \"{}\", \"recommendation\": \"{}\" }}{comma}\n",
                f.severity.as_str(),
                json_escape(&f.category),
                json_escape(&f.message),
                json_escape(&f.recommendation),
            ));
        }
        out.push_str("  ],\n");
    } else {
        out.push_str("],\n");
    }

    out.push_str("  \"recommendations\": [");
    if !report.recommendations.is_empty() {
        out.push('\n');
        for (i, r) in report.recommendations.iter().enumerate() {
            let comma = if i + 1 < report.recommendations.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!("    \"{}\"{comma}\n", json_escape(r)));
        }
        out.push_str("  ]\n}");
    } else {
        out.push_str("]\n}");
    }

    out
}

pub fn run_subcommand_guard(args: &[String]) -> ExitCode {
    let parsed = match parse_guard_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 guard: {e}\nUsage: gfx803 guard [--min-free-mib N] [--json]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 guard [--min-free-mib N] [--json]");
        println!("Shared-GPU safety preflight before launching heavy ROCm/PyTorch jobs.");
        println!("Checks free VRAM, competing GPU processes (/proc), devcoredump, and amdgpu SMC/BACO/VM faults.");
        println!("Exit codes: 0 = safe, 2 = warnings/contention/fault detected.");
        println!("Options:");
        println!("  --min-free-mib N   Minimum required free VRAM in MiB (default: 2048)");
        println!("  --json             Emit machine-readable JSON (schema: minpeter/rocm-gfx803/cli-guard-v1)");
        return ExitCode::SUCCESS;
    }

    let kernel_health = probe_kernel_amdgpu_faults();
    let kfd_nodes = discover_kfd_gpu_nodes();
    let drm_cards = find_amd_drm_cards();
    // Guard only needs VRAM, PCI metadata, and devcoredump — skip SMC sysfs reads so it never hangs.
    let cards: Vec<CardTelemetry> = drm_cards
        .iter()
        .enumerate()
        .map(|(idx, (card, dev))| {
            let kfd_name = kfd_nodes.get(idx).map(|n| n.marketing_name.as_str());
            read_card_telemetry(card, dev, kfd_name, true)
        })
        .collect();
    let procs = scan_gpu_processes_at(Path::new("/proc"), std::process::id());

    let report = evaluate_guard(parsed.min_free_mib, cards, procs, kernel_health);
    if parsed.as_json {
        println!("{}", format_guard_json(&report));
    } else {
        print!("{}", format_guard_text(&report));
    }
    ExitCode::from(report.exit_code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysfs::DpmClockInfo;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gfx803-guard-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_card(free_mib: u64, total_mib: u64, devcoredump: bool) -> CardTelemetry {
        let used = total_mib.saturating_sub(free_mib);
        CardTelemetry {
            card: "card0".to_string(),
            gpu_name: "AMD Radeon RX 570".to_string(),
            pci_id: "1002:67DF".to_string(),
            pci_slot: Some("0000:01:00.0".to_string()),
            vram_used_mib: Some(used),
            vram_total_mib: Some(total_mib),
            vram_free_mib: Some(free_mib),
            vram_used_pct: Some((used as f64 / total_mib as f64) * 100.0),
            gpu_busy_percent: None,
            sclk: DpmClockInfo::default(),
            mclk: DpmClockInfo::default(),
            dpm_level: None,
            temp_c: None,
            fan_rpm: None,
            power_w: None,
            devcoredump,
            smc_reads_skipped: true,
        }
    }

    #[test]
    fn test_parse_guard_args() {
        let def = parse_guard_args(&svec(&[])).unwrap();
        assert_eq!(def.min_free_mib, 2048);
        assert!(!def.as_json);

        let p = parse_guard_args(&svec(&["--min-free-mib", "4096", "--json"])).unwrap();
        assert_eq!(p.min_free_mib, 4096);
        assert!(p.as_json);

        let eq = parse_guard_args(&svec(&["--min-free-mib=1024"])).unwrap();
        assert_eq!(eq.min_free_mib, 1024);

        let help = parse_guard_args(&svec(&["-h"])).unwrap();
        assert!(help.help);

        assert!(parse_guard_args(&svec(&["--min-free-mib"])).is_err());
        assert!(parse_guard_args(&svec(&["--min-free-mib=nope"])).is_err());
        assert!(parse_guard_args(&svec(&["--bogus"])).is_err());
    }

    #[test]
    fn test_scan_gpu_processes_synthetic_proc() {
        let root = make_temp_dir("proc");

        // PID 100: qemu-system matched by comm/cmdline
        let p100 = root.join("100");
        fs::create_dir_all(p100.join("fd")).unwrap();
        fs::write(p100.join("comm"), "qemu-system-x86\n").unwrap();
        fs::write(
            p100.join("cmdline"),
            b"/usr/bin/qemu-system-x86_64\0-vga\0virtio\0",
        )
        .unwrap();

        // PID 200: python holding /dev/kfd fd
        let p200 = root.join("200");
        fs::create_dir_all(p200.join("fd")).unwrap();
        fs::write(p200.join("comm"), "python3\n").unwrap();
        fs::write(p200.join("cmdline"), b"python3\0train.py\0").unwrap();
        symlink("/dev/kfd", p200.join("fd/3")).unwrap();

        // PID 300: unrelated bash process (must NOT be flagged)
        let p300 = root.join("300");
        fs::create_dir_all(p300.join("fd")).unwrap();
        fs::write(p300.join("comm"), "bash\n").unwrap();
        fs::write(p300.join("cmdline"), b"/bin/bash\0").unwrap();

        // PID 301: earlyoom mentioning qemu-system in --avoid regex (must NOT be flagged)
        let p301 = root.join("301");
        fs::create_dir_all(p301.join("fd")).unwrap();
        fs::write(p301.join("comm"), "earlyoom\n").unwrap();
        fs::write(
            p301.join("cmdline"),
            b"/usr/bin/earlyoom\0--avoid\0(qemu-system-x86)\0",
        )
        .unwrap();

        // PID 302: python running mcp-for-blender (must NOT be flagged as blender 3D app)
        let p302 = root.join("302");
        fs::create_dir_all(p302.join("fd")).unwrap();
        fs::write(p302.join("comm"), "python\n").unwrap();
        fs::write(
            p302.join("cmdline"),
            b"/usr/bin/python\0/opt/bin/mcp-for-blender\0",
        )
        .unwrap();

        // PID 305: python running vLLM server (MUST be flagged)
        let p305 = root.join("305");
        fs::create_dir_all(p305.join("fd")).unwrap();
        fs::write(p305.join("comm"), "python3\n").unwrap();
        fs::write(
            p305.join("cmdline"),
            b"python3\0-m\0vllm.entrypoints.openai.api_server\0",
        )
        .unwrap();

        // PID 400: self_pid (must be skipped even if matching)
        let p400 = root.join("400");
        fs::create_dir_all(p400.join("fd")).unwrap();
        fs::write(p400.join("comm"), "ollama\n").unwrap();

        let found = scan_gpu_processes_at(&root, 400);
        assert_eq!(found.len(), 3);
        assert_eq!(found[0].pid, 100);
        assert!(found[0].reason.contains("proc:qemu-system"));
        assert_eq!(found[1].pid, 200);
        assert!(found[1].reason.contains("fd:/dev/kfd"));
        assert_eq!(found[2].pid, 305);
        assert!(found[2].reason.contains("proc:vllm"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_evaluate_guard_safe_and_unsafe_paths() {
        // 1. Healthy & safe -> exit 0
        let safe_rep = evaluate_guard(
            2048,
            vec![make_card(7000, 8192, false)],
            vec![],
            KernelFaultStatus::default(),
        );
        assert!(safe_rep.safe);
        assert_eq!(safe_rep.exit_code, 0);
        assert!(safe_rep.findings.is_empty());
        let json = format_guard_json(&safe_rep);
        assert!(json.contains("\"schema\": \"minpeter/rocm-gfx803/cli-guard-v1\""));
        assert!(json.contains("\"safe\": true"));
        assert!(json.contains("\"exit_code\": 0"));

        // 2. Low VRAM + competing process + devcoredump + SMC fault -> exit 2
        let unsafe_rep = evaluate_guard(
            2048,
            vec![make_card(1024, 8192, true)],
            vec![GpuProcessInfo {
                pid: 4242,
                comm: "llama-server".to_string(),
                cmdline: "llama-server -m model.gguf".to_string(),
                reason: "proc:llama-server, fd:/dev/dri/renderD128".to_string(),
            }],
            KernelFaultStatus {
                smc_fault: true,
                total_fault_lines: 5,
                recent_faults: vec!["last message was failed ret is 0".to_string()],
                ..Default::default()
            },
        );
        assert!(!unsafe_rep.safe);
        assert_eq!(unsafe_rep.exit_code, 2);
        assert_eq!(unsafe_rep.findings.len(), 4);
        assert!(unsafe_rep
            .recommendations
            .iter()
            .any(|r| r.contains("GFX803_SDPA_AUTOLOAD=1")));

        let text = format_guard_text(&unsafe_rep);
        assert!(text.contains("UNSAFE"));
        assert!(text.contains("GFX803_SDPA_AUTOLOAD=1"));
        assert!(text.contains("llama-server"));
        assert!(text.contains("devcoredump"));
        assert!(text.contains("SMC_FAULT"));

        let ujson = format_guard_json(&unsafe_rep);
        assert!(ujson.contains("\"safe\": false"));
        assert!(ujson.contains("\"exit_code\": 2"));
        assert!(ujson.contains("\"smc_fault\": true"));
        assert!(ujson.contains("\"devcoredump\": true"));
        assert!(ujson.contains("GFX803_SDPA_AUTOLOAD=1"));
    }
}
