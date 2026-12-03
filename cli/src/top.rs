use std::io::{self, IsTerminal, Write};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::sysfs::{
    discover_kfd_gpu_nodes, find_amd_drm_cards, probe_kernel_amdgpu_faults, read_card_telemetry,
    CardTelemetry, DpmClockInfo, KernelFaultStatus,
};
use crate::util::{json_escape, opt_f64_json, opt_str_json, opt_u32_json, opt_u64_json};

pub const DEFAULT_TOP_INTERVAL_MS: u64 = 1000;
pub const MIN_TOP_INTERVAL_MS: u64 = 50;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopArgs {
    pub once: bool,
    pub interval_ms: u64,
    pub as_json: bool,
    pub card: Option<String>,
    pub help: bool,
}

impl Default for TopArgs {
    fn default() -> Self {
        Self {
            once: false,
            interval_ms: DEFAULT_TOP_INTERVAL_MS,
            as_json: false,
            card: None,
            help: false,
        }
    }
}

pub fn parse_top_args(args: &[String]) -> Result<TopArgs, String> {
    let mut parsed = TopArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--once" => {
                parsed.once = true;
                i += 1;
            }
            "--json" => {
                parsed.as_json = true;
                i += 1;
            }
            "--interval-ms" => {
                if i + 1 >= args.len() {
                    return Err("--interval-ms requires a positive integer (ms)".to_string());
                }
                let val = args[i + 1]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --interval-ms value: '{}'", args[i + 1]))?;
                if val < MIN_TOP_INTERVAL_MS {
                    return Err(format!(
                        "--interval-ms must be at least {MIN_TOP_INTERVAL_MS} ms"
                    ));
                }
                parsed.interval_ms = val;
                i += 2;
            }
            arg if arg.starts_with("--interval-ms=") => {
                let raw = &arg["--interval-ms=".len()..];
                let val = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --interval-ms value: '{raw}'"))?;
                if val < MIN_TOP_INTERVAL_MS {
                    return Err(format!(
                        "--interval-ms must be at least {MIN_TOP_INTERVAL_MS} ms"
                    ));
                }
                parsed.interval_ms = val;
                i += 1;
            }
            "--card" => {
                if i + 1 >= args.len() {
                    return Err("--card requires a DRM card name (e.g. card0)".to_string());
                }
                let val = &args[i + 1];
                if val.is_empty() {
                    return Err("--card requires a non-empty card name".to_string());
                }
                parsed.card = Some(val.clone());
                i += 2;
            }
            arg if arg.starts_with("--card=") => {
                let val = &arg["--card=".len()..];
                if val.is_empty() {
                    return Err("--card= requires a non-empty card name".to_string());
                }
                parsed.card = Some(val.to_string());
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

#[derive(Debug, Clone)]
pub struct TopSnapshot {
    pub timestamp_unix_s: u64,
    pub cards: Vec<CardTelemetry>,
    pub kernel_health: KernelFaultStatus,
}

pub fn format_vram_bar(used_mib: u64, total_mib: u64, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let filled = if total_mib == 0 {
        0
    } else {
        let ratio = (used_mib.min(total_mib) as f64) / (total_mib as f64);
        ((ratio * width as f64).round() as usize).min(width)
    };
    let empty = width.saturating_sub(filled);
    format!("[{}{}]", "#".repeat(filled), "-".repeat(empty))
}

fn format_clock_short(info: &DpmClockInfo, smc_skipped: bool) -> String {
    match (info.active_mhz, info.max_mhz) {
        (Some(a), Some(m)) => format!("{a} / {m} MHz"),
        (Some(a), None) => format!("{a} MHz"),
        (None, Some(m)) => format!("? / {m} MHz"),
        (None, None) if smc_skipped => "unavailable (SMC fault)".to_string(),
        (None, None) => "n/a".to_string(),
    }
}

pub fn format_top_text(snap: &TopSnapshot) -> String {
    let any_devcoredump = snap.cards.iter().any(|c| c.devcoredump);
    let health_label = if snap.kernel_health.has_any_fault() || any_devcoredump {
        if any_devcoredump && !snap.kernel_health.has_any_fault() {
            "DEVCOREDUMP"
        } else {
            snap.kernel_health.summary_label()
        }
    } else {
        "OK"
    };

    let mut out = format!(
        "=== gfx803 top v{} | amdgpu health: {} ===\n",
        env!("CARGO_PKG_VERSION"),
        health_label,
    );

    if snap.cards.is_empty() {
        out.push_str("No AMD (0x1002) DRM cards detected under /sys/class/drm/.\n");
    } else {
        for c in &snap.cards {
            let slot_str = c
                .pci_slot
                .as_deref()
                .map(|s| format!(" @ {s}"))
                .unwrap_or_default();
            out.push_str(&format!(
                "\n[{card}] {name} (PCI {pci}{slot})\n",
                card = c.card,
                name = c.gpu_name,
                pci = c.pci_id,
                slot = slot_str,
            ));

            let vram_line = match (
                c.vram_used_mib,
                c.vram_total_mib,
                c.vram_free_mib,
                c.vram_used_pct,
            ) {
                (Some(u), Some(t), Some(f), Some(pct)) => format!(
                    "{bar} {u} / {t} MiB ({pct:.1}% used, {f} MiB free)",
                    bar = format_vram_bar(u, t, 24),
                ),
                _ => "unavailable".to_string(),
            };
            let busy_str = match c.gpu_busy_percent {
                Some(b) => format!("{b}%"),
                None if c.smc_reads_skipped => "unavailable (SMC fault)".to_string(),
                None => "n/a".to_string(),
            };
            let dpm_str = match c.dpm_level.as_deref() {
                Some(lvl) => lvl.to_string(),
                None if c.smc_reads_skipped => "unavailable (SMC fault)".to_string(),
                None => "n/a".to_string(),
            };
            let temp_str = match c.temp_c {
                Some(t) => format!("{t:.1} C"),
                None if c.smc_reads_skipped => "n/a (SMC fault)".to_string(),
                None => "n/a".to_string(),
            };
            let fan_str = match c.fan_rpm {
                Some(r) => format!("{r} RPM"),
                None if c.smc_reads_skipped => "n/a".to_string(),
                None => "n/a".to_string(),
            };
            let power_str = match c.power_w {
                Some(w) => format!("{w:.1} W"),
                None if c.smc_reads_skipped => "n/a".to_string(),
                None => "n/a".to_string(),
            };

            out.push_str(&format!("  VRAM        : {vram_line}\n"));
            out.push_str(&format!(
                "  GPU Busy    : {busy_str:<24} DPM Level : {dpm_str}\n"
            ));
            out.push_str(&format!(
                "  SCLK        : {:<24} MCLK      : {}\n",
                format_clock_short(&c.sclk, c.smc_reads_skipped),
                format_clock_short(&c.mclk, c.smc_reads_skipped),
            ));
            out.push_str(&format!(
                "  Temp / Fan  : {temp_str:<12} / {fan_str:<9} Power     : {power_str}\n"
            ));
            if c.devcoredump {
                out.push_str(
                    "  Devcoredump : PRESENT (/sys/class/drm/<card>/device/devcoredump/data)\n",
                );
            }
        }
    }

    if snap.kernel_health.has_any_fault() {
        out.push_str(&format!(
            "\n[WARN] amdgpu fault/BACO signals detected (smc_fault={}, ib_test_failed={}, vm_fault={}, baco_reset={}, matches={}):\n",
            snap.kernel_health.smc_fault,
            snap.kernel_health.ib_test_failed,
            snap.kernel_health.vm_fault,
            snap.kernel_health.baco_reset,
            snap.kernel_health.total_fault_lines,
        ));
        for line in &snap.kernel_health.recent_faults {
            out.push_str(&format!("  - {line}\n"));
        }
    }

    out
}

pub fn format_top_json(snap: &TopSnapshot) -> String {
    let any_devcoredump = snap.cards.iter().any(|c| c.devcoredump);
    let health_status = if snap.kernel_health.has_any_fault() || any_devcoredump {
        if any_devcoredump && !snap.kernel_health.has_any_fault() {
            "devcoredump"
        } else {
            "fault"
        }
    } else {
        "ok"
    };

    let mut out = format!(
        "{{\n\
         \x20\x20\"schema\": \"minpeter/rocm-gfx803/cli-top-v1\",\n\
         \x20\x20\"cli_version\": \"{}\",\n\
         \x20\x20\"timestamp_unix_s\": {},\n\
         \x20\x20\"amdgpu_health\": {{\n\
         \x20\x20\x20\x20\"status\": \"{health_status}\",\n\
         \x20\x20\x20\x20\"label\": \"{}\",\n\
         \x20\x20\x20\x20\"smc_fault\": {},\n\
         \x20\x20\x20\x20\"ib_test_failed\": {},\n\
         \x20\x20\x20\x20\"vm_fault\": {},\n\
         \x20\x20\x20\x20\"baco_reset\": {},\n\
         \x20\x20\x20\x20\"devcoredump\": {any_devcoredump},\n\
         \x20\x20\x20\x20\"recent_fault_count\": {},\n\
         \x20\x20\x20\x20\"recent_faults\": [",
        env!("CARGO_PKG_VERSION"),
        snap.timestamp_unix_s,
        snap.kernel_health.summary_label(),
        snap.kernel_health.smc_fault,
        snap.kernel_health.ib_test_failed,
        snap.kernel_health.vm_fault,
        snap.kernel_health.baco_reset,
        snap.kernel_health.total_fault_lines,
    );
    for (i, line) in snap.kernel_health.recent_faults.iter().enumerate() {
        let sep = if i + 1 < snap.kernel_health.recent_faults.len() {
            ", "
        } else {
            ""
        };
        out.push_str(&format!("\"{}\"{sep}", json_escape(line)));
    }
    out.push_str("]\n  },\n  \"cards\": [");
    if snap.cards.is_empty() {
        out.push_str("]\n}");
        return out;
    }
    out.push('\n');
    for (i, c) in snap.cards.iter().enumerate() {
        let comma = if i + 1 < snap.cards.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\n\
             \x20\x20\x20\x20\x20\x20\"card\": \"{}\",\n\
             \x20\x20\x20\x20\x20\x20\"gpu_name\": \"{}\",\n\
             \x20\x20\x20\x20\x20\x20\"pci_id\": \"{}\",\n\
             \x20\x20\x20\x20\x20\x20\"pci_slot\": {},\n\
             \x20\x20\x20\x20\x20\x20\"vram\": {{ \"used_mib\": {}, \"total_mib\": {}, \"free_mib\": {}, \"used_percent\": {} }},\n\
             \x20\x20\x20\x20\x20\x20\"gpu_busy_percent\": {},\n\
             \x20\x20\x20\x20\x20\x20\"dpm_level\": {},\n\
             \x20\x20\x20\x20\x20\x20\"sclk\": {{ \"active_mhz\": {}, \"max_mhz\": {} }},\n\
             \x20\x20\x20\x20\x20\x20\"mclk\": {{ \"active_mhz\": {}, \"max_mhz\": {} }},\n\
             \x20\x20\x20\x20\x20\x20\"temp_c\": {},\n\
             \x20\x20\x20\x20\x20\x20\"fan_rpm\": {},\n\
             \x20\x20\x20\x20\x20\x20\"power_w\": {},\n\
             \x20\x20\x20\x20\x20\x20\"devcoredump\": {},\n\
             \x20\x20\x20\x20\x20\x20\"smc_reads_skipped\": {}\n\
             \x20\x20\x20\x20}}{comma}\n",
            json_escape(&c.card),
            json_escape(&c.gpu_name),
            json_escape(&c.pci_id),
            opt_str_json(c.pci_slot.as_deref()),
            opt_u64_json(c.vram_used_mib),
            opt_u64_json(c.vram_total_mib),
            opt_u64_json(c.vram_free_mib),
            opt_f64_json(c.vram_used_pct, 1),
            opt_u32_json(c.gpu_busy_percent),
            opt_str_json(c.dpm_level.as_deref()),
            opt_u32_json(c.sclk.active_mhz),
            opt_u32_json(c.sclk.max_mhz),
            opt_u32_json(c.mclk.active_mhz),
            opt_u32_json(c.mclk.max_mhz),
            opt_f64_json(c.temp_c, 1),
            opt_u32_json(c.fan_rpm),
            opt_f64_json(c.power_w, 1),
            c.devcoredump,
            c.smc_reads_skipped,
        ));
    }
    out.push_str("  ]\n}");
    out
}

fn collect_top_snapshot(card_filter: Option<&str>) -> TopSnapshot {
    let timestamp_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    // Check kernel health FIRST so we avoid poking SMC mailbox sysfs files if the GPU SMC is wedged.
    let kernel_health = probe_kernel_amdgpu_faults();
    let skip_smc = kernel_health.smc_fault;

    let kfd_nodes = discover_kfd_gpu_nodes();
    let mut drm_cards = find_amd_drm_cards();
    if let Some(wanted) = card_filter {
        drm_cards.retain(|(name, _)| name == wanted);
    }

    let cards: Vec<CardTelemetry> = drm_cards
        .iter()
        .enumerate()
        .map(|(idx, (card, dev))| {
            let kfd_name = kfd_nodes.get(idx).map(|n| n.marketing_name.as_str());
            read_card_telemetry(card, dev, kfd_name, skip_smc)
        })
        .collect();

    TopSnapshot {
        timestamp_unix_s,
        cards,
        kernel_health,
    }
}

pub fn run_subcommand_top(args: &[String]) -> ExitCode {
    let parsed = match parse_top_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "gfx803 top: {e}\nUsage: gfx803 top [--once] [--interval-ms N] [--card cardN] [--json]"
            );
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 top [--once] [--interval-ms N] [--card cardN] [--json]");
        println!("Zero-dependency real-time Polaris GPU monitor via Linux sysfs & hwmon (no rocm-smi or /dev/kfd ioctl).");
        println!("Options:");
        println!("  --once             Print one snapshot and exit 0");
        println!("  --interval-ms N    Refresh interval in milliseconds (default: 1000, min: 50)");
        println!(
            "  --card cardN       Monitor a specific AMD DRM card (default: all 0x1002 cards)"
        );
        println!("  --json             Emit machine-readable JSON (schema: minpeter/rocm-gfx803/cli-top-v1)");
        return ExitCode::SUCCESS;
    }

    let is_tty = io::stdout().is_terminal();
    let mut stdout = io::stdout();

    loop {
        let snap = collect_top_snapshot(parsed.card.as_deref());
        let rendered = if parsed.as_json {
            format_top_json(&snap)
        } else {
            format_top_text(&snap)
        };

        if !parsed.once && is_tty && !parsed.as_json {
            let _ = write!(stdout, "\x1b[2J\x1b[H");
        }
        if writeln!(stdout, "{rendered}").is_err() {
            // Broken pipe (e.g. piped into `head`) — exit cleanly.
            return ExitCode::SUCCESS;
        }
        let _ = stdout.flush();

        if parsed.once {
            return ExitCode::SUCCESS;
        }
        thread::sleep(Duration::from_millis(parsed.interval_ms));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn sample_snapshot(fault: bool) -> TopSnapshot {
        TopSnapshot {
            timestamp_unix_s: 1_796_289_600,
            cards: vec![CardTelemetry {
                card: "card0".to_string(),
                gpu_name: "AMD Radeon RX 470/480/570/580/590 (Polaris 10) (polaris10)".to_string(),
                pci_id: "1002:67DF".to_string(),
                pci_slot: Some("0000:01:00.0".to_string()),
                vram_used_mib: Some(2048),
                vram_total_mib: Some(8192),
                vram_free_mib: Some(6144),
                vram_used_pct: Some(25.0),
                gpu_busy_percent: if fault { None } else { Some(68) },
                sclk: DpmClockInfo {
                    active_mhz: if fault { None } else { Some(1250) },
                    min_mhz: Some(300),
                    max_mhz: Some(1250),
                    states: 8,
                },
                mclk: DpmClockInfo {
                    active_mhz: if fault { None } else { Some(1750) },
                    min_mhz: Some(300),
                    max_mhz: Some(1750),
                    states: 3,
                },
                dpm_level: if fault {
                    None
                } else {
                    Some("high".to_string())
                },
                temp_c: if fault { None } else { Some(61.5) },
                fan_rpm: if fault { None } else { Some(1920) },
                power_w: if fault { None } else { Some(112.4) },
                devcoredump: false,
                smc_reads_skipped: fault,
            }],
            kernel_health: if fault {
                KernelFaultStatus {
                    smc_fault: true,
                    total_fault_lines: 12,
                    recent_faults: vec!["last message was failed ret is 0".to_string()],
                    ..Default::default()
                }
            } else {
                KernelFaultStatus::default()
            },
        }
    }

    #[test]
    fn test_parse_top_args() {
        assert_eq!(parse_top_args(&svec(&[])).unwrap(), TopArgs::default());

        let parsed = parse_top_args(&svec(&[
            "--once",
            "--interval-ms",
            "500",
            "--card",
            "card0",
            "--json",
        ]))
        .unwrap();
        assert!(parsed.once);
        assert_eq!(parsed.interval_ms, 500);
        assert_eq!(parsed.card.as_deref(), Some("card0"));
        assert!(parsed.as_json);

        let eq = parse_top_args(&svec(&["--interval-ms=250", "--card=card1"])).unwrap();
        assert_eq!(eq.interval_ms, 250);
        assert_eq!(eq.card.as_deref(), Some("card1"));

        let help = parse_top_args(&svec(&["--help"])).unwrap();
        assert!(help.help);

        assert!(parse_top_args(&svec(&["--interval-ms", "10"])).is_err());
        assert!(parse_top_args(&svec(&["--interval-ms=abc"])).is_err());
        assert!(parse_top_args(&svec(&["--interval-ms"])).is_err());
        assert!(parse_top_args(&svec(&["--card="])).is_err());
        assert!(parse_top_args(&svec(&["--unknown"])).is_err());
    }

    #[test]
    fn test_format_vram_bar() {
        assert_eq!(format_vram_bar(0, 8192, 10), "[----------]");
        assert_eq!(format_vram_bar(4096, 8192, 10), "[#####-----]");
        assert_eq!(format_vram_bar(8192, 8192, 10), "[##########]");
        assert_eq!(format_vram_bar(9000, 8192, 10), "[##########]");
    }

    #[test]
    fn test_format_top_text_and_json_healthy() {
        let snap = sample_snapshot(false);
        let text = format_top_text(&snap);
        assert!(text.contains(&format!("gfx803 top v{}", env!("CARGO_PKG_VERSION"))));
        assert!(text.contains("amdgpu health: OK"));
        assert!(text.contains("1002:67DF"));
        assert!(text.contains("2048 / 8192 MiB (25.0% used, 6144 MiB free)"));
        assert!(text.contains("68%"));
        assert!(text.contains("1250 / 1250 MHz"));
        assert!(text.contains("1750 / 1750 MHz"));
        assert!(text.contains("61.5 C"));
        assert!(text.contains("1920 RPM"));
        assert!(text.contains("112.4 W"));

        let json = format_top_json(&snap);
        assert!(json.contains("\"schema\": \"minpeter/rocm-gfx803/cli-top-v1\""));
        assert!(json.contains(&format!(
            "\"cli_version\": \"{}\"",
            env!("CARGO_PKG_VERSION")
        )));
        assert!(json.contains("\"status\": \"ok\""));
        assert!(json.contains(
            "\"used_mib\": 2048, \"total_mib\": 8192, \"free_mib\": 6144, \"used_percent\": 25.0"
        ));
        assert!(json.contains("\"gpu_busy_percent\": 68"));
        assert!(json.contains("\"dpm_level\": \"high\""));
        assert!(json.contains("\"temp_c\": 61.5"));
        assert!(json.contains("\"fan_rpm\": 1920"));
        assert!(json.contains("\"power_w\": 112.4"));
    }

    #[test]
    fn test_format_top_text_and_json_smc_fault() {
        let snap = sample_snapshot(true);
        let text = format_top_text(&snap);
        assert!(text.contains("amdgpu health: SMC_FAULT"));
        assert!(text.contains("unavailable (SMC fault)"));
        assert!(text.contains("last message was failed ret is 0"));

        let json = format_top_json(&snap);
        assert!(json.contains("\"status\": \"fault\""));
        assert!(json.contains("\"smc_fault\": true"));
        assert!(json.contains("\"smc_reads_skipped\": true"));
        assert!(json.contains("\"gpu_busy_percent\": null"));
    }
}
