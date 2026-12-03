use std::fs;
use std::path::Path;
use std::process::ExitCode;

use crate::sysfs::{find_amd_drm_cards, parse_pp_dpm_sclk, DpmClockInfo};
use crate::util::{json_escape, opt_u32_json, read_trimmed};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerfAction {
    Status,
    High,
    Auto,
}

impl PerfAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            PerfAction::Status => "status",
            PerfAction::High => "high",
            PerfAction::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerfArgs {
    pub action: PerfAction,
    pub card: Option<String>,
    pub as_json: bool,
    pub help: bool,
}

impl Default for PerfArgs {
    fn default() -> Self {
        Self {
            action: PerfAction::Status,
            card: None,
            as_json: false,
            help: false,
        }
    }
}

pub fn parse_perf_args(args: &[String]) -> Result<PerfArgs, String> {
    let mut parsed = PerfArgs::default();
    let mut action_set = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "status" => {
                if action_set {
                    return Err(
                        "multiple perf actions specified (choose one of: status, high, auto)"
                            .to_string(),
                    );
                }
                parsed.action = PerfAction::Status;
                action_set = true;
                i += 1;
            }
            "high" => {
                if action_set {
                    return Err(
                        "multiple perf actions specified (choose one of: status, high, auto)"
                            .to_string(),
                    );
                }
                parsed.action = PerfAction::High;
                action_set = true;
                i += 1;
            }
            "auto" => {
                if action_set {
                    return Err(
                        "multiple perf actions specified (choose one of: status, high, auto)"
                            .to_string(),
                    );
                }
                parsed.action = PerfAction::Auto;
                action_set = true;
                i += 1;
            }
            "--json" => {
                parsed.as_json = true;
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPerfProfile {
    pub card: String,
    pub device_id: String,
    pub level: String,
    pub sclk: DpmClockInfo,
    pub mclk: DpmClockInfo,
    pub writable: bool,
}

fn format_clock_pair(info: &DpmClockInfo) -> String {
    match (info.active_mhz, info.max_mhz) {
        (Some(active), Some(max)) => format!("{active} / {max} MHz"),
        (Some(active), None) => format!("{active} MHz"),
        (None, Some(max)) => format!("? / {max} MHz"),
        (None, None) => "unavailable".to_string(),
    }
}

pub fn format_perf_table(profiles: &[GpuPerfProfile]) -> String {
    let mut out = format!(
        "=== gfx803 perf v{} ===\n\
         {:<8} {:<8} {:<11} {:<21} {:<21} {}\n\
         {}",
        env!("CARGO_PKG_VERSION"),
        "Card",
        "PCI ID",
        "DPM Level",
        "SCLK (active / max)",
        "MCLK (active / max)",
        "Writable",
        "-".repeat(83),
    );
    for p in profiles {
        let writable_str = if p.writable { "yes" } else { "no (root)" };
        out.push_str(&format!(
            "\n{:<8} {:<8} {:<11} {:<21} {:<21} {}",
            p.card,
            p.device_id,
            p.level,
            format_clock_pair(&p.sclk),
            format_clock_pair(&p.mclk),
            writable_str,
        ));
    }
    if profiles.iter().any(|p| p.level != "high") {
        out.push_str(
            "\n\nTip: run `sudo gfx803 perf high` before benchmarking to lock peak clocks, and `sudo gfx803 perf auto` afterwards.",
        );
    }
    out
}

pub fn format_perf_json(profiles: &[GpuPerfProfile]) -> String {
    let mut out = format!(
        "{{\n\
         \x20\x20\"schema\": \"minpeter/rocm-gfx803/cli-perf-v1\",\n\
         \x20\x20\"cli_version\": \"{}\",\n\
         \x20\x20\"cards\": [",
        env!("CARGO_PKG_VERSION")
    );
    if profiles.is_empty() {
        out.push_str("]\n}");
        return out;
    }
    out.push('\n');
    for (i, p) in profiles.iter().enumerate() {
        let comma = if i + 1 < profiles.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\n\
             \x20\x20\x20\x20\x20\x20\"card\": \"{}\",\n\
             \x20\x20\x20\x20\x20\x20\"device_id\": \"{}\",\n\
             \x20\x20\x20\x20\x20\x20\"power_dpm_force_performance_level\": \"{}\",\n\
             \x20\x20\x20\x20\x20\x20\"sclk\": {{ \"active_mhz\": {}, \"min_mhz\": {}, \"max_mhz\": {}, \"states\": {} }},\n\
             \x20\x20\x20\x20\x20\x20\"mclk\": {{ \"active_mhz\": {}, \"min_mhz\": {}, \"max_mhz\": {}, \"states\": {} }},\n\
             \x20\x20\x20\x20\x20\x20\"writable\": {}\n\
             \x20\x20\x20\x20}}{comma}\n",
            json_escape(&p.card),
            json_escape(&p.device_id),
            json_escape(&p.level),
            opt_u32_json(p.sclk.active_mhz),
            opt_u32_json(p.sclk.min_mhz),
            opt_u32_json(p.sclk.max_mhz),
            p.sclk.states,
            opt_u32_json(p.mclk.active_mhz),
            opt_u32_json(p.mclk.min_mhz),
            opt_u32_json(p.mclk.max_mhz),
            p.mclk.states,
            p.writable,
        ));
    }
    out.push_str("  ]\n}");
    out
}

pub fn format_perf_permission_error(card: &str, path: &Path, target_level: &str) -> String {
    format!(
        "gfx803 perf: permission denied writing '{target_level}' to {} ({card}).\n\
         Run with sudo:\n\
         \x20\x20sudo gfx803 perf {target_level}\n\
         Or grant the `render` group persistent write access via /etc/udev/rules.d/99-amdgpu-dpm.rules:\n\
         \x20\x20SUBSYSTEM==\"drm\", KERNEL==\"card[0-9]*\", ATTR{{device/vendor}}==\"0x1002\", \
         RUN+=\"/bin/chgrp render /sys%p/device/power_dpm_force_performance_level\", \
         RUN+=\"/bin/chmod g+w /sys%p/device/power_dpm_force_performance_level\"",
        path.display()
    )
}

fn read_card_perf_profile(card: &str, dev: &Path) -> GpuPerfProfile {
    let dpm_path = dev.join("power_dpm_force_performance_level");
    let device_id = read_trimmed(&dev.join("device")).unwrap_or_else(|| "unknown".to_string());
    let level = read_trimmed(&dpm_path).unwrap_or_else(|| "unavailable".to_string());
    let sclk = read_trimmed(&dev.join("pp_dpm_sclk"))
        .map(|s| parse_pp_dpm_sclk(&s))
        .unwrap_or_default();
    let mclk = read_trimmed(&dev.join("pp_dpm_mclk"))
        .map(|s| parse_pp_dpm_sclk(&s))
        .unwrap_or_default();
    let writable = fs::OpenOptions::new().write(true).open(&dpm_path).is_ok();
    GpuPerfProfile {
        card: card.to_string(),
        device_id,
        level,
        sclk,
        mclk,
        writable,
    }
}

pub fn run_subcommand_perf(args: &[String]) -> ExitCode {
    let parsed = match parse_perf_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "gfx803 perf: {e}\nUsage: gfx803 perf [status | high | auto] [--card cardN] [--json]"
            );
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 perf [status | high | auto] [--card cardN] [--json]");
        println!("Inspect or switch AMD GPU DPM power performance level and SCLK/MCLK clocks:");
        println!(
            "  status   Show power_dpm_force_performance_level, active/max SCLK & MCLK (default)"
        );
        println!(
            "  high     Lock DPM performance level to 'high' (peak clocks for stable benchmarks)"
        );
        println!("  auto     Restore DPM performance level to 'auto' (dynamic power management)");
        println!("Options:");
        println!("  --card cardN   Target a specific AMD DRM card (default: all 0x1002 cards)");
        println!("  --json         Emit machine-readable JSON output");
        return ExitCode::SUCCESS;
    }

    let mut cards = find_amd_drm_cards();
    if let Some(ref wanted) = parsed.card {
        cards.retain(|(name, _)| name == wanted);
    }
    if cards.is_empty() {
        if let Some(ref wanted) = parsed.card {
            eprintln!("gfx803 perf: AMD DRM card '{wanted}' not found under /sys/class/drm/");
        } else {
            eprintln!("gfx803 perf: no AMD (0x1002) DRM card found under /sys/class/drm/");
        }
        return ExitCode::from(1);
    }

    if matches!(parsed.action, PerfAction::High | PerfAction::Auto) {
        let target_level = parsed.action.as_str();
        for (card, dev) in &cards {
            let dpm_path = dev.join("power_dpm_force_performance_level");
            if let Err(err) = fs::write(&dpm_path, format!("{target_level}\n")) {
                if err.kind() == std::io::ErrorKind::PermissionDenied {
                    eprintln!(
                        "{}",
                        format_perf_permission_error(card, &dpm_path, target_level)
                    );
                } else {
                    eprintln!(
                        "gfx803 perf: failed to write '{target_level}' to {}: {err}",
                        dpm_path.display()
                    );
                }
                return ExitCode::from(1);
            }
        }
    }

    let profiles: Vec<GpuPerfProfile> = cards
        .iter()
        .map(|(card, dev)| read_card_perf_profile(card, dev))
        .collect();

    if parsed.as_json {
        println!("{}", format_perf_json(&profiles));
    } else {
        println!("{}", format_perf_table(&profiles));
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn test_parse_perf_args_valid() {
        let default = parse_perf_args(&svec(&[])).unwrap();
        assert_eq!(default, PerfArgs::default());

        let status_json = parse_perf_args(&svec(&["status", "--json"])).unwrap();
        assert_eq!(status_json.action, PerfAction::Status);
        assert!(status_json.as_json);
        assert_eq!(status_json.card, None);

        let just_json = parse_perf_args(&svec(&["--json"])).unwrap();
        assert_eq!(just_json.action, PerfAction::Status);
        assert!(just_json.as_json);

        let high = parse_perf_args(&svec(&["high", "--card", "card0"])).unwrap();
        assert_eq!(high.action, PerfAction::High);
        assert_eq!(high.card.as_deref(), Some("card0"));
        assert!(!high.as_json);

        let auto_eq = parse_perf_args(&svec(&["--card=card1", "auto"])).unwrap();
        assert_eq!(auto_eq.action, PerfAction::Auto);
        assert_eq!(auto_eq.card.as_deref(), Some("card1"));

        let help = parse_perf_args(&svec(&["--help"])).unwrap();
        assert!(help.help);
    }

    #[test]
    fn test_parse_perf_args_errors() {
        assert!(parse_perf_args(&svec(&["high", "auto"])).is_err());
        assert!(parse_perf_args(&svec(&["status", "high"])).is_err());
        assert!(parse_perf_args(&svec(&["--card"])).is_err());
        assert!(parse_perf_args(&svec(&["--card="])).is_err());
        assert!(parse_perf_args(&svec(&["turbo"])).is_err());
    }

    #[test]
    fn test_format_perf_table_and_json() {
        let profiles = vec![GpuPerfProfile {
            card: "card0".to_string(),
            device_id: "0x67df".to_string(),
            level: "auto".to_string(),
            sclk: DpmClockInfo {
                active_mhz: Some(300),
                min_mhz: Some(300),
                max_mhz: Some(1250),
                states: 8,
            },
            mclk: DpmClockInfo {
                active_mhz: Some(300),
                min_mhz: Some(300),
                max_mhz: Some(1750),
                states: 3,
            },
            writable: false,
        }];

        let table = format_perf_table(&profiles);
        assert!(table.contains(&format!("gfx803 perf v{}", env!("CARGO_PKG_VERSION"))));
        assert!(table.contains("card0"));
        assert!(table.contains("0x67df"));
        assert!(table.contains("300 / 1250 MHz"));
        assert!(table.contains("300 / 1750 MHz"));
        assert!(table.contains("no (root)"));
        assert!(table.contains("sudo gfx803 perf high"));

        let json = format_perf_json(&profiles);
        assert!(json.contains("\"schema\": \"minpeter/rocm-gfx803/cli-perf-v1\""));
        assert!(json.contains(&format!(
            "\"cli_version\": \"{}\"",
            env!("CARGO_PKG_VERSION")
        )));
        assert!(json.contains("\"card\": \"card0\""));
        assert!(json.contains("\"power_dpm_force_performance_level\": \"auto\""));
        assert!(json
            .contains("\"active_mhz\": 300, \"min_mhz\": 300, \"max_mhz\": 1250, \"states\": 8"));
        assert!(json
            .contains("\"active_mhz\": 300, \"min_mhz\": 300, \"max_mhz\": 1750, \"states\": 3"));
        assert!(json.contains("\"writable\": false"));

        let missing = vec![GpuPerfProfile {
            card: "card1".to_string(),
            device_id: "0x67ef".to_string(),
            level: "high".to_string(),
            sclk: DpmClockInfo::default(),
            mclk: DpmClockInfo::default(),
            writable: true,
        }];
        let json_null = format_perf_json(&missing);
        assert!(json_null
            .contains("\"active_mhz\": null, \"min_mhz\": null, \"max_mhz\": null, \"states\": 0"));
        let table_high = format_perf_table(&missing);
        assert!(!table_high.contains("Tip: run `sudo gfx803 perf high`"));
    }

    #[test]
    fn test_format_perf_permission_error() {
        let msg = format_perf_permission_error(
            "card0",
            Path::new("/sys/class/drm/card0/device/power_dpm_force_performance_level"),
            "high",
        );
        assert!(msg.contains("permission denied"));
        assert!(msg.contains("sudo gfx803 perf high"));
        assert!(msg.contains("99-amdgpu-dpm.rules"));
        assert!(msg.contains("power_dpm_force_performance_level"));
    }
}
