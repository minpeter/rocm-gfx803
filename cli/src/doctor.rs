use std::env;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::sysfs::{discover_kfd_gpu_nodes, find_amd_drm_cards, parse_pp_dpm_mclk};
use crate::util::{
    default_rootfs, docker_is_available, is_in_container, is_rw, json_escape, parse_aspm_policy,
    parse_kernel_major_minor, parse_os_pretty_name, read_trimmed, DEFAULT_DOCKER_IMAGE,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

impl CheckStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            CheckStatus::Pass => "pass",
            CheckStatus::Warn => "warn",
            CheckStatus::Fail => "fail",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            CheckStatus::Pass => "PASS",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub status: CheckStatus,
    pub name: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct HostDiagnostics {
    pub os_name: String,
    pub kernel: String,
    pub checks: Vec<CheckResult>,
    pub pcie_atomics: String,
    pub mclk: String,
    pub aspm: String,
}

pub fn collect_host_diagnostics() -> HostDiagnostics {
    let kernel = read_trimmed(Path::new("/proc/sys/kernel/osrelease"))
        .unwrap_or_else(|| "unknown".to_string());
    let os_name = parse_os_pretty_name();
    let mut checks: Vec<CheckResult> = Vec::new();
    let mut pcie_atomics = "unavailable".to_string();
    let mut mclk = "unavailable".to_string();
    let mut aspm = "unavailable".to_string();

    // 1. Kernel compatibility
    match parse_kernel_major_minor(&kernel) {
        Some((6, 13 | 14)) => checks.push(CheckResult {
            status: CheckStatus::Fail,
            name: "Linux kernel".into(),
            detail: format!("{kernel} — known amdgpu/KFD regression on 6.13-6.14 (use 6.12 LTS, >=6.15.8, or 7.0 + h2d-staged-copy)"),
        }),
        Some((major, _)) if major >= 7 => checks.push(CheckResult {
            status: CheckStatus::Pass,
            name: "Linux kernel".into(),
            detail: format!("{kernel} (use PR #13 native h2d-staged-copy or GPU_PINNED_MIN_XFER_SIZE=4096)"),
        }),
        Some(_) => checks.push(CheckResult {
            status: CheckStatus::Pass,
            name: "Linux kernel".into(),
            detail: kernel.clone(),
        }),
        None => checks.push(CheckResult {
            status: CheckStatus::Warn,
            name: "Linux kernel".into(),
            detail: format!("could not parse release: {kernel}"),
        }),
    }

    // 2. /dev/kfd & /dev/dri/renderD* access
    let kfd_ok = is_rw(Path::new("/dev/kfd"));
    let render_nodes: Vec<PathBuf> = fs::read_dir("/dev/dri")
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD"))
        })
        .collect();
    let rw_renders: Vec<String> = render_nodes
        .iter()
        .filter(|p| is_rw(p))
        .map(|p| p.display().to_string())
        .collect();
    if kfd_ok && !rw_renders.is_empty() {
        checks.push(CheckResult {
            status: CheckStatus::Pass,
            name: "Device access".into(),
            detail: format!("/dev/kfd and {} readable/writable", rw_renders.join(", ")),
        });
    } else {
        checks.push(CheckResult {
            status: CheckStatus::Fail,
            name: "Device access".into(),
            detail: format!(
                "kfd_rw={kfd_ok}, render_rw=[{}] — add user to render & video groups",
                rw_renders.join(", ")
            ),
        });
    }

    // 3. KFD topology & Polaris gfx803 + PCIe AtomicOps
    let gpu_nodes = discover_kfd_gpu_nodes();
    if gpu_nodes.is_empty() {
        checks.push(CheckResult {
            status: CheckStatus::Fail,
            name: "KFD GPU topology".into(),
            detail: "no GPU nodes with simd_count > 0 under /sys/class/kfd/kfd/topology/nodes"
                .into(),
        });
    } else {
        for (idx, node) in gpu_nodes.iter().enumerate() {
            let is_gfx803 = node.gfx_target_version == 80003 || node.gfx_target_version == 80300;
            let (a32, a64, flags_desc) = match node.iolink_flags {
                Some(f) => ((f & 0x4) == 0, (f & 0x8) == 0, format!("flags={f}")),
                None => (false, false, "io_links/0 unavailable".to_string()),
            };
            let atomics = a32 && a64;
            if idx == 0 {
                pcie_atomics = if atomics {
                    format!("32-bit & 64-bit enabled ({flags_desc})")
                } else {
                    format!("MISSING ({flags_desc})")
                };
            }
            checks.push(CheckResult {
                status: if is_gfx803 && atomics {
                    CheckStatus::Pass
                } else if atomics {
                    CheckStatus::Warn
                } else {
                    CheckStatus::Fail
                },
                name: format!("KFD node{} ({})", node.node_id, node.marketing_name),
                detail: format!(
                    "gfx_target_version={}, simd_count={}, PCIe_AtomicOps={} ({flags_desc})",
                    node.gfx_target_version,
                    node.simd_count,
                    if atomics {
                        "32-bit & 64-bit enabled"
                    } else {
                        "MISSING (check BIOS/VFIO single-function .0)"
                    }
                ),
            });
        }
    }

    // 4. AMD DRM card VRAM & MCLK (mining VBIOS > 1750 MHz detection)
    let cards = find_amd_drm_cards();
    if cards.is_empty() {
        checks.push(CheckResult {
            status: CheckStatus::Warn,
            name: "AMD DRM sysfs".into(),
            detail: "no 0x1002 AMD card found under /sys/class/drm/card*".into(),
        });
    } else {
        for (idx, (card, dev)) in cards.iter().enumerate() {
            if let Some(mclk_raw) = read_trimmed(&dev.join("pp_dpm_mclk")) {
                let (max_mhz, active_mhz) = parse_pp_dpm_mclk(&mclk_raw);
                if let Some(max) = max_mhz {
                    let status = if max <= 1750 {
                        CheckStatus::Pass
                    } else {
                        CheckStatus::Warn
                    };
                    let act = active_mhz
                        .map(|m| format!(", active {m} MHz"))
                        .unwrap_or_default();
                    let mclk_detail = format!(
                        "max {max} MHz{act}{}",
                        if max > 1750 {
                            " (>1750 MHz: possible mining VBIOS, watch for VRAM ECC/stability)"
                        } else {
                            " (<= 1750 MHz)"
                        }
                    );
                    if idx == 0 {
                        mclk = mclk_detail.clone();
                    }
                    checks.push(CheckResult {
                        status,
                        name: format!("VRAM MCLK ({card})"),
                        detail: mclk_detail,
                    });
                }
            }
            let used =
                read_trimmed(&dev.join("mem_info_vram_used")).and_then(|s| s.parse::<u64>().ok());
            let total =
                read_trimmed(&dev.join("mem_info_vram_total")).and_then(|s| s.parse::<u64>().ok());
            if let (Some(u), Some(t)) = (used, total) {
                let u_mib = u / (1024 * 1024);
                let t_mib = t / (1024 * 1024);
                let free_mib = t_mib.saturating_sub(u_mib);
                checks.push(CheckResult {
                    status: CheckStatus::Pass,
                    name: format!("VRAM ({card})"),
                    detail: format!("{u_mib} MiB used / {t_mib} MiB total ({free_mib} MiB free)"),
                });
            }
        }
    }

    // 5. PCIe ASPM policy
    if let Some(aspm_raw) = read_trimmed(Path::new("/sys/module/pcie_aspm/parameters/policy")) {
        let active = parse_aspm_policy(&aspm_raw);
        aspm = active.clone();
        let warn = active == "[powersave]" || active == "[powersupersave]";
        checks.push(CheckResult {
            status: if warn {
                CheckStatus::Warn
            } else {
                CheckStatus::Pass
            },
            name: "PCIe ASPM policy".into(),
            detail: if warn {
                format!("{active} — consider pcie_aspm=off if experiencing Polaris GPU hangs")
            } else {
                active
            },
        });
    }

    // 6. Runtime installation status (ROCm 10.1 rootfs, r800 ROCr, Docker)
    let rootfs = default_rootfs();
    if is_in_container() {
        let r800_present = Path::new("/opt/rocr-r800/lib/libhsa-runtime64.so").exists();
        checks.push(CheckResult {
            status: CheckStatus::Pass,
            name: "ROCm 10.1 runtime".into(),
            detail: format!("in-container (/opt/rocm + /opt/venv, r800_addrlib={r800_present})"),
        });
    } else if fs::symlink_metadata(rootfs.join("opt/venv/bin/python")).is_ok() {
        let home = env::var("HOME").unwrap_or_default();
        let r800_in_rootfs =
            fs::symlink_metadata(rootfs.join("opt/rocr-r800/lib/libhsa-runtime64.so")).is_ok();
        let r800_in_home = fs::symlink_metadata(
            PathBuf::from(&home).join("rocm10/rocr-gfx803/lib/libhsa-runtime64.so"),
        )
        .is_ok();
        checks.push(CheckResult {
            status: CheckStatus::Pass,
            name: "ROCm 10.1 rootfs".into(),
            detail: format!(
                "{} (r800_addrlib={})",
                rootfs.display(),
                r800_in_rootfs || r800_in_home
            ),
        });
    } else {
        let docker_ok = docker_is_available();
        checks.push(CheckResult {
            status: CheckStatus::Warn,
            name: "ROCm 10.1 rootfs".into(),
            detail: format!(
                "{} not found (docker_available={docker_ok}); run `gfx803 pull` or rely on automatic Docker fallback ({DEFAULT_DOCKER_IMAGE})",
                rootfs.display()
            ),
        });
    }

    // 7. /dev/kfd owner/group info (diagnostic aid)
    if let Ok(meta) = fs::metadata("/dev/kfd") {
        let _gid = meta.gid();
    }

    HostDiagnostics {
        os_name,
        kernel,
        checks,
        pcie_atomics,
        mclk,
        aspm,
    }
}

pub fn run_doctor(as_json: bool, strict: bool) -> ExitCode {
    let diag = collect_host_diagnostics();
    let passed = diag
        .checks
        .iter()
        .filter(|c| c.status == CheckStatus::Pass)
        .count();
    let warnings = diag
        .checks
        .iter()
        .filter(|c| c.status == CheckStatus::Warn)
        .count();
    let failed = diag
        .checks
        .iter()
        .filter(|c| c.status == CheckStatus::Fail)
        .count();

    if as_json {
        println!("{{");
        println!("  \"schema\": \"minpeter/rocm-gfx803/cli-doctor-v1\",");
        println!("  \"cli_version\": \"{}\",", env!("CARGO_PKG_VERSION"));
        println!("  \"host\": {{");
        println!("    \"os\": \"{}\",", json_escape(&diag.os_name));
        println!("    \"kernel\": \"{}\",", json_escape(&diag.kernel));
        println!("    \"arch\": \"{}\"", env::consts::ARCH);
        println!("  }},");
        println!(
            "  \"summary\": {{ \"passed\": {passed}, \"warnings\": {warnings}, \"failed\": {failed} }},"
        );
        println!("  \"checks\": [");
        for (i, c) in diag.checks.iter().enumerate() {
            let comma = if i + 1 < diag.checks.len() { "," } else { "" };
            println!(
                "    {{ \"status\": \"{}\", \"check\": \"{}\", \"detail\": \"{}\" }}{comma}",
                c.status.as_str(),
                json_escape(&c.name),
                json_escape(&c.detail)
            );
        }
        println!("  ]");
        println!("}}");
    } else {
        println!(
            "=== gfx803 doctor v{} ({}, Linux {}) ===",
            env!("CARGO_PKG_VERSION"),
            diag.os_name,
            diag.kernel
        );
        for c in &diag.checks {
            println!("[{}] {}: {}", c.status.label(), c.name, c.detail);
        }
        println!("=== Summary: {passed} passed, {warnings} warnings, {failed} failed ===");
    }

    if failed > 0 || (strict && warnings > 0) {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
