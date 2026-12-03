use std::env;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

impl CheckStatus {
    fn as_str(&self) -> &'static str {
        match self {
            CheckStatus::Pass => "pass",
            CheckStatus::Warn => "warn",
            CheckStatus::Fail => "fail",
        }
    }

    fn label(&self) -> &'static str {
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

/// Parses `/sys/class/drm/card*/device/pp_dpm_mclk` and returns `(max_mhz, active_mhz)`.
pub fn parse_pp_dpm_mclk(content: &str) -> (Option<u32>, Option<u32>) {
    let mut max_mhz: Option<u32> = None;
    let mut active_mhz: Option<u32> = None;
    for line in content.lines() {
        let trimmed = line.trim();
        let is_active = trimmed.ends_with('*');
        for tok in trimmed.split_whitespace() {
            if let Some(num_str) = tok.strip_suffix("Mhz").or_else(|| tok.strip_suffix("MHz")) {
                if let Ok(mhz) = num_str.parse::<u32>() {
                    max_mhz = Some(max_mhz.map_or(mhz, |cur| cur.max(mhz)));
                    if is_active {
                        active_mhz = Some(mhz);
                    }
                }
            }
        }
    }
    (max_mhz, active_mhz)
}

/// Parses Linux kernel `major.minor` from `/proc/sys/kernel/osrelease` (e.g. `7.0.0-44-generic`).
pub fn parse_kernel_major_minor(release: &str) -> Option<(u32, u32)> {
    let mut parts = release.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor_raw = parts.next()?;
    let minor_digits: String = minor_raw
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let minor = minor_digits.parse::<u32>().ok()?;
    Some((major, minor))
}

/// Parses `/sys/module/pcie_aspm/parameters/policy` and returns the bracketed active policy.
pub fn parse_aspm_policy(content: &str) -> String {
    for tok in content.split_whitespace() {
        if tok.starts_with('[') && tok.ends_with(']') {
            return tok.to_string();
        }
    }
    content.trim().to_string()
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn parse_os_pretty_name() -> String {
    if let Ok(content) = fs::read_to_string("/etc/os-release") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("PRETTY_NAME=") {
                return rest.trim_matches('"').to_string();
            }
        }
    }
    "Linux".to_string()
}

fn is_rw(path: &Path) -> bool {
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .is_ok()
}

fn discover_kfd_gpu_nodes() -> Vec<KfdGpuNode> {
    let mut nodes = Vec::new();
    let base = Path::new("/sys/class/kfd/kfd/topology/nodes");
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

fn find_amd_drm_cards() -> Vec<(String, PathBuf)> {
    let mut cards = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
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

fn find_repo_root() -> Option<PathBuf> {
    if let Ok(env_root) = env::var("ROCM_GFX803_REPO") {
        let p = PathBuf::from(env_root);
        if p.join("rocm/rocm-run").exists() {
            return Some(p);
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if ancestor.join("rocm/rocm-run").exists() {
                return Some(ancestor.to_path_buf());
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("rocm/rocm-run").exists() {
                return Some(ancestor.to_path_buf());
            }
        }
    }
    None
}

fn default_rootfs() -> PathBuf {
    if let Ok(v) = env::var("ROCM10_ROOT") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join("rocm10/rootfs")
}

fn run_doctor(as_json: bool, strict: bool) -> ExitCode {
    let kernel = read_trimmed(Path::new("/proc/sys/kernel/osrelease"))
        .unwrap_or_else(|| "unknown".to_string());
    let os_name = parse_os_pretty_name();
    let mut checks: Vec<CheckResult> = Vec::new();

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
        for node in &gpu_nodes {
            let is_gfx803 = node.gfx_target_version == 80003 || node.gfx_target_version == 80300;
            let (a32, a64, flags_desc) = match node.iolink_flags {
                Some(f) => ((f & 0x4) == 0, (f & 0x8) == 0, format!("flags={f}")),
                None => (false, false, "io_links/0 unavailable".to_string()),
            };
            let atomics = a32 && a64;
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
        for (card, dev) in &cards {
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
                    checks.push(CheckResult {
                        status,
                        name: format!("VRAM MCLK ({card})"),
                        detail: format!(
                            "max {max} MHz{act}{}",
                            if max > 1750 {
                                " (>1750 MHz: possible mining VBIOS, watch for VRAM ECC/stability)"
                            } else {
                                " (<= 1750 MHz)"
                            }
                        ),
                    });
                }
            }
            let used = read_trimmed(&dev.join("mem_info_vram_used"))
                .and_then(|s| s.parse::<u64>().ok());
            let total = read_trimmed(&dev.join("mem_info_vram_total"))
                .and_then(|s| s.parse::<u64>().ok());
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
    let in_container = Path::new("/opt/rocm").exists() && Path::new("/opt/venv/bin/python").exists();
    if in_container {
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
        let docker_ok = Command::new("docker")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        checks.push(CheckResult {
            status: CheckStatus::Warn,
            name: "ROCm 10.1 rootfs".into(),
            detail: format!(
                "{} not found (docker_available={docker_ok}); run `gfx803 pull` or `docker pull ghcr.io/minpeter/rocm-gfx803:latest`",
                rootfs.display()
            ),
        });
    }

    // 7. /dev/kfd owner/group info (diagnostic aid)
    if let Ok(meta) = fs::metadata("/dev/kfd") {
        let _gid = meta.gid();
    }

    let passed = checks
        .iter()
        .filter(|c| c.status == CheckStatus::Pass)
        .count();
    let warnings = checks
        .iter()
        .filter(|c| c.status == CheckStatus::Warn)
        .count();
    let failed = checks
        .iter()
        .filter(|c| c.status == CheckStatus::Fail)
        .count();

    if as_json {
        println!("{{");
        println!("  \"schema\": \"minpeter/rocm-gfx803/cli-doctor-v1\",");
        println!("  \"cli_version\": \"{}\",", env!("CARGO_PKG_VERSION"));
        println!("  \"host\": {{");
        println!("    \"os\": \"{}\",", json_escape(&os_name));
        println!("    \"kernel\": \"{}\",", json_escape(&kernel));
        println!("    \"arch\": \"{}\"", env::consts::ARCH);
        println!("  }},");
        println!(
            "  \"summary\": {{ \"passed\": {passed}, \"warnings\": {warnings}, \"failed\": {failed} }},"
        );
        println!("  \"checks\": [");
        for (i, c) in checks.iter().enumerate() {
            let comma = if i + 1 < checks.len() { "," } else { "" };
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
        println!("=== gfx803 doctor v{} ({os_name}, Linux {kernel}) ===", env!("CARGO_PKG_VERSION"));
        for c in &checks {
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

fn run_subcommand_rocm_run(args: &[String]) -> ExitCode {
    if Path::new("/opt/rocm").exists() && Path::new("/opt/venv/bin/python").exists() {
        let Some((cmd, rest)) = args.split_first() else {
            eprintln!("Usage: gfx803 run [--rootfs PATH] [--] <command...>");
            return ExitCode::from(2);
        };
        let status = Command::new(cmd).args(rest).status();
        return match status {
            Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
            Err(e) => {
                eprintln!("gfx803 run: failed to execute {cmd}: {e}");
                ExitCode::from(1)
            }
        };
    }

    let Some(repo) = find_repo_root() else {
        eprintln!("gfx803 run: could not locate rocm-gfx803 repo (set ROCM_GFX803_REPO=/path/to/rocm-gfx803)");
        return ExitCode::from(1);
    };
    let launcher = repo.join("rocm/rocm-run");
    let mut rootfs_override: Option<String> = None;
    let mut pass_args: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rootfs" if i + 1 < args.len() => {
                rootfs_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--" => {
                pass_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            _ => {
                pass_args.extend_from_slice(&args[i..]);
                break;
            }
        }
    }
    let mut cmd = Command::new(&launcher);
    if let Some(rf) = rootfs_override {
        cmd.env("ROCM10_ROOT", rf);
    }
    cmd.args(&pass_args);
    match cmd.status() {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("gfx803 run: failed to launch {}: {e}", launcher.display());
            ExitCode::from(1)
        }
    }
}

fn run_subcommand_verify(args: &[String]) -> ExitCode {
    if Path::new("/usr/local/bin/verify-gfx803").exists()
        && Path::new("/opt/venv/bin/python").exists()
    {
        let status = Command::new("/usr/local/bin/verify-gfx803")
            .args(args)
            .status();
        return match status {
            Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
            Err(e) => {
                eprintln!("gfx803 verify: {e}");
                ExitCode::from(1)
            }
        };
    }
    let Some(repo) = find_repo_root() else {
        eprintln!("gfx803 verify: could not locate rocm-gfx803 repo (set ROCM_GFX803_REPO)");
        return ExitCode::from(1);
    };
    let script = repo.join("rocm/verify-gfx803.sh");
    match Command::new("bash").arg(&script).args(args).status() {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("gfx803 verify: failed to run {}: {e}", script.display());
            ExitCode::from(1)
        }
    }
}

fn run_subcommand_pull(args: &[String]) -> ExitCode {
    let mut repo_img = "minpeter/rocm-gfx803".to_string();
    let mut tag = "latest".to_string();
    let mut dest = default_rootfs().display().to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--image" if i + 1 < args.len() => {
                repo_img = args[i + 1].clone();
                i += 2;
            }
            "--tag" if i + 1 < args.len() => {
                tag = args[i + 1].clone();
                i += 2;
            }
            "--dest" if i + 1 < args.len() => {
                dest = args[i + 1].clone();
                i += 2;
            }
            "-h" | "--help" => {
                println!("Usage: gfx803 pull [--image minpeter/rocm-gfx803] [--tag latest] [--dest ~/rocm10/rootfs]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("gfx803 pull: unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(repo) = find_repo_root() else {
        eprintln!("gfx803 pull: could not locate rocm-gfx803 repo (set ROCM_GFX803_REPO)");
        return ExitCode::from(1);
    };
    let oci_pull = repo.join("rocm/oci_pull.py");
    match Command::new("python3")
        .arg(&oci_pull)
        .arg(&repo_img)
        .arg(&tag)
        .arg(&dest)
        .status()
    {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("gfx803 pull: failed to run {}: {e}", oci_pull.display());
            ExitCode::from(1)
        }
    }
}

fn run_subcommand_examples(args: &[String]) -> ExitCode {
    let Some(repo) = find_repo_root() else {
        eprintln!("gfx803 examples: could not locate rocm-gfx803 repo (set ROCM_GFX803_REPO)");
        return ExitCode::from(1);
    };
    let ex_dir = repo.join("examples");
    let Ok(entries) = fs::read_dir(&ex_dir) else {
        eprintln!("gfx803 examples: directory not found at {}", ex_dir.display());
        return ExitCode::from(1);
    };
    let mut scripts: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("py"))
        .collect();
    scripts.sort();

    if args.is_empty() || args[0] == "--list" || args[0] == "list" {
        println!("Available gfx803 live GPU examples ({}):", ex_dir.display());
        for s in &scripts {
            if let Some(name) = s.file_name().and_then(|n| n.to_str()) {
                println!("  - {name}");
            }
        }
        println!("\nRun one:  gfx803 examples 01_cnn_amp_training.py");
        println!("Run all:  gfx803 examples --all");
        return ExitCode::SUCCESS;
    }

    let targets: Vec<PathBuf> = if args[0] == "--all" || args[0] == "all" {
        scripts
    } else {
        let needle = &args[0];
        let matched: Vec<PathBuf> = scripts
            .into_iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n == needle || n.contains(needle))
            })
            .collect();
        if matched.is_empty() {
            eprintln!("gfx803 examples: no example matching '{needle}'");
            return ExitCode::from(1);
        }
        matched
    };

    let mut failures = 0usize;
    for script in &targets {
        println!("\n=== Running {} ===", script.display());
        let code = run_subcommand_rocm_run(&[
            "python".to_string(),
            script.display().to_string(),
        ]);
        if code != ExitCode::SUCCESS {
            failures += 1;
        }
    }
    if failures > 0 {
        eprintln!("\n=== Examples failed: {failures}/{} ===", targets.len());
        ExitCode::from(1)
    } else {
        println!("\n=== All {}/{} examples PASSED ===", targets.len(), targets.len());
        ExitCode::SUCCESS
    }
}

fn print_help() {
    println!(
        "gfx803 v{} — Zero-dependency Rust CLI for AMD Polaris (gfx803) ROCm 10.1

USAGE:
  gfx803 <COMMAND> [OPTIONS]

COMMANDS:
  doctor [--json] [--strict]    Inspect Linux kernel, /dev/kfd, PCIe AtomicOps, VRAM, MCLK, ASPM, rootfs
  run [--rootfs PATH] <cmd...>  Launch any command inside ROCm 10.1 with gfx803 env + r800 + SGEMM shim
  verify [verify-gfx803 args]   Run the full 18-check hardware + ROCm 10.1 + r800 verification suite
  pull [--image R] [--tag T]    Pull turnkey OCI rootfs without a Docker daemon
  examples [--list|--all|NAME]  List or execute real-world live GPU example workloads
  version                       Print CLI version
  help                          Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::SUCCESS;
    }
    match args[0].as_str() {
        "doctor" => {
            let as_json = args[1..].iter().any(|a| a == "--json");
            let strict = args[1..].iter().any(|a| a == "--strict");
            run_doctor(as_json, strict)
        }
        "run" => run_subcommand_rocm_run(&args[1..]),
        "verify" => run_subcommand_verify(&args[1..]),
        "pull" => run_subcommand_pull(&args[1..]),
        "examples" => run_subcommand_examples(&args[1..]),
        "version" | "--version" | "-V" => {
            println!("gfx803 {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "help" | "--help" | "-h" => {
            print_help();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown command: {other}\nRun `gfx803 help` for usage.");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(parse_kfd_iolink_flags("type 2\nflags 1\n"), Some((true, true, 1)));
        assert_eq!(parse_kfd_iolink_flags("flags 5\n"), Some((false, true, 5)));
        assert_eq!(parse_kfd_iolink_flags("flags 13\n"), Some((false, false, 13)));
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
    fn test_parse_kernel_major_minor() {
        assert_eq!(parse_kernel_major_minor("7.0.0-44-generic\n"), Some((7, 0)));
        assert_eq!(parse_kernel_major_minor("6.14.3-arch1"), Some((6, 14)));
        assert_eq!(parse_kernel_major_minor("6.12.21-lts"), Some((6, 12)));
        assert_eq!(parse_kernel_major_minor("invalid"), None);
    }

    #[test]
    fn test_parse_aspm_policy() {
        assert_eq!(
            parse_aspm_policy("[default] performance powersave powersupersave\n"),
            "[default]"
        );
        assert_eq!(
            parse_aspm_policy("default performance [powersave] powersupersave"),
            "[powersave]"
        );
    }

    #[test]
    fn test_json_escape() {
        assert_eq!(json_escape("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }
}
