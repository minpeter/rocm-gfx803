use std::env;
use std::fs;
use std::io::IsTerminal;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

pub const DEFAULT_DOCKER_IMAGE: &str = "ghcr.io/minpeter/rocm-gfx803:latest";
pub const PYTORCH215_DOCKER_IMAGE: &str = "ghcr.io/minpeter/rocm-gfx803:pytorch2.15";
pub const HARDWARE_REPORT_ISSUE_URL: &str =
    "https://github.com/minpeter/rocm-gfx803/issues/new?template=hardware-report.yml";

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionBackend {
    Native,
    RocmRun {
        repo_root: PathBuf,
        rootfs: PathBuf,
    },
    Docker {
        image: String,
    },
}

impl ExecutionBackend {
    pub fn display_location(&self) -> String {
        match self {
            ExecutionBackend::Native => "in-container (/opt/rocm + /opt/venv)".to_string(),
            ExecutionBackend::RocmRun { rootfs, .. } => rootfs.display().to_string(),
            ExecutionBackend::Docker { image } => format!("docker ({image})"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackendProbe {
    pub in_container: bool,
    pub explicit_image: Option<String>,
    pub env_image: Option<String>,
    pub repo_root: Option<PathBuf>,
    pub resolved_rootfs: PathBuf,
    pub rootfs_has_python: bool,
    pub docker_available: bool,
}

pub fn resolve_docker_image(explicit_image: Option<&str>, env_image: Option<&str>) -> String {
    if let Some(img) = explicit_image.filter(|s| !s.is_empty()) {
        return img.to_string();
    }
    if let Some(img) = env_image.filter(|s| !s.is_empty()) {
        return img.to_string();
    }
    DEFAULT_DOCKER_IMAGE.to_string()
}

/// Pure execution backend resolution:
/// 1. Inside container (`/opt/rocm` + `/opt/venv/bin/python`) -> `Native`
/// 2. Explicit `--image` or `--pytorch215` -> `Docker`
/// 3. Cloned repo + rootfs with `opt/venv/bin/python` -> `RocmRun`
/// 4. `docker` available -> automatic zero-clone `Docker` fallback
pub fn resolve_execution_backend(probe: &BackendProbe) -> Result<ExecutionBackend, String> {
    if probe.in_container {
        return Ok(ExecutionBackend::Native);
    }
    if let Some(ref img) = probe.explicit_image {
        if !probe.docker_available {
            return Err(format!(
                "Docker image '{img}' requested, but `docker` is not available in PATH"
            ));
        }
        return Ok(ExecutionBackend::Docker { image: img.clone() });
    }
    if let Some(ref repo_root) = probe.repo_root {
        if probe.rootfs_has_python {
            return Ok(ExecutionBackend::RocmRun {
                repo_root: repo_root.clone(),
                rootfs: probe.resolved_rootfs.clone(),
            });
        }
    }
    if probe.docker_available {
        let image = resolve_docker_image(None, probe.env_image.as_deref());
        return Ok(ExecutionBackend::Docker { image });
    }
    Err(format!(
        "no ROCm 10.1 runtime available: rootfs '{}' not ready (repo_found={}) and `docker` is unavailable. \
         Install Docker for zero-clone execution or clone rocm-gfx803 and run `gfx803 pull`.",
        probe.resolved_rootfs.display(),
        probe.repo_root.is_some()
    ))
}

pub fn build_docker_run_args(
    image: &str,
    work_dir: &Path,
    interactive_tty: bool,
    cmd: &[String],
) -> Vec<String> {
    let mut args = vec!["run".to_string(), "--rm".to_string()];
    if interactive_tty {
        args.push("-it".to_string());
    }
    args.extend([
        "--device=/dev/kfd".to_string(),
        "--device=/dev/dri".to_string(),
        "--group-add=video".to_string(),
        "--group-add=render".to_string(),
        "-v".to_string(),
        format!("{}:/work", work_dir.display()),
        "-w".to_string(),
        "/work".to_string(),
        image.to_string(),
    ]);
    args.extend(cmd.iter().cloned());
    args
}

fn is_in_container() -> bool {
    Path::new("/opt/rocm").exists() && Path::new("/opt/venv/bin/python").exists()
}

fn docker_is_available() -> bool {
    Command::new("docker")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn resolve_rootfs_path(rootfs_override: Option<&str>) -> PathBuf {
    match rootfs_override {
        Some(rf) if !rf.is_empty() => PathBuf::from(rf),
        _ => default_rootfs(),
    }
}

fn probe_execution_backend(
    rootfs_override: Option<&str>,
    explicit_image: Option<&str>,
) -> Result<ExecutionBackend, String> {
    let resolved_rootfs = resolve_rootfs_path(rootfs_override);
    let rootfs_has_python =
        fs::symlink_metadata(resolved_rootfs.join("opt/venv/bin/python")).is_ok();
    let in_container = is_in_container();
    let repo_root = find_repo_root();
    let env_image = env::var("GFX803_IMAGE").ok().filter(|s| !s.is_empty());

    let need_docker_check = !in_container
        && (explicit_image.is_some() || !(repo_root.is_some() && rootfs_has_python));
    let docker_available = if need_docker_check {
        docker_is_available()
    } else {
        false
    };

    let probe = BackendProbe {
        in_container,
        explicit_image: explicit_image.map(ToString::to_string),
        env_image,
        repo_root,
        resolved_rootfs,
        rootfs_has_python,
        docker_available,
    };
    resolve_execution_backend(&probe)
}

#[derive(Debug, Clone)]
struct HostDiagnostics {
    os_name: String,
    kernel: String,
    checks: Vec<CheckResult>,
    pcie_atomics: String,
    mclk: String,
    aspm: String,
}

fn collect_host_diagnostics() -> HostDiagnostics {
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

fn run_doctor(as_json: bool, strict: bool) -> ExitCode {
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunArgs {
    pub rootfs: Option<String>,
    pub image: Option<String>,
    pub help: bool,
    pub cmd: Vec<String>,
}

pub fn parse_run_args(args: &[String]) -> Result<RunArgs, String> {
    let mut parsed = RunArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rootfs" => {
                if i + 1 >= args.len() {
                    return Err("--rootfs requires a path argument".to_string());
                }
                parsed.rootfs = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--rootfs=") => {
                let val = &arg["--rootfs=".len()..];
                if val.is_empty() {
                    return Err("--rootfs= requires a non-empty path".to_string());
                }
                parsed.rootfs = Some(val.to_string());
                i += 1;
            }
            "--image" => {
                if i + 1 >= args.len() {
                    return Err("--image requires an image argument".to_string());
                }
                parsed.image = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--image=") => {
                let val = &arg["--image=".len()..];
                if val.is_empty() {
                    return Err("--image= requires a non-empty image".to_string());
                }
                parsed.image = Some(val.to_string());
                i += 1;
            }
            "--pytorch215" => {
                parsed.image = Some(PYTORCH215_DOCKER_IMAGE.to_string());
                i += 1;
            }
            "-h" | "--help" => {
                parsed.help = true;
                return Ok(parsed);
            }
            "--" => {
                parsed.cmd.extend_from_slice(&args[i + 1..]);
                break;
            }
            _ => {
                parsed.cmd.extend_from_slice(&args[i..]);
                break;
            }
        }
    }
    Ok(parsed)
}

fn run_subcommand_rocm_run(args: &[String]) -> ExitCode {
    let parsed = match parse_run_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 run: {e}\nUsage: gfx803 run [--rootfs PATH] [--image IMG | --pytorch215] [--] [command...]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 run [--rootfs PATH] [--image IMG | --pytorch215] [--] [command...]");
        println!("Launch a command (or interactive shell) inside ROCm 10.1 (native, rocm/rocm-run, or Docker fallback).");
        return ExitCode::SUCCESS;
    }

    let backend = match probe_execution_backend(parsed.rootfs.as_deref(), parsed.image.as_deref()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("gfx803 run: {e}");
            return ExitCode::from(1);
        }
    };

    match backend {
        ExecutionBackend::Native => {
            let Some((cmd, rest)) = parsed.cmd.split_first() else {
                eprintln!("Usage: gfx803 run [--rootfs PATH] [--image IMG | --pytorch215] [--] <command...>");
                return ExitCode::from(2);
            };
            match Command::new(cmd).args(rest).status() {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("gfx803 run: failed to execute {cmd}: {e}");
                    ExitCode::from(1)
                }
            }
        }
        ExecutionBackend::RocmRun { repo_root, rootfs } => {
            let launcher = repo_root.join("rocm/rocm-run");
            let mut cmd = Command::new(&launcher);
            cmd.env("ROCM10_ROOT", &rootfs);
            cmd.args(&parsed.cmd);
            match cmd.status() {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("gfx803 run: failed to launch {}: {e}", launcher.display());
                    ExitCode::from(1)
                }
            }
        }
        ExecutionBackend::Docker { image } => {
            let work_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let interactive_tty = std::io::stdin().is_terminal();
            let docker_args = build_docker_run_args(&image, &work_dir, interactive_tty, &parsed.cmd);
            match Command::new("docker").args(&docker_args).status() {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("gfx803 run: failed to launch docker ({image}): {e}");
                    ExitCode::from(1)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyArgs {
    pub rootfs: Option<String>,
    pub image: Option<String>,
    pub pass_args: Vec<String>,
}

pub fn parse_verify_args(args: &[String]) -> Result<VerifyArgs, String> {
    let mut parsed = VerifyArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rootfs" => {
                if i + 1 >= args.len() {
                    return Err("--rootfs requires a path argument".to_string());
                }
                parsed.rootfs = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--rootfs=") => {
                let val = &arg["--rootfs=".len()..];
                if val.is_empty() {
                    return Err("--rootfs= requires a non-empty path".to_string());
                }
                parsed.rootfs = Some(val.to_string());
                i += 1;
            }
            "--image" => {
                if i + 1 >= args.len() {
                    return Err("--image requires an image argument".to_string());
                }
                parsed.image = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--image=") => {
                let val = &arg["--image=".len()..];
                if val.is_empty() {
                    return Err("--image= requires a non-empty image".to_string());
                }
                parsed.image = Some(val.to_string());
                i += 1;
            }
            "--pytorch215" => {
                parsed.image = Some(PYTORCH215_DOCKER_IMAGE.to_string());
                i += 1;
            }
            "--" => {
                parsed.pass_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            _ => {
                parsed.pass_args.push(args[i].clone());
                i += 1;
            }
        }
    }
    Ok(parsed)
}

fn run_subcommand_verify(args: &[String]) -> ExitCode {
    let parsed = match parse_verify_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 verify: {e}\nUsage: gfx803 verify [--rootfs PATH] [--image IMG | --pytorch215] [verify-gfx803 args...]");
            return ExitCode::from(2);
        }
    };

    let backend = match probe_execution_backend(parsed.rootfs.as_deref(), parsed.image.as_deref()) {
        Ok(b) => b,
        Err(e) => {
            if parsed.pass_args.iter().any(|a| a == "--host-only" || a == "-h" || a == "--help") {
                if let Some(repo_root) = find_repo_root() {
                    let script = repo_root.join("rocm/verify-gfx803.sh");
                    return match Command::new("bash").arg(&script).args(&parsed.pass_args).status() {
                        Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                        Err(err) => {
                            eprintln!("gfx803 verify: failed to run {}: {err}", script.display());
                            ExitCode::from(1)
                        }
                    };
                }
            }
            eprintln!("gfx803 verify: {e}");
            return ExitCode::from(1);
        }
    };

    match backend {
        ExecutionBackend::Native => {
            let bin = if Path::new("/usr/local/bin/verify-gfx803").exists() {
                "/usr/local/bin/verify-gfx803"
            } else {
                "verify-gfx803"
            };
            match Command::new(bin).args(&parsed.pass_args).status() {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("gfx803 verify: {e}");
                    ExitCode::from(1)
                }
            }
        }
        ExecutionBackend::RocmRun { repo_root, rootfs } => {
            let script = repo_root.join("rocm/verify-gfx803.sh");
            match Command::new("bash")
                .arg(&script)
                .env("ROCM10_ROOT", &rootfs)
                .args(&parsed.pass_args)
                .status()
            {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("gfx803 verify: failed to run {}: {e}", script.display());
                    ExitCode::from(1)
                }
            }
        }
        ExecutionBackend::Docker { image } => {
            let work_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let mut inner_cmd = Vec::with_capacity(1 + parsed.pass_args.len());
            inner_cmd.push("verify-gfx803".to_string());
            inner_cmd.extend(parsed.pass_args.iter().cloned());
            let docker_args = build_docker_run_args(&image, &work_dir, false, &inner_cmd);
            match Command::new("docker").args(&docker_args).status() {
                Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("gfx803 verify: failed to launch docker ({image}): {e}");
                    ExitCode::from(1)
                }
            }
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BenchArgs {
    pub rootfs: Option<String>,
    pub image: Option<String>,
    pub as_json: bool,
    pub help: bool,
}

pub fn parse_bench_args(args: &[String]) -> Result<BenchArgs, String> {
    let mut parsed = BenchArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                parsed.as_json = true;
                i += 1;
            }
            "--rootfs" => {
                if i + 1 >= args.len() {
                    return Err("--rootfs requires a path argument".to_string());
                }
                parsed.rootfs = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--rootfs=") => {
                let val = &arg["--rootfs=".len()..];
                if val.is_empty() {
                    return Err("--rootfs= requires a non-empty path".to_string());
                }
                parsed.rootfs = Some(val.to_string());
                i += 1;
            }
            "--image" => {
                if i + 1 >= args.len() {
                    return Err("--image requires an image argument".to_string());
                }
                parsed.image = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--image=") => {
                let val = &arg["--image=".len()..];
                if val.is_empty() {
                    return Err("--image= requires a non-empty image".to_string());
                }
                parsed.image = Some(val.to_string());
                i += 1;
            }
            "--pytorch215" => {
                parsed.image = Some(PYTORCH215_DOCKER_IMAGE.to_string());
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InfoArgs {
    pub rootfs: Option<String>,
    pub image: Option<String>,
    pub help: bool,
}

pub fn parse_info_args(args: &[String]) -> Result<InfoArgs, String> {
    let mut parsed = InfoArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rootfs" => {
                if i + 1 >= args.len() {
                    return Err("--rootfs requires a path argument".to_string());
                }
                parsed.rootfs = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--rootfs=") => {
                let val = &arg["--rootfs=".len()..];
                if val.is_empty() {
                    return Err("--rootfs= requires a non-empty path".to_string());
                }
                parsed.rootfs = Some(val.to_string());
                i += 1;
            }
            "--image" => {
                if i + 1 >= args.len() {
                    return Err("--image requires an image argument".to_string());
                }
                parsed.image = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--image=") => {
                let val = &arg["--image=".len()..];
                if val.is_empty() {
                    return Err("--image= requires a non-empty image".to_string());
                }
                parsed.image = Some(val.to_string());
                i += 1;
            }
            "--pytorch215" => {
                parsed.image = Some(PYTORCH215_DOCKER_IMAGE.to_string());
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReportArgs {
    pub rootfs: Option<String>,
    pub image: Option<String>,
    pub help: bool,
}

pub fn parse_report_args(args: &[String]) -> Result<ReportArgs, String> {
    let mut parsed = ReportArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rootfs" => {
                if i + 1 >= args.len() {
                    return Err("--rootfs requires a path argument".to_string());
                }
                parsed.rootfs = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--rootfs=") => {
                let val = &arg["--rootfs=".len()..];
                if val.is_empty() {
                    return Err("--rootfs= requires a non-empty path".to_string());
                }
                parsed.rootfs = Some(val.to_string());
                i += 1;
            }
            "--image" => {
                if i + 1 >= args.len() {
                    return Err("--image requires an image argument".to_string());
                }
                parsed.image = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--image=") => {
                let val = &arg["--image=".len()..];
                if val.is_empty() {
                    return Err("--image= requires a non-empty image".to_string());
                }
                parsed.image = Some(val.to_string());
                i += 1;
            }
            "--pytorch215" => {
                parsed.image = Some(PYTORCH215_DOCKER_IMAGE.to_string());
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

#[derive(Debug, Clone, PartialEq)]
pub struct BenchResult {
    pub device: String,
    pub torch_version: String,
    pub hip_version: String,
    pub fp16_tflops: f64,
    pub fp16_ms: f64,
    pub fp32_tflops: f64,
    pub fp32_ms: f64,
    pub h2d_gbs: f64,
    pub h2d_ms: f64,
    pub d2h_gbs: f64,
    pub d2h_ms: f64,
    pub topk_us: f64,
    pub topk_ok: bool,
}

pub fn parse_bench_output(stdout: &str) -> Result<BenchResult, String> {
    let mut device: Option<String> = None;
    let mut torch_version: Option<String> = None;
    let mut hip_version: Option<String> = None;
    let mut fp16_tflops: Option<f64> = None;
    let mut fp16_ms: Option<f64> = None;
    let mut fp32_tflops: Option<f64> = None;
    let mut fp32_ms: Option<f64> = None;
    let mut h2d_gbs: Option<f64> = None;
    let mut h2d_ms: Option<f64> = None;
    let mut d2h_gbs: Option<f64> = None;
    let mut d2h_ms: Option<f64> = None;
    let mut topk_us: Option<f64> = None;
    let mut topk_ok: Option<bool> = None;

    for line in stdout.lines() {
        let Some(rest) = line.trim().strip_prefix("GFX803_BENCH:") else {
            continue;
        };
        let Some((key, val)) = rest.split_once('=') else {
            continue;
        };
        match key {
            "device" => device = Some(val.to_string()),
            "torch" => torch_version = Some(val.to_string()),
            "hip" => hip_version = Some(val.to_string()),
            "fp16_tflops" => fp16_tflops = val.parse::<f64>().ok(),
            "fp16_ms" => fp16_ms = val.parse::<f64>().ok(),
            "fp32_tflops" => fp32_tflops = val.parse::<f64>().ok(),
            "fp32_ms" => fp32_ms = val.parse::<f64>().ok(),
            "h2d_gbs" => h2d_gbs = val.parse::<f64>().ok(),
            "h2d_ms" => h2d_ms = val.parse::<f64>().ok(),
            "d2h_gbs" => d2h_gbs = val.parse::<f64>().ok(),
            "d2h_ms" => d2h_ms = val.parse::<f64>().ok(),
            "topk_us" => topk_us = val.parse::<f64>().ok(),
            "topk_ok" => topk_ok = Some(val == "true" || val == "1"),
            _ => {}
        }
    }

    Ok(BenchResult {
        device: device.ok_or("missing device in benchmark output")?,
        torch_version: torch_version.unwrap_or_else(|| "unknown".to_string()),
        hip_version: hip_version.unwrap_or_else(|| "unknown".to_string()),
        fp16_tflops: fp16_tflops.ok_or("missing fp16_tflops in benchmark output")?,
        fp16_ms: fp16_ms.ok_or("missing fp16_ms in benchmark output")?,
        fp32_tflops: fp32_tflops.ok_or("missing fp32_tflops in benchmark output")?,
        fp32_ms: fp32_ms.ok_or("missing fp32_ms in benchmark output")?,
        h2d_gbs: h2d_gbs.ok_or("missing h2d_gbs in benchmark output")?,
        h2d_ms: h2d_ms.ok_or("missing h2d_ms in benchmark output")?,
        d2h_gbs: d2h_gbs.ok_or("missing d2h_gbs in benchmark output")?,
        d2h_ms: d2h_ms.ok_or("missing d2h_ms in benchmark output")?,
        topk_us: topk_us.ok_or("missing topk_us in benchmark output")?,
        topk_ok: topk_ok.ok_or("missing topk_ok in benchmark output")?,
    })
}

pub fn format_bench_json(res: &BenchResult, host_os: &str, kernel: &str) -> String {
    format!(
        "{{\n\
         \x20\x20\"schema\": \"minpeter/rocm-gfx803/cli-bench-v1\",\n\
         \x20\x20\"cli_version\": \"{}\",\n\
         \x20\x20\"host\": {{\n\
         \x20\x20\x20\x20\"os\": \"{}\",\n\
         \x20\x20\x20\x20\"kernel\": \"{}\",\n\
         \x20\x20\x20\x20\"arch\": \"{}\"\n\
         \x20\x20}},\n\
         \x20\x20\"runtime\": {{\n\
         \x20\x20\x20\x20\"device\": \"{}\",\n\
         \x20\x20\x20\x20\"torch\": \"{}\",\n\
         \x20\x20\x20\x20\"hip\": \"{}\"\n\
         \x20\x20}},\n\
         \x20\x20\"benchmarks\": {{\n\
         \x20\x20\x20\x20\"hgemm_2048_fp16\": {{ \"tflops\": {:.2}, \"latency_ms\": {:.2} }},\n\
         \x20\x20\x20\x20\"sgemm_2048_fp32\": {{ \"tflops\": {:.2}, \"latency_ms\": {:.2} }},\n\
         \x20\x20\x20\x20\"h2d_16mb\": {{ \"gb_per_s\": {:.2}, \"latency_ms\": {:.2} }},\n\
         \x20\x20\x20\x20\"d2h_16mb\": {{ \"gb_per_s\": {:.2}, \"latency_ms\": {:.2} }},\n\
         \x20\x20\x20\x20\"topk_2x4_k2\": {{ \"latency_us\": {:.1}, \"correct\": {} }}\n\
         \x20\x20}}\n\
         }}",
        env!("CARGO_PKG_VERSION"),
        json_escape(host_os),
        json_escape(kernel),
        env::consts::ARCH,
        json_escape(&res.device),
        json_escape(&res.torch_version),
        json_escape(&res.hip_version),
        res.fp16_tflops,
        res.fp16_ms,
        res.fp32_tflops,
        res.fp32_ms,
        res.h2d_gbs,
        res.h2d_ms,
        res.d2h_gbs,
        res.d2h_ms,
        res.topk_us,
        res.topk_ok,
    )
}

pub fn format_bench_table(res: &BenchResult, kernel: &str) -> String {
    let topk_status = if res.topk_ok { "PASS" } else { "FAIL" };
    format!(
        "=== gfx803 bench v{} ({} | Linux {kernel}) ===\n\
         Runtime: torch {} | HIP {}\n\n\
         {:<25} {:<16} {:>10}\n\
         {}\n\
         {:<25} {:<16} {:>7.2} ms\n\
         {:<25} {:<16} {:>7.2} ms\n\
         {:<25} {:<16} {:>7.2} ms\n\
         {:<25} {:<16} {:>7.2} ms\n\
         {:<25} {:<16} {:>7.1} us",
        env!("CARGO_PKG_VERSION"),
        res.device,
        res.torch_version,
        res.hip_version,
        "Benchmark",
        "Result",
        "Latency",
        "-".repeat(54),
        "FP16 HGEMM (2048^3)",
        format!("{:.2} TFLOPS", res.fp16_tflops),
        res.fp16_ms,
        "FP32 SGEMM (2048^3)",
        format!("{:.2} TFLOPS", res.fp32_tflops),
        res.fp32_ms,
        "H2D Copy (16 MB)",
        format!("{:.2} GB/s", res.h2d_gbs),
        res.h2d_ms,
        "D2H Copy (16 MB)",
        format!("{:.2} GB/s", res.d2h_gbs),
        res.d2h_ms,
        "torch.topk ([2, 4] k=2)",
        topk_status,
        res.topk_us,
    )
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeInfo {
    pub device_name: Option<String>,
    pub torch: String,
    pub hip: String,
    pub triton: String,
    pub onnxruntime: String,
    pub vllm: String,
    pub gfx803_ops: String,
    pub r800_addrlib: String,
}

pub fn parse_info_output(stdout: &str) -> RuntimeInfo {
    let mut info = RuntimeInfo {
        device_name: None,
        torch: "not installed".to_string(),
        hip: "unknown".to_string(),
        triton: "not installed".to_string(),
        onnxruntime: "not installed".to_string(),
        vllm: "not installed".to_string(),
        gfx803_ops: "not installed".to_string(),
        r800_addrlib: "unknown".to_string(),
    };
    for line in stdout.lines() {
        let Some(rest) = line.trim().strip_prefix("GFX803_INFO:") else {
            continue;
        };
        let Some((key, val)) = rest.split_once('=') else {
            continue;
        };
        match key {
            "device" if !val.is_empty() => info.device_name = Some(val.to_string()),
            "torch" => info.torch = val.to_string(),
            "hip" => info.hip = val.to_string(),
            "triton" => info.triton = val.to_string(),
            "onnxruntime" => info.onnxruntime = val.to_string(),
            "vllm" => info.vllm = val.to_string(),
            "gfx803_ops" => info.gfx803_ops = val.to_string(),
            "r800_addrlib" => info.r800_addrlib = val.to_string(),
            _ => {}
        }
    }
    info
}

pub fn format_info_summary(
    host_os: &str,
    kernel: &str,
    gpu_summary: &str,
    vram_summary: &str,
    runtime_location: &str,
    runtime: Option<&RuntimeInfo>,
) -> String {
    let mut out = format!(
        "=== gfx803 info v{} ===\n\
         Host OS       : {host_os} ({})\n\
         Kernel        : {kernel}\n\
         Polaris GPU   : {gpu_summary}\n\
         VRAM          : {vram_summary}\n\
         Runtime       : {runtime_location}",
        env!("CARGO_PKG_VERSION"),
        env::consts::ARCH,
    );
    if let Some(rt) = runtime {
        out.push_str(&format!(
            "\n\
             PyTorch       : {}\n\
             HIP           : {}\n\
             Triton        : {}\n\
             ONNX Runtime  : {}\n\
             vLLM          : {}\n\
             gfx803_ops    : {}\n\
             r800 addrlib  : {}",
            rt.torch, rt.hip, rt.triton, rt.onnxruntime, rt.vllm, rt.gfx803_ops, rt.r800_addrlib,
        ));
    } else {
        out.push_str(
            "\nROCm 10.1     : unavailable (run `gfx803 pull`, pass `--rootfs PATH`, or install Docker)",
        );
    }
    out
}

fn run_rocm_python_with_backend(
    backend: &ExecutionBackend,
    script: &str,
) -> Result<std::process::Output, String> {
    match backend {
        ExecutionBackend::Native => Command::new("/opt/venv/bin/python")
            .arg("-c")
            .arg(script)
            .output()
            .map_err(|e| format!("failed to execute /opt/venv/bin/python: {e}")),
        ExecutionBackend::RocmRun { repo_root, rootfs } => {
            let launcher = repo_root.join("rocm/rocm-run");
            Command::new(&launcher)
                .env("ROCM10_ROOT", rootfs)
                .args(["python", "-c", script])
                .output()
                .map_err(|e| format!("failed to launch {}: {e}", launcher.display()))
        }
        ExecutionBackend::Docker { image } => {
            let work_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let inner_cmd = vec![
                "python".to_string(),
                "-c".to_string(),
                script.to_string(),
            ];
            let docker_args = build_docker_run_args(image, &work_dir, false, &inner_cmd);
            Command::new("docker")
                .args(&docker_args)
                .output()
                .map_err(|e| format!("failed to launch docker ({image}): {e}"))
        }
    }
}

const BENCH_PYTHON_SCRIPT: &str = r#"
import time
import torch

assert torch.cuda.is_available(), "CUDA/ROCm device not available"
dev = torch.device("cuda:0")
device_name = torch.cuda.get_device_name(0)

def bench_gemm(dtype, n=2048, warmup=4, iters=12):
    a = torch.randn((n, n), device=dev, dtype=dtype)
    b = torch.randn((n, n), device=dev, dtype=dtype)
    for _ in range(warmup):
        _ = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = (2.0 * n * n * n) / (dt * 1e12)
    return tflops, dt * 1e3

fp16_tflops, fp16_ms = bench_gemm(torch.float16, warmup=5, iters=15)
fp32_tflops, fp32_ms = bench_gemm(torch.float32, warmup=3, iters=10)

nbytes = 16 * 1024 * 1024
host_buf = torch.empty(nbytes // 4, dtype=torch.float32, pin_memory=True)
host_buf.fill_(1.0)
dev_buf = torch.empty(nbytes // 4, dtype=torch.float32, device=dev)

for _ in range(5):
    dev_buf.copy_(host_buf)
torch.cuda.synchronize()
iters_copy = 25
t0 = time.perf_counter()
for _ in range(iters_copy):
    dev_buf.copy_(host_buf)
torch.cuda.synchronize()
h2d_dt = (time.perf_counter() - t0) / iters_copy
h2d_gbs = (nbytes / h2d_dt) / 1e9
h2d_ms = h2d_dt * 1e3

for _ in range(5):
    host_buf.copy_(dev_buf)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(iters_copy):
    host_buf.copy_(dev_buf)
torch.cuda.synchronize()
d2h_dt = (time.perf_counter() - t0) / iters_copy
d2h_gbs = (nbytes / d2h_dt) / 1e9
d2h_ms = d2h_dt * 1e3

x = torch.tensor([[3.0, 1.0, 4.0, 2.0], [9.0, 5.0, 6.0, 8.0]], device=dev)
vals = None
for _ in range(10):
    vals, _ = torch.topk(x, 2)
torch.cuda.synchronize()
tk_iters = 100
t0 = time.perf_counter()
for _ in range(tk_iters):
    vals, _ = torch.topk(x, 2)
torch.cuda.synchronize()
topk_us = ((time.perf_counter() - t0) / tk_iters) * 1e6
topk_ok = vals.tolist() == [[4.0, 3.0], [9.0, 8.0]]

print(f"GFX803_BENCH:device={device_name}")
print(f"GFX803_BENCH:torch={torch.__version__}")
print(f"GFX803_BENCH:hip={getattr(torch.version, 'hip', None) or 'unknown'}")
print(f"GFX803_BENCH:fp16_tflops={fp16_tflops:.4f}")
print(f"GFX803_BENCH:fp16_ms={fp16_ms:.4f}")
print(f"GFX803_BENCH:fp32_tflops={fp32_tflops:.4f}")
print(f"GFX803_BENCH:fp32_ms={fp32_ms:.4f}")
print(f"GFX803_BENCH:h2d_gbs={h2d_gbs:.4f}")
print(f"GFX803_BENCH:h2d_ms={h2d_ms:.4f}")
print(f"GFX803_BENCH:d2h_gbs={d2h_gbs:.4f}")
print(f"GFX803_BENCH:d2h_ms={d2h_ms:.4f}")
print(f"GFX803_BENCH:topk_us={topk_us:.2f}")
print(f"GFX803_BENCH:topk_ok={'true' if topk_ok else 'false'}")
"#;

const INFO_PYTHON_SCRIPT: &str = r#"
import ctypes
import importlib.metadata as md
import os

def pkg_ver(candidates, import_name=None):
    for name in candidates:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            pass
    if import_name:
        try:
            m = __import__(import_name)
            return getattr(m, "__version__", "installed")
        except Exception:
            pass
    return "not installed"

torch_ver = pkg_ver(["torch"])
hip_ver = "unknown"
dev_name = ""
try:
    import torch
    torch_ver = torch.__version__
    hip_ver = getattr(torch.version, "hip", None) or "unknown"
    if torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
except Exception:
    pass

triton_ver = pkg_ver(["triton"], "triton")
ort_ver = pkg_ver(["onnxruntime-migraphx", "onnxruntime-rocm", "onnxruntime"], "onnxruntime")
vllm_ver = pkg_ver(["vllm"])

ops_ver = pkg_ver(["gfx803-ops", "gfx803_ops"])
try:
    import gfx803_ops  # noqa: F401
    if ops_ver == "not installed":
        ops_ver = "loaded (source)"
    else:
        ops_ver = f"{ops_ver} (loaded)"
except Exception:
    pass

r800_status = "unknown"
try:
    hip = ctypes.CDLL("libamdhip64.so")
    val = ctypes.c_int(0)
    # hipDeviceAttributeImageSupport = 10014 in ROCm HIP runtime API
    rc = hip.hipDeviceGetAttribute(ctypes.byref(val), 10014, 0)
    r800_lib = "/opt/rocr-r800/lib"
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    has_r800_dir = r800_lib in ld_path or os.path.exists(f"{r800_lib}/libhsa-runtime64.so")
    if rc == 0 and val.value == 1:
        r800_status = f"enabled (imageSupport=1, {r800_lib})" if has_r800_dir else "enabled (imageSupport=1)"
    elif rc == 0:
        r800_status = f"disabled (imageSupport={val.value})"
    else:
        r800_status = f"probe failed (hipError={rc})"
except Exception as e:
    r800_status = f"unavailable ({e})"

print(f"GFX803_INFO:device={dev_name}")
print(f"GFX803_INFO:torch={torch_ver}")
print(f"GFX803_INFO:hip={hip_ver}")
print(f"GFX803_INFO:triton={triton_ver}")
print(f"GFX803_INFO:onnxruntime={ort_ver}")
print(f"GFX803_INFO:vllm={vllm_ver}")
print(f"GFX803_INFO:gfx803_ops={ops_ver}")
print(f"GFX803_INFO:r800_addrlib={r800_status}")
"#;

fn run_subcommand_bench(args: &[String]) -> ExitCode {
    let parsed = match parse_bench_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 bench: {e}\nUsage: gfx803 bench [--rootfs PATH] [--image IMG | --pytorch215] [--json]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 bench [--rootfs PATH] [--image IMG | --pytorch215] [--json]");
        println!("Run a Polaris (gfx803) GPU benchmark inside ROCm 10.1:");
        println!("  - 2048^3 FP16 HGEMM TFLOPS");
        println!("  - 2048^3 FP32 SGEMM TFLOPS");
        println!("  - 16 MB H2D / D2H PCIe bandwidth (GB/s)");
        println!("  - [2, 4] k=2 torch.topk latency");
        return ExitCode::SUCCESS;
    }

    let backend = match probe_execution_backend(parsed.rootfs.as_deref(), parsed.image.as_deref()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("gfx803 bench: {e}");
            return ExitCode::from(1);
        }
    };

    let output = match run_rocm_python_with_backend(&backend, BENCH_PYTHON_SCRIPT) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("gfx803 bench: {e}");
            return ExitCode::from(1);
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!("gfx803 bench: benchmark failed (exit {:?})", output.status.code());
        if !stderr.trim().is_empty() {
            eprintln!("{}", stderr.trim());
        } else if !stdout.trim().is_empty() {
            eprintln!("{}", stdout.trim());
        }
        return ExitCode::from(output.status.code().unwrap_or(1) as u8);
    }

    let res = match parse_bench_output(&stdout) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gfx803 bench: failed to parse benchmark output: {e}");
            return ExitCode::from(1);
        }
    };

    let kernel = read_trimmed(Path::new("/proc/sys/kernel/osrelease"))
        .unwrap_or_else(|| "unknown".to_string());
    if parsed.as_json {
        let os_name = parse_os_pretty_name();
        println!("{}", format_bench_json(&res, &os_name, &kernel));
    } else {
        println!("{}", format_bench_table(&res, &kernel));
    }

    if res.topk_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn summarize_host_gpu_and_vram(runtime_device_name: Option<&str>) -> (String, String) {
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
            _ => format!("{} ({arch}, {} SIMDs)", node.marketing_name, node.simd_count),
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

fn run_subcommand_info(args: &[String]) -> ExitCode {
    let parsed = match parse_info_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 info: {e}\nUsage: gfx803 info [--rootfs PATH] [--image IMG | --pytorch215]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 info [--rootfs PATH] [--image IMG | --pytorch215]");
        println!("Print a compact summary of host OS/kernel, Polaris GPU + VRAM, and ROCm 10.1 runtime versions.");
        return ExitCode::SUCCESS;
    }

    let kernel = read_trimmed(Path::new("/proc/sys/kernel/osrelease"))
        .unwrap_or_else(|| "unknown".to_string());
    let os_name = parse_os_pretty_name();
    let backend_res = probe_execution_backend(parsed.rootfs.as_deref(), parsed.image.as_deref());
    let runtime_location = match &backend_res {
        Ok(b) => b.display_location(),
        Err(_) => resolve_rootfs_path(parsed.rootfs.as_deref())
            .display()
            .to_string(),
    };

    let runtime = match backend_res {
        Ok(backend) => match run_rocm_python_with_backend(&backend, INFO_PYTHON_SCRIPT) {
            Ok(out) if out.status.success() => {
                let stdout = String::from_utf8_lossy(&out.stdout);
                Some(parse_info_output(&stdout))
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr);
                if !stderr.trim().is_empty() {
                    eprintln!("gfx803 info: warning: runtime probe failed: {}", stderr.trim());
                }
                None
            }
            Err(e) => {
                eprintln!("gfx803 info: warning: {e}");
                None
            }
        },
        Err(e) => {
            eprintln!("gfx803 info: warning: {e}");
            None
        }
    };

    let (gpu_summary, vram_summary) = summarize_host_gpu_and_vram(
        runtime.as_ref().and_then(|rt| rt.device_name.as_deref()),
    );
    println!(
        "{}",
        format_info_summary(
            &os_name,
            &kernel,
            &gpu_summary,
            &vram_summary,
            &runtime_location,
            runtime.as_ref(),
        )
    );
    ExitCode::SUCCESS
}

#[derive(Debug, Clone)]
pub struct HardwareReportData {
    pub os: String,
    pub kernel: String,
    pub gpu: String,
    pub vram: String,
    pub pcie_atomics: String,
    pub mclk: String,
    pub aspm: String,
    pub doctor_summary: String,
    pub runtime: String,
    pub runtime_info: Option<RuntimeInfo>,
    pub bench: Option<BenchResult>,
}

pub fn md_escape(s: &str) -> String {
    s.replace('|', "\\|").replace(['\r', '\n'], " ")
}

pub fn format_hardware_report(data: &HardwareReportData) -> String {
    let pytorch = data
        .runtime_info
        .as_ref()
        .map(|rt| rt.torch.as_str())
        .unwrap_or("unavailable");
    let hip = data
        .runtime_info
        .as_ref()
        .map(|rt| rt.hip.as_str())
        .unwrap_or("unavailable");
    let r800 = data
        .runtime_info
        .as_ref()
        .map(|rt| rt.r800_addrlib.as_str())
        .unwrap_or("unavailable");

    let mut out = format!(
        "### AMD Polaris (gfx803) Hardware Verification Report\n\n\
         Generated by `gfx803 report v{}` (host doctor: {})\n\n\
         #### Environment & Hardware\n\n\
         | Field | Value |\n\
         |---|---|\n\
         | OS | {} ({}) |\n\
         | Kernel | `{}` |\n\
         | GPU | {} |\n\
         | VRAM | {} |\n\
         | PCIe AtomicOps | {} |\n\
         | MCLK | {} |\n\
         | ASPM | `{}` |\n\
         | Runtime | `{}` |\n\
         | PyTorch | `{}` |\n\
         | HIP | `{}` |\n\
         | `r800 addrlib` | {} |\n\n\
         #### Live Benchmark\n\n",
        env!("CARGO_PKG_VERSION"),
        md_escape(&data.doctor_summary),
        md_escape(&data.os),
        env::consts::ARCH,
        md_escape(&data.kernel),
        md_escape(&data.gpu),
        md_escape(&data.vram),
        md_escape(&data.pcie_atomics),
        md_escape(&data.mclk),
        md_escape(&data.aspm),
        md_escape(&data.runtime),
        md_escape(pytorch),
        md_escape(hip),
        md_escape(r800),
    );

    if let Some(ref b) = data.bench {
        let topk_status = if b.topk_ok { "PASS" } else { "FAIL" };
        out.push_str(&format!(
            "| Benchmark | Result | Latency |\n\
             |---|---|---|\n\
             | FP16 HGEMM (`2048^3`) | {:.2} TFLOPS | {:.2} ms |\n\
             | FP32 SGEMM (`2048^3`) | {:.2} TFLOPS | {:.2} ms |\n\
             | H2D Copy (16 MB) | {:.2} GB/s | {:.2} ms |\n\
             | D2H Copy (16 MB) | {:.2} GB/s | {:.2} ms |\n\
             | `torch.topk` (`[2, 4] k=2`) | {} | {:.1} us |\n",
            b.fp16_tflops,
            b.fp16_ms,
            b.fp32_tflops,
            b.fp32_ms,
            b.h2d_gbs,
            b.h2d_ms,
            b.d2h_gbs,
            b.d2h_ms,
            topk_status,
            b.topk_us,
        ));
    } else {
        out.push_str(
            "_Live benchmark unavailable (ensure ROCm 10.1 rootfs or Docker image is accessible)._\n",
        );
    }

    out.push_str(&format!("\nSubmit at: {HARDWARE_REPORT_ISSUE_URL}"));
    out
}

fn run_subcommand_report(args: &[String]) -> ExitCode {
    let parsed = match parse_report_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 report: {e}\nUsage: gfx803 report [--rootfs PATH] [--image IMG | --pytorch215]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 report [--rootfs PATH] [--image IMG | --pytorch215]");
        println!(
            "Collect host doctor diagnostics, ROCm 10.1 runtime versions, and live GPU benchmarks,\n\
             and print a copy-pasteable GitHub Markdown Hardware Verification Report."
        );
        return ExitCode::SUCCESS;
    }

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
    let doctor_summary = format!("{passed} passed, {warnings} warnings, {failed} failed");

    let backend_res = probe_execution_backend(parsed.rootfs.as_deref(), parsed.image.as_deref());
    let runtime_location = match &backend_res {
        Ok(b) => b.display_location(),
        Err(_) => resolve_rootfs_path(parsed.rootfs.as_deref())
            .display()
            .to_string(),
    };

    let combined_script = format!(
        "{INFO_PYTHON_SCRIPT}\nimport sys\nsys.stdout.flush()\n{BENCH_PYTHON_SCRIPT}"
    );

    let mut runtime_info: Option<RuntimeInfo> = None;
    let mut bench_res: Option<BenchResult> = None;

    match backend_res {
        Ok(backend) => match run_rocm_python_with_backend(&backend, &combined_script) {
            Ok(out) => {
                let stdout = String::from_utf8_lossy(&out.stdout);
                if stdout.contains("GFX803_INFO:") {
                    runtime_info = Some(parse_info_output(&stdout));
                }
                if out.status.success() {
                    match parse_bench_output(&stdout) {
                        Ok(b) => bench_res = Some(b),
                        Err(e) => {
                            eprintln!("gfx803 report: warning: failed to parse benchmark output: {e}");
                        }
                    }
                } else {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    if !stderr.trim().is_empty() {
                        eprintln!("gfx803 report: warning: runtime probe failed: {}", stderr.trim());
                    }
                }
            }
            Err(e) => {
                eprintln!("gfx803 report: warning: {e}");
            }
        },
        Err(e) => {
            eprintln!("gfx803 report: warning: {e}");
        }
    }

    let device_name = runtime_info
        .as_ref()
        .and_then(|rt| rt.device_name.as_deref())
        .or_else(|| bench_res.as_ref().map(|b| b.device.as_str()));
    let (gpu_summary, vram_summary) = summarize_host_gpu_and_vram(device_name);

    let report_data = HardwareReportData {
        os: diag.os_name,
        kernel: diag.kernel,
        gpu: gpu_summary,
        vram: vram_summary,
        pcie_atomics: diag.pcie_atomics,
        mclk: diag.mclk,
        aspm: diag.aspm,
        doctor_summary,
        runtime: runtime_location,
        runtime_info,
        bench: bench_res,
    };

    println!("{}", format_hardware_report(&report_data));

    if report_data.bench.as_ref().is_some_and(|b| b.topk_ok) {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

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
                    return Err("multiple perf actions specified (choose one of: status, high, auto)".to_string());
                }
                parsed.action = PerfAction::Status;
                action_set = true;
                i += 1;
            }
            "high" => {
                if action_set {
                    return Err("multiple perf actions specified (choose one of: status, high, auto)".to_string());
                }
                parsed.action = PerfAction::High;
                action_set = true;
                i += 1;
            }
            "auto" => {
                if action_set {
                    return Err("multiple perf actions specified (choose one of: status, high, auto)".to_string());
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

fn opt_u32_json(val: Option<u32>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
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

fn run_subcommand_perf(args: &[String]) -> ExitCode {
    let parsed = match parse_perf_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 perf: {e}\nUsage: gfx803 perf [status | high | auto] [--card cardN] [--json]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 perf [status | high | auto] [--card cardN] [--json]");
        println!("Inspect or switch AMD GPU DPM power performance level and SCLK/MCLK clocks:");
        println!("  status   Show power_dpm_force_performance_level, active/max SCLK & MCLK (default)");
        println!("  high     Lock DPM performance level to 'high' (peak clocks for stable benchmarks)");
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

pub fn format_version() -> String {
    format!("gfx803 {}", env!("CARGO_PKG_VERSION"))
}

pub fn format_help() -> String {
    format!(
        "gfx803 v{} — Zero-dependency Rust CLI for AMD Polaris (gfx803) ROCm 10.1

USAGE:
  gfx803 <COMMAND> [OPTIONS]

COMMANDS:
  doctor [--json] [--strict]                  Inspect Linux kernel, /dev/kfd, PCIe AtomicOps, VRAM, MCLK, ASPM, rootfs
  perf [status|high|auto] [--card N] [--json] Inspect or set GPU DPM performance level and SCLK/MCLK clocks
  info [--rootfs PATH] [--image IMG|--pytorch215]
                                              Show host OS/kernel, Polaris GPU/VRAM, and ROCm 10.1 runtime versions
  bench [--rootfs PATH] [--image IMG|--pytorch215] [--json]
                                              Run quick Polaris GPU benchmark (FP16/FP32 GEMM, H2D/D2H, topk)
  report [--rootfs PATH] [--image IMG|--pytorch215]
                                              Generate a GitHub Markdown hardware verification report (doctor + info + bench)
  run [--rootfs PATH] [--image IMG|--pytorch215] <cmd...>
                                              Launch any command inside ROCm 10.1 (native, rocm-run, or Docker fallback)
  verify [--rootfs PATH] [--image IMG|--pytorch215] [args...]
                                              Run the full 18-check hardware + ROCm 10.1 + r800 verification suite
  pull [--image R] [--tag T] [--dest DIR]     Pull turnkey OCI rootfs without a Docker daemon
  examples [--list|--all|NAME]                List or execute real-world live GPU example workloads
  version                                     Print CLI version
  help                                        Show this help message

ENVIRONMENT:
  ROCM10_ROOT       Local OCI rootfs path (default: ~/rocm10/rootfs)
  GFX803_IMAGE      Default Docker fallback image (default: {DEFAULT_DOCKER_IMAGE})
  ROCM_GFX803_REPO  Explicit path to cloned rocm-gfx803 repository",
        env!("CARGO_PKG_VERSION")
    )
}

fn print_help() {
    println!("{}", format_help());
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
        "perf" => run_subcommand_perf(&args[1..]),
        "info" => run_subcommand_info(&args[1..]),
        "bench" => run_subcommand_bench(&args[1..]),
        "report" => run_subcommand_report(&args[1..]),
        "run" => run_subcommand_rocm_run(&args[1..]),
        "verify" => run_subcommand_verify(&args[1..]),
        "pull" => run_subcommand_pull(&args[1..]),
        "examples" => run_subcommand_examples(&args[1..]),
        "version" | "--version" | "-V" => {
            println!("{}", format_version());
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

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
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

    #[test]
    fn test_parse_bench_args_valid() {
        let parsed = parse_bench_args(&svec(&["--rootfs", "/tmp/rf", "--json"])).unwrap();
        assert_eq!(
            parsed,
            BenchArgs {
                rootfs: Some("/tmp/rf".to_string()),
                image: None,
                as_json: true,
                help: false,
            }
        );

        let eq = parse_bench_args(&svec(&["--rootfs=/opt/rf", "--pytorch215"])).unwrap();
        assert_eq!(eq.rootfs.as_deref(), Some("/opt/rf"));
        assert_eq!(eq.image.as_deref(), Some(PYTORCH215_DOCKER_IMAGE));
        assert!(!eq.as_json);

        let img = parse_bench_args(&svec(&["--image=custom/img:dev"])).unwrap();
        assert_eq!(img.image.as_deref(), Some("custom/img:dev"));

        let help = parse_bench_args(&svec(&["--help"])).unwrap();
        assert!(help.help);
    }

    #[test]
    fn test_parse_bench_args_errors() {
        assert!(parse_bench_args(&svec(&["--rootfs"])).is_err());
        assert!(parse_bench_args(&svec(&["--rootfs="])).is_err());
        assert!(parse_bench_args(&svec(&["--image"])).is_err());
        assert!(parse_bench_args(&svec(&["--image="])).is_err());
        assert!(parse_bench_args(&svec(&["--unknown"])).is_err());
    }

    #[test]
    fn test_parse_info_args() {
        let parsed = parse_info_args(&svec(&["--rootfs", "/home/u/rocm10/rootfs-pr13"])).unwrap();
        assert_eq!(parsed.rootfs.as_deref(), Some("/home/u/rocm10/rootfs-pr13"));
        assert_eq!(parsed.image, None);
        assert!(!parsed.help);

        let eq = parse_info_args(&svec(&["--rootfs=/tmp/r", "--image", "my/rocm:v1"])).unwrap();
        assert_eq!(eq.rootfs.as_deref(), Some("/tmp/r"));
        assert_eq!(eq.image.as_deref(), Some("my/rocm:v1"));

        let pt = parse_info_args(&svec(&["--pytorch215"])).unwrap();
        assert_eq!(pt.image.as_deref(), Some(PYTORCH215_DOCKER_IMAGE));

        assert!(parse_info_args(&svec(&["--rootfs"])).is_err());
        assert!(parse_info_args(&svec(&["--image"])).is_err());
        assert!(parse_info_args(&svec(&["--bogus"])).is_err());
    }

    #[test]
    fn test_parse_bench_output_and_formatting() {
        let raw = "\
some stray warning line
GFX803_BENCH:device=AMD Radeon RX 570 Series
GFX803_BENCH:torch=2.14.0+gitd70fd61
GFX803_BENCH:hip=7.16.26385
GFX803_BENCH:fp16_tflops=2.8612
GFX803_BENCH:fp16_ms=6.0123
GFX803_BENCH:fp32_tflops=4.1234
GFX803_BENCH:fp32_ms=4.1700
GFX803_BENCH:h2d_gbs=3.0500
GFX803_BENCH:h2d_ms=5.5011
GFX803_BENCH:d2h_gbs=1.4200
GFX803_BENCH:d2h_ms=11.8149
GFX803_BENCH:topk_us=115.42
GFX803_BENCH:topk_ok=true
";
        let res = parse_bench_output(raw).unwrap();
        assert_eq!(res.device, "AMD Radeon RX 570 Series");
        assert!(res.topk_ok);
        assert!((res.fp16_tflops - 2.8612).abs() < 1e-6);

        let json = format_bench_json(&res, "Ubuntu 26.04.1 LTS", "7.0.0-44-generic");
        assert!(json.contains("\"schema\": \"minpeter/rocm-gfx803/cli-bench-v1\""));
        assert!(json.contains("\"cli_version\": \"0.4.0\""));
        assert!(json.contains("\"hgemm_2048_fp16\": { \"tflops\": 2.86, \"latency_ms\": 6.01 }"));
        assert!(json.contains("\"topk_2x4_k2\": { \"latency_us\": 115.4, \"correct\": true }"));

        let table = format_bench_table(&res, "7.0.0-44-generic");
        assert!(table.contains("FP16 HGEMM (2048^3)"));
        assert!(table.contains("2.86 TFLOPS"));
        assert!(table.contains("torch.topk ([2, 4] k=2)"));
        assert!(table.contains("PASS"));
    }

    #[test]
    fn test_parse_bench_output_missing_field() {
        let incomplete = "GFX803_BENCH:device=RX570\n";
        assert!(parse_bench_output(incomplete).is_err());
    }

    #[test]
    fn test_parse_and_format_info() {
        let raw = "\
GFX803_INFO:device=AMD Radeon RX 570 Series
GFX803_INFO:torch=2.14.0+gitd70fd61
GFX803_INFO:hip=7.16.26385
GFX803_INFO:triton=3.8.0+git675c5987
GFX803_INFO:onnxruntime=1.29.0+gfx803
GFX803_INFO:vllm=0.29.0+gfx803
GFX803_INFO:gfx803_ops=0.1.0 (loaded)
GFX803_INFO:r800_addrlib=enabled (imageSupport=1, /opt/rocr-r800/lib)
";
        let rt = parse_info_output(raw);
        assert_eq!(rt.device_name.as_deref(), Some("AMD Radeon RX 570 Series"));
        assert_eq!(rt.torch, "2.14.0+gitd70fd61");
        assert_eq!(rt.vllm, "0.29.0+gfx803");
        assert!(rt.r800_addrlib.contains("imageSupport=1"));

        let summary = format_info_summary(
            "Ubuntu 26.04.1 LTS",
            "7.0.0-44-generic",
            "AMD Radeon RX 570 Series (polaris10, gfx803, 128 SIMDs)",
            "8192 MiB total (500 MiB used, 7692 MiB free, card0)",
            "/home/u/rocm10/rootfs-pr13",
            Some(&rt),
        );
        assert!(summary.contains("gfx803 info v0.4.0"));
        assert!(summary.contains("ONNX Runtime  : 1.29.0+gfx803"));
        assert!(summary.contains("r800 addrlib  : enabled (imageSupport=1"));

        let offline = format_info_summary(
            "Ubuntu 26.04.1 LTS",
            "7.0.0-44-generic",
            "polaris10",
            "8192 MiB",
            "/tmp/none",
            None,
        );
        assert!(offline.contains("ROCm 10.1     : unavailable"));
    }

    #[test]
    fn test_format_version_and_help() {
        assert_eq!(format_version(), "gfx803 0.4.0");
        let help = format_help();
        assert!(help.contains("gfx803 v0.4.0"));
        assert!(help.contains("perf [status|high|auto] [--card N] [--json]"));
        assert!(help.contains("report [--rootfs PATH] [--image IMG|--pytorch215]"));
        assert!(help.contains("bench [--rootfs PATH] [--image IMG|--pytorch215] [--json]"));
        assert!(help.contains("info [--rootfs PATH] [--image IMG|--pytorch215]"));
        assert!(help.contains("doctor [--json] [--strict]"));
        assert!(help.contains("GFX803_IMAGE"));
    }

    #[test]
    fn test_resolve_docker_image_precedence() {
        assert_eq!(
            resolve_docker_image(Some("custom/img:1"), Some("env/img:2")),
            "custom/img:1"
        );
        assert_eq!(
            resolve_docker_image(None, Some("env/img:2")),
            "env/img:2"
        );
        assert_eq!(
            resolve_docker_image(Some(""), Some("")),
            DEFAULT_DOCKER_IMAGE
        );
        assert_eq!(resolve_docker_image(None, None), DEFAULT_DOCKER_IMAGE);
    }

    #[test]
    fn test_resolve_execution_backend_native_priority() {
        let probe = BackendProbe {
            in_container: true,
            explicit_image: Some(PYTORCH215_DOCKER_IMAGE.to_string()),
            env_image: None,
            repo_root: Some(PathBuf::from("/repo")),
            resolved_rootfs: PathBuf::from("/home/u/rocm10/rootfs"),
            rootfs_has_python: true,
            docker_available: true,
        };
        assert_eq!(
            resolve_execution_backend(&probe).unwrap(),
            ExecutionBackend::Native
        );
    }

    #[test]
    fn test_resolve_execution_backend_explicit_image_and_pytorch215() {
        let probe = BackendProbe {
            in_container: false,
            explicit_image: Some(PYTORCH215_DOCKER_IMAGE.to_string()),
            env_image: Some("env/other:latest".to_string()),
            repo_root: Some(PathBuf::from("/repo")),
            resolved_rootfs: PathBuf::from("/home/u/rocm10/rootfs"),
            rootfs_has_python: true,
            docker_available: true,
        };
        assert_eq!(
            resolve_execution_backend(&probe).unwrap(),
            ExecutionBackend::Docker {
                image: PYTORCH215_DOCKER_IMAGE.to_string()
            }
        );

        let no_docker = BackendProbe {
            docker_available: false,
            ..probe
        };
        assert!(resolve_execution_backend(&no_docker).is_err());
    }

    #[test]
    fn test_resolve_execution_backend_rocm_run_and_docker_fallback() {
        // 1. Cloned repo + valid rootfs -> RocmRun (even if docker is also installed)
        let local = BackendProbe {
            in_container: false,
            explicit_image: None,
            env_image: None,
            repo_root: Some(PathBuf::from("/work/rocm-gfx803")),
            resolved_rootfs: PathBuf::from("/home/u/rocm10/rootfs"),
            rootfs_has_python: true,
            docker_available: true,
        };
        assert_eq!(
            resolve_execution_backend(&local).unwrap(),
            ExecutionBackend::RocmRun {
                repo_root: PathBuf::from("/work/rocm-gfx803"),
                rootfs: PathBuf::from("/home/u/rocm10/rootfs"),
            }
        );

        // 2. Zero-clone (no repo) + docker available -> automatic Docker fallback
        let zero_clone = BackendProbe {
            repo_root: None,
            rootfs_has_python: false,
            ..local.clone()
        };
        assert_eq!(
            resolve_execution_backend(&zero_clone).unwrap(),
            ExecutionBackend::Docker {
                image: DEFAULT_DOCKER_IMAGE.to_string(),
            }
        );

        // 3. Repo exists, rootfs missing, GFX803_IMAGE set -> Docker fallback with env image
        let missing_rootfs = BackendProbe {
            env_image: Some("ghcr.io/custom/gfx803:test".to_string()),
            rootfs_has_python: false,
            ..local.clone()
        };
        assert_eq!(
            resolve_execution_backend(&missing_rootfs).unwrap(),
            ExecutionBackend::Docker {
                image: "ghcr.io/custom/gfx803:test".to_string(),
            }
        );

        // 4. Neither rootfs nor docker -> error
        let unavailable = BackendProbe {
            repo_root: None,
            rootfs_has_python: false,
            docker_available: false,
            ..local
        };
        assert!(resolve_execution_backend(&unavailable).is_err());
    }

    #[test]
    fn test_build_docker_run_args_interactive_and_non_interactive() {
        let wd = Path::new("/home/user/project");

        // Non-interactive capture (info/bench/report/verify): must NOT pass -it
        let verify_cmd = svec(&["verify-gfx803", "--check-r800"]);
        let non_tty = build_docker_run_args(PYTORCH215_DOCKER_IMAGE, wd, false, &verify_cmd);
        assert!(!non_tty.contains(&"-it".to_string()));
        assert_eq!(
            non_tty,
            svec(&[
                "run",
                "--rm",
                "--device=/dev/kfd",
                "--device=/dev/dri",
                "--group-add=video",
                "--group-add=render",
                "-v",
                "/home/user/project:/work",
                "-w",
                "/work",
                PYTORCH215_DOCKER_IMAGE,
                "verify-gfx803",
                "--check-r800",
            ])
        );

        // Interactive TTY `gfx803 run`: includes -it right after --rm
        let run_cmd = svec(&["python", "train.py"]);
        let tty = build_docker_run_args("custom/rocm:tag", wd, true, &run_cmd);
        assert_eq!(tty[0], "run");
        assert_eq!(tty[1], "--rm");
        assert_eq!(tty[2], "-it");
        assert!(tty.contains(&"custom/rocm:tag".to_string()));
        assert_eq!(&tty[tty.len() - 2..], &["python", "train.py"]);
    }

    #[test]
    fn test_parse_run_args() {
        let r1 = parse_run_args(&svec(&[
            "--pytorch215",
            "python",
            "-c",
            "import torch",
        ]))
        .unwrap();
        assert_eq!(r1.image.as_deref(), Some(PYTORCH215_DOCKER_IMAGE));
        assert_eq!(r1.cmd, svec(&["python", "-c", "import torch"]));
        assert!(!r1.help);

        let r2 = parse_run_args(&svec(&[
            "--image=ghcr.io/minpeter/rocm-gfx803:dev",
            "--",
            "python",
            "--help",
        ]))
        .unwrap();
        assert_eq!(
            r2.image.as_deref(),
            Some("ghcr.io/minpeter/rocm-gfx803:dev")
        );
        assert_eq!(r2.cmd, svec(&["python", "--help"]));

        // `--help` after command must pass through to the command, not set RunArgs.help
        let r3 = parse_run_args(&svec(&["python", "--help"])).unwrap();
        assert!(!r3.help);
        assert_eq!(r3.cmd, svec(&["python", "--help"]));

        let r4 = parse_run_args(&svec(&["--help"])).unwrap();
        assert!(r4.help);

        assert!(parse_run_args(&svec(&["--image"])).is_err());
        assert!(parse_run_args(&svec(&["--rootfs"])).is_err());
    }

    #[test]
    fn test_parse_verify_args() {
        let v1 = parse_verify_args(&svec(&[
            "--pytorch215",
            "--check-r800",
            "--json",
            "out.json",
        ]))
        .unwrap();
        assert_eq!(v1.image.as_deref(), Some(PYTORCH215_DOCKER_IMAGE));
        assert_eq!(v1.pass_args, svec(&["--check-r800", "--json", "out.json"]));

        let v2 = parse_verify_args(&svec(&[
            "--check-r800",
            "--rootfs=/tmp/rf",
            "--image",
            "my/img:1",
        ]))
        .unwrap();
        assert_eq!(v2.rootfs.as_deref(), Some("/tmp/rf"));
        assert_eq!(v2.image.as_deref(), Some("my/img:1"));
        assert_eq!(v2.pass_args, svec(&["--check-r800"]));

        assert!(parse_verify_args(&svec(&["--image="])).is_err());
        assert!(parse_verify_args(&svec(&["--rootfs"])).is_err());
    }

    #[test]
    fn test_parse_report_args() {
        let p1 = parse_report_args(&svec(&["--rootfs", "/tmp/rf"])).unwrap();
        assert_eq!(p1.rootfs.as_deref(), Some("/tmp/rf"));
        assert_eq!(p1.image, None);
        assert!(!p1.help);

        let p2 = parse_report_args(&svec(&["--pytorch215"])).unwrap();
        assert_eq!(p2.image.as_deref(), Some(PYTORCH215_DOCKER_IMAGE));

        let p3 = parse_report_args(&svec(&["--image", "ghcr.io/minpeter/rocm-gfx803:latest"]))
            .unwrap();
        assert_eq!(p3.image.as_deref(), Some(DEFAULT_DOCKER_IMAGE));

        let p4 = parse_report_args(&svec(&["--help"])).unwrap();
        assert!(p4.help);

        assert!(parse_report_args(&svec(&["--image"])).is_err());
        assert!(parse_report_args(&svec(&["--rootfs="])).is_err());
        assert!(parse_report_args(&svec(&["--nope"])).is_err());
    }

    #[test]
    fn test_format_hardware_report_markdown_complete_and_offline() {
        let rt = RuntimeInfo {
            device_name: Some("AMD Radeon RX 570 Series".to_string()),
            torch: "2.14.0+gitd70fd61".to_string(),
            hip: "7.16.26385".to_string(),
            triton: "3.8.0".to_string(),
            onnxruntime: "1.29.0+gfx803".to_string(),
            vllm: "0.29.0+gfx803".to_string(),
            gfx803_ops: "0.1.0 (loaded)".to_string(),
            r800_addrlib: "enabled (imageSupport=1, /opt/rocr-r800/lib)".to_string(),
        };
        let bench = BenchResult {
            device: "AMD Radeon RX 570 Series".to_string(),
            torch_version: "2.14.0+gitd70fd61".to_string(),
            hip_version: "7.16.26385".to_string(),
            fp16_tflops: 2.90,
            fp16_ms: 5.93,
            fp32_tflops: 0.57,
            fp32_ms: 30.17,
            h2d_gbs: 8.30,
            h2d_ms: 2.02,
            d2h_gbs: 1.68,
            d2h_ms: 9.99,
            topk_us: 64.4,
            topk_ok: true,
        };
        let data = HardwareReportData {
            os: "Ubuntu 26.04.1 LTS".to_string(),
            kernel: "7.0.0-44-generic".to_string(),
            gpu: "AMD Radeon RX 570 Series (polaris10, gfx803, 128 SIMDs)".to_string(),
            vram: "8192 MiB total (506 MiB used, 7686 MiB free, card0)".to_string(),
            pcie_atomics: "32-bit & 64-bit enabled (flags=1)".to_string(),
            mclk: "max 1750 MHz, active 300 MHz (<= 1750 MHz)".to_string(),
            aspm: "[default]".to_string(),
            doctor_summary: "7 passed, 0 warnings, 0 failed".to_string(),
            runtime: "/home/minpeter/rocm10/rootfs".to_string(),
            runtime_info: Some(rt),
            bench: Some(bench.clone()),
        };

        let md = format_hardware_report(&data);
        assert!(md.starts_with("### AMD Polaris (gfx803) Hardware Verification Report"));
        assert!(md.contains("gfx803 report v0.4.0"));
        assert!(md.contains("| OS | Ubuntu 26.04.1 LTS"));
        assert!(md.contains("| Kernel | `7.0.0-44-generic` |"));
        assert!(md.contains("| GPU | AMD Radeon RX 570 Series (polaris10, gfx803, 128 SIMDs) |"));
        assert!(md.contains("| VRAM | 8192 MiB total (506 MiB used, 7686 MiB free, card0) |"));
        assert!(md.contains("| PCIe AtomicOps | 32-bit & 64-bit enabled (flags=1) |"));
        assert!(md.contains("| MCLK | max 1750 MHz, active 300 MHz (<= 1750 MHz) |"));
        assert!(md.contains("| ASPM | `[default]` |"));
        assert!(md.contains("| Runtime | `/home/minpeter/rocm10/rootfs` |"));
        assert!(md.contains("| PyTorch | `2.14.0+gitd70fd61` |"));
        assert!(md.contains("| HIP | `7.16.26385` |"));
        assert!(md.contains("| `r800 addrlib` | enabled (imageSupport=1, /opt/rocr-r800/lib) |"));
        assert!(md.contains("| FP16 HGEMM (`2048^3`) | 2.90 TFLOPS | 5.93 ms |"));
        assert!(md.contains("| FP32 SGEMM (`2048^3`) | 0.57 TFLOPS | 30.17 ms |"));
        assert!(md.contains("| H2D Copy (16 MB) | 8.30 GB/s | 2.02 ms |"));
        assert!(md.contains("| D2H Copy (16 MB) | 1.68 GB/s | 9.99 ms |"));
        assert!(md.contains("| `torch.topk` (`[2, 4] k=2`) | PASS | 64.4 us |"));
        assert!(md.ends_with(&format!("Submit at: {HARDWARE_REPORT_ISSUE_URL}")));

        // Verify FAIL rendering when topk_ok=false
        let mut fail_data = data.clone();
        fail_data.bench = Some(BenchResult {
            topk_ok: false,
            ..bench
        });
        let md_fail = format_hardware_report(&fail_data);
        assert!(md_fail.contains("| `torch.topk` (`[2, 4] k=2`) | FAIL | 64.4 us |"));

        // Verify offline/unavailable fallback rendering
        let offline_data = HardwareReportData {
            runtime_info: None,
            bench: None,
            ..data
        };
        let md_off = format_hardware_report(&offline_data);
        assert!(md_off.contains("| PyTorch | `unavailable` |"));
        assert!(md_off.contains("Live benchmark unavailable"));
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
        assert!(table.contains("gfx803 perf v0.4.0"));
        assert!(table.contains("card0"));
        assert!(table.contains("0x67df"));
        assert!(table.contains("300 / 1250 MHz"));
        assert!(table.contains("300 / 1750 MHz"));
        assert!(table.contains("no (root)"));
        assert!(table.contains("sudo gfx803 perf high"));

        let json = format_perf_json(&profiles);
        assert!(json.contains("\"schema\": \"minpeter/rocm-gfx803/cli-perf-v1\""));
        assert!(json.contains("\"cli_version\": \"0.4.0\""));
        assert!(json.contains("\"card\": \"card0\""));
        assert!(json.contains("\"power_dpm_force_performance_level\": \"auto\""));
        assert!(json.contains("\"active_mhz\": 300, \"min_mhz\": 300, \"max_mhz\": 1250, \"states\": 8"));
        assert!(json.contains("\"active_mhz\": 300, \"min_mhz\": 300, \"max_mhz\": 1750, \"states\": 3"));
        assert!(json.contains("\"writable\": false"));

        // Verify null clock fields when sysfs clock readings are absent
        let missing = vec![GpuPerfProfile {
            card: "card1".to_string(),
            device_id: "0x67ef".to_string(),
            level: "high".to_string(),
            sclk: DpmClockInfo::default(),
            mclk: DpmClockInfo::default(),
            writable: true,
        }];
        let json_null = format_perf_json(&missing);
        assert!(json_null.contains("\"active_mhz\": null, \"min_mhz\": null, \"max_mhz\": null, \"states\": 0"));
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
