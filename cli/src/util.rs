use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub const DEFAULT_DOCKER_IMAGE: &str = "ghcr.io/minpeter/rocm-gfx803:latest";
pub const PYTORCH215_DOCKER_IMAGE: &str = "ghcr.io/minpeter/rocm-gfx803:pytorch2.15";
pub const HARDWARE_REPORT_ISSUE_URL: &str =
    "https://github.com/minpeter/rocm-gfx803/issues/new?template=hardware-report.yml";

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

pub fn md_escape(s: &str) -> String {
    s.replace('|', "\\|").replace(['\r', '\n'], " ")
}

pub fn opt_u32_json(val: Option<u32>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

pub fn opt_u64_json(val: Option<u64>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

pub fn opt_f64_json(val: Option<f64>, decimals: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.decimals$}"),
        _ => "null".to_string(),
    }
}

pub fn opt_str_json(val: Option<&str>) -> String {
    match val {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".to_string(),
    }
}

pub fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

pub fn parse_os_pretty_name() -> String {
    if let Ok(content) = fs::read_to_string("/etc/os-release") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("PRETTY_NAME=") {
                return rest.trim_matches('"').to_string();
            }
        }
    }
    "Linux".to_string()
}

pub fn is_rw(path: &Path) -> bool {
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .is_ok()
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

pub fn find_repo_root() -> Option<PathBuf> {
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

pub fn default_rootfs() -> PathBuf {
    if let Ok(v) = env::var("ROCM10_ROOT") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join("rocm10/rootfs")
}

pub fn resolve_rootfs_path(rootfs_override: Option<&str>) -> PathBuf {
    match rootfs_override {
        Some(rf) if !rf.is_empty() => PathBuf::from(rf),
        _ => default_rootfs(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionBackend {
    Native,
    RocmRun { repo_root: PathBuf, rootfs: PathBuf },
    Docker { image: String },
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

pub fn is_in_container() -> bool {
    Path::new("/opt/rocm").exists() && Path::new("/opt/venv/bin/python").exists()
}

pub fn docker_is_available() -> bool {
    Command::new("docker")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

pub fn probe_execution_backend(
    rootfs_override: Option<&str>,
    explicit_image: Option<&str>,
) -> Result<ExecutionBackend, String> {
    let resolved_rootfs = resolve_rootfs_path(rootfs_override);
    let rootfs_has_python =
        fs::symlink_metadata(resolved_rootfs.join("opt/venv/bin/python")).is_ok();
    let in_container = is_in_container();
    let repo_root = find_repo_root();
    let env_image = env::var("GFX803_IMAGE").ok().filter(|s| !s.is_empty());

    let need_docker_check =
        !in_container && (explicit_image.is_some() || !(repo_root.is_some() && rootfs_has_python));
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

pub fn run_rocm_python_with_backend(
    backend: &ExecutionBackend,
    script: &str,
) -> Result<Output, String> {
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
            let inner_cmd = vec!["python".to_string(), "-c".to_string(), script.to_string()];
            let docker_args = build_docker_run_args(image, &work_dir, false, &inner_cmd);
            Command::new("docker")
                .args(&docker_args)
                .output()
                .map_err(|e| format!("failed to launch docker ({image}): {e}"))
        }
    }
}

/// Shared flag parser for `--rootfs`, `--image`, and `--pytorch215`.
/// Returns `Ok(Some(consumed))` when matched, `Ok(None)` if unrecognized, or `Err(msg)` on missing/empty value.
pub fn parse_runtime_flag(
    args: &[String],
    idx: usize,
    rootfs: &mut Option<String>,
    image: &mut Option<String>,
) -> Result<Option<usize>, String> {
    match args[idx].as_str() {
        "--rootfs" => {
            if idx + 1 >= args.len() {
                return Err("--rootfs requires a path argument".to_string());
            }
            *rootfs = Some(args[idx + 1].clone());
            Ok(Some(2))
        }
        arg if arg.starts_with("--rootfs=") => {
            let val = &arg["--rootfs=".len()..];
            if val.is_empty() {
                return Err("--rootfs= requires a non-empty path".to_string());
            }
            *rootfs = Some(val.to_string());
            Ok(Some(1))
        }
        "--image" => {
            if idx + 1 >= args.len() {
                return Err("--image requires an image argument".to_string());
            }
            *image = Some(args[idx + 1].clone());
            Ok(Some(2))
        }
        arg if arg.starts_with("--image=") => {
            let val = &arg["--image=".len()..];
            if val.is_empty() {
                return Err("--image= requires a non-empty image".to_string());
            }
            *image = Some(val.to_string());
            Ok(Some(1))
        }
        "--pytorch215" => {
            *image = Some(PYTORCH215_DOCKER_IMAGE.to_string());
            Ok(Some(1))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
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
    fn test_resolve_docker_image_precedence() {
        assert_eq!(
            resolve_docker_image(Some("custom/img:1"), Some("env/img:2")),
            "custom/img:1"
        );
        assert_eq!(resolve_docker_image(None, Some("env/img:2")), "env/img:2");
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

        let run_cmd = svec(&["python", "train.py"]);
        let tty = build_docker_run_args("custom/rocm:tag", wd, true, &run_cmd);
        assert_eq!(tty[0], "run");
        assert_eq!(tty[1], "--rm");
        assert_eq!(tty[2], "-it");
        assert!(tty.contains(&"custom/rocm:tag".to_string()));
        assert_eq!(&tty[tty.len() - 2..], &["python", "train.py"]);
    }
}
