use std::env;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::util::{
    build_docker_run_args, default_rootfs, find_repo_root, parse_runtime_flag,
    probe_execution_backend, ExecutionBackend,
};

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
        if let Some(step) = parse_runtime_flag(args, i, &mut parsed.rootfs, &mut parsed.image)? {
            i += step;
            continue;
        }
        match args[i].as_str() {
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

pub fn run_subcommand_rocm_run(args: &[String]) -> ExitCode {
    let parsed = match parse_run_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 run: {e}\nUsage: gfx803 run [--rootfs PATH] [--image IMG | --pytorch215] [--] [command...]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!(
            "Usage: gfx803 run [--rootfs PATH] [--image IMG | --pytorch215] [--] [command...]"
        );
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
            let docker_args =
                build_docker_run_args(&image, &work_dir, interactive_tty, &parsed.cmd);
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
        if let Some(step) = parse_runtime_flag(args, i, &mut parsed.rootfs, &mut parsed.image)? {
            i += step;
            continue;
        }
        match args[i].as_str() {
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

pub fn run_subcommand_verify(args: &[String]) -> ExitCode {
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
            if parsed
                .pass_args
                .iter()
                .any(|a| a == "--host-only" || a == "-h" || a == "--help")
            {
                if let Some(repo_root) = find_repo_root() {
                    let script = repo_root.join("rocm/verify-gfx803.sh");
                    return match Command::new("bash")
                        .arg(&script)
                        .args(&parsed.pass_args)
                        .status()
                    {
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

pub fn run_subcommand_pull(args: &[String]) -> ExitCode {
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

pub fn run_subcommand_examples(args: &[String]) -> ExitCode {
    let Some(repo) = find_repo_root() else {
        eprintln!("gfx803 examples: could not locate rocm-gfx803 repo (set ROCM_GFX803_REPO)");
        return ExitCode::from(1);
    };
    let ex_dir = repo.join("examples");
    let Ok(entries) = fs::read_dir(&ex_dir) else {
        eprintln!(
            "gfx803 examples: directory not found at {}",
            ex_dir.display()
        );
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
        let code = run_subcommand_rocm_run(&["python".to_string(), script.display().to_string()]);
        if code != ExitCode::SUCCESS {
            failures += 1;
        }
    }
    if failures > 0 {
        eprintln!("\n=== Examples failed: {failures}/{} ===", targets.len());
        ExitCode::from(1)
    } else {
        println!(
            "\n=== All {}/{} examples PASSED ===",
            targets.len(),
            targets.len()
        );
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::PYTORCH215_DOCKER_IMAGE;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn test_parse_run_args() {
        let r1 = parse_run_args(&svec(&["--pytorch215", "python", "-c", "import torch"])).unwrap();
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
}
