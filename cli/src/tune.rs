use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::util::find_repo_root;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuneArgs {
    pub quick: bool,
    pub exhaustive: bool,
    pub check: bool,
    pub export_fdb: bool,
    pub export_out: Option<String>,
    pub rootfs: Option<String>,
    pub dtypes: Option<String>,
    pub cu: Option<String>,
    pub seed_db: Option<String>,
    pub help: bool,
}

pub fn parse_tune_args(args: &[String]) -> Result<TuneArgs, String> {
    let mut parsed = TuneArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => {
                parsed.quick = true;
                i += 1;
            }
            "--exhaustive" => {
                parsed.exhaustive = true;
                i += 1;
            }
            "--check" => {
                parsed.check = true;
                i += 1;
            }
            "--export-fdb" => {
                parsed.export_fdb = true;
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    parsed.export_out = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            arg if arg.starts_with("--export-fdb=") => {
                let val = &arg["--export-fdb=".len()..];
                if val.is_empty() {
                    return Err("--export-fdb= requires a non-empty output path".to_string());
                }
                parsed.export_fdb = true;
                parsed.export_out = Some(val.to_string());
                i += 1;
            }
            "-o" | "--output" => {
                if i + 1 >= args.len() {
                    return Err("--output requires a file path".to_string());
                }
                parsed.export_out = Some(args[i + 1].clone());
                i += 2;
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
            "--dtypes" => {
                if i + 1 >= args.len() {
                    return Err("--dtypes requires a value (e.g. fp16,fp32)".to_string());
                }
                parsed.dtypes = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--dtypes=") => {
                let val = &arg["--dtypes=".len()..];
                if val.is_empty() {
                    return Err("--dtypes= requires a non-empty value".to_string());
                }
                parsed.dtypes = Some(val.to_string());
                i += 1;
            }
            "--cu" => {
                if i + 1 >= args.len() {
                    return Err("--cu requires an integer (e.g. 32 or 36)".to_string());
                }
                parsed.cu = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--cu=") => {
                let val = &arg["--cu=".len()..];
                if val.is_empty() {
                    return Err("--cu= requires a non-empty value".to_string());
                }
                parsed.cu = Some(val.to_string());
                i += 1;
            }
            "--seed-db" => {
                if i + 1 >= args.len() {
                    return Err("--seed-db requires a file path".to_string());
                }
                parsed.seed_db = Some(args[i + 1].clone());
                i += 2;
            }
            arg if arg.starts_with("--seed-db=") => {
                let val = &arg["--seed-db=".len()..];
                if val.is_empty() {
                    return Err("--seed-db= requires a non-empty file path".to_string());
                }
                parsed.seed_db = Some(val.to_string());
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

pub fn build_tune_script_args(parsed: &TuneArgs) -> Vec<String> {
    let mut args = Vec::new();
    if parsed.check {
        args.push("--check".to_string());
    }
    if parsed.quick {
        args.push("--quick".to_string());
    }
    if parsed.exhaustive {
        args.push("--exhaustive".to_string());
    }
    if let Some(ref rf) = parsed.rootfs {
        args.push("--rootfs".to_string());
        args.push(rf.clone());
    }
    if let Some(ref dt) = parsed.dtypes {
        args.push("--dtypes".to_string());
        args.push(dt.clone());
    }
    if let Some(ref cu) = parsed.cu {
        args.push("--cu".to_string());
        args.push(cu.clone());
    }
    if let Some(ref seed) = parsed.seed_db {
        args.push("--seed-db".to_string());
        args.push(seed.clone());
    }
    args
}

pub fn discover_ufdb_files_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("gfx803_") && n.ends_with(".ufdb.txt"))
        })
        .collect();
    files.sort();
    files
}

pub fn derive_default_fdb_output(user_db_dir: &Path, inputs: &[PathBuf]) -> PathBuf {
    if let Some(first) = inputs.first() {
        if let Some(name) = first.file_name().and_then(|n| n.to_str()) {
            if let Some(stem) = name.strip_suffix(".ufdb.txt") {
                return user_db_dir.join(format!("{stem}.fdb.txt"));
            }
        }
    }
    user_db_dir.join("gfx803_32.HIP.fdb.txt")
}

pub fn build_export_fdb_args(script: &Path, inputs: &[PathBuf], output: &Path) -> Vec<String> {
    let mut args = vec![script.display().to_string()];
    for inp in inputs {
        args.push(inp.display().to_string());
    }
    args.push("-o".to_string());
    args.push(output.display().to_string());
    args
}

fn default_miopen_user_db_dir() -> PathBuf {
    if let Ok(v) = env::var("MIOPEN_USER_DB_PATH") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".config/miopen")
}

pub fn run_subcommand_tune(args: &[String]) -> ExitCode {
    let parsed = match parse_tune_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "gfx803 tune: {e}\nUsage: gfx803 tune [--quick|--exhaustive|--check|--export-fdb [OUT]]"
            );
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 tune [--quick|--exhaustive|--check|--export-fdb [OUT]]");
        println!("MIOpen FindDB audit, persistent warmup/tuning, and .ufdb.txt -> .fdb.txt export for Polaris (gfx803).");
        println!("Options:");
        println!("  --check              Audit MIOpen DB files, caches, and env (dry-run, zero GPU compute)");
        println!("  --quick              Tune a compact subset of shapes for fast smoke-warmup");
        println!("  --exhaustive         Use SEARCH_DB_UPDATE (deep kernel search; slower)");
        println!("  --export-fdb [OUT]   Convert ~/.config/miopen/gfx803_*.ufdb.txt to system .fdb.txt via ufdb_to_fdb.py");
        println!("  --rootfs PATH        Forward --rootfs to rocm/tune-miopen-gfx803.sh");
        println!("  --dtypes LIST        Forward --dtypes (e.g. fp16,fp32)");
        println!("  --cu N               Override detected Polaris CU count (e.g. 32 or 36)");
        println!("  --seed-db FILE       Optional gfx803_*.HIP.fdb.txt to import");
        return ExitCode::SUCCESS;
    }

    let Some(repo) = find_repo_root() else {
        eprintln!(
            "gfx803 tune: could not locate rocm-gfx803 repo (set ROCM_GFX803_REPO to your clone)"
        );
        return ExitCode::from(1);
    };

    if parsed.export_fdb {
        let converter = repo.join("rocm/miopen-db/ufdb_to_fdb.py");
        if !converter.exists() {
            eprintln!(
                "gfx803 tune: converter script not found at {}",
                converter.display()
            );
            return ExitCode::from(1);
        }
        let user_db_dir = default_miopen_user_db_dir();
        let inputs = discover_ufdb_files_in(&user_db_dir);
        if inputs.is_empty() {
            eprintln!(
                "gfx803 tune: no gfx803_*.ufdb.txt files found in {} (run `gfx803 tune --quick` first)",
                user_db_dir.display()
            );
            return ExitCode::from(1);
        }
        let output = parsed
            .export_out
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| derive_default_fdb_output(&user_db_dir, &inputs));

        let py_args = build_export_fdb_args(&converter, &inputs, &output);
        return match Command::new("python3").args(&py_args).status() {
            Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
            Err(e) => {
                eprintln!("gfx803 tune: failed to run {}: {e}", converter.display());
                ExitCode::from(1)
            }
        };
    }

    let script = repo.join("rocm/tune-miopen-gfx803.sh");
    if !script.exists() {
        eprintln!("gfx803 tune: script not found at {}", script.display());
        return ExitCode::from(1);
    }
    let script_args = build_tune_script_args(&parsed);
    match Command::new("bash")
        .arg(&script)
        .args(&script_args)
        .status()
    {
        Ok(s) => ExitCode::from(s.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("gfx803 tune: failed to run {}: {e}", script.display());
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            "gfx803-tune-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_parse_tune_args() {
        assert_eq!(parse_tune_args(&svec(&[])).unwrap(), TuneArgs::default());

        let q = parse_tune_args(&svec(&["--quick", "--dtypes", "fp16", "--cu=32"])).unwrap();
        assert!(q.quick);
        assert!(!q.exhaustive);
        assert_eq!(q.dtypes.as_deref(), Some("fp16"));
        assert_eq!(q.cu.as_deref(), Some("32"));
        assert_eq!(
            build_tune_script_args(&q),
            svec(&["--quick", "--dtypes", "fp16", "--cu", "32"])
        );

        let chk = parse_tune_args(&svec(&["--check", "--rootfs", "/tmp/rf"])).unwrap();
        assert!(chk.check);
        assert_eq!(
            build_tune_script_args(&chk),
            svec(&["--check", "--rootfs", "/tmp/rf"])
        );

        let exh = parse_tune_args(&svec(&["--exhaustive"])).unwrap();
        assert!(exh.exhaustive);
        assert_eq!(build_tune_script_args(&exh), svec(&["--exhaustive"]));

        let exp1 = parse_tune_args(&svec(&["--export-fdb"])).unwrap();
        assert!(exp1.export_fdb);
        assert_eq!(exp1.export_out, None);

        let exp2 = parse_tune_args(&svec(&["--export-fdb", "/tmp/out.fdb.txt"])).unwrap();
        assert!(exp2.export_fdb);
        assert_eq!(exp2.export_out.as_deref(), Some("/tmp/out.fdb.txt"));

        let exp3 = parse_tune_args(&svec(&["--export-fdb=/tmp/eq.fdb.txt"])).unwrap();
        assert!(exp3.export_fdb);
        assert_eq!(exp3.export_out.as_deref(), Some("/tmp/eq.fdb.txt"));

        assert!(parse_tune_args(&svec(&["--help"])).unwrap().help);
        assert!(parse_tune_args(&svec(&["--export-fdb="])).is_err());
        assert!(parse_tune_args(&svec(&["--rootfs"])).is_err());
        assert!(parse_tune_args(&svec(&["--bogus"])).is_err());
    }

    #[test]
    fn test_discover_ufdb_and_export_args() {
        let dir = make_temp_dir("miopen");
        fs::write(dir.join("gfx803_32.HIP.ufdb.txt"), "k=s:1.0,0,alg\n").unwrap();
        fs::write(dir.join("gfx803_36.HIP.ufdb.txt"), "k=s:1.0,0,alg\n").unwrap();
        fs::write(dir.join("other.txt"), "ignore\n").unwrap();

        let inputs = discover_ufdb_files_in(&dir);
        assert_eq!(inputs.len(), 2);
        assert!(inputs[0].ends_with("gfx803_32.HIP.ufdb.txt"));

        let default_out = derive_default_fdb_output(&dir, &inputs);
        assert!(default_out.ends_with("gfx803_32.HIP.fdb.txt"));

        let args = build_export_fdb_args(
            Path::new("/repo/rocm/miopen-db/ufdb_to_fdb.py"),
            &inputs,
            &default_out,
        );
        assert_eq!(args[0], "/repo/rocm/miopen-db/ufdb_to_fdb.py");
        assert_eq!(args[args.len() - 2], "-o");
        assert_eq!(args[args.len() - 1], default_out.display().to_string());

        let _ = fs::remove_dir_all(&dir);
    }
}
