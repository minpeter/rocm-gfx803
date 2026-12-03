mod bench;
mod doctor;
mod guard;
mod info;
mod perf;
mod report;
mod runtime;
mod sysfs;
mod top;
mod tune;
mod util;

use std::env;
use std::process::ExitCode;

use crate::util::DEFAULT_DOCKER_IMAGE;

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
  top [--once] [--interval-ms N] [--json]     Real-time sysfs/hwmon Polaris GPU monitor (no rocm-smi or /dev/kfd ioctl)
  guard [--min-free-mib N] [--json]           Shared-GPU safety preflight (VRAM headroom, /proc contention, devcoredump, amdgpu faults)
  perf [status|high|auto] [--card N] [--json] Inspect or set GPU DPM performance level and SCLK/MCLK clocks
  tune [--quick|--exhaustive|--check|--export-fdb [OUT]]
                                              Audit/warmup MIOpen FindDB or export user .ufdb.txt to system .fdb.txt
  info [--rootfs PATH] [--image IMG|--pytorch215]
                                              Show host OS/kernel, Polaris GPU/VRAM, and ROCm 10.1 runtime versions
  bench [--rootfs PATH] [--image IMG|--pytorch215] [--json]
                                              Run Polaris v2 GPU benchmark (HGEMM, SGEMM, GEMV, Split-K, FlashAttn, H2D/D2H, topk)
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
            doctor::run_doctor(as_json, strict)
        }
        "top" => top::run_subcommand_top(&args[1..]),
        "guard" => guard::run_subcommand_guard(&args[1..]),
        "perf" => perf::run_subcommand_perf(&args[1..]),
        "tune" => tune::run_subcommand_tune(&args[1..]),
        "info" => info::run_subcommand_info(&args[1..]),
        "bench" => bench::run_subcommand_bench(&args[1..]),
        "report" => report::run_subcommand_report(&args[1..]),
        "run" => runtime::run_subcommand_rocm_run(&args[1..]),
        "verify" => runtime::run_subcommand_verify(&args[1..]),
        "pull" => runtime::run_subcommand_pull(&args[1..]),
        "examples" => runtime::run_subcommand_examples(&args[1..]),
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

    #[test]
    fn test_format_version_and_help() {
        assert_eq!(format_version(), "gfx803 0.5.0");
        let help = format_help();
        assert!(help.contains("gfx803 v0.5.0"));
        assert!(help.contains("top [--once] [--interval-ms N] [--json]"));
        assert!(help.contains("guard [--min-free-mib N] [--json]"));
        assert!(help.contains("tune [--quick|--exhaustive|--check|--export-fdb [OUT]]"));
        assert!(help.contains("perf [status|high|auto] [--card N] [--json]"));
        assert!(help.contains("report [--rootfs PATH] [--image IMG|--pytorch215]"));
        assert!(help.contains("bench [--rootfs PATH] [--image IMG|--pytorch215] [--json]"));
        assert!(help.contains("info [--rootfs PATH] [--image IMG|--pytorch215]"));
        assert!(help.contains("doctor [--json] [--strict]"));
        assert!(help.contains("GFX803_IMAGE"));
    }
}
