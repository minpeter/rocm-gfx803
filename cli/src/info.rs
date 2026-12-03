use std::env;
use std::path::Path;
use std::process::ExitCode;

use crate::sysfs::summarize_host_gpu_and_vram;
use crate::util::{
    parse_os_pretty_name, parse_runtime_flag, probe_execution_backend, read_trimmed,
    resolve_rootfs_path, run_rocm_python_with_backend,
};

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
        if let Some(step) = parse_runtime_flag(args, i, &mut parsed.rootfs, &mut parsed.image)? {
            i += step;
            continue;
        }
        match args[i].as_str() {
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

pub const INFO_PYTHON_SCRIPT: &str = r#"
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

pub fn run_subcommand_info(args: &[String]) -> ExitCode {
    let parsed = match parse_info_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "gfx803 info: {e}\nUsage: gfx803 info [--rootfs PATH] [--image IMG | --pytorch215]"
            );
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
                    eprintln!(
                        "gfx803 info: warning: runtime probe failed: {}",
                        stderr.trim()
                    );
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

    let (gpu_summary, vram_summary) =
        summarize_host_gpu_and_vram(runtime.as_ref().and_then(|rt| rt.device_name.as_deref()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::PYTORCH215_DOCKER_IMAGE;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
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
        assert!(summary.contains(&format!("gfx803 info v{}", env!("CARGO_PKG_VERSION"))));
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
}
