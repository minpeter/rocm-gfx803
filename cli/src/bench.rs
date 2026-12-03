use std::env;
use std::path::Path;
use std::process::ExitCode;

use crate::util::{
    json_escape, parse_os_pretty_name, parse_runtime_flag, probe_execution_backend, read_trimmed,
    run_rocm_python_with_backend,
};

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
        if let Some(step) = parse_runtime_flag(args, i, &mut parsed.rootfs, &mut parsed.image)? {
            i += step;
            continue;
        }
        match args[i].as_str() {
            "--json" => {
                parsed.as_json = true;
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
pub struct GemvBench {
    pub ms: f64,
    pub gb_per_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SplitKBench {
    pub tflops: f64,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlashAttnBench {
    pub latency_ms: f64,
    pub peak_mib: f64,
    pub tflops: f64,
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
    pub gemv_1x4096_fp16: Option<GemvBench>,
    pub splitk_256x256x8192_fp16: Option<SplitKBench>,
    pub flash_attn_4096_causal_fp16: Option<FlashAttnBench>,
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
    let mut gemv_ms: Option<f64> = None;
    let mut gemv_gbs: Option<f64> = None;
    let mut splitk_tflops: Option<f64> = None;
    let mut splitk_ms: Option<f64> = None;
    let mut flash_attn_ms: Option<f64> = None;
    let mut flash_attn_peak_mib: Option<f64> = None;
    let mut flash_attn_tflops: Option<f64> = None;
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
            "gemv_ms" => gemv_ms = val.parse::<f64>().ok(),
            "gemv_gbs" => gemv_gbs = val.parse::<f64>().ok(),
            "splitk_tflops" => splitk_tflops = val.parse::<f64>().ok(),
            "splitk_ms" => splitk_ms = val.parse::<f64>().ok(),
            "flash_attn_ms" => flash_attn_ms = val.parse::<f64>().ok(),
            "flash_attn_peak_mib" => flash_attn_peak_mib = val.parse::<f64>().ok(),
            "flash_attn_tflops" => flash_attn_tflops = val.parse::<f64>().ok(),
            "h2d_gbs" => h2d_gbs = val.parse::<f64>().ok(),
            "h2d_ms" => h2d_ms = val.parse::<f64>().ok(),
            "d2h_gbs" => d2h_gbs = val.parse::<f64>().ok(),
            "d2h_ms" => d2h_ms = val.parse::<f64>().ok(),
            "topk_us" => topk_us = val.parse::<f64>().ok(),
            "topk_ok" => topk_ok = Some(val == "true" || val == "1"),
            _ => {}
        }
    }

    let gemv_1x4096_fp16 = match (gemv_ms, gemv_gbs) {
        (Some(ms), Some(gb_per_s)) => Some(GemvBench { ms, gb_per_s }),
        _ => None,
    };
    let splitk_256x256x8192_fp16 = match (splitk_tflops, splitk_ms) {
        (Some(tflops), Some(latency_ms)) => Some(SplitKBench { tflops, latency_ms }),
        _ => None,
    };
    let flash_attn_4096_causal_fp16 = match (flash_attn_ms, flash_attn_peak_mib, flash_attn_tflops)
    {
        (Some(latency_ms), Some(peak_mib), Some(tflops)) => Some(FlashAttnBench {
            latency_ms,
            peak_mib,
            tflops,
        }),
        _ => None,
    };

    Ok(BenchResult {
        device: device.ok_or("missing device in benchmark output")?,
        torch_version: torch_version.unwrap_or_else(|| "unknown".to_string()),
        hip_version: hip_version.unwrap_or_else(|| "unknown".to_string()),
        fp16_tflops: fp16_tflops.ok_or("missing fp16_tflops in benchmark output")?,
        fp16_ms: fp16_ms.ok_or("missing fp16_ms in benchmark output")?,
        fp32_tflops: fp32_tflops.ok_or("missing fp32_tflops in benchmark output")?,
        fp32_ms: fp32_ms.ok_or("missing fp32_ms in benchmark output")?,
        gemv_1x4096_fp16,
        splitk_256x256x8192_fp16,
        flash_attn_4096_causal_fp16,
        h2d_gbs: h2d_gbs.ok_or("missing h2d_gbs in benchmark output")?,
        h2d_ms: h2d_ms.ok_or("missing h2d_ms in benchmark output")?,
        d2h_gbs: d2h_gbs.ok_or("missing d2h_gbs in benchmark output")?,
        d2h_ms: d2h_ms.ok_or("missing d2h_ms in benchmark output")?,
        topk_us: topk_us.ok_or("missing topk_us in benchmark output")?,
        topk_ok: topk_ok.ok_or("missing topk_ok in benchmark output")?,
    })
}

pub fn format_bench_json(res: &BenchResult, host_os: &str, kernel: &str) -> String {
    let gemv_json = match &res.gemv_1x4096_fp16 {
        Some(g) => format!("{{ \"ms\": {:.3}, \"gb_per_s\": {:.2} }}", g.ms, g.gb_per_s),
        None => "null".to_string(),
    };
    let splitk_json = match &res.splitk_256x256x8192_fp16 {
        Some(s) => format!(
            "{{ \"tflops\": {:.2}, \"latency_ms\": {:.3} }}",
            s.tflops, s.latency_ms
        ),
        None => "null".to_string(),
    };
    let flash_json = match &res.flash_attn_4096_causal_fp16 {
        Some(f) => format!(
            "{{ \"latency_ms\": {:.2}, \"peak_mib\": {:.1}, \"tflops\": {:.2} }}",
            f.latency_ms, f.peak_mib, f.tflops
        ),
        None => "null".to_string(),
    };

    format!(
        "{{\n\
         \x20\x20\"schema\": \"minpeter/rocm-gfx803/cli-bench-v2\",\n\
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
         \x20\x20\x20\x20\"gemv_1x4096_fp16\": {gemv_json},\n\
         \x20\x20\x20\x20\"splitk_256x256x8192_fp16\": {splitk_json},\n\
         \x20\x20\x20\x20\"flash_attn_4096_causal_fp16\": {flash_json},\n\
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
    let mut out = format!(
        "=== gfx803 bench v{} ({} | Linux {kernel}) ===\n\
         Runtime: torch {} | HIP {}\n\n\
         {:<32} {:<24} {:>10}\n\
         {}\n\
         {:<32} {:<24} {:>7.2} ms\n\
         {:<32} {:<24} {:>7.2} ms",
        env!("CARGO_PKG_VERSION"),
        res.device,
        res.torch_version,
        res.hip_version,
        "Benchmark",
        "Result",
        "Latency",
        "-".repeat(68),
        "FP16 HGEMM (2048^3)",
        format!("{:.2} TFLOPS", res.fp16_tflops),
        res.fp16_ms,
        "FP32 SGEMM (2048^3)",
        format!("{:.2} TFLOPS", res.fp32_tflops),
        res.fp32_ms,
    );

    if let Some(ref g) = res.gemv_1x4096_fp16 {
        out.push_str(&format!(
            "\n{:<32} {:<24} {:>7.3} ms",
            "FP16 GEMV (1x4096 -> 4096)",
            format!("{:.2} GB/s", g.gb_per_s),
            g.ms,
        ));
    }
    if let Some(ref s) = res.splitk_256x256x8192_fp16 {
        out.push_str(&format!(
            "\n{:<32} {:<24} {:>7.3} ms",
            "FP16 Split-K (256x256x8192)",
            format!("{:.2} TFLOPS", s.tflops),
            s.latency_ms,
        ));
    }
    if let Some(ref f) = res.flash_attn_4096_causal_fp16 {
        out.push_str(&format!(
            "\n{:<32} {:<24} {:>7.2} ms",
            "FP16 FlashAttn (L=4096 causal)",
            format!("{:.2} TF | {:.1} MiB", f.tflops, f.peak_mib),
            f.latency_ms,
        ));
    }

    out.push_str(&format!(
        "\n{:<32} {:<24} {:>7.2} ms\n\
         {:<32} {:<24} {:>7.2} ms\n\
         {:<32} {:<24} {:>7.1} us",
        "H2D Copy (16 MB)",
        format!("{:.2} GB/s", res.h2d_gbs),
        res.h2d_ms,
        "D2H Copy (16 MB)",
        format!("{:.2} GB/s", res.d2h_gbs),
        res.d2h_ms,
        "torch.topk ([2, 4] k=2)",
        topk_status,
        res.topk_us,
    ));

    out
}

pub const BENCH_PYTHON_SCRIPT: &str = r#"
import time
import torch
import torch.nn.functional as F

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

# Tier-0 Wave64 LLM decode GEMV: F.linear([1, 4096], [4096, 4096]) FP16
gemv_ms = None
gemv_gbs = None
try:
    gx = torch.randn((1, 4096), device=dev, dtype=torch.float16)
    gw = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    with torch.no_grad():
        for _ in range(10):
            _ = F.linear(gx, gw)
        torch.cuda.synchronize()
        gemv_iters = 50
        t0 = time.perf_counter()
        for _ in range(gemv_iters):
            _ = F.linear(gx, gw)
        torch.cuda.synchronize()
        gemv_dt = (time.perf_counter() - t0) / gemv_iters
    gemv_bytes = (4096 * 4096 + 4096 + 4096) * 2
    gemv_ms = gemv_dt * 1e3
    gemv_gbs = (gemv_bytes / gemv_dt) / 1e9
    del gx, gw
except Exception:
    pass

# Deterministic 2-pass Split-K GEMM: [256, 8192] @ [8192, 256] FP16
splitk_tflops = None
splitk_ms = None
try:
    sa = torch.randn((256, 8192), device=dev, dtype=torch.float16)
    sb = torch.randn((8192, 256), device=dev, dtype=torch.float16)
    with torch.no_grad():
        for _ in range(5):
            _ = sa @ sb
        torch.cuda.synchronize()
        sk_iters = 20
        t0 = time.perf_counter()
        for _ in range(sk_iters):
            _ = sa @ sb
        torch.cuda.synchronize()
        sk_dt = (time.perf_counter() - t0) / sk_iters
    splitk_tflops = (2.0 * 256 * 256 * 8192) / (sk_dt * 1e12)
    splitk_ms = sk_dt * 1e3
    del sa, sb
except Exception:
    pass

# Native Wave64 FlashAttention-2 via gfx803_ops.install_sdpa(half=True): B=1, H=8, S=4096, D=64 causal FP16
flash_attn_ms = None
flash_attn_peak_mib = None
flash_attn_tflops = None
try:
    import gfx803_ops
    gfx803_ops.install_sdpa(half=True)
    torch.cuda.empty_cache()
    B, H, S, D = 1, 8, 4096, 64
    q = torch.randn((B, H, S, D), device=dev, dtype=torch.float16)
    k = torch.randn((B, H, S, D), device=dev, dtype=torch.float16)
    v = torch.randn((B, H, S, D), device=dev, dtype=torch.float16)
    with torch.no_grad():
        for _ in range(3):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        fa_iters = 8
        t0 = time.perf_counter()
        for _ in range(fa_iters):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        fa_dt = (time.perf_counter() - t0) / fa_iters
    flash_attn_ms = fa_dt * 1e3
    flash_attn_peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
    # Causal SDPA FLOPs: 2 * B * H * S^2 * D (half of full 4 * B * H * S^2 * D)
    flash_attn_tflops = (2.0 * B * H * S * S * D) / (fa_dt * 1e12)
    del q, k, v
except Exception:
    pass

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
if gemv_ms is not None and gemv_gbs is not None:
    print(f"GFX803_BENCH:gemv_ms={gemv_ms:.4f}")
    print(f"GFX803_BENCH:gemv_gbs={gemv_gbs:.4f}")
if splitk_tflops is not None and splitk_ms is not None:
    print(f"GFX803_BENCH:splitk_tflops={splitk_tflops:.4f}")
    print(f"GFX803_BENCH:splitk_ms={splitk_ms:.4f}")
if flash_attn_ms is not None and flash_attn_peak_mib is not None and flash_attn_tflops is not None:
    print(f"GFX803_BENCH:flash_attn_ms={flash_attn_ms:.4f}")
    print(f"GFX803_BENCH:flash_attn_peak_mib={flash_attn_peak_mib:.2f}")
    print(f"GFX803_BENCH:flash_attn_tflops={flash_attn_tflops:.4f}")
print(f"GFX803_BENCH:h2d_gbs={h2d_gbs:.4f}")
print(f"GFX803_BENCH:h2d_ms={h2d_ms:.4f}")
print(f"GFX803_BENCH:d2h_gbs={d2h_gbs:.4f}")
print(f"GFX803_BENCH:d2h_ms={d2h_ms:.4f}")
print(f"GFX803_BENCH:topk_us={topk_us:.2f}")
print(f"GFX803_BENCH:topk_ok={'true' if topk_ok else 'false'}")
"#;

pub fn run_subcommand_bench(args: &[String]) -> ExitCode {
    let parsed = match parse_bench_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gfx803 bench: {e}\nUsage: gfx803 bench [--rootfs PATH] [--image IMG | --pytorch215] [--json]");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("Usage: gfx803 bench [--rootfs PATH] [--image IMG | --pytorch215] [--json]");
        println!("Run the Polaris (gfx803) v2 GPU benchmark suite inside ROCm 10.1:");
        println!("  - 2048^3 FP16 HGEMM & FP32 SGEMM TFLOPS");
        println!("  - 1x4096 -> 4096 FP16 decode GEMV (ms, GB/s)");
        println!("  - 256x256x8192 FP16 Split-K GEMM (TFLOPS, ms)");
        println!("  - L=4096 causal FP16 FlashAttention-2 (ms, peak MiB, TFLOPS)");
        println!("  - 16 MB H2D / D2H PCIe bandwidth (GB/s)");
        println!("  - [2, 4] k=2 torch.topk latency & correctness");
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
        eprintln!(
            "gfx803 bench: benchmark failed (exit {:?})",
            output.status.code()
        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::PYTORCH215_DOCKER_IMAGE;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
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
    fn test_parse_bench_v2_output_and_formatting() {
        let raw = "\
some stray warning line
GFX803_BENCH:device=AMD Radeon RX 570 Series
GFX803_BENCH:torch=2.14.0+gitd70fd61
GFX803_BENCH:hip=7.16.26385
GFX803_BENCH:fp16_tflops=4.2100
GFX803_BENCH:fp16_ms=4.0800
GFX803_BENCH:fp32_tflops=3.9500
GFX803_BENCH:fp32_ms=4.3500
GFX803_BENCH:gemv_ms=0.1830
GFX803_BENCH:gemv_gbs=183.4000
GFX803_BENCH:splitk_tflops=3.3000
GFX803_BENCH:splitk_ms=0.3250
GFX803_BENCH:flash_attn_ms=11.2000
GFX803_BENCH:flash_attn_peak_mib=16.00
GFX803_BENCH:flash_attn_tflops=1.5300
GFX803_BENCH:h2d_gbs=10.2500
GFX803_BENCH:h2d_ms=1.6400
GFX803_BENCH:d2h_gbs=1.6100
GFX803_BENCH:d2h_ms=10.4100
GFX803_BENCH:topk_us=67.42
GFX803_BENCH:topk_ok=true
";
        let res = parse_bench_output(raw).unwrap();
        assert_eq!(res.device, "AMD Radeon RX 570 Series");
        assert!(res.topk_ok);
        assert!((res.fp16_tflops - 4.21).abs() < 1e-6);
        assert_eq!(
            res.gemv_1x4096_fp16,
            Some(GemvBench {
                ms: 0.183,
                gb_per_s: 183.4
            })
        );
        assert_eq!(
            res.splitk_256x256x8192_fp16,
            Some(SplitKBench {
                tflops: 3.3,
                latency_ms: 0.325
            })
        );
        assert_eq!(
            res.flash_attn_4096_causal_fp16,
            Some(FlashAttnBench {
                latency_ms: 11.2,
                peak_mib: 16.0,
                tflops: 1.53
            })
        );

        let json = format_bench_json(&res, "Ubuntu 26.04.1 LTS", "7.0.0-44-generic");
        assert!(json.contains("\"schema\": \"minpeter/rocm-gfx803/cli-bench-v2\""));
        assert!(json.contains(&format!(
            "\"cli_version\": \"{}\"",
            env!("CARGO_PKG_VERSION")
        )));
        assert!(json.contains("\"hgemm_2048_fp16\": { \"tflops\": 4.21, \"latency_ms\": 4.08 }"));
        assert!(json.contains("\"gemv_1x4096_fp16\": { \"ms\": 0.183, \"gb_per_s\": 183.40 }"));
        assert!(json
            .contains("\"splitk_256x256x8192_fp16\": { \"tflops\": 3.30, \"latency_ms\": 0.325 }"));
        assert!(json.contains("\"flash_attn_4096_causal_fp16\": { \"latency_ms\": 11.20, \"peak_mib\": 16.0, \"tflops\": 1.53 }"));
        assert!(json.contains("\"topk_2x4_k2\": { \"latency_us\": 67.4, \"correct\": true }"));

        let table = format_bench_table(&res, "7.0.0-44-generic");
        assert!(table.contains("FP16 HGEMM (2048^3)"));
        assert!(table.contains("FP16 GEMV (1x4096 -> 4096)"));
        assert!(table.contains("183.40 GB/s"));
        assert!(table.contains("FP16 Split-K (256x256x8192)"));
        assert!(table.contains("3.30 TFLOPS"));
        assert!(table.contains("FP16 FlashAttn (L=4096 causal)"));
        assert!(table.contains("1.53 TF | 16.0 MiB"));
        assert!(table.contains("torch.topk ([2, 4] k=2)"));
        assert!(table.contains("PASS"));
    }

    #[test]
    fn test_parse_bench_output_missing_field() {
        let incomplete = "GFX803_BENCH:device=RX570\n";
        assert!(parse_bench_output(incomplete).is_err());
    }
}
