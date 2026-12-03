#!/usr/bin/env python3
"""Example 07: Real-world Stable Diffusion 512x512 end-to-end image generation on gfx803.

Proves a full multi-module diffusion pipeline (CLIP text encoder + UNet2DConditionModel +
AutoencoderKL VAE + scheduler) runs end-to-end on AMD Polaris (gfx803) with PyTorch 2.15.0+gfx803
(or 2.14), verifies the generated 512x512 RGB image is finite and non-degenerate, and prints
elapsed time and peak VRAM usage.

Usage:
  python examples/07_diffusers_sd_e2e.py --out /tmp/gfx803_sd_sample.png
"""

import argparse
import os
import time
import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Stable Diffusion inference test on gfx803")
    parser.add_argument("--model", default="segmind/tiny-sd", help="Hugging Face diffusers model ID")
    parser.add_argument("--prompt", default="a glowing red crystal prism on a dark obsidian table, studio lighting")
    parser.add_argument("--steps", type=int, default=15, help="Denoising inference steps")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="/tmp/gfx803_sd_sample.png")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "No ROCm/HIP GPU available"
    try:
        from diffusers import StableDiffusionPipeline
    except ImportError:
        print("[SKIP] 07_diffusers_sd_e2e: diffusers not installed (pip install diffusers transformers accelerate safetensors)")
        return

    device = "cuda"
    print(f"Device:       {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Model:        {args.model} ({args.width}x{args.height}, {args.steps} steps, FP16)")

    t_load = time.perf_counter()
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    # Keep VAE in FP32 to avoid FP16 VAE overflow on Polaris (standard SD 1.5/Tiny-SD best practice)
    pipe.vae.to(dtype=torch.float32)
    pipe.to(device)
    pipe.enable_attention_slicing()
    load_s = time.perf_counter() - t_load

    gen = torch.Generator(device=device).manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        # Run UNet in FP16, cast latents to FP32 before VAE decode
        latents = pipe(
            args.prompt,
            num_inference_steps=args.steps,
            height=args.height,
            width=args.width,
            generator=gen,
            output_type="latent",
        ).images
        latents = (latents / pipe.vae.config.scaling_factor).to(dtype=torch.float32)
        decoded = pipe.vae.decode(latents, return_dict=False)[0]
        image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]

    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    arr = np.asarray(image, dtype=np.float32)
    assert arr.shape == (args.height, args.width, 3), f"Unexpected image shape: {arr.shape}"
    assert np.isfinite(arr).all(), "Generated image contains NaN/Inf!"
    std = float(arr.std())
    assert std > 10.0, f"Generated image looks flat/degenerate (std={std:.2f})"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    image.save(args.out)

    print(f"Load time:    {load_s:.2f}s")
    print(f"Gen time:     {gen_s:.2f}s ({args.steps / gen_s:.2f} it/s)")
    print(f"Peak VRAM:    {peak_mib:.1f} MiB")
    print(f"Image stats:  shape={arr.shape}, mean={arr.mean():.1f}, std={std:.1f} -> {args.out}")
    print("[PASS] 07_diffusers_sd_e2e")


if __name__ == "__main__":
    main()
