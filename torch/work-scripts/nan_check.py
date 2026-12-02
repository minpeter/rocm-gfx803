
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.path.expanduser("~/torch-gfx803/scripts"))
import gfx803_ops
from run_idol import weights_dir
from idol import IdolPipeline
from tensordict import TensorDict
mode = sys.argv[1]
gfx803_ops.install_sdpa(half=(mode == "fp16"))
p = IdolPipeline(weights_dir(), device="cuda", encoder_offload=True, dinov3_dtype="fp32", encoder_dtype="fp32",
                 dinov3_repo=os.path.expanduser("~/torch-gfx803/weights/dinov3-vith16plus"), flux2_vae_repo="kaiyuyue/FLUX.2-dev-vae", flux2_vae_subfolder=None)
img = p.preprocess("work/out/microwave/input.png", mode="real")
px = torch.from_numpy(np.array(img)).permute(2,0,1).float().div(255)[None].cuda()
for m in (p.denoiser, p.decoder, p.decoder_gs, p.background_remover): m.to("cpu")
p.image_encoder.compute_device = torch.device("cuda")
t = time.time(); cond = p.image_encoder(px)
for k in ("feature1","feature2"):
    f = cond[k]; print(mode, k, tuple(f.shape), "nan", torch.isnan(f).sum().item(), "inf", torch.isinf(f).sum().item(), "absmax", f.abs().max().item(), flush=True)
print("encode s", time.time()-t, flush=True)
torch.save(cond.cpu(), f"work/cond_{mode}.pt")
