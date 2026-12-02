
import os, time, torch, faulthandler, sys
faulthandler.dump_traceback_later(90, exit=True)
import gfx803_ops
def step(msg):
    t=time.time(); torch.cuda.synchronize(); print(msg, 'sync', round(time.time()-t,3), flush=True)
    t=time.time(); torch.cuda.empty_cache(); print(msg, 'empty', round(time.time()-t,3), flush=True)
x = torch.randn(1000, device='cuda'); step('cuda init')
from transformers import AutoModel
m = AutoModel.from_pretrained(os.path.expanduser('~/torch-gfx803/weights/dinov3-vith16plus'), torch_dtype=torch.float32); step('dinov3 cpu')
from diffusers.models import AutoencoderKLFlux2
print('import diffusers ok', flush=True)
v = AutoencoderKLFlux2.from_pretrained('kaiyuyue/FLUX.2-dev-vae', torch_dtype=torch.float32); step('vae cpu')
