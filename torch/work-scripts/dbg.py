
import os, json, time, torch
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
import gfx803_ops
from idol.models import BiRefNet, GaussianFixedlenDecoder, LatentSeqMMFlowModel, OctreeProbabilityFixedlenDecoder
from idol.pipeline import WEIGHT_FILES
w = snapshot_download('speridlabs/idol', allow_patterns=WEIGHT_FILES)
cfg = json.load(open(os.path.join(w,'config.json')))
def step(msg):
    t=time.time(); torch.cuda.synchronize(); print(msg, 'sync', round(time.time()-t,3), flush=True)
    t=time.time(); torch.cuda.empty_cache(); print(msg, 'empty', round(time.time()-t,3), flush=True)
step('start')
def load(m, n):
    m.load_state_dict(load_file(os.path.join(w, n+'.safetensors')), strict=True); return m.eval().requires_grad_(False).cuda()
d = load(LatentSeqMMFlowModel(**cfg['denoiser']['args']), 'denoiser'); step('denoiser')
d2 = load(OctreeProbabilityFixedlenDecoder(**cfg['decoder']['args']), 'decoder'); step('decoder')
d3 = load(GaussianFixedlenDecoder(**cfg['decoder_gs']['args']), 'decoder_gs'); step('decoder_gs')
b = load(BiRefNet(), 'birefnet'); step('birefnet')
b.half(); step('half')
print(torch.cuda.memory_allocated()/2**30, flush=True)
