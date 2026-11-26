
import torch, re
from huggingface_hub import hf_hub_download
from tsr.system import TSR
from omegaconf import OmegaConf
cfg = OmegaConf.load(hf_hub_download("stabilityai/TripoSR","config.yaml"))
OmegaConf.resolve(cfg); m = TSR(cfg)
new = [k for k in m.state_dict() if k.startswith("image_tokenizer")]
old = [k for k in torch.load(hf_hub_download("stabilityai/TripoSR","model.ckpt"), map_location="cpu", weights_only=True) if k.startswith("image_tokenizer")]
f = lambda ks: sorted(set(re.sub(r"\.\d+\.", ".N.", k) for k in ks))
print("NEW", f(new)); print("OLD", f(old)); print(len(new), len(old))
