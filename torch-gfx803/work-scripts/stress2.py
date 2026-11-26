
import torch,sys
from safetensors.torch import load_file
mode=sys.argv[1]
sd=load_file('weights/TripoSG/vae/diffusion_pytorch_model.safetensors')
out={}
for k,v in sd.items():
    if mode=='clone': v=v.clone()
    if mode=='two': out[k]=v.to('cuda').half()
    else: out[k]=v.to('cuda',torch.float16)
torch.cuda.synchronize()
bad=sum(int((out[k].float().cpu()!=sd[k].half().float()).sum()) for k in sd)
print(mode,'OK tensors',len(out),'mismatches',bad)
