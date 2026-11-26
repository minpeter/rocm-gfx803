
import torch,sys
from safetensors import safe_open
f=safe_open('weights/TripoSG/transformer/diffusion_pytorch_model.safetensors','pt')
keys=[k for k in f.keys() if 'time_proj' in k]
print(keys)
for k in keys:
    t=f.get_tensor(k)
    for mode in ('to32','to16'):
        g=t.to('cuda') if mode=='to32' else t.to('cuda',torch.float16)
        torch.cuda.synchronize()
        print(k,mode,tuple(t.shape),t.dtype,'OK',flush=True)
