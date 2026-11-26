
import torch,sys
from safetensors import safe_open
f=safe_open('weights/TripoSG/transformer/diffusion_pytorch_model.safetensors','pt')
t=f.get_tensor('time_proj.linear_2.weight')
case=sys.argv[1]
if case=='info':
    print('ptr%64',t.data_ptr()%64,'finite',bool(torch.isfinite(t).all()),'absmax',float(t.abs().max()),'n>65504',int((t.abs()>65504).sum()))
    sys.exit()
if case=='clone': x=t.clone().to('cuda',torch.float16)
if case=='randn': x=torch.randn_like(t).to('cuda',torch.float16)
if case=='gpucast': x=t.to('cuda'); torch.cuda.synchronize(); x=x.half()
if case=='cpucast': x=t.half().to('cuda')
if case=='half1': x=t[:1024].clone().to('cuda',torch.float16)
if case=='half2': x=t[1024:].clone().to('cuda',torch.float16)
torch.cuda.synchronize(); print(case,'OK')
