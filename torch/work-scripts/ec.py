
import torch, time, sys
mode = sys.argv[1]
t=time.time()
if mode == 'empty':
    torch.cuda.empty_cache(); print('empty no alloc ok', time.time()-t, flush=True)
x = torch.randn(1024,1024,256, device='cuda'); del x
print('alloc+free ok', flush=True)
torch.cuda.empty_cache(); print('empty after alloc ok', time.time()-t, flush=True)
