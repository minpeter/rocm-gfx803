
import time, torch
from gfx803_ops.flash import flash_attention
import gfx803_ops
def ref(q,k,v):
    out = torch.empty_like(q); kt = k.transpose(-1,-2)
    for i in range(0, q.shape[2], 256):
        out[..., i:i+256, :] = torch.matmul((torch.matmul(q[..., i:i+256, :], kt) * q.shape[-1]**-0.5).softmax(-1), v)
    return out
torch.manual_seed(0)
for (B,H,L,S,D) in [(1,3,1000,777,64),(2,20,300,4101,64),(1,4,513,513,32)]:
    q,k,v = (torch.randn(B,H,n,D,device="cuda") for n in (L,S,S))
    o = flash_attention(q,k,v); r = ref(q,k,v)
    print("shape", (B,H,L,S,D), "rel err", ((o-r).abs().max()/r.abs().max()).item(), flush=True)
B,H,L,D = 2,16,16384,64
q,k,v = (torch.nn.functional.normalize(torch.randn(B,H,L,D,device="cuda"),dim=-1)*8 for _ in range(3))
r = ref(q,k,v)
for bm, bn in [(64,64),(128,64),(64,32),(128,32),(32,64)]:
    try:
        o = flash_attention(q,k,v,block_m=bm,block_n=bn); torch.cuda.synchronize(); t=time.time()
        o = flash_attention(q,k,v,block_m=bm,block_n=bn); torch.cuda.synchronize(); dt=time.time()-t
        print(f"block {bm}x{bn}: {dt:.2f}s {4*B*H*L*L*D/dt/1e12:.2f} TFLOPS err {((o-r).abs().max()/r.abs().max()).item():.2e}", flush=True)
    except Exception as e: print(bm, bn, "failed", repr(e)[:200])
