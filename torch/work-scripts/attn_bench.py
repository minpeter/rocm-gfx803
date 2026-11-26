
import time, torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import gfx803_ops
B,H,L,D = 2,16,16384,64
torch.manual_seed(0)
q,k,v = (torch.nn.functional.normalize(torch.randn(B,H,L,D,device="cuda"),dim=-1)*8 for _ in range(3))
def bench(name, fn, n=1):
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): out = fn()
    torch.cuda.synchronize(); dt=(time.time()-t)/n
    print(f"{name}: {dt:.2f}s  {4*B*H*L*L*D/dt/1e12:.2f} TFLOPS", flush=True); return out
for backend in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
    try:
        with sdpa_kernel(backend):
            bench(str(backend), lambda: gfx803_ops._original_sdpa(q[:, :, :2048], k, v))
    except Exception as e: print(backend, "unavailable:", str(e).splitlines()[0][:150])
ref = bench("chunked fp32 256MB", lambda: gfx803_ops.chunked_sdpa(q,k,v))
gfx803_ops.SCORE_BUDGET_BYTES = 1024*2**20
bench("chunked fp32 1GB", lambda: gfx803_ops.chunked_sdpa(q,k,v))
def half(block):
    out = torch.empty_like(q); kt = k.half().transpose(-1,-2); vh = v.half(); s = D**-0.5
    for i in range(0, L, block):
        sc = torch.matmul(q[..., i:i+block, :].half(), kt).float().mul_(s).softmax(-1).half()
        out[..., i:i+block, :] = torch.matmul(sc, vh).float()
    return out
for blk in (256, 512, 1024):
    o = bench(f"fp16 qk/av, fp32 softmax, block {blk}", lambda: half(blk))
    print("  rel err vs fp32", ((o-ref).abs().max()/ref.abs().max()).item())
