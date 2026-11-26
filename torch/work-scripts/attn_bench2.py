
import time, torch
B,H,L,D = 2,16,16384,64
torch.manual_seed(0)
q,k,v = (torch.nn.functional.normalize(torch.randn(B,H,L,D,device="cuda"),dim=-1)*8 for _ in range(3))
def bench(name, fn):
    fn(); torch.cuda.synchronize(); t=time.time(); out=fn(); torch.cuda.synchronize(); dt=time.time()-t
    print(f"{name}: {dt:.2f}s", flush=True); return out
def ref_fn():
    out = torch.empty_like(q); kt = k.transpose(-1,-2)
    for i in range(0, L, 256):
        out[..., i:i+256, :] = torch.matmul((torch.matmul(q[..., i:i+256, :], kt) * D**-0.5).softmax(-1), v)
    return out
ref = bench("fp32 ref", ref_fn)
qh, kh, vh = q.half().reshape(B*H, L, D), k.half().reshape(B*H, L, D).transpose(1,2), v.half().reshape(B*H, L, D)
def h16(block):
    out = torch.empty(B*H, L, D, dtype=torch.half, device="cuda")
    for i in range(0, L, block):
        sc = torch.bmm(qh[:, i:i+block], kh).mul_(D**-0.5)
        torch.softmax(sc, -1, out=sc) if False else None
        sc = torch.softmax(sc, -1)
        out[:, i:i+block] = torch.bmm(sc, vh)
    return out.view(B,H,L,D).float()
for blk in (256, 512):
    o = bench(f"all fp16 block {blk}", lambda: h16(blk)); print("  rel err", ((o-ref).abs().max()/ref.abs().max()).item())
try:
    import triton, triton.language as tl
    @triton.jit
    def add(x, y, o, n, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK); m = i < n
        tl.store(o+i, tl.load(x+i, mask=m)+tl.load(y+i, mask=m), mask=m)
    a = torch.randn(4096, device="cuda"); b = torch.randn(4096, device="cuda"); c = torch.empty_like(a)
    add[(4,)](a, b, c, 4096, BLOCK=1024); torch.cuda.synchronize()
    print("triton", triton.__version__, "ok", torch.allclose(c, a+b))
except Exception as e:
    print("triton failed:", repr(e)[:300])
