
import torch,sys
torch.manual_seed(0)
mode=sys.argv[1]
ts=[]
for i in range(600):
    n=int(torch.randint(1,4_000_000,(1,)))
    t=torch.randn(n)
    if mode=='to16': g=t.to('cuda',torch.float16)
    elif mode=='to32': g=t.to('cuda')
    else: g=t.to('cuda').half()
    ts.append(g)
    if i%3==0: ts.pop(0)
torch.cuda.synchronize()
s=sum(float(x.float().sum()) for x in ts)
print(mode,'OK',len(ts),round(s,1))
