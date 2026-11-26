
import torch
a = torch.load("work/cond_fp32.pt", weights_only=False); b = torch.load("work/cond_fp16.pt", weights_only=False)
for k in ("feature1","feature2"):
    x, y = a[k].float(), b[k].float()
    print(k, "nan", torch.isnan(y).sum().item(), "rel max err", ((x-y).abs().max()/x.abs().max()).item(), "cos", torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), 0).item())
