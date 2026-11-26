
import os,sys,torch
here=os.getcwd()
sys.path[:0]=[here+'/third_party/TripoSG',here+'/third_party/TripoSG/scripts',here]
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
import triposg.models.autoencoders.autoencoder_kl_triposg, triposg.models.transformers.triposg_transformer, triposg.schedulers.scheduling_rectified_flow
pipe=TripoSGPipeline.from_pretrained('weights/TripoSG')
KEPT=[]
for cname in ('vae','image_encoder_dinov2','transformer'):
    m=getattr(pipe,cname)
    for n,t in list(m.named_parameters())+list(m.named_buffers()):
        info=(cname,n,tuple(t.shape),t.stride(),t.dtype,t.is_contiguous(),t.storage_offset(), t.untyped_storage().nbytes())
        print('TRY',info,flush=True)
        g=(t.to('cuda').half() if os.environ.get('TWO') and t.is_floating_point() else None)
        if g is None: g=(t.pin_memory() if os.environ.get('PIN') else t.clone() if os.environ.get('CLONE') else t).to('cuda',torch.float16 if t.is_floating_point() else None)
        torch.cuda.synchronize()
        if os.environ.get('KEEP'): KEPT.append(g)
print('ALL_OK')
