
import torch,os,sys,re
here=os.getcwd(); sys.path[:0]=[here+'/third_party/Hunyuan3D-2.1/hy3dshape']
from omegaconf import OmegaConf
from hy3dshape.utils import instantiate_from_config
cfg=OmegaConf.load('weights/Hunyuan3D-2.1/hunyuan3d-dit-v2-1/config.yaml')
cond=instantiate_from_config(cfg['conditioner'])
ck=torch.load('weights/Hunyuan3D-2.1/hunyuan3d-dit-v2-1/model.fp16.ckpt',map_location='cpu',mmap=True,weights_only=False)
sd=ck['conditioner']
exp=set(cond.state_dict().keys()); got=set(sd.keys())
miss=sorted(exp-got); unexp=sorted(got-exp)
print(len(exp),len(got),'missing',len(miss),'unexpected',len(unexp))
pat=lambda k: re.sub(r'layer\.\d+\.','layer.N.',k)
print('MISS',sorted(set(map(pat,miss)))[:30]); print('UNEXP',sorted(set(map(pat,unexp)))[:30])
print(type(cond.main_image_encoder.model).__name__, cfg['conditioner'])
