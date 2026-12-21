"""Training-only CPU check of serialized model completeness and load isolation."""
from safety import R,check,read,sha,write
import os,torch
from dataset import Source,protein
from unified_model import UnifiedModel
from sampler import Sampler
from objectives import seed_everything

@torch.no_grad()
def test():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU checkpoint test')
    torch.set_num_threads(1)
    seed_everything(47)
    src=Source()
    row=src.rows['train'][0]
    h=row['pocket']
    pk=src.pocket(h)
    path=R/'stage1_frozen_best.pt'
    os.environ.update(U1_INFERENCE='1',U1_MODEL=path.name)
    net=UnifiedModel.load(path,torch.device('cpu'))
    check(not net.training and not any(p.requires_grad for p in net.parameters()),'inference mode')
    n=sum(p.numel() for p in net.backbone.parameters())
    check(n==read('CONFIG.json')['backbone_parameters'],'backbone size')
    hidden=net.production([protein(pk['graph'])])[2]
    logits=net.bag_head(hidden,[[]])
    check(logits.shape==(1,1,2184) and torch.isfinite(logits).all(),'bag shape')
    out=Sampler(src,net,.5).propose(h,14317)
    write(R/'incidents/cpu_smoke/reload.json',dict(sha256=sha(path),name=path.name,n=n,scope='train only',
        pocket=h,source_weights_disabled=True,proposal=out['bag'],attempts=len(out['attempts'])))
    print(path.name,n,logits.shape,out['bag'])

if __name__=='__main__':test()
