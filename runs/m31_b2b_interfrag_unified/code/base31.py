from card import *
import b1, sampler, torch,numpy as np, reader,witness_b
from objectives import seed_everything,noisy
from dataset import Source
from unified_model import UnifiedModel,soft_ports,link_loss,F
from stream import precision as mode
from functools import lru_cache
from types import SimpleNamespace as NS
import math
def precision(train):
    mode(train)
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(train and k!='cudnn')
    torch.backends.cuda.enable_math_sdp(True)
def atomic_save(path,data):
    f=path.with_suffix('.part')
    with f.open('wb') as w:
        torch.save(data,w);w.flush();os.fsync(w.fileno())
    f.replace(path)
def fingerprint(sd):
    return {k:hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
        for k,t in sd.items() if not target(k)}
def load(dev,path=START):
    if path==START:fixed(START,W_SHA)
    doc=torch.load(path,map_location='cpu',weights_only=False)
    st=doc['model']
    m=b1.attach(UnifiedModel(doc['hp'],st['editor_head.chem'],st['editor_head.degree']))
    m.load_state_dict(st,strict=True)
    check(all(torch.equal(t,st[k]) for k,t in m.state_dict().items()) and 'denoiser.model.b1_anchor.weight' in st,'load')
    m.denoiser.diffuser._so3_diffuser.set_device(dev)
    return m.eval().requires_grad_(False).to(dev)
from audit31 import *
from b1 import Batch,annotate,patch,finite
def target(k):
    return '.rad_func.10.' in k or k.endswith('distance_encoders.inter_fragments.bessel_fn.bessel_weights')
class Pool(b1.B1Source):
    def __init__(self,dev=False):
        sets=read(M29/'.work/rows.json')
        self.sol=witness_b.Solver()
        self.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
        self.test=dev
        self.rows={k:sets[k] for k in (['test_dev'] if dev else ['train','val_select'])}
        self.allow={x['pocket'] for rows in self.rows.values() for x in rows}
        if dev:
            self.growth=sets['growth']
            self.allow.update(read(B/'ASSETS.json')['pocket_payload_sha256'])
            return
        self.link=db(C)
        self.full=sets['full'];self.val=sets['val_full']
        self.allow.update(r['pocket'] for r in self.full+self.val)
        self.cdf=[np.cumsum([factor if int(x[key])>=7 else 1. for x in sets[part]])
                  for part,key,factor in [('train','n',2.5),('full','k',3.),('train','n',3.)]]
    def example(self,*args,**kw):
        with patch.object(b1,'TMP',M29/'.work'):return super().example(*args,**kw)
