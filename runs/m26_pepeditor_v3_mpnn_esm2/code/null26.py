"""Post-lock CPU-only check of the missing-receptor-sequence branch on ten cropped fixtures."""
from panel26 import *
from support import precision,seed_everything
from v3 import base,hashes,receptor
from pep_data import bplus
import copy

@torch.no_grad()
def run():
    d=lock26()
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    seed_everything(642261)
    precision(False)
    torch.set_num_threads(2)
    arm='V3b'
    f=WEIGHT if d['winner']['arm']==arm else W/'best_m26_runnerup.pt'
    net=base(torch.device('cpu'),arm,f)
    check(hashes(net)==read('FROZEN_TENSORS.json'),'frozen')
    head=net.pep_editor_head
    sm=plan26()[2]
    src=Source(test=True)
    results=[]
    for k in sm:
        rows=read(W/'blind'/(k+'.json'))['rows']
        rec=receptor(rows,True)
        check(rec.esm is None,'missing sequence')
        x=bplus(src.pocket(k)['graph'],'AAAA')
        local,_,features=net.production([x])
        one=local[0]
        one.rec=rec
        alt=copy.copy(one)
        alt.rec=copy.copy(rec)
        alt.rec.esm=np.ones((len(rows),1280),dtype=np.float16)
        alt.drop_esm=True
        def first(z):
            a=head.encode(features[0],z)
            return head.decode(a,[20]*4)[1]
        a,b=first(one),first(alt)
        check(torch.isfinite(a).all() and torch.equal(a,b),'missing versus dropped sequence')
        results.append(dict(pocket=k,finite=True,max_abs=0.))
    write('NULL_ESM_CHECK.json',dict(arm='V3b',device='cpu',inputs=len(results),sha256=sha(f),
        protocol='Masked four-residue fixture, missing receptor embedding vs forced whole-example dropout. No generation or model selection.',results=results))
    status('NULL_CHECKED',inputs=len(results))
if __name__=='__main__':guard(run)
