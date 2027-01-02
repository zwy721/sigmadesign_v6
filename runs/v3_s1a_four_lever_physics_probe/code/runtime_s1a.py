from lock import *
setup()
from routing import Engine,Dev,sm,mech,route,verify_trace,seed_everything,torch,fp32,model,precision
import numpy as np
from card import owner
from unittest.mock import patch
from rdkit import Chem
from inputs_s0 import MAIN,W
import time,inspect,io

def gpu(stage,rank,n):
    owner()
    torch.set_num_threads(1)
    u=os.environ['CUDA_VISIBLE_DEVICES']
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==u,'UUID')
    torch.cuda.set_per_process_memory_fraction(.2/n,0)
    check(torch.arange(5.,device='cuda:0').square().sum()==30,'selftest')
    status('SELFTEST',uuid=u,job=stage,rank=rank)
    seed_everything(642011)
    pools,rs=execution()
    net,info=model(1,torch.device('cuda:0'))
    precision(False)
    e=Engine(Dev({r.pocket for r in rs.values()}),net,.79)
    precision(False)
    e.initial=parameters(net)
    e.model_info=info
    return e,pools,rs
def parameters(net):
    return digest({k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in net.named_parameters()})
def complete(e,stage,rank,**kw):
    owner()
    fp32()
    check(parameters(e.net)==e.initial,'mutated weight')
    write(TMP/f'{stage}_{rank}_done.json',dict(model_sha=e.initial,uuid=os.environ['CUDA_VISIBLE_DEVICES'],**kw))
def original(e,r,d):
    p=Path(r.tensor)
    allowed_pt.add(p)
    fixed(p,r.pt_sha)
    z=e.z
    v=z.saved(p)
    check(z.hash_t(v['T'],v['R'])==r.terminal,'pose')
    if hasattr(e,'net'):e.select(e.net,2,vars(r))
    seed_everything(r.seed)
    pk=e.src.pocket(r.pocket)
    s=e.sample(r.pocket,r.bag,pk,d/'original')
    mech.radii(s)
    x=e.terminal(s,r.pocket,r.bag,v)
    q=z.rawscore(s,NS(**v),v['output'],z.pose(s,v['T'],v['R'],17))
    q.update(output=json.dumps(v['output']),status='replay',arm=MAIN,terminal=r.terminal)
    return s,v,x,pk,q
def array(path,arr):
    buf=io.BytesIO()
    np.save(buf,arr,allow_pickle=False)
    tmp=path.with_suffix('.part')
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)
    return sha(path)
