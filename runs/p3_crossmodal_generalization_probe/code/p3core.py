"""Common pose graph loading and measurement paths. No CUDA setup in this module."""
import safety as safe
from safety import *
from collections import Counter
from functools import lru_cache
import numpy as np
import torch
import dataset as ds
from unified_model import UnifiedModel
from objectives import seed_everything,finite
from train import trajectory
from geometry import metrics,omega
from force6 import soft
from covalent import precalc

PEP='pep_val_heldout'
VAL='pep_val_select'
LN='LNR_test'
NC='LNR_NCAA'
CP='CPSea_zeroshot'
HIST='CPSea_P0_P2'
SM='SM_test_dev'
TESTS=[PEP,LN,NC,CP,HIST]
MODELS=['U1','SigmaDock','P3_EMA']
BONDI=.986363250

def source(test=False):
    if test:
        check(safe.PHASE=='blind' and LOCK.exists(),'SM test before lock')
        return ds.Source(test=True)
    # U1 Source for train/val. Only the GEOM sampler and its unrelated row list are omitted.
    x=ds.Source.__new__(ds.Source)
    x.test=False
    x.rows=roster()
    check(set(x.rows)=={'train','val_select'},'training roster')
    x.allow={r['pocket'] for sub in x.rows.values() for r in sub}
    x.weights=Counter(r['scaffold'] for r in x.rows['train'])
    x.link=db(GEOM/'cd_linker_bare.sqlite')
    x.decor=db(GEOM/'cd_deco_clean.sqlite')
    x.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    x.sol=ds.witness_b.Solver()
    x.keys=x.sol.keys
    x.ids={k:i for i,k in enumerate(x.keys)}
    x.arr=dict(np.load(STATIC))
    x.deg=x.arr['degree']
    x.body=[x.sol.bank.body(k) for k in x.keys]
    x.q=[b['q'].numpy() for b in x.body]
    x.atoms=[np.array(a,dtype=int) for a in x.sol.atoms]
    x.vec=[b['tip'].numpy()-q[a] for b,q,a in zip(x.body,x.q,x.atoms)]
    x.r=[ds.rad(b['x'][:,0].tolist()) for b in x.body]
    x.neg=torch.load(CACHE72/'pools.pt',map_location='cpu',weights_only=False)
    check(len(x.keys)==2183 and x.arr['feat'].shape==(2183,270),'library')
    return x

def network(dev,path=U1):
    if path==U1:fixed(U1,SHA)
    else:
        check(safe.PHASE=='blind' and path==WEIGHT,'unexpected model')
        fixed(path,read(LOCK)['sha256'])
    net=UnifiedModel.load(path,dev)
    net.denoiser.diffuser._so3_diffuser.set_device(dev)
    check(not net.backbone.ligand_ligand_interactions and len(list(net.backbone.parameters()))==948,'U1 backbone')
    check(net.hp['trans_score_weight']==2. and net.hp['rot_score_weight']==.5,'loss scaling')
    check(not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32 and
          torch.are_deterministic_algorithms_enabled(),'precision')
    return net

def constants(x,dev):
    if x.ix['ca']:return precalc(x,dev)
    # Gly-only examples have no signed-volume term. Coincident zero vectors give an exact zero loss/gradient.
    import copy
    y=copy.copy(x);y.ix=dict(x.ix,ca=[[0,0,0,0]])
    return precalc(y,dev)

class Graphs:
    def __init__(self,dev):
        self.meta=read(W/'graphs.json')
        self.sets=read(W/'sets.json')
        self.dev=dev
    @lru_cache(768)
    def get(self,k):
        v=self.meta[k]
        file=W/v['path']
        check((safe.PHASE=='blind')==(v['path'].startswith('blind/')),'phase graph '+k)
        fixed(file,v['sha256'])
        x=torch.load(file,map_location='cpu',weights_only=False)
        check(x.key==k and x.N==v['n'] and x.P==v['p'],'graph identity')
        if v['path'].startswith('train/'):
            check(not x.ix['ring_cuts'] and not x.ix['closure'] and x.source=='pepbench','cycle in training')
            x.constants=constants(x,self.dev)
        return x

def kabsch(y,ref):
    a=y-y.mean(0);b=ref-ref.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    if np.linalg.det(u@vt)<0:u[:,-1]*=-1
    return float(np.sqrt(((a@(u@vt)-b)**2).sum(1).mean()))

@torch.no_grad()
def peptide(net,x,seed,grid):
    seed_everything(seed)
    a,=trajectory(net,[x],grid=grid)
    finite(a)
    y=(a.double()@x.axes.T+x.origin).numpy()
    st=metrics(y,x.xyz,x.ix)
    ct=soft(a,x.graph.ref_pos[:x.P],x.rl,x.rp)
    err=abs((omega(y,x.ix['omega'])-omega(x.xyz,x.ix['omega'])+180)%360-180)
    ring=st['ring_cuts_max_err_A']
    rec=dict(id=x.key,seed=seed,aa=x.aa,rmsd=st['rmsd_A'],fold=kabsch(y,x.xyz),soft=int(ct['pairs75']>0),
             pairs75=ct['pairs75'],E85=ct['E85'],CN=st['CN_MAE_A'],omega=st['omega_plane_deg'],
             drift=float(err.mean()),flips=st['flips'],centers=st['centers'],angle_count=len(err),
             flip=st['flip_rate'],cut=st['all_cuts_max_err_A'],closure=st['closure_max_err_A'],
             ring=ring,ring_pass=int(ring<.20) if ring is not None else None)
    rec.update(hit2=int(rec['rmsd']<2.),hit4=int(rec['rmsd']<4.))
    if not all(np.isfinite(q) for q in rec.values() if isinstance(q,float)):raise FloatingPointError('nonfinite peptide metric')
    return rec,y

def rank(v):
    # Step 0 is the reference, never a trained candidate.
    d=v['sm_ratios']
    return (0,v['pep']['median'],v['step']) if v['eligible'] else (
        1,max(0.,d['pose']-1.)+max(0.,d['trajectory']-1.),v['pep']['median'],v['step'])

def open_blind():
    doc=read(LOCK)
    fixed(R/'CONFIG.json',doc['config'])
    fixed(MONITOR,doc['curves'])
    fixed(WEIGHT,doc['sha256'])
    rows=[json.loads(z) for z in MONITOR.read_text().splitlines()]
    check([z['step'] for z in rows]==list(range(0,6001,1000)),'incomplete schedule')
    for r in rows:
        check(r['eligible']==(r['step']>0 and max(r['sm_ratios'].values())<=1.05),'eligibility')
    check(doc['selected']==min(rows[1:],key=rank),'choice')
    fixed(R/'SPLIT_AUDIT.json',read('CONFIG.json')['split_sha'])
    safe.PHASE='blind'
    return doc
