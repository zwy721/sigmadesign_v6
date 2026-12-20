from guard71 import *
from types import ModuleType
import pickle,zlib
os.environ['CROSSDOCKED_ROOT']=os.environ['CROSSDOCKED_SPLIT']=str(BIG/'no_reference')
def blocked(*args,**kw):raise Red('historical dataset loader disabled')
prep=ModuleType('sigmadesign6.prepare')
prep.ro=blocked
prep.ORIGINAL=BIG/'no_reference'
sys.modules[prep.__name__]=prep
import numpy as np,torch,reader,model_v15 as arm,gpu4
from torch import nn
from scipy.spatial.transform import Rotation
from sigmadesign6.chemistry import directions_v2,bridge_normal,SP3,LENGTH,LABELS
from sigmadesign6.metrics import metrics
from force6 import BONDI
W=[1.,6.,6.,4.673294,3.669537,5.954380]
ZNEW=[9,17,6,8,7]
NEW_R=np.array([BONDI[z] for z in ZNEW],np.float32)
def length5(types):
    return np.array([(1.40,1.75,1.47,1.42,1.45) if z==7 else (1.38,1.78,1.53,1.43,1.47) if h==int(SP3) else LENGTH[1:] for z,h,*_ in types],np.float32)
def norm(d):
    return np.sqrt(np.einsum('...i,...i->...',d,d))
def space(core,atoms,unit,prot,z,types,amb):
    # Distances in the canonical FP32 frame. One more point for density.
    k=len(atoms)
    lengths=length5(types)
    axis=unit/norm(unit).clip(1.e-8)[:,None]
    sites=core[atoms]
    for j in np.flatnonzero(amb):
        def score(sign):
            q=sites[j]+sign*1.45*axis[j]
            return min(norm(np.delete(core,atoms[j],axis=0)-q).min(),norm(prot-q).min(initial=1.e4))
        if score(-1)>score(1):axis[j]*=-1
    offsets=np.concatenate([np.broadcast_to(np.array([1.35,1.51,1.74,1.45],np.float32),(k,4)),lengths],1)
    q=sites[:,None]+offsets[:,:,None]*axis[:,None]
    internal=norm(q[:,:3,None]-core)
    internal[np.arange(k),:,atoms]=100.
    v=np.zeros((k,18),np.float32)
    v[:,:3]=1.
    v[:,3:6]=internal.min(2).clip(max=8)/8
    v[:,11:16]=1.
    mind=np.full((k,5),np.float32(1.e4))
    if len(prot):
        assert len(z)==len(prot) and min(z)>1
        radii=np.array([BONDI.get(int(i),1.70) for i in z],np.float32)
        dist=norm(q[:,:,None]-prot)
        v[:,:3]=dist[:,:3].min(2).clip(max=8)/8
        marg=dist[:,4:]-.75*(NEW_R[:,None]+radii)
        v[:,6:11]=np.log1p(np.square(marg.clip(max=0)).sum(2))
        v[:,11:16]=marg.min(2).clip(-2,4)/4
        v[:,16:]=np.log1p(np.stack([(dist[:,3]<=r).sum(1) for r in [3.5,5.5]],1).astype(np.float32))/4
        mind=dist[:,4:].min(2)
    require(np.isfinite(v).all(),'nonfinite probes')
    return v,mind
def probes(o,r):
    p=o.pocket_pos.numpy()
    ca=o.graph.node_entity[:len(p)].cpu().numpy()==5
    z=o.graph.x[:len(p),0].cpu().numpy()
    require((z[ca]==6).all(),'C-alpha type')
    c=o.core_pos.numpy()
    atoms=np.asarray(r['atom'],int)
    unit=(o.tip.numpy()-c[atoms])/1.45
    amb=np.array([bool(a and len(nb)==3 and bridge_normal(c,i,nb)[1]) for a,nb,i in zip(r['active'],r['neighbors'],atoms)])
    v,mind=space(c,atoms,unit,p,z,r['types'],amb)
    v[~np.asarray(r['active'],bool)]=0
    return torch.from_numpy(v),mind
class DecoV2(arm.DecorationDecoder):
    def __init__(self):
        super().__init__(128)
        self.probe=nn.Sequential(nn.Linear(18,256),nn.SiLU(),nn.Linear(256,128))
    def forward(self,rows):
        signal=self.probe(torch.cat([r['probe'] for r in rows]).to(self.scale.device))
        return super().forward([dict(r,site=r['site'].to(signal.device)+v) for r,v in zip(rows,signal.split([len(r['site']) for r in rows]))])
def frozen(dev):
    enc=gpu4.encoder(dev)
    base=arm.DecorationDecoder(128)
    doc=torch.load(ARMPT,weights_only=False,map_location='cpu')
    require(doc['arm']=='A' and doc['step']==20000 and doc['encoder']==PINS[CKPT],'ArmA provenance')
    base.load_state_dict(doc['decoder'])
    base.to(dev).eval().requires_grad_(False)
    audit(enc,base)
    return enc,base
def audit(enc,base):
    hashes=dict(SigmaDock=gpu4.finger(enc),Deco_ArmA=gpu4.finger(base))
    require(all(v==read(S/'FROZEN_AFTER.json')['before'][k] for k,v in hashes.items()),'frozen model changed')
    return hashes
class Store:
    def __init__(self):
        self.rows=read(BIG/'sets.json')
        for s,x in self.rows.items():require(digest(x)==read('SPLIT_AUDIT.json')['digests'][s],'split changed')
        self.db=reader.connect(B,'cd_deco_clean')
        self.pockets=arm.Pockets()
    def get(self,s,i):
        x=self.rows[s][i]
        r=pickle.loads(zlib.decompress(self.db.execute('select payload from examples where uid=?',(x['uid'],)).fetchone()[0]))
        require(r['id']==int(x['id']) and r['split']==x['original'] and r['pocket_sha256']==x['pocket'] and r['inchi14']==x['inchi14'],'payload cross-check')
        return r
def observe(r,pockets,rng=None,**kw):
    # Original p=.5 rigid noise followed by independent A3-like p=.6 perturbation.
    if rng is None:return arm.observe(r,pockets,**kw)
    drop=rng.random()<.05
    xyz=r['xyz'].astype(float)
    tm=.01
    for prob,hi in [(.5,.05),(.6,.06)]:
        if rng.random()>=prob:continue
        tm=rng.uniform(.005,hi)
        m=xyz.mean(0)
        xyz=(xyz-m)@Rotation.from_rotvec(rng.normal(size=3)*tm).as_matrix()+m+rng.normal(size=3)*3*tm
        if hi==.06:xyz+=rng.normal(size=xyz.shape)*.04
    tips=np.zeros_like(r['tips'])
    for i in np.unique(r['atom'][r['active']]):
        keys=np.flatnonzero((r['atom']==i)&r['active'])
        tips[keys]=directions_v2(xyz,i,r['neighbors'][keys[0]],len(keys))
    o=arm.observe(dict(r,xyz=xyz,tips=tips),pockets,drop=drop)
    o.time=torch.tensor(tm,dtype=torch.float32)
    return o
def make(enc,obs,rows):
    with torch.no_grad():feats=arm.encode(enc,obs)
    for f,o,r in zip(feats,obs,rows):
        v,m=probes(o,r)
        f.update(probe=v,y=torch.as_tensor(r['target_dec'],dtype=torch.long),mind=m)
    return feats
def loss(net,rows):
    logits=net(rows)
    y=torch.cat([r['y'] for r in rows]).to(logits.device)
    mask=torch.cat([r['probe'][:,6:11] for r in rows]).to(logits.device)>0
    real=torch.cat([torch.full_like(r['active'],len(r['ppos'])>0) for r in rows]).to(logits.device)
    h=(y==0)&real
    ce=nn.functional.cross_entropy(logits,y,weight=logits.new_tensor(W))
    penalty=(logits.softmax(-1)[:,1:]*mask).sum(1)
    val=ce+.5*(penalty*h).sum()/h.sum().clamp_min(1)
    if not torch.isfinite(val):raise FloatingPointError('loss')
    return val
