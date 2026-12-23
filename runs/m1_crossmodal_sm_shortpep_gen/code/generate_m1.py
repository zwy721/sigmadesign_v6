"""Frozen M1 benchmark. Pocket plus length is the entire conditioning input for generation."""
import safety as safe
from safety import *
from pep_data import *
from model_m1 import finite,EOS
from objectives import seed_everything
from force6 import soft,field
from geometry import length,signed,omega
from scipy.spatial.distance import cdist
from train import trajectory

def draw(logits,temp,rng,support=None):
    finite(logits)
    p=(logits/temp).softmax(-1).cpu().numpy().astype(float)
    if support is not None:p[~support]=0
    check(p.sum()>0,'empty AA distribution')
    p/=p.sum()
    o=np.argsort(-p,kind='stable')
    keep=o[:1+int((p[o].cumsum()<.9).sum())]
    z=p[keep]/p[keep].sum()
    return int(rng.choice(keep,p=z))

@torch.no_grad()
def propose(net,g,seed,L=None):
    seed_everything(seed)
    rng=np.random.default_rng(seed)
    _,_,h=net.production([protein(g)])
    y=[]
    for i in range(L or 9):
        r=net.pep_bag_head(h,[y],[L or 0])[0,-1]
        support=np.arange(23)<20
        if L is None and i>=4:support[EOS]=True
        k=draw(r,.85,rng,support)
        if k==EOS:break
        y.append(k)
    return ''.join(ALPHA[j] for j in y)

@torch.no_grad()
def diffuse(net,z,seed,grid,start=0,both=True):
    # Reverse the shared prefix once. A3 reuses the step-8 state and noise stream.
    seed_everything(seed)
    dev=next(net.parameters()).device
    d=net.denoiser
    b=Batch.from_data_list([z.graph.clone()]).to(dev)
    x0,T0,R0,n=d._get_initial_states(b)
    times=torch.tensor(grid['time'],device=dev,dtype=torch.float32)
    if start==0:T,rot=d.diffuser.sample_ref(len(T0),dev)
    else:
        check(start==6,'rewind point')
        a=d._sample_diffusion(T0,R0,times[start].expand(len(T0)))
        T,rot=a['T_t'],a['R_t']
    def coords(T,r):return d._apply_transformations(x0,b,T0,R0,r,T)
    def steps(T,r,lo,hi,repel):
        for k in range(lo,hi):
            t,after=times[k],times[k+1]
            pos=coords(T,r)
            d._update_batch(b,x0,pos)
            f,idx=d._compute_forces(b,t.expand(len(n)))
            if repel:
                m=pos[z.P:z.P+z.N]*SCALE
                frag=b.frag_idx_map[z.P:z.P+z.N]
                u,_=field(m,pos[:z.P]*SCALE,z.rl.to(dev),z.rp.to(dev),T[frag]*SCALE,ALPHA_M,CAP_M,.90)
                force=torch.zeros_like(pos)
                force[z.P:z.P+z.N]=u
                f=f+force[idx]
            args=d._compute_fragment_dynamics(batch=b,R_t=r,R0=R0,T_t=T,lig_forces=f,forces_idxs=idx)
            delta=d._predict_fragment_updates(*args)
            scores=d._compute_scores({'T_t':T,'R_t':r},delta,t.expand(len(T)))
            finite(*scores.values())
            T,r=d.diffuser.reverse(T,r,scores['pred_T_score'],scores['pred_R_score'],t,t-after,
                                   noise_scale=t.new_tensor(grid['noise'][k]))
            finite(T,r)
        return T,r
    def result(T,r):
        q=coords(T,r)*SCALE
        finite(q)
        return q.cpu()
    if not both:return {'NN':result(*steps(T,rot,start,17,False))}
    T,rot=steps(T,rot,start,8,False)
    state=torch.cuda.get_rng_state(dev)
    cpu=torch.get_rng_state()
    nn=result(*steps(T.clone(),rot.clone(),8,17,False))
    torch.cuda.set_rng_state(state,dev);torch.set_rng_state(cpu)
    rep=result(*steps(T,rot,8,17,True))
    return dict(NN=nn,A3=rep)

ALPHA_M=read(S/'CONFIG.json')['alpha']['M']
CAP_M=read(S/'CONFIG.json')['cap']

def angle_rows(z,xyz):
    res=[]
    for j in range(1,z.aa-1):
        prev,r,nxt=z.index[j-1:j+2]
        phi,psi,pre=omega(xyz,[[prev['C'],r['N'],r['CA'],r['C']],
            [r['N'],r['CA'],r['C'],nxt['N']],[prev['CA'],prev['C'],r['N'],r['CA']]])
        a=z.seq[j]
        kind=('glycine' if a=='G' else ('cis-proline' if abs(pre)<90 else 'trans-proline') if a=='P'
               else 'pre-proline' if z.seq[j+1]=='P' else 'isoleucine or valine' if a in 'IV' else 'general')
        res.append([kind,float(phi),float(psi)])
    return res

def ideal(g,seq):
    # Same ETKDG/MMFF alanine backbone and L frames for both arms and for scoring cut lengths.
    return bplus(g,seq,template('A'*len(seq)))

def raw(z,coord,reference=None):
    if reference is None:reference=z
    p=z.P
    a=coord[p:p+z.N]
    y=a.double().numpy()
    check(z.seq==reference.seq and z.index==reference.index,'length reference')
    mol=put(z.mol,y)
    ct=soft(a,coord[:p],z.rl,z.rp)
    ct['soft']=int(ct['pairs75']>0)
    d=cdist(y,y)
    hard_intra=int(np.any(d[z.hop.numpy()]<1.60))
    hard_prot=int(ct['min_protein_A']<1.50)
    omega0=omega(y,z.ix['omega'])
    cut=float(np.max(abs(length(y,z.ix['all_cuts'])-length(reference.xyz,z.ix['all_cuts']))))
    v=signed(y,z.ix['ca']);v0=signed(reference.xyz,z.ix['ca'])
    flips=int((v*v0<=0).sum())
    valid=int(Chem.MolFromSmiles(Chem.MolToSmiles(mol)) is not None)
    connected=int(len(Chem.GetMolFrags(mol))==1)
    center=float(np.linalg.norm((a.mean(0)-coord[:p].mean(0)).numpy()))
    success=int(valid and connected and cut<.20 and not hard_prot and not hard_intra and not flips and center<4.)
    return dict(ct,seq=z.seq,valid=valid,connected=connected,cut=cut,assembled=int(cut<.20),
            omega=float(abs((omega0+90)%180-90).mean()),flips=flips,centers=len(v),hard_intra=hard_intra,
            hard_prot=hard_prot,center=center,inside=int(center<4),rama_angles=angle_rows(z,y),success=success)

def contacts(xyz,p,groups):
    j=(cdist(xyz,p).min(axis=0)<4.5)
    return {groups[i] for i in np.flatnonzero(j)}

@torch.no_grad()
def screen(net,z,q):
    import copy
    x=copy.copy(z)
    x.graph=x.graph.clone()
    x.graph.ref_pos=q
    c,a=net.editing([x])
    finite(c,a)
    return c.softmax(1)[:,1].cpu().numpy(),a

def world(z,q,frame):
    xyz=q[z.P:z.P+z.N].double()@frame['axes'].T.double()+frame['origin'].double()
    return put(z.mol,xyz.numpy())

@torch.no_grad()
def generate(net,g,L,seed,grid,threshold):
    check(4<=L<=6 and safe.PHASE=='blind' and LOCK.exists(),'benchmark scope')
    seq=propose(net,g,seed,L)
    z=ideal(g,seq)
    # P-I. An alternate residue may be proposed only at the single highest-risk site.
    for mode,q in diffuse(net,z,seed,grid).items():
        r=raw(z,q)
        risk,score=screen(net,z,q)
        i=int(risk.argmax())
        aa=ALPHA[int(score[i].argmax())]
        trial=bool(risk[i]>threshold and score[i,ALPHA.index(aa)]>score[i,ALPHA.index(seq[i])])
        accepted=False
        final=z
        if trial:
            variant=seq[:i]+aa+seq[i+1:]
            changed=bplus(g,variant,scaffold(z,q[z.P:z.P+z.N].numpy()),{i})
            alt=diffuse(net,changed,seed+700003,grid,start=6,both=mode=='A3')[mode]
            a=raw(changed,alt,ideal(g,variant))
            risk2,_=screen(net,changed,alt)
            accepted=bool(a['connected'] and a['valid'] and a['success']>=r['success'] and
                all(a[k]<=r[k] for k in ('flips','hard_prot','hard_intra','pairs75','E85')) and
                a['assembled']>=r['assembled'] and a['inside']>=r['inside'] and risk2.max()<=risk.max()
                and (a['pairs75']<r['pairs75'] or a['E85']<r['E85'] or risk2.max()<risk.max()))
            if accepted:r,final,q=a,changed,alt
        yield 'I',mode,dict(r,proposal=seq,attempted=trial,accepted=accepted,max_risk=float(risk.max())),final,q
    # P-II. No native sequence, side chain coordinates or contacts enter this branch.
    stub=ideal(g,'A'*L)
    q=diffuse(net,stub,seed,grid,both=False)['NN']
    _,logits=screen(net,stub,q)
    rng=np.random.default_rng(seed+200003)
    aa=[]
    for j,row in enumerate(logits):
        support=np.ones(20,dtype=bool)
        if j==L-1 and len(set(aa))==1:support[aa[0]]=False
        aa.append(draw(row,.7,rng,support))
    seq=''.join(ALPHA[k] for k in aa)
    design=bplus(g,seq,scaffold(stub,q[stub.P:stub.P+stub.N].numpy()))
    ref=ideal(g,seq)
    for mode,q in diffuse(net,design,seed+700003,grid,start=6).items():
        yield 'II',mode,raw(design,q,ref),design,q
