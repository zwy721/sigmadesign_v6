"""Frozen M2 benchmark. Pocket plus length is the entire conditioning input for generation."""
import safety as safe
from safety import *
from pep_data import *
from model_m2 import finite,EOS,autoreg
from rdkit.Chem import rdMolTransforms as torsion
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
def diffuse(net,z,seed,grid,start=0,both=True,reference=None):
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
    if both:
        ref=z if reference is None else reference
        cuts=torch.as_tensor(z.ix['all_cuts'],device=dev)
        check(z.index==ref.index and z.seq==ref.seq,'independent bond target')
        target=torch.as_tensor(length(ref.xyz,z.ix['all_cuts']),device=dev,dtype=torch.float32)
        local=z.hop.to(dev)
        cutoff=.9*(z.rl[:,None]+z.rl[None]).to(dev)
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
                # Central equal and opposite intramolecular forces in Å.
                delta=m[:,None]-m[None]
                dist=delta.norm(dim=-1).clamp_min(1e-5)
                mag=((cutoff-dist).relu()*ALPHA_M).clamp_max(CAP_M)*local
                a,end_atom=cuts.T
                stretch=(dist[a,end_atom]-target-.15).relu()*(.5*ALPHA_M)
                extra=(mag+mag.T)[...,None]*delta/dist[...,None]
                elastic=stretch.clamp_max(CAP_M)[:,None]*delta[a,end_atom]/dist[a,end_atom,None]
                u=u+extra.sum(1)
                u.index_add_(0,a,-elastic)
                u.index_add_(0,end_atom,elastic)
                u=u*(2*CAP_M/u.norm(dim=-1,keepdim=True).clamp_min(1e-6)).clamp_max(1.)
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
    return dict(NN=nn,A3Pep=rep)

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

def place_rotamers(g,seq,bb):
    # Rotate the intact template before fragmentation. Exclude 1-2 and 1-3 pairs.
    m,index=graft(seq,bb,set(range(len(seq))))
    conf=m.GetConformer()
    hop=Chem.GetDistanceMatrix(m)
    rp=radii(g['x'][:,0]).numpy()
    rl=radii(torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()])).numpy()
    placed=[j for r in index for k,j in r.items() if k in ('CA','C','N','O','OXT')]
    choices=[]
    for code,r in zip(seq,index):
        side=[j for j in r.values() if j not in placed]
        if code not in 'GAP':
            nxt=next(r[k] for k in ('CG','CG1','OG','OG1','SG') if k in r)
            quartet=(r['N'],r['CA'],r['CB'],nxt)
            def overlap(angle):
                torsion.SetDihedralDeg(conf,*quartet,float(angle))
                xyz=conf.GetPositions()
                gap=.9*(rl[side,None]+rp)-cdist(xyz[side],g['pos'].numpy())
                internal=.9*(rl[side,None]+rl[placed])-cdist(xyz[side],xyz[placed])
                return float((np.maximum(gap,0)**2).sum()+(np.maximum(internal,0)**2*(hop[np.ix_(side,placed)]>=3)).sum())
            scores=[(overlap(a),a) for a in [-60,60,180]]
            chosen=min(scores)[1]
            torsion.SetDihedralDeg(conf,*quartet,float(chosen))
            choices.append(dict(penalties=scores,angle=chosen))
        placed.extend(side)
    pos=conf.GetPositions()
    xyz=[{key:pos[j] for key,j in r.items()} for r in index]
    return bplus(g,seq,xyz,set()),choices

@torch.no_grad()
def design(net,g,L,seed,grid,sequence=None):
    stub=ideal(g,'A'*L)
    q=diffuse(net,stub,seed,grid,both=False)['NN']
    stub.graph.ref_pos=q
    bb=scaffold(stub,q[stub.P:stub.P+stub.N].numpy())
    blind=bplus(g,'A'*L,bb)
    rng=np.random.default_rng(seed+200003)
    def choose(logits,prefix):
        support=np.ones(20,dtype=bool)
        if len(prefix)==L-1 and len(set(prefix))==1:support[prefix[0]]=False
        return draw(logits,.7,rng,support)
    aa,_=autoreg(net,blind,choose)
    seq=sequence or ''.join(ALPHA[i] for i in aa)
    z,chi=place_rotamers(g,seq,bb)
    ref=ideal(g,seq)
    return z,ref,chi,diffuse(net,z,seed+700003,grid,start=6,reference=ref)

def polish(net,g,z,ref,q,mode,seed,grid,threshold,enable):
    seq=z.seq
    r=raw(z,q,ref)
    risk,score=screen(net,z,q)
    i=int(risk.argmax())
    aa=ALPHA[int(score[i].argmax())]
    trial=bool(enable and risk[i]>threshold and score[i,ALPHA.index(aa)]>score[i,ALPHA.index(seq[i])])
    accepted=False
    if trial:
        variant=seq[:i]+aa+seq[i+1:]
        changed=bplus(g,variant,scaffold(z,q[z.P:z.P+z.N].numpy()),{i})
        target=ideal(g,variant)
        alt=diffuse(net,changed,seed+900003,grid,start=6,both=mode=='A3Pep',reference=target)[mode]
        a=raw(changed,alt,target)
        risk2,_=screen(net,changed,alt)
        accepted=bool(a['connected'] and a['valid'] and len(set(variant))>1 and
            all(a[k]<=r[k] for k in ('flips','hard_prot','hard_intra','pairs75','E85','cut','omega')) and
            risk2.max()<=risk.max() and (a['pairs75']<r['pairs75'] or a['E85']<r['E85'] or risk2.max()<risk.max()))
        if accepted:r,z,q,risk=a,changed,alt,risk2
    atom_hit=float((cdist(q[z.P:z.P+z.N].numpy(),q[:z.P].numpy()).min(1)<4.5).mean())
    valid=bool(r['valid'] and r['connected'] and r['assembled'] and not (r['flips'] or r['hard_intra'] or r['hard_prot']))
    r.update(proposal=seq,attempted=trial,accepted=accepted,max_risk=float(risk.max()),atom_hit=atom_hit,
             geom=int(valid),blind_pass=int(valid and atom_hit>=.5),old_center=r.pop('success'))
    return r,z,q

@torch.no_grad()
def generate(net,g,L,seed,grid,threshold):
    check(4<=L<=6 and safe.PHASE=='blind' and LOCK.exists(),'benchmark scope')
    z=ideal(g,propose(net,g,seed,L))
    for mode,q in diffuse(net,z,seed,grid).items():
        yield 'I',mode,*polish(net,g,z,z,q,mode,seed,grid,threshold,True)
    z,ref,chi,variants=design(net,g,L,seed,grid)
    for mode,q in variants.items():
        r,o,y=polish(net,g,z,ref,q,mode,seed,grid,threshold,mode=='A3Pep')
        yield 'II',mode,dict(r,chi1=chi),o,y
