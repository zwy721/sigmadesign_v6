"""Separate ideal inputs from N/CA/C-only fits. Never serialize an old ligand graph."""
import safety as safe
from safety import *
import numpy as np, torch, math
from types import SimpleNamespace as NS
from torch_geometric.data import Data
from scipy.spatial import cKDTree
from samples import AA,CAP,records,name,group,res,coord,residue_map,letters
from sigmadock.chem.processing import get_global_interaction_graph,get_atom_features,get_bond_features
from rdkit import Chem
from force6 import radii
from functools import lru_cache
from collections import Counter

VAL='pep_val_select'
TYPES=list(AA)[:20]
def aa(a):return TYPES.index(a) if a in TYPES else 20
def ideal(gly):
    # Engh & Huber (1991), CA at origin, C on x, N in +y, L signed volume positive.
    n,c,angle=(1.451,1.516,112.5) if gly else (1.458,1.525,111.2)
    t=math.radians(angle)
    p=[[n*math.cos(t),n*math.sin(t),0],[0,0,0],[c,0,0]]
    if not gly:
        u=math.cos(math.radians(110.1))
        v=(math.cos(math.radians(110.5))-math.cos(t)*u)/math.sin(t)
        p.append([1.530*u,1.530*v,-1.530*math.sqrt(1-u*u-v*v)])
    return torch.tensor(p,dtype=torch.float64)
L=ideal(False)
G=ideal(True)
def template(code):
    if code=='GLY':return G
    if code.startswith('D-'):
        d=L.clone();d[3,2].neg_();return d
    return L

def fit(seq,xyz):
    a=torch.stack([template(k)[:3] for k in seq])
    x=a-a.mean(1,keepdim=True)
    y=xyz-xyz.mean(1,keepdim=True)
    u,_,vh=torch.linalg.svd(x.transpose(1,2)@y)
    u[:,:,2]*=torch.linalg.det(u@vh).sign()[:,None]
    q=u@vh
    t=xyz.mean(1)-(a.mean(1)[:,None]@q).squeeze(1)
    err=float((t-xyz[:,1]).square().sum(1).mean().sqrt())
    centers=torch.stack([template(k).mean(0) for k in seq])
    T=t+(centers[:,None]@q).squeeze(1)
    check(torch.all(torch.linalg.det(q)>.999999) and math.isfinite(err),'proper Kabsch')
    return NS(T=T.float(),R=q.transpose(1,2).float(),ca=xyz[:,1].clone(),err=err)

@lru_cache(2)
def chem(gly):
    m=Chem.MolFromSequence('G'+('G' if gly else 'A')+'G')
    idx={a.GetPDBResidueInfo().GetName().strip():a.GetIdx() for a in m.GetAtoms() if a.GetPDBResidueInfo().GetResidueNumber()==2}
    atoms=['N','CA','C']+([] if gly else ['CB'])
    return [get_atom_features(m.GetAtomWithIdx(idx[n])) for n in atoms],get_bond_features(m.GetBondBetweenAtoms(idx['CA'],idx['C'])),get_bond_features(m.GetBondBetweenAtoms(idx['C'],idx['C']+2+int(not gly)))

def assemble(k,old,ps,seq,links):
    g=old.graph;p=old.P
    check(len(ps)==p and old.aa==len(seq) and k==old.key,'identity '+k)
    mask=(g.edge_index<p).all(0)
    prot=dict(x=g.x[:p].clone(),pos=g.ref_pos[:p].clone(),edge_index=g.edge_index[:,mask],
        edge_attr=g.edge_attr[mask],edge_entity=g.edge_entity[mask],node_entity=g.node_entity[:p].clone(),
        residue_types=g.residue_types[:p].clone(),mask=g.mask[:p].clone(),**g.protein_embeddings)
    # Residue indices within a complex. PyG offsets atom indices by num_nodes.
    pr=residue_map(ps)
    rec=[[v[t] for t in ('N','CA','C')] for v in pr.values() if {'N','CA','C'}<=v.keys()]
    check(len(rec)>0,'no complete receptor '+k)
    n=len(seq);starts=[];fids=[];xs=[];edges=[];coords=[];roles=[]
    peptide=[(i,i+1) for i in range(n-1)]
    cyc=any(t=='head_tail' for t,i,j in links)
    if cyc:peptide.append((n-1,0))
    for i,a in enumerate(seq):
        b=len(xs);starts.append(b)
        q=template(a);x,attr,amide=chem(len(q)==3)
        xs.extend(x);coords.append(q);roles.extend(range(len(q)));fids.extend([i]*len(q))
        edges.extend((b+1,b+j,0,attr) for j in range(len(q)) if j!=1)
    count=len(xs)
    edges.extend((starts[i]+2,starts[j],0,amide) for i,j in peptide)
    bond=[(a,b) for a,b,_,_ in edges]+[(j+2,count+i) for i,j in enumerate(starts)]
    adjacency=np.eye(n+count,dtype=np.int16)
    for a,b in bond:adjacency[a,b]=adjacency[b,a]=1
    edges.extend((count+i,j,1,[0]*4) for j,i in enumerate(fids))
    edges.extend((count+i,count+j,2,[0]*4) for i in range(n) for j in range(i))
    ei,ej,et,ea=zip(*edges)
    e=torch.tensor([ei,ej])
    ids=torch.tensor(fids+list(range(n)))
    pos=torch.cat(coords+[torch.stack([c.mean(0) for c in coords])]).float()
    lig=dict(x=torch.cat([torch.tensor(np.asarray(xs)).float(),torch.zeros(n,g.x.shape[1])]),
        pos=pos,edge_index=torch.cat([e,e.flip(0)],1),edge_attr=torch.tensor(np.asarray(ea),dtype=g.edge_attr.dtype).repeat(2,1),
        edge_entity=torch.tensor(et).repeat(2),mask=torch.ones(len(pos),dtype=torch.bool),
        node_entity=torch.tensor([0]*count+[3]*n),frag_counter=ids,frag_idx_map=ids,frag_atom_idx=torch.arange(len(pos)))
    graph=Data(**get_global_interaction_graph(prot,lig))
    graph.pocket_com=torch.zeros(1,3)
    graph.p6_nf=torch.tensor([n])
    graph.p6_nr=torch.tensor([len(rec)])
    graph.p6_aa=torch.tensor([aa(res(l)) for l in ps]+[aa(seq[i].removeprefix('D-')) for i in ids])
    graph.p6_role=torch.tensor([-1]*p+roles+[-1]*n)
    graph.p6_bb_index=(p+torch.tensor(starts)[:,None]+torch.arange(3)).T.contiguous()
    graph.p6_rec_index=torch.tensor(rec).T.contiguous()
    # Sparse chain and closure labels in residue order, padded only at run time.
    topo=torch.zeros(n,n,5)
    for i,j in peptide:
        topo[i,j,0]=topo[j,i,0]=1
    for i in range(n if cyc else n-2):
        j=(i+2)%n
        topo[i,j,1]=topo[j,i,1]=1
    for kind,i,j in links:
        a=2+['head_tail','disulfide','sidechain_lactam'].index(kind)
        topo[i,j,a]=topo[j,i,a]=1
    graph.p6_topo=topo.reshape(-1,5)
    x=NS(graph=graph,seq=seq,aa=n,key=k,P=p,N=count,axes=old.axes.clone(),origin=old.origin.clone(),
        links=links,peptide=peptide,geom=(torch.tensor(starts),torch.tensor(peptide),cyc),
        rl=radii([int(a[0]) for a in xs]+[8]*n),rp=old.rp.clone(),hop=torch.from_numpy((adjacency@adjacency)==0).triu(1))
    verify_input(x)
    return x

def verify_input(x):
    g=x.graph
    q=torch.cat([template(a) for a in x.seq]).float()
    check(torch.equal(g.ref_pos[x.P:x.P+x.N],q) and len(q)==x.N and (g.x[x.P:x.P+x.N,0]>1).all()
          and not (g.node_entity==2).any() and (g.node_entity[x.P+x.N:]==3).all()
          and (g.node_entity[x.P:x.P+x.N]==0).all() and g.mask[x.P:].all(),'template/dummy '+x.key)
    check(set(vars(x))=={'graph','seq','aa','key','P','N','axes','origin','links','peptide','geom','rl','rp','hop'},'unexpected label')
    check(not any(k in g for k in ['T0','R0','xyz','target']),'label contamination')

def save(p,obj):
    tmp=p.with_suffix('.part')
    torch.save(obj,tmp);tmp.replace(p)

def source(k,path,pr,li,graph,h,blind=False):
    fixed(graph,h)
    old=torch.load(graph,map_location='cpu',weights_only=False)
    atoms=records(path.read_text())
    prot=[v for v in atoms if v[21] in pr and res(v) in AA]
    ls=[v for v in atoms if v[21]==li and res(v) in AA.keys()|CAP]
    # Only the offline split builder sees the P5 pocket mask and 2D connectivity.
    local=old.graph.ref_pos[:old.P].double()
    world=(local@old.axes.T+old.origin).numpy()
    dist,idx=cKDTree(coord(prot)).query(world)
    check(dist.max()<1e-4 and len(set(idx))==old.P,'pocket '+k)
    ps=[prot[i] for i in idx]
    g=residue_map(ls);keys=letters(g);seq=[v[:3] for v in keys]
    links=[]
    for a,b in old.ix['seam']:
        pair={name(ls[a]),name(ls[b])}
        i,j=[keys.index(group(ls[u])) for u in (a,b)]
        if pair=={'N','C'}:
            check({i,j}=={0,len(keys)-1},'head-tail');kind='head_tail';i,j=len(keys)-1,0
        elif pair=={'SG'}:kind='disulfide'
        else:
            check(pair in ({'NZ','CG'},{'NZ','CD'}),'crosslink')
            kind='sidechain_lactam'
        links.append((kind,i,j))
    check(blind or not links,'cycle in training')
    x=assemble(k,old,ps,seq,links)
    if blind:return x
    bb=torch.tensor(coord([ls[g[v][a]] for v in keys for a in ('N','CA','C')])).view(-1,3,3)
    target=fit(seq,(bb-x.origin)@x.axes)
    return x,target

def prepare(k):
    r=meta[k]
    pr,li=roster6[k] if r['origin']=='pepbench' else ('R','L')
    path=D/r['origin']/'pdbs'/(k+'.pdb')
    fixed(path,r['source'])
    x,y=source(k,path,pr,li,PW/r['path'],r['sha256'])
    f=W/'inputs'/(k+'.pt');t=W/'targets'/f.name
    save(f,x);save(t,y)
    return k,dict(aa=x.aa,path=str(f.relative_to(W)),sha256=sha(f),target=sha(t),err=y.err,
        nodes=len(x.graph.x),edges=x.graph.edge_index.size(1),sequence=x.seq,peptide=x.peptide,links=x.links)

def assets():
    fixed(CKPT,SIGMA_SHA);fixed(P5/'SPLIT_AUDIT.json',P5SHA)
    a=read(P5/'SPLIT_AUDIT.json')
    check(a['passed'] and not a['official_access'] and not a['train_cyclic'] and
          not any(any(v.values()) for v in a['intersections'].values()),'P5 audit')
    for name,h in [('stream',a['sampling']['digest']),('graphs',a['graph_digest']),('sets',a['set_digest']),('blind/records',a['blind_digest'])]:
        fixed(PW/(name+'.json'),h)
    check(a['sampling']['digest']=='87dda6439d5713240628ec3440a2e2b4d7fe52128c7ab7dcab0b1fd916d619b0','stream')
    sets=read(PW/'sets.json')
    ids=set(sets['train']);val=set(sets[VAL]);blind=set().union(*map(set,a['panels'].values()))
    check(len(ids)==28211 and len(val)==24 and len(blind)==103 and not (ids&val or (ids|val)&blind),'disjoint sets')
    check([len(a['panels'][g]) for g in ('LNR_test','pep_val_heldout','LNR_NCAA','CPSea_short','CPSea_zeroshot')]==[48,17,3,19,20],'blind sizes')
    plan=read(PW/'stream.json')
    check(len(plan)==16000 and all(len(b)==8 and set(b)<=ids for b in plan),'plan')
    global meta,roster6
    meta=read(PW/'graphs.json')
    check(set(meta)==ids|val and all(v['path']=='pep_cache_4_12/'+k+'.pt' and not v['rings'] for k,v in meta.items()),'P5 mapping')
    roster6={k:(r,l) for f in ('train','valid') for k,r,l,_ in map(str.split,(D/'pepbench'/(f+'.txt')).read_text().splitlines())}
    for folder in ['targets','inputs','igso','arm1','arm2','arm3']:(W/folder).mkdir(exist_ok=True)
    hs=['9401ba48578cb9e9e42c1a123658d605c0988558a2de2acc455e94706e6c5730','b0374d13a27810148f8074aac5a23f85ed98c5830be78eea00175f358c6a6dca','ae6509b2d8e221eb6021572a206c3fbdc1b07fc765940bc8978ea447c3ed5dfe']
    for p,h in zip(sorted((PW/'igso').glob('*/*.pt')),hs,strict=True):
        fixed(p,h);out=W/'igso'/p.parent.name/p.name;out.parent.mkdir(exist_ok=True)
        shutil.copyfile(p,out);fixed(out,h)
    return a,sets

def audit():
    safe.PHASE='audit'
    hook=test_boundary()
    a,sets=assets()
    import multiprocessing as mp
    result={}
    with mp.get_context('fork').Pool(16) as pool:
        for k,v in pool.imap(prepare,meta,chunksize=16):
            result[k]=v
            if len(result)%2000==0:status('BUILD',count=len(result))
    write(W/'graphs.json',result)
    ids=sets['train']
    for label,field in [('atoms','nodes'),('edges','edges')]:
        a['stress'][label]=sorted(ids,key=lambda k:(result[k][field],k),reverse=True)[:8]
    errs=[v['err'] for v in result.values()]
    check(not torch.cuda.is_initialized() and len(result)==28235,'CPU scope')
    a.update(p5_audit=P5SHA,checkpoint=SIGMA_SHA,p5_graph_digest=a['graph_digest'],graph_digest=sha(W/'graphs.json'),
        build_sha=sha(R/'code/data6.py'),hook_denials=hook,workers=16,template_delta=0.,dummy=0,
        fit_A=dict(n=len(errs),median=float(np.median(errs)),maximum=max(errs),above_005=sum(v>=.05 for v in errs)),
        templates=dict(non_gly=L.tolist(),gly=G.tolist()))
    write('SPLIT_AUDIT.json',a)
    status('CPU_PASS',fit=a['fit_A'])
if __name__=='__main__':guard(audit)
