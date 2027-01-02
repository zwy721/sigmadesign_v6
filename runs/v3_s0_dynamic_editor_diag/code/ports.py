from replay import *
from plan import slot
from scipy.spatial.distance import cdist
from collections import defaultdict
G=read('PREREGISTERED_GATES.json')['stage2_add']['true_subpocket_definition']
grid=np.arange(1.5,8.01,.25)
n=np.arange(64)
zc=1-(2*n+1)/64
rho=np.sqrt(1-zc*zc)
phi=n*np.pi*(3-np.sqrt(5))
rays=np.stack([rho*np.cos(phi),rho*np.sin(phi),zc],axis=1)
def enclosure(delta):
    # Minimum squared distance to a finite segment (analytic, inclusive).
    dot=delta@rays.T
    t=np.clip(dot,0,8.)
    d2=np.sum(delta*delta,axis=1)[:,None]-2*t*dot+t*t
    return float((d2<=4.).any(0).mean())
def extent(y,radius):
    b=np.flatnonzero(y<radius)
    return float(grid[b[0]]-.25) if b.size else 8.
def classify(d,pt,r):
    if d<3.5 or not pt[0]['free']:return 'Blocked'
    if d<G['min_d_clear_eff_A']:return 'Marginal-3.5to4.0'
    if (r['free'] and r['probe_within_pocket_guard'] and r['unocc_prot_atoms_5A']>=G['min_unocc_prot_atoms_5A']
       and r['enclosure_8A']>=G['min_enclosure_8A']):return 'True-Subpocket'
    return 'Solvent-Exposed'
def scan(e,r):
    v,d,doc=pose(e.z,r)
    pk=e.src.pocket(r.pocket)
    s=e.sample(r.pocket,r.bag,pk,TMP/'ports_sample')
    edges=sm.to_edges(s,v['output'])
    used={(i,u) for i,a,j,b,u,w in edges}|{(j,w) for i,a,j,b,u,w in edges}
    count=Counter(j for edge in v['output'] for j in s.atoms[edge].tolist())
    bare,full=[Chem.Mol((d/name).read_bytes()) for name in ['bare.rdmol','DI.rdmol']]
    bare.UpdatePropertyCache(strict=True)
    acts=read(d/'DI_actions.json')
    decorated={a['anchor'] for a in acts if a['chosen']}
    check(decorated=={full.GetAtomWithIdx(j).GetNeighbors()[0].GetIdx() for j in range(bare.GetNumAtoms(),full.GetNumAtoms())},'anchor')
    f=pk['frame']
    X=(full.GetConformer().GetPositions()-f['origin'].numpy())@f['axes'].numpy()
    X[:len(s.f)]=v['core_A'].numpy()
    P=s.pk.xyz.numpy()
    unocc=cdist(P,X).min(1)>4.5
    ca=pk['graph']['node_entity'].numpy()==5
    polar=np.isin(s.prot_z.numpy(),[7,8,16])
    H={a.GetIdx() for a in bare.GetAtoms() if a.GetAtomicNum()>1 and a.GetTotalNumHs()>=1}
    seen=defaultdict(list)
    ports=[]
    off=0
    for i,c in enumerate(r.bag):
        for u,a in enumerate(e.sol.atoms[c]):
            j=off+a
            check(int(s.l.site_atom[s.l.candidate_site[s.l.candidate_offsets[i]+u]])==j,'port mapping')
            if (i,u) in used or count[j]>=e.sol.cap[c][a] or j not in H:continue
            unit=e.src.vec[c][u].astype(float)@v['R'][i].numpy().T
            unit/=np.linalg.norm(unit)
            check(np.isfinite(unit).all(),'unit')
            if any(w@unit>.95 for w in seen[j]):continue
            seen[j].append(unit)
            out=dict(frag_idx=i,core_id=c,port_idx=u,host_atom=j,host_local=a,decorated_in_final=int(j in decorated),
                ux=unit[0],uy=unit[1],uz=unit[2],x=X[j,0],y=X[j,1],z=X[j,2])
            scan=X[j]+grid[:,None]*unit
            skip={j}|{a.GetIdx() for a in full.GetAtomWithIdx(j).GetNeighbors()}
            lig=X[[m for m in range(len(X)) if m not in skip]]
            dp=cdist(scan,P)
            dl=cdist(scan,lig).min(1) if len(lig) else np.full(len(grid),np.inf)
            probes=[]
            for dist in G['probe_distances_A']:
                k=int((dist-grid[0])*4)
                pt=scan[k]
                y=dp[k]
                guard=(np.linalg.norm(pt-s.center.numpy())<=s.radius+1 and np.linalg.norm(pt-s.p.numpy(),axis=1).min()<=5.)
                probes.append(dict(probe_d=dist,probe_min_prot_dist=y.min(),probe_min_lig_dist=dl[k],
                      probe_within_pocket_guard=int(guard),unocc_prot_atoms_5A=int((unocc&(y<=5)).sum()),
                      unocc_prot_atoms_6A=int((unocc&(y<=6)).sum()),unocc_polar_5A=int((polar&unocc&(y<=5)).sum()),
                      unocc_CA_75A=int((ca&unocc&(y<=7.5)).sum()),enclosure_8A=enclosure(P-pt)))
            for rad in [2.,2.2,2.5]:
                prot,ligd=extent(dp.min(1),rad),extent(dl,rad)
                eff=min(prot,ligd)
                for pt in probes:pt['free']=int(min(pt['probe_min_lig_dist'],pt['probe_min_prot_dist'])>=rad)
                best=max(probes,key=lambda x:(x['free'],x['unocc_prot_atoms_5A']))
                tag='' if rad==2.2 else '_R'+str(rad)
                values=dict(d_clear_prot=prot,d_clear_lig=ligd,d_clear_eff=eff,label=classify(eff,probes,best),**best)
                out.update({k+tag:x for k,x in values.items()})
                if not tag:
                    for p in probes:out.update({k+'_d'+str(p['probe_d']):x for k,x in p.items()})
            ports.append(out)
        off+=len(e.src.q[c])
    check(off==len(s.f) and set(seen)<=H,'H')
    return dict(ports=ports,rdkit_open_H_sites=len(H),template_open_ports=len(ports),covered_H_sites=len(seen),
        uncovered_H_sites=len(H-set(seen)),has_uncovered_H_site=int(bool(H-set(seen))),uncovered_atoms=sorted(H-set(seen)),
        protein_atoms=len(P),occupied_atoms=int((~unocc).sum()),terminal=r.a['terminal'])
if __name__=='__main__':
    check(read('GATE0.json')['passed'],'gate')
    rows=[r for r in data() if int(r.a['success'])]
    check(len(rows)==198,'internal')
    e=engine(rows)
    for j,r in enumerate(rows):
        p=TMP/'ports'/(r.key+'.json')
        if not p.exists():sm.record(p,scan(e,r))
        check(read(p)['terminal']==r.a['terminal'],'resume')
        if j%30==0:status('PORTS',n=j+1)
    status('PORTS_DONE',n=len(rows))
