"""CPU numerical audit of the locked terminals. No model is constructed."""
from inputs_s0 import *
setup()
from networks import Dev,sm,mech,torch,np,fp32
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
import evaluate_c as ev
from collections import defaultdict
import networkx as nx
import inspect

def external(r,m,owners):
    a=r.a
    if m is None:return {},[]
    w=a['world_sha256']
    d=(C if r.panel=='C2' else M33)/'.work/energy'/digest([r.pocket,w])
    pb,sc=read(d/'pb.json'),read(d/'result.json')
    box=boxes[r.pocket]
    check(pb['source']==w and pb['receptor']==box['protein'],'source')
    for k,h in sc['hashes'].items():fixed(d/k,h)
    fixed(d/'raw.sdf',pb['sdf'])
    fixed(d/'mol.sdf',pb['ligand'])
    fixed(d/'receptor.pdbqt',box['pdbqt'])
    check(all(read(d/'score_plan.json')[k]==box[k] for k in ['center','size']),'box')
    tests=pb['tests']
    check(list(tests)==ev.tests and all(a[k]==('' if x is None else str(x)) for k,x in tests.items()),'PB22')
    bad=[k for k,v in tests.items() if v!=1]
    check(int(not bad)==int(a['PB22']),'observed')
    # Compute absent M33 chemistry columns identically to evaluate_c.
    m=Chem.Mol(m)
    for atom in m.GetAtoms():atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,force=True,cleanIt=True)
    chem=ev.score.chemical(m)
    Chem.RemoveStereochemistry(m)
    ik=Chem.MolToInchiKey(m)[:14]
    sh=hashlib.sha256(MurckoScaffoldSmiles(mol=m,includeChirality=False).encode()).hexdigest()
    stats=dict(QED=chem['QED'],SA=chem['SA'],SA_norm=(10-chem['SA'])/9,heavy=m.GetNumHeavyAtoms(),
               novel=int(ik not in mols),scaffold_novel=int(sh not in scaff),
               **{k:sc[k] for k in ['Score','Min','Dock']})
    for k,v in stats.items():
        if k in a:check((v is None and not a[k]) or abs(float(a[k])-v)<1e-8,'baseline '+k)
    stats['LE']=stats['Score']/stats['heavy'] if stats['Score'] is not None else None
    if not bad or not int(a['success']):return stats,[]
    # Capture unaggregated results using the installed dock modules and original SD input.
    pbobj=ev.PB
    if bad==['internal_energy']:return stats,[['internal_energy',[],[]]]
    pbobj.config['modules']=[x for x in pbobj.config['modules'] if x['function']!='energy_ratio']
    info={}
    init=pbobj._initialize_modules
    def record():
        init()
        for i,(name,fn) in enumerate(zip(pbobj.module_name,pbobj.module_func)):
            def wrapper(fn=fn,name=name,**kw):
                ans=fn(**kw)
                info[name]=ans.get('details')
                return ans
            pbobj.module_func[i]=wrapper
    pbobj._initialize_modules=record
    try:out=pbobj.bust(d/'raw.sdf',None,M29/'.work/receptors'/r.pocket/'protein.pdb',full_report=True)
    finally:pbobj._initialize_modules=init
    params=next(x['parameters'] for x in pbobj.config['modules'] if x['function']=='distance_geometry')
    failures=[]
    for k in bad:
        if k=='internal_energy':
            failures.append([k,[],[]])
            continue
        check(out[k].iloc[0]==False,'PB detail replay '+k)
        if k=='minimum_distance_to_protein':
            groups=[[x.ligand_atom_id] for x in info['Distance to protein'].itertuples() if x.clash]
        elif k=='bond_angles':
            groups=[x.angle for x in info['Geometry']['angles'].itertuples() if x.bound_absolute_percent_error>params['threshold_bad_angle']]
        elif k=='internal_steric_clash':
            groups=[x.atom_pair for x in info['Geometry']['clash'].itertuples() if x.bound_percent_error < -params['threshold_clash']]
        else:
            group=info[{'non-aromatic_ring_non-flatness':'Ring non-flatness','double_bond_flatness':'Double bond flatness'}[k]]
            groups=[g for g,ok in zip(group['planar_group'],group['flatness_passes']) if not ok]
        check(groups,'PB detail')
        for g in groups:failures.append([k,list(map(int,g)),sorted(set(owners[j] for j in g))])
    return stats,failures

def events(e,s,v,doc,m,xy,owners):
    z=e.z
    T,R,sel=v['T'],v['R'],v['output']
    ob=z.pose(s,T,R,17)
    q=z.rawscore(s,NS(T=T,R=R),sel,ob)
    x=ob.core_pos
    norm=z.assess.norm
    flags=defaultdict(list)
    def add(k,atoms,extra=None):
        flags[k].append([atoms,sorted({owners[a] for a in atoms}),extra])
    # Same selected option indices, ranks and backend norm as assess.quality.
    adj=torch.zeros((len(x),len(x)),dtype=torch.bool)
    idx=torch.tensor([int(s.off[a])+b for a,b in sel.items()],dtype=torch.long)
    d,l,ca,cb=z.params(s,idx,x,ob.tips)
    for n,edge in enumerate(sel):
        a,b=s.atoms[edge].tolist()
        adj[a,b]=adj[b,a]=True
        for k,mask in [('short',d[n]<1.10),('long',d[n]>2.),('n_targets_bad',(d[n]-l[n]).abs()>.35),
          ('bad_direction',((ca[n]<.35)&(s.rank[s.f[a]]>=2))|((cb[n]<.35)&(s.rank[s.f[b]]>=2)))]:
            if mask:add(k,[a,b],[float(t[n]) for t in (d,l,ca,cb)])
    cross=norm(x[s.ii]-x[s.jj])
    for k,mask in [('hard_overlaps',cross<1.10),('nonbond_clashes',(cross<1.60)&~adj[s.ii,s.jj])]:
        for j in torch.where(mask)[0]:add(k,[int(s.ii[j]),int(s.jj[j])],float(cross[j]))
    prot=norm(x[:,None]-s.p[None])
    for a,b in torch.nonzero(prot<1.50).tolist():add('pocket_clashes',[a],[b,float(prot[a,b])])
    radial=norm(T*z.SCALE-s.center)
    for i in range(s.n):
        near=prot[s.f==i].min()
        if radial[i]>s.radius+1 or near>5:flags['escaped'].append([[],[i],[float(radial[i]),float(near)]])
    for k in FLAGS[:-2]:check(len(flags[k])==q[k],'backend '+k)
    check(q['success']==doc['row']['output']['bare_success'] and q['excess']==0,'bare')
    if m is not None:
        # Capture the exact final heavy pair masks inside the pinned geometry routine.
        src=inspect.getsource(sm.geom)
        env=dict(sm.geom.__globals__)
        exec(src[:src.index('    e={')]+ '    return intra,protein\n',env)
        intra,protein=env['geom'](m,xy,s.pk.xyz.numpy(),len(x))
        for a,b in np.argwhere(intra).tolist():add('abs_intra',[a,b])
        for a,b in np.argwhere(protein).tolist():add('abs_prot',[a],b)
        ct=doc['row']['output']['final_contacts']
        check(ct['intra']==int(intra.sum()) and ct['protein']==int(protein.sum()),'absolute')
    return flags
FLAGS='escaped bad_direction short long n_targets_bad hard_overlaps nonbond_clashes pocket_clashes abs_intra abs_prot'.split()

def clashes(e,s,v,r):
    ref=mech.risk(e,s,v)
    check(ref['clash_pairs']==int(r.a['clash_pairs']) and abs(ref['E_total']-float(r.a['E_total']))<1e-8,'risk')
    x=v['core_A']
    m=e.z.assess.compose(s,v['output'],s.l.q)
    i,j=torch.triu_indices(len(x),len(x),1)
    hop=torch.from_numpy(Chem.GetDistanceMatrix(m,force=True).copy())[i,j]
    dist=(x[i]-x[j]).norm(dim=1)
    rad=s.vl[i]+s.vl[j]
    p=(x[:,None]-s.pk.xyz[None]).norm(dim=2)
    rp=s.vl[:,None]+s.vp[None]
    frag=[dict(frag_clash_pairs=0,frag_E_total=0.) for _ in r.bag]
    for name,a,b,hard,energy in [
      ('pairs_prot_rvdw78',torch.arange(len(x)),None,p<.78*rp,(.90*rp-p).relu().square()),
      ('pairs_hop3_rvdw75',i,j,(dist<.75*rad)&(hop==3),(.76*rad-dist).relu().square()*(hop==3)),
      ('pairs_hop4_rvdw80',i,j,(dist<.80*rad)&(hop>=4),(.82*rad-dist).relu().square()*(hop>=4))]:
        check(int(hard.sum())==ref[name]==int(r.a[name]),'clashes')
        for n,f in enumerate(frag):
            active=s.f[a]==n
            if b is not None:active|=s.f[b]==n
            f['frag_'+name]=int(hard[active].sum())
            f['frag_clash_pairs']+=f['frag_'+name]
            f['frag_E_total']+=float(energy[active].sum())
    return frag

def one(e,r):
    z=e.z
    v,d,doc=pose(z,r)
    fixed(locate(r)[0],hashes[r.key][1])
    pk=e.src.pocket(r.pocket)
    s=e.sample(r.pocket,r.bag,pk,TMP/'audit_sample')
    mech.radii(s)
    x=e.terminal(s,r.pocket,r.bag,v)
    graph=nx.Graph()
    graph.add_nodes_from(range(s.n))
    graph.add_edges_from((a,b) for a,_,b,*_ in x.edges)
    nc=nx.number_connected_components(graph)
    check(nx.is_forest(graph) and int(nc>1)==int(r.a['disconnected']),'graph')
    owners=s.f.tolist()
    m=xy=None
    if r.a['world_sha256']:
        m=Chem.Mol((d/'DI.rdmol').read_bytes())
        f=pk['frame']
        xy=((m.GetConformer().GetPositions()-f['origin'].numpy())@f['axes'].numpy()).astype('f')
        core=v['core_A'].numpy()
        check(np.max(np.abs(xy[:len(core)]-core))<1e-5,'world')
        xy[:len(core)]=core
        for j in range(len(core),len(xy)):
            a,=m.GetAtomWithIdx(j).GetNeighbors()
            owners.append(owners[a.GetIdx()])
    flag=events(e,s,v,doc,m,xy,owners)
    for k in FLAGS:
        check(bool(flag[k])==bool(int(r.a[{'abs_intra':'absolute_intra_clash','abs_prot':'absolute_protein_clash'}.get(k,k)])),k)
    stats,pb=external(r,m,owners)
    frags=clashes(e,s,v,r)
    X=v['core_A']
    P=s.pk.xyz
    D=(X[:,None]-P[None]).norm(dim=2)
    polar=torch.tensor([7,8,9,16])
    pol=torch.isin(s.l.x[:,0].long(),polar)[:,None]&torch.isin(s.prot_z,polar)[None]
    for i,c in enumerate(r.bag):
        g=graph.copy()
        g.remove_node(i)
        proof=e.sol.check(r.bag[:i]+r.bag[i+1:],25000,verify_layout=True)
        feasible=proof['status']=='feasible'
        mask=s.f==i
        ds=D[mask]
        ct=int((ds<=4.5).any(0).sum())
        detail={k:[x for x in flag[k] if i in x[1]] for k in FLAGS}
        n=sum(map(len,detail.values()))
        bad=[x for x in pb if i in x[2]]
        orphan=int(nc==2 and not graph.degree(i))
        deletable=int(s.n>=3 and nx.is_connected(g) and feasible)
        local=deletable and (nc==1 or orphan) and n==sum(map(len,flag.values())) and len(bad)==len(pb)
        frag=frags[i]
        frag.update(frag_idx=i,core_id=c,n_heavy=len(ds),graph_degree=graph.degree(i),n_components=nc,
            is_connected_graph=int(nc==1),is_cut_vertex=int(nx.number_connected_components(g)>nc),
            is_orphan_single=orphan,remaining_sol_feasible=int(feasible),sol_status=proof['status'],is_deletable=deletable,
            **{'attr_'+k:len(vv) for k,vv in detail.items()},n_engine_fail_flags=n,
            engine_details={k:v for k,v in detail.items() if v},pb_fail_checks='|'.join(sorted({x[0] for x in bad})),
            pb_fail_atoms=bad,slot_pb_fail='|'.join(sorted({x[0] for x in pb})),single_leaf_localizable=int(local and not int(r.a['joint'])),
            n_prot_contacts_45=ct,contacts_45_per_heavy=ct/len(ds),contact_frac_45=float((ds<=4.5).any(1).float().mean()),
            min_prot_dist=float(ds.min()),mean_min_prot_dist=float(ds.min(1).values.mean()),
            polar_contact_35=int(((ds<=3.5)&pol[mask]).sum()),centroid_to_pocket_center=float((X[mask].mean(0)-s.center).norm()),
            zero_contact_solvent=int(ct==0))
    return dict(fragments=frags,stats=stats,pb=pb,flags=flag,terminal=r.a['terminal'])
def engine(rows):
    src=Dev({r.pocket for r in rows})
    e=sm.Sampler.__new__(sm.Sampler)
    e.src=src
    e.sol=src.sol
    z,_=sm.runtime()
    e.z=z
    z.c.layouts=z.c.m2=src.sol.layouts
    z.c.refs=src.sol.bank.refs
    return e
def audit():
    global hashes,mols,scaff,boxes
    g=read(TMP/'input.json')
    hashes=read(TMP/'hashes.json')
    check(g['slots_digest']==digest(hashes),'CPU')
    ev.pinned_score()
    ref=read(CACHE71/'sets.json')['train']
    boxes=read(B/'BOXES.json')
    mols={x['inchi14'] for x in ref}
    scaff={x['scaffold'] for x in ref}
    rows=data()
    e=engine(rows)
    for j,r in enumerate(rows):
        path=TMP/'audit'/(r.key+'.json')
        if not path.exists():
            try:sm.record(path,one(e,r))
            except Exception:print('STOP',r.key);raise
        check(read(path)['terminal']==r.a['terminal'],'resume')
        if j%30==0:status('NUMERICAL',done=j+1)
    fp32()
    status('NUMERICAL_PASS',slots=len(rows))
if __name__=='__main__':audit()
