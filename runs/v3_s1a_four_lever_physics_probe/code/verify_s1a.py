from geometry_s1a import *
from queue_s1a import job,plan
def verify(e,r,arm,j):
    d=job(r.key,arm,j)
    result=read(d/'done.json')
    pk=e.src.pocket(r.pocket)
    for f in result['files'].values():fixed(TMP/f['path'],f['sha256'])
    if arm[0]=='B':
        check(r.terminal==result['terminal'] and sha(d/'DI_actions.json')==result['actions'],'B term')
        check(sha(Path(r.picked)/'DI_actions.json')==sha(TMP/'B_parity'/r.key/'DI_actions.json') and
             r.world_sha256==sha(TMP/'B_parity'/r.key/'DI.rdmol'),'parity')
        if arm=='B4':
            mol=Chem.Mol((d/'DI.rdmol').read_bytes())
            n=result['output']['added']
            if n:
                fr=pk['frame']
                xyz=(torch.from_numpy(mol.GetConformer().GetPositions()[-n:])-fr['origin'].double())@fr['axes'].double()
                check(((xyz.float()[:,None]-pk['graph']['pos'][None]).norm(dim=-1)<=4.5).sum(1).min()>=2,'pocket only')
        return
    z=e.z
    doc=plan(r.key)
    info=doc[arm[0]]
    q=info['candidates'][j]
    idx=info['i']
    bag=r.bag.copy()
    if arm.startswith('D'):bag.append(q['core'])
    else:bag[idx]=q['core']
    check(bag==result['bag'] and feasible(e,bag),'feasible')
    s=e.sample(r.pocket,bag,pk,TMP/'revalidate')
    mech.radii(s)
    allowed_pt.add(Path(r.tensor))
    fixed(Path(r.tensor),r.pt_sha)
    v=z.saved(Path(r.tensor))
    T,R0=v['T'].clone(),v['R'].clone()
    t=torch.tensor(q['T'])/sm.SCALE
    rot=torch.tensor(q['R'])
    if arm.startswith('D'):
        T=torch.cat([T,t[None]])
        R0=torch.cat([R0,rot[None]])
        site=info['origin']
        check(site['clear']>=5 and site['score']==max(x['score'] for x in r.ports if x['clear']>=5),'D host')
        opts=e.sol.options(r.bag[site['i']],q['core'])
        check(any(u==site['u'] and w==q['w'] for u,w in opts),'host reciprocity')
        xyz=z.validate(s,T,R0)[0]
        b=e.sol.atoms[q['core']][q['w']]
        expected=v['core_A'][site['atom']]+torch.tensor(site['vec'])*np.linalg.norm(e.src.vec[r.bag[site['i']]][site['u']])
        check(torch.allclose(xyz[len(v['core_A'])+b],expected,atol=5e-6),'ideal bond')
    else:T[idx],R0[idx]=t,rot
    check(z.hash_t(T,R0)==result['placed'],'initial')
    if arm in ('D1','D2'):
        a=result['anchor']
        hold=17 if arm=='D1' else 6
        check(a['drift']==[[0.,0.]]*hold and a['anchor_atom_counts']==[len(v['core_A'])]*hold+[0]*(17-hold)
            and a['protein_anchors']==a['new_fragment_anchors']==0,'anchors')
        if arm=='D2':check(a['times'][6]==.25,'time')
    else:check(result['initial']==result['placed'] and result['anchor'] is None,'unanchored')
    def verify_pose(name,start,init):
        state=read(d/(name+'.json'))
        q=state['row']
        v=z.saved(d/(name+'.pt'))
        check(v['protocol']==z.version and s.i==v['id']==q['id'] and q['seed']==r.seed and q['init']==init,'ID')
        check([x['k'] for x in state['steps']]==list(range(start,17)) and sorted(map(int,state['decisions']))==list(range(start,17,2))+[17],'schedule')
        post=init
        for x in state['steps']:
            check(x['pre']==post and x['dT_bound_A']<=.20 and x['dR_bound_rad']<=.12,'motion')
            post=x['post']
        check(post==q['terminal']==z.hash_t(v['T'],v['R']) and torch.equal(z.validate(s,v['T'],v['R'])[0],v['core_A']),'geometry')
        check(v['output']==z.assess.signature(json.loads(q['output'])),'edges')
        z.check(s,v['output'])
        a=z.rawscore(s,NS(**v),v['output'],z.pose(s,v['T'],v['R'],17))
        check(all(a[k]==q[k] for k in ['success','connected','bad_direction','escaped','short','long','n_targets_bad','pocket_clashes','hard_overlaps','nonbond_clashes']),'assembly')
        return q,v,mech.risk(e,s,v)
    start=0 if arm in ('D1','D2') else 17 if arm=='C1' else 8
    a,v,ra=verify_pose(MAIN,start,result['initial'])
    kind=route(a,ra,start==8,True,sm.contact(s,v)['E90'])
    check(kind==result['route'],'route')
    b=w=rb=None
    if kind in ('split','native'):b,w,rb=verify_pose(W,8,a['terminal'])
    use,why=mech.choose_prot_intra(a,b,ra,rb)
    picked,mol,risk=(b,w,rb) if use else (a,v,ra)
    check(picked['terminal']==result['terminal'] and result['risk']==risk and result['selection']==why,'terminal selection')
    occ,pol=final_contacts(s,pk,result['files'])
    check(occ==result['occ'] and pol==result['polar'],'occupancy')
    accept=bool(result['output']['success'])
    if arm.startswith('A'):
        if int(r.success):accept=accept and risk['clash_pairs']<int(r.clash_pairs) and risk['E_total']<float(r.E_total)
    else:accept=accept and risk['clash_pairs']==0 and occ>=old_contacts(r,s,pk)[0]+2
    check(int(accept)==result['accept'],'rollback')
    if result['files']:
        f=pk['frame']
        core=mol['core_A'].double()@f['axes'].double().T+f['origin'].double()
        for item in result['files'].values():
            m=Chem.Mol((TMP/item['path']).read_bytes())
            check(np.array_equal(m.GetConformer().GetPositions()[:len(core)],core.numpy()),'world')
def main():
    _,rs=execution()
    e=cpu_engine(rs)
    g=read('GATE0.json')
    check(g['passed'] and g['bitwise'],'gate')
    pending=['base','deco','upper','more','last']
    while pending:
        for name in pending.copy():
            if not (TMP/(name+'_done.json')).exists():continue
            docs=read(TMP/(name+'_done.json'))
            path=TMP/('verified_'+name+'.json')
            if not path.exists():
                for n,(k,arm,j) in enumerate(read(TMP/(name+'.json'))):
                    fixed(job(k,arm,j)/'done.json',docs[f'{k}/{arm}/{j}'])
                    verify(e,rs[k],arm,j)
                    if n%80==0:status('VERIFY',batch=name,n=n+1)
                write(path,dict(n=len(docs),digest=digest(docs)))
            check(digest(docs)==read(path)['digest'],'resume')
            pending.remove(name)
        if pending:time.sleep(10)
    status('VERIFIED')
if __name__=='__main__':main()
