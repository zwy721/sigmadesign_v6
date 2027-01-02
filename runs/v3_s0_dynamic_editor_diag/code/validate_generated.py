from replay import *
from plan import job
from routing import route
def main():
    rows=data()
    e=engine(rows)
    rs={r.key:r for r in rows}
    z=e.z
    jobs=sorted({tuple(j) for k in ('rule','oracle','t3') for j in read(TMP/(k+'.json'))})
    counts=Counter()
    for n,(key,i,st) in enumerate(jobs):
        r=rs[key]
        rec=read(job(key,i,st))
        d=job(key,i,st).parent
        v,_,_=pose(z,r)
        keep=[j for j in range(len(r.bag)) if j!=i]
        check(z.hash_t(v['T'][keep],v['R'][keep])==rec['initial'],'survivors')
        pk=e.src.pocket(r.pocket)
        s=e.sample(r.pocket,rec['bag'],pk,TMP/'check_generated')
        mech.radii(s)
        def inspect_pose(name):
            q=read(d/(name+'.json'))['row']
            v=z.saved(d/(name+'.pt'))
            check(q['id']==s.i==v['id'] and z.hash_t(v['T'],v['R'])==q['terminal'] and v['protocol']==z.version,'terminal')
            check(torch.equal(z.validate(s,v['T'],v['R'])[0],v['core_A']) and v['output']==z.assess.signature(json.loads(q['output'])),'graph')
            z.check(s,v['output'])
            ob=z.pose(s,v['T'],v['R'],17)
            q2=z.rawscore(s,NS(**v),v['output'],ob)
            check(all(q[k]==q2[k] for k in ['success','valid','components','connected','physical']+FLAGS[:-2]),'rawscore')
            return q,v,mech.risk(e,s,v)
        a,u,ma=inspect_pose(MAIN)
        kind=route(a,ma,st!=17,True,sm.contact(s,u)['E90'])
        check(kind==rec['route'],'route')
        b,w,mb=inspect_pose(W) if kind in ('native','split') else (None,None,None)
        use,why=mech.choose_prot_intra(a,b,ma,mb)
        q,v,m=(b,w,mb) if use else (a,u,ma)
        check(q['terminal']==rec['terminal'] and m==rec['risk'] and why==rec['selection'] and q['arm']==rec['selected'],'choice')
        o=rec['output']
        check(o['bare_success']==q['success'] and o['strict']==int(o['success'] and o['added']>0),'pass')
        if rec['files']:
            f=pk['frame']
            world=v['core_A'].double()@f['axes'].double().T+f['origin'].double()
            for name,ref in rec['files'].items():
                fixed(TMP/ref['path'],ref['sha256'])
                mol=Chem.Mol((TMP/ref['path']).read_bytes())
                check(np.array_equal(mol.GetConformer().GetPositions()[:len(world)],world.numpy()),'world')
        counts[kind]+=1
        if n%60==0:status('VALIDATE',n=n+1)
    write(TMP/'generated.json',dict(slots=len(jobs),routes=counts))
    status('GENERATED_PASS',n=len(jobs))
if __name__=='__main__':main()
