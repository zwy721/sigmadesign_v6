"""Post hoc examples. Never called by inference or ranking code."""
from eval_cpu import *
from paired import read_data,ACTIVE0,ENERGIES
def run():
    lock=sealed()
    rows,_=read_data()
    _,_,cores=roster()
    groups=read('CONFIG.json')['panels']
    candidates={}
    for j,(x,y) in enumerate(zip(rows[ACTIVE0],rows[PRIMARY],strict=True)):
        if not (x['success'] and y['success'] and all(x[k] is not None and y[k] is not None for k in MODES)):continue
        if x['exact_sha']==y['exact_sha']:continue
        gain=[x[k]-y[k] for k in MODES]
        flag=int(j//10 in groups['missing23'])+2*int(j//10 in groups['strict'])
        less=x['pairs75']>y['pairs75']
        candidates[j]=dict(gains=gain,panels=flag,fewer_pairs=less,all_better=bool(less and min(gain)>0))
    def key(j):
        z=candidates[j];g=z['gains']
        return (-z['all_better'],-z['fewer_pairs'],-sum(x>0 for x in g),-min(g),-sum(g),j)
    short=[]
    for mask in range(4):
        taken=set()
        for j in sorted(candidates,key=key):
            if candidates[j]['panels']!=mask or j//10 in taken:continue
            taken.add(j//10);short.append(j)
            if len(taken)==3:break
    def rank(sub):
        flags=[candidates[j]['panels'] for j in sub]
        n=sum(candidates[j]['all_better'] for j in sub)
        return (-n,-(flags[0]|flags[1]|flags[2]).bit_count(),-sum(bool(x) for x in flags),sorted(map(key,sub)))
    sel=min((z for z in itertools.combinations(short,3) if len({j//10 for j in z})==3),key=rank)
    tb,rc=native_table()
    metrics=[]
    for j in sorted(sel,key=key):
        i=j//10
        folder=R/'cases'/f'ID{i:03}_slot{j:04}'
        folder.mkdir(exist_ok=True,parents=True)
        x,y=rows[ACTIVE0][j],rows[PRIMARY][j]
        k=lock['index']['Active'][j]
        require(k==x['key']==y['key'] and x['bare_sha']==y['bare_sha'],'paired bare')
        r,_,_=cores[k]
        bare=obj(r['files']['bare'],EDIT if k[0]=='e' else ARCH)
        obj1,obj2=[obj(lock['records'][k][a]['full']) for a in ('ArmA_D0','DecoV2_D2')]
        for a,q in [(obj1,x),(obj2,y)]:
            require(exact(i,a)==q['exact_sha'] and np.array_equal(a.GetConformer().GetPositions()[:bare.GetNumAtoms()],bare.GetConformer().GetPositions()),'case unchanged core')
        files={'bare':bare,'base':obj1,'v7_final':obj2,'native_ligand':native(i,tb[i],rc[i])}
        sdf={n:sdf_check(m,folder/(n+'.sdf'),n) for n,m in files.items()}
        fields='smiles heavy added pairs75 extra_pairs min_protein_A E85 E90 score min dock QED SA MW LogP optimized_valid'.split()
        info=dict(id=i,slot=j,pdb=rc[i]['pdb'],seed=x['seed'],dir=str(folder.relative_to(R)),panels=[p for p,g in groups.items() if i in g],
                  simultaneous=candidates[j]['all_better'],file_map={'base':ACTIVE0,'v7_final':PRIMARY},
                  delta_final_minus_base={p:y[p]-x[p] for p in ('pairs75','score','min','dock')},sdf=sdf,
                  values={a['arm']:{p:a[p] for p in fields} for a in (x,y)},actions={a:lock['records'][k][a]['actions'] for a in ('ArmA_D0','DecoV2_D2')})
        write(folder/'metrics.json',info)
        metrics.append(info)
    n=sum(x['simultaneous'] for x in metrics)
    maximum=max(m['max_error_A'] for r in metrics for m in r['sdf'].values())
    require(maximum<1.e-4 and len({x['id'] for x in metrics})==3,'case roundtrip')
    write('CASE_INDEX.json',dict(rule=read('CONFIG.json')['cases'],posthoc=True,n=3,simultaneous_n=n,eligible_changed=len(candidates),
           simultaneous_slots=sum(x['all_better'] for x in candidates.values()),simultaneous_ids=len({j//10 for j,x in candidates.items() if x['all_better']}),
           max_rdkit_roundtrip_A=maximum,cases=metrics))
    state('4',f'3 组案例回读通过，{n} 组碰撞与三项评分同时改善')
if __name__=='__main__':protect('4',run)
