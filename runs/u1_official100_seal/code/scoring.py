"""Generate an immutable CPU scoring plan from the GPU release receipt."""
from locked import *
import shutil,subprocess
def archive():
    table=read(checked(F,'DECISION_LOCK.json'))
    src=checked(F,'SCORES.csv')
    fixed(src,read(checked(F,'SCORING.json'))['file'])
    registry={}
    with src.open() as f:
        for row in csv.DictReader(f):
            i=int(row['id'])
            if i==24 or row['arm']=='Base' or int(row['success'])!=1 or not all(row[k] for k in ENERGY):continue
            panel,method=row['arm'].split('/')
            s=int(row['slot'])
            key=table['index'][panel][s]
            check(i==s//10 and row['key']==key,'historical index')
            ref=table['records'][key][method]['full']['sha256']
            pair=(i,ref,row['exact_sha'])
            sc={k:float(row[k]) for k in ENERGY}
            check(registry.setdefault(pair,sc)==sc and all(math.isfinite(v) for v in sc.values()),'historical conflict')
    return registry

def plan(lock):
    from rdkit import Chem
    boxes,pk=receptors()
    registry=archive()
    cfg=read('CONFIG.json')
    settings=read(checked(A,'SCORING.json'))['settings']
    for name,h in settings['detected'].items():fixed(VINA/name,h)
    checked(A,'code/vina_worker4.py')
    BASE.mkdir(exist_ok=True)
    mapping={}
    jobs={}
    counts=Counter()
    for rec,doc in rows(lock):
        s=rec['slot']
        i=s//10
        a=rec['arm']
        h=doc['pocket']
        check(boxes[str(i)]['pocket']==h==cfg['pockets'][i]['pocket'],'box identity')
        x=doc['results']['D2']
        if not x['output']['success']:continue
        f=x['files']['full']
        m=molecule(f)
        key,exact=identity(i,h,m)
        mapping[f'{a}:{s}']=dict(key=key,exact=exact)
        counts[a]+=1
        if key in jobs:continue
        t='U'+str(len(jobs)).zfill(5)
        j=jobs[key]=dict(tag=t,id=i,exact=exact,world=f['sha256'],heavy=m.GetNumHeavyAtoms())
        if i==24:j['source']='NA24'
        elif (i,f['sha256'],exact) in registry:
            # Same binary structure => identical normalized molblock. Never reuse by SMILES or rounded pose alone.
            j['source']='v7-final'
            j['scores']=registry[i,f['sha256'],exact]
        else:
            j['source']='new'
            d=BASE/f'P{i:03}'
            d.mkdir(exist_ok=True)
            if not (d/'receptor.pdbqt').exists():
                q=d/'receptor.part'
                shutil.copyfile(EXT/'scoring'/d.name/'receptor.pdbqt',q)
                q.replace(d/'receptor.pdbqt')
            fixed(d/'receptor.pdbqt',boxes[str(i)]['receptor_sha'])
            p=d/(t+'.sdf')
            if not p.exists():
                u=p.with_suffix('.part')
                m.SetProp('_Name',t)
                with Chem.SDWriter(str(u)) as wr:wr.write(m)
                u.replace(p)
            j['sha']=sha(p)
    data=dict(jobs=jobs,mapping=mapping,counts=dict(counts),boxes=boxes,seal=sha(R/'GENERATION_LOCK.json'),
              worker_sha=sha(A/'code/vina_worker4.py'),tools=settings['detected'])
    pin(BASE/'plan.json',data)
    status('SCORE_PLAN',unique=len(jobs),passed=len(mapping),sources=Counter(j['source'] for j in jobs.values()))
    return data
def collect(doc):
    receipt=read(BASE/'done.json')
    fixed(BASE/'plan.json',receipt['plan_sha'])
    results={}
    for k,j in doc['jobs'].items():
        i,t=j['id'],j['tag']
        v=results[k]=dict(source=j['source'],score=None,min=None,dock=None)
        if j['source']=='v7-final':v.update(j['scores'])
        elif j['source']=='new':
            d=BASE/f'P{i:03}'
            fixed(d/'receptor.pdbqt',doc['boxes'][str(i)]['receptor_sha'])
            fixed(d/(t+'.sdf'),j['sha'])
            loc,dk=[read(d/(t+'.'+side+'.json')) for side in ['local','dock']]
            if loc['status']=='OK':v.update(score=loc['before'][0],min=loc['after'][0])
            else:v.update(local_reason=loc['reason'])
            if dk['status']=='OK':
                fixed(d/(t+'.pdbqt'),dk['input_sha'])
                fixed(d/(t+'.poses.pdbqt'),dk['pose_sha'])
                v.update(dock=dk['dock'])
            else:v.update(dock_reason=dk['reason'])
        check(all(v[k] is None or math.isfinite(v[k]) for k in ENERGY),'nonfinite energies')
    write(BASE/'results.json',results)
    tally={}
    for arm,n in doc['counts'].items():
        ss=[results[v['key']] for k,v in doc['mapping'].items() if k.startswith(arm+':')]
        check(len(ss)==n,'scoring coverage')
        tally[arm]=dict(passed=n,source=Counter(v['source'] for v in ss),
                       finite={k:sum(v[k] is not None for v in ss) for k in ENERGY},
                       missing=Counter(v.get('local_reason',v.get('dock_reason',v['source'])) for v in ss
                                       if any(v[k] is None for k in ENERGY)))
    info=dict(arms=tally,passes=len(doc['mapping']),unique=len(results),deduplicated=len(doc['mapping'])-len(results),
              unique_by_source=Counter(v['source'] for v in results.values()),lock=doc['seal'],plan_sha=receipt['plan_sha'],
              results_sha=sha(BASE/'results.json'),archive_sha=sha(F/'SCORES.csv'),boxes_sha=digest(doc['boxes']),
              historical_key='same receptor and box, identical world rdmol bytes and exact stereo/graph/unrounded XYZ',
              key='SHA256([protein hash, normalized RDKit molblock])',versions=receipt['versions'],worker=receipt,
              settings=read('CONFIG.json')['vina'],tool_sha=doc['tools'],receptors=99,boxes=100,
              NA='ID 24 receptor_sha=null in the sealed archive; no substitute. Exclude from Vina only.')
    write('SCORING.json',info)
    status('VINA_DONE',unique=len(results),total=len(doc['mapping']))
def main():
    lock=sealed()
    data=plan(lock)
    if not (BASE/'done.json').exists():
        env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='',PLAN_SHA=sha(BASE/'plan.json'))
        rc=subprocess.call([str(VINA/'python'),'-B','-u',str(R/'code/vina_cpu.py')],env=env,cwd=BASE)
        if (R/'STOP.json').exists():raise SystemExit(1)
        if rc:raise RuntimeError('worker supervisor exit '+str(rc))
    collect(data)
if __name__=='__main__':guard(main,'scoring')
