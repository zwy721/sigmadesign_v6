"""v6-6b molecular identity, receptor preparation and original unrounded geometry."""
from closed import *
sealed()
import numpy as np,torch
from score4 import recheck,VINA,protein_xyz,normalize_stereo,stereo_key,sdf_check,conformer
from quality4 import describe
from rdkit import Chem
from rdkit.Chem import Crippen,Lipinski,Descriptors
from backend4 import fragment
RAW=Path(os.environ['CROSSDOCKED_ROOT'])
SRC=EXT/'scoring'
BASE6=ARCH/'eval/scoring'
OUT=BIG/'scoring'
for n in ('ordered','exact','write_sdf','recheck_opt'):fragment(checked(O,'code/score6b.py'),n,globals())
for n in ('chem','native'):fragment(checked(FIVE,'code/score5.py'),n,globals())
def molecule(row,edited):
    obj=row['files']['full']
    root=BIG if edited else ARCH
    p=root/obj['path']
    require(p.resolve().is_relative_to(root) and sha(p)==obj['sha256'],'world molecule hash')
    m=normalize_stereo(Chem.Mol(p.read_bytes()))
    require(m.GetNumAtoms()==m.GetNumHeavyAtoms() and len(Chem.GetMolFrags(m))==1 and np.isfinite(m.GetConformer().GetPositions()).all(),'invalid molecule')
    return m
def native_table():
    p=OFF/'test_manifest.csv'
    require(sha(p)==read(checked(FIVE,'INPUT_LOCK.json'))['pinned'][pathkey(p)]['actual'],'reference manifest')
    with p.open() as f:table=list(csv.DictReader(f))
    records=read(checked(FIVE,'OFFICIAL100_POCKETS_AUDIT.json'))['records']
    require(len(table)==len(records)==100,'native input')
    return table,records
def boxes(pks):
    d=read(checked(O,'VINA_INPUTS.json'))['boxes']
    for i in range(100):
        b=d[str(i)]
        h=b['protein']['input_sha']
        xyz,real=protein_xyz(pks[h]);p=xyz[real]
        require(b['center']==((p.max(0)+p.min(0))*.5).tolist() and b['size']==np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist(),'box changed')
        f=SRC/f'P{i:03}/receptor.pdbqt'
        require(f.is_file()==(i!=24) and (i==24 or sha(f)==b['receptor_sha']),'receptor drift')
    return d
def rawdir(i,tag):
    return (SRC if tag.startswith('R') else BASE6)/f'P{i:03}'
def controls(rows,old):
    rec=[];ids=set()
    for r in rows:
        i=r['id'];s=r['slot']
        if any(r['use'].values()) or i in ids or i==24 or s not in old:continue
        q=old[s]
        require(q['id']==i and q['seed']==r['seed'] and q['exact_sha']==exact(i,molecule(r['base'],False)),'control input')
        lt=q['local_source'];dt=q['dock_source']
        loc=read(rawdir(i,lt)/'result.json')['results'][lt]
        dock=read(rawdir(i,dt)/(dt+'.dock.json'))
        require(sha(rawdir(i,dt)/(dt+'.poses.pdbqt'))==q['dock_pose_sha'],'pose control')
        source=dict(score=loc['before'][0],min=loc['after'][0],dock=dock['dock'])
        e={k:abs(q[k]-v) for k,v in source.items()}
        require(max(e.values())==0.,'control mismatch')
        ids.add(i)
        rec.append(dict(id=i,slot=s,sha=q['exact_sha'],source=source,locked=triple(q),abs_error=e,local_source=lt,dock_source=dt))
        if len(rec)==10:break
    require(len(rec)==10,'control count')
    write('SCORE_REGRESSION.json',dict(method='archived raw local and Dock outputs vs sealed v6-6b joined table, no rerun',checks=rec,max_abs=0.))
def plan(rows,old,box):
    records={};keys={};jobs={};docks=[]
    for r in rows:
        i=r['id'];s=r['slot']
        if s in old:
            q=old[s]
            require(q['id']==i and q['seed']==r['seed'] and r['base']['output']['success'],'base scoring join')
            if i!=24:
                key=exact(i,molecule(r['base'],False))
                require(q['exact_sha']==key,'baseline world identity')
                keys[key]=dict(base=s)
        if not any(r['use'].values()):continue
        require(r['accepted'] and r['edit']['output']['success'],'unadopted request')
        m=molecule(r['edit'],True)
        records[s]=dict(id=i,key=exact(i,m))
    for s,rec in records.items():
        i=rec['id'];key=rec['key']
        if i==24:rec['NA']=True;continue
        if key not in keys:
            m=molecule(rows[s]['edit'],True)
            d=OUT/f'P{i:03}'
            d.mkdir(exist_ok=True,parents=True)
            b=box[str(i)]
            if not (d/'receptor.pdbqt').exists():shutil.copyfile(SRC/d.name/'receptor.pdbqt',d/'receptor.pdbqt')
            require(sha(d/'receptor.pdbqt')==b['receptor_sha'],'receptor copy')
            tag=f'E{s:04}_full'
            sdf=d/(tag+'.sdf')
            write_sdf(m,sdf,tag)
            jobs.setdefault(i,dict(**b,items=[]))['items'].append(dict(tag=tag,heavy=m.GetNumAtoms(),sha=sha(sdf)))
            docks.append((m.GetNumAtoms(),i,tag))
            keys[key]=dict(tag=tag,rep=s)
        rec.update(keys[key])
    for i,j in jobs.items():write(OUT/f'P{i:03}/score_plan.json',j)
    dock=[[i,tag] for n,i,tag in sorted(docks,key=lambda x:(-x[0],x[1],x[2]))]
    require(len(dock)==sum(len(q['items']) for q in jobs.values()) and all(i!=24 for i,tag in dock),'dock plan')
    obj=dict(local=sorted(jobs),dock=dock,records=records)
    OUT.mkdir(exist_ok=True)
    write(OUT/'plan.json',obj)
    if (R/'SCORE_PLAN.json').is_file():require(sha(R/'SCORE_PLAN.json')==sha(OUT/'plan.json'),'plan drift')
    else:write('SCORE_PLAN.json',obj)
    return records,dock
def chemistry(rows,records):
    training=[set(),set()]
    for name in ('train.csv.gz','geom_train_tokens.csv.gz'):
        with gzip.open(checked(A,name),'rt') as f:
            for r in csv.DictReader(f):
                training[0].add(r['inchi14']);training[1].add(r['scaffold'])
    union=read(checked(FIVE,'VINA_INPUTS.json'))['training_union']
    require([len(v) for v in training]==[union['inchi14'],union['murcko']],'novelty reference drift')
    tb,rc=native_table()
    src=lines(checked(O,'MOLECULES.jsonl'))
    vals={q['slot']:q['values'] for q in src if q['method']==BASE and q['kind']=='full'}
    require(len(vals)==835,'chemistry archive')
    new={}
    with gzip.open(R/'ADOPTED_WORLD.sdf.gz','wt') as f,Chem.SDWriter(f) as w:
        for s,rec in records.items():
            i=rec['id'];m=molecule(rows[s]['edit'],True)
            m.SetProp('_Name',f'E{s:04}_full');w.write(m)
            n=native(i,tb[i],rc[i])
            new[s]=chem(m,training,chem(n,training))[0]
    return vals,new,union
def collect(rows,old,records,pks):
    import vocab4,witness_b
    vocab4.R=A;sol=witness_b.Solver()
    res={}
    with gzip.open(R/'ADOPTED_MIN.sdf.gz','wt') as f,Chem.SDWriter(f) as writer:
        for s,rec in records.items():
            i=rec['id']
            if 'base' in rec:res[s]=old[rec['base']];continue
            q=res[s]=dict(id=i,slot=s,score=None,min=None,dock=None,exact_sha=rec['key'])
            if i==24:
                q.update(status='NA',reason='ID24');continue
            tag=rec['tag'];q['tag']=tag
            d=OUT/f'P{i:03}'
            local=read(d/(tag+'.local.json'));dock=read(d/(tag+'.dock.json'))
            q['status']=local['status']
            if local['status']=='OK':
                r=rows[s];j=r['edit'];m=molecule(j,True)
                src=molecule(rows[rec['rep']]['edit'],True)
                selected=read(BIG/'edit'/str(s)/(j['selected']+'.json'))['row']
                # recheck() only consumes the selected signature via the raw/suffix selector.
                task=dict(j,id=i,output=dict(j['output'],adopt=0,raw=selected))
                recheck_opt(q,local,src,m,pks[r['pocket']],task,sol,writer)
            else:q['reason']=local['reason']
            if dock['status']=='OK':
                require(sha(d/(tag+'.poses.pdbqt'))==dock['pose_sha'] and sha(d/(tag+'.pdbqt'))==dock['input_sha'],'docked pose')
                q.update(dock=dock['dock'],dock_terms=dock['energies'][0],dock_pose_sha=dock['pose_sha'])
            else:q['dock_reason']=dock['reason']
            require(all(q[k] is None or math.isfinite(q[k]) for k in MODES),'nonfinite score')
    return res
def run():
    if (R/'DONE_2.json').exists():return
    state('2','验证决策锁、原受体和 10 个未变槽的底层评分记录')
    rows=load_tasks()
    require(assets72()==read('INPUT_LOCK.json'),'frozen weights')
    pks=torch.load(EXT/'proteins.pt',map_location='cpu',weights_only=True)
    old,nat=archive()
    b=boxes(pks)
    if not (R/'SCORE_REGRESSION.json').exists():controls(rows,old)
    control=read('SCORE_REGRESSION.json')
    require(len(control['checks'])==10 and control['max_abs']==0. and all(c['locked']==triple(old[c['slot']])==c['source'] for c in control['checks']),'control receipt')
    for n in ('code/vina5.py','INPUT_LOCK.json','CONFIG.json'):checked(FIVE,n)
    for n,h in read(checked(A,'SCORING.json'))['settings']['detected'].items():require(sha(VINA/n)==h,'Vina environment drift')
    if (R/'SCORE_PLAN.json').exists():
        require(sha(R/'SCORE_PLAN.json')==sha(OUT/'plan.json'),'resume plan')
        saved=read('SCORE_PLAN.json')
        records={int(k):v for k,v in saved['records'].items()}
        dock=saved['dock']
        require(set(records)=={r['slot'] for r in rows if any(r['use'].values())},'resume edits')
    else:records,dock=plan(rows,old,b)
    state('2',f'10 槽复用最大误差 0，99 个有效受体，采纳并集 {len(records)} 槽，新算 {len(dock)} 组')
    done=OUT/'done.json'
    if not done.exists():
        env=dict(os.environ,PYTHONPATH='',MASTER=str(FIVE),CACHE5=str(BIG),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([str(VINA/'python'),'-B','-u',str(R/'code/worker.py')],check=True,env=env,cwd=OUT)
    require(read(done)['plan_sha']==sha(OUT/'plan.json'),'worker receipt')
    state('2','新分子评分已落盘，核查立体化学、优化后几何和新颖度')
    res=collect(rows,old,records,pks)
    props,edited,uni=chemistry(rows,records)
    merged=[];counts={}
    for k in POL:
        v=Counter()
        for r in rows:
            s=r['slot'];new=r['use'][k]
            if not pick(r,k)['output']['success']:continue
            q=(res if new else old)[s]
            v['pass']+=1;v['edited' if new else 'reuse']+=1
            for m in MODES:v[m]+=int(q[m] is not None)
            if r['id']==24:require(all(q[m] is None for m in MODES),'ID24')
            merged.append(dict(policy=k,slot=s,id=r['id'],seed=r['seed'],edited=new,**triple(q),**{z:q.get(z) for z in ('optimized_valid','unchanged_stereo','status','reason','dock_reason')},
                 properties=(edited if new else props)[s]))
        counts[k]=v
        require(v['pass']==sealed()['stats'][k]['passed'],'scoring denominator')
    jsonl(R/'SCORED.jsonl.gz',merged)
    jsonl(R/'NEW_DETAILS.jsonl.gz',res.values())
    csvout('SCORES.csv',[{k:v for k,v in r.items() if k!='properties'} for r in merged])
    write('SCORING.json',dict(settings=config()['scoring'],counts=counts,unique_new=len(dock),union=len(records),worker=read(done),training_union=uni,
          decisions=sha(R/'DECISION_LOCK.json'),plan=sha(R/'SCORE_PLAN.json'),score_file=sha(R/'SCORED.jsonl.gz'),archive=sha(O/'VINA_DETAILS.jsonl.gz'),control=read('SCORE_REGRESSION.json'),
          receptor_audit=dict(valid=99,NA=[24],exact_boxes=100,pinned=sha(O/'VINA_INPUTS.json')),identity='ID, stereo, graph, unrounded world coordinates, atom-order invariant',native_scored=sum(q['dock'] is not None for q in nat.values())))
    mark('2','CPU 评分和化学审计完成，全部逐槽结果已保存',scores=sha(R/'SCORING.json'))
if __name__=='__main__':protect('2',run)
