"""Sealed R1 baseline plus paired new evaluations. References are read here, never in the generator."""
from common6b import *
import numpy as np,torch,io
from score4 import recheck,VINA,protein_xyz,normalize_stereo,stereo_key,sdf_check,conformer
from quality4 import describe
from rdkit import Chem
from rdkit.Chem import Crippen,Lipinski,Descriptors
from backend4 import fragment
from force6 import soft,radii,elements
SRC_SCORE=EXT/'scoring';ROOT=BIG/'eval'
RAW=Path(os.environ['CROSSDOCKED_ROOT'])
chem=fragment(O/'code/score5.py','chem',globals())
native=fragment(O/'code/score5.py','native',globals())
def read_table():
    assert sha(OFF/'test_manifest.csv')==old(O,'INPUT_LOCK.json')['pinned'][pathkey(OFF/'test_manifest.csv')]['actual']
    with (OFF/'test_manifest.csv').open() as f:table=list(csv.DictReader(f))
    assert len(table)==100
    return table,old(O,'OFFICIAL100_POCKETS_AUDIT.json')['records']
def tag(a,s,k):return {'Base':'R',D0:'A',D2:'D'}[a]+f'{s:04}_{k}'
def loadmol(j,k):
    f=j['files'][k]
    d=DEV if j['method']=='Base' else BIG
    p=d/f['path'];assert p.resolve().is_relative_to(d) and sha(p)==f['sha256']
    m=normalize_stereo(Chem.Mol(p.read_bytes()))
    assert m.GetNumHeavyAtoms()==m.GetNumAtoms() and len(Chem.GetMolFrags(m))==1
    assert np.isfinite(m.GetConformer().GetPositions()).all()
    return m
def ordered(m):
    a=[(tuple(x),t.GetAtomicNum(),t.GetFormalCharge(),t.GetIsotope()) for x,t in zip(m.GetConformer().GetPositions().tolist(),m.GetAtoms())]
    assert len(set(a))==len(a)
    return a
def exact(i,m):
    a=ordered(m);r={x:j for j,x in enumerate(sorted(a))}
    bonds=sorted((sorted([r[a[b.GetBeginAtomIdx()]],r[a[b.GetEndAtomIdx()]]]),str(b.GetBondType())) for b in m.GetBonds())
    return digest(i,stereo_key(m),sorted(a),bonds)
def write_sdf(m,p,label):
    w=Chem.Mol(m);w.SetProp('_Name',label)
    with Chem.SDWriter(str(p)) as f:f.write(w)
def submit(root,requests,docks):
    assert 24 not in requests and all(i!=24 for i,t in docks)
    folder=root/'scoring'
    write(folder/'plan.json',dict(local=sorted(requests),dock=docks))
    done=folder/'done.json'
    if not done.exists():
        env=dict(os.environ,PYTHONPATH='',MASTER=str(O),CACHE5=str(root),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([str(VINA/'python'),'-B','-u',str(R/'code/vina6b.py')],check=True,env=env,cwd=folder)
    assert read(done)['plan_sha']==sha(folder/'plan.json')
    return read(done)
def verify_and_setup(pks):
    info=old(O,'VINA_INPUTS.json')
    done=old(O,'SCORE_DONE.json')
    assert done['details_sha']==sha(O/'VINA_DETAILS.jsonl.gz') and done['molecules_sha']==sha(O/'MOLECULES.jsonl')
    assert old(O,'RECEPTOR_NA.json')['log_sha']['24']==sha(SRC_SCORE/'P024/mk_receptor.log')
    tab=lines(O/'VINA_DETAILS.jsonl.gz')
    checks={}
    for i in range(100):
        src=SRC_SCORE/f'P{i:03}';h=info['boxes'][str(i)]['protein']['input_sha']
        xyz,real=protein_xyz(pks[h]);p=xyz[real]
        plan=read(src/'score_plan.json')
        box=info['boxes'][str(i)]
        assert all(plan[k]==v for k,v in box.items())
        assert box['center']==((p.max(0)+p.min(0))*.5).tolist() and box['size']==np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist()
        assert sha(src/'protein.pdb')==box['protein']['prepared_pdb_sha']
        receptor=src/'receptor.pdbqt'
        assert receptor.exists()==(i!=24)
        checks[i]={**box,'receptor_sha':sha(receptor) if i!=24 else None,'local_archive_sha':sha(src/'result.json')}
    for q in tab:
        if q['method'] not in ('native',NAME):continue
        i=q['id'];src=SRC_SCORE/f'P{i:03}'
        if i==24:
            assert all(q[t] is None for t in ['score','min','dock']);continue
        assert q['status']=='OK' and q['score']==q['before_terms'][0] and q['min']==q['after_terms'][0]
        v=previous_results(i)[q['tag']]
        assert v['before']==q['before_terms'] and v['after']==q['after_terms'] and v['index_to_pdbqt_serial']==q['atom_to_pdbqt']
        assert np.isfinite(v['optimized']).all()
        if q['kind']!='bare':
            dc=read(src/(q['tag']+'.dock.json'))
            assert dc['status']=='OK' and dc['dock']==q['dock'] and q['dock_terms']==dc['energies'][0]
            assert dc['input_sha']==sha(src/(q['tag']+'.pdbqt')) and sha(src/(q['tag']+'.poses.pdbqt'))==q['dock_pose_sha']
    assert sum(q['method']=='native' and q['dock'] is not None for q in tab)==99
    write('VINA_INPUTS.json',dict(boxes=checks,settings=old(O,'CONFIG.json')['scoring'],id24='NA, no receptor override',
        input_sha=sha(O/'VINA_INPUTS.json'),base_details=done['details_sha']))
    return checks
@lru_cache(100)
def previous_results(i):
    return read(SRC_SCORE/f'P{i:03}/result.json')['results']
def make_folder(root,i,boxes):
    d=root/'scoring'/f'P{i:03}';d.mkdir(exist_ok=True,parents=True)
    if i!=24:
        shutil.copyfile(SRC_SCORE/f'P{i:03}/receptor.pdbqt',d/'receptor.pdbqt')
        assert sha(d/'receptor.pdbqt')==boxes[i]['receptor_sha']
    return d
def base_check(base,boxes):
    root=BIG/'controls'
    seen=set();rows=[];reps={}
    for j in base:
        i=j['id']
        if i in seen or i==24 or not j['output']['success']:continue
        seen.add(i)
        d=make_folder(root,i,boxes)
        plan=dict(**boxes[i],items=[])
        for k in ['bare','full']:
            m=loadmol(j,k);label=tag('Base',j['slot'],k);key=exact(i,m)
            if key not in reps:
                reps[key]=label;write_sdf(m,d/(label+'.sdf'),label)
                plan['items'].append(dict(tag=label,heavy=m.GetNumAtoms()))
            rows.append(dict(id=i,slot=j['slot'],kind=k,tag=label,rep=reps[key]))
        write(d/'score_plan.json',plan)
        if len(seen)==10:break
    assert len(seen)==10 and len(rows)==20
    submit(root,seen,[])
    for j in rows:
        a=previous_results(j['id'])[j['tag']]
        b=read(root/'scoring'/f"P{j['id']:03}/result.json")['results'][j['rep']]
        assert a['status']==b['status']=='OK'
        for st,label in [('before','score'),('after','min')]:
            j[label+'_archive']=a[st][0];j[label+'_rerun']=b[st][0]
            j[label+'_err']=abs(a[st][0]-b[st][0])
    diff=max(r[k+'_err'] for r in rows for k in ['score','min'])
    write('SCORE_REGRESSION.json',dict(verified=diff==0.,slots=10,checks=rows,max_abs=diff,unique_inputs=len(reps)))
    assert diff==0.,diff
def build(data,pks,boxes):
    table,checks=read_table()
    visits={};aliases={};reg={};when=[];dock=[];tasks=[];size=Counter()
    u=[set(),set()]
    for name in ['train.csv.gz','geom_train_tokens.csv.gz']:
        with gzip.open(A/name,'rt') as f:
            for row in csv.DictReader(f):
                u[0].add(row['inchi14']);u[1].add(row['scaffold'])
    info=old(O,'VINA_INPUTS.json')['training_union']
    assert len(u[0])==info['inchi14'] and len(u[1])==info['murcko']
    oldchem={(v['id'],v['tag']):v for v in lines(O/'MOLECULES.jsonl') if v['method'] in ('native',NAME)}
    with gzip.open(R/'GENERATED_WORLD.sdf.gz','wt') as text,Chem.SDWriter(text) as wr,(R/'MOLECULES.jsonl').open('w') as mf:
        for i in range(100):
            h=checks[i]['pocket']
            ref=native(i,table[i],checks[i])
            refinfo=chem(ref,u)
            assert refinfo[0]['inchi14']==oldchem[i,'native']['values']['inchi14']
            emit(mf,oldchem[i,'native'])
            folder=make_folder(ROOT,i,boxes)
            plan=dict(**boxes[i],items=[])
            tags=[]
            for a in ARMS:
                for j in data[a][10*i:10*i+10]:
                    assert j['id']==i and j['pocket']==h
                    for k in ['bare','full']:
                        if not (j['output']['bare_success'] if k=='bare' else j['output']['success']):continue
                        m=loadmol(j,k);lab=tag(a,j['slot'],k);key=exact(i,m)
                        m.SetProp('_Name',lab)
                        if a!='Base':wr.write(m)
                        val=chem(m,u,refinfo)[0]
                        if a=='Base':
                            archived=oldchem[i,lab]['values']
                            assert val==archived,(i,lab,'baseline chemistry discrepancy')
                        emit(mf,dict(id=i,method=a,kind=k,tag=lab,slot=j['slot'],seed=j['seed'],values=val))
                        visits[i,lab]=(j,k,m);tags.append(lab)
                        if i==24:continue
                        reg.setdefault(key,dict(i=i,rep=lab,local=None,dock=None,full=False))
                        q=reg[key]
                        if k=='full':q['full']=True
                        if a=='Base':
                            q['local']=q['local'] or lab
                            if k=='full':q['dock']=q['dock'] or lab
                        aliases[i,lab]=key
            if i==24:continue
            for key in dict.fromkeys(aliases[i,v] for v in tags):
                v=reg[key];lab=v['rep'];row,kind,m=visits[i,lab]
                if v['local'] is None:
                    write_sdf(m,folder/(lab+'.sdf'),lab)
                    plan['items'].append(dict(tag=lab,heavy=m.GetNumAtoms()))
                if v['full'] and v['dock'] is None:
                    if v['local'] is not None:
                        shutil.copyfile(SRC_SCORE/f'P{i:03}'/(v['local']+'.pdbqt'),folder/(lab+'.pdbqt'))
                    dock.append([i,lab])
            if plan['items']:tasks.append(i)
            write(folder/'score_plan.json',plan)
    # Heavy ligands first; this changes only scheduling. Each global job constructs its own fixed-seed engine.
    dock.sort(key=lambda x:(-visits[tuple(x)][2].GetNumAtoms(),x))
    assert len(set(map(tuple,dock)))==len(dock)
    write('SCORE_PLAN.json',dict(logical_visits=len(visits),valid_unique=len(reg),new_local=sum(x['local'] is None for x in reg.values()),
        unique_global=len(dock),local_ids=tasks,dock=dock,
        exact_key='receptor ID, isomeric SMILES, atom elements / charge / isotope and full unrounded world coordinates, all bonds, independent of order',
        aliases=[dict(id=i,tag=lab,sha256=k) for (i,lab),k in aliases.items()],registry=reg))
    return visits,reg,aliases,tasks,dock

@lru_cache(100)
def calculated(i):return read(ROOT/'scoring'/f'P{i:03}/result.json')['results']
def recheck_opt(row,local,src,m,pk,j,sol,writer):
    # Recover the original atom order when an identical structure used a different indexing.
    table={atom:k for k,atom in enumerate(ordered(src))}
    order=[table[atom] for atom in ordered(m)]
    opt=np.asarray(local['optimized'],np.float32)[order]
    assert opt.shape==(m.GetNumAtoms(),3) and np.isfinite(opt).all()
    obj=normalize_stereo(conformer(m,opt));obj.SetProp('_Name',f"P{j['id']:03}_"+row['tag']);writer.write(obj)
    orig=recheck(m.GetConformer().GetPositions().astype('f4'),m,pk,j,sol)
    check=recheck(opt,obj,pk,j,sol)
    same=stereo_key(obj)==stereo_key(m)
    row.update(score=local['before'][0],min=local['after'][0],before_terms=local['before'],after_terms=local['after'],
        raw_check=orig,optimized_check=check,optimized_valid=bool(same and check['pass_geometry']),unchanged_stereo=same,
        atom_to_pdbqt=[local['index_to_pdbqt_serial'][k] for k in order])
def collect(visits,reg,aliases,pks,sol):
    counts=defaultdict(Counter)
    native_scores=[];prev={}
    for x in lines(O/'VINA_DETAILS.jsonl.gz'):
        if x['method']=='native':native_scores.append(x)
        if x['method']==NAME:prev[x['id'],x['tag']]=x
    assert len(native_scores)==100 and len(prev)==1654
    def save(f,q):
        seen=counts[q['method']+'.'+q['kind']];seen['n']+=1
        for v in ['score','min','dock']:
            if q[v] is not None:
                assert math.isfinite(q[v]);seen[v]+=1
            if q['id']==24:assert q[v] is None
        if q['kind']=='bare':assert q['dock'] is None
        emit(f,q)
    with gzip.open(R/'VINA_MIN_WORLD.sdf.gz','wt') as fo,Chem.SDWriter(fo) as wr,gzip.open(R/'VINA_DETAILS.jsonl.gz','wt') as f:
        for q in native_scores:save(f,q)
        for (i,lab),(j,k,m) in visits.items():
            if j['method']=='Base':
                q=prev[i,lab];q.update(method='Base',origin='sealed v6-5')
                save(f,q);continue
            r=dict(id=i,tag=lab,kind=k,method=j['method'],slot=j['slot'],seed=j['seed'],added=j['output']['added'],score=None,min=None,dock=None)
            if i==24:
                r.update(status='SKIPPED',reason='ID 24 Meeko receptor failure in v6-5')
                save(f,r);continue
            key=aliases[i,lab];rec=reg[key];rep=rec['rep']
            local=previous_results(i)[rec['local']] if rec['local'] else calculated(i)[rep]
            r.update(status=local['status'],exact_sha=key,local_source=rec['local'] or rep)
            if local['status']=='OK':
                recheck_opt(r,local,visits[i,rec['local'] or rep][2],m,pks[j['pocket']],j,sol,wr)
            else:r.update(reason=local['reason'])
            if k=='full':
                if rec['dock']:
                    archived=prev[i,rec['dock']]
                    r.update(dock=archived['dock'],dock_source=rec['dock'],dock_pose_sha=archived['dock_pose_sha'],dock_terms=archived['dock_terms'])
                else:
                    folder=ROOT/'scoring'/f'P{i:03}'
                    dock=read(folder/(rep+'.dock.json'))
                    if dock['status']=='OK':
                        assert sha(folder/(rep+'.poses.pdbqt'))==dock['pose_sha'] and sha(folder/(rep+'.pdbqt'))==dock['input_sha']
                        r.update(dock=dock['dock'],dock_source=rep,dock_pose_sha=dock['pose_sha'],dock_terms=dock['energies'][0])
                    else:r.update(dock_reason=dock['reason'])
            save(f,r)
    write('SCORE_DONE.json',dict(counts=counts,details=sha(R/'VINA_DETAILS.jsonl.gz'),molecules=sha(R/'MOLECULES.jsonl'),
        worker=read(ROOT/'scoring/done.json'),world=sha(R/'GENERATED_WORLD.sdf.gz'),optimized=sha(R/'VINA_MIN_WORLD.sdf.gz')))
def load_rows():
    assert sha(R/'TASKS.jsonl')==read('FORCE_CHECK.json')['tasks_sha']
    rows={a:[] for a in ARMS}
    for j in lines(R/'TASKS.jsonl'):rows[j['method']].append(j)
    for a,g in rows.items():assert [j['slot'] for j in g]==list(range(1000))
    return rows
def run():
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_initialized()
    assert read('FROZEN_AFTER.json')['verified'] and read('FORCE_CHECK.json')['passed']
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data=load_rows()
    sol,pks=initialize()
    state('2','核验 99 个有效受体与封存基线，10 槽 Score/Min 原位复算')
    boxes=verify_and_setup(pks)
    base_check(data['Base'],boxes)
    state('2','Base 回归通过，计算药化和新颖度，识别严格相同的结构')
    visits,reg,aliases,tasks,dock=build(data,pks,boxes)
    state('2',f'独立 CPU 评分，新增 {len(dock)} 个 Dock 任务')
    submit(ROOT,tasks,dock)
    state('2','映射回原槽位，逐分子复查优化后的几何、碰撞、立体')
    collect(visits,reg,aliases,pks,sol)
    assert not torch.cuda.is_initialized()
    state('2','三个分组的 CPU 评分与世界坐标输出已完成')
if __name__=='__main__':stop('2评分',run)
