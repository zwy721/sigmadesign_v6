"""v6-6b molecular identity, receptor preparation and original unrounded geometry."""
from guard71 import *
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

MODES=('score','min','dock')
def obj(f,root=BIG):
    p=root/f['path']
    require(p.resolve().is_relative_to(root) and sha(p)==f['sha256'],'molecule seal')
    m=normalize_stereo(Chem.Mol(p.read_bytes()))
    require(m.GetNumHeavyAtoms()==m.GetNumAtoms() and np.isfinite(m.GetConformer().GetPositions()).all(),'molecule')
    return m
def schedule(base,box,jobs):
    out=base/'scoring'
    out.mkdir(parents=True,exist_ok=True)
    local={};dock=[]
    for i,t,m in jobs:
        require(i!=24,'ID24 NA')
        d=out/f'P{i:03}'
        d.mkdir(exist_ok=True)
        b=box[str(i)]
        if not (d/'receptor.pdbqt').exists():shutil.copyfile(SRC/d.name/'receptor.pdbqt',d/'receptor.pdbqt')
        require(sha(d/'receptor.pdbqt')==b['receptor_sha'],'receptor')
        sdf=d/(t+'.sdf');write_sdf(m,sdf,t)
        local.setdefault(i,dict(**b,items=[]))['items'].append(dict(tag=t,heavy=m.GetNumAtoms(),sha=sha(sdf)))
        dock.append((-m.GetNumAtoms(),i,t))
    for i,q in local.items():
        f=out/f'P{i:03}/score_plan.json'
        if f.exists():require(read(f)==q,'job drift')
        else:write(f,q)
    plan=dict(local=sorted(local),dock=[[i,t] for n,i,t in sorted(dock)])
    if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'plan drift')
    else:write(out/'plan.json',plan)
    if not (out/'done.json').exists():
        env=dict(os.environ,MASTER=str(FIVE),CACHE5=str(base),PYTHONPATH='',CUDA_VISIBLE_DEVICES='')
        subprocess.run([str(VINA/'python'),'-B','-u',str(R/'code/dock_worker.py')],env=env,cwd=out,check=True)
    done=read(out/'done.json')
    require(done['plan_sha']==sha(out/'plan.json'),'plan receipt')
    return done
def results(out,i,t):
    d=out/f'P{i:03}'
    loc=read(d/(t+'.local.json'));dk=read(d/(t+'.dock.json'))
    if dk['status']=='OK':require(dk['input_sha']==sha(d/(t+'.pdbqt')) and dk['pose_sha']==sha(d/(t+'.poses.pdbqt')),'dock original input')
    return loc,dk
def setup():
    require(assets()==read('FROZEN_AFTER.json')['assets'] and not torch.cuda.is_initialized(),'frozen')
    for n in ('code/vina5.py','INPUT_LOCK.json','CONFIG.json'):checked(FIVE,n)
    for n,h in read(checked(A,'SCORING.json'))['settings']['detected'].items():require(sha(VINA/n)==h,'Vina environment drift')
    pk=torch.load(EXT/'proteins.pt',map_location='cpu',weights_only=True)
    return pk,boxes(pk)
def ctrl():
    state('2a','复算十个未换核通过槽的独立 Score、Min 与 Dock')
    lock=sealed()
    old,active,cores=roster()
    pk,box=setup()
    prior={r['slot']:r for r in lines(checked(O,'VINA_DETAILS.jsonl.gz')) if r['method']==BASE and r['kind']=='full'}
    ids=set();jobs=[];control={}
    for s,q in sorted(prior.items()):
        i=s//10
        if i in ids or i==24 or active[s]['use'][ACTIVE] or any(q[k] is None for k in MODES):continue
        key=lock['index']['Active'][s]
        m=obj(lock['records'][key]['ArmA_D0']['full'])
        require(exact(i,m)==q['exact_sha'],'control identity')
        t=f'C{s:04}_full';jobs.append((i,t,m));ids.add(i)
        control[t]=dict(id=i,slot=s,archive={k:q[k] for k in MODES},exact=q['exact_sha'])
        if len(ids)==10:break
    require(len(jobs)==10,'ten controls')
    done=schedule(BIG/'controls',box,jobs)
    for i,t,m in jobs:
        v=control[t]
        a,b=results(BIG/'controls/scoring',i,t)
        v['rerun']=dict(score=a['before'][0],min=a['after'][0],dock=b['dock'])
        v['diff']={k:abs(v['archive'][k]-v['rerun'][k]) for k in MODES}
    mx={k:max(v['diff'][k] for v in control.values()) for k in MODES}
    write('CONTROL.json',dict(max_abs=mx,controls=control,worker=done))
    require(max(mx.values())==0.0,'Vina regression '+str(mx))
    state('2a','十个独立复算槽三项最大绝对差均为 0')
if __name__=='__main__':protect('2a',ctrl)
