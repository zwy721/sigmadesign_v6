"""CPU scoring and post-selection edits. No access to unsealed test inputs."""
from common6 import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor,as_completed
from rdkit import Chem
from functools import lru_cache
from lock4 import VINA
from score4 import recheck,protein_xyz,getmol,normalize_stereo,stereo_key,conformer,Pockets
import torch
from deco6 import run_dec
from force6 import radii,elements,soft

MODELS=ARMS+DECO
CPUENV=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run_cpu(folder,script,log,*args):
    with (folder/log).open('w') as f:
        subprocess.run([str(VINA/'python'),'-B',str(script),str(folder),*args],cwd=folder,env=CPUENV,
                       stdout=f,stderr=subprocess.STDOUT,check=True)
def score_target(folder):
    if not (folder/'done').exists():
        assert not (folder/'result.json').exists()
        run_cpu(folder,E/'code/vina_worker4.py','worker.log')
        (folder/'done').write_text(sha(folder/'result.json'))
    assert (folder/'done').read_text()==sha(folder/'result.json')
    q=read(folder/'result.json')
    assert q['vina']=='1.2.5' and q['meeko']=='0.7.1'
    return q
def dock_target(folder,tag):
    dst=folder/'dock'/tag
    if not (dst/'done').exists():
        run_cpu(folder,R/'code/dock6.py',tag+'.dock.log',tag)
        (dst/'done').write_text(sha(dst/'result.json'))
    assert sha(dst/'result.json')==(dst/'done').read_text()
    return read(dst/'result.json')
def batch(name,items,fn,workers):
    results={}
    if not items:return results
    st=time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fn,*args):key for key,args in items.items()}
        try:
            for f in as_completed(futures):
                results[futures[f]]=f.result()
                if len(results)%10==0 or len(results)==len(items):
                    state('评分',f'{name} 已完成 {len(results)}/{len(items)}，用时 {time.monotonic()-st:.1f} 秒')
        finally:
            for f in futures:f.cancel()
    return results
def valid(j,k):
    return bool(j['output']['success'] if k=='full' else j['output']['bare_success'] and j['output']['valid_bare'])
def raw_file(path,h):
    s=sha(path)
    if h:assert h==s
    return s
def packed_text(m):
    x=normalize_stereo(m);x.SetProp('_Name','')
    return Chem.MolToMolBlock(x)
def regate(x,m,pk,j,sol):
    allp,_=protein_xyz(pk)
    g=soft(torch.from_numpy(x),torch.from_numpy(allp),radii(elements(m)),radii(pk['element']))
    return {**recheck(x,m,pk,j,sol),**g}
def sealed_q(q,m,j,h):
    if q['status']!='OK':return dict(status='NA',reason=q['reason'])
    xyz=np.asarray(q['optimized'],dtype=np.float32)
    assert xyz.shape==(m.GetNumAtoms(),3) and np.isfinite(xyz).all()
    orig=normalize_stereo(m)
    opt=normalize_stereo(conformer(orig,xyz))
    check=regate(xyz,opt,pks[h],j,sol)
    raw=regate(orig.GetConformer().GetPositions().astype('f4'),orig,pks[h],j,sol)
    same=stereo_key(orig)==stereo_key(opt)
    return dict(status='OK',Score=q['before'][0],Min=q['after'][0],Score_terms=q['before'],Min_terms=q['after'],
        unchanged_stereo=same,optimized_valid=bool(same and check['pass_geometry']),optimized_check=check,raw_check=raw,
        mapping=q['index_to_pdbqt_serial'],xyz_opt=xyz.tolist())
class Registry:
    def __init__(self,pks):
        self.lookup={};self.by_mol={};self.registry={};self.score={};self.pool=[];self.pks=pks
        self.locks={}
    def planning(self,jobs,stage):
        tasks={};roster=defaultdict(list)
        for j in jobs:roster[j['pocket']].append(j)
        for i,h in enumerate(self.pks):
            base=DEV/'scoring'/f'protein_{i:02}'
            folder=BIG/stage/f'protein_{i:02}';folder.mkdir(exist_ok=True,parents=True)
            control=read(base/'score_plan.json')
            assert control['protein']['input_sha']==h
            p,mask=protein_xyz(self.pks[h]);p=p[mask]
            assert np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist()==control['size']
            assert ((p.max(0)+p.min(0))*.5).tolist()==control['center']
            inputs={n:raw_file(base/n,control['protein']['prepared_pdb_sha'] if n=='protein.pdb' else '') for n in ('score_plan.json','protein.pdb','native.sdf')}
            self.locks[h]=inputs
            shutil.copyfile(base/'protein.pdb',folder/'protein.pdb')
            todo=[]
            if stage=='score1':
                m=Chem.MolFromMolFile(str(base/'native.sdf'),sanitize=True,removeHs=False,strictParsing=True)
                assert m is not None
                todo.append(('native',m,None,'native'))
            for j in roster[h]:
                for k in ['bare','full']:
                    if valid(j,k):todo.append((j['arm']+'_'+str(j['slot'])+'_'+k,getmol(j,k),j,k))
            control['items']=[]
            for tag,m,j,k in todo:
                if j is None:key=('native',i,k)
                else:key=(j['arm'],j['slot'],k)
                # Exact reuse only for the same receptor and byte-identical serialized ligand (except title).
                token=(h,hashlib.sha256(packed_text(m).encode()).hexdigest())
                rep=self.by_mol.setdefault(token,key)
                self.lookup[key]=rep
                self.registry[key]=(m,j,h)
                if rep!=key:continue
                mol=normalize_stereo(m);mol.SetProp('_Name',tag)
                path=folder/(tag+'.sdf')
                if j is None:shutil.copyfile(base/'native.sdf',path)
                else:
                    with Chem.SDWriter(str(path)) as w:w.write(mol)
                control['items'].append(dict(tag=tag,heavy=mol.GetNumHeavyAtoms()))
                self.score[key]=(folder,tag)
            if not control['items']:continue
            if (folder/'done').exists():assert read(folder/'score_plan.json')==control
            write(folder/'score_plan.json',control)
            tasks[folder]=(folder,)
        return tasks
    def measure(self,jobs,stage):
        tasks=self.planning(jobs,stage)
        results=batch(stage+' 受体',tasks,score_target,16)
        self.raw=getattr(self,'raw',{})
        for key,(folder,tag) in self.score.items():
            if folder not in results:continue
            r=results[folder]
            if r['status']=='OK':
                self.raw[key]=r['results'][tag]
                if folder.parent.name=='score2':
                    other=BIG/'score1'/folder.name/'receptor.pdbqt'
                    if other.exists():assert sha(other)==sha(folder/'receptor.pdbqt')
            else:self.raw[key]=dict(status='NA',reason=r['reason'])
        self.final=getattr(self,'final',{})
        for key,rep in self.lookup.items():
            if key in self.final:continue
            m,j,h=self.registry[key]
            # Restore virtual directions per task even if the physical ligand was scored once.
            q=sealed_q(self.raw[rep],m,j,h)
            arm,slot,k=key
            q.update(pocket=h,arm=arm,slot=slot if arm!='native' else None,kind=k,reused_from=list(rep) if key!=rep else None)
            self.final[key]=q
            self.pool.append(q)
        write('SCORE_INPUTS.json',self.locks)
        write_gz(R/('scores_'+stage+'.jsonl.gz'),self.pool)
    def dock(self,winner):
        tasks={}
        for key,rep in self.lookup.items():
            arm,slot,k=key
            if (arm=='native' or (arm in ('Base',winner) and k=='full')) and self.final[key]['status']=='OK':
                tasks[rep]=self.score[rep]
        state('3',f'Vina Dock 开始，{len(tasks)} 个不同的原位配体与口袋输入')
        result=batch('Dock',tasks,dock_target,32)
        for key,rep in self.lookup.items():
            arm,slot,k=key
            if not (arm=='native' or (arm in ('Base',winner) and k=='full')):continue
            q=self.final[key]
            dock=result.get(rep,dict(status='NA',reason=q.get('reason','missing input')))
            q['Dock']=dock.get('best');q['dock_run']=dock
        write_gz(R/'SCORE_DETAILS.jsonl.gz',self.pool)
def write_gz(path,rows):
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as f:
        for r in rows:f.write((json.dumps(r,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item(),allow_nan=False)+'\n').encode())
def select(jobs,db):
    hist={(x['slot'],x['kind']):x for x in old(E,'scoring/details.json') if x['method']=='Proposer-Real'}
    table={}
    for arm in ARMS:
        g=[j for j in jobs if j['arm']==arm and j['output']['success']]
        d=[db[arm,j['slot'],'full'] for j in g]
        ok=[v for v in d if v['status']=='OK']
        table[arm]=dict(n=len(g),scoreable=len(ok),**{k:float(np.mean([v[k] for v in ok])) for k in ('Score','Min')})
    err={stage:[] for stage in ['Score','Min']}
    for (slot,k),q in hist.items():
        r=db['Base',slot,k]
        if r['status']=='OK':
            err['Score'].append(abs(q['before'][0]-r['Score']))
            err['Min'].append(abs(q['after'][0]-r['Min']))
    base=table['Base'];assert base['n']==76
    for arm,v in table.items():
        v['eligible']=v['n']>=base['n'] and v['Min']<=base['Min']
    winner=min((arm for arm in ARMS if table[arm]['eligible']),key=lambda a:(table[a]['Score'],table[a]['Min'],ARMS.index(a)))
    return dict(winner=winner,stage1=table,rule=read('CONFIG.json')['selection'],decoration='D0',scoreable_differences_vs_archive={k:dict(n=len(v),max_abs=max(v,default=None)) for k,v in err.items()},
          decision_inputs={k:sha(R/k) for k in ('CONFIG.json','STAGE1.jsonl','scores_score1.jsonl.gz')})
def run():
    global sol,pks
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_initialized()
    torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    assert read('UNIT_TESTS.json')['passed'] and read('FROZEN_AFTER.json')['steps_trained']==0
    assert lock()==read('INPUT_LOCK.json')
    runtime();sol=solver()
    source=Pockets(final=True)
    pks={d['pocket']:source.get(d['pocket']) for d in a_read('TEST_REFERENCES.json')}
    assert len(pks)==30
    jobs=lines(R/'STAGE1.jsonl')
    expected=[(j['slot'],j['pocket'],j['seed'],a) for j in get_tasks() for a in ARMS]
    assert [(j['slot'],j['pocket'],j['seed'],j['arm']) for j in jobs]==expected
    db=Registry(pks)
    state('1分选','复核 30 个开发受体，计算五组门控通过结果的 Score 与 Min')
    db.measure(jobs,'score1')
    selection=select(jobs,db.final)
    if (R/'STAGE1_SELECTION.json').exists():assert selection==read('STAGE1_SELECTION.json')
    write('STAGE1_SELECTION.json',selection)
    win=selection['winner']
    state('2',f'已锁定 {win}，仅改变新增原子的蛋白距离门控')
    rows=run_dec(jobs,pks,win)
    with (R/'TASKS.jsonl').open('w') as f:
        for j in jobs+rows:emit(f,j)
    db.measure(rows,'score2')
    db.dock(win)
    assert not torch.cuda.is_initialized()
    state('3','Score、Min、Dock 与局部优化后复查均已结束')
if __name__=='__main__':stop('1分选/2/3',run)
