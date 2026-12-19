"""Stage 3. No 3D inference, test-dev payload, or proposal feedback into training."""
from base4 import *
from gpu4 import gpu
from train4 import restore
from data4 import Store,DataSet,data_rows
from metrics4 import splits
from draw4 import Generator,Empirical,proposal_seed,reject_class
from stats4 import describe_bags,avg,dist,paired,compare_free
from witness4 import Solver
from lock4 import source_lock
from collections import Counter,defaultdict
import gzip, time, torch, multiprocessing as mp, numpy as np
ARMS=('Proposer_A','Proposer_B')
CONDITIONS=('Real','Null','Donor')
PINNED=['CONFIG.json','ARTIFACTS_STAGE0.sha256','INPUT_LOCK.json','POCKET_SPLIT_AUDIT.json','EXPOSURE_AUDIT.json',
    'VOCAB_AUDIT.json','WITNESS_TESTS.json','TRAIN_NORMALIZATION.json','UNIT_TESTS.json','CACHE_development.json',
    'RESUME_AUDIT.json','BACKEND_LOCK.json','BACKEND_SMOKE_TEST.json','SMOKE_PLAN.json','STREAMS.json',
    'batch_streams.npz','core_static.npz','vocabulary.csv.gz','TEST_REFERENCES.json','train.csv.gz','val_select.csv.gz',
    'test_dev.csv.gz','val_references.csv.gz','val_select_DONORS.json','FEATURE_PROBE_RESULTS.json','FEATURE_SELECTION.json',
    'TRAINING_RESULTS.json','TEST_B_POCKET_ABLATION.json','OFFLINE_RESULTS.json','CALIBRATION.json','SAMPLING_PROTOCOL.json',
    'RESUME_CODE.sha256','EVAL_CODE.sha256']

def solve_one(bag):return _solver(bag,_budget)
def warm(_):
    assert not torch.cuda.is_initialized()
    return len(_solver.keys)
class CPUChecks:
    def __init__(self,pool):
        self.pool=pool;self.cache={}
    def solve(self,bags):
        miss=list(dict.fromkeys(b for b in bags if b not in self.cache))
        rows=self.pool.map(solve_one,miss,chunksize=12)
        for k,row in zip(miss,rows,strict=True):
            assert row['status'] in ('feasible','budget_exceeded','proven_infeasible')
            self.cache[k]=row
        seen=set()
        results=[]
        missing=set(miss)
        for b in bags:
            cached=b not in missing or b in seen
            seen.add(b)
            results.append(dict(self.cache[b],memoized=cached))
        return results

def tasks(gen,condition,temp,hs,cfg,cpu,name):
    jobs=[(h,int(s)) for h in hs for s in cfg['case_seeds']]
    active=jobs
    result={job:[] for job in jobs}
    for attempt in range(cfg['retries']):
        if not active:break
        next_try=[]
        for i in range(0,len(active),1536):
            group=active[i:i+1536]
            t0=time.perf_counter()
            bags=[]
            for j in range(0,len(group),128):
                b=gen.sample(group[j:j+128],condition,temp,attempt)
                bags.extend(b)
            draw=(time.perf_counter()-t0)/len(group)
            checks=cpu.solve(bags)
            for job,bag,z in zip(group,bags,checks,strict=True):
                result[job].append(dict(attempt=attempt+1,proposal_seed=proposal_seed(*job,attempt),bag=bag,
                                draw_batch_mean_s=draw,rejection=reject_class(z),**z))
                if z['status']!='feasible':next_try.append(job)
        active=next_try
        state('3',f'{name} 第 {attempt+1} 轮，余下未通过静态检查的任务 {len(active)} / {len(jobs)}')
    path=R/'validation_draws'/(name+'.jsonl.gz')
    with gzip.GzipFile(str(path),mode='xb',mtime=0,compresslevel=5) as f:
        for (h,s),xs in result.items():
            assert xs and all(t['rejection'] for t in xs[:-1])
            assert xs[-1]['status']=='feasible' or len(xs)==cfg['retries']
            f.write((json.dumps(dict(pocket=h,seed=s,attempts=xs),separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n').encode())
    return result,dict(path=str(path.relative_to(R)),sha256=sha(path),bytes=path.stat().st_size)
def evaluate(res,refs,heavy,known):
    summary={};units={}
    for split,ref in refs.items():
        vals=[(h,z) for (h,k),z in res.items() if h in ref]
        assert len(vals)==3*len(ref)
        first=defaultdict(list);passed=defaultdict(list)
        retries=[];why=Counter();status=Counter()
        for h,z in vals:
            first[h].append(z[0]['bag'])
            if z[-1]['status']=='feasible':passed[h].append(z[-1]['bag'])
            retries.append(len(z)-1)
            status.update(t['status'] for t in z)
            why.update(t['reason'] for t in z if t['status']!='feasible')
        one=sum(z[0]['status']=='feasible' for h,z in vals)
        accepted=sum(map(len,passed.values()))
        f,a=describe_bags(first,ref,heavy,known)
        p,b=describe_bags(passed,ref,heavy,known)
        summary[split]=dict(slots=len(vals),pockets=len(ref),first_ok=one,first_rate=one/len(vals),accepted=accepted,
            accepted_rate=accepted/len(vals),proposals=sum(retries)+len(vals),retries_hist=Counter(retries),
            retries=dist(retries),solver_status=status,reasons=why,first=f,accepted_bags=p)
        units[split]={'first':a,'accepted_bags':b}
    return summary,units

def paired_data(record):
    p=R/record['paired'];assert sha(p)==record['paired_sha']
    with gzip.open(p,'rt') as f:return json.load(f)
def test_b(records,free,units):
    summary=dict(n_bootstrap=2000,seed=642011,unit='sorted pocket clusters, keep all parents and three seeds, same resamples',
       delta='Null or Donor minus Real for all statistics. NLL is lower better. Paired free comparisons use common pockets.',
       probe={},formal={})
    for group,items in [('probe',read('FEATURE_PROBE_RESULTS.json')),('formal',records)]:
        for name,record in items.items():
            pairs=paired_data(record)
            methods={}
            for split,real in pairs['Real'].items():
                x={'NLL':{mode:record['metrics'][mode][split] for mode in CONDITIONS}}
                for cond in CONDITIONS[1:]:
                    item=dict(NLL=paired(pairs[cond][split],real))
                    if group=='formal':
                        for endpoint in ['first','accepted_bags']:
                            item[endpoint]=compare_free(units[name][cond][split][endpoint],units[name]['Real'][split][endpoint])
                    x[cond+'_minus_Real']=item
                if group=='formal':x['sampling']={c:free[name][c][split] for c in CONDITIONS}
                methods[split]=x
            summary[group][name]=methods
    a,b=[paired_data(records[tag])['Real'] for tag in ARMS]
    summary['B_minus_A_Real_NLL']={s:paired(b[s],a[s]) for s in a}
    return summary
def make_refs(ds):
    refs={}
    for which,mask in splits(ds).items():
        d=defaultdict(dict)
        for j in np.argsort(ds.ids[...],kind='stable'):
            if mask[j]:d[ds.pockets[j]].setdefault(ds.parents[j],ds.bags[j])
        refs[which]={h:list(v.values()) for h,v in d.items()}
    return refs
def preference(x):
    m=x['all']
    return (-m['first_ok'],m['first']['metrics']['heavy_MAE'],-m['first']['metrics']['diversity'],abs(x['temperature']-1.))

def run():
    global _solver,_budget
    assert (R/'logs/train4.exit').read_text().strip()=='0' and not (R/'FINAL_SELECTION.json').exists()
    assert read('UNIT_TESTS.json')['passed'] and assets()==read('INPUT_LOCK.json')
    assert read('BACKEND_LOCK.json')['hashes']==source_lock()
    assert not (BIG/'test_dev').exists()
    cfg=read('CONFIG.json')
    records={k:read('TRAINING_RESULTS.json')[k] for k in ARMS}
    winner=ARMS[1] if records[ARMS[1]]['score']<records[ARMS[0]]['score']-1e-6 else ARMS[0]
    chosen=records[winner]['best']
    pre=read('SAMPLING_PROTOCOL.json')
    assert cfg['case_seeds']==[14317,28109,46703] and cfg['retries']==8 and cfg['top_p']==.9
    assert pre['eval_T']==1. and pre['calibrate_only']=='winner.Real'
    state('3',f'按真实口袋宏平均 NLL 锁定 {winner}，开始选模集离线评测')
    val=DataSet('val_select');train=DataSet('train')
    refs=make_refs(val);hs=sorted(refs['all'])
    known=set(train.bags)|{tuple(map(int,x['bag'].split())) for x in data_rows('geom_train')}
    assert len(hs)==5103 and len(refs['double_unseen'])==2361
    emp=Empirical(train);store=Store()
    _solver=Solver();_budget=cfg['search_limit']
    assert not torch.cuda.is_initialized()
    # Workers are forked before GPU initialization. Only the parent ever calls CUDA.
    with mp.get_context('fork').Pool(8) as pool:
        assert pool.map(warm,range(8))==[2183]*8
        cpu=CPUChecks(pool)
        dev=gpu('offline')
        out=R/'validation_draws';out.mkdir()
        units={};free={};logs={};cal=[]
        def one(gen,cond,temp,label):
            result,log=tasks(gen,cond,temp,hs,cfg,cpu,label)
            logs[label]=log
            return evaluate(result,refs,val.cores,known)
        for arm in ARMS:
            model=restore(arm,dev,records[arm]['best']['sha256'])
            generator=Generator(model,store,dev,cfg)
            units[arm]={};free[arm]={}
            for cond in CONDITIONS:
                tab,u=one(generator,cond,1.,arm+'_'+cond)
                free[arm][cond]=tab;units[arm][cond]=u
            if arm==winner:
                for t in cfg['temperatures']:
                    if t==1.:tab=free[arm]['Real']
                    else:tab,_=one(generator,'Real',t,arm+'_Real_'+str(t))
                    cal.append(dict(temperature=t,**tab))
            del generator,model
        baseline,_=one(emp,'Empirical',None,'Empirical')
        free['Empirical']=dict(**emp.info,samples=baseline)
        checked=len(cpu.cache)
    result=test_b(records,free,units)
    write('TEST_B_POCKET_ABLATION.json',result)
    write('OFFLINE_RESULTS.json',dict(training=records,empirical=emp.info,free=free,logs=logs,known_bags=len(known),
             unique_checks=checked,policy=pre))
    choice=min(cal,key=preference)
    temp=choice['temperature']
    write('CALIBRATION.json',dict(arm=winner,grid=cal,rule=cfg['temperature_order'],selected=temp))
    assert read('INPUT_LOCK.json')==assets() and sha(R/chosen['file'])==chosen['sha256']
    pinned=PINNED+[k+'_tokens.csv.gz' for k in ('train','val_select','geom_train','geom_val')]
    pinned += [record['best']['file'] for record in (list(records.values())+[read('TRAINING_RESULTS.json')['GEOM']])]
    pinned += [line.split('  ',1)[1] for line in (R/'EVAL_CODE.sha256').read_text().splitlines()]
    locked=dict(features=read('FEATURE_SELECTION.json')['input'],recipe=winner,checkpoint=chosen,
        criterion=cfg['choice'],macro={k:v['score'] for k,v in records.items()},temperature=temp,top_p=cfg['top_p'],
        order=cfg['order'],layout_limit=cfg['layout_limit'],solver_limit=_budget,N=[2,10],retries=8,
        donor=cfg['donor'],seeds=cfg['case_seeds'],streams=cfg['random_streams'],gates=cfg['gate'],cases=cfg['cases'],
        sources={k:sha(R/k) for k in pinned},sampler=pre,task_count=360,stage3_unsealed=False)
    write('FINAL_SELECTION.json',locked)
    write('FINAL_SELECTION.sha256',sha(R/'FINAL_SELECTION.json')+'  FINAL_SELECTION.json\n')
    state('3',f'封存 {winner} 与 T={temp:.2f}，截至此处未提取 test_dev 口袋特征')
if __name__=='__main__':execute('3',run)
