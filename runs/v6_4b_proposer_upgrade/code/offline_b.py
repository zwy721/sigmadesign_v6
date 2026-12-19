"""Offline evaluation and preregistered selection with no path to held-out features."""
from common_b import (R,A,OLD,RECIPES,SEAL,read,write,sha,locks,bind,assets,oldread,execute,
    state,manifest,now,Blocked)
from data4 import Store,DataSet,data_rows
from gpu4 import gpu
from recipe_b import model
from metrics_b import measure,splits,nll_stats,free_stats,collect_values,contrast
from draw4 import Generator
from lock4 import source_lock
from witness_b import Solver
from itertools import combinations
import offline4 as prev
import multiprocessing as mp
import torch,json,gzip,subprocess
ARMS=[OLD]+RECIPES
MODES=['Real','Null','Donor']
SETS=['all','double_unseen']

def snapshot():
    for n in ('TRAIN_CODE','EVAL_CODE'):
        subprocess.run(['sha256sum','--quiet','-c',n+'.sha256'],cwd=R,check=True)
    for n in ('SAMPLING_PROTOCOL.json','BACKEND_SMOKE_TEST.json'):
        assert manifest()[n]==sha(A/n)
    assert read('INPUT_LOCK.json')['assets']==assets()
    assert oldread('BACKEND_LOCK.json')['hashes']==source_lock()
    assert sha(R/'code/witness_b.py')==read('CONFIG.json')['solver_sha']

def choose(results,stats,cfg):
    rule=cfg['rule']
    scores={}
    for name in ARMS:
        tab=stats[name]['double_unseen']
        delta={mode:contrast(tab[mode],tab['Real'])['macro'] for mode in MODES[1:]}
        ok=(delta['Null']['value']>rule['gap_null'] and delta['Donor']['value']>rule['gap_donor']
            and all(d['ci95'][0]>rule['ci_lower_strict'] for d in delta.values()))
        scores[name]=dict(reference_only=name==OLD,eligible=ok,gaps=delta,
          **{s:results[name]['metrics']['Real'][s]['macro'] for s in SETS})
    eligible=[k for k in RECIPES if scores[k]['eligible']]
    near=[];winner=None
    if eligible:
        low=min(scores[k]['double_unseen'] for k in eligible)
        near=[k for k in eligible if scores[k]['double_unseen']-low<=rule['tolerance']]
        winner=min(near,key=lambda k:(scores[k]['all'],scores[k]['double_unseen'],k))
    write('RECIPE_SELECTION.json',dict(time=now(),rule=rule,scores=scores,shortlist=near,winner=winner))
    if winner is None:raise Blocked('No new recipe meets both double_unseen conditioning gates. No test release.')
    return winner

@torch.no_grad()
def teacher(tags,val,store,dev,cfg):
    from train4 import param_digest
    results={};stats={}
    baseline=oldread('TRAINING_RESULTS.json')[OLD]
    with gzip.open(A/'paired_Proposer_B.json.gz','rt') as f:historical=json.load(f)
    for tag in ARMS:
        rec=baseline if tag==OLD else tags[tag]
        # Preserve train4.evaluate_best dispatch. Disabling the parameter flags
        # changes the linear operator on expanded, zero-stride null memory.
        net=model(dev,tag,rec['best']['sha256'])
        assert not net.training and not torch.is_grad_enabled()
        assert all(p.requires_grad and p.grad is None for p in net.parameters())
        detail={};table={};stats[tag]={s:{} for s in SETS}
        for mode in MODES:
            tab,macro,records=measure(net,val,store,dev,16,mode)
            if tag==OLD:
                assert macro==historical[mode],('baseline per-pocket discrepancy',mode)
                assert tab==baseline['metrics'][mode],('baseline metrics discrepancy',mode)
            elif mode=='Real':
                assert tab['double_unseen']['macro']==rec['best']['score'] and tab['all']['macro']==rec['best']['all']
            table[mode]={s:tab[s] for s in SETS}
            detail[mode]=dict(macro={s:macro[s] for s in SETS},records=records.tolist())
            for s in SETS:
                vals=nll_stats(val,splits(val)[s],macro[s],records)
                assert all(abs(t[0]-tab[s][k])<1e-10 for k,t in vals.items())
                stats[tag][s][mode]=vals
        assert all(p.grad is None for p in net.parameters())
        assert param_digest(net)==rec['best']['digest']
        out=R/('paired_'+tag+'.json.gz')
        with gzip.GzipFile(str(out),mode='xb',mtime=0) as f:
            f.write(json.dumps(detail,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
        results[tag]=dict(metrics=table,paired_sha=sha(out),paired=out.name,best=rec['best'],
                          baseline_reproduced=True if tag==OLD else None)
        write('TEACHER_RESULTS.json',results)
        state('3-teacher',f"{tag} 精确 NLL 已核验，双未见 {table['Real']['double_unseen']['macro']:.6f}")
    return results,stats

def ablate(stats,tagset,sampling):
    contrasts={}
    for name in ARMS:
        for subset in SETS:
            for mode in MODES:
                stats[name][subset][mode].update(sampling[name][subset][mode])
    for s in SETS:
        t={k:stats[k][s] for k in ARMS}
        contrasts[s]=dict(
          values={k:{m:collect_values(t[k][m]) for m in MODES} for k in ARMS},
          minus_Real={k:{m:contrast(t[k][m],t[k]['Real']) for m in MODES[1:]} for k in ARMS},
          paired_recipes={b+'_minus_'+a:{m:contrast(t[b][m],t[a][m]) for m in MODES} for a,b in combinations(ARMS,2)})
    write('TEST_B_POCKET_ABLATION.json',dict(bootstrap=2000,seed=642011,
        unit='resample whole validation pockets in sorted order, all records, methods and 3 seeds retained',
        note='Exact teacher-forced unsmoothed NLL, first free bag at T=1, successes before/after 8 tries. CI95 percentile. Metrics in values include Top-k and Pearson r.',
        source=tagset,results=contrasts))

def calibrate(winner,grid,cfg):
    rule=cfg['temperature_rule']
    first=grid[0]['summary']['all']['first']['metrics']['heavy_MAE']
    assert grid[0]['temperature']==.85
    for entry in grid:
        all_=entry['summary']['all']
        mae=all_['first']['metrics']['heavy_MAE']
        du=entry['summary']['double_unseen']['first']['metrics']
        entry['gates']=dict(by8=all_['accepted_rate']>=rule['all_by8'],first=all_['first_rate']>=rule['all_first'],
          mae=mae<=rule['all_mae'],relative_mae=mae-first<=rule['regret'])
        entry['eligible']=all(entry['gates'].values())
        entry['score']=.5*(du['novel']+all_['first']['metrics']['diversity'])
    eligible=[x for x in grid if x['eligible']]
    pick=min(eligible,key=lambda x:(-x['score'],x['temperature']))['temperature'] if eligible else None
    write('CALIBRATION.json',dict(winner=winner,rule=rule,grid=grid,selected=pick))
    if pick is None:raise Blocked('No temperature satisfies the four validation gates. No test release.')
    return pick

def run():
    assert (R/'logs/train.exit').read_text().strip()=='0'
    assert not (R/(SEAL+'.json')).exists() and read('UNIT_TESTS.json')['passed']
    locks();snapshot();bind()
    cfg=read('CONFIG.json')
    assert cfg['case_seeds']==[14317,28109,46703] and cfg['top_p']==.9
    assert cfg['temperatures']==[.85,.95,1.,1.1]
    train=read('TRAINING_RESULTS.json')
    assert list(train)==RECIPES and all(x['updates']==10000 for x in train.values())
    assert all(x['config']==sha(R/'CONFIG.json') for x in train.values())
    protocol=oldread('SAMPLING_PROTOCOL.json')
    protocol.update(temperature_rule=cfg['temperature_rule'],
        static_eval='Same 25k search and 250k full layout budgets. Eight tries including first. Exact bag memoization on validation only. New solver for all arms.',
        recipe_gate=cfg['rule'],test_use=cfg['panel'])
    write('SAMPLING_PROTOCOL.json',protocol)
    state('3','复核四套权重，验证仅使用 val_select，旧对照逐口袋核对')
    val=DataSet('val_select')
    refs={k:v for k,v in prev.make_refs(val).items() if k in SETS}
    hs=sorted(refs['all'])
    assert len(hs)==5103 and len(refs['double_unseen'])==2361
    known={tuple(map(int,r['bag'].split())) for part in ('train','geom_train') for r in data_rows(part)}
    store=Store()
    prev._solver=Solver()
    prev._budget=cfg['search_limit']
    assert not torch.cuda.is_initialized()
    with mp.get_context('fork').Pool(12) as pool:
        assert pool.map(prev.warm,range(12))==[2183]*12
        cpu=prev.CPUChecks(pool)
        dev=gpu('offline')
        records,statistics=teacher(train,val,store,dev,cfg)
        winner=choose(records,statistics,cfg)
        state('3',f'按封存的条件增益与 NLL 规则选出 {winner}，进行组成评估')
        (R/'validation_draws').mkdir()
        free={};logs={};bootstrap={};grid=[]
        def evaluate(gen,mode,t,job):
            res,log=prev.tasks(gen,mode,t,hs,cfg,cpu,job)
            logs[job]=log
            tab,units=prev.evaluate(res,refs,val.cores,known)
            est={}
            for key in SETS:
                data=tab[key]
                est[key]=free_stats(units[key]['first'],res,cfg['case_seeds'])
                reference=dict(data['first']['metrics'],first_rate=data['first_rate'],accepted_rate=data['accepted_rate'])
                assert all(abs(v[0]-reference[k])<1.e-9 for k,v in est[key].items())
            return tab,est
        for arm in ARMS:
            net=model(dev,arm,records[arm]['best']['sha256'])
            gen=Generator(net,store,dev,cfg)
            free[arm]={};bootstrap[arm]={s:{} for s in SETS}
            for mode in MODES:
                tab,vals=evaluate(gen,mode,1.,arm+'_'+mode)
                free[arm][mode]=tab
                for s in SETS:bootstrap[arm][s][mode]=vals[s]
            del gen,net
            write('OFFLINE_RESULTS.json',dict(free=free,logs=logs,known_bags=len(known),unique_checks=len(cpu.cache)))
        ablate(statistics,records,bootstrap)
        gen=Generator(model(dev,winner,records[winner]['best']['sha256']),store,dev,cfg)
        for temp in cfg['temperatures']:
            if temp==1.:
                tab=free[winner]['Real']
                vals={s:bootstrap[winner][s]['Real'] for s in SETS}
            else:
                tab,vals=evaluate(gen,'Real',temp,winner+'_Real_'+str(temp))
            grid.append(dict(temperature=temp,summary=tab,intervals={s:collect_values(vals[s]) for s in SETS}))
        write('OFFLINE_RESULTS.json',dict(free=free,logs=logs,known_bags=len(known),unique_checks=len(cpu.cache)))
        temp=calibrate(winner,grid,cfg)
    snapshot()
    sources=['CONFIG.json','INPUT_LOCK.json','CACHE_AUDIT.json','TRAIN_CODE.sha256','EVAL_CODE.sha256',
       'STREAMS.json','batch_streams.npz','CD_WEIGHT_AUDIT.json','UNIT_TESTS.json','TRAINING_RESULTS.json',
       'TEACHER_RESULTS.json','TEST_B_POCKET_ABLATION.json','OFFLINE_RESULTS.json','RECIPE_SELECTION.json',
       'CALIBRATION.json','SAMPLING_PROTOCOL.json']+[train[k]['best']['file'] for k in RECIPES]
    solver=read('WITNESS_UPGRADE_TESTS.json')
    assert solver['development_passed'] and solver['reference'] is None
    chosen=train[winner]['best']
    assert sha(R/chosen['file'])==chosen['sha256']
    doc=dict(sealed_at=now(),eligible=True,features='EqV2',recipe=winner,checkpoint=chosen,temperature=temp,
        top_p=.90,order=cfg['order'],solver_limit=25000,layout_limit=250000,retries=8,N=cfg['N'],
        seeds=cfg['case_seeds'],sampler=protocol,streams=cfg['random_streams'],gates=cfg['gate'],cases=cfg['cases'],
        config_sha=sha(R/'CONFIG.json'),manifest=sha(A/'ARTIFACTS.sha256'),source_commit=read('INPUT_LOCK.json')['base'],
        test_locked=read('INPUT_LOCK.json')['pending_after_selection'],task_count=360,stage3_unsealed=False,
        sources={n:sha(R/n) for n in sources},frozen_backend=cfg['backend_sha'],scoring=cfg['scoring'])
    name=SEAL+'.json'
    write(name,doc)
    write(SEAL+'.sha256',sha(R/name)+'  '+name+'\n')
    state('3',f'已锁定 {winner} 和温度 {temp:.2f}，未访问 test_dev')
if __name__=='__main__':execute('3',run)
