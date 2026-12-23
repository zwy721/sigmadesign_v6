"""CPU parent: global split -> all arm gates -> independent updates -> joint lock -> blind replay."""
import safety as s
from safety import *
from runtime import cards,free
from device5 import UUID
import subprocess

def preflight():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules,'premature CUDA')
    s.PHASE='train'
    test_boundary()
    a=read('SPLIT_AUDIT.json')
    check(a['device']=='CPU' and a['passed'] and not a['train_cyclic'] and not a['official_access']
          and a['max_roundtrip_A']<1.e-4 and a['ProtFrag']['records']==70498,'CPU gate')
    check(all(not any(r.values()) for r in a['intersections'].values()),'leakage')
    fixed(U1,SHA)
    fixed(W/'sets.json',a['set_digest']);fixed(W/'graphs.json',a['graph_digest'])
    fixed(W/'stream.json',a['sampling']['digest'])
    sets=read(W/'sets.json');meta=read(W/'graphs.json')
    ids=set(sets['train'])
    check(len(ids)==a['counts']['train'] and len(meta)==len(ids)+24 and digest(sets['train'])==a['train_digest'],'sets')
    check(all(k in ids for batch in read(W/'stream.json') for k in batch),'non-train key')
    for k,g in meta.items():
        check(g['path']=='pep_cache_4_12/'+k+'.pt' and 4<=g['aa']<=12 and not g['rings'],'cache')
        fixed(W/g['path'],g['sha256'])
    status('CPU_VERIFIED',counts=a['counts'])
    return a

def stopped(a):return (R/f'STOP_{a}.json').exists()
def ready(stage,a):
    return (work(a)/dict(gate='gate.json',train='decision.json',replay='done.json')[stage]).exists()
def monitor():
    curves=[];incidents=[]
    for a in ARMS:
        for f,out in [('curves.json',curves),('recoveries.json',incidents)]:
            if (work(a)/f).is_file():out.extend(read(work(a)/f))
        if ready('gate',a):incidents.extend(read(work(a)/'gate.json')['recovery'])
    write(MONITOR,''.join(json.dumps(q,allow_nan=False)+'\n' for q in sorted(curves,key=lambda q:(q['step'],q['arm']))))
    write('RECOVERY.json',dict(memory=incidents,process=read(W/'retries.json') if (W/'retries.json').exists() else []))

def dispatch(stage,arms):
    pending=[a for a in arms if not stopped(a) and not ready(stage,a)]
    running={}
    retries=read(W/'retries.json') if (W/'retries.json').exists() else []
    while pending or running:
        for i,(a,p) in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            del running[i]
            if rc==73:pending.append(a);continue
            status('EXIT',phase=stage,arm=a,rc=rc)
            if rc and not stopped(a):
                lock=LOCKS/f'gpu_{i}.lock'
                if lock.exists() and lock.stat().st_size:
                    record=read(lock)
                    if record.get('pid')==p.pid and record.get('task')==R.name and free(next(r for r in cards() if int(r[0])==i)):
                        lock.unlink()
                retries.append(dict(arm=a,phase=stage,device=i,exit=rc,time=time.time()))
                write(W/'retries.json',retries)
                if sum(v['phase']==stage and v['arm']==a for v in retries)<=2:pending.append(a)
        if pending:
            rows={int(c[0]):c for c in cards() if int(c[0]) in GPUS}
            for i in GPUS:
                if not pending:break
                if i in running or i not in rows or (LOCKS/f'gpu_{i}.lock').exists():continue
                if rows[i][2]!=UUID[i] or not free(rows[i]):continue
                a=pending.pop(0)
                env=dict(os.environ,P5_ARM=a,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                with (R/'logs'/f'{a}.log').open('a') as f:
                    p=subprocess.Popen([sys.executable,'-B','-u','code/device5.py',stage,str(i)],env=env,
                                       stdout=f,stderr=subprocess.STDOUT)
                running[i]=a,p
                status('DISPATCH',phase=stage,arm=a,physical=i,child=p.pid)
        monitor()
        if running or pending:time.sleep(10 if stage=='train' else 3)
    return [a for a in arms if ready(stage,a) and not stopped(a)]

def configure(a,active):
    reports={arm:read(work(arm)/'gate.json') for arm in active}
    check(all(g['passed'] and g['calibration']==sha(W/'calibration.json') for g in reports.values()),'gate check')
    write('GATE0_P5.json',dict(passed=len(active)==3,arms=reports,unused=[a for a in ARMS if a not in active]))
    params={k:dict(micro=v['micro'],accum=v['accum'],gate_sha=sha(work(k)/'gate.json'),cutoff_A=v['cutoff_A'],
                   env_radius=v['envelope'],trainable=v['parameters']) for k,v in reports.items()}
    config=dict(split_sha=sha(R/'SPLIT_AUDIT.json'),checkpoint=SHA,arms=params,gpus=GPUS,seed=SEED5,
        training=dict(steps=16000,peptide_fraction=1,batch=8,workers=4,pin_memory=True,persistent_workers=True,
          prefetch_factor=3,TF32=True,AMP=False,optimizer='AdamW',lr=[1e-4,5e-6],warmup=600,cosine=15400,
          weight_decay=.01,clip=1.,EMA=.998,sampling=a['sampling'],noise='SEED5+step, whole batch SE(3) marginals, slot-keyed drop and axes',
          oom='same slots and times, halve chunk to 1, reduce default after 5 attempts at a tier',
          memory='Top8 atom and edge tests >68 GiB trigger 5 regular batches; use micro 4 if regular >62 including unspecified 62-65 band'),
        backbone=dict(native=948,heads_frozen=True,inter_fragments=False,scale=2.7,
           globals_after=[1,3],layers=2,heads=4,dim=128,role=['amide','CA','side','cap'],
           relative=[-16,16],distance='24 RBF of real current fragment centroids in Angstrom',
           C='6 A inter_complex edges and polynomial envelope; pretrained Bessel frequencies retained; chemistry + densities at 6/10 A + chain position'),
        loss=dict(native=[2.,.5],bondi=.986363250,scale=.9,low_t=.25,cov=['bond','angle13','omega','chiral']),
        calibration=read(W/'calibration.json'),validation=dict(steps=STEPS,FP32=True,selection='minimum of 8 trained EMA medians on the 24 P3 selectors; earlier step, then arm order'),
        grid=read(P2/'CONFIG.json')['grid'],evaluation=dict(FP32=True,deterministic=True,A3=False,seed=PEP_SEEDS,
           sensitivity='32 cubic steps on LNR seed 642031 for validation winner only',bootstrap=[2000,642011],cases=a['cases']))
    pin('CONFIG.json',config)
def lock_decision():
    records={}
    monitor()
    for arm in ARMS:
        d=work(arm)
        dec=read(d/'decision.json')
        fixed(d/'curves.json',dec['curves']);fixed(W/dec['file'],dec['sha256'])
        fixed(R/'CONFIG.json',dec['config'])
        rows=read(d/'curves.json')
        check([v['step'] for v in rows]==STEPS and dec['selected']==min(rows[1:],key=lambda r:(r['median'],r['step'])),'selection')
        records[arm]=dec
    winner=min(ARMS,key=lambda a:(records[a]['selected']['median'],records[a]['selected']['step'],ARMS.index(a)))
    pin(LOCK,dict(config=sha(R/'CONFIG.json'),curves=sha(MONITOR),winner=winner,arms=records))
    status('JOINT_LOCK',winner=winner)

def main():
    a=preflight()
    LOCKS.mkdir(exist_ok=True)
    available=dispatch('gate',ARMS)
    if not available:raise RuntimeError('no arm passed; blind data sealed')
    configure(a,available)
    trained=dispatch('train',available)
    if trained!=ARMS:raise RuntimeError('incomplete arms; blind data sealed')
    lock_decision()
    s.PHASE='blind'
    from replay5 import build_blind
    build_blind()
    done=dispatch('replay',ARMS)
    if done!=ARMS:raise RuntimeError('incomplete blind records')
    write(W/'complete.json',dict(decision=sha(LOCK),time=time.time(),arms={a:sha(work(a)/'done.json') for a in done}))
    status('ALL_RELEASED')
if __name__=='__main__':guard(main)
