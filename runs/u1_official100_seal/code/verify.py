"""Check raw world coordinates, timing, index keys and release boundaries independently."""
from locked import *
import numpy as np, torch
from rdkit import Chem
import force6
from scoring import archive
def direct():
    lock=sealed()
    cfg=read('CONFIG.json')
    boxes,pk=receptors()
    mapping=read(BASE/'plan.json')['mapping']
    history={(i,sha) for i,binary,sha in archive()}
    direct=defaultdict(Counter)
    cases=[]
    largest=0.
    exact_matches=0
    seen=set()
    for rec,d in rows(lock):
        arm,s=rec['arm'],rec['slot']
        check((arm,s) not in seen,'duplicate slot')
        seen.add((arm,s))
        pocket=pk[d['pocket']]
        g,fr=pocket['graph'],pocket['frame']
        basis=fr['axes'].double().numpy()
        rp=force6.radii(pocket['element'].tolist())
        def xyz(f):
            m=molecule(f)
            y=m.GetConformer().GetPositions()
            x=((y-fr['origin'].double().numpy())@np.linalg.inv(basis.T)).astype('f4')
            error=float(np.abs(x@basis.T+fr['origin'].double().numpy()-y).max())
            return m,torch.from_numpy(x),error
        for label,v in d['results'].items():
            key=arm+'/'+label
            out=direct[key]
            if 'full' not in v['files']:continue
            f=v['files']
            m,x,a=xyz(f['full'])
            _,core,b=xyz(f['bare'])
            n=len(core)
            largest=max(largest,a,b)
            check(largest<1e-4 and torch.equal(x[:n],core),'world writeback or core drift')
            rl=force6.radii(force6.elements(m))
            ct=force6.soft(x,g['pos'],rl,rp)
            check(ct==v['geometry']['full'],'world geometry drift')
            added=force6.soft(x[n:],g['pos'],rl[n:],rp)['pairs75'] if len(x)>n else 0
            check(added==ct['pairs75']-v['geometry']['bare']['pairs75'],'new atom attribution')
            out['measurable']+=1
            out['added_clash']+=int(added>0)
            out['passed']+=v['output']['success']
            out['passed_added_clash']+=int(added>0 and v['output']['success'])
            if added:cases.append(dict(arm=arm,slot=s,gate=label,new_pairs=added,passed=v['output']['success']))
            if label=='D2' and v['output']['success']:
                h,exact=identity(s//10,d['pocket'],m)
                check(mapping[f'{arm}:{s}']==dict(key=h,exact=exact),'scoring key')
                exact_matches+=int((s//10,exact) in history)
    check(len(seen)==4000,'slot count')
    diag=read('AUDIT.json')
    check(list(diag['training_union'].values())==[read(F/'SCORING.json')['training_union'][k] for k in ['inchi14','murcko']],
          'novelty universe')
    receipts={k:read(TMP/k) for k in ['released.json','team/released4.json'] if (TMP/k).is_file()}
    for p in read('CASE_INDEX.json')['cases']:fixed(R/p['file'],p['sha256'])
    for arm in ARMS:
        z=diag['panels']['all'][arm]
        for label in ('D0','D2'):
            check(direct[arm+'/'+label]['passed_added_clash']==z[label+'_new'] and
                  direct[arm+'/'+label]['added_clash']==z[label+'_all_valid_new'],'decoration ledger')
    logs=[json.loads(s) for s in (R/'logs/score.log').read_text().splitlines() if s.startswith('{"time"')]
    first=next(r['time'] for r in logs if r['stage']=='CPU_local')
    cases_fixed=next(r['time'] for r in logs if r['stage']=='CASES_LOCKED')
    check(all(lock['time']<=v['time']<=cases_fixed<=first for v in receipts.values()),'ordering')
    nonlocal_sources=[f for f in (R/'logs/before_parallel').glob('*.py')]
    changes={f.name:sha(f) for f in nonlocal_sources}
    py=R/'code'
    data=dict(reference_ligands=0,receptors=99,boxes=100,ID24='archived NA',generation_lock=sha(R/'GENERATION_LOCK.json'),
         sealed=lock['time'],releases=receipts,cases_locked=cases_fixed,first_score=first,
         verified_world_files=sum(v['measurable'] for v in direct.values()),max_abs_world_A=largest,per_arm=direct,
         new_contact_slots=cases,archive_unrounded_hits=exact_matches,slots=len(seen),C_workers=lock['workers']['C']['counts'],
         before_parallel_sources=changes,code_at_seal=lock['code'],gpu_pins={k:sha(py/k) for k in ['pool.py','parallel.sh']},
         loaded_model=MODEL_SHA,original_manifests={d.name:h for d,h in ROOTS.items()})
    write('VERIFY.json',data)
    status('RAW_GEOMETRY_VERIFIED',records=data['verified_world_files'],max_error=largest)
if __name__=='__main__':guard(direct,'verify')
