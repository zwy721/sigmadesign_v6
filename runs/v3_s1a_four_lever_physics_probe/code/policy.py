"""Policy layer. The only external-score dependency is the separately locked D mechanism name for the post hoc extension."""
from queue_s1a import *
from functools import lru_cache
@lru_cache(None)
def deletes():
    fixed(DEL,PINS[DEL])
    out={}
    for x in records(DEL):
        if x['arm']!='Del-Gentle' or x['selector']!='Rule-Top1' or x['tier'] not in ('1','2'):continue
        # Project precisely the prior internal decision, candidate weight in atoms and trigger bit.
        out[x['panel']+'_'+x['slot']]=dict(trigger=int(x['triggered']),internal=int(x['accepted']),heavy=int(x['raw_heavy'] or 0))
    check(len(out)==89 and out['C2_48']['heavy']==8,'delete boundary')
    return out
@lru_cache(None)
def load(k,arm,j):return read(job(k,arm,j)/'done.json')
def action(k,arm,limit=1):
    if arm=='A2':
        q=deletes()[k]
        return dict(source='A2',index=0,attempts=q['trigger'],accepted=int(q['internal'] and q['heavy']>=12),
           reason='heavy_below_12' if q['internal'] and q['heavy']<12 else 'prior_internal' if q['trigger'] else 'no_deletable')
    if arm.startswith('B'):
        return dict(source=arm,index=0,attempts=1,accepted=1,reason='decor_intra')
    pp=plan(k)[arm[0]]
    n=min(limit,len(pp['candidates']))
    if not n:return dict(source='Stop',index=-1,attempts=0,accepted=0,reason='no_legal_candidate')
    for j in range(n):
        rec=load(k,arm,j)
        if rec['accept']:
            return dict(source=arm,index=j,attempts=j+1,accepted=1,reason='internal_accept')
    return dict(source=arm,index=n-1,attempts=n,accepted=0,reason='internal_rollback')
def actions(k,lever):
    if lever=='A':
        out={'A2':action(k,'A2')}
        for n in (1,3):
            q=action(k,'A1',n)
            out[f'A1_Top{n}']=q
            out[f'A3_Top{n}']=q if q['accepted'] else dict(out['A2'],reason='fallback_'+out['A2']['reason'],
               attempts=q['attempts']+out['A2']['attempts'])
        return out
    if lever=='B':return {arm:action(k,arm) for arm in ('B1','B2','B3','B4')}
    if lever=='C':return dict(C1=action(k,'C1'),C2=action(k,'C2'),C3=action(k,'C2',3))
    return {arm:action(k,arm) for arm in ('D1','D2','D3')}
def commit():
    pools,rs=execution()
    check(read('GATE0.json')['passed'],'gate')
    table={lever:{k:actions(k,lever) for k in keys} for lever,keys in zip('ABCD',
        [list(pools['A'])]+[[f'C2_{i}' for i in pools[x]] for x in ('B','CD','CD')])}
    check(not table['A']['C2_48']['A2']['accepted'],'heavy')
    write(TMP/'policy.json',table)
    status('POLICY_LOCK',sha=sha(TMP/'policy.json'))
if __name__=='__main__':commit()
