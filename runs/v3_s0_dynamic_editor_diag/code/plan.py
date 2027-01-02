from inputs_s0 import *
ARMS={17:'Del-Direct',8:'Del-Gentle',6:'Del-Rewind6'}
def slot(r):return read(TMP/'audit'/(r.key+'.json'))
def job(key,i,start):return TMP/'jobs'/key/str(i)/str(start)/'done.json'
def eligible(f):
    return any(f[k] for k in ('is_orphan_single','n_engine_fail_flags','frag_clash_pairs','zero_contact_solvent'))
def ranking(f):
    return tuple(f[k] for k in ('is_orphan_single','n_engine_fail_flags','frag_clash_pairs','frag_E_total','min_prot_dist'))+(-f['frag_idx'],)
def tiers(r):
    # Only internal metrics can enter this decision. All eligible slots stay in the denominator.
    f=sorted([x for x in slot(r)['fragments'] if x['is_deletable']],key=ranking,reverse=True)
    if len(r.bag)<3:return {}
    if not int(r.a['success']):return {1:f}
    out={}
    if int(r.a['clash_pairs'])>=4:out[2]=f
    tails=[x for x in f if x['zero_contact_solvent']]
    if tails:out.update({3:f,30:tails})
    return out
def rule():
    check(read('GATE0.json')['passed'] and read(TMP/'diag_done.json')['model_sha'],'Gate')
    pool=Counter()
    jobs={}
    for r in data():
        for tier,f in tiers(r).items():
            if tier==3:continue
            pool[tier,r.panel,bool(f)]+=1
            if f:
                for start in ARMS:jobs[r.key,f[0]['frag_idx'],start]=1
    for t,n in ((1,72),(2,17)):check(sum(v for (u,_,_),v in pool.items() if u==t)==n,'denominator')
    print(pool,len(jobs))
    write(TMP/'rule.json',list(jobs))
if __name__=='__main__':rule()
