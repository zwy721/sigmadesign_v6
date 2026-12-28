from card import *
def approved():
    verify()
    g=read('GATE0.json')
    check(g['passed'] and (g['estimated_hours']<=8 or (len(g['uuids'])==1 and g['estimated_hours']<=11)) and g['frozen_changed']==0,'gate')
    fixed(R/'CONFIG.json',g['config']);fixed(R/'FROZEN_SHA256.json',g['frozen_sha'])
    cfg=read('CONFIG.json')
    for key,path in [('code','code/gate.sha256'),('split','SPLIT_AUDIT.json'),('mask','V2_PARTIAL_MASK.json'),('vl2','VL2_IDS.json')]:fixed(R/path,cfg[key])
    check(cfg['uuids']==[CARDS[i] for i in cfg['devices']] and cfg['epochs_steps']==(4000 if g['estimated_hours']<=8 else 3000) and cfg['checkpoint']==W_SHA,'configuration')
    return cfg
def eligible(v,b):
    return all(v['V1'][k]<=b['V1'][k]*m for k,m in zip(['pose','trajectory','linker'],[1.03,1.03,1.02])) and v['V2_full']['median']<=1.9 and v['V3']['free_rmsd']<=1.55
def winner(vs):
    check([v['step'] for v in vs]==list(range(0,read('CONFIG.json')['epochs_steps']+1,500)),'validation missing')
    for v in vs[1:]:
        check(eligible(v,vs[0])==v['eligible'] and v['score']==.5*(v['V2_partial']['median']+v['V2_partial']['hidden_seam_A']),'selection')
        fixed(TMP/v['file'],v['sha256'])
    return min((v for v in vs[1:] if v['eligible']),key=lambda v:(v['score'],v['step']),default=None)
def locked():
    cfg=approved()
    d=read('DECISION_LOCK.json')
    fixed(R/'VALIDATION.json',d['validation'])
    v=winner(read('VALIDATION.json'))
    check(v and d['eligible'] and d['file']==v['file'] and d['sha256']==v['sha256'] and v['step']==d['step'],'winner')
    return d
