"""CPU synchronization barriers. The blind set is locked until both arms finish serialization and verification."""
import safety as s
from safety import *
from device_m2 import preflight
arms=['V3a','V3b']
def run():
    preflight()
    check(not LOCK.exists(),'immutable lock')
    action=sys.argv[1]
    if action=='config':
        a=read('RECEPTORS.json');e=read('ESM2_STATUS.json')
        check(e['dim']==1280 and e['coverage']==1. and e['covered']==a['windows'] and e['receptor_only'],'ESM coverage')
        for f,h in [('esmfiles.json',e['cache_sha256']),('meta_hashes.json',a['files'])]:
            fixed(W/f,h)
            for k,v in read(W/f).items():
                fixed(W/('esm2_cache/'+k+'.npy' if f.startswith('esm') else 'meta/'+k+'.json'),v)
        if not (R/'RECOVERY.json').exists():write('RECOVERY.json',[])
        pin('CONFIG.json',dict(base=HASH0,split=sha(R/'SPLIT_AUDIT.json'),receptors=sha(R/'RECEPTORS.json'),
            cache=e['cache_sha256'],devices=[0,1,2],arm_devices=dict(V3a=0,V3b=1),seed=642261,steps=8000,
            length=[.4,.4,.2],source=[.5,.5],modes=[.6,.25,.15],batch=16,micro=8,noise=[0.,.25],ls=.1,depth=[3,3],
            order='min balanced NC rollout NLL, calibrate per order [0.5,2.5], choose by balanced NLL then greedy AAR',
            optimizer=dict(name='AdamW',warmup=400,lr=[3.e-4,1.e-5],wd=.03,clip=1.,ema=.995),
            checkpoint=200,validation=500,null_esm=.15,dropout=.2,TF32='training only',AMP=False,
            grid=read(P2/'CONFIG.json')['grid'],blind=dict(seeds=PEP_SEEDS,sm=SM_SEEDS,bootstrap=[642011,2000],vina=[642014,200,.375]),
            cross='II_NN',cases='First three IDs per group, first seed with both outputs, no ranking by score'))
    elif action=='gate':
        before={a:read(W/(a+'_pre.json')) for a in arms}
        check(before['V3a']['frozen']==before['V3b']['frozen'],'arms mismatch')
        h=read(W/'V3a_frozen.json')
        check(h==read(W/'V3b_frozen.json') and digest(h)==before['V3a']['frozen'],'tensor provenance')
        write('FROZEN_TENSORS.json',h)
        write('GATE0_M26.json',dict(passed=True,base=HASH0,before=before,tensors=sha(R/'FROZEN_TENSORS.json')))
    elif action=='lock':
        gate=read('GATE0_M26.json')
        opts=[read(W/(a+'_done.json')) for a in arms]
        check(opts[0]['stream']==opts[1]['stream'],'sampling streams')
        gate['after']={}
        for a,v in zip(arms,opts):
            fixed(R/('VAL_'+a.upper()+'.jsonl'),v['curves'])
            fixed(R/'CONFIG.json',v['config'])
            p=W/(a+'_full.pt');fixed(p,v['sha256'])
            post=read(W/(a+'_post.json'))
            check(v['arm']==a and v['frozen']==gate['before'][a]['frozen']==post['frozen'],'provenance')
            gate['after'][a]=post
        write('GATE0_M26.json',gate)
        top,other=sorted(opts,key=lambda v:(v['chosen']['balanced'],-v['chosen']['all38']['greedy']))
        for v,p in [(top,WEIGHT),(other,W/'best_m26_runnerup.pt')]:
            tmp=p.with_suffix('.assembling')
            shutil.copyfile(W/(v['arm']+'_full.pt'),tmp)
            fixed(tmp,v['sha256']);tmp.replace(p)
        pin(LOCK,dict(sha256=top['sha256'],init=HASH0,config=top['config'],gate=sha(R/'GATE0_M26.json'),
              winner=dict(arm=top['arm'],pep=top['chosen'],sm=read(M25/'DECISION_LOCK.json')['winner']['sm']),
              runnerup=other['arm'],arms=opts,cross='II_NN',selection='validation only',frozen_unchanged=True,
              Best3='separate II_NN and II_A3Pep using M2.5 blind geometry, critic risk, E85, cut and seed'))
    else:raise ValueError(action)
    status('BARRIER',action=action)
if __name__=='__main__':guard(run)
