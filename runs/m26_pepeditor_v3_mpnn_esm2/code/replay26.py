"""Locked replay of the two peptide heads on the historical benchmark, with the M25 AR baseline."""
from panel26 import *
from device_m2 import setup,refresh
from support import precision,seed_everything
import v3,cone
import eval_m2 as previous
import generate_m2 as generation
from unittest.mock import patch
import gc

@torch.no_grad()
def evaluate(net,arm,d,part,inputs):
    leader=d['winner']['arm']
    keys,long,sm=plan26()
    grid=read('CONFIG.json')['grid']
    ablation=arm!=leader
    threshold=next((a['chosen']['threshold'] for a in d['arms'] if a['arm']==arm),None)
    def context(k):
        if arm=='M25':return
        p=W/'blind'/(k+'.json')
        fixed(p,inputs['files'][k])
        rec=v3.receptor(read(p)['rows'],arm=='V3b')
        check((rec.esm is not None)==(k not in sm and arm=='V3b'),'ESM provenance')
        net.pep_editor_head.context=rec
    auto=cone.autoreg if arm=='M25' else v3.autoreg
    dest=W/'bench'/arm
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    with patch.object(previous,'autoreg',auto):
        for k in (keys+long)[part::3]:
            context(k)
            path=dest/(k+'.json')
            if not path.exists():
                refresh()
                z=previous.inverse(net,pep_case(k))
                write(path,z)
            check(read(path)['id']==k,'inverse journal')
    status('INVERSE',part=part,arm=arm,elapsed=time.monotonic()-start)
    if arm=='M25':return
    jobs=[(k,sd) for k in keys for sd in PEP_SEEDS]
    if not ablation:jobs+=[(k,sd) for k in sm for sd in SM_SEEDS]
    if not ablation:src=Source(test=True);boxes,_=score.pockets()
    with patch.object(generation,'autoreg',v3.autoreg):
        for j,(k,sd) in enumerate(jobs[part::3]):
            check(s.PHASE=='blind' and LOCK.exists(),'unexpected state')
            context(k)
            modes=['NN','A3Pep'] if not ablation and k in keys else ['NN']
            target=dest/f'{k}_{sd}.json'
            refresh()
            if not target.exists():
                if k in sm:
                    case=cross_sm(src,k,boxes)
                    L=4+SM_SEEDS.index(sd)
                else:
                    case=pep_case(k);L=case.L
                check(4<=L<=6,'benchmark length')
                g,fr=g_for_pep(case)
                seed_everything(sd)
                z,ref,chi,variants=generation.design(net,g,L,sd,grid)
                rows=[]
                for mode in modes:
                    row,obs,y=generation.polish(net,g,z,ref,variants[mode],mode,sd,grid,threshold,mode=='A3Pep')
                    ptr=journal_mol(dest/f'{k}_{sd}_{mode}.rdmol',generation.world(obs,y,fr))
                    rows.append(dict(arm=arm,group='SM' if k in sm else 'LNR',id=k,seed=sd,length=L,
                        pipe='II',mode=mode,file=ptr,chi1=chi,**row))
                write(target,rows)
            entries=read(target)
            check([r['mode'] for r in entries]==modes,'coverage')
            for r in entries:
                check(r['id']==k and r['seed']==sd and r['arm']==arm,'slot')
                fixed(W/r['file']['path'],r['file']['sha256'])
            if j%5==0:status('BENCH',part=part,arm=arm,done=j+1)
def run():
    d=lock26()
    part=int(sys.argv[1])
    b=read('ESM2_STATUS.json')['blind']
    fixed(LOCK,b['decision'])
    mf=W/'blind/manifest.json'
    fixed(mf,b['inputs'])
    inputs=read(mf)
    for k,h in inputs['windows'].items():fixed(W/'esm2_cache'/(k+'.npy'),h)
    dev,info=setup(part);precision(False)
    for arm in ['V3a','V3b','M25']:
        seed_everything(642061)
        net=v3.base(dev) if arm=='M25' else v3.base(dev,arm,WEIGHT if arm==d['winner']['arm'] else W/'best_m26_runnerup.pt')
        check(v3.hashes(net)==read('FROZEN_TENSORS.json'),'inference tensor hashes')
        evaluate(net,arm,d,part,inputs)
        del net
        gc.collect();torch.cuda.empty_cache()
    write(W/f'shard{part}.done',dict(checkpoint=d['sha256'],lock=sha(LOCK),device=info))
    status('COMPLETE',part=part)
if __name__=='__main__':guard(run)
