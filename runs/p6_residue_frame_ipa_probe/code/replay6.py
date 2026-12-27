"""All references remain outside GPU workers. Only preprocessing may decode P5 records."""
import safety as safe
from safety import *
from device6 import verify

def check_selection():
    sel=read(LOCK)
    fixed(R/'CONFIG.json',sel['config']);fixed(MONITOR,sel['curves'])
    check(read('GATE0_P6.json')['passed'] and set(sel['arms'])==set(ARMS),'joint gate')
    for a,q in sel['arms'].items():
        fixed(work(a)/'curves.json',q['curves'])
        rows=read(work(a)/'curves.json')
        check(q==read(work(a)/'decision.json') and q['before_blind'] and q['config']==sel['config'] and
              [r['step'] for r in rows]==STEPS and min(rows[1:],key=lambda r:(r['median'],r['step']))==q['selected'],'val lock')
        fixed(W/q['file'],q['sha256'])
    check(sel['arms'][ARMS[2]]['frozen_verified']==948,'freeze')
    check(min(ARMS,key=lambda a:tuple(sel['arms'][a]['selected'][k] for k in ('median','step')))==sel['winner'],'winner')
    return sel

def build():
    import data6 as u
    check_selection()
    safe.PHASE='score'
    test_boundary()
    a=read('SPLIT_AUDIT.json')
    fixed(PW/'blind/records.json',a['blind_digest'])
    rec=read(PW/'blind/records.json')
    check(set(rec)==set().union(*map(set,a['panels'].values())),'panel identities')
    fixed(P5/'DECISION_LOCK.json','b8923eb11cb65dd2c74cce92f16db107f47df98bf36bb6db98a0a178a65786e7')
    old=read(PW/'replay/lock.json')
    fixed(P5/'DECISION_LOCK.json',old['decision'])
    fixed(PW/'blind/meta.json',old['inputs'])
    meta=read(PW/'blind/meta.json')
    (W/'blind').mkdir(exist_ok=True);(W/'replay').mkdir(exist_ok=True)
    inputs={}
    for k,r in rec.items():
        _,_,path,pr,li,*_=r['entry']
        fixed(Path(path),r['sha256'])
        f=W/'blind'/(k+'.pt')
        if not f.exists():
            x=u.source(k,Path(path),pr,li,PW/'blind'/f.name,meta[k],True)
            u.save(f,x)
        x=u.torch.load(f,map_location='cpu',weights_only=False)
        u.verify_input(x)
        check(x.key==k and digest(x.seq)==r['sequence'],'sequence identity')
        inputs[k]=dict(sha=sha(f),peptide=x.peptide,links=x.links,seq=x.seq)
    pin(W/'blind_inputs.json',json.loads(json.dumps(inputs)))
    pin(W/'replay/context.json',dict(selection=sha(LOCK),inputs=sha(W/'blind_inputs.json')))
    status('BLIND_READY',count=len(inputs))

def replay(dev,arm):
    from batch6 import init,precision,infer,torch,np
    sel=check_selection()
    check(read(W/'replay/context.json')==dict(selection=sha(LOCK),inputs=sha(W/'blind_inputs.json')),'blind context')
    context=sha(W/'replay/context.json')
    precision(False)
    net=init(dev,arm)
    q=sel['arms'][arm]
    doc=torch.load(W/q['file'],map_location='cpu',weights_only=False)
    check(doc['config']==sel['config'] and doc['arm']==arm and doc['step']==q['selected']['step'],'EMA')
    net.load_state_dict(doc['model'],strict=True);del doc
    net.eval()
    grids={arm:read('CONFIG.json')['grid']}
    check(len(grids[arm]['time'])==18,'17 updates')
    if arm==sel['winner']:
        grid=dict(time=np.linspace(1.,.005**(1/3),41).__pow__(3).tolist(),noise=[0.]*41)
        grid['time'][-1]=.005
        grids[arm+'_40']=grid
        pin(work()/'grid40.json',grid)
    files={}
    for label,g in grids.items():
        for j,(k,r) in enumerate(read(W/'blind_inputs.json').items()):
            path=W/'blind'/(k+'.pt')
            fixed(path,r['sha'])
            x=torch.load(path,map_location='cpu',weights_only=False)
            check(x.key==k,'blind identity')
            for seed in PEP_SEEDS:
                dest=W/'replay'/f'{label}_{k}_{seed}.json'
                if not dest.exists():
                    z=infer(net,x,seed,g)
                    y=z.double()@x.axes.T+x.origin
                    write(dest,dict(id=k,model=label,seed=seed,world=y.tolist(),context=context))
                o=read(dest)
                check((o['id'],o['seed'],o['model'],o['context'])==(k,seed,label,context)
                      and np.asarray(o['world']).shape==(x.N+x.aa,3) and np.isfinite(o['world']).all(),'replay slot')
                files[dest.name]=sha(dest)
            if j%5==0:verify();status('REPLAY',model=label,completed=j+1,total=103)
    check(len(files)==len(grids)*309,'coverage')
    write(work()/'done.json',dict(selection=sha(LOCK),files=files))

def main():
    from launch6 import dispatch
    build()
    check(dispatch('replay',ARMS)==ARMS,'incomplete replay')
    pin(W/'complete.json',dict(selection=sha(LOCK),arms={a:sha(work(a)/'done.json') for a in ARMS}))
    status('REPLAY_COMPLETE')
if __name__=='__main__':guard(main)
