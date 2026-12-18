"""Evaluate both selected heads on the same frozen features."""
from experiment import (np,torch,STATE,ARMS,R,BIG,C,G,GROUPS,SPLITS,LABELS,T,KEYS,sha,read,
                        write,probs,score,update,observe,encode,CKPT)
from sigmadesign6.common import table
from physical_ft import physical
from report_ft import report


def delta(left,right):
    return {k:delta(v,right[k]) if isinstance(v,dict) else v-right[k] for k,v in left.items()}


@torch.no_grad()
def ablate(ds,enc,models,mode):
    out={a:[] for a in models}
    for j in range(0,len(ds.val[C]),12):
        obs=[]
        for row in ds.val[C][j:j+12]:
            replacement=None
            if mode=='shuffle':
                donor=ds.byid[ds.donors[row['id']]]
                replacement=ds.pockets.get(donor['pocket_sha256'])['graph']
            obs.append(observe(row,ds.pockets,drop=mode=='null',replacement=replacement))
        f=encode(enc,obs)
        for a,m in models.items():
            out[a].append(m(f))
        if j%1200==0:
            print(mode,j,flush=True)
    return {a:torch.cat(z) for a,z in out.items()}


@torch.no_grad()
def acceptance(ds,enc,models):
    update('四方验收 · 加载两臂最佳权重',active=None)
    old=ds.old
    arms={}
    cd=dict(v61a_clear=ds.clear,v15={k:old['A'][k] for k in GROUPS})
    ge=dict(v15=old['A_GEOM'])
    abl=dict(v15={k:old['B'][k] for k in ('normal','null','shuffle')})
    normal={}
    for a,spec in ARMS.items():
        m=models[a]
        s=STATE['arms'][a]
        dest=BIG/spec['file']
        assert sha(dest)==sha(R/spec['file'])==s['best_sha256']
        ck=torch.load(dest,map_location='cpu',weights_only=True)
        assert ck['score']==s['best_score'] and ck['step']==s['best_step'] and ck['arm']==a
        assert ck['encoder']==sha(CKPT) and ck['config_sha256']==sha(R/'CONFIG.json')
        assert ck['metrics']==read(R/f"val_{a}_{ck['step']:05d}.json")
        m.load_state_dict(ck['decoder'],strict=True)
        m.eval()
        assert all(torch.equal(t.cpu(),ck['decoder'][k]) for k,t in m.state_dict().items())
        assert all(t.grad is None for t in m.parameters())
        z=ds.predict(enc,m,C)
        normal[a]=probs(z)
        cd[a]=ds.panels[C].scores(normal[a],GROUPS)
        diff=score(cd[a]['unseen'])-ck['score']
        assert abs(diff)<1e-6,diff
        arms[a]=dict(**spec,trained_steps=s['step'],best_step=ck['step'],best_score=ck['score'],
                     sha256=sha(dest),drop_rate=s['drop_rate'],reason=s['reason'],score_diff=diff)
        abl[a]=dict(normal={k:cd[a][k] for k in SPLITS})
        torch.save(z.cpu(),BIG/f'normal_{a}.pt')
    winner=max(arms,key=lambda a:arms[a]['best_score'])
    for k in GROUPS:
        assert all(v[k]['sites']==cd['A'][k]['sites'] for v in cd.values())
    res=dict(winner=winner,arms=arms,CD=cd,delta_B_minus_A=dict(CD=delta(cd['B'],cd['A'])),
             paired_steps=arms['B']['trained_steps'],initial_check=read(R/'UNIT_TESTS.json'),
             selection='CD unseen mean(non-H AP, macro-F1)',shuffle_sha256=sha(T/'shuffle.csv'))
    write(R/'TEST_A.json',res)
    update('无口袋 GEOM 验证',winner=winner)
    for a,model in models.items():
        z=ds.predict(enc,model,G)
        ge[a]=ds.panels[G].scores(probs(z),SPLITS)
        torch.save(z.cpu(),BIG/f'geom_{a}.pt')
    for mode in ('null','shuffle'):
        update('CD 口袋消融 · '+mode)
        for a,z in ablate(ds,enc,models,mode).items():
            abl[a][mode]=ds.panels[C].scores(probs(z),SPLITS)
            torch.save(z.cpu(),BIG/f'{mode}_{a}.pt')
    for m in abl.values():
        for mode in ('null','shuffle'):
            m[mode+'_drop']=delta(m['normal'],m[mode])
    res.update(GEOM=ge,ablation=abl)
    res['delta_B_minus_A'].update(GEOM=delta(ge['B'],ge['A']),ablation=delta(abl['B'],abl['A']))
    res['delta_vs_v15']={a:dict(CD=delta(cd[a],cd['v15']),GEOM=delta(ge[a],ge['v15']),
                               ablation=delta(abl[a],abl['v15'])) for a in ARMS}
    write(R/'TEST_B.json',dict(GEOM=ge,ablation=abl))
    res['C']={}
    for a in ARMS:
        update(f'Arm {a} · 200 例三维挂接')
        res['C'][a]=physical(ds,normal[a],a,export=a==winner)
    res['delta_B_minus_A']['C']={k:delta(res['C']['B'][k],res['C']['A'][k]) for k in ('raw','gated')}
    write(R/'TEST_C.json',res['C'])
    write(R/'RESULTS.json',res)
    report(res)
