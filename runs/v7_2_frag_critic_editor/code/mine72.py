"""Mine only observed, localized physical failures. No true-core labels on these rows."""
from engine72 import *
from collections import defaultdict
class Memory(Store):
    def __init__(self,ids,src,enc):
        self.donors={h:None for h in ids};self.mem={}
        for j in range(0,len(ids),8):
            rows=[protein4.protein(protein4.OnlyGraph(src.pocket(h)),h) for h in ids[j:j+8]]
            for (h,g,_),hp in zip(rows,protein4.features(enc,rows)):
                self.mem[h]=cache4.make(g,hp)[0].numpy()
    def one(self,h):return self.mem[h]
@torch.no_grad()
def propose(src,engine,roster):
    model4.R=A;model4.read=lambda name:locked(A,name)
    model=model4.get_model('EqV2')
    ck=load(U/'best_R1_CD_Reg.pt')
    require(ck['tag']=='R1_CD_Reg' and ck['config']==sha(U/'CONFIG.json'),'proposer tag')
    model.load_state_dict(ck['weights'])
    for layer in model.modules():
        if isinstance(layer,torch.nn.Dropout):layer.p=.20
    model.to(engine.dev).eval().requires_grad_(False)
    before=finger(model)
    require(before==ck['digest']==locked(E,'FROZEN_AFTER.json')['proposer_before_after'],'R1 hash')
    mem=Memory(roster,src,engine.enc)
    sampler=draw4.Generator(model,mem,engine.dev,dict(top_p=.9,microbatch=8))
    rows=[dict(pocket=h,seed=14317,attempts=[],accepted=False) for h in roster]
    for k in range(8):
        todo=[r for r in rows if not r['accepted']]
        if not todo:break
        for i in range(0,len(todo),32):
            batch=todo[i:i+32]
            bags=sampler.sample([(x['pocket'],x['seed']) for x in batch],'Real',.85,k)
            for r,b in zip(batch,bags,strict=True):
                a=src.sol.check(b,25000)
                r['attempts'].append(dict(status=a['status'],bag=b))
                if a['status']=='feasible':r.update(accepted=True,bag=b)
    require(before==finger(model),'R1 gradient/hash')
    return rows
def localize(src,x,r):
    # Attribute physical failures only where a measurement identifies an endpoint.
    pk=src.pocket(x.h);g=pk['graph']
    p=g['pos'][(g['node_entity']==4)&g['mask']].numpy()
    center=p.mean(0);radial=.85*np.sqrt(np.square(p-center).sum(1).mean())+1.
    points=src.xyz(x)
    fail=defaultdict(list);measurements=[]
    for i,c in enumerate(x.bag):
        f,_=src.physical(x,i,points)
        measurements.append(f)
        if f[2]>.1:fail[i].append('E85')
        if not r['output']['success']:
            if f[0]<1.50:fail[i].append('protein')
            if f[4]<1.60:fail[i].append('nonbond')
            if norm(x.T[i]-center)>radial or norm(points[i][:,None]-p[None]).min()>5:fail[i].append('escape')
    if not r['output']['success']:
        for i,a,j,b,u,v in x.edges:
            d=points[j][b]-points[i][a]
            va=src.vec[x.bag[i]][u]@x.rot[i].T;vb=src.vec[x.bag[j]][v]@x.rot[j].T
            if norm(d)<1.10 or norm(d)>2 or abs(norm(d)-.5*(norm(va)+norm(vb)))>.35:
                fail[i].append('length');fail[j].append('length')
            for k,vec,axis in ((i,va,d),(j,vb,-d)):
                if src.body[x.bag[k]]['rank']>=2 and unit(vec)@unit(axis)<.35:fail[k].append('direction')
        # A disconnected assembly has at least two components. A missing
        # endpoint cannot reliably be assigned to one member of a component.
        if not r['output']['connected']:
            for i,ln in enumerate(nodes(x.edges,len(x.bag))):
                if not ln:fail[i].append('isolated')
    for i in fail:x.y[i]=1
    return dict(why=dict(fail),geometry=measurements,hard=int(not r['output']['success']),n_bad=len(fail))
def mine(src,dev):
    require((R/'DONE_1a.json').is_file() and load(BIG/'resume.pt')['step']==10000,'mining dependency')
    roster=sorted({x['pocket'] for x in src.rs['train']},key=lambda h:digest(72004,h))[:500]
    require(len(roster)==500 and not (set(roster)&{x['pocket'] for k in ('val_select','test_dev') for x in src.rs[k]}),'mining split')
    engine=Sampler(src,dev)
    plan=BIG/'mining_plan.json'
    if not plan.exists():write(plan,propose(src,engine,roster))
    jobs=read(plan)
    require([x['pocket'] for x in jobs]==roster,'mining roster changed')
    state('1.5','训练集 500 个独立口袋已锁定，开始冻结 R1 + Hybrid + A3_D0 采样')
    rows=[];cache=[]
    for i,job in enumerate(jobs):
        h=job['pocket'];folder=BIG/'mining'/str(i)
        folder.mkdir(parents=True,exist_ok=True)
        dest=folder/'done.json'
        if not dest.exists():
            info=dict(index=i,pocket=h,accepted=job['accepted'],attempts=len(job['attempts']),n_bad=0)
            if job['accepted']:
                row,x=engine.generate(h,job['seed'],job['bag'],folder)
                write(folder/'output.json',row)
                info.update(complete=x is not None,success=row['output']['success'])
                if x is not None:
                    info.update(localize(src,x,row))
                    if info['n_bad']:
                        cached(folder/'hard.pt',x)
                        info['sha']=sha(folder/'hard.pt')
            write(dest,info)
        d=read(dest);rows.append(d)
        require(d['pocket']==h,'hard sample pocket')
        if d['n_bad']:
            require(d['sha']==sha(folder/'hard.pt'),'hard trajectory changed')
            cache.append(i)
        if (i+1)%25==0 or i==0:
            state('1.5',f'训练轨迹已完成 {i+1}/500，已定位 {len(cache)} 条含真实负样本的轨迹')
            fingerprint(engine)
    require(cache,'no localized trajectories')
    write('MINING.jsonl',''.join(json.dumps(v,separators=(',',':'))+'\n' for v in rows))
    write('MINING.json',dict(pockets=len(roster),proposal_sha=sha(plan),accepted=sum(r['accepted'] for r in jobs),success=sum(r.get('success',0) for r in rows),
        complete=sum(r.get('complete',False) for r in rows),hard_examples=len(cache),bad_fragments=sum(r['n_bad'] for r in rows),index=cache,
        labels='BAD_CLASH on E85 > .1 or measured failed contacts, region, length, angle, isolated fragments. All other labels ignored, no Editor loss.',frozen=fingerprint(engine)))
    check_inputs()
    mark('1.5','训练集真实轨迹采样完成，已核验冻结权重')
def real_bank(src):
    rows=[json.loads(t) for t in (R/'MINING.jsonl').read_text().splitlines()]
    allowed={x['pocket'] for x in src.rs['train']}
    bank=[]
    for i in read('MINING.json')['index']:
        p=BIG/'mining'/str(i)/'hard.pt'
        require(sha(p)==rows[i]['sha'],'trajectory hash')
        x=load(p)
        require(x.real and x.h in allowed and max(x.y)==1 and set(x.target)=={-1},'invalid real labels')
        bank.append(x)
    return bank
