from network72 import *
from gpu4 import encoder,finger

def transformed(x,rng):
    Q,_=np.linalg.qr(rng.normal(size=(3,3)))
    Q[:,0]*=np.sign(np.linalg.det(Q))
    t=rng.normal(size=3)*7
    pk=dict(x.g,pos=torch.from_numpy(x.g['pos'].double().numpy()@Q+t))
    return NS(**{**vars(x),'rot':Q.T@x.rot,'T':x.T@Q+t,'g':pk})
def frozen(enc):
    require(all(p.grad is None and not p.requires_grad for p in enc.parameters()),'frozen gradient')
    f=finger(enc)
    require(f==read(S/'FROZEN_AFTER.json')['before']['SigmaDock'],'SigmaDock hash drift')
    return f
def gates(src,net,enc):
    state('0','物理卡与运行时 UUID 自检通过，核验真实混合批次和刚体不变性')
    r=dict(passed=False,steps=0,parameters=sum(p.numel() for p in net.parameters()),before=frozen(enc))
    try:
        rng=np.random.default_rng(72001)
        kinds=[0]*70+[1]*70+[2]*60;rng.shuffle(kinds)
        xs=[];stats=[];rot=[];random_cos=[];cos=[];w=[]
        for j in range(0,200,16):
            batch=src.synthetic(enc,'train',kinds[j:j+16],('unit',j))
            xs.extend(batch)
        for x,y in zip(xs,kinds):
            require(max(x.y)==y and sum(x.y)==y and (x.bag==x.target)==(y==0),'sample label')
            if not y:continue
            i=x.u;g,_=src.physical(x,i)
            require(x.bag[i]!=x.target[i] and src.deg[x.bag[i]]>=len(nodes(x.edges,len(x.bag))[i]),'degree')
            if y==2:require(g[0]>=1.8 and g[4]>=1.8,'chem hard contact')
            stats.append(dict(id=x.id,kind=y,i=i,old=x.target[i],new=x.bag[i],E85=g[2],min_prot=g[0],min_intra=g[4],actual=x.actual))
            a=x.rot[i];rot.append([float(np.linalg.det(a)),float(abs(a.T@a-np.eye(3)).max())])
            require(np.isfinite(src.xyz(x)[i]).all(),'nonfinite aligned coordinates')
            cos.append(x.cos)
            q,_=np.linalg.qr(rng.normal(size=(3,3)))
            q*=np.sign(np.diag(q)).reshape(1,3);q[:,0]*=np.sign(np.linalg.det(q))
            v=unit(src.vec[x.bag[i]][x.dirs])@a.T
            random_cos.append(float(((v@q)*v).sum(1).mean()))
            if len(w)<24:
                ids=np.flatnonzero(src.deg>=round(g[7]*4))
                result=replacement(src.sol,x.target,i,rng.choice(ids,32,replace=False).tolist() if len(ids)>32 else ids.tolist())
                if result:w.append(dict(id=x.id,token=result[0],rank=result[1],status=result[2]['status']))
        r.update(counts=Counter(kinds),stats=stats,clash_actual=sum(a['actual'] for a in stats if a['kind']==1),
            align=dict(max_det_error=float(abs(np.array(rot)[:,0]-1).max()),max_orthogonality_error=max(u[1] for u in rot),mean_cos=np.mean(cos),random_cos=np.mean(random_cos)),witness=w)
        require(r['align']['max_det_error']<1e-4 and r['align']['max_orthogonality_error']<1e-4 and np.mean(cos)>np.mean(random_cos)+.3,'alignment test')
        require(len(w)>=10 and all(v['status']=='feasible' for v in w) and r['clash_actual']>0 and Counter(kinds)=={0:70,1:70,2:60},'witness/mixture')
        net.eval()
        batch=xs[:16]
        with torch.no_grad():
            c,e=predict(net,src,enc,batch)
            n=sum(len(x.bag) for x in batch)
            require(c.shape==(n,3) and e.shape==(n,M) and torch.isfinite(c).all() and torch.isfinite(e).all(),'batch logits')
            r.update(shapes=[list(c.shape),list(e.shape)],se3=[])
            for _ in range(3):
                a,b=predict(net,src,enc,[transformed(x,rng) for x in batch])
                dif=[float((c-a).abs().max()),float((e-b).abs().max())]
                r['se3'].append(dif)
                require(max(dif)<1.e-4,'SE(3) logits '+str(dif))
        net.train()
        lc,wc,le,we=losses(net,batch,predict(net,src,enc,batch))
        loss=lc/wc+le/we
        require(torch.isfinite(loss).item(),'nonfinite batch loss')
        loss.backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()),'head gradients')
        net.zero_grad(set_to_none=True)
        r.update(after=frozen(enc),frozen_gradients=0,batch_loss=float(loss.detach()))
        require(r['before']==r['after'] and sha(CKPT)==PINS[CKPT],'frozen change')
        r['passed']=True
    finally:write('UNIT_TESTS.json',r)
    mark('0','数据隔离、三类采样、对齐、树掩码、SE(3) 和冻结梯度检查通过')
