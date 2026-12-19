"""Preregistration, weighted shared streams and training-only regularization."""
from common_b import A,BASELINE,GEOM,OLD,R,RECIPES,bind,execute,hashlib,oldread,read,seed,sha,state,write
import torch, numpy as np
from collections import Counter
from data4 import DataSet
from model4 import get_model,finite,IGNORE
from train4 import param_digest
import torch.nn.functional as Fnn

def configure():
    from protein4 import roster
    bind()
    assert read('WITNESS_UPGRADE_TESTS.json')['development_passed']
    assert not torch.cuda.is_initialized()
    base=oldread('CONFIG.json')
    fields='case_seeds N M BOS EOS PAD EOS_class ignore order geom_K layout_limit precision effective_batch dim heads ffn encoder_layers decoder_layers huber clip optimizer top_p retries bootstrap novelty cases search_limit backend_sha gate scoring microbatch accumulation parameters schema rbf progress'
    cfg={k:base[k] for k in fields.split()}
    cfg.update(version='v6-4b',mode='EqV2',wd=.01,p_drop=.1,dropout=.2,label_smoothing=.05,
      node_drop=.10,node_min=16,sigma=.05,cd_K=10,
      augmentation='Only in train. Drop round-half-up(0.1P) valid nodes by random permutation, preserving order and min(P,16). Add 0.05 standard deviations to h_p and geometry channels 143:152. h_p returned to native units for the unchanged v6-4a projection. Never perturb coordinates, chemistry or IDs.',
      stages={tag:[10000,1000,3e-4 if tag==RECIPES[0] else 1.5e-4,1e-6] for tag in RECIPES},
      ratio={tag:([14,2] if tag==RECIPES[1] else [16,0]) for tag in RECIPES},
      random_streams=dict(init=642002,model=642010,cd_batches=642004,cd_drop=642005,geom_batches=642006,
        augmentation=642016,bootstrap=642011,rigid=642000,proposal=base['random_streams']['proposal'],backend=base['random_streams']['backend']),
      checkpoint_rule='Minimum double_unseen Real macro unsmoothed NLL per arm, earliest on exact tie.',
      rule=dict(scope='R1, R2, R3. Historical Proposer_B is the paired comparator.',gap_null=.30,gap_donor=.60,
        ci_lower_strict=0,tolerance=.015,choice='Eligible within 0.015 of lowest double_unseen NLL, then lowest all NLL, double NLL, name. No fallback.'),
      temperatures=[.85,.95,1.,1.1],temperature_rule=dict(all_by8=.97,all_first=.80,all_mae=4.,regret=.5,
        raw_first=True,score='0.5*double_unseen novel + 0.5*all within-pocket diversity',exact_tie='smaller T'),
      solver_sha=sha(R/'code/witness_b.py'),training_lock=sha(R/'TRAIN_CODE.sha256'),
      baseline=BASELINE,initial=GEOM,archive=sha(A/'ARTIFACTS.sha256'),
      panel='test_dev second use. No fitting or selection. All test checks deferred until seal.',
      promotion=dict(nll='paired double_unseen improvement',novelty='both scaffold novelty and within-pocket diversity above baseline with paired 95% CI lower bounds >0',complete_min=.83,optimized_deterioration_max=.2))
    cd=DataSet('train')
    geo=DataSet('geom_train')
    meta=roster('train')
    counts=Counter(x['scaffold'] for x in meta)
    assert (cd.n,len(counts),geo.n)==(74880,4155,137048)
    w=np.array([min(1.,10/counts[x['scaffold']]) for x in meta])
    assert np.isfinite(w).all() and (w>0).all()
    audit=dict(records=cd.n,scaffolds=len(counts),K=10,weighted_count=float(w.sum()),
        kish_ess=float(w.sum()**2/(w@w)),downweighted=int((w<1).sum()),n_capped=sum(n>10 for n in counts.values()),
        sampling='sequential PPS without replacement within CD batch; GEOM K=5 weighted with replacement',
        frequency=[dict(scaffold=k,n=n,w=min(1,10/n),before=n/cd.n,first_draw_mass=min(10,n)/float(w.sum()))
                   for k,n in counts.most_common()])
    write('CD_WEIGHT_AUDIT.json',audit)
    # Ordered PPS gives an identical 14-row prefix for every arm. Drops and
    # node perturbations have their own streams, independent of GEOM draws.
    streams=cfg['random_streams']
    rng=np.random.default_rng(streams['cd_batches'])
    p=w/w.sum()
    idx=np.stack([rng.choice(cd.n,16,replace=False,p=p) for _ in range(10000)])
    drop=np.random.default_rng(streams['cd_drop']).random((10000,16))<cfg['p_drop']
    gi=np.random.default_rng(streams['geom_batches']).choice(geo.n,(10000,2),replace=True,p=geo.weights/geo.weights.sum())
    assert (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
    file=R/'batch_streams.npz'
    np.savez_compressed(file,cd=idx.astype('i4'),drop=drop,geom=gi.astype('i4'))
    def hd(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    write('STREAMS.json',dict(file=file.name,sha=sha(file),cd=hd(cd.ids[idx]),shared14=hd(cd.ids[idx[:,:14]]),
        geom=hd(geo.ids[gi]),drop=hd(drop),drop14=hd(drop[:,:14]),cd_drop_counts=[int(drop[:,:n].sum()) for n in [16,14]],
        weights=hd(w),numpy=np.__version__,seeds=streams))
    cfg['data_hash']=sha(R/'STREAMS.json')
    assert cfg['effective_batch']==cfg['microbatch']==16 and cfg['retries']==8
    write('CONFIG.json',cfg)
    state('2-pre','训练配方、正则、采样流、选模与温度规则已锁定')

def model(dev,tag=None,expect=None):
    net=get_model('EqV2')
    for layer in net.modules():
        if isinstance(layer,torch.nn.Dropout):layer.p=.20
    if tag:
        path=(A if tag in (OLD,'GEOM') else R)/('best_'+tag+'.pt')
        if tag in (OLD,'GEOM'):expect=GEOM if tag=='GEOM' else BASELINE
        assert sha(path)==expect
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        assert checkpoint['tag']==tag and checkpoint['config']==sha(path.parent/'CONFIG.json')
        net.load_state_dict(checkpoint['weights'],strict=True)
        assert param_digest(net)==checkpoint['digest']
    return net.to(dev).eval()

def token_loss(raw,allowed,y,eps):
    lp=raw.masked_fill(~allowed,-torch.inf).log_softmax(-1)
    valid=y!=IGNORE
    clean=torch.where(allowed,lp,0.)
    hard=-clean.gather(-1,y.masked_fill(~valid,0).unsqueeze(-1)).squeeze(-1)
    mean=-clean.sum(-1)/allowed.sum(-1)
    token=((1-eps)*hard+eps*mean).masked_fill(~valid,0.)
    # An invalid teacher-forced sequence must not become a zero-loss sample.
    ok=allowed.gather(-1,y.masked_fill(~valid,0).unsqueeze(-1)).squeeze(-1)
    if not (ok|~valid).all().item():raise AssertionError('label outside support')
    return token,token.sum(1)/valid.sum(1)

def augment(net,packed,step):
    x,mask,real=packed
    if x is None or not net.training:return packed
    b,p,_=x.shape
    assert p<=838
    g=torch.Generator(device=x.device).manual_seed(seed(642016,'nodes',step))
    order=torch.rand((b,838),device=x.device,generator=g)[:,:p].masked_fill(~mask,2.)
    # Fixed strides keep perturbations coupled across 14+2 and 16+0.
    rank=order.argsort(dim=1,stable=True).argsort(dim=1,stable=True)
    count=mask.sum(1)
    retain=torch.minimum(count,(count-(count+5)//10).clamp_min(16))
    chosen=(rank<retain[:,None])&mask
    noise=torch.randn((b,838,137),device=x.device,generator=g)[:,:p]
    z=x.clone()
    # Add sigma in standardized space, then invert h normalization. The
    # historical memory function normalizes geometry on its own.
    z[:,:,:128]+=noise[:,:,:128]*(.05*net.std[:128])
    z[:,:,143:]+=noise[:,:,128:]*(.05*net.std[143:])
    perm=(~chosen).long().argsort(dim=1,stable=True)
    z=z.gather(1,perm[:,:,None].expand(-1,-1,z.size(-1)))
    keep=torch.arange(p,device=x.device)[None,:]<retain[:,None]
    return z.masked_fill(~keep[:,:,None],0.),keep,real

def backprop(net,cd,geo,store,ids,drop,gi,step,dev):
    assert net.training
    sub=cd.get(ids,dev)
    names=[None if flag else cd.pockets[i] for i,flag in zip(ids,drop,strict=True)]
    if len(gi):
        sub=tuple(torch.cat((a,b)) for a,b in zip(sub,geo.get(gi,dev),strict=True))
        names.extend([None]*len(gi))
    assert len(names)==16
    v,y,goal=sub
    x,mask,real=augment(net,store.pack(names,dev),step)
    raw,a,aux=net(v,x,mask,real)
    tok,seq=token_loss(raw,a,y,.05)
    err=Fnn.huber_loss(aux,goal,reduction='none').mean(-1)
    penalty=(err*real).sum()/real.sum().clamp_min(1)
    loss=seq.mean()+.1*penalty
    finite(raw,tok,aux,loss)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    return torch.stack((loss.detach(),seq.detach().mean(),penalty.detach(),grad.detach()))

if __name__=='__main__':execute('2-pre',configure)
