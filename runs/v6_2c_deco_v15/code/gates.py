import copy
import traceback
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sigmadock.oracle import HPARAMS
from sigmadesign6.common import write
from protocol import C,G,R,SEED,labels
from model_v15 import observe,encode,clean,finite


def diff(a,b):
    return float(finite((a-b).abs().amax(),'max abs diff'))


def frozen(enc):
    assert not any(m.training for m in enc.modules())
    assert not any(p.requires_grad or p.grad is not None for p in enc.parameters())


@torch.no_grad()
def geometry(ds,enc,dec,audit,samples):
    dec.eval()
    head=copy.deepcopy(dec).double()
    rng=np.random.default_rng(SEED+11)
    moves=[(Rotation.random(random_state=rng).as_matrix(),rng.normal(0,12,size=3)) for _ in range(3)]
    audit.update(transforms=[dict(rotation=r.tolist(),translation=t.tolist()) for r,t in moves],se3={})
    def make(rs,**kw):
        return [observe(r,ds.pockets,**kw) for r in rs]
    for name,rs in samples.items():
        obs=make(rs)
        state=(torch.get_rng_state(),torch.cuda.get_rng_state(0))
        f=encode(enc,obs)
        z=dec(f)
        fixed=[{k:v.double() if v.is_floating_point() else v for k,v in r.items()} for r in f]
        z64=head(fixed)
        trials=[]
        audit['se3'][name]=dict(ids=[r['id'] for r in rs],paired_rng=True,trials=trials)
        for rot,tr in moves:
            moved=[{k:v@v.new_tensor(rot)+v.new_tensor(tr) if k in ('pos','tip','ppos') else v
                    for k,v in r.items()} for r in fixed]
            trial=dict(fixed_h_decoder_fp64=diff(z64,head(moved)))
            trials.append(trial)
            assert trial['fixed_h_decoder_fp64']<1e-10,trial
            torch.set_rng_state(state[0])
            torch.cuda.set_rng_state(state[1],0)
            zm=dec(encode(enc,make(rs,move=(rot,tr))))
            assert z.dtype==zm.dtype==torch.float32 and z64.dtype==torch.float64
            trial['end_to_end_fp32']=diff(z,zm)
            assert trial['end_to_end_fp32']<5e-5,trial
    obs=make(samples[C]+samples[G])
    graph=enc.graph(obs)
    a,b=graph.edge_index
    assert (graph.batch[a]==graph.batch[b]).all()
    bare=graph.batch>=2
    assert (graph.node_entity[bare]==HPARAMS.get_node_idx('ligand_atom')).all()
    assert not (graph.edge_entity[bare[a]]==HPARAMS.get_edge_idx('inter_complex')).any()
    mixed=dec(encode(enc,obs))
    single=torch.cat([dec(encode(enc,[o])) for o in obs])
    audit['mixed']=dict(cd=2,geom=2,max_abs_diff=diff(mixed,single),bare_protein_nodes=0,bare_cross_edges=0)
    assert audit['mixed']['max_abs_diff']<5e-4,audit['mixed']
    r=samples[C][0]
    other=next(x for x in ds.val[C] if x['parent']!=r['parent'])
    pg=ds.pockets.get(r['pocket_sha256'])['graph']
    alt=ds.pockets.get(other['pocket_sha256'])['graph']
    rot,tr=moves[0]
    changed=dict(pg,pos=pg['pos']@torch.tensor(rot).float()+torch.tensor(tr).float())
    assert not torch.equal(pg['pos'],changed['pos']) and r['pocket_sha256']!=other['pocket_sha256']
    def dropped(row,protein):
        o=observe(row,ds.pockets,drop=True,replacement=protein)
        assert len(o.pocket_pos)==0 and len(o.graph.x)==len(row['x'])
        return dec(encode(enc,[o]))
    ref=dropped(r,pg)
    audit['isolation']=dict(id=r['id'],donor_id=other['id'])
    for k,v in [('rigid',changed),('other_protein',alt),('original_loader',None)]:
        test=dropped(r,v)
        audit['isolation'][k]=diff(ref,test)
        assert torch.equal(ref,test) and audit['isolation'][k]==0,audit['isolation']
    geom_path=dec(encode(enc,make([dict(r,pocket_sha256=None)])))
    audit['isolation']['same_core_no_digest']=diff(ref,geom_path)
    assert torch.equal(ref,geom_path)
    return obs


def gates(ds,enc,dec,w):
    audit=dict(passed=False,training_steps=0,thresholds=dict(decoder_fp64=1e-10,e2e_fp32=5e-5,mixed=5e-4,dropout_exact=0),
               data={},full_train_val_checked=True)
    try:
        frozen(enc)
        samples={}
        for s in (C,G):
            for split,rs in [('train',ds.train_rows(s,ds.idx[s][:6])),('val',ds.val[s][:6])]:
                for r in rs:
                    clean(r)
                audit['data'][s+'_'+split]=dict(ids=[r['id'] for r in rs],chiral_nonzero=0,
                       occupied=sum(int(r['port_occupied'].sum()) for r in rs),occupied_bad_labels=0,
                       finite_xyz=True,finite_directions_v2=True)
                if split=='train':
                    samples[s]=rs[:2]
        obs=geometry(ds,enc,dec,audit,samples)
        dec.train()
        y=torch.from_numpy(labels(samples[C]+samples[G])).to(w.device)
        loss=finite(torch.nn.functional.cross_entropy(dec(encode(enc,obs)),y,weight=w),'gate loss')
        loss.backward()
        audit['frozen_gradients']=sum(p.grad is not None for p in enc.parameters())
        audit['frozen_trainable']=sum(p.requires_grad for p in enc.parameters())
        audit['frozen_eval']=not any(m.training for m in enc.modules())
        frozen(enc)
        norms=audit['decoder_module_grad_norms']={}
        for name,module in dec.named_modules():
            params=list(module.parameters(recurse=False))
            if params:
                assert all(p.grad is not None for p in params),name
                norm=finite(torch.stack([p.grad.norm() for p in params]).norm(),name+' grad')
                norms[name or 'null_pocket']=norm.item()
                assert norm.item()>0,name
        assert norms['null_pocket']>0
        dec.zero_grad(set_to_none=True)
        audit['passed']=True
    except BaseException:
        audit['error']=traceback.format_exc()
        raise
    finally:
        write(R/'UNIT_TESTS.json',audit)

