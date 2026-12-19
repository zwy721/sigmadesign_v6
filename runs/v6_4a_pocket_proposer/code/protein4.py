"""Protein-only, normalized by real protein atoms. The supplied pocket is already localized."""
from base4 import *
from gpu4 import gpu,encoder,finger
import reader,csv,gzip,io,zlib
import numpy as np
import torch
from torch_geometric.data import Data,Batch
from unittest.mock import patch

def roster(split):
    name=split+'.csv.gz'
    assert sha(R/name)==read('POCKET_SPLIT_AUDIT.json')['digests'][name]
    with gzip.open(R/name,'rt') as f:return list(csv.DictReader(f))

class Pockets:
    def __init__(self,final=False):
        locked={x['pocket'] for x in roster('test_dev')}
        if final:
            assert sha(R/'FINAL_SELECTION.json')==(R/'FINAL_SELECTION.sha256').read_text().split()[0]
            self.allowed=locked
        else:
            self.allowed={x['pocket'] for part in ('train','val_select') for x in roster(part)}
            assert self.allowed.isdisjoint(locked)
        self.dbs=[reader.connect(V/'runs/crossdocked2020/data/train','official'),
                  reader.connect(D/'runs/v6_1_decoration','additional_pockets')]
    def get(self,h):
        assert h in self.allowed
        for db in self.dbs:
            row=db.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if row:
                return torch.load(io.BytesIO(zlib.decompress(row[0])),map_location='cpu',weights_only=True)
        raise Blocked('Missing protein input '+h)

class OnlyGraph:
    def __init__(self,p):self.p=p
    def __getitem__(self,key):
        assert key=='graph','forbidden field '+str(key)
        return self.p[key]

def canonical(pos,real):
    # Row-vector axes. Break ties by protein row, including at floating-point precision.
    x=pos.to(torch.float64)
    assert torch.isfinite(x).all() and real.sum()>=3
    c=x[real].mean(0)
    v=x[real]-c
    def far(v):
        norm2=v.square().sum(1)
        best=norm2.max()
        if best<=1e-16:raise Blocked('Degenerate protein-only reference frame')
        j=int(torch.nonzero(norm2>=best-1e-12*best.clamp_min(1))[0,0])
        return v[j]/v[j].norm(),j
    a,i=far(v)
    b,j=far(v-(v@a).unsqueeze(1)*a)
    q=torch.stack((a,b,torch.linalg.cross(a,b)),dim=1)
    assert (q.T@q-torch.eye(3,dtype=q.dtype)).abs().max()<1e-10 and abs(float(torch.linalg.det(q))-1.)<1e-10
    return ((x-c)@q).float(),c,q,(i,j)

def protein(payload,h):
    g=payload['graph']
    node=g['node_entity']
    assert ((node==4)|(node==5)).all()
    pos,c,q,axes=canonical(g['pos'],node==4)
    # Exact protein projection of get_global_interaction_graph. No ligand nodes or dummy edges.
    f=torch.full((len(node),),-1,dtype=torch.long)
    d=Data(**{k:g[k].clone() for k in ('x','node_entity','edge_index','edge_entity','edge_attr','mask','residue_types')},
           ref_pos=pos,frag_atom_idx=f,frag_counter=f.clone(),frag_idx_map=f.clone(),
           protein_embeddings={'positional_embeddings':g['positional_embeddings'],'esm_embeddings':g.get('esm_embeddings')})
    assert d.x.shape==(len(node),10) and torch.isfinite(d.x).all() and torch.isfinite(pos).all()
    return h,d,(c,q,axes)

def graph_hash(rec):
    h,g,_=rec
    w=hashlib.sha256(h.encode())
    for t in (g.x,g.node_entity,g.edge_index,g.edge_entity,g.edge_attr,g.mask,g.residue_types,g.ref_pos,g.protein_embeddings['positional_embeddings']):
        w.update(t.contiguous().numpy().tobytes())
    return w.hexdigest()

@torch.no_grad()
def features(enc,rows,t=1.):
    from sigmadesign5.connection_input import SCALE
    import sigmadesign5.net.model as equiv
    assert not enc.training and not torch.is_autocast_enabled()
    device=next(enc.parameters()).device
    b=Batch.from_data_list([g.clone() for h,g,f in rows])
    p=b.ref_pos/SCALE
    b=enc.native._update_batch(b,pos_0=p,pos_t=p)
    a,j=b.edge_index
    assert torch.equal(b.batch[a],b.batch[j])
    assert b.edge_index.shape[1]==sum(s[1].edge_index.shape[1] for s in rows)
    groups=b.batch[a[b.mask[a]&b.mask[j]]]
    select=[torch.where(groups==k)[0].to(device) for k in range(len(rows))]
    base=equiv.init_edge_rot_mat
    def frame(x):
        assert len(x)==len(groups)
        y=x.new_empty(len(x),3,3)
        with torch.random.fork_rng(devices=[device.index]):
            for (h,_,_),idx in zip(rows,select,strict=True):
                torch.cuda.manual_seed(seed('edge_frame',h))
                y[idx]=base(x[idx])
        assert torch.isfinite(y).all()
        return y
    with patch.object(equiv,'init_edge_rot_mat',frame):
        tt=torch.full((len(rows),),t,device=device,dtype=torch.float32)
        out=enc.native.model(b.to(device),tt,return_scalar_features=True)
    if not torch.isfinite(out).all():raise FloatingPointError('non-finite protein features')
    assert out.dtype==torch.float32 and out.shape==(len(p),128)
    return out.cpu().split([len(g.ref_pos) for _,g,_ in rows])

def rigid(g,rng):
    q,_=torch.linalg.qr(torch.randn((3,3),dtype=torch.float64,generator=rng))
    q[:,-1]*=torch.linalg.det(q).sign()
    return dict(g,pos=g['pos'].double()@q+torch.randn(3,generator=rng,dtype=torch.float64)*10.)

def gate():
    assert read('STATE.json')['status']=='RUNNING'
    assert read('INPUT_LOCK.json')==assets()
    assert not (R/'UNIT_TESTS.json').exists()
    ids=[h for split in ('train','val_select') for h in sorted({x['pocket'] for x in roster(split)},
         key=lambda h:digest(20261218,'protein-check',h))[:8]]
    assert len(set(ids))==16
    rec=dict(stage='protein',ids=ids,passed=False,t=1.0,ligand_field_access='restricted graph only',rng='SHA256 JSON [edge_frame,pocket_sha256]',
             axis='center real atoms, furthest and furthest orthogonal residual, first row within 1e-12 relative tie, reject degenerate')
    try:
        state('0-protein','纯蛋白编码器门控，重新核验 GPU 3 与冻结权重')
        dev=gpu('protein')
        enc=encoder(dev);rec['frozen_before']=finger(enc)
        source=Pockets();pg=[source.get(h)['graph'] for h in ids]
        rows=[protein(OnlyGraph(dict(graph=g)),h) for h,g in zip(ids,pg)]
        rec['nodes']=[len(g.ref_pos) for _,g,_ in rows]
        state('0-protein','开始纯蛋白编码与刚体、真实拼批验证')
        # Include virtual nodes in output comparisons.
        x=features(enc,[rows[0]])[0]
        changed=dict(graph=pg[0],ligand=object(),xyz='forbidden',R0=object(),edges=object(),labels=object())
        bad=protein(OnlyGraph(changed),ids[0])
        y=features(enc,[bad])[0]
        rec['tamper_diff']=(x-y).abs().max().item()
        assert graph_hash(bad)==graph_hash(rows[0]) and torch.equal(x,y),'Ligand isolation'
        rng=torch.Generator().manual_seed(642000)
        rec['rigid_diff']=[]
        for k in (0,1,8):
            ref=features(enc,[rows[k]])[0]
            alt=features(enc,[protein(OnlyGraph(dict(graph=rigid(pg[k],rng))),ids[k])])[0]
            err=(ref-alt).abs().max().item()
            rec['rigid_diff'].append(err)
            assert err<1e-4,('protein SE(3)',k,err)
        rec['time_sanity']={}
        rec['batch_diff']=[]
        for t in (1.,.01):
            packed=[x for j in range(0,16,8) for x in features(enc,rows[j:j+8],t)]
            rec['time_sanity'][str(t)]=dict(finite=True,mean_node_norms=[u.norm(dim=1).mean().item() for u in packed],
                between_pocket_variance=torch.stack([u.mean(0) for u in packed]).var(dim=0).mean().item())
            if t==1.:
                for k,row in enumerate(rows):
                    delta=(features(enc,[row])[0]-packed[k]).abs().max().item()
                    rec['batch_diff'].append(delta)
                    assert delta<1e-5,('individual vs real batch of 8',k,delta)
                other=features(enc,rows[:8][::-1])
                rec['reversed_order_diff']=max((a-b).abs().max().item() for a,b in zip(packed[:8],other[::-1]))
                assert rec['reversed_order_diff']<1e-5,rec['reversed_order_diff']
        rec.update(cross_edges=0,frozen_after=finger(enc),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        assert rec['frozen_before']==rec['frozen_after'] and sha(CKPT)==PINS[CKPT]
        rec['passed']=True
    finally:
        write('UNIT_TESTS.json',dict(protein=rec,training_steps=0))
    state('0-protein','纯蛋白门控通过，未提取测试口袋特征',max_delta=max(rec['batch_diff']))
if __name__=='__main__':execute('0-protein',gate)
