from base4 import *
import csv,gzip,random
import numpy as np,torch
from model4 import encode_targets,finite,nll,IGNORE
from cache4 import version
from protein4 import roster
def data_rows(s):
    file=s+'_tokens.csv.gz'
    assert sha(R/file)==read('VOCAB_AUDIT.json')['labels_sha'][s]
    with gzip.open(R/file,'rt') as f:
        return list(csv.DictReader(f))

class DataSet:
    def __init__(self,part):
        self.part=part
        self.geo=part.startswith('geom_')
        xs=data_rows(part)
        if part=='geom_val':xs=[x for x in xs if int(x['unseen_scaffold'])]
        self.bags=[tuple(map(int,r['bag'].split())) for r in xs]
        self.inputs,self.labels=encode_targets(self.bags)
        self.ids=np.asarray([int(x['id']) for x in xs])
        self.parents=[x['parent'] for x in xs]
        self.cores=np.load(R/'core_static.npz')['heavy']
        self.aux=torch.tensor([[sum(self.cores[list(bag)]),len(bag)] for bag in self.bags],dtype=torch.float32)
        self.n=len(xs)
        self.double=np.array([bool(int(r.get('double_unseen',0))) for r in xs])
        self.parent_unseen=np.array([bool(int(r.get('parent_unseen',0))) for r in xs])
        if self.geo:
            self.pockets=[None]*len(xs)
            self.weights=np.asarray([float(x.get('weight',1)) for x in xs])
            if part=='geom_train':assert digest(self.weights.tolist())==read('VOCAB_AUDIT.json')['weight_sha']
        else:
            rec=roster(part)
            assert all(a['id']==b['id'] and a['parent']==b['parent'] for a,b in zip(xs,rec,strict=True))
            self.pockets=[x['pocket'] for x in rec]
            self.parents=[x["identity"] for x in rec]
    def get(self,idx,dev):
        return tuple(t[idx].to(dev) for t in (self.inputs,self.labels,self.aux))

class Store:
    def __init__(self,also_train=False,final=False):
        self.index={};self.maps={};self.donors={}
        label='test_dev' if final else 'development'
        if final:assert sha(R/'FINAL_SELECTION.json')==(R/'FINAL_SELECTION.sha256').read_text().split()[0]
        doc=read('CACHE_'+label+'.json')
        assert doc['version']==version() and doc['version_sha']==digest(doc['version'])
        self.root=BIG/label
        for part,s in doc['splits'].items():
            if part=='train' and not also_train:continue
            fp=self.root/(part+'.json')
            assert sha(fp)==s['index_sha']
            meta=read(fp)
            assert meta['version']==doc['version_sha']
            scope=sorted({x['pocket'] for x in roster(part)})
            assert scope==sorted(meta['index']) and digest(scope)==s['protein_members_sha']
            for h,row in meta['index'].items():
                assert h not in self.index and row['key']==digest(h,row['graph'],meta['version'])
                self.index[h]=row
            for f,checksum in meta['shards'].items():
                assert sha(self.root/f)==checksum
                self.maps[f]=np.load(self.root/f,mmap_mode='r',allow_pickle=False)
                assert self.maps[f].dtype==np.float32 and self.maps[f].shape[1]==152
            if part!='train':
                dn=part+'_DONORS.json'
                assert sha(R/dn)==s['donor_sha']
                self.donors=read(dn)
                assert sorted(self.donors)==scope
                for h,d in self.donors.items():
                    assert h!=d and all(self.index[h][k]!=self.index[d][k] for k in ('target','pdb'))
    def one(self,h):
        item=self.index[h]
        return self.maps[item['file']][item['start']:item['end']]
    def pack(self,ids,dev):
        real=torch.tensor([h is not None for h in ids],dtype=torch.bool)
        if not real.any():return None,None,real.to(dev)
        arrays=[self.one(h) if h is not None else None for h in ids]
        n=max(len(a) for a in arrays if a is not None)
        z=np.zeros((len(ids),n,152),np.float32);mask=np.zeros((len(ids),n),bool)
        for j,a in enumerate(arrays):
            if a is not None:z[j,:len(a)]=a;mask[j,:len(a)]=True
        return torch.from_numpy(z).to(dev),torch.from_numpy(mask).to(dev),real.to(dev)

def seed_all(k):
    random.seed(k);np.random.seed(k);torch.manual_seed(k)

def draw(cd,geo):
    cfg=read('CONFIG.json')['random_streams']
    rng=np.random.default_rng(cfg['cd_batches'])
    ids=np.stack([rng.choice(cd.n,16,replace=False) for _ in range(20000)])
    drops=np.random.default_rng(cfg['cd_drop']).random((20000,16))<.05
    w=geo.weights
    gi=np.random.default_rng(cfg['geom_batches']).choice(geo.n,(20000,16),replace=True,p=w/w.sum())
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    q=R/'batch_streams.npz'
    np.savez_compressed(q,cd=ids.astype('i4'),drop=drops,geom=gi.astype('i4'))
    def h(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    desc=dict(sha=sha(q),CD_ids=h(cd.ids[ids]),dropped=h(drops),shared_first_15000=h(cd.ids[ids[:15000]]),
       shared_drop_first_15000=h(drops[:15000]),probe_first_8000=h(cd.ids[ids[:8000]]),GEOM_ids=h(geo.ids[gi]),
       numpy=np.__version__,seeds=cfg,policy='indices within sorted frozen split files. Uniform no replacement per CD batch. K=5 replacement within GEOM.')
    write('STREAMS.json',desc)

def backprop(net,ds,idx,drops,store,dev,micro):
    b=len(idx)
    nonnull=0 if ds.geo else sum(not bool(d) for d in drops)
    values=[];nlls=[];auxs=[]
    for k in range(0,b,micro):
        sub=idx[k:k+micro]
        ids=[None if ds.geo or d else ds.pockets[i] for i,d in zip(sub,drops[k:k+micro],strict=True)]
        x,mask,real=store.pack(ids,dev)
        v,y,goal=ds.get(sub,dev)
        raw,allowed,aux=net(v,x,mask,real)
        t,seq=nll(raw,allowed,y)
        loss=seq.sum()/b
        if any(h is not None for h in ids):
            err=torch.nn.functional.huber_loss(aux,goal,reduction='none').mean(-1)
            aux_loss=(err*real).sum()/nonnull
            loss=loss+.1*aux_loss
            auxs.append(aux_loss.detach())
        finite(raw,t,aux,loss)
        loss.backward()
        values.append(loss.detach());nlls.append(seq.detach().sum()/b)
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    zero=grad.detach()*0.
    return torch.stack([sum(values),sum(nlls),sum(auxs,zero),grad])
