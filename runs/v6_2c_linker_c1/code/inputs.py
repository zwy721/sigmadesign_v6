"""v6-2b immutable train/val adapters and clean-pose supervision."""
import os, json, hashlib, io, zlib, datetime
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
import reader
from sigmadesign5 import templates as tpl, soft_labels as soft
from sigmadesign5.connection_input import Layouts

JOB,BIG,V6,V5,CKPT=map(lambda x:Path(os.environ[x]),('JOB','BIG','V6','V5','SIGMADOCK_CHECKPOINT'))
CACHE=BIG.parent/'v6_2b_geom_cache'
C0=V5/'experiments/2026-12/13/shared_connector_joint/runs/step_000000/checkpoint.pt'
SEED=20261217
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_text())
def save(p,obj):
    q=p.with_name(p.name+'.part')
    q.write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
    q.replace(p)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def verify():
    files={CACHE/'bodies_bare_geom_union.pt':'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05',
        CACHE/'geom_linker.sqlite':'1997d7878ae25e67be603fcdfeec5e01d32df39937d7a9902c6fee2e29948adb',
        CACHE/'cd_linker_bare.sqlite':'39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df',
        CKPT:read(V6/'logs/assets.json')[str(CKPT)],C0:read(V5/'experiments/2026-12/13/connection_autonomous_overnight/runs/FINAL_SELECTION.json')['sha256']}
    for p,h in files.items():assert sha(p)==h,p
    return {str(k):v for k,v in files.items()}

class FastLayouts(Layouts):
    """Same lexicographic domain as v5, combining single-only site blocks."""
    @lru_cache(32768)
    def pair_block(self,k,h):
        a,b=self.bodies[k],self.bodies[h]
        return [(i,j,opt) for i in range(len(a['site'])) for j in range(len(b['site']))
                if len(opt:=tpl.legal_options(a,i,b,j))]
    def _make(self,keys):
        from sigmadesign5.connection_input import Layout
        bodies=tuple(self.bodies[k] for k in keys)
        def offsets(name):return np.cumsum([0]+[len(b[name]) for b in bodies]).tolist()
        atom,site,d=map(offsets,('q','site','tip'))
        ends=[(f,s) for f,b in enumerate(bodies) for s in range(len(b['site']))]
        row=[]
        for f,k in enumerate(keys):
            for g in range(f+1,len(keys)):
                offset=torch.tensor([d[f],d[g],0])
                for a,b,x in self.pair_block(k,keys[g]):
                    row.append((a+site[f],b+site[g],x+offset))
        row.sort(key=lambda z:z[:2])
        pairs=torch.tensor([(a,b) for a,b,_ in row],dtype=torch.long).reshape(-1,2)
        allowed=torch.zeros((len(row),len(tpl.BOND_NAMES)),dtype=torch.bool)
        allowed[:,:2]=True
        def cat(name):return torch.cat([b[name] for b in bodies])
        result=Layout(bodies,ends,torch.from_numpy(np.repeat(np.arange(len(keys)),np.diff(atom))),
            torch.cat([b['site']+a for b,a in zip(bodies,atom)]),
            torch.from_numpy(np.repeat(np.arange(len(ends)),np.concatenate([np.diff(b['offsets']) for b in bodies]))),
            d,cat('q'),cat('tip'),cat('x'),cat('desc'),
            torch.cat([b['edge']+a for b,a in zip(bodies,atom)],1),cat('attr'),pairs,allowed,[x for _,_,x in row])
        result.atom_pairs={(ends[a][0],int(bodies[ends[a][0]]['site'][ends[a][1]]),ends[b][0],
                            int(bodies[ends[b][0]]['site'][ends[b][1]])):j for j,(a,b,_) in enumerate(row)}
        result.total=sum(map(len,result.options))
        return result

def clean_cost(r,f,g,a,b,sa,sb,left,right,choices):
    # peer_local is the fitted opposite anchor in this fragment's frame.
    R,T=r['R0'].astype(float),r['T0'].astype(float)
    x=left['q'][a].numpy()@R[f].T+T[f]
    y=right['q'][b].numpy()@R[g].T+T[g]
    da=tpl.label_distance(left,sa,choices[:,0],(y-T[f])@R[f])
    db=tpl.label_distance(right,sb,choices[:,1],(x-T[g])@R[g])
    cost=np.hypot(da,db)/np.sqrt(2.)
    assert np.isfinite(cost).all() and len(cost)
    return cost

class Data:
    def __init__(self):
        self.bank=reader.load_bank(CACHE,V6/'runs/v6_2a_bare_port_union')
        self.alt=reader.Alternatives(self.bank)
        assert len(self.bank.bodies)==2183 and '920/C1CCCCCCCCC1' not in self.bank.bodies
        assert all(b['single_only'] and not b['x'][:,9].any() for b in self.bank.bodies.values())
        self.layouts=FastLayouts(self.bank.bodies)
        self.layouts.get=lru_cache(384)(self.layouts._make)
        self.db={k:reader.connect(CACHE,v) for k,v in [('g','geom_linker'),('c','cd_linker_bare')]}
        self.pdb=[reader.connect(V5/'runs/crossdocked2020/data/train','official'),
                  reader.connect(V6/'runs/v6_1_decoration','additional_pockets')]
        self.train={k:reader.sample_index(db,'train') for k,db in self.db.items()}
        self.val={k:reader.sample_index(db,'val') for k,db in self.db.items()}
        rng=np.random.default_rng(SEED)
        seen=[x for x in self.val['g'] if x[-1]==1]
        unseen=[x for x in self.val['g'] if x[-1]==0]
        assert len(unseen)==379 and len(self.val['c'])==5197
        self.val['g']=sorted(unseen+[seen[j] for j in rng.choice(len(seen),621,replace=False)])
        assert len(self.train['g'])==137260 and len(self.train['c'])==77279
        assert self.db['g'].execute("select count(*) from weights where abs(weight-min(1.,5./frequency))<1e-12").fetchone()[0]==46058
        w=np.array([x[3] for x in self.train['g']])
        self.cdf=np.cumsum(w)/w.sum()
        self.sites={k:{v:j for j,v in enumerate(b['site'].tolist())} for k,b in self.bank.bodies.items()}
    def record(self,k,split,i):
        assert split in ('train','val')
        r=reader.get_example(self.db[k],split,int(i))
        assert r['split']==split and r['id']==i and not r['quarantined'] and r['n']==len(r['edges'])+1
        return r
    @lru_cache(256)
    def pocket(self,h):
        assert h
        for db in self.pdb:
            row=db.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if row:
                return torch.load(io.BytesIO(zlib.decompress(row[0])),weights_only=True,map_location='cpu')
        raise KeyError(h)
    @lru_cache(32768)
    def options(self,k,a,h,b):
        sa,sb=self.sites[k][a],self.sites[h][b]
        left,right=self.bank.body(k),self.bank.body(h)
        op=tpl.legal_options(left,sa,right,sb).numpy()
        assert len(op) and np.all(op[:,2]==1)
        return sa,sb,left,right,op[:,:2]
    def costs(self,r):
        for f,a,g,b,_,_ in r['edges']:
            yield clean_cost(r,f,g,a,b,*self.options(r['keys'][f],a,r['keys'][g],b))
    def example(self,k,split,i,audit=False):
        r=self.record(k,split,i)
        keys=tuple(r['keys'])
        l=self.layouts.get(keys)
        assert not l.x[:,9].any() and np.array_equal(l.x.numpy(),r['x'])
        # States have already passed both sweeps of the v6-2b tree CSP.
        # Group by endpoint atom *per incident edge*, then intersect both
        # direction sets with actual legal_options. No independent atom product.
        inc=[[] for _ in keys]
        for j,(f,a,g,b,u,v) in enumerate(r['edges']):
            inc[f].append((j,r['source_map'][f][a]))
            inc[g].append((j,r['source_map'][g][b]))
        ends={}
        for f,rows in enumerate(r['legal_states']):
            assert rows.shape[1]==len(inc[f])+2
            for group in np.unique(rows[:,-1]):
                orders=r['order_groups'][f][group]
                assert orders
                block=rows[rows[:,-1]==group]
                row=block[0]
                self.alt.patterns(r,f,row)
                atoms=self.alt.local_atoms(r,f,row)
                for col,(j,src) in enumerate(inc[f]):
                    a=atoms[col]
                    assert all(order[a]==src for order in orders)
                    ends.setdefault((j,f),{}).setdefault(a,set()).update(block[:,col].tolist())
                if audit:
                    for state in block:
                        assert self.alt.patterns(r,f,state) and self.alt.local_atoms(r,f,state)==atoms
        positive=np.zeros(len(l.pairs),bool)
        refs=[];equiv=[];costs=[]
        for j,((f,a,g,b,u,v),cost) in enumerate(zip(r['edges'],self.costs(r),strict=True)):
            if f>g: f,g,a,b,u,v=g,f,b,a,v,u
            e0=l.atom_pairs[f,a,g,b]
            ref=l.options[e0].numpy()[:,:2]-[l.candidate_offsets[f],l.candidate_offsets[g]]
            assert np.any((ref[:,0]==u)&(ref[:,1]==v))
            if r['edges'][j][0]!=f:
                cost=clean_cost(r,f,g,a,b,*self.options(keys[f],a,keys[g],b))
            assert len(ref)==len(cost)
            refs.append(e0);costs.append(torch.from_numpy(cost))
            eq=[]
            for x,U in ends[j,f].items():
                for y,V in ends[j,g].items():
                    e=l.atom_pairs.get((f,x,g,y))
                    if e is None:continue
                    opts=self.options(keys[f],x,keys[g],y)[-1]
                    if any(i in U and j2 in V for i,j2 in opts.tolist()):
                        positive[e]=True;eq.append(e)
            assert e0 in eq
            equiv.append(sorted(eq))
        assert len(set(refs))==r['n']-1
        return NS(k=k,r=r,l=l,positive=torch.from_numpy(positive),refs=refs,equiv=equiv,costs=costs)
    def draw(self,stage,rng):
        g=8 if stage==1 else 2
        return [('c',self.train['c'][i][0],bool(rng.random()<.15)) for i in rng.integers(len(self.train['c']),size=8-g)]+[
                ('g',self.train['g'][i][0],True) for i in np.searchsorted(self.cdf,rng.random(g))]

def calibrate_part(spec):
    k,ids=spec
    vals=[]
    for i in ids:
        for c in _cal_data.costs(_cal_data.record(k,'train',i)):
            delta=c-c.min()
            if delta.max()>0:vals.append(float(np.median(delta[delta>0])))
    return k,vals

def calibration(data):
    import multiprocessing as mp
    global _cal_data
    assert not torch.cuda.is_initialized()
    _cal_data=data
    tasks=[(k,[v[0] for v in rows[j:j+256]]) for k,rows in data.train.items() for j in range(0,len(rows),256)]
    values={'g':[],'c':[]}
    with mp.get_context('fork').Pool(8) as pool:
        for k,v in pool.imap(calibrate_part,tasks):values[k].extend(v)
    result={}
    for k,v in values.items():
        cfg=dict(method=soft.METHOD,cost=soft.COST,scale=soft.SCALE,scope=['NoBond','SINGLE'],tau_A=float(np.median(v)),
                 edges_with_positive_delta=len(v),train_rows=len(data.train[k]))
        soft.validate(cfg);result[k]=cfg
    return result
