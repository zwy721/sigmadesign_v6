"""Paired CD-only data streams. Import the sealed decoder and reader in read-only mode."""
import hashlib
import json
import os
import time
import numpy as np
import torch
import reader
from sigmadesign6.common import T,CKPT,read,write,path,rows,now,sha
from protocol import R,BIG,SRC,OLD,C,G,LABELS,SEED,Panel,Data,inputs,labels,probs,score,KEYS
from model_v15 import Pockets,clean,observe,encode,finite

V15=path('V15')
INIT=V15/'best_decoration_v15.pt'
INIT_HASH='a11de5215ea689fd984f8dd2df8f13460a5851bb2a8bf70e7723a847a9d416bb'
CLEAR=OLD/'tmp/clear.npz'
ARMS={
    'A':dict(name='cd_scratch',file='best_armA_cd_scratch.pt',steps=20000,every=2000,lr=.0003,patience=None),
    'B':dict(name='geom_to_cd_ft',file='best_armB_geom_to_cd.pt',steps=15000,every=1500,lr=.0001,patience=4)
}
SPLITS=('all','seen','unseen')
GROUPS=SPLITS+('sp2','sp3_2','sp3_3','unseen_sp3_3')
START=time.monotonic()
STATE=dict(started=now(),gpu=3,pid=os.getpid(),stage='启动',arms={a:dict(step=0,history=[]) for a in ARMS})


def update(stage,**kw):
    STATE.update(stage=stage,time=now(),elapsed_s=round(time.monotonic()-START,2),**kw)
    write(R/'STATE.json',STATE)
    lines=['# v6-2d-deco · '+stage,'',f"{STATE['time']}　物理 GPU 3　累计 {STATE['elapsed_s']} 秒",'']
    for arm,s in STATE['arms'].items():
        lines.append(f"- {arm}　{s['step']:,}/{ARMS[arm]['steps']:,} 步　最佳步 {s.get('best_step','—')}　未刷新 {s.get('stale',0)} 轮　最近损失 {s.get('loss','—')}")
    if 'detail' in STATE:
        lines.append(STATE['detail'])
    lines+=['','|实验臂|步数|全体 AP|已见 AP|严格未见 AP|严格未见 macro-F1|主分|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm,s in STATE['arms'].items():
        for h in s['history']:
            lines.append(f"|{arm}|{h['step']}|{h['all']:.6f}|{h['seen']:.6f}|{h['unseen']:.6f}|{h['macro_f1']:.6f}|{h['score']:.6f}|")
    write(R/'LIVE_PROGRESS.md','\n'.join(lines)+'\n')
    print(now(),stage,[(a,s['step'],s.get('best_step')) for a,s in STATE['arms'].items()],kw,flush=True)


def check_inputs():
    pins=inputs()
    extra={INIT:INIT_HASH, CLEAR:'674e0ec86abb98578d709dbe5f4c9952ce33137a1cbacad084daf5625da5a03f',
           V15/'CONFIG.json':'b981665ce5ad1232f997238d2db0f5e9cec22ce4cc1ac5faffd30ae1148b1928',
           V15/'RESULTS.json':'9e65f8d610b4cc3f283d73ab8e9a5493e8dbafa5f370787f8f0299a2fb526329',
           V15/'UNIT_TESTS.json':'1a4e3d5cba10d56fa29ff48a7ff61e308ea640b980b3ea4b8765745869b3da41',
           T/'cache.pkl':read(T/'SPLIT_AUDIT.json')['cache_sha256']}
    for p,h in extra.items():
        assert sha(p)==h,str(p)
    cfg=read(V15/'CONFIG.json')
    assert cfg['inputs']==pins and read(V15/'UNIT_TESTS.json')['passed']
    for name in ('protocol.py','model_v15.py','train_v15.py','gates.py','accept.py'):
        p=V15/'code'/name
        assert sha(p)==cfg['code'][name]
        extra[p]=sha(p)
    assert cfg['seed']==SEED
    return {**pins,**{str(k):v for k,v in extra.items()}}


class CD(Data):
    def __init__(self):
        self.pockets=Pockets()
        self.db={s:reader.connect(SRC,s) for s in (C,G)}
        tr=reader.sample_index(self.db[C],'train')
        assert len(tr)==84662 and len({q[1] for q in tr})==7600
        self.ids=np.array([q[0] for q in tr])
        self.counts=np.zeros(6,dtype=np.int64)
        self.occupied=0
        for i,g,*_ in tr:
            row=reader.get_example(self.db[C],'train',i)
            assert row['id']==i and row['split']=='train' and row['parent']==g and row['pocket_sha256']
            clean(row)
            self.occupied+=int(row['port_occupied'].sum())
            self.counts+=np.bincount(row['target_dec'][row['active']],minlength=6)
        assert self.counts.tolist()==read(T/'SPLIT_AUDIT.json')['train']['labels']
        self.weights=np.minimum(6.,np.sqrt(self.counts[0]/self.counts))
        self.val={}
        for s in (C,G):
            self.val[s]=[reader.get_example(self.db[s],'val',i) for i,*_ in reader.sample_index(self.db[s],'val')]
            for row in self.val[s]:
                clean(row)
                assert row['split']=='val' and row['seen_murcko'] in (0,1) and (row['pocket_sha256'] is None)==(s==G)
        assert not {r['parent'] for r in self.val[C]} & {q[1] for q in tr}
        self.panels={k:Panel(v) for k,v in self.val.items()}
        self.byid={r['id']:r for r in self.val[C]}
        self.donors={int(r['id']):int(r['donor']) for r in rows(T/'shuffle.csv')}
        assert set(self.byid)==set(self.donors)==set(self.donors.values())
        assert all(self.byid[i]['parent']!=self.byid[j]['parent'] and self.byid[i]['pocket_sha256']!=self.byid[j]['pocket_sha256']
                   for i,j in self.donors.items())
        cd,ge=self.panels[C],self.panels[G]
        assert [cd.size(k) for k in SPLITS]==[(512,5600,63139),(266,2960,26673),(246,2640,36466)]
        assert cd.size('unseen_sp3_3')==(28,291,644)
        assert ge.size('all')==(3992,3992,47267) and ge.size('unseen')==(788,788,11028)
        self.cache={C:[],G:[]}
        with np.load(CLEAR,allow_pickle=False) as f:
            assert np.array_equal(f['ids'],list(self.byid)) and np.array_equal(f['y'],cd.y)
            self.clear=cd.scores(f['p'],GROUPS)
        self.old=read(V15/'RESULTS.json')
        for k,hist in self.old['v61a_clear'].items():
            assert all(self.clear[k][m]==hist[m] for m in KEYS),k

    def summary(self,arm,dec,enc,step):
        m=self.panels[C].scores(probs(self.predict(enc,dec,C)),SPLITS)
        val=dict(arm=arm,step=step,cd=m,score=score(m['unseen']))
        write(R/f'val_{arm}_{step:05d}.json',val)
        return val


class Stream:
    def __init__(self,ds):
        self.ds=ds
        self.rngs=[np.random.default_rng(SEED+j) for j in range(3)]
        self.digest=hashlib.sha256()
        self.dropped=0

    def draw(self):
        order,drop,jitter=self.rngs
        ids=order.choice(self.ds.ids,12,replace=False).tolist()
        rows=self.ds.train_rows(C,ids)
        flags=(drop.random(12)<.05).tolist()
        self.dropped+=sum(flags)
        obs=[observe(r,self.ds.pockets,drop=f,rng=jitter) for r,f in zip(rows,flags,strict=True)]
        assert [not len(o.pocket_pos) for o in obs]==flags
        t=[o.time.item() for o in obs]
        digest=hashlib.sha256(json.dumps([ids,flags,t]).encode())
        for o in obs:
            digest.update(o.core_pos.numpy().tobytes())
            digest.update(o.tip.numpy().tobytes())
        self.digest.update(digest.digest())
        return obs,torch.from_numpy(labels(rows)).to('cuda:0'),dict(ids=ids,drop=flags,t=t,pose_sha256=digest.hexdigest())
