"""Pinned inputs, sampling law and direction-level validation."""
import time
from functools import partial
import numpy as np
import torch
from rdkit import Chem
import reader
from sigmadesign6.common import D,V,T,CKPT,path,read,write,rows,sha,now
from sigmadesign6.metrics import metrics
from sigmadesign6.chemistry import LABELS,SP3
from model_v15 import Pockets, observe, encode, finite, clean

R,BIG,SRC,OLD = map(path, ('R','BIG','CACHE_IN','OLD'))
G,C = 'geom_deco','cd_deco_clean'
SEED,STEPS,INTERVAL = 20261217,40000,2000
PIN = {G:'58c59ba8cff3c0f2b3d9f957e24ef8cfcfbc31adb5912478a2136fd54c63203a',
       C:'7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a'}
KEYS = ('pr_auc','nonH_f1','macro_f1')
START = time.monotonic()
STATE = dict(started=now(),step=0,history=[],stage='校验输入',gpu=3)


def update(stage=None,**kw):
    STATE.update(kw,time=now(),elapsed_s=round(time.monotonic()-START,2))
    if stage:
        STATE['stage']=stage
    write(R/'STATE.json',STATE)
    lines=['# v6-2c-deco · '+STATE['stage'],'',f"{STATE['time']}　物理 GPU 3　{STATE['step']:,} / 40,000 步　用时 {STATE['elapsed_s']} 秒",'']
    lines.extend(f'- {k} = {STATE[k]}' for k in ('loss','nll','best_step','stale','drop_rate','detail') if k in STATE)
    lines += ['','每格为非氢 AP / macro-F1。','',
        '|步数|CD 全体|CD 已见 266|CD 未见 246|GEOM 全体|GEOM 未见 788|未见主分|耐心计数|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for h in STATE['history']:
        cells = [f"{h[k]['pr_auc']:.5f} / {h[k]['macro_f1']:.5f}" for k in ('cd','seen','unseen','geom','geom_unseen')]
        lines.append(f"|{h['step']}|"+'|'.join(cells)+f"|{h['score']:.6f}|{h['stale']}|")
    write(R/'LIVE_PROGRESS.md','\n'.join(lines)+'\n')
    print(now(),STATE['stage'],STATE['step'],kw,flush=True)


def inputs():
    assert sha(CKPT)==read(D/'logs/assets.json')[str(CKPT)]
    for source,digest in PIN.items():
        assert sha(SRC/(source+'.sqlite'))==digest,source
    assert read(T/'SPLIT_AUDIT.json')['passed']
    assert sha(T/'shuffle.csv')==read(OLD/'DEEP_AUDIT.json')['shuffle_sha256']
    assert PathReader()==(D/'runs/v6_2b_geom_cache/code/reader.py').resolve()
    refs=[CKPT,PathReader(),T/'shuffle.csv',T/'physical_200.csv',OLD/'DEEP_AUDIT.json',
          OLD/'code/placement.py',D/'sigmadesign6/network.py',D/'sigmadesign6/metrics.py',
          path('FINAL')/'patch/sigmadesign5/connection_input.py']
    return {**{str(p):sha(p) for p in refs}, **{str(SRC/(s+'.sqlite')):v for s,v in PIN.items()}}


def PathReader():
    from pathlib import Path
    return Path(reader.__file__).resolve()


def labels(rs):
    return np.concatenate([r['target_dec'] for r in rs]).astype(np.int64)


class Data:
    def __init__(self):
        self.pockets = Pockets()
        self.db = {s:reader.connect(SRC,s) for s in PIN}
        self.idx,self.val,self.stats = {},{},{}
        counts = []
        for s,nt,nv in [(G,226752,3992),(C,84662,5600)]:
            db = self.db[s]
            tr = reader.sample_index(db,'train')
            val = reader.sample_index(db,'val')
            assert len(tr)==nt and len(val)==nv
            self.idx[s] = np.array([x[0] for x in tr])
            w = np.array([x[3] if s==G else 1. for x in tr])
            assert np.isfinite(w).all() and (w>0).all()
            if s==G:
                assert not db.execute("SELECT 1 FROM weights WHERE weight!=min(1.,15./frequency) LIMIT 1").fetchone()
                self.cdf = np.cumsum(w)
            raw = np.zeros(6,dtype=np.int64)
            freq = np.zeros(6,dtype=np.float64)
            for (i,g,_,_,_),wt in zip(tr,w,strict=True):
                r = reader.get_example(db,'train',i)
                assert r['parent']==g and r['id']==i and r['split']=='train'
                clean(r)
                add = np.bincount(r['target_dec'][r['active']],minlength=6)
                raw += add
                freq += wt*add
            expected = read(D/'runs/v6_2b_geom_cache/CACHE_INDEX_SUMMARY.json')['caches'][s]['train']['labels']
            assert raw.tolist()==[expected[k] for k in LABELS]
            counts.append(6*freq/w.sum())
            self.stats[s]=dict(rows=nt,raw=raw.tolist(),mass=float(w.sum()),weighted_counts=freq.tolist(),
                               expected_per_batch=counts[-1].tolist())
            self.val[s] = [reader.get_example(db,'val',i) for i,*_ in val]
            for r in self.val[s]:
                clean(r)
                assert r['split']=='val' and r['seen_murcko'] in (0,1)
                assert (r['pocket_sha256'] is None)==(s==G)
            print(now(),s,self.stats[s],flush=True)
        self.mix = sum(counts)
        self.weights = np.minimum(6.,np.sqrt(self.mix[0]/self.mix))
        self.panels = {s:Panel(self.val[s]) for s in (G,C)}
        cd,geom = self.panels[C],self.panels[G]
        assert [cd.size(k) for k in ('all','seen','unseen','no920')]==[(512,5600,63139),(266,2960,26673),(246,2640,36466),(511,5583,int(cd.masks['no920'].sum()))]
        assert {r['parent'] for r in self.val[C] if r['quarantined']}=={1124}
        assert geom.size('unseen')[:2]==(788,788) and geom.size('all')==(3992,3992,47267)
        self.byid = {r['id']:r for r in self.val[C]}
        self.donors = {int(r['id']):int(r['donor']) for r in rows(T/'shuffle.csv')}
        assert set(self.donors)==set(self.donors.values())==set(self.byid)
        assert all(self.byid[i]['parent']!=self.byid[j]['parent'] and
                   self.byid[i]['pocket_sha256']!=self.byid[j]['pocket_sha256'] for i,j in self.donors.items())
        self.cache = {G:[],C:[]}

    def train_rows(self,s,ids):
        return [reader.get_example(self.db[s],'train',int(i)) for i in ids]

    def draw(self,rng):
        g = self.idx[G][np.searchsorted(self.cdf,rng.random(6)*self.cdf[-1],side='right')]
        c = rng.choice(self.idx[C],size=6,replace=False)
        return self.train_rows(G,g)+self.train_rows(C,c)

    @torch.no_grad()
    def predict(self,enc,dec,s,mode='normal'):
        assert mode=='normal' or (s==C and mode in ('shuffle','null'))
        dec.eval()
        out = []
        for j in range(0,len(self.val[s]),12):
            chunk = self.val[s][j:j+12]
            if mode=='normal' and j//12<len(self.cache[s]):
                f = self.cache[s][j//12]
            else:
                obs = []
                for r in chunk:
                    replacement = None
                    if mode=='shuffle':
                        donor = self.byid[self.donors[r['id']]]
                        replacement = self.pockets.get(donor['pocket_sha256'])['graph']
                    obs.append(observe(r,self.pockets,drop=mode=='null',replacement=replacement))
                f = encode(enc,obs)
                if mode=='normal':
                    self.cache[s].append(f)
            out.append(dec(f))
            if j%1200==0:
                print(now(),s,mode,j,flush=True)
        return finite(torch.cat(out),'validation logits')


class Panel:
    def __init__(self,rs):
        n = [len(r['atom']) for r in rs]
        def repeat(k):
            return np.repeat([r[k] for r in rs],n)
        self.y = labels(rs)
        self.parent,self.ids,self.murcko = repeat('parent'),repeat('id'),repeat('murcko')
        active,seen,q = self.y>=0,repeat('seen_murcko').astype(bool),repeat('quarantined').astype(bool)
        sp3 = np.concatenate([r['types'][:,1] for r in rs])==int(SP3)
        nb = np.array([len(v) for r in rs for v in r['neighbors']])
        self.masks = dict(all=active,seen=active&seen,unseen=active&~seen,no920=active&~q,
                          seen_no920=active&seen&~q,unseen_no920=active&~seen&~q,
                          sp2=active&~sp3,sp3_2=active&sp3&(nb==2),sp3_3=active&sp3&(nb==3))
        for split in ('seen','unseen'):
            for layer in ('sp2','sp3_2','sp3_3'):
                self.masks[split+'_'+layer]=self.masks[split]&self.masks[layer]
        self.cuts = np.cumsum(n)[:-1]

    def size(self,k):
        m = self.masks[k]
        return len(np.unique(self.parent[m])),len(np.unique(self.ids[m])),int(m.sum())

    def scores(self,prob,groups):
        out={}
        for k in groups:
            m=self.masks[k]
            parents,pairs,_=self.size(k)
            out[k]=dict(parents=parents,pairs=pairs,scaffolds=len(set(self.murcko[m])),
                        **metrics(self.y[m],prob[m]))
        return out


def probs(logits):
    assert logits.dtype == torch.float32
    return finite(logits.softmax(-1),'softmax').cpu().numpy()


def score(m):
    return (m['pr_auc']+m['macro_f1'])/2

