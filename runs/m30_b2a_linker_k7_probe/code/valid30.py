from link30 import *

def sample(c,x,l):
    keys=tuple(x['keys'])
    mol=c.combined(keys)
    return NS(l=l,n=len(keys),keys=keys,f=l.atom_fragment,atoms=l.site_atom[l.pairs],
        cap=np.array([a.GetTotalNumHs() for a in mol.GetAtoms()]),mol=mol,
        opt=torch.cat(l.options),off=np.r_[0,np.cumsum(list(map(len,l.options)))].astype(int))

def decode(s,o,logits,ports):
    from tree_decode import forest_open
    p=torch.cat(ports)
    check(bool(torch.isfinite(p).all()),'VL2 ports')
    v=(logits[:,1]-logits[:,0]).cpu().numpy(),np.split(p.cpu().numpy(),s.off[1:-1])
    sel=forest_open(s,v,-4.59511985)
    cos=[]
    def unit(y):return y/y.norm().clamp_min(1e-8)
    for e,j in sel.items():
        a,b=s.atoms[e].tolist()
        i,k=s.l.options[e][j,:2].tolist()
        for u,r,w in [(i,a,b),(k,b,a)]:
            cos.append(float(unit(o.tips[u]-o.core_pos[r]) @ unit(o.core_pos[w]-o.core_pos[r])))
    return sel,cos

class GridEval:
    def __init__(self,src):
        z,_=sampler.runtime()
        z.c.refs=src.sol.bank.refs
        self.c=z.c
        self.src=src
        self.cache={}
        self.domains={}
        spec=read('VL2_IDS.json')
        index={(r['original'],int(r['id'])):r for r in src.rows['val_select']}
        self.x=[src.record(index[r['split'],r['id']]) for r in spec['rows']]
        self.ix=spec['indices']
        self.ts=grid()
    @torch.no_grad()
    def evaluate(self,m,j):
        precision(False);m.eval()
        start=time.monotonic()
        v1=vl1(m,self.src)
        rows=[]
        for k in self.ix:
            t=self.ts[k]
            for i in range(0,128,8):
                xs=self.x[i:i+8]
                seed_everything(842031+1000*k+i)
                if (k,i) not in self.cache:
                    obs,h,es=extract(m,self.src,xs,[t]*8)
                    self.cache[k,i]=obs,[a.contiguous().clone() for a in h],es
                obs,h,es=self.cache[k,i]
                out=m.linker_head(obs,h)
                for b,(o,x,(a,p),truth) in enumerate(zip(obs,xs,out,es,strict=True)):
                    if i+b not in self.domains:self.domains[i+b]=sample(self.c,x,o.layout)
                    s=self.domains[i+b]
                    sel,cos=decode(s,o,a,p)
                    chosen=[(a,[p[e] for e in truth])]
                    rows.append(dict(k=k,t=t,id=x['id'],linker_loss=float(link_loss(chosen,[o],[truth])),
                        hard_loss=float(hard(chosen,[o],[truth])),edge_f1=2*len(set(sel)&set(truth))/(len(sel)+len(truth)),
                        connected_rate=int(len(sel)==s.n-1),ok=sum(x>=.35 for x in cos),ends=len(cos)))
            status('VL2',step=j,refresh=k,elapsed_s=time.monotonic()-start)
        def mean(rs):
            d={key:float(np.mean([r[key] for r in rs])) for key in ['linker_loss','hard_loss','edge_f1','connected_rate']}
            d['port_dir_acc']=sum(r['ok'] for r in rs)/sum(r['ends'] for r in rs)
            return d
        write(TMP/f'vl2_{j}.json',rows)
        return dict(step=j,vl1_linker_loss=v1,**{'vl2_'+q:v for q,v in mean(rows).items()},
            vl2_low=mean([r for r in rows if r['t']<=.15]),
            by_refresh={str(k):mean([r for r in rows if r['k']==k]) for k in self.ix},elapsed_s=time.monotonic()-start)
