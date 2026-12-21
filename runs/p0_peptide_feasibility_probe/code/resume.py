"""Optional migration of completed PepBench slots when extending the LNR screen to unlisted PDBs."""
from safety import *
import torch
import numpy as np
def same(a,b):
    if type(a)!=type(b): return False
    if torch.is_tensor(a):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(u,v) for u,v in zip(a,b))
    return np.array_equal(a,b)
def main():
    src=W/'index_only'
    if not src.is_dir():return
    c0=read(src/'CONFIG.json')
    c1=read('CONFIG.json')
    for c,folder in [(c0,src),(c1,W)]:fixed(folder/'graphs.pt',c['graph_sha256'])
    for k in ('grids','u1_sha256','ema_sha256','precision','A3','pocket','fragment_A','fragment_B'):
        check(c0[k]==c1[k],k)
    old,new=[torch.load(p/'graphs.pt',map_location='cpu',weights_only=False) for p in [src,W]]
    reused=[]
    for f in sorted(W.glob(c0['graph_sha256'][:12]+'-*.json')):
        doc=read(f)
        r=doc['row']
        k,s=r['id'],r['strategy']
        check(doc['graph_sha']==c0['graph_sha256'] and r['source']=='pepbench' and r['grid']=='cubic17','slot')
        check(r['seed']==c1['seeds'][k]==c0['seeds'][k],'seed')
        a,b=old[k][s],new[k][s]
        check(set(vars(a))==set(vars(b)) and set(a.graph.keys())==set(b.graph.keys()),'schema')
        for v in a.graph.keys():
            check(same(a.graph[v],b.graph[v]),'changed graph '+v)
        for name,value in vars(a).items():
            if name=='graph':continue
            t=getattr(b,name)
            check(same(t,value),name)
        doc['reused_from']=doc['graph_sha']
        doc['graph_sha']=c1['graph_sha256']
        write(W/f.name.replace(c0['graph_sha256'][:12],c1['graph_sha256'][:12]),doc)
        reused.append([k,s,r['model']])
    write('RESUME.json',dict(reason='LNR screen expanded beyond test.txt to available M3L, SEP and HYP before first LNR trajectory',
         checks='identical graph tensors, coordinates, indices, pocket frame, seeds, weights, grids, mode, precision',
         previous=c0['graph_sha256'],current=c1['graph_sha256'],reused_pepbench=reused))
    status('VERIFIED_REUSE',n=len(reused))
if __name__=='__main__':main()
