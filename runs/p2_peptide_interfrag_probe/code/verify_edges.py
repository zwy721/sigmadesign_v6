"""CPU cross-check of the production edge selector against upstream KD trees and PDB covalent pairs."""
from safety import *
from edges_p2 import SCALE, CUTOFF, pairs
from sigmadock.chem.processing import get_inter_fragment_edges
from torch_geometric.data import Batch
from samples import sample, name
from stats_p2 import load_data
from collections import Counter
import torch

def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    cfg,data=load_data()
    aud=read('CLEAVAGE_BPLUS_AUDIT.json')
    sites=Counter()
    rows=[]
    for ent,row in zip(read(W/'roster.json'),aud['rows'],strict=True):
        key=ent[0]
        meta,ls,m,*_=sample(ent)
        check(key==row['id'] and meta['sha256']==sha(ent[2]),'roster')
        x=data[key]['Bplus']
        bonds={tuple(sorted((b.GetBeginAtomIdx()+x.P,b.GetEndAtomIdx()+x.P))) for b in m.GetBonds()}
        gr=x.graph
        groups=Counter(gr.frag_idx_map[x.P:x.P+x.N].tolist())
        ring_cuts=set(sum(x.ix['ring_cuts'],[]))
        for j in range(x.N):
            a=m.GetAtomWithIdx(j)
            if a.GetAtomicNum()!=6 or groups[int(gr.frag_idx_map[x.P+j])]>1 or name(ls[j])=='CA':continue
            check(a.IsInRing() and j in ring_cuts,'non-ring side singleton')
            sites[ls[j][17:20].strip()]+=1
        b=Batch.from_data_list([gr])
        pos=b.ref_pos/SCALE
        up=get_inter_fragment_edges(pos,b.frag_idx_map,b.node_entity,CUTOFF/SCALE)[0]
        raw=set(map(tuple,up.T.tolist()))
        heavy={(u,v) for u,v in raw if x.P<=u<x.P+x.N and x.P<=v<x.P+x.N}
        valid={(u,v) for u,v in heavy if tuple(sorted((u,v))) not in bonds}
        overlap={tuple(sorted(k)) for k in gr.edge_index.T.tolist()}
        expected={(u,v) for u,v in valid if tuple(sorted((u,v))) not in overlap}
        obs=pairs(b,pos,CUTOFF/SCALE)
        check(len(raw)==up.shape[1] and expected==set(map(tuple,obs.T.tolist())),'KD tree mismatch')
        check(len(expected)==row['Bplus']['spatial']['directed'],'count')
        rows.append(dict(id=key,upstream_raw=len(raw),touching_dummy=len(raw)-len(heavy),bonds=len(heavy)-len(valid),
                         already_in_static=len(valid)-len(expected),observed=len(expected)))
    check(sum(sites.values())==aud['summary']['Bplus']['singleton_side'],'singleton audit')
    # Coincident examples stress batch isolation. An empty batch of contacts must still use long indices.
    for mode in ('Bplus','C'):
        for j in range(0,8,2):
            xs=[data[k][mode].graph for k in TRAIN[j:j+2]]
            b=Batch.from_data_list(xs)
            idx=pairs(b,b.ref_pos/SCALE,CUTOFF/SCALE)
            check((b.batch[idx[0]]==b.batch[idx[1]]).all().item(),'cross-complex')
            expected=torch.cat([pairs(Batch.from_data_list([g]),g.ref_pos/SCALE,CUTOFF/SCALE)+int(b.ptr[h])
                                for h,g in enumerate(xs)],dim=1)
            check(torch.equal(idx,expected),'batched filtering')
            empty=pairs(b,b.ref_pos/SCALE,-1)
            check(empty.dtype==torch.long and empty.shape==(2,0),'empty path')
    total={k:sum(r[k] for r in rows) for k in rows[0] if k!='id'}
    out=dict(upstream_equivalence=True,batch_pairs_checked=8,ring_side_atoms=sites,totals=total,rows=rows)
    write('EDGE_CHECKS.json',out)
    status('EDGE_CHECKS',**total,sites=sites)
    return out
if __name__=='__main__':run()
