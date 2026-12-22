"""P2-only dynamic filter. Positional units follow SigmaDockDenoiser._compute_interaction_edges."""
import torch
from sigmadock.oracle import HPARAMS
from safety import check
SCALE=HPARAMS.general.dimensional_scale
CUTOFF=4.5
NAME='inter_fragments'
EDGE=HPARAMS.get_edge_idx(NAME)
check(SCALE==2.7 and EDGE==10 and HPARAMS.get_edge_spec(NAME).r_max==4.,'upstream specification changed')

@torch.no_grad()
def pairs(batch,pos,limit):
    real=(batch.node_entity==0)|(batch.node_entity==1)
    ids=(real & batch.mask & (batch.x[:,0]>1)).nonzero().flatten()
    g=batch.batch[ids]
    f=batch.frag_idx_map[ids]
    dist=torch.cdist(pos[ids],pos[ids],compute_mode='donot_use_mm_for_euclid_dist')
    live=(g[:,None]==g[None,:]) & (f[:,None]!=f[None,:]) & (dist.double()<=limit)
    # These include every original heavy-atom bond, even where a cut replaced a real atom by a tip.
    local=torch.full_like(batch.node_entity,-1,dtype=torch.long)
    local[ids]=torch.arange(len(ids),device=ids.device)
    u,v=local[batch.p2_exclude_index]
    live[u,v]=False
    live[v,u]=False
    return ids[torch.stack(torch.where(live))]

def filtered_local(self,pos,batch,cutoff_fragments,**kw):
    # Same upstream protein graph. Build only the allowlisted spatial edges for type 10.
    from sigmadock.diff.denoiser import SigmaDockDenoiser
    check(abs(cutoff_fragments-CUTOFF/SCALE)<1e-9,'fragment cutoff')
    graph=SigmaDockDenoiser.get_local_graph(pos,batch,cutoff_fragments=-1.,**kw)
    ix=pairs(batch,pos,cutoff_fragments)
    n=ix.size(1)
    for key,val in [('edge_index',ix),('edge_entity',graph['edge_entity'].new_full((n,),EDGE)),
                    ('edge_attr',graph['edge_attr'].new_zeros((n,graph['edge_attr'].size(1))))]:
        graph[key]=torch.cat([graph[key],val],dim=1 if key=='edge_index' else 0)
    return graph

def static_check(x,m):
    from torch_geometric.data import Batch
    from scipy.spatial import cKDTree
    import numpy as np
    gr=x.graph
    sel=torch.where((gr.node_entity<=1)&gr.mask&(gr.x[:,0]>1))[0]
    check(torch.equal(sel,torch.arange(x.P,x.P+x.N)),'heavy atom mapping')
    blocked={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds()}
    present={tuple(sorted((a-x.P,b-x.P))) for a,b in gr.edge_index.T.tolist()
             if x.P<=a<x.P+x.N and x.P<=b<x.P+x.N}
    ban=blocked|present
    gr.p2_exclude_index=torch.tensor(sorted(ban),dtype=torch.long).T.contiguous()+x.P
    batch=Batch.from_data_list([gr])
    pos=batch.ref_pos/SCALE
    actual=pairs(batch,pos,CUTOFF/SCALE)
    cand=cKDTree(pos[sel].double().numpy()).query_pairs(CUTOFF/SCALE)
    f=gr.frag_idx_map[sel].tolist()
    cross={(i,j) for i,j in cand if f[i]!=f[j]}
    want=cross-ban
    observed={(a-x.P,b-x.P) for a,b in actual.T.tolist()}
    check(len(observed)==actual.shape[1]>0 and observed==want|{(j,i) for i,j in want},'type 10 geometry')
    return dict(directed=len(observed),undirected=len(want),within_A=CUTOFF,
                filtered_direct_bonds=2*len(cross&blocked),other_existing=2*len((cross&present)-blocked),
                max_neighbours=int(torch.bincount(actual[0]).max()),max_degree_bound=x.N-1,
                independent_check=True)
