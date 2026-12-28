"""Matched m28 G2 graph splice, reverse schedule and per-seed priors."""
from post import *
locked()
rank=setup()
import torch,run as engine
from b1 import load
a=read(M28/'task1a/PROTOCOL.json')
fixed(M28/'.work/A_assets.json',a['sha'])
pins=read(M28/'.work/A_assets.json')
def graph(g,k,s):
    def get(d,h):
        fixed(d/'graph.pt',h)
        return torch.load(d/'graph.pt',weights_only=False,map_location='cpu')[0]
    x=get(M27/'.work/G2/inputs'/k/'0',pins[k+'/0'][0])
    l=M27/'.work/G1' if s else V6/'runs/m26_pb428_docking_bench/.work'
    y=get(l/'inputs'/k/str(s),pins[f'{k}/{s}'][1])
    p=int((x.node_entity>=4).sum())
    q=int((y.node_entity>=4).sum())
    ep=x.edge_index[0]<p
    el=y.edge_index[0]>=q
    check(torch.equal(ep,x.edge_index[1]<p) and torch.equal(el,y.edge_index[1]>=q),'input cross edges')
    for name in 'x ref_pos node_entity mask residue_types frag_counter frag_atom_idx frag_idx_map'.split():
        x[name]=torch.cat([x[name][:p],y[name][q:]])
    x.edge_index=torch.cat([x.edge_index[:,ep],y.edge_index[:,el]+p-q],dim=1)
    for name in ['edge_attr','edge_entity']:x[name]=torch.cat([x[name][ep],y[name][el]])
    for name in 'triangulation_indexes overconstrained_anchors overconstrained_dummies frag_sizes dummy_frag_sizes'.split():x[name]=y[name]
    if label=='U1_protein':
        x.pocket_com=x.ref_pos[(x.node_entity==4)&x.mask].double().mean(0).to(x.pocket_com).reshape_as(x.pocket_com)
    return x
engine.graph=graph
check(engine.sub==a['ids'],'panel')
prior={(x['id'],int(x['seed'])):x['prior_sha256'] for x in csv.DictReader((M28/'task1a/PB308_M25_10A_PER_COMPLEX.csv').open()) if x['model']=='M2.5_M2.6_Unified'}
# Keep the original seed-zero grouping, without admitting non-panel inputs.
groups=[[(k,0) for k in engine.sel[i:i+8] if k in engine.sub] for i in range(0,48,8)]
check([k for g in groups for k,s in g]==engine.sub and all(len(g)>1 for g in groups),'zero pack')
jobs=groups+ [[(k,s) for s in range(1,20)] for k in engine.sub]
for label in ['B1','U1_protein']:
    net=load(torch.device('cuda'),locked=label=='B1').eval().requires_grad_(False)
    for keys in jobs[rank::3]:
        engine.batch_run(net.denoiser,'G2',label,keys)
        for k,s in keys:
            p=TMP/'G2/40'/label/k/str(s)
            doc=read(p/'pred.json')
            fixed(p/'pred.sdf',doc['sha'])
            if label=='B1':check(doc['prior_sha']==prior[k,s],f'prior drift {k}/{s}')
        print('DOCK',label,keys[0],len(keys),flush=True)
    del net
