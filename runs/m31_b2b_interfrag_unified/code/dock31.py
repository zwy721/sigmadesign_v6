"""The fixed PB30 splice only. No benchmark enumeration or discovery."""
from panel31 import *
from rdkit import Chem
import numpy as np,random,re

def panel():
    locked()
    ids,pins=pb_panel()
    manifest(M28,'task1a/PB308_M25_10A_PER_COMPLEX.csv')
    selected=[x for x in table(M28/'task1a/PB308_M25_10A_PER_COMPLEX.csv') if x['model']=='M2.5_M2.6_Unified']
    prior={(r['id'],int(r['seed'])):r['prior_sha256'] for r in selected}
    check(set(prior)==set(itertools.product(ids,range(20))) and len(selected)==600,'seed keys')
    return ids,pins,prior
def inputs(k,s):
    check(k in PB_IDS and s in range(20),'outside PB30')
    root=M29/'.work/G2/inputs'/k/str(s)
    PB_FILES.update(str(root/f) for f in ['lig.bin','meta.json','ref.sdf'])
    return root
def path(k,s):
    check(k in PB_IDS and s in range(20),'outside PB30')
    return TMP/'G2/40/B2b'/k/str(s)
def graph(k,s,pins):
    import torch
    check(k in PB_IDS and s in range(20),'not on panel')
    def get(d,h):
        PB_FILES.add(str(d/'graph.pt'))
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
    return x
def run_pb(model,rank,n):
    from sigmadock.diff.sampling import sampler
    from torch_geometric.data import Batch
    import torch
    ids,pins,prior=panel()
    # Read only batch boundaries printed by B-1. Never load the original 48-item selector.
    groups={}
    for line in (M29/'logs/accept.log').open():
        m=re.search(r"DOCK B1 \('([A-Za-z0-9_]+)', 0\) (\d+)",line)
        if m and m[1] in ids:groups[ids.index(m[1])]=int(m[2])
    jobs=[[(k,0) for k in ids[i:i+groups[i]]] for i in sorted(groups)]
    check(len(jobs)==6 and [k for group in jobs for k,s in group]==ids and all(len(g)>1 for g in jobs),'PB30 seed-zero grouping')
    if not rank:pin('PB30_GROUPS.json',dict(jobs=jobs,source='m29 batch boundaries',ids=ids))
    jobs.extend([[(k,s) for s in range(1,20)] for k in ids])
    net=model.denoiser
    for keys in jobs[rank::n]:
        owner()
        if not all((path(k,s)/'pred.json').exists() for k,s in keys):
            xs=[graph(k,s,pins) for k,s in keys]
            bat=Batch.from_data_list(xs).to('cuda')
            orig=net.diffuser.sample_ref
            def sample(n,device):
                draws=[]
                for x,(_,s) in zip(xs,keys,strict=True):
                    random.seed(s)
                    np.random.seed(s)
                    torch.manual_seed(s)
                    draws.append(orig(torch.tensor(len(x.frag_sizes),device=device),device))
                check(sum(len(t) for t,r in draws)==n,'prior')
                return tuple(torch.cat(v) for v in zip(*draws))
            net.diffuser.sample_ref=sample
            try:
                _,traj,_=sampler(net,bat,num_steps=41,discretization='edm',rho=3.,t_min=.005,noise_scale=0.,noise_decay=2.,use_true_scores=False)
            finally:net.diffuser.sample_ref=orig
            mask=bat.frag_idx_map!=-1
            lig=bat.node_entity[mask]<=1
            idx=bat.batch[mask][lig]
            xyz=(traj[[0,-1]][:,lig]*2.7+bat.pocket_com[idx]).cpu().numpy()
            check(np.isfinite(xyz).all() and xyz.dtype==np.float32,'FP32')
            for i,(k,s) in enumerate(keys):
                p=path(k,s)
                p.mkdir(parents=True,exist_ok=True)
                loc=inputs(k,s)
                fixed(loc/'lig.bin',pins[f'{k}/{s}'][2])
                mol=Chem.Mol((loc/'lig.bin').read_bytes())
                initial,final=xyz[:,idx.cpu().numpy()==i]
                check(len(final)==mol.GetNumAtoms() and hashlib.sha256(initial.tobytes()).hexdigest()==prior[k,s],'prior drift')
                mol.GetConformer().SetPositions(final.astype(float))
                temp=p/'pred.part.sdf'
                with Chem.SDWriter(str(temp)) as wr:wr.write(mol)
                temp.replace(p/'pred.sdf')
                write(p/'pred.json',dict(sha=sha(p/'pred.sdf'),model='B2b',id=k,sample=s,grid=40,group='G2',
                    fragments=len(xs[i].frag_sizes),prior_sha=prior[k,s],lock=sha(R/'DECISION_LOCK.json')))
        for k,s in keys:
            p=path(k,s)
            doc=read(p/'pred.json')
            check(doc['prior_sha']==prior[k,s] and doc['lock']==sha(R/'DECISION_LOCK.json'),'resume')
            fixed(p/'pred.sdf',doc['sha'])
        status('PB30',rank=rank,first=keys[0],count=len(keys))
