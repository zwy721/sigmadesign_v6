"""Blind ligand subgraphs. The protein is copied from the fixed G2 seed-zero graph."""
from safety import *
import numpy as np,torch,random
from torch_geometric.data import Batch
from rdkit import Chem
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from sigmadock.data import SigmaDataset
from sigmadock.chem.processing import get_global_ligand_graph,get_global_interaction_graph
from sigmadock.chem.ligalign import ConformerOptimizer
from sigmadock.chem import fragmentation
from unittest.mock import patch

@lru_cache(None)
def seed_graph(k):
    d=g2(k)
    fixed(d/'graph.pt',read(d/'meta.json')['graph'])
    return torch.load(d/'graph.pt',map_location='cpu',weights_only=False)[0]

def graph(k,s):
    x=seed_graph(k).clone()
    d=graph_dir(k,s)
    fixed(d/'graph.pt',read(d/'meta.json')['graph'])
    y=torch.load(d/'graph.pt',map_location='cpu',weights_only=False)[0]
    p=int((x.node_entity>=4).sum())
    q=int((y.node_entity>=4).sum())
    ep=x.edge_index[0]<p
    el=y.edge_index[0]>=q
    check(torch.equal(ep,x.edge_index[1]<p) and torch.equal(el,y.edge_index[1]>=q),'no cross edges')
    for name in 'x ref_pos node_entity mask residue_types frag_counter frag_atom_idx frag_idx_map'.split():
        x[name]=torch.cat([x[name][:p],y[name][q:]])
    x.edge_index=torch.cat([x.edge_index[:,ep],y.edge_index[:,el]+p-q],dim=1)
    for name in ['edge_attr','edge_entity']:x[name]=torch.cat([x[name][ep],y[name][el]])
    for name in 'triangulation_indexes overconstrained_anchors overconstrained_dummies frag_sizes dummy_frag_sizes'.split():x[name]=y[name]
    return x

def generate(k):
    x=seed_graph(k)
    n=int((x.node_entity>=4).sum())
    sel=x.edge_index[0]<n
    pg={key:x[key][:n] for key in ('x','node_entity','mask','residue_types')}
    pg.update(pos=x.ref_pos[:n],edge_index=x.edge_index[:,sel],edge_attr=x.edge_attr[sel],edge_entity=x.edge_entity[sel])
    src=loc(k,0)/'lig.bin'
    fixed(src,read(loc(k,0)/'meta.json')['lig'])
    top=Chem.Mol(src.read_bytes())
    top.RemoveAllConformers()
    top.ClearComputedProps()
    for a in top.GetAtoms():
        for prop in a.GetPropNames(includePrivate=True):a.ClearProp(prop)
    Chem.SanitizeMol(top)
    Chem.AssignStereochemistry(top,cleanIt=True,force=True)
    check(top.GetNumConformers()==0 and top.GetNumAtoms()==top.GetNumHeavyAtoms(),'topology')
    for s in range(20,40):
        d=loc(k,s)
        if (d/'meta.json').exists():
            for name,h in [('lig.bin','lig'),('graph.pt','graph')]:fixed(d/name,read(d/'meta.json')[h])
            continue
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        m=ConformerOptimizer(Chem.Mol(top),seed=s)._generate_conformer()
        check(Chem.MolToSmiles(m)==Chem.MolToSmiles(top),'topology preserved')
        ds=SigmaDataset([('blind','fixed',None)],fragmentation_strategy='canonical',alignment_tries=0,pb_check=False,
            get_mol_info=True,force_retry=False,skip_bounds_check=True,seed=s)
        with patch.object(fragmentation,'_frag_torsion_cache',{}):
            frag,t,info=ds.fragment_and_annotate(Chem.Mol(m),0)
        lg=get_global_ligand_graph(frag,**t,**info)
        g=get_global_interaction_graph(pg,lg)
        y=x.clone()
        for key,v in g.items():
            if key!='protein_embeddings':y[key]=v
        nv=sum(map(len,info['virtual_nodes'].values()))
        for name in ['overconstrained_anchors','overconstrained_dummies']:y[name]=torch.cat([t[name],torch.zeros(nv)])
        y.triangulation_indexes=t['triangulation_indexes']
        y.frag_sizes=t['real_frag_sizes']
        y.dummy_frag_sizes=t['dummy_frag_sizes']
        y.seed=s
        real=(y.frag_idx_map!=-1)&(y.node_entity<=1)
        check(real.sum()==m.GetNumAtoms() and np.max(abs(y.ref_pos[real].numpy()-m.GetConformer().GetPositions()))<1.e-4,'blind graph order')
        d.mkdir(parents=True,exist_ok=True)
        torch.save(Batch.from_data_list([y]),d/'graph.pt')
        (d/'lig.bin').write_bytes(m.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
        write(d/'meta.json',dict(graph=sha(d/'graph.pt'),lig=sha(d/'lig.bin'),seed=s,fragments=len(y.frag_sizes)))
    return k
if __name__=='__main__':
    isolate()
    IDS=read(BL/"ids.json")
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    torch.set_num_threads(1)
    with ProcessPoolExecutor(12) as pool:
        for k in pool.map(generate,IDS):print('BLIND_GRAPH',k,flush=True)
