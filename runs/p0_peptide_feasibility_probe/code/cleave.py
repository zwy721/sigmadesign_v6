"""Two segmentations. Strategy B changes only the cut selector in the native annotator."""
from safety import *
from types import SimpleNamespace as NS
from unittest.mock import patch
from collections import Counter
import random,numpy as np,torch
from torch_geometric.data import Data
from rdkit import Chem
from scipy.spatial.transform import Rotation
from sigmadock.data import SigmaDataset
from sigmadock.chem.fragmentation import detect_torsional_bonds,fragment_on_bonds_with_mapping
from sigmadock.chem.processing import (get_global_protein_graph,get_global_ligand_graph,
    get_global_interaction_graph,get_atom_features,get_bond_features)
from frames import frame
from force6 import radii
from samples import name,group,res,CAP,sample
from geometry import metrics
dims=read(H/'CONFIG.json')['hp']['equiformer_config']
def bounds(x,kind):
    x=np.asarray(x)
    dim=dims[kind+'_feature_dims']
    check(x.shape[1]==len(dim),'feature layout')
    bad=np.argwhere((x<0)|(x>=dim)|(x!=np.floor(x)))
    return dict(min=x.min(0).astype(int).tolist(),max=x.max(0).astype(int).tolist(),
                invalid=[[int(i),int(j),float(x[i,j])] for i,j in bad])
def edge(b):return [b.GetBeginAtomIdx(),b.GetEndAtomIdx()]
def select_b(m,lines,ix):
    candidates=detect_torsional_bonds(Chem.Mol(m),ignore_conjugated=True)
    sizes={}
    for ring in m.GetRingInfo().BondRings():
        for bid in ring:sizes[bid]=min(sizes.get(bid,9999),len(ring))
    cuts=[]
    for b in m.GetBonds():
        i=b.GetIdx()
        if b.GetBondType()!=Chem.BondType.SINGLE or b.GetIsAromatic() or b.GetIsConjugated():continue
        if sizes.get(i,999)<8 or min(b.GetBeginAtom().GetDegree(),b.GetEndAtom().GetDegree())<2:continue
        a,c=(lines[k] for k in edge(b))
        pair={name(a),name(c)}
        if pair<={'CA','C','N','O','OXT'}:
            if pair not in ({'CA','N'},{'CA','C'}) or group(a)!=group(c):continue
        elif i not in candidates and i not in sizes:continue
        if any(sorted(t)==sorted(edge(b)) for t in ix['amides']):continue
        cuts.append(i)
    return cuts
def cycles(parts,edges,seams):
    # Last remaining edge of each independent cycle. Prefer the seam or an adjacent torsion.
    f={a:i for i,p in enumerate(parts) for a in p}
    parent=list(range(len(parts)))
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    out=[]
    priority=lambda e:max([len(set(e)&set(s)) for s in seams]+[0])
    for a,b in sorted(edges,key=priority):
        i,j=root(f[a]),root(f[b])
        if i==j:out.append([a,b])
        else:parent[j]=i
    return out
def roundtrip(fm,parts,xyz,basis,ix,seed):
    # Include dummy tips in each local template, including for single-heavy-atom pivots.
    z=basis.local(torch.from_numpy(fm.GetConformer().GetPositions())).numpy()
    back=np.empty_like(z)
    rotations=Rotation.random(len(parts),random_state=seed).as_matrix()
    for ids,r in zip(parts,rotations):
        a=z[list(ids)].astype(float)
        t=a.mean(0)
        q=(a-t)@r
        back[list(ids)]=q@r.T+t
    y=basis.world(torch.from_numpy(back[:len(xyz)]).double()).numpy()
    out=metrics(y,xyz,ix)
    out['max_A']=float(np.linalg.norm(y-xyz,axis=1).max())
    out['max_port_A']=float(np.linalg.norm(back-z,axis=1).max())
    check(out['max_A']<1e-4 and (out['ring_cuts_max_err_A'] or 0)<1e-4 and
          (out['seam_max_err_A'] or 0)<1e-4 and out['flips']==0 and out['omega_drift_max_deg']<1e-3,'roundtrip')
    return out
def fragments(m,lines,cuts):
    # Only H-capped matching copies use SMILES. The PDB and pose graph keep all chiral tags.
    fm=Chem.FragmentOnBonds(Chem.Mol(m),cuts,addDummies=False)
    for a in fm.GetAtoms():
        if a.GetAtomicNum() in (6,7,8,16) and not a.GetIsAromatic():
            a.SetNoImplicit(False)
    Chem.SanitizeMol(fm)
    ids=[]
    parts=Chem.GetMolFrags(fm,asMols=True,fragsMolAtomMapping=ids)
    out=[]
    for part,ii in zip(parts,ids):
        # Reparse to normalize valence and now chemically indistinguishable H substituents.
        cp=Chem.MolFromSmiles(Chem.MolToSmiles(part,True))
        check(cp is not None,'cap normalization')
        side=all(name(lines[i]) not in {'CA','C','N','O','OXT'} and res(lines[i]) not in CAP for i in ii)
        out.append([Chem.MolToSmiles(cp,False),Chem.MolToSmiles(cp,True),side])
    return out
def strategy(m,lines,ix,g,row,s,idx):
    cfg=NS(fragmentation_strategy='canonical',ignore_conjugated_torsion=False,verbose=False,triangulate_dummies=False)
    seed=SEED+idx
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    def native():
        return SigmaDataset.fragment_and_annotate(cfg,Chem.Mol(m),idx)
    capped=[]
    if s=='A':
        fm,meta,info=native()
    else:
        cuts=select_b(m,lines,ix)
        with patch('sigmadock.data.fragment_molecule',
                   lambda mol,**kw:fragment_on_bonds_with_mapping(mol,cuts,ignore_conjugated=True)):
            fm,meta,info=native()
        capped=fragments(m,lines,cuts)
    ids=info['fragment_ids']
    n=m.GetNumAtoms()
    edges=[list(map(int,pair)) for pair in info['bond_indices']]
    ring=[e for e in edges if m.GetBondBetweenAtoms(*e).IsInRing()]
    closure=cycles(ids,edges,ix['seam'])
    ix=dict(ix,closure=closure,ring_cuts=ring,all_cuts=edges)
    amide=sum(sorted(e) in [sorted(v) for v in ix['amides']] for e in edges)
    cn=sum(sorted(e) in [sorted(v) for v in ix['CN']] for e in edges)
    orig_tags=[i for i,a in enumerate(m.GetAtoms()) if a.GetChiralTag()]
    tag_loss=[i for i in orig_tags if not fm.GetAtomWithIdx(i).GetChiralTag()]
    if s=='B':
        check(not amide and not tag_loss and len(closure)==len(ix['seam']) and len(capped)==len(ids),'B invariant')
    lig=get_global_ligand_graph(fm,**meta,**info)
    graph=Data(**get_global_interaction_graph(g,lig))
    basis=frame(graph)
    graph.ref_pos=basis.local(graph.ref_pos)
    graph.pocket_com=torch.zeros(1,3)
    xyz=m.GetConformer().GetPositions()
    p=len(g['pos'])
    check(len(g['x'])==row['N_prot'] and torch.equal(lig['x'][:n,0],torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()]).float()),'atom order')
    check(np.array_equal(lig['pos'][:n].numpy(),xyz.astype(np.float32)),'coordinate order')
    info=dict(n_frag=len(ids),graph_edges=int(graph.edge_index.size(1)),graph_nodes=len(graph.x),
       num_cuts=len(edges),ring_cuts=ring,closure=closure,amide_cut=amide,backbone_CN_cut=cn,tag_loss=tag_loss,
       bounds=dict(atom=bounds(graph.x,'atom'),edge=bounds(graph.edge_attr,'edge')),
       roundtrip=roundtrip(fm,ids,xyz,basis,ix,seed))
    ex=NS(graph=graph,xyz=xyz,axes=basis.axes,origin=basis.origin,P=p,N=n,ix=ix,source=row['source'],aa=row['aa'],
          hop=torch.from_numpy(Chem.GetDistanceMatrix(m)>=3).triu(1),rl=radii(lig['x'][:n,0]),rp=radii(g['x'][:,0]))
    return ex,info,capped
def one(pair):
    idx,entry=pair
    row,ls,m,protein,ix=sample(entry)
    row['bounds']={k:bounds([get_atom_features(a) for a in obj.GetAtoms()],'atom') for k,obj in [('lig',m),('prot',protein)]}
    row['bounds'].update({k:bounds([get_bond_features(b) for b in obj.GetBonds()],'edge') for k,obj in [('lig_edge',m),('prot_edge',protein)]})
    g=get_global_protein_graph(protein,pdb=row['file'],distance_cutoff=15.)
    out,info={},dict(id=row['id'],source=row['source'],aa=row['aa'],N_lig=row['N_lig'],N_prot=row['N_prot'])
    for s in 'AB':
        out[s],info[s],caps=strategy(m,ls,ix,g,row,s,idx)
    status('GRAPHS',id=entry[0],A=info['A']['n_frag'],B=info['B']['n_frag'],cycle=info['B']['closure'])
    return row,info,out,caps
if __name__=='__main__':
    entries=read(W/'selection.json')['entries']
    for i in [0,20,21,19]:
        row,info,ex,caps=one((i,entries[i]))
        print(row['bounds'],info['B']['bounds'],Counter(s[1] for s in caps))
