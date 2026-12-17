"""Published rigid decorations only. All indices refer to heavy atoms in local RDKit order."""
from collections import defaultdict
from rdkit import Chem
import numpy as np

LABELS=('NONE(-H)','-F','-Cl','-CH3','-OH','-NH2')
SPEC=(None,(9,0),(17,0),(6,3),(8,1),(7,2))
ID={z:i for i,z in enumerate(SPEC) if i}
LENGTH=(0.,1.35,1.74,1.51,1.37,1.39)
SP3=Chem.HybridizationType.SP3

def smi(m):
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)

def host(a):
    return (a.IsInRing() and a.GetAtomicNum() in (6,7) and not a.GetFormalCharge()
            and not a.GetNumRadicalElectrons() and a.GetHybridization() in (Chem.HybridizationType.SP2,SP3)
            and int(a.GetChiralTag()) in (0,1,2))

def child_id(m,i,j):
    a,v=m.GetAtomWithIdx(i),m.GetAtomWithIdx(j)
    b=m.GetBondBetweenAtoms(i,j)
    if (not host(a) or v.GetDegree()!=1 or v.IsInRing() or v.GetFormalCharge() or v.GetIsotope()
        or v.GetNumRadicalElectrons() or v.GetAtomMapNum() or b.GetBondType()!=Chem.BondType.SINGLE
        or b.GetBondDir() in (Chem.BondDir.ENDUPRIGHT,Chem.BondDir.ENDDOWNRIGHT)):
        return 0
    return ID.get((v.GetAtomicNum(),v.GetTotalNumHs()),0)

def eligible(a,ports):
    return host(a) and a.GetIdx() not in ports and 0<a.GetTotalNumHs()<=2

def strip(m,pairs,ports=()):
    # Only a release-declared terminal within its own fragment is eligible.
    chosen=defaultdict(list)
    for i,j in pairs:
        t=child_id(m,i,j)
        if t and i not in ports and j not in ports:
            chosen[i].append((j,t))
    removed={j for lst in chosen.values() for j,_ in lst}
    keep=[i for i in range(m.GetNumAtoms()) if i not in removed]
    remap={a:i for i,a in enumerate(keep)}
    newports={remap[i] for i in ports}
    r=Chem.RWMol(m)
    entries=[]
    for i,ls in sorted(chosen.items()):
        a=m.GetAtomWithIdx(i)
        old=[n.GetIdx() for n in a.GetNeighbors()]
        new=[j for j in old if j not in removed]+[j for j,_ in ls]
        # Calibrate local tetrahedral parity for newly appended bonds.
        perm=[old.index(j) for j in new]
        flip=sum(y<x for k,x in enumerate(perm) for y in perm[k+1:])%2
        tag=int(a.GetChiralTag())
        if tag and flip: tag=3-tag
        entries.append((remap[i],tag,tuple(ls)))
        r.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    # Use the same hydrogen representation for intact H and stripped positives.
    for i in keep:
        a=m.GetAtomWithIdx(i)
        if host(a):
            u=r.GetAtomWithIdx(i)
            u.SetNumExplicitHs(a.GetTotalNumHs()+len(chosen.get(i,())))
            u.SetNoImplicit(True)
    for j in sorted(removed,reverse=True): r.RemoveAtom(j)
    bare=r.GetMol()
    Chem.SanitizeMol(bare)
    for i,tag,ls in entries:
        assert eligible(bare.GetAtomWithIdx(i),newports)
        assert len(ls)<=bare.GetAtomWithIdx(i).GetTotalNumHs()
    return bare,entries,keep,newports

def attach(r,i,t):
    a=r.GetAtomWithIdx(i)
    h=a.GetTotalNumHs()
    if h<1: raise ValueError('No hydrogen to substitute')
    a.SetNumExplicitHs(h-1)
    a.SetNoImplicit(True)
    j=r.AddAtom(Chem.Atom(SPEC[t][0]))
    r.AddBond(i,j,Chem.BondType.SINGLE)
    return j

def restore(bare,entries):
    r=Chem.RWMol(bare)
    for i,tag,ls in entries:
        for _,t in ls: attach(r,i,t)
        r.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.values[tag])
    m=r.GetMol()
    Chem.SanitizeMol(m)
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    return m

def directions(xyz,i,neighbors,count):
    def unit(x):
        norm=np.linalg.norm(x,axis=-1,keepdims=True)
        if np.any(norm<1e-7): raise ValueError('Degenerate attachment direction')
        return x/norm
    vec=unit(xyz[list(neighbors)]-xyz[i])
    center=unit(-vec.sum(0))
    if count==1: return np.stack([center])
    assert count==2 and len(neighbors)==2
    normal=unit(np.cross(vec[0],vec[1]))
    return np.stack([center/np.sqrt(3)+s*normal*np.sqrt(2/3) for s in (1,-1)])

def sites(m,ports):
    # Retain occupied and chemically locked ring atoms as masked contextual tokens.
    out=[]
    for a in m.GetAtoms():
        if not a.IsInRing(): continue
        i=a.GetIdx()
        n=a.GetTotalNumHs() if eligible(a,ports) else 0
        out.append((i,int(i in ports),n,sorted(v.GetIdx() for v in a.GetNeighbors())))
    return out

def bridge_normal(xyz,i,neighbors):
    """Return the outward unit normal, ambiguity flag and triangle area factor."""
    v=np.asarray(xyz,dtype=np.float64)[list(neighbors)]-xyz[i]
    lengths=np.linalg.norm(v,axis=1,keepdims=True)
    if not np.isfinite(lengths).all(): raise FloatingPointError('nonfinite neighbor')
    if np.any(lengths<1e-7): raise ValueError('coincident neighbor')
    v=v/lengths
    raw=np.cross(v[1]-v[0],v[2]-v[0])
    norm=float(np.linalg.norm(raw))
    if norm<=1e-6:
        return directions(xyz,i,neighbors,1)[0],False,norm
    n=raw/norm
    dot=float(n@(-v.sum(0)))
    return (n if dot>=0 else -n),abs(dot)<1e-4,norm

def directions_v2(xyz,i,neighbors,count):
    """Two-neighbor ordering is identical to v1. Resolve planar signs during placement."""
    if len(neighbors)==3 and count==1:
        return bridge_normal(xyz,i,neighbors)[0][None,:]
    return directions(xyz,i,neighbors,count)
