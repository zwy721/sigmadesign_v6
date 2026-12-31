"""Re-express a torsion tree around a stereogenic double bond. No atom changes."""
from collections import Counter
from rdkit import Chem
def reroot(m,perm,path,dest):
    lines=path.read_text().splitlines()
    parts=[[]]; stack=[0]; edges=[]; atom_group={};serials=[]
    for line in lines:
        if line.startswith('BRANCH'):
            a,b=map(int,line.split()[1:])
            edges.append((stack[-1],len(parts),a,b))
            stack.append(len(parts));parts.append([])
        elif line.startswith('ENDBRANCH'):stack.pop()
        elif line.startswith(('ATOM  ','HETATM')):
            atom_group[int(line[6:11])]=stack[-1]
            parts[stack[-1]].append(line)
            if line.split()[-1] not in ('H','HD','HS'):serials.append(int(line[6:11]))
    assert stack==[0] and len(serials)==len(perm)
    cp=Chem.Mol(m)
    Chem.SanitizeMol(cp)
    Chem.AssignStereochemistryFrom3D(cp)
    roots=[]
    for b in cp.GetBonds():
        if b.GetBondTypeAsDouble()==2 and not b.IsInRing() and int(b.GetStereo())>1:
            roots.append(atom_group[serials[perm[b.GetBeginAtomIdx()]]])
    if not roots or roots[0]==0:
        # The least pyramidal tetrahedral centre is most sensitive to PDBQT rounding.
        import numpy as np
        xyz=cp.GetConformer().GetPositions()
        volumes=[]
        for atom in cp.GetAtoms():
            if int(atom.GetChiralTag())==0:continue
            i=atom.GetIdx()
            adj=[v.GetIdx() for v in atom.GetNeighbors()]
            if len(adj)!=3:continue
            volume=abs(np.linalg.det(xyz[adj]-xyz[i]))
            volumes.append((volume,i,atom_group[serials[perm[i]]]))
        if not volumes:return False
        roots=[min(volumes)[2]]
    if roots[0]==0:return False
    def build(node,prev=-1):
        result=parts[node].copy()
        for u,v,a,b in edges:
            if node==v:u,v,a,b=v,u,b,a
            if u==node and v!=prev:
                result.extend([f'BRANCH {a:3d} {b:3d}',*build(v,node),f'ENDBRANCH {a:3d} {b:3d}'])
        return result
    root=roots[0]
    txt=build(root)
    txt.insert(len(parts[root]),'ENDROOT')
    out=['ROOT',*txt, next(l for l in lines if l.startswith('TORSDOF'))]
    def signature(ls):
        return sorted(l for l in ls if l.startswith(('ATOM  ','HETATM'))),sorted(tuple(sorted(map(int,l.split()[1:]))) for l in ls if l.startswith('BRANCH'))
    assert signature(lines)==signature(out)
    dest.write_text('\n'.join(out)+'\n')
    return True

def restore_precision(src,perm,path,dest):
    """Keep the SDF heavy-atom coordinates at four decimals inside PDBQT 8-column fields."""
    import numpy as np
    lines=[]
    inv=np.argsort(perm)
    j=0
    for line in path.read_text().splitlines(keepends=True):
        if line.startswith(('ATOM','HETATM')) and line.split()[-1] not in ('H','HD','HS'):
            fields=''.join(f'{v:8.4f}' if len(f'{v:8.4f}')==8 else f'{v:8.3f}' for v in src[inv[j]])
            assert len(fields)==24
            line=line[:30]+fields+line[54:]
            j+=1
        lines.append(line)
    assert j==len(perm)
    dest.write_text(''.join(lines))
