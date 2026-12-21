"""Deterministic PDB subset. No missing atoms are modelled or relabelled."""
from safety import D,T,W,SEED,check,sha,write,read,status
from collections import defaultdict,Counter
from pathlib import Path
import random,os,tarfile,gzip
import numpy as np
from scipy.spatial import cKDTree
from rdkit import Chem
from geometry import signed,length

AA=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
            [5,11,8,8,6,9,9,4,10,8,8,9,8,11,7,6,7,14,12,7]))
NCAA={'M3L':12,'HYP':8,'SEP':10}
AA.update(NCAA)
CAP={'NME','ACE','NH2'}
def res(line): return line[17:20].strip()
def name(line): return line[12:16].strip()
def group(line): return line[17:27]
def coord(lines): return np.array([[float(l[k:k+8]) for k in (30,38,46)] for l in lines])
def records(txt):
    atoms={}
    for l in txt.splitlines():
        if l.startswith('ENDMDL'):break
        if not l.startswith(('ATOM  ','HETATM')) or l[16] not in ' A':continue
        el=l[76:78].strip() or name(l).strip('0123456789')[0]
        if el not in ('H','D'): atoms.setdefault((group(l),name(l)),l)
    return list(atoms.values())
def unpack():
    out=W/'cpsea_samples'
    out.mkdir(exist_ok=True)
    files=[]
    formats=Counter()
    with tarfile.open(T,'r:gz') as tar:
        for entry in tar:
            if entry.isdir():continue
            f=Path(entry.name)
            check(entry.isfile() and f.parent==Path('CPSea_sample_100') and entry.size<20_000_000,entry.name)
            formats[''.join(f.suffixes)]+=1
            check(f.suffixes[-2:]==['.pdb','.gz'],'unexpected CPSea')
            p=out/f.stem
            check(not p.is_symlink() and p not in files,'duplicate CPSea')
            txt=gzip.decompress(tar.extractfile(entry).read())
            p.write_bytes(txt)
            files.append(p)
    chains=Counter()
    for p in files:
        seq=Counter(x[21] for x in p.read_text().splitlines() if x.startswith('ATOM  ') and name(x)=='CA')
        chains[''.join(sorted(seq))]+=1
    return files,dict(archive=str(T),sha256=sha(T),formats=dict(formats),chain_sets=dict(chains),n=len(files))
def residue_map(lines):
    g=defaultdict(dict)
    for i,l in enumerate(lines):g[group(l)][name(l)]=i
    return g
def letters(seq):
    return [k for k in seq if k[:3] in AA]
def missing(g,keys):
    return {k:AA[k[:3]]-len(set(g[k])-{'OXT'}) for k in keys if AA[k[:3]]>len(set(g[k])-{'OXT'})}
def select():
    files,cp=unpack()
    manifest=read(D/'download_manifest.json')
    inv=dict(root=str(D),version=manifest['version'],manifest_sha256=sha(D/'download_manifest.json'),record=manifest['record'],CPSea=cp)
    for src in ('pepbench','LNR','ProtFrag'):
        root=D/src
        inv[src]=dict(entries=sorted(p.name for p in root.iterdir()),
                   pdbs=sum(f.name.endswith('.pdb') for f in os.scandir(root/'pdbs')),
                   index={p.name:sum(bool(x.strip()) for x in p.open()) for p in root.glob('*.txt')})
    chosen=[]
    rng=random.Random(SEED)
    for src,index in [('pepbench','valid'),('LNR','test')]:
        pool=[]
        labels=Counter()
        for row in (D/src/(index+'.txt')).read_text().splitlines():
            key,pr,li,_=row.split()
            p=D/src/'pdbs'/(key+'.pdb')
            ls=[l for l in records(p.read_text()) if l[21]==li]
            g=residue_map(ls)
            keys=letters(g)
            labels.update(k[:3] for k in g if k[:3] not in AA and k[:3]!='HOH')
            ok=not missing(g,keys) and all({'N','C','CA','O'}<=set(g[k]) for k in keys)
            if ok:
                distances=length(coord(ls),[[g[a]['C'],g[b]['N']] for a,b in zip(keys,keys[1:])])
                ok=bool((distances<1.7).all())
            pool.append((key,src,str(p),pr,li,len(keys),ok))
        inv[src]['other_peptide_chain_labels']=dict(labels)
        if src=='pepbench':
            rng.shuffle(pool)
            for lo,hi in [(4,6),(7,10),(11,15)]:
                valid=[r for r in pool if lo<=r[5]<=hi and r[-1]]
                valid.sort(key=lambda r:r[5] not in (4,15))
                # One per available length first, then top up from the shuffled stratum.
                distinct=list({n:next(o for o in valid if o[5]==n) for n in dict.fromkeys(v[5] for v in valid)}.values())
                batch=(distinct+[v for v in valid if v not in distinct])[:4]
                check(len(batch)==4,'stratum underflow')
                chosen+=sorted(batch,key=lambda r:r[5])
        else:
            # Three additional deposited LNR structures are missing from test.txt.
            extras={'3ask':('A','P'),'3v7d':('B','E'),'5gr9':('B','C')}
            check(set(p.stem for p in (D/src/'pdbs').glob('*.pdb'))-set(r[0] for r in pool)==set(extras),'LNR extras')
            inv[src]['unlisted_receptor_peptide_chains']=extras
            for key,(pr,li) in extras.items():
                pool.append((key,src,str(D/src/'pdbs'/(key+'.pdb')),pr,li,None,None))
            special='1elr 1jrr 3ask 3brh 3v7d 4w50 5gr9 6seo'.split()
            chosen+=[next(r for r in pool if r[0]==key) for key in special]
    chosen+=[('CP%02d'%i,'CPSea',str(p),'R','L',None,None) for i,p in enumerate(files[:10],1)]
    check(len(chosen)==30 and len({s[0] for s in chosen})==30,'bad panel')
    return inv,chosen

def conect(txt,ls):
    serial={int(l[6:11]):i for i,l in enumerate(ls)}
    edges=set()
    for l in txt.splitlines():
        if not l.startswith('CONECT'):continue
        ids=[int(l[j:j+5]) for j in range(6,len(l),5) if l[j:j+5].strip().isdigit()]
        for b in ids[1:]:
            if ids[0] in serial and b in serial:
                edges.add(tuple(sorted([serial[ids[0]],serial[b]])))
    return edges
def block(ls):
    return '\n'.join(ls+['END',''])
def parse(ls,explicit,lig):
    raw=Chem.MolFromPDBBlock(block(ls),sanitize=False,removeHs=False,proximityBonding=True)
    check(raw is not None and raw.GetNumAtoms()==len(ls),'PDB atom loss')
    raw_ok=Chem.SanitizeMol(Chem.Mol(raw),catchErrors=True)==Chem.SanitizeFlags.SANITIZE_NONE
    m=Chem.RWMol(raw)
    g=residue_map(ls)
    fixes=[]
    for i,j in sorted(explicit):
        if not m.GetBondBetweenAtoms(i,j):
            m.AddBond(i,j,Chem.BondType.SINGLE)
            fixes.append(['CONECT',i,j])
    # PDB CONECT often omits multiplicities. Use the residue carbonyl template.
    for k,atoms in g.items():
        pairs=[('C','O')]
        if k[:3] in ('ASN','ASP'):pairs.append(('CG','OD1'))
        if k[:3] in ('GLN','GLU'):pairs.append(('CD','OE1'))
        if k[:3]=='M3L':
            m.GetAtomWithIdx(atoms['NZ']).SetFormalCharge(1)
            fixes.append(['quaternary_N+',atoms['NZ']])
        if k[:3]=='SEP':
            pairs.append(('P','O1P'))
            for tag in ('O2P','O3P'):
                m.GetAtomWithIdx(atoms[tag]).SetFormalCharge(-1)
                fixes.append(['phosphate_O-',atoms[tag]])
        for c,o in pairs:
            if not {c,o}<=set(atoms):continue
            b=m.GetBondBetweenAtoms(atoms[c],atoms[o])
            if b and b.GetBondType()==Chem.BondType.SINGLE:
                b.SetBondType(Chem.BondType.DOUBLE)
                fixes.append(['carbonyl',atoms[c],atoms[o]])
    mol=m.GetMol()
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol,replaceExistingTags=False)
    Chem.AssignStereochemistry(mol,cleanIt=False,force=True)
    err=float(abs(mol.GetConformer().GetPositions()-coord(ls)).max())
    check(err==0 and mol.GetConformer().Is3D(),'3D changed')
    if lig:
        check(len(Chem.GetMolFrags(mol))==1,'disconnected peptide')
        check(all(mol.GetBondBetweenAtoms(*pair) for pair in explicit),'CONECT lost')
    return mol,dict(raw_sanitize=raw_ok,sanitize=True,max_coord_error_A=err,template_changes=fixes)
def sample(entry):
    key,src,path,pr,li,_,_=entry
    txt=Path(path).read_text()
    atoms=records(txt)
    ls=[l for l in atoms if l[21]==li and (res(l) in AA or res(l) in CAP)]
    prot=[l for l in atoms if l[21] in pr and res(l) in AA]
    near=cKDTree(coord(ls)).query(coord(prot))[0]<=10.
    residues={group(l) for l,v in zip(prot,near) if v}
    pocket=[l for l in prot if group(l) in residues]
    explicit=conect(txt,ls)
    mol,stats=parse(ls,explicit,True)
    protein,pstats=parse(pocket,set(),False)
    xyz=coord(ls)
    g=residue_map(ls)
    keys=letters(g)
    ca_ids=[k for k in keys if {'N','C','CA','CB'}<=set(g[k])]
    ca=[[g[k][n] for n in ('CA','N','C','CB')] for k in ca_ids]
    volumes=signed(xyz,ca)
    aa_pairs=list(zip(keys,keys[1:]))
    seam=[]
    kinds=[]
    for b in mol.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if group(ls[i])==group(ls[j]):continue
        pair={name(ls[i]),name(ls[j])}
        if pair=={'SG'}: kind='disulfide'
        elif pair=={'NZ','CG'} or pair=={'NZ','CD'}: kind='sidechain_lactam'
        elif {i,j}=={g[keys[-1]]['C'],g[keys[0]]['N']}:
            kind='head_tail'
            aa_pairs.append((keys[-1],keys[0]))
        else:
            check(pair=={'C','N'},f'{key}:unexpected crosslink {ls[i]} {ls[j]}')
            continue
        check(b.IsInRing() and (src!='CPSea' or tuple(sorted([i,j])) in explicit),'unverified cycle '+key)
        seam.append([i,j]);kinds.append(kind)
    if src=='CPSea' or key in ('4w50','4dcb'):check(len(seam)==1,'missing cycle '+key)
    omegas=[[g[a]['CA'],g[a]['C'],g[b]['N'],g[b]['CA']] for a,b in aa_pairs]
    cn=[o[1:3] for o in omegas]
    amides=[list(v[::2]) for v in mol.GetSubstructMatches(Chem.MolFromSmarts('[C](=[O])-[N]'))]
    check(all(sorted(c) in [sorted(v) for v in amides] for c in cn),'missing amide '+key)
    ix=dict(omega=omegas,CN=cn,ca=ca,seam=seam,amides=amides)
    deficits=missing(g,keys)
    for e in seam:
        for a in e:
            if name(ls[a]) in ('CG','CD') and res(ls[a]) in ('ASP','GLU'):
                deficits.pop(group(ls[a]),None)  # lactam condensation consumes one oxygen
    row=dict(id=key,source=src,file=Path(path).name,sha256=sha(path),chains=[pr,li],aa=len(keys),
      sequence=[k[:3] for k in keys],caps=[k[:3] for k in g if k[:3] in CAP],missing_heavy=deficits,
      terminal_OXT='OXT' in g[keys[-1]],ligand=stats,pocket=pstats,N_lig=len(ls),N_prot=len(pocket),
      N_prot_strict_10A=int(near.sum()),L=int((volumes>0).sum()),D=int((volumes<0).sum()),
      D_geometry=[k for k,v in zip(ca_ids,volumes) if v<0],ncaa_label=sum(k[:3] in NCAA for k in keys),
      chiral_tags=sum(bool(a.GetChiralTag()) for a in mol.GetAtoms()),amides=len(amides),backbone_CN=len(cn),
      closure_type=kinds,closure_pairs=seam,closure_A=length(xyz,seam).tolist(),closed=bool(kinds),
      ligand_CONECT_count=len(explicit),elements=dict(Counter(a.GetSymbol() for a in mol.GetAtoms())))
    return row,ls,mol,protein,ix

if __name__=='__main__':
    inv,ids=select()
    write(W/'selection.json',dict(inventory=inv,entries=ids))
    status('SELECTION',ids=[v[0] for v in ids])
    for item in ids:
        try:
            r,*_=sample(item)
            print(r['id'],r['aa'],r['N_lig'],r['N_prot'],r['closure_type'],r['D'],r['missing_heavy'],r['ligand'])
        except Exception:
            import traceback
            print(item[0])
            traceback.print_exc()
