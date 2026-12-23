"""Blind rows and cross-panel receptor coordinates are only materialized under the final model lock."""
import safety as s
from safety import *
import numpy as np,torch
from rdkit import Chem
from types import SimpleNamespace as NS
from pep_data import pocket,frame,protein
from samples import records,AA,CAP,group,res,name,residue_map,coord,letters,sample
from scipy.spatial import cKDTree
from functools import lru_cache
from collections import Counter
from dataset import Source
from score import DEV
import score

def locked():
    check(LOCK.is_file() and read('GATE0_M1.json')['passed'] and not (R/'STOP.json').exists(),'M1 not sealed')
    decision=read(LOCK)
    fixed(WEIGHT,decision['sha256'])
    fixed(R/'CONFIG.json',decision['config']);fixed(MONITOR,decision['curves'])
    check(decision['winner']['flip_ok'] and (decision['winner']['eligible'] or decision['SM_fallback']),'selection')
    s.PHASE='blind'
    s.test_boundary()
    return decision

def sealed(root,f):
    he=next(a for a,b in map(str.split,(root/'ARTIFACTS.sha256').read_text().splitlines()) if b==f)
    fixed(root/f,he)
    return root/f

def readrows(p):
    return list(map(json.loads,p.read_text().splitlines()))

def panels():
    check(s.PHASE=='blind','sealed')
    a=read(sealed(P5,'SPLIT_AUDIT.json'))
    fixed(P5W/'blind/records.json',a['blind_digest'])
    records=read(P5W/'blind/records.json')
    p=a['panels']
    short=[k for k in p['pep_val_heldout'] if 4<=records[k]['aa']<=6]
    return dict(LNR=p['LNR_4_6'],PepBench=short,CPSea=p['CPSea_short'])

def jobs():
    check(s.PHASE=='blind','sealed')
    rows=readrows(sealed(H,'DOCKING_ROWS.jsonl'))
    plan=[{k:r[k] for k in ('pocket','slot','seed')} for r in rows if r['arm']=='U1']
    check(len(plan)==90 and {(x['pocket'],x['seed']) for x in plan}==set(itertools.product(
        [q['pocket'] for q in roster()['test_dev']],SM_SEEDS)),'SM pairing')
    return plan

def load_pep(k):
    check(s.PHASE=='blind','no blind inputs')
    sig=read(P5W/'replay/lock.json')
    fixed(P5W/'blind/meta.json',sig['inputs'])
    fixed(sealed(P5,'DECISION_LOCK.json'),sig['decision'])
    f=P5W/'blind'/(k+'.pt')
    fixed(f,read(P5W/'blind/meta.json')[k])
    x=torch.load(f,map_location='cpu',weights_only=False)
    check(x.key==k,'blind graph')
    for n in ['p5_phys','p5_frag','p5_nf']:
        if n in x.graph:del x.graph[n]
    return x

def barcodes(prot):
    return [l[17:27] for l in prot]

def unwrap(pk):
    return (pk['graph']['pos'].double()@pk['frame']['axes'].double().T+pk['frame']['origin'].double()).numpy()

def pep_case(k):
    x=load_pep(k)
    rec=read(P5W/'blind/records.json')[k]
    entry=rec['entry']
    _,_,path,pr,li,*_=entry
    fixed(Path(path),rec['sha256'])
    meta,ls,m,_,_=sample(entry)
    atoms=records(Path(path).read_text())
    ps=[a for a in atoms if a[21] in pr and res(a) in AA]
    use={group(a) for a,d in zip(ps,cKDTree(coord(ls)).query(coord(ps))[0]) if d<=10.}
    pk=[a for a in ps if group(a) in use]
    g=residue_map(ls)
    keys=letters(g)
    parent={'M3L':'LYS','HYP':'PRO','SEP':'SER'}
    code=dict(zip(list(AA)[:20],'ARNDCQEGHILKMFPSTWYV'))
    x.seq=''.join(code[parent.get(v[:3],v[:3])] for v in keys)
    x.index=[g[v] for v in keys]
    check(len(keys)==x.aa and np.max(abs(coord(ls)-x.xyz))<1e-4,'ligand correspondence')
    p=dict(graph=pocket(x),element=x.graph.x[:x.P,0].long(),frame=dict(axes=x.axes,origin=x.origin))
    check(len(pk)==x.P and np.max(abs(unwrap(p)-coord(pk)))<1e-4,'pocket correspondence')
    return NS(k=k,x=x,m=m,p=p,labels=barcodes(pk),prot='\n'.join(pk)+'\nEND\n',ref=x.xyz,
              xyz=unwrap(p),L=x.aa,seq=x.seq)

def cross_sm(src,k,boxes):
    p=src.pocket(k)
    xyz=unwrap(p)
    box=boxes[k]
    folder=DEV/'scoring'/f"protein_{box['index']:02}"
    prot=[l for l in (folder/'protein.pdb').read_text().splitlines() if l.startswith(('ATOM  ','HETATM'))]
    d,i=cKDTree(coord(prot)).query(xyz)
    # Some test_dev Vina receptors omit incomplete residues. Match every retained
    # atom by serial and coordinates and keep whole input residues for contacts.
    ok=d<.003
    check(sorted(i[ok].tolist())==list(range(len(prot))),'SM PDB correspondence')
    serial=np.asarray(p['atom_ids'])
    labels=[None]*len(xyz)
    for j in np.where(ok)[0]:
        row=prot[i[j]]
        check(int(row[6:11])==serial[j] and row[17:20]==p['residue_names'][j],'SM atom label')
        labels[j]=row[17:27]
    missing=np.flatnonzero(~ok)
    if len(missing):
        for js in np.split(missing,np.where((np.diff(missing)!=1)|(np.diff(serial[missing])!=1))[0]+1):
            names={p['residue_names'][j] for j in js}
            ca=np.flatnonzero(np.asarray(p['graph']['node_entity'])[js]==5)
            check(len(names)==1 and ca.tolist()==[1] and int(p['element'][js[0]])==7,'SM partial residue boundary')
            for j in js:labels[j]=f"{p['residue_names'][j]}@{int(serial[js[1]])}"
    check(all(labels),'SM unlabeled atoms')
    ref=src.pose(next(r for r in src.rows['test_dev'] if r['pocket']==k),False)
    ligand=ref.mol.GetConformer().GetPositions()
    native=ligand@p['frame']['axes'].double().numpy().T+p['frame']['origin'].double().numpy()
    return NS(k=k,p=p,labels=labels,ref=native,seq=None,xyz=xyz,
              prot=(folder/'protein.pdb').read_text(),box=box,receptor=folder/'receptor.pdbqt')

def g_for_pep(case):
    from frames import frame
    g=case.p['graph']
    basis=frame(protein(g).graph)
    fr=case.p['frame']
    # The B+ pose model was trained in the canonical receptor basis.
    axes=fr['axes'].double()@basis.axes.double()
    origin=basis.origin.double()@fr['axes'].double().T+fr['origin'].double()
    loc=dict(g,pos=basis.local(g['pos']))
    check(np.max(abs((loc['pos'].double()@axes.T+origin).numpy()-case.xyz))<1e-4,'world frame')
    return loc,dict(axes=axes,origin=origin)

def journal_mol(path,m):
    data=m.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble))
    tmp=path.with_suffix('.part')
    tmp.write_bytes(data);tmp.replace(path)
    back=Chem.Mol(path.read_bytes())
    check(np.array_equal(m.GetConformer().GetPositions(),back.GetConformer().GetPositions()),'raw world serialization')
    return dict(path=str(path.relative_to(W)),sha256=sha(path))

def molecule(f):
    p=W/f['path']
    fixed(p,f['sha256'])
    return Chem.Mol(p.read_bytes())
