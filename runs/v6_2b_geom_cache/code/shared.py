import os,sys,json,time,hashlib,math,pickle,sqlite3,csv,random,traceback
from pathlib import Path
from types import SimpleNamespace as Obj
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
import multiprocessing as mp
from rdkit import Chem,rdBase
import torch
from sigmadesign6.common import D,V,A,T,F,L,DATA,read,write,rows,sha
from sigmadesign6.chemistry import strip,restore,sites,directions_v2,LABELS,smi
from sigmadesign6.bare_bank import BareBank,tally
from sigmadesign5 import templates as tpl
from sigmadesign.joint import release_graphs as rg
from sigmadesign.joint.release_chemistry import port_kind,environment
import probe as prior
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and not torch.cuda.is_initialized()
torch.set_num_threads(1)
Q,H,B,P,G,O=[Path(os.environ[k]) for k in ('Q','H','B','P','G','O')]
BAD='920/C1CCCCCCCCC1'
JOBS=min(int(os.environ.get('JOBS','40')),len(os.sched_getaffinity(0)))
def stamp(*args):
    print(time.strftime('%F %T'),*args,flush=True)
def save(name,v):
    write(Q/name,v)
def table(name,seq):
    with (Q/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(seq[0]),lineterminator='\n')
        w.writeheader();w.writerows(seq)
def encode(r):return pickle.dumps(r,protocol=5)
def dump(f,r):pickle.dump(r,f,protocol=5)
def records(name):
    with (H/name).open('rb') as f:
        while f.peek(1):yield pickle.load(f)
def put(name,r):
    p=H/name
    with p.with_suffix('.tmp').open('wb') as f:dump(f,r)
    p.with_suffix('.tmp').replace(p)
def get(name):
    with (H/name).open('rb') as f:return pickle.load(f)
def band(n):return '1' if n==1 else '2-3' if n<=3 else '4-6' if n<=6 else '7+'
def finite(*a):
    for x in a:
        if not np.isfinite(x).all():raise FloatingPointError('NaN or Inf')
def denysets():
    assert sha(O/'test_manifest.csv')==read(O/'TEST_LOCK.json')['files']['test_manifest.csv']
    off=rows(O/'test_manifest.csv');val=[t for t in rows(T/'parents.csv') if t['split']=='val_unseen_parents']
    assert len(off)==100 and len(val)==512
    return dict(official100=prior.blockset(off),val512=prior.blockset(val))
def hits(fp,deny):
    return [group+'_'+key for group,sets in deny.items() for key,x,s in zip(prior.KEYS,fp,sets) if x in s]
def fit_part(p,xyz,bank):
    k,ids,orders=p
    q=bank.body(k)['q'].numpy().astype(float);src=xyz[ids].astype(float)
    order,rot,trans=tpl.fit_core(q,src,np.asarray(orders))
    d=float(np.sqrt((np.square(src[order]-(q@rot.T+trans)).sum(1)).mean()))
    finite(rot,trans,d)
    return order,rot,trans,d
def partition(obs,cd_validation=False):
    m=obs.molecule
    units=obs.rep.units
    ports={p['source_anchor'] for u in units for p in u.record['ports']}
    mods=[tuple(v['source_atoms']) for u in units for v in u.record['modifications']]
    bare,edits,keep,occ=strip(m,mods,ports)
    if smi(restore(bare,edits))!=smi(m):return None,'roundtrip'
    Chem.AssignStereochemistry(bare,cleanIt=True,force=True)
    active=any(n for _,_,n,_ in sites(bare,occ))
    frags={a:i for i,u in enumerate(units) for a in u.rigid_atom_set}
    # Unknown slots cannot become linker templates. If the legacy diagnostic
    # cannot name one, retain the independently validated whole deco graph.
    try:parts,missing,links,pp,mods2,exception=prior.extract(obs)
    except KeyError as exc:
        if exc.args!=('_SigmaDesignPhysicalIndex',):raise
        # The only sulfur template (1023/S) has two H replacement sites.
        # A six-coordinate octahedral S requires six substituents. Never
        # force this through the capper or fabricate a linker training edge.
        assert [k for k in prior.bank.bodies if k.startswith('1023/')]==['1023/S']
        assert prior.bank.reference_mol('1023/S').GetAtomWithIdx(0).GetTotalNumHs()==2
        assert any(u.core_id==1023 and len(u.rigid_atom_set)==1 and len(u.record['ports'])==6
                   and m.GetAtomWithIdx(u.rigid_atom_set[0]).GetChiralTag()==Chem.ChiralType.CHI_OCTAHEDRAL
                   for u in units)
        return dict(n=len(units),owner=[frags[a] for a in keep],keep=keep,occ=sorted(occ),edits=edits,
                    bare=bare.ToBinary(),active=active,full=False,links=[],missing=['octahedral_S6_cap']),'retained'
    except AssertionError as exc:
        if traceback.extract_tb(exc.__traceback__)[-1].name!='unknown_with_stereo_h':raise
        assert any(u.core_id is None for u in units)
        for u in units:
            if u.core_id is None:continue
            ix=list(u.rigid_atom_set)
            mm=tpl.isolated_core(m,ix)
            if tpl.body_key(u.core_id,mm) in prior.excluded:return None,'v60_exception'
            if u.core_id==920:return None,'isolated_920'
        return dict(n=len(units),owner=[frags[a] for a in keep],keep=keep,occ=sorted(occ),edits=edits,
                    bare=bare.ToBinary(),active=active,full=False,links=[],missing=['unknown_core'],
                    deco_only_unknown_cap=True),'retained'
    assert pp==ports and len(parts)==len(units)
    if exception:return None,'v60_exception'
    if any(p['key']==BAD for p in parts):
        if not cd_validation:return None,'isolated_920'
        # Frozen validation on the observed ligand needs no body or template.
        # Exclude this parent from all port and linker operations.
        missing.append(dict(reason='isolated_920'))
    full=not missing
    rec=dict(n=len(parts),owner=[frags[a] for a in keep],keep=keep,occ=sorted(occ),edits=edits,bare=bare.ToBinary(),
             active=active,full=full,links=links,missing=sorted({x['reason'] for x in missing}))
    if full:
        rec['parts']=[(p['key'],p['idx'],prior.bank.orders(p['key'],p['mol']).tolist()) for p in parts]
        rec['all_single']=all(t==1 for *_,t in links)
        rec['tree']=len(links)==len(parts)-1
    return rec,'retained'
def clean_graph(m,xyz):
    z=Chem.Mol(m)
    z.RemoveAllConformers()
    cf=Chem.Conformer(z.GetNumAtoms())
    for i,a in enumerate(z.GetAtoms()):
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        cf.SetAtomPosition(i,xyz[i].astype(float))
    z.AddConformer(cf)
    assert all(int(a.GetChiralTag())==0 for a in z.GetAtoms())
    g=tpl.mol_to_chemical_graph(z)
    x=g['atom_features'].numpy()
    e=g['edge_index'].numpy().reshape(2,-1)
    attr=g['bond_features'].numpy().reshape(-1,4).astype('f4')
    assert x.shape==(len(xyz),10) and not x[:,9].any()
    finite(x,attr,xyz)
    return x,e,attr
