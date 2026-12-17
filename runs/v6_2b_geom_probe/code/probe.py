"""CPU-only audit. The only materialized GEOM conformers are the sampled first ones."""
import os,time
start=time.perf_counter()
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
import numpy as np, multiprocessing as mp, torch, traceback
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
from rdkit import Chem,rdBase
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds import MurckoScaffold
from schema import P,G,save,sha,N
from sigmadesign6.common import D,L,A,T,M,F,rows,read
from sigmadesign6.chemistry import strip,smi,sites,restore,LABELS
from sigmadesign6.bare_bank import BareBank,bare_fragment
from sigmadesign5 import templates
from sigmadesign.joint import release_graphs as rg
import port_dp
B=Path(os.environ['B']);O=Path(os.environ['O'])
KEYS=('smiles','inchi14','murcko')
BAD='920/C1CCCCCCCCC1'
ELEMENTS={6,7,8,9,15,16,17,35,53}
def fingerprints(m):
    mol=Chem.Mol(m)
    Chem.RemoveStereochemistry(mol)
    sm=Chem.MolToSmiles(mol,isomericSmiles=False)
    ik=inchi.MolToInchiKey(mol).split('-')[0]
    if not ik or len(ik)!=14:raise ValueError('missing InChIKey')
    sc=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False)
    return sm,ik,sc

def blockset(data):
    return [set(t) for t in zip(*(fingerprints(Chem.MolFromSmiles(r['canonical'])) for r in data))]

def library():
    return SimpleNamespace(release=L,templates_by_condition={(int(r['core_id']),r['condition_id']) for r in rows(A/'release_rows.csv')})

def setup():
    global deny,lib,bank,excluded
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    assert sha(O/'test_manifest.csv')==read(O/'TEST_LOCK.json')['files']['test_manifest.csv']
    official=rows(O/'test_manifest.csv')
    val=[r for r in rows(T/'parents.csv') if r['split']=='val_unseen_parents']
    assert len(official)==100 and len(val)==512
    deny=dict(official100=blockset(official),val512=blockset(val))
    gate=read(A/'GATE0.json'); lock=read(A/'VOCAB_LOCK.json')
    assert gate['pass_gate'] and sha(A/'VOCAB_LOCK.json')==gate['lock_sha256']==read(T/'SPLIT_AUDIT.json')['lock_sha256']
    assert list(LABELS)==lock['id_to_label']
    excluded=set(lock['exceptions'])
    audit=read(B/'BANK_AUDIT.json')
    assert audit['static_gate'] and not audit['new_clashes']
    assert {x['key'] for x in audit['inherited_unchanged']}=={BAD}
    assert sha(Path(templates.__file__))==audit['inputs']['templates_fixed.py']
    assert sha(D/'sigmadesign6/bare_bank.py')==audit['inputs']['bare_bank.py']
    bank=BareBank.load(B)
    assert len(bank.bodies)==2184 and BAD in bank.bodies
    port_dp.bind(bank)
    lib=library()
    rg.publication_scripts()
    from slot_codec import decode
    idx=rg.indexed_graphs(lib)
    assert len(idx._constitutional)>0
    rg._rule_index(L.resolve())
    print('ready',len(bank.bodies),{k:list(map(len,v)) for k,v in deny.items()},flush=True)

def unknown_with_stereo_h(parent,ix):
    # Narrow diagnostic for an unregistered fragment only. The v5 cap routine
    # expects all newly attached hydrogens to be removable by RemoveHs.
    from sigmadesign.joint import release_chemistry as rc
    exits=[]
    for local,a in enumerate(ix):
        atom=parent.GetAtomWithIdx(a)
        for bond in atom.GetBonds():
            peer=bond.GetOtherAtom(atom)
            if peer.GetIdx() not in ix:
                exits.append(dict(source_anchor=a,source_peer=peer.GetIdx(),source_bond=bond.GetIdx(),
                    anchor=local,bond_type=int(bond.GetBondType()),stereo=int(bond.GetStereo()),
                    peer=rc.environment(peer),bond_class='cut'))
    stub,ports,stereo=rc.describe_chemistry(parent,ix,exits)
    assert not stereo and len(ports)==1 and exits[0]['bond_type']==1
    piece=rc._piece(dict(stub=stub,ports=ports,internal_double_stereo=stereo,q=ix),0,{},0)
    Chem.SanitizeMol(piece)
    cap=[a for a in piece.GetAtoms() if not a.HasProp('_SigmaDesignPhysicalIndex')]
    assert len(cap)==1 and cap[0].GetAtomicNum()==1
    assert cap[0].GetNeighbors()[0].GetChiralTag()==Chem.ChiralType.CHI_SQUAREPLANAR
    result=Chem.RemoveAllHs(piece)
    assert [a.GetIntProp('_SigmaDesignPhysicalIndex') for a in result.GetAtoms()]==list(range(len(ix)))
    assert [a.GetAtomicNum() for a in result.GetAtoms()]==[parent.GetAtomWithIdx(i).GetAtomicNum() for i in ix]
    return templates.normalize_capped(result)

def extract(obs):
    units=obs.rep.units;m=obs.molecule
    pp={p['source_anchor'] for u in units for p in u.record['ports']}
    mods=[v['source_atoms'] for u in units for v in u.record['modifications']]
    parts=[];owner={};missing=[];exception=False
    for j,u in enumerate(units):
        ix=list(u.rigid_atom_set)
        cap_fallback=False
        try:mol=templates.isolated_core(m,ix)
        except KeyError as exc:
            if u.core_id is not None or exc.args!=('_SigmaDesignPhysicalIndex',):raise
            mol=unknown_with_stereo_h(m,ix)
            cap_fallback=True
        if u.core_id is not None and templates.body_key(u.core_id,mol) in excluded:exception=True
        pairs=[tuple(ix.index(a) for a in v['source_atoms']) for v in u.record['modifications']]
        ports={ix.index(p['source_anchor']) for p in u.record['ports']}
        key,bare,keep,blocked=bare_fragment(mol,u.core_id if u.core_id is not None else -1,pairs,ports)
        assert {keep[a] for a in blocked}==ports
        idx=[ix[i] for i in keep]
        for local,a in enumerate(idx):owner[a]=(j,local)
        cause=('unknown_core' if u.core_id is None else 'missing_bare_body' if key not in bank.bodies
               else 'quarantined_920' if key==BAD else None)
        if cause:
            missing.append(dict(reason=cause,smiles=smi(bare),core=u.core_id,slot=j,cap_fallback=cap_fallback,
                                ring=bool(bare.GetRingInfo().NumRings()),raw_key=u.core_key))
        parts.append(dict(key=key,mol=bare,idx=idx))
    links=[]
    for bond in m.GetBonds():
        a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if a not in owner or b not in owner:continue
        if owner[a][0]!=owner[b][0]:links.append((*owner[a],*owner[b],int(bond.GetBondType())))
    assert pp=={parts[f]['idx'][a] for i,j,k,l,t in links for f,a in ((i,j),(k,l))}
    return parts,missing,links,pp,mods,exception

def decoration(m,mods,pp,exception):
    bare,entries,keep,blocked=strip(m,mods,pp)
    counts=Counter(LABELS[t] for i,tag,ls in entries for _,t in ls)
    rt=smi(restore(bare,entries))==smi(m)
    Chem.AssignStereochemistry(bare,cleanIt=True,force=True)
    ss=sites(bare,blocked)
    assert not any(occ and n for _,occ,n,_ in ss)
    directions=sum(n for _,_,n,_ in ss)
    status='gate_exception_body' if exception else 'roundtrip_mismatch' if not rt else 'no_open_site' if not directions else 'usable'
    return dict(mods=dict(counts),open_sites=sum(n>0 for _,_,n,_ in ss),directions=directions,roundtrip=rt,deco=status)

def fit(parts,xyz):
    errors=[]
    for p in parts:
        k=p['key']
        src=xyz[p['idx']]
        p['orders']=bank.orders(k,p['mol'])
        q=bank.body(k)['q'].double().numpy()
        order,rot,center=templates.fit_core(q,src,p['orders'])
        assert sorted(order.tolist())==list(range(len(src)))
        rmsd=float(np.sqrt(np.square(src[order]-(q@rot.T+center)).sum(1).mean()))
        if not np.isfinite(rmsd):raise FloatingPointError(k)
        errors.append(rmsd)
    return max(errors)

def task(item):
    pos,(i,offset,size)=item
    r=dict(id=i,stage='decode')
    try:
        raw=os.pread(fd,size,offset)
        assert len(raw)==size
        m=Chem.Mol(raw)
        assert m is not None and m.GetNumConformers()==1
        m=Chem.RemoveHs(m)
        coords=m.GetConformer().GetPositions()
        if not np.isfinite(coords).all():raise FloatingPointError(i)
        r.update(stage='identity',heavy=m.GetNumHeavyAtoms(),elements=all(a.GetAtomicNum() in ELEMENTS for a in m.GetAtoms()),
                 connected=len(Chem.GetMolFrags(m))==1,size=8<=m.GetNumHeavyAtoms()<=50)
        fp=fingerprints(m)
        hit=[which+'_'+nm for which,sets in deny.items() for nm,x,s in zip(KEYS,fp,sets) if x in s]
        r.update(group=fp[1],residual_h=m.GetNumAtoms()-m.GetNumHeavyAtoms(),hits=hit,clean=bool(r['elements'] and r['connected'] and r['size'] and not hit))
        r['stage']='read_observation'
        sdf=P/'tmp'/('conf_'+str(os.getpid())+'.sdf')
        try:
            Chem.MolToMolFile(m,str(sdf))
            try:obs=rg.read_observation(lib,sdf)
            except rg.LigandEncodingError as e:
                r.update(read_ok=False,reason=e.diagnostics['failure_stage'],detail=e.diagnostics['reason'])
                return r
        finally:
            sdf.unlink(missing_ok=True)
        if Chem.MolToSmiles(obs.molecule,isomericSmiles=False)!=fp[0]:
            # A stereo-defining imine H may survive RemoveHs but disappear when
            # the SDF is reread. Such rows are already outside the element gate.
            assert r['residual_h'] and not r['clean'] and not r['elements']
            assert Chem.MolToSmiles(Chem.RemoveAllHs(m),isomericSmiles=False)==Chem.MolToSmiles(obs.molecule,isomericSmiles=False)
            r['residual_h_sdf_change']=True
        xyz=coords[obs.source_sdf_ids]
        assert np.max(np.abs(obs.xyz-xyz))<0.00011
        r.update(read_ok=True,version=obs.partition_version,stage='fragments',n=len(obs.rep.units))
        parts,missing,links,pp,mods,exception=extract(obs)
        r.update(missing=missing,full=not missing,stage='decoration',cross_bond_orders=[e[-1] for e in links])
        r.update(decoration(obs.molecule,mods,pp,exception))
        if r['clean'] and not missing and len(parts)>=2:
            r['stage']='fit'
            r['fit_max_A']=fit(parts,xyz)
            r['stage']='reach'
            r.update(port_dp.diagnose(parts,links,True))
        r['stage']='done'
        return r
    except (AssertionError,FloatingPointError):
        print('fatal',i,r['stage'],flush=True);raise
    except Exception as e:
        r.update(error=type(e).__name__,detail=str(e),trace=traceback.format_exc())
        return r

def main():
    global fd
    schema=read(P/'SOURCE_SCHEMA.json')
    selected=read(P/'tmp/selected.json')
    assert len(selected)==len(set(i for i,_,_ in selected))==N
    assert [i for i,_,_ in selected]==list(map(int,(P/'train_indices.txt').read_text().splitlines()))
    assert sha(P/'train_indices.txt')==schema['sampling']['index_sha256']
    file=G/'train_data.pickle'
    assert file.stat().st_size==schema['files']['train']['bytes']
    fd=os.open(file,os.O_RDONLY)
    workers=min(16,len(os.sched_getaffinity(0)))
    print('preparing',workers,flush=True)
    setup()
    now=time.perf_counter()
    rec=[]
    with mp.get_context('fork').Pool(workers) as pool, (P/'tmp/raw.jsonl').open('w') as f:
        for j,r in enumerate(pool.imap_unordered(task,enumerate(selected),chunksize=8),1):
            rec.append(r);f.write(__import__('json').dumps(r,allow_nan=False)+'\n')
            if j%500==0:
                f.flush()
                print(j,Counter(t['stage'] for t in rec),round(time.perf_counter()-now,2),flush=True)
    stop=time.perf_counter()
    os.close(fd)
    assert len(rec)==N and not torch.cuda.is_initialized()
    save('tmp/timing.json',dict(cpu_workers=workers,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        cuda_initialized=torch.cuda.is_initialized(),startup_s=now-start,parallel_s=stop-now,probe_wall_s=stop-start,
        mol_per_second=N/(stop-now),rdkit=rdBase.rdkitVersion,torch=torch.__version__,
        deny_key_counts={k:dict(zip(KEYS,map(len,v))) for k,v in deny.items()}))
    errors=[r for r in rec if 'error' in r]
    if errors:
        print(Counter((r['stage'],r['error']) for r in errors))
        for r in errors[:3]:print(r['id'],r['trace'])
        raise RuntimeError('Unresolved errors')
if __name__=='__main__':main()
