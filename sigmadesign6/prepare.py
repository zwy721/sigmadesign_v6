"""Cache one bare graph per canonical parent, and the observed 3D pose per named pair."""
from .common import *
from .chemistry import *
from .identity import official,parents,deny
import sqlite3, gzip, pickle, random, multiprocessing as mp
from collections import Counter
from rdkit import rdBase
from sigmadesign.joint.release_graphs import publication_scripts
from sigmadesign5.connection_data import read_pocket
from sigmadesign5.official_data import pack_pocket
from sigmadock.chem.processing import mol_to_chemical_graph
import torch

SEED=20261217
FIX=V/'experiments/2026-12/12/library_label_fix/runs'
ORIGINAL=V/'runs/crossdocked2020/data/train'
def ro(p):return sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
def fill(job):
    sha256,path0=job
    return sha256,pack_pocket(*read_pocket(DATA/path0,sha256))

def plan(doc,exclude_keys):
    from slot_codec import decode
    mol=decode(doc)
    assert smi(mol)==doc['canonical']
    ports={p['source_anchor'] for s in doc['slots'] for p in s['ports']}
    assert ports=={i for e in doc['links'] for i in e['bond'][1:3]}
    pairs=[x['source_atoms'] for s in doc['slots'] for x in s['modifications']]
    if any(s['result']['core_id'] in exclude_keys for s in doc['slots']):
        from sigmadesign5.templates import body_key,isolated_core
        for s in doc['slots']:
            c=s['result']['core_id']
            if c in exclude_keys and body_key(c,isolated_core(mol,s['coordinate_atoms'])) in exclude_keys[c]:
                return 'gate_exception_body'
    bare,edits,keep,blocked=strip(mol,pairs,ports)
    if smi(restore(bare,edits))!=doc['canonical']:return 'roundtrip_mismatch'
    Chem.AssignStereochemistry(bare,cleanIt=True,force=True)
    site=sites(bare,blocked)
    if not any(n for _,_,n,_ in site):return 'no_open_ring_site'
    assert all(not occ or not n for i,occ,n,nb in site)
    owner={i:j for j,s in enumerate(doc['slots']) for i in s['coordinate_atoms']}
    assert len(owner)==mol.GetNumAtoms()
    conf=Chem.Conformer(len(keep))
    bare.AddConformer(conf)
    g=mol_to_chemical_graph(bare)
    bare.RemoveAllConformers()
    ring_sets=[set(r) for r in bare.GetRingInfo().AtomRings()]
    token=[];neighbor=[];side=[];occ=[];active=[];types=[]; labelidx={}
    for i,o,n,nb in site:
        labelidx[i]=len(token)
        a=bare.GetAtomWithIdx(i)
        for s in range(max(n,1)):
            token.append(i);neighbor.append(nb);side.append((1-2*s) if n==2 else 0)
            occ.append(o);active.append(n>0)
            types.append((a.GetAtomicNum(),int(a.GetHybridization()),int(a.GetIsAromatic())))
    pair=np.array([[(any(i in r and j in r for r in ring_sets),bare.GetBondBetweenAtoms(i,j) is not None if i!=j else False) for j in token] for i in token],dtype=np.float32)
    return dict(keep=keep,edits=edits,labelidx=labelidx,site=site,is_ring_site=np.array([a.IsInRing() for a in bare.GetAtoms()]),
        atom=np.array(token),side=np.array(side),active=np.array(active),port_occupied=np.array(occ),types=types,
        ss=pair,x=g['atom_features'].numpy(),edge=g['edge_index'].numpy(),attr=g['bond_features'].numpy().astype(np.float32),
        frag=np.array([owner[i] for i in keep]),mol=bare.ToBinary(),truth=mol.ToBinary(),canonical=doc['canonical'],bare=smi(bare))

def pose(p,xyz):
    core=xyz[p['keep']]
    y=np.where(p['active'],0,-100)
    tips=np.zeros((len(y),3))
    labels={i:ls for i,_,ls in p['edits']}
    for i,o,n,nb in p['site']:
        if not n: continue
        pos=p['labelidx'][i]
        u=directions(core,i,nb,n)
        tips[pos:pos+n]=u
        ls=labels.get(i,())
        if not ls:continue
        if n==1:y[pos]=ls[0][1]
        else:
            delta=[np.dot(xyz[j]-core[i],u[0]-u[1]) for j,t in ls]
            order=np.argsort(-np.array(delta))
            if len(ls)==2 and delta[order[0]]*delta[order[1]]>=0:return None
            for k,idx in enumerate(order):
                y[pos+(k if len(ls)==2 else int(delta[idx]<0))]=ls[idx][1]
    assert (y>0).sum()==sum(len(e[-1]) for e in p['edits'])
    assert not ((p['port_occupied']>0)&(y>=0)).any()
    if not np.isfinite(tips).all():raise FloatingPointError('Invalid direction')
    return y.astype(np.int8),tips.astype(np.float32)

def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    gate=read(A/'GATE0.json')
    lock=read(A/'VOCAB_LOCK.json')
    assert gate['pass_gate'] and sha(A/'VOCAB_LOCK.json')==gate['lock_sha256']
    assert lock['chemistry_sha256']==sha(D/'sigmadesign6/chemistry.py') and tuple(lock['id_to_label'])==LABELS
    frames=FIX/'frames.sqlite'
    assert read(FIX/'ledger.json')['frame_sha256']==sha(frames)
    assert read(ORIGINAL/'manifest.json')['files']['official.sqlite']==sha(ORIGINAL/'official.sqlite')
    publication_scripts()
    rdBase.DisableLog('rdApp.warning')
    split,test=official()
    pp,ex=parents(test)
    banned=deny(test)
    assert all(t['observed']==t['canonical'] for t in test)
    print(now(),'test',len(banned),'excluded train parents',len(ex))
    bad={int(r['graph']) for r in rows(A/'candidate_exceptions.csv')}
    badkeys=defaultdict(set)
    for k in lock['exceptions']:badkeys[int(k.split('/')[0])].add(k)
    plans={}; reject={}; samples={}; counts=Counter()
    for raw in gzip.open(L/'library/molecules.jsonl.gz'):
        doc=json.loads(raw); g=doc['graph_id']
        if g in ex:reject[g]='official_test_parent';continue
        if g in bad:reject[g]='class_roundtrip_exception';continue
        p=plan(doc,badkeys)
        if isinstance(p,str):reject[g]=p;continue
        plans[g]=p
    print(now(),'plans',len(plans),'reject',Counter(reject.values()))
    old=ro(ORIGINAL/'official.sqlite')
    present={p for p, in old.execute('select sha from pockets')}
    old.close()
    extra=sqlite3.connect(T/'additional_pockets.sqlite')
    extra.execute('CREATE TABLE IF NOT EXISTS pockets (sha text primary key,payload blob)')
    present.update(p for p, in extra.execute('select sha from pockets'))
    needed={}
    db=ro(frames)
    ledger=L/'replay_inputs/library_r1/pairs.jsonl.gz'
    assert sha(ledger)==read(L/'manifest.json')['files']['replay_inputs/library_r1/pairs.jsonl.gz']
    rejected=[]
    for idx,(line,ref,frame) in enumerate(zip(gzip.open(ledger),split['train'],db.execute('select * from frames order by id'),strict=True)):
        row=json.loads(line); g=row['graph_id']
        i,digest,psha,mapping,indices,blob,payload,error=frame
        assert idx==i==row['pair_id'] and digest==row['sdf_sha256'] and tuple(ref[:2])==(row['pocket'],row['ligand'])
        assert row['source_smiles'] in pp[g]['source_aliases']
        why=reject.get(g)
        if not why and error:why='invalid_pocket' if 'pocket' in error.lower() else 'mapping_error'
        if not why:
            p=plans[g]
            assert p['canonical'] not in banned and row['source_smiles'] not in banned
            xyz=np.frombuffer(blob,dtype='<f8').reshape(-1,3)
            if not np.isfinite(xyz).all():raise FloatingPointError(f'nonfinite input {i}')
            labels=pose(p,xyz)
            if labels is None:why='ambiguous_sp3_geometry'
        if why:
            rejected.append(dict(id=i,graph=g,reason=why));counts[why]+=1;continue
        if psha not in present:
            if payload is not None:
                extra.execute('insert or ignore into pockets values(?,?)',(psha,payload))
                present.add(psha);needed.pop(psha,None)
            else:needed[psha]=row['pocket']
        y,tips=labels
        samples[i]=dict(id=i,g=g,xyz=xyz.astype(np.float32),psha=psha,target_dec=y,tips=tips)
        if idx%20000==0:print(now(),'cached',idx)
    db.close();extra.commit();extra.close()
    print(now(),len(samples),'valid poses',counts,'additional pockets',len(needed))
    if needed:
        with mp.get_context('fork').Pool(8) as pool:
            extra=sqlite3.connect(T/'additional_pockets.sqlite')
            extra.executemany('insert into pockets values(?,?)',pool.imap(fill,needed.items(),chunksize=8))
            extra.commit();extra.close()
    table(T/'rejected.csv',rejected)
    ids=sorted(set(x['g'] for x in samples.values()))
    val=set(random.Random(SEED).sample(ids,512));train=set(ids)-val
    def canon(gs):return {pp[g]['canonical'] for g in gs}
    intersections={'train_test':len(canon(train)&banned),'val_test':len(canon(val)&banned),'train_val':len(canon(train)&canon(val))}
    assert not any(intersections.values()) and len(canon(val))==512
    assert len(canon(train))==len(train) and len(samples)+len(rejected)==100000
    partitions={'train':[],'val_unseen_parents':[]}
    for i,q in samples.items(): partitions['train' if q['g'] in train else 'val_unseen_parents'].append(i)
    totals={}
    for name,idx in partitions.items():
        ys=np.concatenate([samples[i]['target_dec'] for i in idx])
        totals[name]=dict(pairs=len(idx),parents=len({samples[i]['g'] for i in idx}),labels=np.bincount(ys[ys>=0],minlength=len(LABELS)).tolist(),masked=int((ys<0).sum()))
    table(T/'parents.csv',[dict(graph=g,canonical=pp[g]['canonical'],split='train' if g in train else 'val_unseen_parents') for g in ids])
    table(T/'pairs.csv',[dict(id=i,graph=samples[i]['g'],pocket_sha256=samples[i]['psha'],split=name) for name,idx in partitions.items() for i in idx])
    with (T/'cache.tmp').open('wb') as f:pickle.dump(({g:plans[g] for g in ids},samples,partitions),f,protocol=5)
    (T/'cache.tmp').replace(T/'cache.pkl')
    report=dict(seed=SEED,split_sha256=sha(SPLIT),frames_sha256=sha(frames),data_root=str(DATA),official_train=100000,official_test=100,
        test_canonical_parents=len(banned),excluded_test_graphs=sorted(ex),excluded_pairs=counts,overlap=intersections,
        definition='Release exact canonical isomeric SMILES, including source aliases. All test SDF canonical identities matched frozen manifest.',
        **totals,lock_sha256=gate['lock_sha256'],cache_sha256=sha(T/'cache.pkl'),passed=True,finished=now())
    write(T/'SPLIT_AUDIT.json',report)
    print(report)
if __name__=='__main__':main()
