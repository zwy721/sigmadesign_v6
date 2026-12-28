from inventory import *
import io,random,pickle,zlib,multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree
import torch
from sigmadock.chem.fragmentation import fragment_molecule
from sigmadock.chem.processing import get_global_protein_graph
from sigmadock.oracle import HPARAMS
from sigmadesign5.pocket_repair import _STANDARD
from dataset import pose_graph

def domains(rows):
    return dict(pdb4={r[k] for r in rows for k in ('pdb','lig_pdb') if k in r},
                pocket={r['pocket'] for r in rows if 'pocket' in r},inchi14={r['inchi14'] for r in rows})
def matches(r,keys):
    return r['pdb'] in keys['pdb4'] or r.get('lig_pdb') in keys['pdb4'] or r.get('pocket') in keys['pocket'] or r.get('inchi14') in keys['inchi14']
def overlap(a,b):
    return {k:len(a[k]&b[k]) for k in a}
def union(*args):
    return {k:set.union(*(d[k] for d in args)) for k in args[0]}

def crop(path,m):
    records=[]
    for l in path.read_text(errors='replace').splitlines():
        if l.startswith('ENDMDL'):break
        if l.startswith('ATOM  ') and l[17:20] in _STANDARD and l[16] in ' A' and l[76:78].strip() not in ('H','D'):
            records.append(l)
    xyz=np.array([[float(l[i:i+8]) for i in (30,38,46)] for l in records])
    ds=cKDTree(m.GetConformer().GetPositions()).query(xyz)[0]
    keep={l[21:27] for l,d in zip(records,ds) if d<=10}
    pdb='\n'.join([l for l in records if l[21:27] in keep]+['END',''])
    prot=Chem.MolFromPDBBlock(pdb,removeHs=True)
    if not prot or prot.GetNumAtoms()<3:raise ValueError('invalid_pocket')
    prot=Chem.RemoveAllHs(prot)
    g=get_global_protein_graph(prot,path,distance_cutoff=HPARAMS.get_edge_spec('protein_v2v').r_max)
    if not g['pos'].isfinite().all() or not (g['x'][g['node_entity']==5,0]==6).all():raise ValueError('bad_graph')
    return g,pdb

def seed_for(r):
    s=int(r['mol_sha'][:8],16)
    random.seed(s);np.random.seed(s)

def process(job):
    r,base=job
    try:
        g=pdb=None
        if base:
            root=TMP/'archive'/base
            h=r['pdb']
            def checked(s):
                p=root/(h+s)
                fixed(p,files[base][p.name])
                return p
            p=checked('_ligand.sdf')
            m=Chem.SDMolSupplier(str(p))[0]
            if not m:
                p=checked('_ligand.mol2')
                m=Chem.MolFromMol2File(str(p))
            if not m:return 'invalid_ligand'
            r['format']=p.suffix
            r['source_sha']=sha(p)
        else:
            row=pairs[r['id']]
            p=Path(os.environ['CD_RAW'])/row['ligand']
            check(p.parent.parent==Path(os.environ['CD_RAW']) and p.suffix=='.sdf' and not p.is_symlink()
                  and p.name[:4].lower()==r['pdb'] and p.resolve()==p,'raw path')
            CD_ALLOW.add(str(p))
            try:
                fixed(p,row['sdf_sha256'])
                m=Chem.SDMolSupplier(str(p))[0]
            finally:CD_ALLOW.remove(str(p))
            r['source_sha']=row['sdf_sha256']
        if not m or len(Chem.GetMolFrags(m))!=1 or not m.GetConformer().Is3D():return 'invalid_complex'
        m=Chem.RemoveAllHs(m)
        ik=Chem.MolToInchiKey(m)[:14]
        if len(ik)!=14:return 'inchi_unavailable'
        if not base and ik!=r['inchi14']:return 'cd_key_mismatch'
        r['inchi14']=ik
        if matches(r,denied):return 'excluded_identity'
        if not np.isfinite(m.GetConformer().GetPositions()).all() or any(a.GetAtomicNum()<=1 for a in m.GetAtoms()):return 'invalid_atoms'
        blob=m.ToBinary()
        r['mol_sha']=hashlib.sha256(blob).hexdigest()
        m=Chem.Mol(blob)
        seed_for(r)
        r['k']=len(Chem.GetMolFrags(fragment_molecule(m,selection='canonical',ignore_conjugated=False)))
        r['nheavy']=m.GetNumAtoms()
        if base:
            g,pdb=crop(checked('_protein.pdb'),m)
            r['pocket']=hashlib.sha256(pdb.encode()).hexdigest()
            if matches(r,denied):return 'pocket'
            seed_for(r)
            ex=pose_graph(m,g,h,False)
            check(ex.nfrag==r['k'],'k drift')
            r['P']=ex.P
        payload=zlib.compress(pickle.dumps((blob,g,pdb),protocol=5),1)
        dest=TMP/'full'/(r['source']+'_'+r['id'])
        dest.write_bytes(payload)
        r.update(cache=dest.name,sha=hashlib.sha256(payload).hexdigest())
        return r
    except (Stop,AssertionError):raise
    except Exception as e:return type(e).__name__+':'+str(e).split('\n')[0][:70]

def buckets(rows):
    return {a:sum(l<=r['k']<=u for r in rows) for a,l,u in [('1-3',1,3),('4-6',4,6),('7-10',7,10),('11+',11,99999)]}
def select(rows,n,avoid,condition):
    out=[]
    for r in sorted(rows,key=lambda r:digest([642011,r['cache']])):
        if condition(r) and not matches(r,avoid):
            out.append(r)
            avoid=union(avoid,domains([r]))
            if len(out)==n:return out
    raise Stop('insufficient holdout '+str(len(out)))
def build(replay=False):
    global files,pairs,denied
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU')
    torch.set_num_threads(1)
    files={}
    for path in archives:
        v=read(TMP/'archive'/path.stem/'done')
        check(digest(v['files'])==read('ARCHIVES.json')[path.name]['manifest'],'archive manifest')
        files[path.stem]=v['files']
    sets=read(TMP/'roster.json')
    pairs=read(TMP/'sources.json')
    fixed(ledger,read('INPUT_LOCK.json')[str(ledger)])
    with gzip.open(ledger) as f:check(pairs=={str(x['pair_id']):x for x in map(json.loads,f)},'CD ledger mismatch')
    pb=read(TMP/'pb.json')
    fixed(TMP/'pb.json',read('DATA_INVENTORY.json')['PB428']['blacklist_sha256'])
    off=set(read(A/'tmp/deny.json')['inchi14'])
    check(len(off)==96,'deny list')
    with gzip.open(A/'train.csv.gz','rt') as f:certified=list(csv.DictReader(f))
    cert=domains(certified)
    check(len(cert['pdb4'])==12488 and not off&cert['inchi14'],'certificate')
    t,v,s=sets['train'],sets['val_select'],sets['test_dev']
    check({(r['id'],r['pocket'],r['pdb'],r['inchi14']) for r in t} <=
          {(r['id'],r['pocket'],r['pdb'],r['inchi14']) for r in certified},'CD certificate')
    d2={r['pocket'] for r in read(M28/'task1b/DEV_K7_10_PANEL.json')['slots']}
    check(len(d2)==30 and d2<=domains(v)['pocket'] and
          {r['pocket'] for r in read(M28/'task1b/DEV90_STANDARD.json')}==domains(s)['pocket'],'panel mismatch')
    blind=s+[r for r in v if r['pocket'] in d2]
    denied=domains(pb+v+s)
    denied['inchi14'] |= off
    u1=domains(t+v+s)
    bare=[r for r in t if not matches(r,denied) and r['lig_pdb'] in cert['pdb4']]
    domains_blind=domains(blind+pb)
    v1=[r for r in v if not matches(r,domains_blind)]
    pdbs=[(dict(source='PDBBind',id=n[:4],pdb=n[:4]),base) for base,items in files.items() for n in items
          if n.endswith('_protein.pdb') and n[:4] in cert['pdb4'] and n[:4] not in denied['pdb4']]
    jobs=pdbs+[(dict(r,source='CD'),None) for r in bare]
    status('filtered',PDBBind=len(pdbs),CD=len(bare),V1=len(v1))
    (TMP/'full').mkdir(exist_ok=True)
    if replay:
        proof=read('CANONICAL.json')
        fixed(TMP/'candidates.json',proof['source'])
        fixed(TMP/'canonical.json',proof['canonical'])
        results=read(TMP/'canonical.json')
        check(all(dict(b,k=a['k'])==dict(a,cut_order=b['cut_order']) for a,b in
                  zip(read(TMP/'candidates.json'),results,strict=True)),'canonical replay identity')
        bad=Counter(dict(read(TMP/'precanonical_audit.json')['rejections']))
    else:
        results=[];bad=Counter()
        with mp.get_context('fork').Pool(22) as pool:
            for j,x in enumerate(pool.imap_unordered(process,jobs,chunksize=8)):
                if isinstance(x,str):bad[x]+=1
                else:results.append(x)
                if j%4000==0:print(j,len(results),bad.most_common(4),flush=True)
        results.sort(key=lambda r:r['cache'])
        write(TMP/'candidates.json',results)
        status('candidates',counts=buckets(results),rejected=bad.most_common(8))
    cryst=[r for r in results if r['source']=='PDBBind']
    growth=select(cryst,30,u1,lambda r:4<=r['k']<=10)
    mid=select(cryst,16,union(u1,domains(growth)),lambda r:4<=r['k']<=6)
    high=select(cryst,16,union(u1,domains(growth+mid)),lambda r:7<=r['k']<=10)
    reserved=domains(mid+high+growth)
    full=[r for r in results if not matches(r,reserved)]
    bare=[r for r in bare if not matches(r,reserved)]
    train=full+bare
    groups=dict(train=train,V1=v1,VAL_FULL_K7=mid+high,crystal30=growth,PB428=pb,CD_dev=blind)
    keys={k:domains(rows) for k,rows in groups.items()}
    crosses={a+'__'+b:overlap(keys[a],keys[b]) for a,b in itertools.combinations(groups,2)}
    for name in ['train','VAL_FULL_K7','crystal30']:
        d=keys[name]
        check(d['pdb4']<=cert['pdb4'] and not d['inchi14']&off,'Official denied')
        check(all(r['pocket'] in cert['pocket'] or r.get('source')=='PDBBind' for r in groups[name]),'pocket certificate')
    write(TMP/'rows.json',dict(train=bare,val_select=v1,test_dev=s,full=full,val_full=mid+high,growth=growth))
    write(TMP/'geom.json',[])
    counts={src:buckets([r for r in full if r['source']==src]) for src in ('CD','PDBBind')}
    audit=dict(passed=False,overlap=crosses,full_pool=counts,full_n=len(full),bare_n=len(bare),v1_available=len(v1),
        exclusion_digest=read(H/'SPLIT_AUDIT.json')['exclusion_digest'],Official100_hook=boundary_tests(),official_access=False,
        official_proof='Sealed train PDB4 subset (both IDs), inherited CD pocket SHA subset, new crystal pockets on certified receptors only. 96 connectivity deny list. No direct Official files.',
        original_U1_overlap={k:overlap(domains(t),domains(rows)) for k,rows in [('PB428',pb),('val_select',v),('test_dev',s)]},
        geom_digest=digest([]),rows_sha=sha(TMP/'rows.json'),rejections=bad.most_common(20),candidate_counts=buckets(results),
        PDBBind_uncertified_or_heldout=sum(n.endswith('_protein.pdb') for a in files.values() for n in a)-len(pdbs),
        validation=buckets(mid+high),crystal_n=len(growth),holdouts_vs_U1=overlap(reserved,u1))
    write('SPLIT_AUDIT.json',audit)
    check(all(not any(row.values()) for row in crosses.values()) and not any(overlap(reserved,u1).values()),'leakage')
    check(len(v1)>=128 and all(sum(c.values())>0 for c in counts.values()) and len(bare)>0,'empty')
    write('SPLIT_AUDIT.json',dict(audit,passed=True,canonical_replay=replay))
    status('SPLIT_PASS',counts=counts)
if __name__=='__main__':build(sys.argv[1:]==['replay'])
