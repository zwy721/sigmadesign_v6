"""Stage 0. Reuse train-only IDs and the pre-existing exclusion certificate."""
from safety import *
import tarfile,re,concurrent.futures as futures
from collections import Counter
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
ledger=LIB/'replay_inputs/library_r1/pairs.jsonl.gz'
archives=sorted((DATA/'pdbbind').glob('PDBbind_v2020_*.tar.gz'))
idx=RAW/'manifests/pdbbind_v2020_ligand_inventory.jsonl'
dec=V6/'runs/v6_1_decoration'
def cache_archive(path):
    out=TMP/'archive'/path.stem
    out.mkdir(parents=True,exist_ok=True)
    h=sha(path)
    if (out/'done').exists():
        v=read(out/'done')
        check(v['sha']==h,'archive drift')
        return v
    files={}
    with tarfile.open(path,'r|gz',bufsize=1048576) as tar:
        for it in tar:
            name=Path(it.name).name
            if it.isfile() and re.fullmatch('[a-z0-9]{4}_(protein.pdb|ligand.sdf|ligand.mol2)',name):
                check(name not in files,'archive duplicate')
                blob=tar.extractfile(it).read()
                target=out/name
                target.write_bytes(blob)
                files[name]=hashlib.sha256(blob).hexdigest()
    v=dict(sha=h,files=files)
    write(out/'done',v)
    return v

def inventory():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'cpu')
    pins={U1:'e96faa8f7d40b94584d65eec23cfaf49902949590874c5ad6eaefab41cafb805',
        H/'SPLIT_AUDIT.json':SPLIT,V6/'runs/m2_smonly_ctrl/SPLIT_AUDIT.json':SPLIT,
        V6/'runs/m2_smonly_ctrl/CONFIG.json':'0fe581cab3a22155a4d81859bc7727777788ec58ad637263a2170ac7940cd1d5',
        A/'POCKET_SPLIT_AUDIT.json':'993dfad2dceedd32d0f96903b5f4ec91a8937ede66c3c5ca468ac286915107ea',
        A/'tmp/deny.json':'f961986a2f85b70fa7a5d0bb9d3583bbe786ee56311832908fcab7620d5d21b5',
        M28/'task1b/ASSETS.json':'fd7844cb240578435e8d096767999bfb91aded1bee06dd28db20005cffeb73e7',
        ledger:'a18842a278f546367c4b63ba2e7866add35ffa641070b012f393b0eaa3a885e0',
        idx:'ddf1cef9c2099382599a36bef8a93f8c664bd4cc9b1e07b8a5cae6dc948e165c',
        GEOM/'cd_linker_bare.sqlite':'39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df',
        GEOM/'cd_deco_clean.sqlite':'7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a',
        GEOM/'bodies_bare_geom_union.pt':'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05',
        CACHE72/'pools.pt':'96e84afb9f7132dcdbf2950a48006bce7007d2ff2fd66bfbcfa453b2f47d07ed',
        A/'core_static.npz':'a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499'}
    for p,h in pins.items(): fixed(p,h)
    a=read(A/'POCKET_SPLIT_AUDIT.json')
    check(read(V6/'runs/m2_smonly_ctrl/CONFIG.json')['split']==SPLIT,'split')
    for k in ['train','val_select','test_dev']:
        p=A/(k+'.csv.gz')
        pins[p]=a['digests'][p.name]
        fixed(p,pins[p])
        check(all(a['official_overlap'][k][f]==0 for f in ('pdb','inchi14','pocket')),'seal')
    for p,h in zip(('DEV90_STANDARD.json','DEV_K7_10_PANEL.json'),read(M28/'task1b/ASSETS.json')['panels'],strict=True):
        pins[M28/'task1b'/p]=h
        fixed(M28/'task1b'/p,h)
    check(a['exclusion_digest']==read(H/'SPLIT_AUDIT.json')['exclusion_digest']==read(M28/'task1b/ASSETS.json')['seal'],'seal digest')
    for p in [TRAIN_DB,dec/'additional_pockets.sqlite',CACHE71/'sets.json']:
        pins[p]=sha(p)
    write('INPUT_LOCK.json',{str(p):h for p,h in pins.items()})
    assets()
    pb=[]
    for d in sorted(PB.iterdir()):
        if not d.is_dir():continue
        for end in ['_ligand.sdf','_ligands.sdf']:
            p=d/(d.name+end)
            for m in Chem.SDMolSupplier(str(p)):
                check(m and Chem.MolToInchiKey(m),'PB identity')
                pb.append(dict(id=d.name,pdb=d.name[:4].lower(),inchi14=Chem.MolToInchiKey(m)[:14],
                    smiles=Chem.MolToSmiles(m),sha=sha(p)))
    check(len({x['pdb'] for x in pb})==428,'PB count')
    write(TMP/'pb.json',pb)
    sets=original_roster()
    with db(GEOM/'cd_deco_clean.sqlite') as conn:
        for r in sets['test_dev']:
            uid=conn.execute('select uid from examples where split=? and id=?',(r['original'],r['id'])).fetchone()
            if uid:r['uid']=uid[0]
    for k,v in sets.items():
        check(digest(v)==read(H/'SPLIT_AUDIT.json')['digests'][k],'roster')
    with gzip.open(ledger) as f: pairs={str(x['pair_id']):x for x in map(json.loads,f)}
    check(len(pairs)==100000,'train-only ledger')
    for rows in sets.values():
        for x in rows:
            name=Path(pairs[x['id']]['ligand']).stem.split('_')
            check(name[0].lower()==x['pdb'] and name[2]=='rec','pdb linkage')
            x['lig_pdb']=name[3].lower()
            x['method']=name[-2]
    write(TMP/'roster.json',sets)
    write(TMP/'sources.json',pairs)
    scan=[str(p) for root in [DATA,Path(os.environ['SIGMADESIGN_ROOT']),RAW/'raw',DATA/'pdbbind',GEOM]
          for p in sorted(root.iterdir()) if any(x in p.name.lower() for x in ['pdbbind','crossdock','posebuster','sqlite','casf'])]
    pin('DATA_INVENTORY.json',dict(sources=scan,train_pairs=len(pairs),PDBBind_records=sum(1 for _ in idx.open()),
        PB428=dict(pdb=428,keys=len({x['inchi14'] for x in pb}),blacklist_sha256=sha(TMP/'pb.json')),
        hook_tests=boundary_tests(),Official100_read=False,development_pose_sources=dict(Counter(r['method'] for r in sets['test_dev'])),
        PDBBind_policy='Only PDB4s certified by the sealed receptor audit. Exclude deny.json connectivity. Archive protein and full ligand, no pre-cropped pocket.',
        input_lock_sha=sha(R/'INPUT_LOCK.json')))
    status('inventory',**read('DATA_INVENTORY.json'))
if __name__=='__main__':
    with futures.ProcessPoolExecutor(2) as pool:
        jobs=[pool.submit(cache_archive,p) for p in archives]
        inventory()
        pin('ARCHIVES.json',{p.name:dict(sha=j.result()['sha'],files=len(j.result()['files']),manifest=digest(j.result()['files'])) for p,j in zip(archives,jobs)})
        status('archives_ready')
