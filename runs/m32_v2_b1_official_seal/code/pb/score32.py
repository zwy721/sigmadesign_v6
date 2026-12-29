"""CPU-only evaluation after both seals. PB5 chirality uses a conformer-free template."""
from safety import *
import itertools,subprocess as sp,multiprocessing as mp,importlib.metadata as meta
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem
import numpy as np
from functools import lru_cache
from scipy.spatial.distance import cdist
from posebusters.modules.identity import check_identity
BIN=Path.home()/'anaconda3/envs/vina_work/bin'
def sealed():
    check(MODE=='score' and not os.environ['CUDA_VISIBLE_DEVICES'] and not (R/'STOP.json').exists(),'CPU')
    receipt=read(TMP/'released.json')
    check(receipt['released'],'unreleased')
    fixed(R/'GENERATION_LOCK.json',receipt['lock'])
    for k,f in [('cd_sha','CD100'),('pb_sha','PB308')]:fixed(R/f'GENERATION_LOCK_{f}.json',read('GENERATION_LOCK.json')[k])
    lock=read('GENERATION_LOCK_PB308.json')
    fixed(R/'PB_INPUTS.json',lock['inputs'])
    fixed(R/'PB_PROTOCOL.json',lock['protocol'])
    fixed(W/'inputs.json',read('PB_INPUTS.json')['sha256'])
    fixed(W/'predictions.json',lock['sha256'])
    return read(W/'predictions.json'),read(W/'inputs.json')['assets']
def run(args):
 r=sp.run([str(BIN/args[0]),*args[1:]],capture_output=True,text=True,timeout=120)
 if r.returncode:raise RuntimeError((args,r.stderr[-500:],r.stdout[-300:]))
 return r.stdout
def receptor(k):
 d=W/'pdbqt'/k
 d.mkdir(exist_ok=True,parents=True)
 pdb=paths(k)[1]
 fixed(pdb,IDS[k]['source_sha'][1])
 rec=d/'receptor.pdbqt'
 if not rec.exists():
  if k in pins:
   saved=M27/'.work/pdbqt'/k/rec.name
   fixed(saved,pins[k])
   tmp=d/'rec.part.pdbqt'
   tmp.write_bytes(saved.read_bytes())
  else:
   raw=d/'dry.pdb'
   write(raw,''.join(l for l in pdb.open() if l[17:20].strip() not in ['HOH','WAT']))
   tmp=d/'rec.part.pdbqt'
   run(['obabel',raw,'-O',tmp,'-xr','-h'])
  check(tmp.stat().st_size>1000,'PDBQT '+k)
  tmp.replace(rec)
 if k in pins:fixed(rec,pins[k])
 return k,sha(rec)
alternatives={}
def energy(k,s,p):
 result=p/'vinardo.json'
 lig=p/'pred.sdf'
 rec=W/'pdbqt'/k/'receptor.pdbqt'
 fixed(rec,receptors[k])
 if k in alternatives:
  rec=W/'parser'/(k+'_supported.pdbqt')
  fixed(rec,alternatives[k]['after'])
 if result.exists():
  check(read(result)['sha']==sha(lig),'vinardo cache')
  return read(result)['energy']
 q=p/'pred.pdbqt'
 tmp=q.with_suffix(".part.pdbqt")
 run(["obabel",lig,"-O",tmp,"-h"])
 tmp.replace(q)
 xyz=np.array([[float(line[i:i+8]) for i in (30,38,46)] for line in q.read_text().splitlines() if line.startswith(('ATOM','HETATM')) and line.split()[-1] not in ('H','HD','HS')])
 mol=Chem.MolFromMolFile(str(lig),sanitize=False,removeHs=False)
 src=mol.GetConformer().GetPositions()
 assert len(xyz)==len(src) and np.max(abs(xyz[:,None]-src[None,:]).max(2).min(0))<.001,(k,s,len(xyz),len(src))
 out=run(['vina','--receptor',rec,'--ligand',q,'--scoring','vinardo','--cpu','1','--seed','1','--score_only','--autobox'])
 val=float(re.search(r'Estimated Free Energy of Binding\s*:\s*([-+.\d]+)',out).group(1))
 assert np.isfinite(val)
 write(result,dict(energy=val,sha=sha(lig)))
 return val
@lru_cache(3)
def heavy(k):
    prot=Chem.MolFromPDBFile(str(paths(k)[1]),sanitize=False,proximityBonding=False)
    atoms=[a.GetIdx() for a in prot.GetAtoms() if a.GetAtomicNum()>1 and a.GetPDBResidueInfo().GetResidueName().strip() not in ('HOH','WAT')]
    return prot.GetConformer().GetPositions()[atoms]
def redock(pair):
    from posebusters import PoseBusters
    m,k,s=pair
    p=path(m,k,s)
    pred=predictions[m][key(k,s)]
    fixed(p/'pred.sdf',pred['sha'])
    target=p/'pb.json'
    if target.exists():
        x=read(target)
        check(x['pred']==pred['sha'] and x['prior']==pred['prior_sha'],'PB resume')
        return x
    val=energy(k,s,p)
    template=loc('G1',k,s)/'lig.bin'
    fixed(template,assets[key(k,s)]['lig'])
    top=Chem.Mol(template.read_bytes())
    top.RemoveAllConformers()
    mol=Chem.MolFromMolFile(str(p/'pred.sdf'),sanitize=False,removeHs=False)
    near=cdist(mol.GetConformer().GetPositions(),heavy(k)).min(1)
    contact=float(np.mean(np.exp(-((near-3.7)/1.2)**2)-4*np.maximum(0,2.7-near)**2))
    stereo=check_identity(mol,top,'w')['results'].get('stereo_tetrahedral',False)
    ref=PB_ROOT/'.work/inputs'/k/'0'
    fixed(ref/'meta.json',IDS[k]['seed0_meta'])
    fixed(ref/'ref.sdf',read(ref/'meta.json')['reference'])
    pb=PoseBusters(config='redock')
    cols=[]
    for mod in pb.config['modules']:
        if mod['function']=='energy_ratio':mod['parameters']['num_threads']=1
        cols.extend(mod['rename_outputs'][t].lower().replace(' ','_') for t in mod.get('chosen_binary_test_output',[]))
    pb._initialize_modules()
    df=pb.bust(p/'pred.sdf',ref/'ref.sdf',paths(k)[1],full_report=True)
    assert len(df)==1 and list(df.columns[:len(cols)])==cols and cols[-1]=='rmsd_≤_2å'
    row=df.iloc[0]
    checks={c:None if row[c]!=row[c] else bool(row[c]) for c in cols}
    rms=float(row.rmsd)
    assert np.isfinite(rms) and checks[cols[-1]]==(rms<=2)
    pb5=(int(stereo)+sum(int(bool(checks[t])) for t in ('bond_lengths','bond_angles','internal_steric_clash','minimum_distance_to_protein')))/5.
    check(len(checks)==28,'redock 27 plus RMSD')
    x=dict(id=k,seed=s,model=m,pred=pred['sha'],valid=int(all(checks[c] for c in cols[:-1])),rmsd=rms,
           vinardo=val,pb5=pb5,rank=-val*pb5**4,prior=pred['prior_sha'],checks=checks,fragments=pred['fragments'],
           topology_stereo_pass=int(stereo),contact=contact,hit=int(rms<2))
    x['joint']=int(x['valid'] and rms<2)
    write(target,x)
    return x
def execute(j):
    try:return redock(j)
    except Exception:
        write(W/'errors'/('_'.join(map(str,j))+'.json'),dict(job=j,error=traceback.format_exc()))
        return None
if __name__=='__main__':
    predictions,assets=sealed()
    check(meta.version('posebusters')=='0.6.5','PB version')
    check(len(list((BIN.parent/'conda-meta').glob('vina-1.2.6-*.json')))==1,'Vina package')
    for f,h in PLAN['binaries'].items():fixed(BIN/f,h)
    fixed(M28/'task1a/PROTOCOL.json',PLAN['reference_protocol'])
    fixed(M28/'.work/A_assets.json',read(M28/'task1a/PROTOCOL.json')['sha'])
    pins=read(M28/'.work/A_assets.json')
    (W/'errors').mkdir(exist_ok=True)
    with ProcessPoolExecutor(15,mp_context=mp.get_context('fork')) as pool:
        receptors=dict(pool.map(receptor,IDS))
    pin(W/'receptors.json',receptors)
    if (R/'PB_VINARDO_COMPAT.json').is_file():
        alternatives=read('PB_VINARDO_COMPAT.json')['affected']
        for k,d in alternatives.items():check(d['before']==receptors[k],'source hash')
    rows=[]
    with ProcessPoolExecutor(24,mp_context=mp.get_context('fork')) as pool:
        for i,x in enumerate(pool.map(execute,itertools.product(['B1','orig'],IDS,range(20))),1):
            if x:rows.append(x)
            if i%200==0:print('redock',i,len(rows),flush=True)
    check(len(rows)==12280,'incomplete redock')
    write(W/'redock.json',rows)
    status('REDOCK_COMPLETE',count=len(rows))
