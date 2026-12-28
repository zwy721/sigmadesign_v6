"""Score only the locked 30 x 20 candidates. References enter PB evaluation only."""
from dock31 import *
import subprocess as sp,multiprocessing as mp,importlib.metadata as meta
from concurrent.futures import ProcessPoolExecutor
from posebusters.modules.identity import check_identity
BIN=Path.home()/'anaconda3/envs/vina_work/bin'
DATA=Path('/data2/zhouwanyao/geom_crossdocked_20261022/raw/posebusters_8278563/posebusters_benchmark_set')
def protein(k):
    check(k in PB_IDS,'PB30 only')
    file=DATA/k/(k+'_protein.pdb')
    PB_FILES.add(str(file))
    fixed(file,pins[k+'/0'][4])
    return file
def run(args):
 r=sp.run([str(BIN/args[0]),*args[1:]],capture_output=True,text=True,timeout=120)
 if r.returncode:raise RuntimeError((args,r.stderr[-500:],r.stdout[-300:]))
 return r.stdout
def energy(k,s):
 d=TMP/'pdbqt'/k
 d.mkdir(exist_ok=True,parents=True)
 p=path(k,s)
 result=p/'vinardo.json'
 lig=p/'pred.sdf'
 if result.exists():
  check(read(result)['sha']==sha(lig),'vinardo cache')
  return read(result)['energy']
 rec=M29/'.work/pdbqt'/k/'receptor.pdbqt'
 fixed(rec,pins[k])
 q=d/(str(s)+'.pdbqt')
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

def redock(pair):
    from posebusters import PoseBusters
    k,s=pair
    p=path(k,s)
    pred=read(p/'pred.json')
    fixed(p/'pred.sdf',pred['sha'])
    check(pred['lock']==sha(R/'DECISION_LOCK.json') and pred['prior_sha']==prior[k,s],'prediction binding')
    target=p/'pb.json'
    if target.exists():
        x=read(target)
        check(x['pred']==pred['sha'] and x['prior']==prior[k,s],'PB resume')
        return x
    val=energy(k,s)
    loc=inputs(k,s)
    fixed(loc/'lig.bin',pins[f'{k}/{s}'][2])
    top=Chem.Mol((loc/'lig.bin').read_bytes())
    top.RemoveAllConformers()
    mol=Chem.MolFromMolFile(str(p/'pred.sdf'),sanitize=False,removeHs=False)
    stereo=check_identity(mol,top,'w')['results'].get('stereo_tetrahedral',False)
    check(read(loc/'meta.json')['input_sha']==pins[f'{k}/{s}'][3:],'reference identity')
    fixed(loc/'ref.sdf',read(loc/'meta.json')['reference'])
    pb=PoseBusters(config='redock')
    cols=[]
    for mod in pb.config['modules']:
        if mod['function']=='energy_ratio':mod['parameters']['num_threads']=1
        cols.extend(mod['rename_outputs'][t].lower().replace(' ','_') for t in mod.get('chosen_binary_test_output',[]))
    pb._initialize_modules()
    df=pb.bust(p/'pred.sdf',loc/'ref.sdf',protein(k),full_report=True)
    assert len(df)==1 and list(df.columns[:len(cols)])==cols and cols[-1]=='rmsd_≤_2å'
    row=df.iloc[0]
    checks={c:None if row[c]!=row[c] else bool(row[c]) for c in cols}
    rms=float(row.rmsd)
    assert np.isfinite(rms) and checks[cols[-1]]==(rms<=2)
    pb5=(int(stereo)+sum(int(bool(checks[t])) for t in ('bond_lengths','bond_angles','internal_steric_clash','minimum_distance_to_protein')))/5.
    x=dict(id=k,seed=s,model='B2b',pred=pred['sha'],valid=int(all(checks[c] for c in cols[:-1])),rmsd=rms,
           vinardo=val,pb5=pb5,rank=-val*pb5**4,prior=prior[k,s],checks=checks,fragments=pred['fragments'])
    x['joint']=int(x['valid'] and rms<2)
    write(target,x)
    return x
if __name__=='__main__':
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and meta.version('posebusters')=='0.6.5','CPU PB')
    ids,pins,prior=panel()
    check(len(list((BIN.parent/'conda-meta').glob('vina-1.2.6-*.json')))==1,'Vinardo package')
    for f,h in read(M28/'task1a/PROTOCOL.json')['binaries'].items():fixed(BIN/f,h)
    with ProcessPoolExecutor(16,mp_context=mp.get_context('fork')) as pool:
        rows=list(pool.map(redock,itertools.product(ids,range(20))))
    check(len(rows)==600,'PB sample count')
    write(TMP/'redock.json',rows)
    status('SCORED_PB30',n=len(rows))
