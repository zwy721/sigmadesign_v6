"""CPU-only scores on the immutable selected EMA, with no feedback to the sampler."""
from post import *
import inspect,multiprocessing as mp
from rdkit import Chem
import numpy as np
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
locked()
import scoring as sc
import energy,bench
from posebusters.modules.identity import check_identity
sc.pinned()
check(sc.checks==read(M28/'task1b/SCORING_PROTOCOL.json')['tests'],'22 checks')
for f,h in read(M28/'task1a/PROTOCOL.json')['binaries'].items():fixed(energy.BIN/f,h)
bench.W=TMP/'G2'
# The only changes to the m27 model-specific energy helper are the file paths.
code=inspect.getsource(energy.score).replace("W/'G1'","W/'G2'").replace('MODELS[0]','mode')
exec(compile(code,'energy.score','exec'),vars(energy))

def redock(job):
    k,s,label=job
    energy.score(job)
    r=bench.pb(k,s,label,40)
    p=bench.path(k,s,label,40)
    e=read(TMP/'pdbqt'/k/(label+str(s)+'.json'))
    check(e['sha']==r['sha']==sha(p/'pred.sdf'),'Vinardo hash')
    top=Chem.Mol((TMP/'G2/inputs'/k/str(s)/'lig.bin').read_bytes())
    top.RemoveAllConformers()
    pred=Chem.MolFromMolFile(str(p/'pred.sdf'),sanitize=False,removeHs=False)
    stereo=check_identity(pred,top,'w')['results'].get('stereo_tetrahedral',False)
    checks=r['checks']
    pb5=(int(stereo)+sum(int(bool(checks[t])) for t in ('bond_lengths','bond_angles','internal_steric_clash','minimum_distance_to_protein')))/5.
    return dict(id=k,seed=s,model=label,pred=r['sha'],valid=int(r['valid']),rmsd=r['rmsd'],joint=int(r['combined']),vinardo=e['energy'],pb5=pb5,
        rank=-e['energy']*pb5**4,prior=r['prior_sha'])

def rec(x):
    d=TMP/'growing/crystal'/str(x['i'])
    h=x['pocket']
    out=TMP/'receptors'/h
    out.mkdir(parents=True,exist_ok=True)
    fixed(d/'protein.pdb',h)
    shutil.copyfile(d/'protein.pdb',out/'protein.pdb')
    coords=np.array([[float(l[i:i+8]) for i in (30,38,46)] for l in (out/'protein.pdb').read_text().splitlines() if l.startswith('ATOM')])
    if not (out/'receptor.pdbqt').exists():
        with (out/'prep.log').open('w') as log:
            subprocess.run([str(sc.VINA/'python'),'-B',str(R/'code/vworker.py'),'receptor'],cwd=out,
                env=dict(os.environ,PYTHONPATH=''),stdout=log,stderr=subprocess.STDOUT,check=True)
    sc.boxes[h]=dict(protein=h,pdbqt=sha(out/'receptor.pdbqt'),center=((coords.max(0)+coords.min(0))*.5).tolist(),
        size=np.maximum(24.,np.ptp(coords,axis=0)+12).tolist())

def rows():
    for group in ['CD','crystal']:
        for i in range(30):
            x=read(TMP/'growing'/group/str(i)/'summary.json')
            if x['eligible']:
                if group=='crystal':rec(x)
                yield x['pocket'],x['ref']
    for panel in ['D1','D2']:
        for slot in sorted(i for name,i in inputs if name==panel):
            for arm in ['0']+(['soft'] if panel=='D2' else []):
                x=read(TMP/'gen'/panel/str(slot)/arm/'summary.json')
                ref=x['row']['files'].get('full')
                if ref:yield x['row']['pocket'] if 'pocket' in x['row'] else inputs[panel,slot],ref
                else:check(not x['row']['output']['success'],'missing successful molecule')

if __name__=='__main__':
    inputs={(r['panel'],r['slot']):r['pocket'] for panel in sc.load_panels() for r in panel}
    jobs={sc.energy_path(h,f):(h,f,sc.energy_path(h,f)) for h,f in rows()}
    write(TMP/'score_boxes.json',sc.boxes)
    with ProcessPoolExecutor(16,mp_context=mp.get_context("fork")) as workers:
        pre={workers.submit(sc.prepare,j):p for p,j in jobs.items()}
        jt=[(k,s,label) for k in read(M28/'task1a/PROTOCOL.json')['ids'] for label in ('B1','U1_protein') for s in range(20)]
        red=[workers.submit(redock,j) for j in jt]
        with ThreadPoolExecutor(28) as vina:
            tasks=[]
            for f in futures.as_completed(pre):
                f.result()
                tasks.append(vina.submit(sc.one,pre[f]))
            results=[f.result() for f in red]
            write(TMP/'redock.json',results)
            for f in futures.as_completed(tasks):f.result()
    print('SCORED',len(jobs),len(results))
