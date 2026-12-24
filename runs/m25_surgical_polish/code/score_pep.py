"""Frozen-box Vina driver. Receptors and ligands are prepared from world coordinates."""
import safety as s
from safety import *
import numpy as np,subprocess,runpy
VINA=Path(os.environ['PY']).parent.parent.parent/'vina_work/bin'
E=Path(os.environ['E'])
def plan(folder,prot,mols,center,size=None):
    from rdkit import Chem
    folder.mkdir(exist_ok=True,parents=True)
    if prot.suffix=='.pdbqt':shutil.copyfile(prot,folder/'receptor.pdbqt')
    else:shutil.copyfile(prot,folder/'protein.pdb')
    items=[]
    for tag,m in mols.items():
        Chem.SanitizeMol(m)
        p=folder/(tag+'.sdf')
        text=Chem.MolToMolBlock(m)+'$$$$\n'
        if p.exists():check(p.read_text()==text,'changed raw coordinates')
        else:write(p,text)
        items.append(dict(tag=tag,heavy=m.GetNumAtoms()))
    pin(folder/'score_plan.json',dict(center=list(map(float,center)),size=list(map(float,size or [42]*3)),items=items))

def dispatch(folder):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(R/'code')}
    for attempt in range(3):
        with (folder/'vina.log').open('a') as log:
            try:
                run=subprocess.run([str(VINA/'python'),'-B',__file__,str(folder)],env=env,timeout=600,stdout=log,stderr=subprocess.STDOUT)
                if not run.returncode:return read(folder/'result.json')
                if (folder/'NONFINITE').exists():raise FloatingPointError('nonfinite Vina data')
            except subprocess.TimeoutExpired:pass
        if attempt<2:write(folder/f'retry_{attempt}.json',dict(failed_attempt=attempt+1))
    raise RuntimeError('CPU scorer '+str(folder)+' '+(folder/'vina.log').read_text()[-900:])

def run(f):
    import meeko,vina
    check((vina.__version__,meeko.__version__)==('1.2.5','0.7.1'),'Vina and Meeko')
    worker=runpy.run_path(str(E/'code/vina_worker4.py'))
    control=read(f/'score_plan.json')
    receptor=f/'receptor.pdbqt'
    if not receptor.exists():
        with (f/'mk_receptor.log').open('a') as log:
            subprocess.run([sys.executable,'-B',__file__,'receptor'],cwd=f,stdout=log,stderr=subprocess.STDOUT,check=True)
    check(len(worker['coords'](receptor.read_text()))>0,'invalid receptor')
    v=vina.Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
    v.set_receptor(str(receptor))
    v.compute_vina_maps(center=control['center'],box_size=control['size'],spacing=.375)
    path=f/'result.json'
    doc=read(path) if path.exists() else dict(vina=vina.__version__,meeko=meeko.__version__,seed=642014,spacing=.375,
              min_steps=200,receptor=hashlib.sha256(receptor.read_bytes()).hexdigest(),results={})
    for j in control['items']:
        t=j['tag']
        if t in doc['results']:continue
        old=f/(t+'.opt.pdbqt')
        if old.exists():old.rename(f/(t+f'.pre_retry_{time.time_ns()}.pdbqt'))
        q=worker['ligand'](f,v,j)
        doc['results'][t]=q
        write(path,doc)
if __name__=='__main__':
    if sys.argv[1]=='receptor':
        sys.argv=[str(VINA/'mk_prepare_receptor.py'),'--read_pdb','protein.pdb','-a',
             '--default_altloc','A','--charge_model','gasteiger','-o','receptor','-p']
        if Path.cwd()==W/'vina_pep'/'1tj9':
            # Both SG atoms are present (2.041 Å), even though the pocket
            # crop omits the sequence neighbours on both sides of Cys91.
            sys.argv+=['--set_template','A:61,91=CYX']
        runpy.run_path(sys.argv[0],run_name='__main__')
    else:
        try:run(Path(sys.argv[1]))
        except FloatingPointError:
            write(Path(sys.argv[1])/'NONFINITE','latch')
            raise
