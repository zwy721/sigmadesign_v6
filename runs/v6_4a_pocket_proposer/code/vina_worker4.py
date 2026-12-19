"""Isolated CPU-only worker in the installed vina_work environment. No imports of model code."""
from pathlib import Path
import json,subprocess as sp,sys,os
import numpy as np
import meeko,vina,rdkit
from rdkit import Chem
from meeko import MoleculePreparation,PDBQTWriterLegacy
from vina import Vina

def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def finite(*arrays):
    if not all(np.isfinite(q).all() for q in arrays):raise FloatingPointError('nonfinite Vina data')
def coords(text):
    d={}
    for ln in text.splitlines():
        if ln.startswith(('ATOM  ','HETATM')):
            x=[float(ln[i:i+8]) for i in (30,38,46)]
            finite(x,float(ln[70:76]))
            d[int(ln[6:11])]=x
    return d
def ligand(folder,engine,job):
    src=folder/(job['tag']+'.sdf')
    m=Chem.MolFromMolFile(str(src),sanitize=True,removeHs=False,strictParsing=True)
    if m is None:return dict(status='SKIPPED',reason='RDKit ligand input rejected in vina_work')
    assert m.GetNumAtoms()==job['heavy'] and all(a.GetAtomicNum()>1 and a.GetAtomMapNum()==0 for a in m.GetAtoms())
    mh=Chem.AddHs(m,addCoords=True)
    finite(mh.GetConformer().GetPositions())
    prep=MoleculePreparation(charge_model='gasteiger',rigid_macrocycles=True)
    setups=prep.prepare(mh)
    assert len(setups)==1
    buf,ok,err=PDBQTWriterLegacy.write_string(setups[0],add_index_map=True,remove_smiles=True,bad_charge_ok=False)
    if not ok:
        if 'nan' in err.lower() or 'infinite' in err.lower():raise FloatingPointError(err)
        return dict(status='SKIPPED',reason='Meeko ligand preparation: '+str(err))
    (folder/(job['tag']+'.pdbqt')).write_text(buf)
    raw=coords(buf);mapping={}
    for line in buf.splitlines():
        if line.startswith('REMARK INDEX MAP'):
            cols=list(map(int,line.split()[3:]))
            assert len(cols)%2==0
            mapping.update(zip(cols[::2],cols[1::2]))
    order=[mapping[i+1] for i in range(m.GetNumAtoms())]
    assert len(set(order))==len(order)
    orig=np.array([raw[k] for k in order])
    assert np.max(np.abs(m.GetConformer().GetPositions()-orig))<.0011
    try:
        engine.set_ligand_from_string(buf)
        before=engine.score()
        finite(before)
        after=engine.optimize(max_steps=200)
        finite(after)
    except RuntimeError as e:
        if not any(w in str(e).lower() for w in ('outside the grid','outside of the grid','outside the box','outside of the box','pdbqt parsing error','atom type is not a valid autodock type')):raise
        return dict(status='SKIPPED',reason=str(e))
    path=folder/(job['tag']+'.opt.pdbqt')
    engine.write_pose(str(path),overwrite=False)
    opt=coords(path.read_text())
    assert all(k in opt for k in order)
    return dict(status='OK',before=before.tolist(),after=after.tolist(),index_to_pdbqt_serial=order,optimized=[opt[k] for k in order])
def run(folder):
    control=json.loads((folder/'score_plan.json').read_text())
    diag=dict(vina=vina.__version__,rdkit=rdkit.__version__,meeko=meeko.__version__,results={})
    path=folder/'result.json'
    command=[sys.executable,'-B',str(Path(sys.executable).parent/'mk_prepare_receptor.py'),'--read_pdb','protein.pdb',
             '-a','--default_altloc','A','--charge_model','gasteiger','-o','receptor','-p']
    with (folder/'mk_receptor.log').open('x') as log:
        status=sp.run(command,cwd=folder,stdout=log,stderr=sp.STDOUT)
    rec=folder/'receptor.pdbqt'
    if status.returncode:
        text=(folder/'mk_receptor.log').read_text()
        if not any(s in text.lower() for s in ('polymercreationerror','failed to match','no residues','bad residues','no valid residues','failed to prepare','no atom','missing atom','template not found','could not be matched')):raise RuntimeError('unknown receptor prep failure '+text[-700:])
        diag.update(status='SKIPPED',reason='Meeko rejected clipped protein residues',code=status.returncode)
    elif not rec.exists() or not coords(rec.read_text()):
        diag.update(status='SKIPPED',reason='No compatible complete residues for PDBQT')
    else:
        diag['receptor_atoms']=len(coords(rec.read_text()))
        v=Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
        v.set_receptor(str(rec))
        v.compute_vina_maps(center=control['center'],box_size=control['size'],spacing=.375)
        diag['status']='OK'
        for task in control['items']:
            diag['results'][task['tag']]=ligand(folder,v,task)
            dump(path,diag)
    dump(path,diag)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
