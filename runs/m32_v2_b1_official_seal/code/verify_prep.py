"""Isolate Meeko refusal. Never replace charges, coordinates or the ligand."""
from safety import *
from vina_cpu import file_sha,verify
from rdkit import Chem
import meeko
import numpy as np
from meeko import MoleculePreparation,PDBQTWriterLegacy
def reproduce():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='' and meeko.__version__=='0.7.1','CPU')
    receipt=read(TMP/'released.json')
    check(receipt['released'],'unreleased')
    verify(R/'GENERATION_LOCK.json',receipt['lock'])
    plan=read(TMP/'scoring/plan.json')
    check(plan['seal']==receipt['lock'],'score seal')
    stop=read('STOP.json')
    tag='U00094'
    key,j=next((k,v) for k,v in plan['jobs'].items() if v['tag']==tag)
    d=TMP/'scoring/P007'
    p=d/(tag+'.sdf')
    verify(p,j['sha'])
    m=Chem.MolFromMolFile(str(p),sanitize=True,removeHs=False,strictParsing=True)
    check(j['id']==7 and m.GetNumAtoms()==j['heavy'] and not (d/(tag+'.pdbqt')).exists(),'input')
    mh=Chem.AddHs(m,addCoords=True)
    check(np.isfinite(mh.GetConformer().GetPositions()).all(),'xyz')
    setups=MoleculePreparation(charge_model='gasteiger',rigid_macrocycles=True).prepare(mh)
    buf,ok,err=PDBQTWriterLegacy.write_string(setups[0],add_index_map=True,remove_smiles=True,bad_charge_ok=False)
    check(not ok and 'non finite charge' in err and err.strip()==stop['reason'].strip(),'reproduction')
    rec=dict(tag=tag,reason='Meeko Gasteiger nonfinite charge, PDBQT writer rejected',finite_coordinates=True,
             plan=file_sha(TMP/'scoring/plan.json'),seal=plan['seal'],sha=j['sha'],stop=file_sha(R/'STOP.json'),
             slots=[k for k,v in plan['mapping'].items() if v['key']==key],policy='Unscorable Vina values NA. Retain generation and PB denominators.')
    print(rec)
    pin('VINA_PREP_INCIDENT.json',rec)
if __name__=='__main__':reproduce()
