"""Record the one observed parser rejection without inventing energies or changing atom types."""
from post import *
from rdkit import Chem
locked()
check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
rec=read(TMP/'growing/crystal/9/summary.json')
check(rec['pdb']=='3zju' and rec['provenance']=='PDBBind_crystal','unexpected input')
ref=rec['ref']
fixed(TMP/ref['path'],ref['sha256'])
d=TMP/'energy'/digest([rec['pocket'],ref['sha256']])
pb=read(d/'pb.json')
fixed(d/'mol.sdf',pb['ligand'])
fixed(d/'raw.sdf',pb['sdf'])
check(pb['source']==ref['sha256'] and any(a.GetAtomicNum()==5 for a in Chem.MolFromMolFile(str(d/'mol.sdf')).GetAtoms()),'boron')
reason='PDBQT parsing error: Atom type B is not a valid AutoDock type'
check(reason in (d/'run.log').read_text() and not (d/'score.json').exists() and not (d/'dock/mol/result.json').exists(),'failure witness')
hashes={name:sha(d/name) for name in ['raw.sdf','mol.sdf','mol.pdbqt','receptor.pdbqt','score_plan.json','run.log']}
pin(d/'result.json',dict(score_status='NA_unsupported_B',dock_status='NA_unsupported_B',Score=None,Min=None,Dock=None,
    score_reason=reason,dock_reason=reason,hashes=hashes))
docs=[read(f) for f in (TMP/'energy').glob('*/result.json')]
check(len(docs)==300 and sum(x['score_status']==x['dock_status']=='OK' and all(x.get(k)!=None for k in ('Score','Min','Dock')) for x in docs)==299,'energy coverage')
pin('VINA_STATUS.json',dict(total=300,scored=299,pdb='3zju',cohort='Growth_crystal',reason=reason,sha256=ref['sha256'],
    script=sha(R/'code/vina_status29.py'),hashes=hashes))
