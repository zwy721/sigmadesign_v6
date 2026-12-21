"""Write the two unrelaxed world-coordinate predictions. Never align, cap or repair the endpoints."""
import numpy as np
from rdkit import Chem
from safety import *
from samples import sample
from geometry import metrics,signed

def export(cfg,of):
    entries={v[0]:v for v in read(W/'selection.json')['entries']}
    pairs={r['id']:r for r in of['paired']}
    record=[]
    folder=R/'cases'
    folder.mkdir(exist_ok=True)
    for k in cfg['cases']:
        entry=entries[k]
        row,lines,m,_,ix=sample(entry)
        res=read(W/(k+'.endpoints.json'))
        check(row['sha256']==next(r['sha256'] for r in read('DATA_AUDIT.json')['rows'] if r['id']==k),'case input')
        tags={a.GetIdx():str(a.GetChiralTag()) for a in m.GetAtoms() if a.GetChiralTag()}
        src=m.GetConformer().GetPositions()
        sm=Chem.MolToSmiles(m,True)
        path=folder/(row['source']+'_'+k+'.sdf')
        errors=[]
        with Chem.SDWriter(str(path)) as out:
            out.SetKekulize(True)
            for moment,step in [('before',0),('after',600)]:
                r=pairs[k][moment]
                xyz=np.array(res[moment])
                check(abs(float(np.sqrt(np.square(xyz-src).sum(1).mean()))-r['rmsd_A'])<1e-9,'case RMSD')
                mol=Chem.Mol(m)
                conformer=mol.GetConformer()
                for i,point in enumerate(xyz):conformer.SetAtomPosition(i,point.tolist())
                check(tags=={a.GetIdx():str(a.GetChiralTag()) for a in mol.GetAtoms() if a.GetChiralTag()},'source tags')
                mol.SetProp('_Name',f'{k} U1 B step {step}')
                mol.SetProp('dataset',row['source'])
                mol.SetProp('PDB_source',row['file'])
                mol.SetProp('receptor_peptide_chains','/'.join(row['chains']))
                mol.SetProp('source_sha256',row['sha256'])
                mol.SetProp('coordinate_frame','PDB world, Angstrom, no alignment or geometry repair')
                mol.SetProp('sequence','-'.join(row['sequence']))
                mol.SetProp('reference_isomeric_smiles',sm)
                mol.SetProp('reference_tags_0based',json.dumps(tags))
                mol.SetProp('residue_atom_order',json.dumps([l[12:27].strip() for l in lines]))
                mol.SetProp('caution','Predicted geometry may invert stereocenters. Source tags are metadata, not a geometry correction.')
                mol.SetIntProp('step',step)
                for field in ['seed','rmsd_A','soft75','E85','min_protein_A','CN_MAE_A','omega_plane_deg',
                              'flips','centers','closure_lengths_A','closure_errors_A','ring_cuts_max_err_A']:
                    mol.SetProp(field,json.dumps(r[field]))
                out.write(mol)
        path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
        back=list(Chem.SDMolSupplier(str(path),sanitize=True,removeHs=False))
        check(len(back)==2 and all(back),'SDF readback')
        for mol,moment in zip(back,['before','after']):
            data=mol.GetConformer().GetPositions()
            check([(a.GetAtomicNum(),a.GetFormalCharge()) for a in mol.GetAtoms()]==
                  [(a.GetAtomicNum(),a.GetFormalCharge()) for a in m.GetAtoms()],'SDF atoms')
            def bonds(mol):
                return {tuple(sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()])):str(b.GetBondType()) for b in mol.GetBonds()}
            check(bonds(mol)==bonds(m),'SDF topology')
            err=float(np.linalg.norm(data-np.asarray(res[moment]),axis=1).max())
            check(err<1e-4,'SDF world frame')
            check(int((signed(data,ix['ca'])*signed(src,ix['ca'])<0).sum())==pairs[k][moment]['flips'],'SDF CA signs')
            errors.append(err)
        record.append(dict(id=k,path=str(path.relative_to(R)),steps=[0,600],max_error_A=max(errors),
                    tags=len(tags),topology=True,sha256=sha(path)))
    return record
