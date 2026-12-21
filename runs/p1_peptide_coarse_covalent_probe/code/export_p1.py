"""Original paired seed only. Preserve topology and predicted coordinates even when the latter invert a center."""
from safety import *
import numpy as np
from samples import sample
from rdkit import Chem
from geometry import signed

def signature(m):
    return ([(a.GetAtomicNum(),a.GetFormalCharge()) for a in m.GetAtoms()],
        {tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))):str(b.GetBondType()) for b in m.GetBonds()})

def save_cases(cfg):
    (R/'cases').mkdir(exist_ok=True)
    result=[]
    roster={v[0]:v for v in read(W/'roster.json')}
    for k in cfg['cases']:
        meta,lines,m,_,ix=sample(roster[k])
        seed=cfg['seeds'][k][0]
        ref=m.GetConformer().GetPositions()
        tags={a.GetIdx():str(a.GetChiralTag()) for a in m.GetAtoms() if a.GetChiralTag()}
        records=[]
        dest=R/'cases'/(k+'.sdf')
        with Chem.SDWriter(str(dest)) as out:
            for arm in ['B_initial',*ARMS]:
                step=0 if arm=='B_initial' else 1200
                job=read(W/f'{arm}_{step}_{k}_0.json')
                coords=np.array(job['world'])
                r=job['row']
                check(r['seed']==seed and r['step']==step and r['id']==k and r['arm']==arm,'case seed')
                cp=Chem.Mol(m)
                for a,y in enumerate(coords):
                    cp.GetConformer().SetAtomPosition(a,y.tolist())
                check({a.GetIdx():str(a.GetChiralTag()) for a in cp.GetAtoms() if a.GetChiralTag()}==tags,'case tags')
                cp.SetProp('_Name',f'P1 {k} {arm} step {step}')
                cp.SetProp('arm',arm)
                cp.SetProp('reference_smiles',Chem.MolToSmiles(m,True))
                cp.SetProp('reference_chiraltags_0based',json.dumps(tags))
                cp.SetProp('atom_order',json.dumps([l[12:27].strip() for l in lines]))
                cp.SetProp('frame','Unaligned source PDB world coordinates, Angstrom. No postprocessing.')
                cp.SetProp('warning','3D predictions may conflict with the source chirality annotations.')
                cp.SetProp('input_file',meta['file'])
                cp.SetProp('pdb_sha256',meta['sha256'])
                cp.SetProp('sequence','-'.join(meta['sequence']))
                for f in ['step','seed','rmsd_A','soft75','E85','min_protein_A','CN_MAE_A','omega_plane_deg',
                          'flips','centers','all_cuts_max_err_A','closure_max_err_A','ring_cuts_max_err_A']:
                    cp.SetProp(f,json.dumps(r[f]))
                out.write(cp)
                records.append((coords,r))
        dest.write_text('\n'.join(t.rstrip() for t in dest.read_text().splitlines())+'\n')
        actual=list(Chem.SDMolSupplier(str(dest),sanitize=True,removeHs=False))
        check(len(actual)==4 and all(actual),'SDF parser')
        errors=[]
        for (y,t),cm in zip(records,actual,strict=True):
            check(signature(cm)==signature(m) and cm.GetProp('arm')==t['arm'],'readback')
            z=cm.GetConformer().GetPositions()
            errors.append(float(np.linalg.norm(y-z,axis=1).max()))
            check(int((signed(z,ix['ca'])*signed(ref,ix['ca'])<0).sum())==t['flips'],'SDF inversion count')
            check(abs(np.sqrt(np.square(z-ref).sum(1).mean())-t['rmsd_A'])<1e-4,'SDF RMSD')
        check(max(errors)<1e-4,'world write')
        result.append(dict(id=k,path=str(dest.relative_to(R)),seed=seed,max_A=max(errors),
                       records=4,source_tags=len(tags),topology=True,sha256=sha(dest)))
    return result
