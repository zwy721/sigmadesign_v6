"""Optional no-pocket smoke test with the first conformer of each local GEOM pilot entry."""
from pathlib import Path
import pickle,hashlib,io,sys,json
from types import SimpleNamespace
from collections import Counter
import numpy as np
from rdkit import Chem
from sigmadesign6.common import path,A,rows,write,sha,L,os,V
from sigmadesign6.bare_bank import BareBank,bare_fragment
from sigmadesign5.templates import isolated_core,fit_core
from sigmadesign.joint.release_graphs import read_observation,LigandEncodingError

class OnlyRDKit(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)!=('rdkit.Chem.rdchem','Mol'):
            raise pickle.UnpicklingError(module+'/'+name)
        return Chem.Mol

def map_molecule(bank,lib,sdf):
    observation=read_observation(lib,sdf)
    physical=Chem.MolFromMolFile(str(sdf),removeHs=False)
    if physical is None:raise ValueError("invalid GEOM SDF")
    physical_xyz=physical.GetConformer().GetPositions()
    result=[];unknown=[]
    for j,u in enumerate(observation.rep.units):
        if u.core_id is None:
            unknown.append([j,'unknown_core'])
            continue
        ix=list(u.rigid_atom_set)
        mol=isolated_core(observation.molecule,ix)
        mods=[tuple(ix.index(a) for a in m['source_atoms']) for m in u.record['modifications']]
        ports={ix.index(p['source_anchor']) for p in u.record['ports']}
        key,bare,keep,blocked=bare_fragment(mol,u.core_id,mods,ports)
        if key not in bank.bodies:
            unknown.append([j,'missing_bare_body'])
            continue
        assert {keep[b] for b in blocked}==ports
        source_ids=np.asarray(ix)[keep]
        xyz=observation.xyz[source_ids]
        body=bank.body(key)
        order,rot,center=fit_core(body['q'].double().numpy(),xyz,bank.orders(key,bare))
        assert sorted(order.tolist())==list(range(len(keep)))
        rmsd=float(np.sqrt(((xyz[order]-(body['q'].numpy()@rot.T+center))**2).sum(1).mean()))
        if not np.isfinite(rmsd):raise FloatingPointError('nonfinite coordinates')
        physical_ids=observation.source_sdf_ids[source_ids[order]]
        assert np.array_equal(physical_xyz[physical_ids],xyz[order])
        result.append(dict(key=key,slot=j,source_atom_indices=physical_ids.tolist(),
                     parent_atom_indices=source_ids[order].tolist(),
                     occupied=sorted(int(np.argsort(order)[b]) for b in blocked),R0=rot,T0=center,fit_rmsd=rmsd))
    all_source_atoms=[i for v in result for i in v['source_atom_indices']]
    assert len(all_source_atoms)==len(set(all_source_atoms))
    if not unknown:
        layout=bank.layouts().get(tuple(p['key'] for p in result))
        assert len(layout.q)==sum(len(v['source_atom_indices']) for v in result)
    return result,unknown

def main(manifest):
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    R=path('R')
    bank=BareBank.load(R)
    lib=SimpleNamespace(release=L,templates_by_condition={(int(v['core_id']),v['condition_id']) for v in rows(A/'release_rows.csv')})
    blocked={Chem.MolToSmiles(Chem.MolFromSmiles(row['canonical']),isomericSmiles=False) for row in rows(path('OFF')/'test_manifest.csv')}
    report=[]
    for i,row in enumerate(map(json.loads,manifest.read_text().splitlines())):
        assert row['dataset']=='geom' and not row['pocket']
        file=Path(row['pickle_path'])
        assert sha(file)==row['source_sha256']==row['source_archive_member_sha256']
        data=OnlyRDKit(io.BytesIO(file.read_bytes())).load()
        mol=Chem.RemoveHs(data['conformers'][0]['rd_mol'])
        smiles=Chem.MolToSmiles(mol,isomericSmiles=False)
        assert smiles not in blocked
        assert np.isfinite(mol.GetConformer().GetPositions()).all()
        sdf=R/'tmp'/f'pilot_{i}.sdf'
        Chem.MolToMolFile(mol,str(sdf))
        info=dict(index=i,sha256=row['source_sha256'])
        try:
            fragments,unknown=map_molecule(bank,lib,sdf)
        except LigandEncodingError as exc:
            info.update(status='partition_error',error=str(exc).replace(str(sdf),sdf.name))
        else:
            info.update(status='complete' if not unknown else 'partial',mapped=len(fragments),unmapped=unknown,
                        fit_max_A=max((a['fit_rmsd'] for a in fragments),default=None))
        report.append(info)
    result=dict(pilot_sha256=sha(manifest),release=row['release'],parents=len(report),
                status=Counter(r['status'] for r in report),pairs_with_official_overlap=0,
                mapped_fragments=sum(r.get('mapped',0) for r in report),
                failure_counts=Counter(msg for r in report for i,msg in r.get('unmapped',[])),
                model_calls=0,pocket_used=False,readback_source_atom_indices_verified=True,records=report)
    write(R/'GEOM_PILOT.json',result)
    print(result['status'],result['mapped_fragments'],result['failure_counts'])
if __name__=='__main__':main(Path(sys.argv[1]))
