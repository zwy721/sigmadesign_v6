"""CPU only, run by the pinned vina_work interpreter. Atomically journal each result."""
from pathlib import Path
import importlib.util,json,os,sys
import meeko,vina
from vina import Vina
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def main(folder):
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and vina.__version__=='1.2.5' and meeko.__version__=='0.7.1'
    scoring=module('scoring',Path(os.environ['E'])/'code/vina_worker4.py')
    docking=module('docking',Path(os.environ['S'])/'code/dock6.py')
    plan=json.loads((folder/'score_plan.json').read_text())
    path=folder/'score.json'
    if not path.exists() and "reuse" in plan:
        class Prepared(Exception):pass
        class OnlyPrepare:
            def set_ligand_from_string(self,buf):raise Prepared
        try:scoring.ligand(folder,OnlyPrepare(),plan["items"][0])
        except Prepared:pass
        else:raise RuntimeError("historical Meeko preparation mismatch")
        tmp=folder/"score.pending"
        tmp.write_text(json.dumps(dict(status="OK",before=[plan["reuse"]["Score"]],after=[plan["reuse"]["Min"]])))
        tmp.replace(path)
    if not path.exists():
        v=Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
        v.set_receptor(str(folder/'receptor.pdbqt'))
        v.compute_vina_maps(center=plan['center'],box_size=plan['size'],spacing=.375)
        q=scoring.ligand(folder,v,plan['items'][0])
        tmp=folder/'score.pending'
        tmp.write_text(json.dumps(q,allow_nan=False));tmp.replace(path)
    dock=folder/'dock/mol/result.json'
    if not dock.exists() and (folder/'mol.pdbqt').is_file():docking.dock(folder,'mol')
if __name__=='__main__':main(Path(sys.argv[1]))
