"""CPU-only reproduction of the initial Mode 1 discrepancy. No coordinates enter model selection."""
from p3core import *
from blind import sm_plan
from sigmadock.chem import fragmentation as f
from rdkit import Chem
from unittest.mock import patch
from scipy.spatial.distance import cdist
from gates import SEED as U1_SEED

def main():
    lock=open_blind()
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    check((W/'U1_parity.json').is_file(),'requires completed U1 panel')
    jobs,ref=sm_plan()
    src=source(True)
    subset=[j for j in jobs if j['slot'] in (288,292,296)]
    check(len({j['pocket'] for j in subset})==1 and len(subset)==3,'diagnostic group')
    v=next(r for r in src.rows['test_dev'] if r['pocket']==subset[0]['pocket'])
    rows=roster()
    key=('OCCO',False)
    tracer={}
    cache={}
    has=f.fragment_has_torsions_mol
    def capture(m,ignore):
        k=(Chem.MolToSmiles(m,isomericSmiles=True,canonical=True),ignore)
        if k==key and k not in cache:
            tracer['indices']=sorted(f.detect_torsional_bonds(Chem.Mol(m),ignore))
        return has(m,ignore)
    def warm(v,training):
        r=ds.reader.get_example(src.link,v['original'],int(v['id']))
        check(r['pocket_sha256']==v['pocket'] and not r['quarantined'],'warm roster')
        mol=ds.molecule(src.sol.bank,r['keys'],r['edges'],r['xyz'])
        f.fragment_molecule(mol,selection='random' if training else 'canonical',ignore_conjugated=False)
        return key in cache
    def replay_prefix():
        seed_everything(U1_SEED+80000)
        for i,rec in enumerate(rows['val_select'][:128]):
            if warm(rec,False):return dict(group='val_select',index=i)
        for s in range(1,501):
            seed_everything(RUN+s)
            rng=np.random.default_rng(RUN+s)
            for _ in range(2):rng.integers(len(readsets['train']),size=2)
            for _ in range(2):
                for i in rng.integers(len(rows['train']),size=2):
                    if warm(rows['train'][i],True):return dict(group='train',step=s,index=int(i))
        raise RuntimeError('prefix trace not found')
    readsets=read(W/'sets.json')
    def trial(warmup):
        cache.clear();tracer.clear()
        with patch.object(f,'_frag_torsion_cache',cache),patch.object(f,'fragment_has_torsions_mol',capture):
            origin=replay_prefix() if warmup else dict(group='fresh')
            results=[]
            for j in subset:
                ix=j['slot']
                seed_everything(j['seed'])
                ex=src.pose(v,False)
                ids=ex.graph.frag_idx_map[ex.P:ex.P+ex.N].numpy()
                a=ex.mol.GetConformer().GetPositions()
                mask=ids[:,None]==ids[None,:]
                obs=dict(slot=ix,nfrag=int(ex.nfrag),mapping=ids.tolist())
                for label,root in [('first',W/'pre_isolation'),('isolated',W)]:
                    file=root/'evaluation/A/U1'/str(ix)
                    if label=='first' and not (file/'result.json').exists():continue
                    rec=read(file/'result.json')
                    path=root/rec['file']['path']
                    fixed(path,rec['file']['sha256'])
                    y=Chem.Mol(path.read_bytes()).GetConformer().GetPositions()
                    obs[label+'_rigid_max_A']=float(abs(cdist(y,y)-cdist(a,a))[mask].max())
                    obs[label+'_rmsd_diff_A']=float(abs(rec['RMSD']-ref['U1',ix]['RMSD']))
                results.append(obs)
            return dict(origin=origin,cache=bool(cache[key]),torsional_indices=tracer['indices'],slots=results)
    cold=trial(False);warm=trial(True)
    check(not cold['cache'] and warm['cache'] and all(r['nfrag']==6 for r in cold['slots'])
          and all(r['nfrag']==7 for r in warm['slots']),'cache witness')
    check(all(q['isolated_rigid_max_A']<1e-4 and q['isolated_rmsd_diff_A']<1e-4 for q in cold['slots']),'fresh geometry')
    if (W/'pre_isolation').exists():
        check(all(q['first_rigid_max_A']<1e-4 for q in warm['slots']),'warm geometry')
    out=dict(decision=sha(LOCK),key=list(key),fresh=cold,prefix=warm,
             diagnosis='The upstream cache uses canonical SMILES but any(set_of_bond_indices) is false for {0}.',
             isolation='separate empty cache per model, canonical poses rebuilt in original order, all input digests pinned')
    write('SM_GRAPH_AUDIT.json',out)
    print(json.dumps(out))
if __name__=='__main__':guard(main)
