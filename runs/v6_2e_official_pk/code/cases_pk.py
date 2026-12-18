"""Illustrations only. Rank after all arms finish and all decisions are fixed."""
from panels_pk import *
import pickle
from rdkit import Chem

def export(expo,groups,layers,jobs):
    by_arm={}
    for a,long in zip(SHORT,NAMES):
        with (BIG/(long+'.pkl')).open('rb') as f:
            by_arm[a]=pickle.load(f)
    def rank(a,k):
        h=layers[a][k];g=h['gated']
        return (g['e2e_success'],g['strict'],h['topology'],g['tanimoto'] or 0.,-k[1],-SHORT.index(a))
    def best(i):
        choices=[(a,k) for k in jobs if k[0]==i for a in SHORT[:3] if k in by_arm[a]]
        if not choices:
            choices=[('Reuse',k) for k in by_arm['Reuse'] if k[0]==i]
        return max(choices,key=lambda v:rank(*v)) if choices else None
    candidates=[]
    for i in (0,3,41,72,88):
        v=best(i)
        if v:candidates.append(('unlocked',*v))
    for win,loss in [('C1b','C0'),('C0','C1b'),('Hybrid','C0'),('C0','Hybrid'),('C1b','Hybrid')]:
        taken={k[0] for _,_,k in candidates}
        good=[k for k in jobs if k[0] in groups['p2_both'] and k[0] not in taken and k in by_arm[win]
              and layers[win][k]['gated']['e2e_success'] and not layers[loss][k]['gated']['e2e_success']]
        if good:candidates.append((win+'_beats_'+loss,win,max(good,key=lambda k:rank(win,k))))
        if len(candidates)==8:break
    for i in groups['p2_both']:
        if len(candidates)==8:break
        if i in {k[0] for _,_,k in candidates}:continue
        v=best(i)
        if v:candidates.append(('strict_unseen',*v))
    outputs=[]
    for tag,a,k in candidates:
        i,sd=k
        dest=R/'cases'/f'{i:02d}_{sd}_{a}'
        dest.mkdir(exist_ok=True,parents=True)
        h=layers[a][k];g=h['gated']
        row=dict(id=i,seed=sd,arm=a,selection=tag,folder=dest.name,both_strict=expo[i]['both_strict'],
                 topology=h['topology'],attached=g['attached'],tanimoto=g['tanimoto'])
        for label in SHORT:
            other=layers[label][k]
            row[label+'_pass']=other['gated']['e2e_success']
            row[label+'_T']=other['gated']['tanimoto']
            row[label+'_failure']=','.join(key for key in FAIL if other['failure'][key])
        for key,m in zip(('bare_assembled','e2e_decorated','reference'),by_arm[a][k],strict=True):
            mol=Chem.Mol(m)
            mol.SetProp('_Name',f'{i}_{sd}_{a}_{key}')
            mol.SetProp('frame','world_A')
            p=dest/(key+'.sdf')
            with Chem.SDWriter(str(p)) as writer:
                writer.write(mol)
            loaded,=list(Chem.SDMolSupplier(str(p),removeHs=False,strictParsing=True))
            assert loaded is not None and loaded.GetProp('_Name')==mol.GetProp('_Name')
            assert loaded.GetNumBonds()==mol.GetNumBonds()
            assert [x.GetAtomicNum() for x in mol.GetAtoms()]==[x.GetAtomicNum() for x in loaded.GetAtoms()]
            assert Chem.MolToSmiles(loaded,isomericSmiles=False)==Chem.MolToSmiles(mol,isomericSmiles=False)
            err=float(np.linalg.norm(loaded.GetConformer().GetPositions()-mol.GetConformer().GetPositions(),axis=1).max())
            assert err<.001,err
            row[key+'_error_A']=err
        outputs.append(row)
    assert 0<len(outputs)<=8
    table(R/'cases/index.csv',outputs)
    return dict(groups=outputs,files=3*len(outputs),readback=True,frame='world_A',
                max_atom_distance_A=max(r[k] for r in outputs for k in r if k.endswith('_error_A')))
