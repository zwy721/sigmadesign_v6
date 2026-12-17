from runtime_v6a import *
from sigmadock.chem.processing import mol_to_chemical_graph
from sigmadesign6.metrics import metrics
from sigmadesign6.prepare import SEED
import random,sys

def clear(ds,ids):
    changed=[]
    for g in sorted({ds.samples[i]['g'] for i in ids}):
        p=ds.parents[g]
        m=Chem.Mol(p['mol'])
        m.AddConformer(Chem.Conformer(m.GetNumAtoms()))
        for a in m.GetAtoms():a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        graph=mol_to_chemical_graph(m)
        x=graph['atom_features'].numpy()
        assert np.array_equal(x[:,:9],p['x'][:,:9]) and not x[:,9].any()
        assert np.array_equal(graph['edge_index'].numpy(),p['edge'])
        assert np.array_equal(graph['bond_features'].numpy(),p['attr'])
        changed.append(dict(graph=g,atoms=len(x),tags_cleared=int(np.count_nonzero(p['x'][:,9]))))
        p['x']=x
    table(R/'chiral_clear.csv',changed)

def main(modes):
    preflight('validation')
    enc,dec=load_models()
    ds=Dataset()
    ids=ds.split['val_unseen_parents']
    assert len(ids)==5600
    donors={int(r['id']):int(r['donor']) for r in rows(T/'shuffle.csv')}
    assert set(ids)==set(donors)==set(donors.values())
    assert all(ds.samples[i]['psha']!=ds.samples[d]['psha'] for i,d in donors.items())
    for i in ids:
        s=ds.samples[i]
        s['tips']=tips_v2(ds.parents[s['g']],s)
    y=np.concatenate([ds.samples[i]['target_dec'] for i in ids])
    assert (y>=0).sum()==63139
    for mode in modes:
        assert mode in ('normal','zero','shuffle','clear')
        if mode=='clear':
            assert mode==modes[-1]
            clear(ds,ids)
        torch.manual_seed(SEED)
        random.seed(SEED)
        np.random.seed(SEED)
        result=[]
        for j in range(0,len(ids),12):
            chunk=ids[j:j+12]
            obs=[ds.obs(i,donor=donors[i] if mode=='shuffle' else None,zero=mode=='zero') for i in chunk]
            out=dec(encode(enc,obs,zero=mode=='zero'))
            assert out.dtype==torch.float32
            result.append(finite(out.softmax(-1),'probabilities').cpu().numpy())
            if j%600==0:print(now(),mode,j,flush=True)
        arr=np.concatenate(result)
        np.savez(tmp/(mode+'.npz'),p=arr,ids=ids,y=y)
        scores=metrics(y[y>=0],arr[y>=0])
        print(now(),mode,scores['pr_auc'],scores['macro_f1'],flush=True)
if __name__=='__main__':main(sys.argv[1:] or ['normal','zero','shuffle','clear'])
