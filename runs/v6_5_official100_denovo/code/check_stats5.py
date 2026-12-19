"""Numerical tests on synthetic data. Never uses any official task or changes state."""
from stats5 import *
def run():
    g=[[1.,2.,9.],[],[4.,8.],[20.]]
    w=bootstrap(list(range(4)))
    d=stats(g,w,True)
    assert pack(g)['mean']==44/6 and pack(g)['macro_mean']==10.
    a=['C','CC','c1ccccc1','NN','CO','CCO']
    data=[[dict(smiles_2d=a.pop()) for _ in s] for s in g]
    obj,s=diversity(data,w)
    err=0.
    for j in range(101):
        index=np.repeat(np.arange(4),w[j].astype(int))
        ref=pack([g[i] for i in index])
        for key in d:
            val=ref[key]
            if val is None:assert np.isnan(d[key][j]);continue
            err=max(err,abs(val-d[key][j]))
        f=[FP.GetFingerprint(Chem.MolFromSmiles(x['smiles_2d'])) for i in index for x in data[i]]
        if len(f)>=2:
            expected=mean([1.-DataStructs.TanimotoSimilarity(x,y) for k,x in enumerate(f) for y in f[:k]])
            err=max(err,abs(expected-s['overall'][j]))
    assert err<1e-12
    assert weighted_median([[1.,2.],[3.]],vec([[1,1],[1,0]])).tolist()==[2,1.5]
    assert compare([g,g],w,True)['mean']['ci95']==[0.,0.]
    write('STAT_TESTS.json',dict(passed=True,artificial_only=True,max_abs_error=float(err),draws=2000,
         compared_to_explicit_expansion=101,checks=['pooled','macro','both medians','empty group','repeated clusters','pairwise Morgan diversity','identical arms CI']))
if __name__=='__main__':run()
