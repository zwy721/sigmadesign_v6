"""Compute the parent bootstrap while the GPU evaluates medium noise."""
from pocket_ci import *
from sklearn.metrics import precision_recall_curve,auc

def prepare_ci():
    r={'archived_C1_ablation':read(old/'RESULTS_C1.json')['ablation']}
    hashes={}
    for name,modes in [('C1','reference_ablation'),('C1b','ablation')]:
        current={}
        for mode in ('normal','null','shuffled'):
            path=big/f'{name}_{mode}.npz'
            hashes[path.name]=sha(path)
            with np.load(path,allow_pickle=False) as d:
                assert len(d['parent'])==5197
                p,rec,_=precision_recall_curve(d['y'],d['score'])
                metrics=dict(pr_auc=float(auc(rec,p)),tree=float(d['tree'].mean()),
                        top1=float(d['hit'].sum()/d['nd'].sum()),parents=len(set(d['parent'])))
                metrics['score']=(metrics['pr_auc']+metrics['tree']+metrics['top1'])/3
                current[mode]={'all':metrics}
        r[modes]={'0.05':current}
        print(name,current,flush=True)
    ci=paired_gain(r)
    save('POCKET_CI.json',dict(sha256=hashes,reference_ablation=r['reference_ablation'],ablation=r['ablation'],ci=ci))
    print(ci,flush=True)
if __name__=='__main__':prepare_ci()
