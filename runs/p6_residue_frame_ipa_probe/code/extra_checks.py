"""Exercise the new residual blocks outside the canonicalizer and test paired resampling."""
from batch6 import *
from report6 import summarize,decision,BASELINE
from scipy.spatial.transform import Rotation

@torch.no_grad()
def check_cartesian():
    # CPU only, float32, no reference or GPU. A trained residual is no longer zero.
    safe.PHASE='train'
    pool=Pool()
    keys=[next(k for k in pool.sets['train'] if pool.meta[k]['aa']==n) for n in (6,9,12)]
    seed_everything(SEED5)
    b=Batch.from_data_list([pool.get(k).graph.clone() for k in keys])
    b.pos_t=b.ref_pos/SCALE
    # Unit-test on arbitrary, translated peptide frames independent of labels.
    z=b.frag_idx_map>=0
    b.pos_t[z]+=torch.randn(12,3)[b.frag_idx_map[z]]
    h=torch.randn(len(b.x),128)
    doc={}
    for arm in ARMS:
        f=work(arm)/'progress.pt'
        c=torch.load(f,weights_only=False,map_location='cpu')
        check(c['step']>0 and c['config']==sha(R/'CONFIG.json'),'checkpoint context')
        mods=nn.ModuleList(Update(arm!=ARMS[0]) for _ in range(3)).eval()
        pre='denoiser.model.p6_updates.'
        mods.load_state_dict({k[len(pre):]:v for k,v in c['model'].items() if k.startswith(pre)})
        base=layout(b)
        logs=[]
        for j in range(3):
            q=torch.tensor(Rotation.random(random_state=SEED5+j).as_matrix()).float()
            g=b.clone();g.pos_t=b.pos_t@q+torch.randn(3)
            rotated=layout(g)
            for i,m in enumerate(mods):
                a,v=m(h,base)
                u,w=m(h,rotated)
                check(float(v.abs().max())>0 and float(a.abs().max())>0,'nontrivial projection')
                logs.append(dict(trial=j,site=i,scalar=float((a-u).abs().max()),force=float((v@q-w).abs().max())))
        doc[arm]=dict(checkpoint_step=c['step'],tests=logs)
    return doc

def check_stats():
    panels=read('SPLIT_AUDIT.json')['panels']
    labels=[BASELINE,*ARMS,ARMS[1]+'_40']
    rows=[]
    for k in sorted(set().union(*map(set,panels.values()))):
        for sd in PEP_SEEDS:
            for m in labels:
                rows.append(defaultdict(float,model=m,id=k,seed=sd,CA_RMSD=float(m==BASELINE),closure_err=None,
                    closure_A=None,CA_lt2=1.,DockQ=.66))
    summary,pairs=summarize(rows,panels,labels)
    check(decision(ARMS[1],summary)['result']=='Go','decision fixture')
    for r in summary:r['CA_lt2']=.20
    check(decision(ARMS[1],summary)['result']=='No-Go','decision cutoff')
    check(all(p['lo95']==p['hi95']==p['delta']==-1 for p in pairs if p['against']==BASELINE and p['metric']=='CA_median'),'cluster CI')

if __name__=='__main__':
    from collections import defaultdict
    check_stats()
    d=check_cartesian()
    write(W/'cartesian.json',d)
    print({a:max(max(v['scalar'],v['force']) for v in q['tests']) for a,q in d.items()})
