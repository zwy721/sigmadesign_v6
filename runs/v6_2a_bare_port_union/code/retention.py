"""Independent coverage check on the 65 keys used in inference, including alternate atom maps."""
from sigmadesign6.common import *
from sigmadesign6.bare_bank import BareBank
from sigmadesign5.templates import MERGE_ANGSTROM
from collections import defaultdict
import torch,numpy as np

def groups(v):
    g=defaultdict(list)
    for h,a in enumerate(v['site'].tolist()):
        lo,hi=v['offsets'][h:h+2]
        for j in range(lo,hi):
            g[(a,*v['codes'][j].tolist())].append(j)
    return g

def identity(doc):
    return {tuple(sorted(tuple(doc['edge_atoms'][k]) for k in s)) for s in doc['feasible']}

def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    R=path('R')
    saved=read(R/'BANK_AUDIT.json')
    fp=R/'tmp/control/layout.pt'
    assert sha(fp)==saved['control_sha256']
    old=torch.load(fp,map_location='cpu',weights_only=True)['bodies']
    bank=BareBank.load(R)
    per_key=[]
    for k,a in old.items():
        b=bank.body(k)
        for field in ['q','x','edge','attr']:
            assert torch.equal(a[field],b[field]),(k,field)
        x,y=groups(a),groups(b)
        distances=[];unmatched=0
        for code,indices in x.items():
            after=y.get(code,[])
            if not after:
                unmatched+=len(indices)
                continue
            ta=a['tip'][indices].double().numpy()
            tb=b['tip'][after].double().numpy()
            distances.extend(np.linalg.norm(ta[:,None]-tb,axis=-1).min(1).tolist())
        per_key.append(dict(key=k,old_dirs=len(a['tip']),union_dirs=len(b['tip']),old_codes=len(x),union_codes=len(y),
            lost_codes=len(set(x)-set(y)),missing_code_dirs=unmatched,not_within_radius=unmatched+sum(d>MERGE_ANGSTROM+1e-6 for d in distances),
            max_same_code_distance=max(distances,default=0.),old_patterns=len(a['patterns']),union_patterns=len(b['patterns'])))
    table(R/'used_key_retention.csv',per_key)
    result={k:sum(r[k] for r in per_key) for k in per_key[0] if k not in ['key','max_same_code_distance']}
    result.update(used_keys=len(per_key),max_same_code_distance=max(v['max_same_code_distance'] for v in per_key))
    prev,union=[read(R/('LINK_DIAGNOSTICS_'+k+'.json')) for k in ('control','union')]
    assert set(prev)==set(union) and len(prev)==49
    result.update(old_feasible=sum(len(identity(v)) for v in prev.values()),union_feasible=sum(len(identity(v)) for v in union.values()),
        removed_reference_sets=sum(len(identity(prev[i])-identity(union[i])) for i in prev),
        old_pairs=sum(len(v['edge_atoms']) for v in prev.values()),union_pairs=sum(len(v['edge_atoms']) for v in union.values()),
        lost_pairs=sum(len(set(map(tuple,prev[i]['edge_atoms']))-set(map(tuple,union[i]['edge_atoms']))) for i in prev))
    r=rows(R/'reachability_compare.csv')
    result.update({k:sum(int(v[k]) for v in r) for k in ['old_options','union_options']})
    result['inherited_short_contact_bodies_in_panel']=sorted(set(old)&{v['key'] for v in saved['inherited_unchanged']})
    result['zero_pattern_bodies_in_panel']=sorted(set(old)&set(saved['without_accepted_states']))
    print(result)
    assert result['removed_reference_sets']==0
    write(R/'PORT_RETENTION.json',result)
if __name__=='__main__':main()
