from sigmadesign6.common import *
from collections import Counter
from statistics import mean
from itertools import chain
from rdkit import Chem
import numpy as np
import pickle

R=path('R')
def bucket(n):return 'single' if n==1 else '2-3' if n<=3 else '4-6' if n<=6 else '7+'
def rate(n,d):return n/d if d else None
def avg(arr,k):
    a=[v[k] for v in arr if k in v]
    return mean(a) if a else None

def summarize(group,oracle):
    ids=sorted({r['id'] for r in group})
    n=len(group);assert n==3*len(ids)
    d=dict(n=n,complexes=len(ids),ids=ids,scored=sum(r['scored'] for r in group),
           failed=dict(Counter(r['reason'] for r in group if not r['scored'])),
           trigger=sum(r['trigger'] for r in group),adopt=sum(r['adopt'] for r in group),
           ref_added_mean=avg(group,'ref_added'),ref_qed=avg([r['ref'] for r in group],'qed'),ref_sa=avg([r['ref'] for r in group],'sa'))
    for key in ['v5_raw','v5','assembly_raw','bare']:
        if not n or key not in group[0]:continue
        g=[r[key] for r in group]
        summary={k:sum(r[k] for r in g) for k in ('valid','connected','physical','success')}
        summary.update(pass3=len({r['id'] for r in group if r[key]['success']}))
        summary.update({k+'_rate':rate(v,len(ids) if k=='pass3' else n) for k,v in summary.items()})
        summary.update({k+'_trajectories':sum(r[k]>0 for r in g) for k in ('bad_direction','bad_length','pocket_clashes','nonbond_clashes')})
        summary['outside']=sum(not r['region_ok'] for r in g)
        d[key]=summary
    if n and 'v5' in group[0]:
        d['paired_success']={f'v5_{x}_bare_{y}':sum(r['v5']['success']==x and r['bare']['success']==y for r in group) for x in [0,1] for y in [0,1]}
    for mode in ('raw','gated'):
        rows0=[r[mode] for r in group if r['scored']]
        g={k:sum(v[k] for v in rows0) for k in ('valid','protein_clash','intra_clash','new_protein_clash','new_intra_clash','physical_final','attached','fallbacks','ambiguous_placements','e2e_success')}
        g.update(pass3=len({r['id'] for r in group if r[mode]['e2e_success']}),e2e_rate=rate(g['e2e_success'],n),
                 valid_given_scored=rate(g['valid'],len(rows0)),valid_all=rate(g['valid'],n),
                 decorated=sum(v['attached']>0 for v in rows0),tan_1=sum(v.get('tanimoto')==1 for v in rows0),
                 exact=sum(v.get('exact',0) for v in rows0),exact_2d=sum(v.get('exact_2d',0) for v in rows0),
                 fallback_keys=[[r['id'],r['seed']] for r in group if r[mode].get('fallbacks')])
        g['pass3_rate']=rate(g['pass3'],len(ids))
        nonempty=[r for r in group if r[mode]['e2e_success'] and r[mode]['attached']]
        g['success_with_addition']=len(nonempty)
        g['pass3_with_addition']=len({r['id'] for r in nonempty})
        g['n_passed_without_edit']=g['e2e_success']-len(nonempty)
        for name,cond in [('scored',lambda r:r['scored']),('passed',lambda r:r['bare']['success']),
                          ('same_bare_2d',lambda r:r['bare'].get('reference_constitution')),
                          ('changed_bare_2d',lambda r:r['scored'] and not r['bare']['reference_constitution'])]:
            gg=[r for r in group if cond(r) and r[mode]['valid']]
            targets=[r[mode] for r in gg]
            ctrl=[oracle[r['id']]['observed'][mode] for r in gg]
            cc=[oracle[r['id']]['clear'][mode] for r in gg]
            stats={k:avg(targets,k) for k in ('attached','tanimoto','qed','sa')}
            stats.update(n=len(gg),unique_complexes=len({r['id'] for r in gg}),ref_added=avg(gg,'ref_added'),
                ref_qed=avg([r['ref'] for r in gg],'qed'),ref_sa=avg([r['ref'] for r in gg],'sa'),
                bare_tanimoto=avg([r['bare'] for r in gg],'tanimoto'),true_bare_tanimoto=avg(ctrl,'tanimoto'),
                true_bare_clear_tanimoto=avg(cc,'tanimoto'),true_bare_exact=sum(c.get('exact',0) for c in ctrl),
                exact=sum(r.get('exact',0) for r in targets),exact_2d=sum(r.get('exact_2d',0) for r in targets),
                protein_ok=sum(not r['protein_clash'] for r in targets),intra_ok=sum(not r['intra_clash'] for r in targets),
                new_protein=sum(r['new_protein_clash'] for r in targets),new_intra=sum(r['new_intra_clash'] for r in targets))
            if gg:stats.update(gap_vs_true=stats['true_bare_tanimoto']-stats['tanimoto'])
            g[name]=stats
        d[mode]=g
    return d

def json_csv(panel,group,oracle,mapping,frags):
    official=panel=='subset'
    strata={k:[r for r in group if bucket(r['N'])==k] for k in ['single','2-3','4-6','7+']}
    strata.update(strict=[r for r in group if r['strict']],assignable=[r for r in group if mapping[r['id']]['true_tree_assignable']],
                   not_assignable=[r for r in group if not mapping[r['id']]['true_tree_assignable']],
                   crop=[r for r in group if mapping[r['id']]['crop']],direct=[r for r in group if not mapping[r['id']]['crop']])
    total=summarize(group,oracle)
    ids=total['ids']
    byid={i:summarize([r for r in group if r['id']==i],oracle) for i in ids}
    aggregated=dict(panel=panel,total=total,K=len(ids),strict_complexes=len({r['id'] for r in group if r['strict']}),
          seeds=sorted({r['seed'] for r in group}),strata={k:summarize(sub,oracle) for k,sub in strata.items() if sub},
          mapping={i:dict(**mapping[i],fragments=frags[str(i)]) for i in ids},by_id=byid)
    records=[]
    for row in group:
        i=row['id']
        info={k:v for k,v in row.items() if not isinstance(v,(dict,list))}
        info.update(stratum=bucket(row['N']),ports=json.dumps(row['ports'],separators=(',',':')),occupied=json.dumps(row.get('occupied',[])))
        for k in ['direct','crop','failed','true_pairs_available','true_tree_assignable']:info[k]=mapping[i][k]
        for k in ('v5_raw','v5','assembly_raw','bare','ref','raw','gated'):
            if k not in row:continue
            for name,v in row[k].items():
                if name!='actions':info[k+'_'+name]=v
            if k!='ref':info[k+'_pass3']=byid[i][k]['pass3']
        for mode in ('raw','gated'):
            info[mode+'_oracle_tanimoto']=oracle[i]['observed'][mode].get('tanimoto')
            info[mode+'_oracle_clear_tanimoto']=oracle[i]['clear'][mode].get('tanimoto')
        records.append(info)
    missing={int(r["id"]):json.loads(r["missing_body"]) for r in rows(A/"official_23.csv")}
    for idx in ids:aggregated["mapping"][idx]["historical_missing_body"]=missing.get(idx,[])
    aggregated['trajectories']=records
    key='BARE_SUBSET' if official else '7_UNLOCKED'
    write(R/('E2E_OFFICIAL_'+key+'.json'),aggregated)
    table(R/('official_'+key.lower()+'.csv'),records,list(dict.fromkeys(chain.from_iterable(records))))
    print(key,total['n'],total['scored'],total['gated']['e2e_success'],total['gated']['pass3'],flush=True)

def exports(trajectories):
    with (R/'tmp/structures.pkl').open('rb') as f:cases=pickle.load(f)
    passing=[r for r in trajectories if r['gated']['e2e_success']]
    unlocked=sorted({r['id'] for r in passing if r['panel']=='unlocked'})
    # Earliest successful seed, no ranking on prediction/reference similarity.
    pick=[next(r for r in passing if r['id']==i) for i in unlocked]
    for name in ['2-3','4-6','7+']:
        pick.append(next(r for r in passing if r['panel']=='subset' and bucket(r['N'])==name and r['gated']['attached']))
    assert len(pick)<=10
    exp=[]
    for r in pick:
        i=r['id'];seed=r['seed'];folder=R/'cases'/f'{i:02d}_{seed}'
        folder.mkdir(exist_ok=True)
        for tag,m in zip(['bare_assembled','e2e_decorated','reference'],cases[i,seed],strict=True):
            path=folder/(tag+'.sdf')
            before=Chem.MolToSmiles(m)
            # Match the 3D stereo perception used by the SDF reader. No change to scoring inputs.
            if tag=="bare_assembled":Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
            export_update=int(before!=Chem.MolToSmiles(m))
            m.SetProp('_Name',f'CrossDocked_{i}_{seed}_{tag}')
            with Chem.SDWriter(str(path)) as w:w.write(m)
            mols=list(Chem.SDMolSupplier(str(path),sanitize=True,removeHs=False,strictParsing=True))
            assert len(mols)==1 and mols[0] is not None
            obj=mols[0]
            def topo(m):return Chem.MolToSmiles(m,isomericSmiles=False)
            assert topo(m)==topo(obj) and [a.GetAtomicNum() for a in obj.GetAtoms()]==[a.GetAtomicNum() for a in m.GetAtoms()]
            err=float(np.linalg.norm(obj.GetConformer().GetPositions()-m.GetConformer().GetPositions(),axis=1).max())
            assert err<1e-3
            assert Chem.MolToSmiles(obj)==Chem.MolToSmiles(m)
            exp.append(dict(id=i,seed=seed,panel=r['panel'],N=r['N'],path=str(path.relative_to(R)),atoms=m.GetNumAtoms(),max_A=err,
                export_stereo_updated=export_update,stereochemical_string_equal=int(Chem.MolToSmiles(obj)==Chem.MolToSmiles(m)),graph_ok=1,sha256=sha(path)))
    table(R/'cases/index.csv',exp)
    print('exports',len(exp),max(r['max_A'] for r in exp))

def main():
    trajectories=read(R/'E2E_TRAJECTORIES.json')['trajectories']
    oracle={int(k):v for k,v in read(R/'TRUE_BARE_CONTROL.json').items()}
    meta=read(R/'TEMPLATE_MAPPING.json')
    mapping={r['id']:r for r in meta['summary']}
    for panel in ('unlocked','subset'):
        json_csv(panel,[r for r in trajectories if r['panel']==panel],oracle,mapping,meta['fragments'])
    exports(trajectories)
if __name__=='__main__':main()
