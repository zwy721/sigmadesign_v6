"""Post-hoc per-seed comparisons. No model or sampler import is needed."""
from sigmadesign6.common import *
from statistics import mean
from collections import Counter
import json, pickle, math
import numpy as np
from rdkit import Chem
import scores

R=path('R')
OLD=path('OLD')
key=lambda r:(int(r['id']),int(r['seed']))
def keyed(arr):
    out={key(r):r for r in arr}
    assert len(out)==len(arr)
    return out

def rate(a,b):return a/b if b else None
def average(seq):
    seq=list(seq)
    return mean(seq) if seq else None

def pass_count(group,test):
    n=sum(bool(test(r)) for r in group)
    passed={r['id'] for r in group if test(r)}
    return dict(success=n,rate=rate(n,len(group)),pass3=len(passed),pass3_rate=rate(len(passed),len({r['id'] for r in group})))

def chemistry(g):
    return dict(n=len(g),**{k:average(q[k] for q in g) for k in ('tanimoto','qed','sa')},
                **{k:sum(q[k] for q in g) for k in ('exact_2d','exact')})

def summarize(group,arm):
    k='v5' if arm=='v5' else 'bare'
    raw='v5_raw' if arm=='v5' else 'assembly_raw'
    result={}
    for name,column in [('base',raw),('W1',k)]:
        m=pass_count(group,lambda r:r[column]['success'])
        for metric in ('connected','physical'):
            m[metric]=sum(r[column][metric] for r in group)
            m[metric+'_rate']=rate(m[metric],len(group))
        result[name]=m
    if arm=='v5':
        result.update(chemistry=chemistry([v5props[key(r)]['full'] for r in group if r['v5']['connected']]),
                      separate_decoration=False,final=pass_count(group,lambda r:r['v5']['success']))
        return result
    scored=[r for r in group if r['scored']]
    same=[r for r in scored if r['bare']['reference_constitution']]
    result.update(scored=len(scored),topology_2d=len(same),topology_rate=rate(len(same),len(scored)),
        topology_rate_all=rate(len(same),len(group)),triggered=sum(r['trigger'] for r in group),
        adopted=sum(r['adopt'] for r in group),same_topology_pass3=len({r['id'] for r in same}))
    for mode in ('raw','gated'):
        s=pass_count(group,lambda r:r[mode]['e2e_success'])
        s['chemistry']=chemistry([r[mode] for r in scored if r[mode]['valid']])
        s['successful_chemistry']=chemistry([r[mode] for r in scored if r[mode]['e2e_success']])
        for metric in ['new_protein_clash','new_intra_clash','valid','attached','protein_clash','intra_clash','fallbacks']:
            s[metric]=sum(r[mode][metric] for r in scored)
        s['with_addition']=pass_count(group,lambda r:r[mode]['e2e_success'] and r[mode]['attached'])
        result[mode]=s
    return result

def failure(r):
    if not r['scored']:return [r['reason']]
    b=r['bare'];v=r['gated'];reasons=[]
    for metric in ['bad_length','bad_direction','pocket_clashes','nonbond_clashes']:
        if b[metric]:reasons.append(metric)
    if not b['region_ok']:reasons.append('region')
    if not v['valid']:reasons.append('chemistry')
    for metric in ['new_intra_clash','new_protein_clash']:
        if v[metric]:reasons.append(metric)
    if not v['e2e_success'] and not reasons:reasons.append('other_physical')
    return reasons

def rank_diagnosis(rec,bank):
    k=key(rec)
    c=logits[bank][k]
    graph=graphs[bank][str(rec['id'])]
    trees=graph['feasible']
    score=c['logit']
    raw=sampled[bank][k]['raw']
    edges=sorted(int(e) for e in json.loads(raw.get('output','{}')))
    out=dict(scored_edges=len(score) if score is not None else None,selected=edges,
             reference_edge_assignable=bool(trees),matches_reference=edges in trees,
             positive_reference_available=None,reference_bottleneck_logit=None,blocked=c['blocked'])
    if rec['N']==1:out.update(cause='single');return out
    if score is None:out.update(cause='incomplete');return out
    assert len(score)==len(graph['edge_atoms'])
    out.update(selected_scores=[score[e] for e in edges],positive_edges=sum(x>=0 for x in score))
    if not trees:
        out['cause']='missing_candidate_edge' if not graph['complete_pair_sets'] else 'joint_pattern_infeasible'
    else:
        best=max(trees,key=lambda t:min(score[e] for e in t))
        min_score=min(score[e] for e in best)
        out.update(positive_reference_available=min_score>=0,reference_bottleneck_logit=min_score,
                   best_min_logit_tree=best,best_min_logit_scores=[score[e] for e in best])
        if edges in trees:out['cause']='reference_endpoints'
        elif min_score<0:out['cause']='C0_threshold_blocks_all_reference_trees'
        else:out['cause']='other_edges_despite_feasible_nonnegative_reference'
    return out

def endpoint_change(k):
    # Both layouts have identical atom order. Edge indices differ across banks.
    chosen={}
    for bank in ('control','union'):
        edges=graphs[bank][str(k[0])]['edge_atoms']
        chosen[bank]={tuple(sorted(edges[e])) for e in attribution[bank][k]['selected']}
    available={tuple(sorted(e)) for e in graphs['control'][str(k[0])]['edge_atoms']}
    if chosen['union']-available:
        return 'uses_new_edge'
    return 'unchanged' if chosen['control']==chosen['union'] else 'changed_within_old_edges'

def groupset(ids):
    keys=[k for k in new if k[0] in ids]
    p=[old[k] for k in keys];q=[new[k] for k in keys]
    out=dict(ids=sorted(ids),complexes=len(ids),trajectories=len(keys),
             v6_1a=summarize(p,'v6_1a'),v6_2a=summarize(q,'v6_2a'))
    if all(r['panel']=='subset' for r in q):
        out['v5']=summarize(q,'v5')
    for tag,fn in [('gated',lambda x:x['gated']['e2e_success']),('raw',lambda x:x['raw']['e2e_success']),
                   ('topology',lambda x:x['bare'].get('reference_constitution',0))]:
        gains=[k for k in keys if not fn(old[k]) and fn(new[k])]
        losses=[k for k in keys if fn(old[k]) and not fn(new[k])]
        plus=[i for i in sorted(ids) if not any(fn(u) for u in p if u['id']==i) and any(fn(u) for u in q if u['id']==i)]
        minus=[i for i in sorted(ids) if any(fn(u) for u in p if u['id']==i) and not any(fn(u) for u in q if u['id']==i)]
        out['flips_'+tag]=dict(gained=gains,lost=losses,pass3_gained=plus,pass3_lost=minus)
    overlap=[k for k in keys if old[k]['scored'] and new[k]['scored']]
    d=dict(n=len(overlap))
    for label,data in [('v6_1a',old),('v6_2a',new)]:
        d[label]=dict(correct=sum(data[k]['bare']['reference_constitution'] for k in overlap),
                       **chemistry([data[k]['gated'] for k in overlap if data[k]['gated']['valid']]))
    out['both_scored']=d
    if 'v5' in out:
        shared=[k for k in overlap if new[k]['v5']['connected']]
        out['all_three_scored']=dict(n=len(shared),v5=chemistry([v5props[k]['full'] for k in shared]),
            v6_1a=chemistry([old[k]['gated'] for k in shared]),v6_2a=chemistry([new[k]['gated'] for k in shared]))
    for bank in ('control','union'):
        out['C0_'+bank]=dict(Counter(attribution[bank][k]['cause'] for k in keys))
    changes={}
    for state in ['unchanged','changed_within_old_edges','uses_new_edge']:
        subset=[k for k in keys if endpoint_change(k)==state]
        changes[state]=dict(n=len(subset),**{
            name:dict(connected=sum(t[k]['bare']['connected'] for k in subset),
                      success=sum(t[k]['bare']['success'] for k in subset),
                      correct=sum(t[k]['bare'].get('reference_constitution',0) for k in subset),
                      raw=sum(t[k]['raw']['e2e_success'] for k in subset),
                      gated=sum(t[k]['gated']['e2e_success'] for k in subset))
            for name,t in [('v6_1a',old),('v6_2a',new)]},
            gains=sum(k in out['flips_gated']['gained'] for k in subset),
            losses=sum(k in out['flips_gated']['lost'] for k in subset))
    out['paired_endpoint_changes']=changes
    out['gated_loss_reasons']=dict(Counter(','.join(failure(new[k])) for k in out['flips_gated']['lost']))
    return out

def exports():
    stored=pickle.load((R/'tmp/structures.pkl').open('rb'))
    newly=[k for k in new if new[k]['gated']['e2e_success'] and not old[k]['gated']['e2e_success']]
    primary={0:0,3:1,41:2}
    def sortkey(k):
        i=k[0]
        gained=not any(old[key0]['gated']['e2e_success'] for key0 in old if key0[0]==i)
        return (primary.get(i,3 if gained else 4),int(reach[i]['old_true_tree_assignable']),int(not new[k]['gated']['attached']),i,k[1])
    chosen=[]
    for k in sorted(newly,key=sortkey):
        if k[0] not in [x[0] for x in chosen]:chosen.append(k)
        if len(chosen)==8:break
    exp=[]
    for k in chosen:
        i,seed=k;folder=R/'cases'/f'{i:02d}_{seed}'
        folder.mkdir(exist_ok=True)
        for tag,mol in zip(['bare_assembled','e2e_decorated','reference'],stored[k],strict=True):
            m=Chem.Mol(mol)
            before=Chem.MolToSmiles(m)
            if tag=='bare_assembled':Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
            m.SetProp('_Name',f'CrossDocked_{i}_{seed}_{tag}')
            fp=folder/(tag+'.sdf')
            with Chem.SDWriter(str(fp)) as w:w.write(m)
            reread,=list(Chem.SDMolSupplier(str(fp),removeHs=False,sanitize=True,strictParsing=True))
            assert reread is not None and reread.GetConformer().Is3D()
            assert Chem.MolToSmiles(m)==Chem.MolToSmiles(reread),(k,tag)
            assert [a.GetAtomicNum() for a in m.GetAtoms()]==[a.GetAtomicNum() for a in reread.GetAtoms()]
            err=float(np.linalg.norm(m.GetConformer().GetPositions()-reread.GetConformer().GetPositions(),axis=1).max())
            assert err<1e-3
            exp.append(dict(id=i,seed=seed,panel=new[k]['panel'],path=str(fp.relative_to(R)),max_A=err,atoms=m.GetNumAtoms(),
                            export_stereo_updated=int(before!=Chem.MolToSmiles(m)),old_failure=','.join(failure(old[k])),
                            added=new[k]['gated']['attached'],exact=new[k]['gated']['exact'],sha256=sha(fp)))
    table(R/'cases/index.csv',exp,['id','seed','panel','path','max_A','atoms','export_stereo_updated','old_failure','added','exact','sha256'])
    return dict(reversals=len(newly),chosen=chosen,files=len(exp),max_A=max([r['max_A'] for r in exp],default=None))

def load():
    global old,new,v5props,graphs,logits,sampled,attribution,reach
    old=keyed(read(OLD/'E2E_TRAJECTORIES.json')['trajectories'])
    new=keyed(read(R/'E2E_TRAJECTORIES.json')['trajectories'])
    v5props=keyed(read(OLD/'PAIRED_CHEMISTRY.json')['records'])
    assert list(old)==list(new) and len(new)==147
    reach={int(r['id']):r for r in rows(R/'reachability_compare.csv')}
    graphs={k:read(R/('LINK_DIAGNOSTICS_'+k+'.json')) for k in ['control','union']}
    logits={k:keyed(read(R/('C0_'+k+'.json'))) for k in graphs}
    sampled=dict(control=keyed(read(R/'ASSEMBLY_control.json')),union=keyed(read(R/'ASSEMBLY.json')))
    attribution={b:{k:rank_diagnosis(q,b) for k,q in new.items()} for b in graphs}

def main():
    load()
    oracle={int(i):v for i,v in read(R/'TRUE_BARE_CONTROL.json').items()}
    meta=read(R/'TEMPLATE_MAPPING.json')
    mapping={v['id']:v for v in meta['summary']}
    inventory={v['key']:v for v in rows(R/'bank_by_core.csv')}
    sources=read(OLD/'TEMPLATE_MAPPING.json')['fragments']
    for items in sources.values():
        for item in items:
            inv=inventory[item['key']]
            item.update(old_ports=item['ports'],old_candidates=item['candidates'],
                        ports=int(inv['sites']),candidates=int(inv['directions']),
                        patterns=int(inv['patterns']),union_reference_row=int(inv['source_row']))
    meta.update(fragments=sources,note='method and donor refer to the paired v6-1a source. Coordinates match exactly. Counts without old_ refer to the new bank.')
    write(R/'TEMPLATE_MAPPING.json',meta)
    for panel in ['unlocked','subset']:
        records=[v for v in new.values() if v['panel']==panel]
        scores.json_csv(panel,records,oracle,mapping,meta['fragments'])
    u={i for i in reach if reach[i]['panel']=='unlocked'};s=set(reach)-u
    assert len(u)==7 and len(s)==42
    groups={'unlocked':u,'subset':s,'strict':{i for i in s if int(reach[i]['strict'])}}
    for tag in ['2-3','4-6','7+']:groups[tag]={i for i in s if scores.bucket(int(reach[i]['N']))==tag}
    for tag,old0,new0 in [('old_unreachable',0,None),('old_reachable',1,None),('recovered',0,1),('still_unreachable',0,0)]:
        groups[tag]={i for i in s if int(reach[i]['old_true_tree_assignable'])==old0 and
                      (new0 is None or int(reach[i]['union_true_tree_assignable'])==new0)}
    scopes={k:groupset(v) for k,v in groups.items()}
    by_id={i:groupset({i}) for i in sorted(u)}
    for i,item in by_id.items():
        item['reachability']=reach[i]
        item['union_failure_by_seed']={k[1]:failure(v) for k,v in new.items() if k[0]==i}
    packed=[];details=[]
    for k,h in new.items():
        r=dict(id=k[0],seed=k[1],panel=h['panel'],N=h['N'],strict=h['strict'],endpoint_change=endpoint_change(k))
        for tag,v in [('old',old[k]),('union',h)]:
            r[tag+'_failure']=','.join(failure(v))
            for f in ['connected','physical','success','reference_constitution']:
                r[tag+'_'+f]=v['bare'].get(f)
            for mode in ('raw','gated'):
                for f in ('e2e_success','attached','new_protein_clash','new_intra_clash','tanimoto','qed','sa','exact','exact_2d'):
                    r[tag+'_'+mode+'_'+f]=v[mode].get(f)
            r[tag+'_C0']=attribution['control' if tag=='old' else 'union'][k]['cause']
        for f in ['connected','physical','success']:r['v5_'+f]=h.get('v5',{}).get(f)
        for f in ('tanimoto','qed','sa','exact','exact_2d'):r['v5_'+f]=v5props.get(k,{}).get('full',{}).get(f)
        packed.append(r)
        details.append(dict(id=k[0],seed=k[1],control=attribution['control'][k],union=attribution['union'][k]))
    table(R/'paired_147.csv',packed)
    write(R/'C0_ENDPOINT_AUDIT.json',details)
    timing={}
    for tag in ['control','union']:
        t=read(R/('TIMING_'+tag+'.json'))
        timing[tag]={k:v for k,v in t.items() if k!='batches'}
        timing[tag]['mean_dp_ms']=1000*t['dp_s']/147
        timing[tag]['dp_wall_fraction']=t['dp_s']/t['wall_s']
    for metric in ['wall_s','mean_s','dp_s','open_decode_s','dp_calls']:
        a,b=(timing[x][metric] for x in ['control','union'])
        timing[metric]=dict(delta=b-a,ratio=b/a)
    result=dict(groups=scopes,unlocked_ids=by_id,timing=timing,cases=exports(),
        definitions=dict(scored='connected, valid bare outputs',pass3='at least one success by official complex ID',
          e2e_success='bare success and valid and all nonbonded distances pass',
          C0='terminal open-tree endpoint selection before W1, feasible over all within-body stereochemical symmetries',
          v5='single-stage archived assembly with known decorations; no decoration inference'))
    write(R/'PAIRED_COMPARE_V6_1A_VS_V6_2A.json',result)
    print('cases',result['cases'])
if __name__=='__main__':main()
