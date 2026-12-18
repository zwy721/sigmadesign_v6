"""Offline checks for the official paired comparison. Standard library only."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def check(ok,label):
    if not ok:
        raise ValueError(label)


def load(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def rows(name):
    with (ROOT/name).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def check_archive():
    files=(ROOT/'ARTIFACTS.sha256').read_text(encoding='utf-8').splitlines()
    for row in files:
        h,f=row.split('  ',1)
        check(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f)
    def validate(obj):
        if isinstance(obj,dict):
            for val in obj.values():
                validate(val)
        if isinstance(obj,list):
            for val in obj:
                validate(val)
        if isinstance(obj,float):
            check(math.isfinite(obj),'nonfinite')
    results=load('RESULTS_PK.json')
    validate(results)
    check(load('UNIT_TESTS.json')['passed'],'unit tests')
    device=load('DEVICE.json')
    check(device['runtime_checked'] and device['index']==4 and device['visible_count']==1,'GPU')
    if 'uuid' in device:
        check(device['uuid']=='GPU-'+device['torch_uuid'].removeprefix('GPU-'),'UUID')
    else:
        check(device['uuid_matched'] is True,'published UUID check')
    check(not device['cudnn_tf32'] and not device['matmul_tf32'] and device['training_steps']==0,'precision')
    check(load('INFERENCE_DONE.json')['assembled']==441,'completed')
    check(load('INPUT_LOCK.json')==results['inputs'],'weight lock')
    cases={int(r['id']):r for r in rows('EXPOSURE_49.csv')}
    check(len(cases)==49 and len({r['parent'] for r in cases.values()})==48,'parent clusters')
    strict={i for i,v in cases.items() if all(int(v[k]) for k in ['c0_strict','c1b_strict','armA_strict'])}
    check(strict=={0,16,41,53,54,57,70,72,73,75,79,82},'common strict split')
    for v in cases.values():
        check(not any(int(v[k]) for k in ['cd_exact_parent','cd_alias_parent','geom_parent_inchi14']),'parent overlap')
    for group in ('armA','cd'):
        for kind,n in [('nonstereo',13),('inchi14',14)]:
            matched=[{i for i,v in cases.items() if int(v[group+'_'+kind+'_'+k])} for k in ('train','drawn')]
            check(matched[0]==matched[1] and len(matched[0])==n,'training exposure')
    truths=load('TRUTH_ARMA.json')
    check(set(map(int,truths))==set(cases),'true bare controls')
    for t in truths.values():
        check(not t['chiral_nonzero'] and not t['occupied_edits'],'truth inputs')
        for mode in ('raw','gated'):
            check(all(e[0] not in t['occupied'] for e in t[mode]['edits']),'truth edits')
    seeds=(14317,28109,46703)
    prior={(int(r['id']),int(r['seed'])):r['prior'] for r in rows('PRIORS.csv')}
    check(set(prior)=={(i,s) for i in cases for s in seeds},'147 priors')
    check(len(set(prior.values()))==147,'unique priors')
    panel={}
    for r in rows('TRAJECTORIES.csv'):
        k=(int(r['id']),int(r['seed']))
        check(r['prior']==prior[k] and r['parent']==cases[k[0]]['parent'],'trajectory key')
        layer=panel.setdefault(r['arm'],{})
        check(k not in layer,'duplicate key')
        layer[k]=r
    for a,m in panel.items():
        check(len(m)==(126 if a=='v5' else 147),a)
    reach={int(v['id']):v for v in rows('REACHABILITY.csv')}
    check(set(reach)==set(cases),'static panel')
    for i,x in reach.items():
        check(int(x['both_strict'])==(i in strict) and x['N']==cases[i]['N'],'static split')
        for a in ('C0','C1b','Hybrid'):
            for field in ('success','topology','success_topology'):
                check(sum(int(panel[a][i,s][field]) for s in seeds)==int(x[a+'_'+field]),'static '+field)
    for label,subset in results['reference_support']['groups'].items():
        group,tag=label.rsplit('_',1)
        ids={i for i in results['groups'][group]['ids'] if int(reach[i]['tree_assignable'])==(tag=='feasible')}
        check(set(subset['ids'])==ids and subset['n']==3*len(ids),'static support')
        for name,value in subset.items():
            if name not in ('ids','n'):
                check(sum(int(reach[i][name]) for i in ids)==value,name)
    for a,run in results['method']['arms'].items():
        m=panel[a]
        if a!='Reuse':
            asm=load('ASSEMBLY_'+run+'.json')
            check(len(asm)==147,a)
            for row in asm:
                k=row['id'],row['seed']
                x,y=row['raw'],row['suffix']
                check(x['init']==prior[k],'prior '+a)
                check(bool(y)==bool(row['trigger'])==bool(x.get('eligible') and not x['success']),'W1 trigger')
                if y:
                    check(y['init']==x['terminal'],'W1 continuation')
                    def distance(v):
                        return float('inf') if v.get('min_nonbond_A') is None else v['min_nonbond_A']
                    check(bool(row['adopt'])==bool(y['complete'] and (y['success'] or distance(y)>distance(x))),'W1 adoption')
                check(row['gated']==(y if row['adopt'] else x),'W1')
                check(row['gated'].get('terminal','')==m[k]['terminal'],a)
        else:
            for k,x in m.items():
                for metric in ('terminal','output_hash','connected','physical','success','topology','scored'):
                    check(x[metric]==panel['v6-1a'][k][metric],'reuse '+metric)
        recs=load('E2E_'+run+'.json')
        check(len(recs)==147,a)
        for r in recs:
            k=r['id'],r['seed']
            check(r['scored']==int(m[k]['scored']),'scored')
            if not r['scored']:
                continue
            occupied={u for pair in r['ports'] for u in pair['atoms']}
            check(occupied==set(r['occupied']) and not r['chiral_nonzero'] and not r['occupied_edits'],'ports')
            for tag in ('raw','gated'):
                d=r[tag]
                check(not any(q[0] in occupied for q in d['edits']),'blocked edit')
                check(sum(q[3]!=0 for q in d['edits'])==d['attached'],'attachment')
                check(sum(q[2]!=q[3] for q in d['edits'])==d['fallbacks'],'fallback')
                check(d['e2e_success']==int(m[k]['success'])*d['physical_final'],'end-to-end')
                check(d['e2e_success']==int(m[k][tag+'_e2e_success']),'ledger')
            check(not r['gated']['new_protein_clash'] and not r['gated']['new_intra_clash'],'gated')
    for name,group in results['groups'].items():
        keys=[(i,s) for i in group['ids'] for s in seeds]
        check(len(keys)==group['n'],'n')
        for a,summary in group['models'].items():
            subset=[panel[a][k] for k in keys]
            for metric in ('connected','physical','success','topology','success_topology','scored','trigger','adopt'):
                if metric in summary:
                    check(sum(int(x[metric]) for x in subset)==summary[metric],(a,metric))
            for mode in ('raw','gated'):
                if mode not in summary:
                    continue
                for metric in ('valid','e2e_success','strict','exact','exact_2d','attached','new_protein_clash','new_intra_clash','fallbacks'):
                    if metric in summary[mode]:
                        check(sum(int(x[mode+'_'+metric] or 0) for x in subset)==summary[mode][metric],metric)
                check(len({x['id'] for x in subset if int(x[mode+'_e2e_success'])})==summary[mode]['pass3'],'pass3')
        for ab,record in group['paired'].items():
            for metric in ('success','gated_e2e_success','topology','gated_strict'):
                if metric not in record:
                    continue
                q=record[metric]
                a,b=next((a,b) for a in panel for b in panel if a+'-'+b==ab)
                delta=[int(panel[a][k][metric])-int(panel[b][k][metric]) for k in keys]
                check([delta.count(i) for i in (1,-1,0)]==[q['wins'],q['losses'],q['ties']],(name,ab,metric))
                check(abs(q['delta']-sum(delta)/len(delta))<1e-12,metric)
                check(q['CI95'][0]<=q['CI95'][1] and q['valid_replicates']==20000,metric)
    examples=rows('cases/index.csv')
    check(len(examples)<=8 and len(examples)*3==results['cases']['files']==len(list((ROOT/'cases').glob('*/*.sdf'))),'SDF files')
    for x in examples:
        for role in ('bare_assembled','e2e_decorated','reference'):
            p=ROOT/'cases'/x['folder']/(role+'.sdf')
            check(p.read_text().count('$$$$')==1 and float(x[role+'_error_A'])<.001,role)
    print(f'OK: {len(files)} hashed files, 147 priors, 441 sampled + 147 reused, {len(examples)*3} SDFs.')

if __name__=='__main__':
    check_archive()
