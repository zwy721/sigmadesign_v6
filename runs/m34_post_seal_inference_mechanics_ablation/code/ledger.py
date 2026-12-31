"""Post-seal joins; use m32 indices, not headless score lookups."""
from safety import *
from statistics34 import *
from collections import Counter,defaultdict
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
CFG=read(manifest(M,'CONFIG.json'))
TESTS=read(manifest(M,'PB22_AUDIT.json'))['tests']
METRICS=['score','min','dock','QED','SA','heavy','molecule_novel','scaffold_novel']
def cdrow(arm,i,data,sc,flags):
    n=i//10
    ok=int(float(data['success']))
    strict=int(float(data['strict']))
    fail=data['failure']
    t=flags if ok else dict.fromkeys(TESTS)
    check(len(t)==22 and set(t)==set(TESTS),'PB22 row')
    pb=int(all(t.values())) if ok else None
    r=dict(arm=arm,id=n,slot=i,seed=CFG['seeds'][i%10],pocket=CFG['pockets'][n]['pocket'],
        in_strict=int(n in CFG['panels']['strict']),in_missing23=int(n in CFG['panels']['missing23']),
        success=ok,strict=strict,PB22_e2e=int(bool(pb)),strict_PB22=int(bool(pb) and strict),
        PB22=pb,missing22=int(ok and None in t.values()),failure=fail,
        escaped=int(not ok and 'escaped' in fail.split('|')),bad_direction=int(not ok and 'bad_direction' in fail.split('|')))
    for k in METRICS:r[k]=float(sc[k]) if ok and sc.get(k) not in ('',None) else None
    r['SA_norm']=(10-r['SA'])/9 if r['SA'] is not None else None
    for k in ['edited','tried','added']:r[k]=int(float(data[k])) if data.get(k) not in ('',None) else None
    for k in ['internal_steric_clash','minimum_distance_to_protein','non-aromatic_ring_non-flatness','internal_energy']:
        r[k+'_fail']=int(t[k]==0) if ok else None
    r['internal_energy_missing']=int(t['internal_energy'] is None) if ok else None
    r.update({k:t[k] for k in TESTS})
    return r
def history():
    ref=[]
    for root,slots,src,pb,arms in [(M,'SLOTS_CD100.csv',M,'PB22_CD100.csv',{'B_B1_A3_D2','C_B1_A3_D2'}),
                (PRIOR,'SLOTS.csv',FULL,'PB_SLOTS.csv',{'B_M25_A3_D2','C_M25_A3_D2','v7-final'})]:
        index={}
        with manifest(src,pb).open() as f:
            for x in csv.DictReader(f):
                if x['arm'] in arms:
                    index[x['arm'],int(x['slot'])]={k:{'1':1,'True':1,'0':0,'False':0,'':None}[x[k]] for k in TESTS}
        with manifest(root,slots).open() as f:
            for x in csv.DictReader(f):
                if x['arm'] not in arms:continue
                a,i=x['arm'],int(x['slot'])
                r=cdrow(a,i,x,x,index.pop((a,i),None))
                check(r['seed']==int(x['seed']) and r['id']==int(x['id']),'pair')
                if root==M:check(int(x['PB22_e2e'])==r['PB22_e2e'],'archive endpoint')
                ref.append(dict(r,world_sha256=x.get('world_sha256'),input_bag=x.get('input_bag')))
        check(not index,'archive coverage')
    check(len(ref)==5000,'archive denominator')
    return ref

def new_cd(i,checks):
    lock=read(BL/'queue/cd'/f'{i}.json')
    r=lock['job']
    d=CD/'slots'/r['panel']/str(r['slot'])/'summary.json'
    fixed(d,lock['output'])
    x=read(d)
    v=read(EV/'cdslots'/f'{i}.json')
    check(x['job']==r and v['seal']==lock['output'] and not v['geometry']['added_conflict'],'CD seal/geometry')
    row=x['row']
    out=row['output']
    sc=v['score'] or {}
    if out['success']:
        check(sc['world']==x['world'],'world')
        if sc['missing']:
            check(sc['repeat'] is not None,'missing repeat')
            checks['pb22_missing_rechecks']+=1
            checks['repeat_differences']+=int(sc['repeat']!=sc['tests'])
        check((sc['reason']=='NA24')==(r['id']==24),'NA receptor')
        if sc['dock'] is None:checks['Vina_missing_'+sc['reason']]+=1
    vals=dict(out,failure='|'.join(out['failure']),edited=row['edited'],tried=row['tried'])
    result=cdrow(r['arm'],r['slot'],vals,sc,sc.get('tests'))
    result.update(world_sha256=x['world'],input_bag=' '.join(map(str,r['bag'])),final_bag=' '.join(map(str,row['bag'])),
        initial=r['initial'],main_terminal=r['terminal'],terminal=row['terminal'],main_sha=r['files']['json'],
        rollback_veto=int(row['reason']=='extra_clash_pairs'),edit_reason=row['reason'],vina_reason=sc.get('reason'),
        **v['geometry'])
    check(len(x['paths'])==1+int(row['tried']),'branch')
    for j,name in enumerate(['common','edit']):
        path=x['paths'][j] if j<len(x['paths']) else {}
        kind=path.get('kind')
        result[name+'_native']=int(kind=='native')
        result[name+'_split']=int(kind=='split')
        if not path:continue
        check(path['main']['steps']==(11 if j else 17),'MAIN')
        if j==0:check(path['main']['hash']==r['files']['json'] and path['reused_main'],'cache')
        rule=('ineligible' if not path['eligible'] else 'native' if not path['raw_success'] else
              'split' if j or path['raw_risk']['E_total']>0 else 'none')
        check(kind==rule and bool(path['w'])==(kind in ['native','split']),'routing')
        check(path['bare_success']>=path['raw_success'],'protected success')
        result[name+'_clash_pairs']=path['selected_risk']['clash_pairs']
        checks[name+'_'+kind]+=1
        if path['w']:
            w=path['w']
            check(w['steps']==9 and w['initial']==path['main']['terminal'],'W')
            for k in ['dT_bound_A','dR_bound_rad','residual','peak_over_cap']:checks[k]=max(checks[k],w[k])
            check(w['dT_bound_A']<=.2 and w['dR_bound_rad']<=.12 and w['residual']<1e-5 and w['peak_over_cap']<=2,'limits')
    if row['edited'] and row['before_pass']:check(result['edit_clash_pairs']<=result['common_clash_pairs'],'rollback')
    return result

def archive_pb():
    fixed(P/'redock.json',read(manifest(M,'PB_SCORE_AUDIT.json'))['scores_sha'])
    src=defaultdict(list)
    for x in read(P/'redock.json'):src[x['model'],x['id']].append(x)
    check(len(src)==614 and all([x['seed'] for x in v]==list(range(20)) for v in src.values()),'PB archive')
    return src

def pbrow(r,mode,label,x,q,pool,pure,guard,tests):
    t=q['checks']
    check(len(t)==27 and None not in t.values(),'PB27')
    def failure(typ):return int(any(not v for k,v in t.items() if k.endswith('_to_'+typ+'_cofactors') or k=='volume_overlap_with_'+typ+'_cofactors'))
    return dict(id=r['id'],band=r['band'],k=r['k'],overlap=int(r['overlap']),modified=r['modified'],
        mode=mode,method=label,source=x['source'],seed=x['seed'],pool_size=len(pool),fallback=int(guard.get('rollback',False)),
        max_base=guard.get('max_base'),max_repel=guard.get('max_repel'),sha=x['sha'],energy=x['energy'],p5=x['p5'],
        p7=x.get('p7'),p10=x.get('p10'),score5=x.get('score5'),score7=x.get('score'),score10=x.get('score10'),
        valid_27=int(all(t.values())),rmsd_A=q['rmsd'],hit=q['hit'],joint=q['joint'],
        oracle_hit=max(z['hit'] for z in pool),oracle_joint=max(z['joint'] for z in pool),oracle_min_A=min(z['rmsd'] for z in pool),
        pool_oracle_hit=max(z['hit'] for z in pure),pool_oracle_joint=max(z['joint'] for z in pure),
        organic_fail=failure('organic'),inorganic_fail=failure('inorganic'),
        organic_distance_fail=int(not t['minimum_distance_to_organic_cofactors']),
        inorganic_distance_fail=int(not t['minimum_distance_to_inorganic_cofactors']),
        **{name:int(t[name]) for name in tests})

def pbcase(r,src,checks,tests):
    k=r['id']
    dest=SEAL/(k+'.json')
    seal=read(dest)
    sh=sha(dest)
    records={}
    measured={}
    for a in ('base','repel'):
        for s in range(40):
            d=BL/'rank'/a/k/str(s)
            u=records[a,s]=read(d/'blind.json')
            predfile=pred(k,s,a)
            gen=read(predfile/'pred.json')
            fixed(predfile/'pred.sdf',gen['sha'])
            check(gen['sha']==u['raw']['sha'],'generation binding')
            if a=='repel':
                check(gen['prior_sha']==read(pred(k,s,'base')/'pred.json')['prior_sha'],'identical prior')
                checks['paired_priors']+=1
                stats=gen['stats']
                for name in stats:checks[name]=max(checks[name],stats[name])
                check(stats['active_steps']==25 and stats['delta_COM_A']<=.12 and stats['delta_T_A']<=.12 and
                      stats['omega_rad']<=.06 and stats['intra_residual']<1e-4,'EDM limits')
            fixed(d/'perm.json',u['perm_sha'])
            perm=read(d/'perm.json')
            check(sorted(perm['perm'])==list(range(len(perm['tags']))) and u['error']==perm['max_error']<.001,'permutation')
            checks['max_perm_error']=max(checks['max_perm_error'],u['error'])
            fixed(d/'min.sdf',u['min']['sha'])
            check(u['orig_key']==u['min_key'] and u['orig_key'],'InChIKey')
            if u.get('identity_recovery'):
                fixed(d/'reroot.pdbqt',perm['pdbqt'])
                fixed(d/'rejected_min.pdbqt',u['identity_recovery']['failed_sha'])
                checks['identity_recovery']+=1
            back=Chem.MolFromMolBlock((d/'min.sdf').read_text(),sanitize=False,removeHs=False)
            check(Chem.MolToInchiKey(back)==u['orig_key'],'serialized key')
            checks['serialized_identity_matches']+=1
            checks['InChIKey_matches']+=1
            checks['autobox_even_voxel_retries']+=int(u.get('even_voxels',False))
            v=read(EV/'pb'/k/a/f'{s}.json')
            check(v['seal']==sh and v['initial']>.1,'blind first')
            checks['min_initial_A']=min(checks.get('min_initial_A',1e6),v['initial'])
            checks['evaluation_job_seconds']+=v['seconds']
            for mode in ('raw','min'):
                q=measured[mode,a,s]=v[mode]
                blind=u[mode]
                check(v.get('screen_version')==2 and (not q['checks'] or len(q['checks'])==27),'RMSD and schema')
                if q['top'] and (u.get('identity_recovery') or u.get('even_voxels')) and mode=='min':
                    checks['recovered_top1']+=1
                check(q['sha']==blind['sha'] and len(blind['flags'])==10,'blind ID')
                for count in [5,7,10]:
                    p=sum(blind['flags'][:count])/count
                    e=blind['energy']
                    check(p==blind['p'+str(count)] and blind['score' if count==7 else 'score'+str(count)]==(-e*p**4 if e<0 else -e-1000*(1-p**4)),'blind score')
                check(q['hit']==int(q['rmsd']<2.) and q['joint']==int(q['hit'] and all(q['checks'].values())),'joint')
                check(not q['top'] or q['full'],'top1')
                check(not q['hit'] or q['checks'] is not None,'oracle')
                for name,flag in dict(candidates=True,full27=q['checks'] is not None,top1=q['top'],hits=q['hit'],
                                      fresh=q['full'],archive=q['cached'],top1_missing=q['top'] and None in q['checks'].values(),
                                      hit_missing=q['hit'] and None in q['checks'].values()).items():
                    checks[mode+'_'+name]+=int(flag)
                if q['cached']:
                    old=src['B1',k][s]
                    check(old['pred']==blind['sha'] and old['prior']==gen['prior_sha'],'cached identity')
                    checks['energy_differences']+=int(old['vinardo']!=blind['energy'])
                    checks['p5_differences']+=int(old['pb5']!=blind['p5'])
    check(digest(list(records.values()))==seal['candidates_sha256'],'pool integrity')
    rows=[]
    for tag,label in [('B1','B1_G2'),('orig','Orig_G1')]:
        pool=src[tag,k]
        x=max(pool,key=lambda v:v['rank'])
        rows.append(pbrow(r,'archive',label,dict(source=tag,seed=x['seed'],energy=x['vinardo'],p5=x['pb5'],sha=x['pred']),
            dict(x,checks={t:x['checks'][t] for t in tests}),pool,pool,{},tests))
    for mode in ('raw','min'):
        choices=seal['choices'][mode]
        for name,x in choices['picks'].items():
            n=40 if 'N40' in name or name.startswith('Arm3') else 20
            arm=x['source']
            key='old5' if name=='Arm0' else 'score5' if name.endswith('monotone') else 'score' if ('PB7' in name or name=='Arm1a') else 'score10'
            base='repel' if name.startswith(('Arm2','Arm3')) else 'base'
            guard=choices['guards'].get(name,{})
            if guard:
                score='p7' if key=='score' else 'p10'
                a,b=[max(records[t,j][mode][score] for j in range(n)) for t in ('base','repel')]
                check(guard==dict(max_base=a,max_repel=b,rollback=b<a),'guard')
            check(arm==('base' if guard.get('rollback') else base),'source')
            check(x==max((records[arm,s][mode] for s in range(n)),key=lambda y:y[key]),'top1')
            q=measured[mode,arm,x['seed']]
            check(q['top'] and q['full'],'complete top1')
            pool=[measured[mode,arm,s] for s in range(n)]
            pure=[measured[mode,base,s] for s in range(n)]
            rows.append(pbrow(r,mode,name,x,q,pool,pure,guard,tests))
    return rows
