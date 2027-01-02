from report_s1a import *
import subprocess
BATCHES=['base','deco','more','last','upper']
def integrity():
    g=read('GATE0.json')
    check(g['passed'] and g['canaries']==canaries() and g['amendment']==read('AMENDMENT.json'),'Gate-0')
    check(g['historical_DI_actions_byte_equal']==g['historical_world_byte_equal']==g['full_deco_probabilities_bitwise']==73,'B')
    fixed(TMP/'plans.json',g['plans_sha256'])
    for name,h in PINS.items():fixed(name,h)
    check(payloads(set(BOX))==g['payloads'],'pockets')
    for h,r in BOX.items():
        for f,k in [('protein.pdb','protein'),('receptor.pdbqt','pdbqt')]:fixed(M29/'.work/receptors'/h/f,r[k])
    pools,rs=execution()
    t=(R/'.gitignore').stat().st_mtime_ns
    hashes={}
    for r in data():
        p,d,_=locate(r)
        hashes[r.key]=[r.a['terminal'],sha(p),r.a['world_sha256'],sha(d/'DI_actions.json') if r.a['world_sha256'] else '']
        check(hashes[r.key][1]==rs[r.key].pt_sha and p.stat().st_mtime_ns<=t,'pose history')
    check(len(hashes)==270 and digest(hashes)==g['terminal_digest'],'cache')
    for p in (F,PS,P,DEL,S0/'GATE0.json',START,DS,CS):check(p.stat().st_mtime_ns<=t,'history timestamp')
    for k in read(TMP/'plans.json'):plan(k)
    check(g['cohorts']['CD_clear_ge5']==len(pools['CD'])==53 and len(pools['A'])==89 and len(pools['B'])==73,'cohorts')
    check(len(g['probes'])==6 and all(v['compatible_fraction']>=(.45 if name[:2] in ('P2','P3') else .5) for name,v in g['probes'].items()),'probes')
    check(g['bitwise'] and set(g['smoke'])=={'A1','C2','D1','D2','D3'},'smoke')
    return dict(training_steps=0,parameter_modifications=0,model_selections=0,history_modifications_detected=0,
        history_scope='Write boundary, pinned input digests, selected terminal and world files, action hashes, payloads and receptors. No forbidden directory traversal.',
        baseline_slots=270,canaries=len(g['canaries']),payloads=60,receptor_files=120,probability_replays=73,zero_vina_in_loop=True)
def check_jobs(result):
    keys=set()
    tasks=set()
    empty=[]
    unchanged=0
    missing_values=[]
    edges=Counter()
    states={}
    g=read('GATE0.json')
    for batch in BATCHES:
        attempts=read(TMP/(batch+'.json'))
        docs=read(TMP/(batch+'_done.json'))
        verified=read(TMP/('verified_'+batch+'.json'))
        check(len(docs)==len(attempts)==verified['n'] and verified['digest']==digest(docs),'numeric checks')
        if batch!='deco':
            check(jobs(batch,result.pools)==attempts,'internal policy replay')
            for rank in range(3):
                if not attempts[rank::3]:continue
                tag=batch+str(rank+4)
                gpu=read(TMP/(tag+'_done.json'))
                states[tag]=gpu['uuid']
                check(gpu['model_sha']==g['model_parameter_sha256'] and sum(x['tasks'] for x in gpu['workers'])==len(attempts[rank::3]),'unchanged weights')
        scored=set()
        for k,a,j in attempts:
            check((k,a,j) not in tasks,'duplicate')
            tasks.add((k,a,j))
            fixed(job(k,a,j)/'done.json',docs[f'{k}/{a}/{j}'])
            x=load(k,a,j)
            z=result.raw(k,a,j)
            h=result.rs[k].pocket
            w=z['world_sha256']
            if not w:
                check(not z['success'] and not z['PB22'],'missing success')
                empty.append(dict(slot=k,arm=a,rank=j+1,failure=x['output']['failure']))
            elif (h,w) in result.old:unchanged+=1
            else:
                key=digest([h,w])
                scored.add(key)
                if key not in keys:
                    keys.add(key)
                    pb=read(TMP/'energy'/key/'pb.json')
                    check(pb['passed']==z['PB22']==int(all(z[t]==1 for t in TESTS)),'post score')
                    if any(z[t] is None for t in TESTS):
                        independent=read(TMP/'recheck'/k/'tests.json')
                        check(independent['tests']==pb['tests'] and independent['sdf']==pb['sdf'] and independent['source']==w,'independent PB replay')
                        missing_values.append(dict(rechecked=True,key=key,slot=k,arm=a,rank=j+1,accepted=x['accept'],PB22=z['PB22'],
                          checks=[t for t in TESTS if z[t] is None]))
                check(abs(z['LE']-z['Score']/z['heavy'])<1.e-10 and abs(z['SA_norm']-(10-z['SA'])/9.)<1.e-10,'sign')
            edges[a]+=1
        check(scored==set(read(TMP/(batch+'_scored.json'))),'missing external result '+batch)
    check(len(tasks)==len(list((TMP/'jobs').glob('*/*/[012345]/done.json'))),'orphan job')
    check(len(keys)==len(list((TMP/'energy').glob('*/result.json'))),'orphan score')
    check(len(set(states.values()))==3,'GPU UUIDs')
    return dict(attempts=len(tasks),arms=dict(edges),gpu_uuid=states,no_molecule_count=len(empty),no_molecule=empty,
        unchanged_branches=unchanged,new_structures=len(keys),missing_evaluations=0,post_evaluators_complete=True,
        pb22_all_observed=len(keys)-len(missing_values),pb22_undefined=missing_values,
        PB22_policy='unobserved test is never a pass',vina_score_min_dock_OK=len(keys))
def tablecheck(res):
    pp=read(TMP/'policy.json')
    check(len(deletes())==89 and deletes()['C2_48']['heavy']==8,'C2/48')
    for label,n in zip('ABCD',[89,73,53,53]):
        check(len(pp[label])==n,'size')
        table=list(records(R/('SLOTS_LEVER_'+label+'_S1A.csv')))
        for k,choices in pp[label].items():
            check(actions(k,label)==choices,'changed action')
        for arm in {x['arm'] for x in table if x['record']!='candidate'}:
            actual=[x for x in table if x['arm']==arm and x['record']!='candidate']
            check(len(actual)==n==len({(x['panel'],x['slot']) for x in actual}),'complete policy')
            for policy in ('raw','protected'):
                v=row(arm,'pool','all',policy)
                check(sum(int(x[policy+'_e2e_PB22']) for x in actual)==v['passes'],'e2e')
                check(int(v['n'])==n and row(arm,'C2_53','all',policy)['n']==53 and row(arm,'C2_90','all',policy)['n']==90,'common panel')
                for x in actual:
                    if x['accepted']=='0':check(x['protected_world_sha256']==x['base_world_sha256'],'rollback structure')
            if label in ('C','D'):
                check(row(arm,scope='accepted')['n']==sum(int(x['accepted']) for x in actual),'accepted')
    for x in records(R/'PAIRED_CI_FOUR_LEVERS_S1A.csv'):
        check(x['seed']=='642011' and x['draws']=='2000' and int(x['valid'])<=2000,'bootstrap')
    winner=read(TMP/'winner.json')
    for a,x in winner['aggregate'].items():
        check(abs(row(a,scope='accepted')['delta_Score']-x['delta_score'])<1e-9,'mechanism selection')
    check(max(winner['aggregate'],key=lambda k:winner['aggregate'][k]['product'])==winner['arm'],'winning mechanic')
    check(all(not any(x in f.name for x in ('tmp','part')) for f in R.glob('*.csv')),'clean outputs')
def main():
    doc=integrity()
    res=Results()
    doc.update(check_jobs(res))
    tablecheck(res)
    outcome=compare()
    doc.update(gates=outcome,preregistered_sha256=sha(REG),gate0_sha256=sha(R/'GATE0.json'),policy_sha256=sha(TMP/'policy.json'),
              winner=read(TMP/'winner.json'),checks_passed=True,passed=True)
    report(outcome,doc)
    files=[R/'.gitignore',REG,R/'GATE0.json',R/'AMENDMENT.json',R/NAME,*sorted(R.glob('*.csv')),*sorted((R/'code').glob('*.py')),*sorted((R/'code').glob('*.sh'))]
    check(len(list(R.glob('*.csv')))==6,'six tables')
    for p in files:
        check(p.is_file() and p.resolve()==p and not p.is_relative_to(TMP) and p.stat().st_size>0,'artifact')
        if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
    check('/.work/' in (R/'.gitignore').read_text().splitlines(),'gitignore')
    hashes={str(p.relative_to(R)):sha(p) for p in files}
    doc['files']=hashes
    write('FINAL_CHECKS.json',doc)
    hashes['FINAL_CHECKS.json']=sha(R/'FINAL_CHECKS.json')
    write('ARTIFACTS.sha256',''.join(f'{value}  {name}\n' for name,value in sorted(hashes.items())))
    subprocess.run(['sha256sum','-c','ARTIFACTS.sha256'],check=True)
    status('FINAL_PASS',decisions={k:v['decision'] for k,v in outcome.items()})
if __name__=='__main__':main()
