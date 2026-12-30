"""Join C-mode generation and independent CPU measurements, then validate every route."""
from inputs_c import *
from tables_c import *
from check_geometry import inspect_world
from functools import lru_cache
import math
TESTS=read(B/'SCORING_PROTOCOL.json')['tests']
BOXES=read(B/'BOXES.json')
KEYS=ENERGY+CHEM+['inchi14','scaffold_sha','acyclic']
PEAKS=['residual','dT_bound_A','dR_bound_rad','peak_over_cap']
REPORT='REPORT_M33C_C_MODE_DEV_ZH.md'
MAIN='M2_OPEN_BASE'
W='M2_OPEN_W1_UNCOND'

@lru_cache(None)
def measurements(h,world):
    if not world:
        return dict(pb_evaluable=0,PB22=0,pb_missing='no_molecule',score_status='NA',dock_status='NA',
            **dict.fromkeys(TESTS+KEYS))
    d=TMP/'energy'/digest([h,world])
    pb=read(d/'pb.json')
    v=read(d/'result.json')
    check(pb['source']==world and pb['receptor']==BOXES[h]['protein'],'score ID')
    for name,checksum in v['hashes'].items():fixed(d/name,checksum)
    fixed(d/'raw.sdf',pb['sdf'])
    fixed(d/'mol.sdf',pb['ligand'])
    fixed(d/'receptor.pdbqt',BOXES[h]['pdbqt'])
    check(all(read(d/'score_plan.json')[k]==BOXES[h][k] for k in ['center','size']),'box drift')
    t=pb['tests']
    check(list(t)==TESTS and len(t)==22 and all(x in (1,0,None) for x in t.values()),'checks')
    check(pb['passed']==int(all(x==1 for x in t.values())),'missing PB')
    check(abs(pb['SA_norm']-(10-pb['SA'])/9)<1.e-9,'SA')
    values={k:(v if k in ENERGY else pb)[k] for k in KEYS}
    check(all(values[k] is None or math.isfinite(values[k]) for k in ENERGY+CHEM),'scores')
    return dict(pb_evaluable=1,PB22=pb['passed'],pb_missing='|'.join(k for k,x in t.items() if x is None),
                score_status=v['score_status'],dock_status=v['dock_status'],**t,**values)

def validate_paths(x,r):
    a=x['arm']
    branch_root=folder(r,a if x['reuse'] is None else x['reuse'])
    for idx,z in enumerate(x['paths']):
        check(z['rewind']==bool(idx) and z['main']['steps']==(11 if idx else 17),'MAIN length')
        path=branch_root/('edit_A3' if idx else 'common')
        home=folder(r,1)/'common' if z['reused_main'] else path
        fixed(home/(MAIN+'.json'),z['main']['hash'])
        w=z['w']
        check((path/(W+'.json')).exists()==bool(w),'one suffix')
        if w:
            fixed(path/(W+'.json'),w['hash'])
            check(w['steps']==9 and w['initial']==z['main']['terminal'],'W length')
            check(w['peak_over_cap']<=2. and w['dT_bound_A']<=.20 and w['dR_bound_rad']<=.12 and w['residual']<1.e-5,'bounds')
        check(z['bare_success']>=z['raw_success'],'protect raw')
        if a<2:continue
        expected=('ineligible' if not z['eligible'] else 'native' if not z['raw_success'] else
                  'split' if idx or z['raw_risk']['E_total']>0 else 'none')
        check(expected==z['kind'] and bool(w)==(expected in ('split','native')),'production route')
        if z['raw_success']:
            key=lambda q:(q['clash_pairs'],q['E_total'])
            use=bool(z['w_success'] and key(z['w_risk'])<key(z['raw_risk']))
            check(use==(z['selected']==W),'risk comparator')
        elif z['w_success']:check(z['selected']==W,'rescue')
    row=x['row']
    if row['tried']:
        check(len(x['paths'])==2 and x['editor']['before']>=.79,'editor threshold')
    if row['edited']:
        check(row['output']['success'] and row['main_steps']==11 and row['suffix_steps']==9,'accepted edit')
        if a>=2 and row['before_pass']:
            check(row['risk']['clash_pairs']<=x['paths'][0]['selected_risk']['clash_pairs'],'clash rollback')
    check(not row['before_pass'] or row['output']['success'],'success regression')

def flatten(r,a,history):
    x=read(folder(r,a)/'summary.json')
    check((x['pocket'],x['seed'],x['slot'],x['arm'])==(r['pocket'],r['seed'],r['slot'],a),'slot')
    proposals={j:read(prop(r,j)) for j in [0,1,3]}
    proposal=proposals[{2:1,4:0}.get(a,a)]
    bag=x['initial_bag']
    check(bag==proposal['bag'] and x['proposal_sha']==digest(proposal),'proposal drift')
    row=x['row']
    out=row['output']
    validate_paths(x,r)
    check(out['strict']==int(out['success'] and out['added']>0),'strict pass')
    for f in row['files'].values():fixed(TMP/f['path'],f['sha256'])
    check(x['world_sha256']==row['files'].get('full',{}).get('sha256','') and (not out['success'] or x['world_sha256']),'world identity')
    if a==0:
        past=history[r['slot']]
        check(bag==past['initial_bag'] and x['attempts']==past['attempts'],'C0 proposal')
        check(row['terminal']==past['terminal'] and row['initial']==past['initial'] and
              x['world_sha256']==past['files'].get('full',{}).get('sha256','') and
              out==past['output'] and row['edited']==past['edited'],'C0 terminal replay')
    if a==2 and bag:
        other=read(folder(r,1)/'summary.json')
        check(x['paths'][0]['reused_main'] and x['paths'][0]['main']==other['paths'][0]['main'],'C2 sharing')
    if x['reuse'] is not None:
        other=read(folder(r,x['reuse'])/'summary.json')
        check(a==4 and x['reuse'] in (2,3) and other['initial_bag']==bag and
              x['row']==other['row'] and x['paths']==other['paths'],'identical branch')
    if a==4 and bag:
        check(read(folder(r,0)/'summary.json')['paths'][0]['main']['initial']==x['paths'][0]['main']['initial'],'paired prior')
    ext=measurements(r['pocket'],x['world_sha256'])
    ed=x['editor']
    paths=x['paths']
    first=paths[0] if paths else {}
    edit=paths[1] if len(paths)==2 else {}
    risk=row.get('risk',{})
    encode=lambda bag:json.dumps(bag,separators=(',',':'))
    result=dict(arm=f'C{a}',name=ARMS[a],slot=r['slot'],pocket=r['pocket'],seed=r['seed'],
        proposal_success=int(bool(bag)),proposal_source='C'+str(x['proposal_source']),attempts=x['attempts'],k=len(bag) if bag else None,
        initial_bag=encode(bag),final_bag=encode(row['bag']),proposal_sha=x['proposal_sha'],
        **{'same_bag_C'+str(j):int(bag is not None and bag==p['bag']) for j,p in proposals.items()},
        shared_main=int(first.get('reused_main',False)),branch_reuse=x['reuse'],
        prior_sha=first.get('main',{}).get('initial'),common_terminal=first.get('main',{}).get('terminal'),
        common_main_sha=first.get('main',{}).get('hash'),initial=row.get('initial'),terminal=row.get('terminal'),
        world_sha256=x['world_sha256'],success=out['success'],strict=out['strict'],added=out['added'],
        bare_success=out.get('bare_success',0),status=out['status'],failure='|'.join(out['failure']),
        **{k:int(k in out['failure']) for k in FAIL},before_pass=row['before_pass'],
        editor_trigger=int(ed.get('before') is not None and ed['before']>=.79),editor_attempt=int(row['tried']),
        editor_accepted=int(row['edited']),editor_rescued=int(row['edited'] and not row['before_pass']),
        rollback_clash_veto=int(row['reason']=='extra_clash_pairs'),edit_reason=row['reason'],decision=ed.get('decision'),
        edit_risk_before=ed.get('before'),edit_risk_after=ed.get('after'),edit_index=ed.get('index'),replacement=ed.get('candidate'),
        selected=row.get('selected'),selection=row.get('selection'),
        **{k:risk.get(k) for k in ('clash_pairs','pairs_prot_rvdw78','pairs_hop3_rvdw75','pairs_hop4_rvdw80','E_total')},
        **inspect_world(r,x),joint=out['success']*ext['PB22'],strict_joint=out['strict']*ext['PB22'],**ext)
    for label,phase in [('common',first),('edit',edit)]:
        result.update({label+'_'+k:v for k,v in dict(raw_success=phase.get('raw_success'),W_route=phase.get('kind'),
            W_success=phase.get('w_success'),W_steps=(phase.get('w') or {}).get('steps',0),
            native_W=int(phase.get('kind')=='native'),split_W=int(phase.get('kind')=='split'),ineligible=int(phase.get('kind')=='ineligible'),
            W_rescued=int(phase.get('why')=='rescued'),selection=phase.get('why'),
            clash_pairs=phase.get('selected_risk',{}).get('clash_pairs'),pass_D2=phase.get('success')).items()})
    for name in PEAKS:result[name]=max([(z.get('w') or {}).get(name,0) for z in paths]+[0])
    return result

def run(partial=False):
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and boundary_tests()==6,'CPU')
    gate=read('GATE0.json')
    check(gate['canaries']==6 and gate['passed'] and gate['historical_proposals']==90 and gate['rescue']['passed'],'Gate-0')
    check(gate['models']['3']['non_bag_digest']==gate['models']['1']['non_bag_digest'] and
          gate['models']['3']['bag_digest']==gate['models']['0']['bag_digest'],'BagHead')
    data=panels()
    history=archive()
    fixed(CACHE71/'sets.json',TRAIN_SHA)
    fixed(START,W_SHA)
    fixed(EMA,M_SHA)
    rows=[]
    for a in range(5):
        for r in data:
            if partial:
                dest=folder(r,a)/'summary.json'
                if not dest.exists():continue
                world=read(dest)['world_sha256']
                if world and not (TMP/'energy'/digest([r['pocket'],world])/'result.json').exists():continue
            rows.append(flatten(r,a,history))
    if partial:
        for a in range(5):
            sub=[r for r in rows if r['arm']==f'C{a}']
            print(a,len(sub),{k:sum(r[k] for r in sub) for k in ['editor_trigger','editor_attempt','editor_accepted','edit_ineligible','rollback_clash_veto']})
        return
    splice=read(TMP/'C3.json')
    fixed(TMP/splice['file'],splice['sha256'])
    check(splice['strict_reload'] and all(splice[k]==v for k,v in gate['models']['3'].items()),'single file parity')
    complete=read(TMP/'complete.json')
    scored=read(TMP/'scored.json')
    fixed(R/'GATE0.json',complete['gate'])
    rechecks={}
    for a in [0,4]:
        row,=[r for r in rows if r['arm']==f'C{a}' and r['slot']==220]
        repeat=read(TMP/'recheck'/str(a)/'tests.json')
        key=digest([row['pocket'],row['world_sha256']])
        original=read(TMP/'energy'/key/'pb.json')
        check(repeat['sdf']==original['sdf'] and repeat['tests']==original['tests'],'PB22 repeat mismatch')
        rechecks[row['arm']]=dict(agree=22,missing=row['pb_missing'],sdf_sha256=original['sdf'])
    keys={digest([r['pocket'],r['world_sha256']]) for r in rows if r['world_sha256']}
    check(len(keys)==scored['n'] and digest(sorted(keys))==scored['keys'] and scored['complete'],'score coverage')
    check(len(rows)==complete['slots']==450,'slots')
    text=text_csv(rows)
    tables=derive(text)
    summary=tables['SUMMARY_M33C']
    check(len(tables['PB22_PER_CHECK_M33C'])==110 and len(summary)==5,'tables')
    check(all(c['valid_draws']==N for c in tables['PAIRED_CI_M33C'] if c['metric']=='e2e_PB22'),'draws')
    result=dict(passed=True,training_steps=0,reselection=False,deterministic=True,fp32=True,canaries=6,
        gate0_sha256=complete['gate'],slot220_recheck=rechecks,C0_historical_proposals=90,C0_terminal_and_output_parity=90,
        slots=len(rows),unique_pocket_world=len(keys),key_sha256=scored['keys'],external=read(B/'SCORING_PROTOCOL.json')|dict(workers=scored['workers']),
        novelty=read(TMP/'novelty.json'),bootstrap=dict(seed=SEED,repetitions=N,pockets=30,unit='sorted pocket with all seeds',pairs=PAIRS),
        hook_calls=complete['workers'],C3_local_export=splice,C2_main_reused=sum(r['shared_main'] for r in rows if r['arm']=='C2'),
        C4_unchanged_full_branch_reuse=sum(r['branch_reuse'] is not None for r in rows),C4_from_C0=90,
        C3_changed_outside_bag=0,remaining_added_clash_slots=sum(s['added_conflict'] for s in summary[2:]),
        route_counts={s['arm']:{k:s[k] for k in ['common_native_W','common_split_W','edit_native_W','edit_split_W','edit_ineligible',
                                                'editor_attempt','editor_accepted','rollback_clash_veto']} for s in summary},
        max_bounds={k:max(x[k] for x in rows) for k in PEAKS},n_rows={k:len(v) for k,v in tables.items()})
    write('SLOTS_M33C.csv',text)
    for k,v in tables.items():write(k+'.csv',text_csv(v))
    write('FINAL_CHECKS.json',result)
    from report_c import render
    write(REPORT,render(tables,rows,gate,result))
    files=['.gitignore','SLOTS_M33C.csv','SUMMARY_M33C.csv','PAIRED_CI_M33C.csv','PB22_PER_CHECK_M33C.csv','GATE0.json','FINAL_CHECKS.json',REPORT]
    for f in sorted((R/'code').iterdir()):
        if f.name=='__pycache__':continue
        check(f.suffix in ('.py','.sh') and not f.is_symlink(),'public source')
        files.append(str(f.relative_to(R)))
    write('ARTIFACTS.sha256',''.join(f'{sha(R/n)}  {n}\n' for n in files))
    print('VERIFIED',result['slots'],result['unique_pocket_world'])
if __name__=='__main__':run(sys.argv[1:]==['partial'])
