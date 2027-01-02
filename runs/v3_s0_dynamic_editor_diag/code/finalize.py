from report import *
import subprocess
def crosscheck(g,h):
    f=pd.read_csv(R/'FRAGMENT_ATTRIBUTION_S0.csv')
    check(len(f)==sum(len(r.bag) for r in data()) and f.editor_risk.between(0,1).all() and
        len(f.groupby(['panel','slot']))==270 and not f.duplicated(['panel','slot','frag_idx']).any(),'fragments')
    d=pd.read_csv(R/'SLOTS_DELETE_S0.csv')
    check(d.groupby(['tier','selector','arm','panel','slot']).size().max()<=4,'candidate count')
    for name in ['chosen','chosen_unconditional']:
        check(d.groupby(['tier','selector','arm','panel','slot'])[name].sum().eq(1).all(),'choice')
    a=d[d.triggered==1]
    check(a[['panel','slot','frag_idx','start']].drop_duplicates().shape[0]==342,'jobs mapped')
    check(not ((a.accepted==1)&(a.raw_success!=1)).any(),'pass guard')
    check(a[a.tier==2].eval('accepted == ((raw_success == 1) & (raw_clash_pairs < base_clash_pairs) & (raw_E_total < base_E_total))',engine='python').all(),'tier2 guard')
    selected=d[d.chosen==1]
    gate=[]
    cfg=GATES['stage1_delete']
    for (sel,arm),q in selected[selected.tier==1].groupby(['selector','arm'],sort=False):
        check(q.panel.value_counts().to_dict()=={k:cfg['tier1_denominators'][k] for k in ['D1','D2','C2']},'denominators')
        x=q[q.protected_e2e_PB22==1]
        le=(x.protected_Score/x.protected_heavy).median()
        a=one(g['arms'],selector=sel,arm=arm)
        qual=cfg['go']['quality_guard_on_rescued']
        good=bool(le<=qual['max_median_LE'] and x.protected_Score.mean()<=qual['max_mean_vina_score']
             and x.protected_QED.mean()>=qual['min_mean_QED'] and x.protected_SA.mean()<=qual['max_mean_SA'])
        check(good==a['quality_pass'] and len(x)==a['rescued'] and (x.panel=='D2').sum()==a['high'] and abs(a['median_LE']-le)<1.e-12,'quality')
        gate.append(a)
    check(decisions(gate)['decision']==g['decision'],'stage1')
    for (sel,arm),q in selected[(selected.tier==2)&(selected.panel!='D2')].groupby(['selector','arm']):
        a=one(g['tier2_by_arm'],selector=sel,arm=arm)
        delta=q.protected_e2e_PB22-q.base_e2e_PB22
        check(a['losses']==(delta<0).sum() and a['net']==delta.sum() and abs((q.protected_LE-q.base_LE).mean()-a['delta_LE'])<1e-12,'bonus')
    p=pd.read_csv(R/'OPEN_PORTS_S0.csv')
    s=pd.read_csv(R/'OPEN_PORT_SLOTS_S0.csv')
    check(len(s)==198 and len(p)==s.template_open_ports.sum() and s.joint.sum()==172,'probe slots')
    good=(p.d_clear_eff>=4)&(p.probe_min_prot_dist>=2.2)&(p.probe_min_lig_dist>=2.2)&(p.probe_within_pocket_guard==1)&(p.unocc_prot_atoms_5A>=5)&(p.enclosure_8A>=.40)
    check((good==(p.label=='True-Subpocket')).all(),'true subpocket')
    a=p[(p.panel=='C2')&(p.joint==1)&good]
    check(len(a)==h['true'] and a.slot.nunique()==h['covered'] and a[(a.heavy<=24)|(a.Score> -6.5)].slot.nunique()==h['underoccupied'],'C2 gate')
    check(stage2(s.to_dict('records'),None)['decision']==h['decision'],'stage2')
    return dict(fragments=len(f),ports=len(p),slots_with_port_audit=len(s),delete_ledger=len(d))
def finish():
    hist=verify_history()
    stats,keys=verify_jobs()
    gen=read(TMP/'generated.json')
    check(gen['slots']==stats['jobs'] and gen['routes']==stats['routes'],'generated')
    check(keys==set().union(*(set(read(TMP/(s+'_scored.json'))['keys']) for s in ('rule','oracle','t3'))),'scores')
    scores=Counter()
    for k in keys:
        pb,v=measured(TMP/'energy'/k)
        scores['all_22_observed']+=int(all(x is not None for x in pb['tests'].values()))
        scores['score_min_OK']+=int(v['score_status']=='OK')
        scores['dock_OK']+=int(v['dock_status']=='OK')
    check(all(n==len(keys) for n in scores.values()),'external incomplete')
    g,h=read(TMP/'stage1.json'),read(TMP/'stage2.json')
    details=crosscheck(g,h)
    report(g,h)
    files=[R/'.gitignore',R/'GATE0.json',R/'PREREGISTERED_GATES.json',R/REPORT,*sorted(R.glob('*.csv')),*sorted((R/'code').glob('*.py')),*sorted((R/'code').glob('*.sh'))]
    for p in files:
        check(p.is_file() and p.stat().st_size and p.resolve()==p,'artifact')
        if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
    check({p.name for p in R.iterdir()}<={p.name for p in files}|{'code','.work','FINAL_CHECKS.json','ARTIFACTS.sha256'},'unexpected files')
    check(all(not p.is_relative_to(TMP) for p in files),'work excluded')
    paths={str(p.relative_to(R)):sha(p) for p in files}
    for name,hash0 in paths.items():fixed(R/name,hash0)
    doc=dict(passed=True,training_steps=0,parameter_modifications=0,model_selections=0,stage1=g,stage2=h,**hist,**stats,**details,
       external=dict(scores),preregistered_sha256=sha(R/'PREREGISTERED_GATES.json'),checksums=paths)
    write('FINAL_CHECKS.json',doc)
    paths['FINAL_CHECKS.json']=sha(R/'FINAL_CHECKS.json')
    write('ARTIFACTS.sha256',''.join(f'{h}  {p}\n' for p,h in sorted(paths.items())))
    subprocess.run(['sha256sum','-c','ARTIFACTS.sha256'],check=True)
    status('FINAL_PASS',stage1=g['decision'],tier2=g['tier2_bonus'],stage2=h['decision'])
if __name__=='__main__':finish()
