from ledger import *
G=read('PREREGISTERED_GATES.json')
@lru_cache(None)
def summary():
    ans={}
    for a in records(R/'SUMMARY_FOUR_LEVERS_S1A.csv'):
        ix=(a['arm'],a['panel'],a['scope'],a['policy'])
        check(ix not in ans,'unique summary')
        ans[ix]={k:num(v) for k,v in a.items() if k not in ('lever','arm','panel','scope','policy')}
    return ans
def row(arm,panel='pool',scope='all',policy='protected'):
    return summary()[arm,panel,scope,policy]
def quality(x,cfg):
    return bool(x['n'] and x['LE']<=cfg['max_mean_LE'] and x['QED']>=cfg['min_mean_QED'] and x['SA']<=cfg['max_mean_SA'])
def compare():
    fixed(REG,PINS[REG])
    results={}
    a=G['lever_a_conflict']['adopt_cascade']
    delete=row('A2','C2_13')
    choices={}
    for j in (1,3):
        r=row(f'A1_Top{j}','C2_13')
        c=row(f'A3_Top{j}','C2_13')
        yes=(r['gains']>=a['min_c2_replace_pb22_rescues'] and max(r['losses'],c['losses'])<=a['max_c2_pb22_regressions']
             and (not a['require_cascade_c2_e2e_pb22_ge_delete_guarded'] or c['passes']>=delete['passes']))
        choices['Top'+str(j)]=dict(replace_rescues=r['gains'],replace_regressions=r['losses'],cascade_pass=c['passes'],
            cascade_regressions=c['losses'],delete_pass=delete['passes'],adopt=yes)
    results['A']=dict(decision='ADOPT_CASCADE' if any(x['adopt'] for x in choices.values()) else 'DO_NOT_ADOPT',arms=choices)
    b=G['lever_b_deco']['adopt_deco_shift']
    choices={}
    for arm in ('B1','B2','B3','B4'):
        q=row(arm)
        checks=dict(retention=q['passes']>=b['min_pb22_retention_count'],losses=q['losses']<=b['max_pb22_losses'],
          score=q['delta_Score']<=b['max_paired_delta_mean_vina_score'],ci=q['ci95_score_high']<0,
          qed=q['delta_QED']>=b['min_delta_mean_QED'],sa=q['delta_SA']<=b['max_delta_mean_SA'])
        choices[arm]=dict(checks,adopt=all(checks.values()))
    results['B']=dict(decision='ADOPT_DECO_SHIFT' if any(x['adopt'] for x in choices.values()) else 'DO_NOT_ADOPT',arms=choices)
    for lever in 'CD':
        c=lever=='C'
        rule=G['lever_c_replace_expand' if c else 'lever_d_add']
        include=rule['include_in_s2' if c else 'include_in_s2_geom_top1']
        cond=rule['conditional_oracle_floor' if c else 'conditional_head_needed_oracle6']
        floor=rule['drop_floor' if c else 'no_go_add_physics_floor']
        name='oracle' if c else 'oracle6'
        choices={}
        for arm in ([f'{lever}{j}' for j in (1,2,3)]+[name.capitalize()+('3' if c else '')]):
            r=row(arm)
            accepted=row(arm,scope='accepted')
            passed=row(arm,scope='accepted_PB22')
            qa=quality(passed,include['quality_on_accepted_pb22_pass'])
            ret=accepted['passes']/accepted['n'] if accepted['n'] else 0.
            score=accepted['delta_Score']
            choices[arm]=dict(n=accepted['n'],passes=passed['n'],retention=ret,quality=qa,delta=score,pool_delta=r['delta_Score'])
            if not arm.startswith('Oracle'):
                choices[arm]['include']=bool(qa and passed['n']>=include['min_accepted_pb22_pass_slots']
                  and ret>=include['min_accepted_pb22_retention_frac'] and score<=include['max_accepted_paired_delta_mean_vina_score']
                  and r['delta_Score']<=include['max_pool53_delta_mean_vina_score'])
            else:
                conditional=bool(qa and passed['n']>=cond['min_'+name+'_pb22_pass_slots'] and ret>=cond.get('min_oracle6_pb22_retention_frac',0.)
                  and score<=cond['max_'+name+'_paired_delta_mean_vina_score'])
                drop=bool(ret<floor['max_'+name+'_pb22_retention_frac_lt'] or score is not None and score>floor['or_'+name+'_delta_vina_gt'])
                choices[arm].update(conditional=conditional,drop=drop)
        if any(v.get('include') for v in choices.values()):decision='INCLUDE_IN_S2'
        elif conditional:decision='CONDITIONAL_ORACLE' if c else 'CONDITIONAL_HEAD_NEEDED'
        elif drop:decision='DROP' if c else 'NO_GO_ADD_PHYSICS'
        else:decision='NOT_INCLUDED_INCONCLUSIVE'
        results[lever]=dict(decision=decision,arms=choices)
    return results
