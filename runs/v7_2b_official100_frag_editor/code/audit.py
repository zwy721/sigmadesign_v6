"""Independent reads of decisions, denominators, cached steps and paired scores."""
from metrics import evaluate
from closed import *
def audit():
    state('5','独立核验触发与回滚、阶段收据、身份配对及评分复用')
    rows,ss,nat=evaluate()
    lock=sealed()
    frozen=read('FROZEN_AFTER.json')
    require(frozen['before']==frozen['after']==read('UNIT_TESTS.json')['backend'] and frozen['editor_before']==frozen['editor_after']==read('UNIT_TESTS.json')['editor'],'frozen fingerprints')
    require(assets72()==read('INPUT_LOCK.json')==frozen['assets'],'asset drift')
    saved=read('SCORE_PLAN.json')
    counts={k:Counter() for k in POL};skips=[];trans=Counter()
    for r in rows:
        s=r['slot'];base=r['base'];cand=r['edit'];o=base['output'];gap=r.get('margin',0.)
        folder=BIG/'edit'/str(s)
        require(read(folder/'decision.json')==r,'decision digest')
        p=r['p_bad']
        a=p>=.027525128796696663 and gap>0
        b=(p>=.1928240805864334 or not o['success'] or base['geometry']['full']['E75']>0) and gap>=.15
        require(r['trigger']==dict(Active=a,Cons=b) and bool(cand)==(a or b),'trigger')
        require(r['fire']=={BASE:False,ACTIVE:a,CONS:b,RESCUE:a and not o['success']},'trigger projection')
        if cand:
            require([i for i,(x,y) in enumerate(zip(base['bag'],cand['bag'],strict=True)) if x!=y]==[r['i']],'single edit')
            require(cand['bag'][r['i']]==r['candidate'] and cand['main_steps']==11,'candidate')
            main=read(folder/'M2_OPEN_BASE.json')
            require([x['k'] for x in main['steps']]==list(range(6,17)) and main['row']['init']==r['start'],'rewind')
            if cand['suffix_steps']:
                sec=read(folder/'M2_OPEN_W1_UNCOND.json')
                require([x['k'] for x in sec['steps']]==list(range(8,17)) and sec['row']['init']==main['row']['terminal'],'suffix')
                require(all(x['prot_c']==.9 and x['prot_dummy_force']==0 for x in sec['steps']),'protein field')
            else:
                require(not main['row']['eligible'] and not main['row']['connected'] and not r['accepted'],'ineligible')
                skips.append(s)
            if not cand['output']['success']:why='rejected_hard_gate'
            elif not o['success']:why='rescue'
            else:
                x,y=(v['geometry']['full'] for v in [base,cand])
                if y['E85']<x['E85']:why='lower_E85'
                elif p-r['p_bad_new']>=.1 and x['pairs75']>=y['pairs75'] and x['E75']>=y['E75']:why='risk_decrease'
                else:why='no_improvement'
            require(why==r['decision'] and r['accepted']==(why in ['rescue','lower_E85','risk_decrease']),'rollback')
        for k in POL:
            use=r['use'][k];q=pick(r,k)['output']
            require(use==(r['fire'][k] and r['accepted']) and (not o['success'] or q['success']),'regression')
            require(bool(q['success'])==((k,s) in ss),'scoring coverage')
            require(q['strict']==int(q['success'] and q['added']>0),'strict')
            c=counts[k];c['passed']+=q['success'];c['adopt']+=int(use);c['trigger']+=int(r['fire'][k])
            c['rescued']+=int(q['success'] and not o['success'])
            c['strict_gain']+=int(q['strict']>o['strict']);c['strict_loss']+=int(q['strict']<o['strict'])
            if not q['success']:continue
            score=ss[k,s]
            require((score['id'],score['seed'])==(r['id'],r['seed']),'paired ID seed')
            require(all((score[m] is None)==(r['id']==24) for m in MODES),'missing scores')
            if not use:require(triple(score)==triple(ss[BASE,s]),'reuse accuracy')
            if use:
                require(str(s) in saved['records'],'absent score')
                if k==ACTIVE and o['success']:
                    for m in MODES:trans[m+'_better']+=int(score[m]<ss[BASE,s][m])
                    trans['both_better']+=int(all(score[m]<ss[BASE,s][m] for m in ['score','dock']))
    for k,c in counts.items():
        for key in ['passed','trigger','adopt','rescued']:require(c[key]==lock['stats'][k][key],'lock counts')
    require(len(saved['dock'])==len(set(map(tuple,saved['dock'])))==read('SCORING.json')['unique_new'],'dedup')
    index=read('CASE_INDEX.json')
    require(index['n']==5 and index['max_error_A']<1.e-4 and set(index['panel_coverage'])==set(config()['panels']),'cases')
    for x in index['cases']:
        for n,v in x['sdf'].items():require(sha(R/x['folder']/(n+'.sdf'))==v['sha256'],'sdf digest')
    write('FINAL_AUDIT.json',dict(verified=True,counts=counts,strict_definition='success and added > 0',ineligible_after_11_steps=skips,
        shared_full_suffix=lock['shared_trajectories']-len(skips),paired_improvements=trans,decision_lock=sha(R/'DECISION_LOCK.json'),scoring=sha(R/'SCORING.json'),
        incidents=['incident_2_01_python_compat','incident_4_01_report'],training_steps=0))
if __name__=='__main__':protect('5',audit)
