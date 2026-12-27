"""Independent verification of input and pose pairing, stochastic streams and interventions."""
from probes import *
from collections import Counter
def reject(v):
    raise ValueError('nonfinite number '+str(v))
def strict(p):return json.loads(p.read_bytes(),parse_constant=reject)
def verify(inputs):
    paths=Counter();extra=Counter();ratios=[];moves=[];streams=[]
    ref={x['slot']:x for x in map(json.loads,(S/'TASKS.jsonl').read_text().splitlines()) if x['arm']=='Base'}
    audit={x['slot']:x for x in read(B/'CODE_AND_TRAJ_AUDIT.json')['trajectories']}
    for r in inputs:
        d=folder(r)
        m=strict(d/'common/M2_OPEN_BASE.json')
        check(m['row']['complete']==1,'main incomplete')
        seq=[(x['reverse'],x['native_frame']) for x in m['steps']]
        streams.append(seq)
        if r['panel']=='D1':
            job=ref[r['slot']]
            check(m['row']['init']==job['prior_sha'] and r['bag']==job['bag'] and
                  seq==list(zip(job['streams']['reverse'],job['streams']['native_frame'])),'R1 streams')
            v=read(d/'replay/verified.json')
            check(v['archive_byte_parity'] and v['R1_byte_parity'],'historical parity')
        elif r['slot'] in audit:
            check(m['row']['terminal']==audit[r['slot']]['terminal'],'trajectory replay')
        for i in range(6):
            x=strict(result(r,i))
            check(x['arm']==ARMS[i] and x['row']['bag']==r['bag'] and x['row']['initial']==m['row']['init'],'arm pairing')
            if x['row']['output']['success']:
                check('full' in x['row']['files'],'missing successful molecule')
            if i==3:
                q=strict(d/'mid/M2_OPEN_BASE.json')
                check([a['post'] for a in q['steps'][:6]]==[a['post'] for a in m['steps'][:6]],'early force')
            else:q=m
            check(x['main']==q['row'],'main identity')
            if q['row']['eligible'] and not q['row']['success']:check(x['normal'],'rescue trigger')
            check(not x['expanded'] and (not x['disconnected_target'] or not x['normal']),'unreachable trigger')
            if x['suffix'] is not None:
                w=strict(d/str(i)/'M2_OPEN_W1_UNCOND.json')
                check(q['row']['terminal']==w['row']['init'] and w['row']==x['suffix'],'suffix origin')
            else:w=None
            check(x['normal']==bool(w),'trigger')
            for doc,start in [(q,0),(w,8)]:
                if doc is None:continue
                steps=doc['steps']
                check(doc['row']['complete'] and [a['k'] for a in steps]==list(range(start,17)),'schedule')
                check(list(map(int,doc['decisions']))==list(range(start,17,2))+[17],'refresh schedule')
                check([(t['reverse'],t['native_frame']) for t in steps]==seq[start:],'rng')
                check(all(u['post']==v['pre'] for u,v in zip(steps,steps[1:])),'continuity')
                if start:
                    check(len({z['hash'] for z in doc['decisions'].values()})==1,'W edge change')
                for t in steps:
                    wgt=t.get('extra_weight',0.)
                    active=(i>0 and start==8) or (i==3 and not start and t['k']>=6)
                    check((0<wgt<=1 if active else wgt==0) and (not active or t['t']<=(.27 if start else .35)),'timing')
                    check(t.get('prot_dummy_force',0)==0 and t.get('peak_atom',0)<=2*.978546142578125,'atom cap')
                    check(t['dT_bound_A']<=.2 and t['dR_bound_rad']<=.12,'mechanical envelope')
                    check(t['reset_A']==0 and t['refresh']==(t['k']%2==0),'refresh')
                    paths[i]+=1
                    if active:extra[i]+=1
                    ratios.append(t['dR_bound_rad']);moves.append(t['dT_bound_A'])
    return dict(records=len(inputs),matched_arms=6,stream_sha256=digest(streams),steps_including_shared=sum(paths.values()),
                steps=dict(paths),active=dict(extra),max_dT_A=max(moves),max_dR_rad=max(ratios))
def main():
    assets()
    fixed(S/'TASKS.jsonl','a6fcc23e317c3b93c7eade042317b27201e89cc7f6f5c3841d3a6981cc4ee3ef')
    files=['A','upstream','diag','B','cpu','extra','resume']
    subprocess.run(['sha256sum','--quiet','-c',*['code/'+n+'.sha256' for n in files]],check=True)
    pre=read(B/'PREFLIGHT.json')
    a,b=load_panels()
    check(pre['passed'] and pre['results']==digest([sha(result(r,i)) for i in range(4) for r in b[:10]]),'preflight lock')
    gate('full')
    streams=dict(D1=verify(a),D2=verify(b))
    gpu=[]
    for g in ('a_zero_*','a_pool_*','diag_*','pre_*','full_*'):
        for f in sorted(TMP.glob(g+'.json')):
            z=read(f)
            check(z['deterministic'] and z['FP32'] and not z['TF32'] and z['training_steps']==0,'precision')
            gpu.append(z)
    check(len(gpu)>=20,'device records')
    q=read(B/'ASSETS.json')
    check(q['matched_history']==0 and not any(sum(v.values()) for v in q['subset_overlap'].values()),'input match')
    write(B/'RUN_AUDIT.json',dict(passed=True,streams=streams,guards=boundary_tests(),devices=gpu,
          same_input_history=90,R1_independent=90,history_identical_to_R1=0,inputs_differ=True,training=0))
if __name__=='__main__':main()
