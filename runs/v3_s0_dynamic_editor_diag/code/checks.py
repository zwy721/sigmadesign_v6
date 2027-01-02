"""Independent consistency checks before writing a report or packaging outputs."""
from delete_tables import *
import time
def verify_jobs():
    diag=read(TMP/'diag_done.json')
    g=read('GATE0.json')
    check(g['passed'] and diag['uuid']==g['uuid'] and g['replay']['bitwise'] and g['anchor_calls']>0,'GPU gate')
    devices={}
    for tag in ('rule','fill5','fill6','oracle4','oracle5','oracle6','t3'):
        if tag.startswith('fill') and not (TMP/(tag+'_done.json')).exists():continue
        done=read(TMP/(tag+'_done.json'))
        for doc in done['workers']:
            check(doc['model_sha']==diag['model_sha'] and doc['uuid']==done['uuid'],'model identity')
        devices[tag]=done['uuid']
    rs={r.key:r for r in data()}
    jobs=set()
    oracle=set()
    for r in rs.values():
        for t,fs in tiers(r).items():
            for st in ARMS:
                for rank,i in enumerate(candidates(r,t,fs,st)):
                    jobs.add((r.key,i,st))
                    if rank:oracle.add((r.key,i,st))
    check(oracle==set(map(tuple,read(TMP/'oracle.json'))),'oracle inclusion')
    check(jobs==set(tuple(j) for k in ['rule','oracle','t3'] for j in read(TMP/(k+'.json'))),'jobs')
    keys=set()
    counts=Counter()
    routes=Counter()
    no_molecule=[]
    for k,i,st in sorted(jobs):
        r=rs[k]
        d=job(k,i,st).parent
        rec=read(d/'done.json')
        check(rec['key']==k and rec['frag']==i and rec['start']==st and rec['bag']==r.bag[:i]+r.bag[i+1:],'deletion')
        raw=read(d/(MAIN+'.json'))['row']
        hasw=rec['route'] in ('native','split')
        check(raw['steps']==rec['main_steps']==17-st and rec['W_steps']==9*hasw,'steps')
        check(hasw==bool(raw['eligible'] and (st!=17 or not raw['success'] or hasw)),'route')
        if hasw:check(rec['route']==('split' if raw['success'] else 'native'),'kind')
        if st==17:check(rec['initial']==raw['terminal'] and raw['heads']==1,'Direct')
        if st!=17 and not hasw:check(not rec['output']['success'],'rewind ineligible')
        for name,first in [(MAIN,st)]+([(W,8)] if hasw else []):
            trace=read(d/(name+'.json'))
            j=trace['row']
            check(j['complete'] and j['seed']==r.seed and j['init']==(raw['terminal'] if name==W else rec['initial']),'init')
            check([x['k'] for x in trace['steps']]==list(range(first,17)) and sorted(map(int,trace['decisions']))==list(range(first,17,2))+[17],'schedule')
            h=j['init']
            for step in trace['steps']:
                check(step['pre']==h and step['dT_bound_A']<=.2 and step['dR_bound_rad']<=.12,'trajectory')
                h=step['post']
            check(h==j['terminal']==rec['traces'][name]['terminal'],'terminal')
        check(rec['traces'][rec['selected']]['terminal']==rec['terminal'],'selected')
        counts[st]+=1
        routes[rec['route']]+=1
        path=path_energy(r,rec)
        if path:keys.add(path.name)
        else:
            check(not rec['output']['success'] and 'disconnected' in rec['output']['failure'],'absent')
            no_molecule.append([k,i,st])
        for f in rec['files'].values():fixed(TMP/f['path'],f['sha256'])
    return dict(devices=devices,model_parameter_sha256=diag['model_sha'],jobs=len(jobs),oracle_extra=len(oracle),
            unique_worlds=len(keys),no_molecule=no_molecule,arms=dict(counts),routes=dict(routes),
            direct_preserved=sum(read(job(*j))['edges_equal'] for j in jobs if j[2]==17)),keys
def verify_history():
    # Re-run immutable source checks. Compare the complete per-slot hashes captured before inference.
    for p,h in PINS.items():fixed(p,h)
    g=read('GATE0.json')
    check(g['canaries']==canaries() and len(g['canaries'])>=8,'boundary')
    hashes=read(TMP/'hashes.json')
    check(digest(hashes)==g['slots_digest'] and len(hashes)==g['verified_terminals']==270,'slot pins')
    check(g['payloads']==payloads(set(BOX)) and len(BOX)==60,'payloads')
    for h,doc in BOX.items():
        for filename,key in [('receptor.pdbqt','pdbqt'),('protein.pdb','protein')]:
            fixed(M29/'.work/receptors'/h/filename,doc[key])
    touched=[]
    limit=(R/'.gitignore').stat().st_mtime_ns
    def check_time(p):
        if p.stat().st_mtime_ns>limit:touched.append(p.name)
    for p in PINS:
        if not p.is_relative_to(R):check_time(p)
    for r in data():
        pt,d,doc=locate(r)
        check_time(pt)
        check_time((C/'.work/slots/2'/str(r.slot) if r.panel=='C2' else M33/'.work/slots/2'/r.panel/str(r.slot))/'summary.json')
        if r.a['world_sha256']:
            for name in ['DI.rdmol','bare.rdmol','DI_actions.json']:check_time(d/name)
        check(hashes[r.key]==[r.a['terminal'],sha(pt),r.a['world_sha256'],sha(d/'DI_actions.json') if r.a['world_sha256'] else ''],'terminal changed')
    check(not touched,'changed historical input')
    check((R/'.gitignore').read_text().splitlines()[0]=='/.work/','gitignore')
    return dict(historical_modifications_detected=0,scope='audit hook write boundary + rehash pinned inputs, payloads, receptors, 270 selected cached poses, molecules and actions; timestamps of admitted assets and summaries only. Forbidden trees never traversed.',
        selected_slots=270,unverified_or_missing_slots=0,empty_world_disconnected=270-g['world_files'],payloads=60,receptor_files=120,canaries=len(g['canaries']))
if __name__=='__main__':
    hist=verify_history()
    jobs,keys=verify_jobs()
    write(TMP/'checks.json',dict(history=hist,**jobs))
    status('JOBS_VERIFIED',**jobs)
