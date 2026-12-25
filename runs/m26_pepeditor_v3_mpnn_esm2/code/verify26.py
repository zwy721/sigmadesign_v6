"""Verify provenance, complete denominators and compact publication payload."""
import safety as s
from safety import *
import ast
from collections import Counter
def verify():
    s.PHASE='blind'
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    fixed(INITIAL,HASH0)
    test_boundary()
    lock=read(LOCK)
    fixed(WEIGHT,lock['sha256'])
    fixed(R/'GATE0_M26.json',lock['gate'])
    g=read('GATE0_M26.json')
    fixed(R/'FROZEN_TENSORS.json',g['tensors'])
    frozen=digest(read('FROZEN_TENSORS.json'))
    for t in lock['arms']:
        arm=t['arm']
        fixed(WEIGHT if arm==lock['winner']['arm'] else W/'best_m26_runnerup.pt',t['sha256'])
        fixed(R/('VAL_'+arm.upper()+'.jsonl'),t['curves'])
        for phase in ['before','after']:
            b=g[phase][arm]
            check(t['frozen']==b['frozen']==frozen and b['frozen_diff']==0,'frozen')
            check(len(b['test_dev'])==3 and all(max(k['errors'].values())==0 for k in b['test_dev']),'test_dev')
            check(len(b['SE3'])==9 and all(a['force']<1e-4 and max(a['errors'].values())<1e-5 for a in b['SE3']),'SE3')
            check(b['future']['max_diff']==b['stub']['max_diff']==0,'leakage')
    check(g['passed'] and read('SPLIT_AUDIT.json')['passed'],'gates')
    esm=read('ESM2_STATUS.json')
    check(esm['coverage']==esm['blind']['coverage']==1 and esm['receptor_only'],'ESM')
    slots=[json.loads(r) for r in (R/'SLOTS_M26.jsonl').read_text().splitlines()]
    counts=Counter(v['panel'] for v in slots)
    check(counts=={'2B':3*48+2*21,'3':3*63,'4':2*60},'slot completeness')
    v=read('SUMMARY_M26.json')
    check(v['weight']==lock['sha256'] and len(v['cases'])==6 and max(e['max_error_A'] for e in v['cases'])<1.e-4,'cases')
    check(len(list((R/'cases').glob('*.sdf')))==len(list((R/'cases').glob('*.pdb')))==6,'world frames')
    with (R/'PAIRED_CI.csv').open() as f:ci=list(csv.DictReader(f))
    check(len(ci)>100 and all(int(z['draws'])==2000 and int(z['seed'])==642011 and float(z['lo95'])<=float(z['hi95']) for z in ci),'paired CI')
    check(all(read(W/('shard'+str(i)+'.done'))['device']['physical']==i for i in range(3)),'shards')
    check(len(v['score']['receptors'])==31 and v['score']['slots']==219,'Vina denominator')
    write('VALIDATION.json',dict(passed=True,slots=counts,CI=len(ci),immutable=frozen,training_steps=8000,
        matching_stream=lock['arms'][0]['stream']==lock['arms'][1]['stream'],test_dev_max_delta=0.,
        official_data_read=False,official_replay=False,checkpoint=lock['sha256'],blind_after_lock=True,
        scoring_missing=v['score']['missing'],cases=6,world_max_A=max(z['max_error_A'] for z in v['cases'])))
    files=[]
    for f in R.iterdir():
        if f.name in ('.work','logs','ARTIFACTS.sha256'):continue
        if f.is_file():files.append(f)
        else:
            check(f.name in ('code','cases'),'unexpected directory')
            files.extend(f.glob('*'))
    lines=[]
    for p in sorted(files):
        check(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<10000000 and p.suffix in
            ('','.json','.jsonl','.csv','.svg','.md','.py','.sh','.sdf','.pdb'),'publication '+p.name)
        if p.suffix=='.py':ast.parse(p.read_text())
        lines.append(sha(p)+'  '+str(p.relative_to(R))+'\n')
    write('ARTIFACTS.sha256',''.join(lines))
    status('VERIFIED',files=len(files),rows=counts)
if __name__=='__main__':guard(verify)
