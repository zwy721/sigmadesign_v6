"""Only usable after the decision digest has been committed."""
from guard72 import *
def sealed():
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and not (R/'STOP.json').exists(),'CPU phase')
    require(sha(R/'DECISION_LOCK.json')==read('DONE_1.json')['lock'],'decision lock')
    lock=read('DECISION_LOCK.json')
    for key,path in [('tasks','TASKS.jsonl'),('config','CONFIG.json'),('tests','UNIT_TESTS.json')]:
        require(sha(R/path)==lock[key],key+' drift')
    for n,h in lock['code'].items():require(sha(R/'code'/n)==h,'generation code drift')
    require(lock['primary']==ACTIVE and lock['rows']==1000 and not any(x['lost'] for x in lock['stats'].values()),'primary/zero loss')
    return lock
def lines(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(map(json.loads,f))
def checked(d,n):
    p=d/n
    require(sha(p)==manifest(d)[n],'checksum '+n)
    return p
def load_tasks():
    sealed()
    rows=lines(R/'TASKS.jsonl')
    require(len(rows)==1000 and all(x['id']==j//10 and x['slot']==j for j,x in enumerate(rows)),'order')
    return rows
def pick(r,k):return r['edit'] if r['use'][k] else r['base']
def jsonl(p,rows):
    b=''.join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda x:x.item())+'\n' for r in rows)
    if p.suffix=='.gz':p.write_bytes(gzip.compress(b.encode(),mtime=0))
    else:write(p,b)
def csvout(name,records):
    with (R/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader();w.writerows(records)
def archive():
    sealed()
    src=lines(checked(O,'VINA_DETAILS.jsonl.gz'))
    old={x['slot']:x for x in src if x['method']==BASE and x['kind']=='full'}
    nat={x['id']:x for x in src if x['method']=='native'}
    require(len(old)==835 and len(nat)==100,'archived Vina roster')
    return old,nat
MODES=('score','min','dock')
def triple(q):return {k:q[k] for k in MODES}
