"""Independent baseline parity, restricted to small-molecule result journals."""
from safety import *
def verify():
    decision=read('DECISION_LOCK.json')
    lock=read('DEV_GENERATION_LOCK.json')
    fixed(TMP/'dev/rows.json',lock['rows'])
    fixed(TMP/'best_smonly_ctrl.pt',decision['sha256'])
    def key(v):return v.get('panel','A'),v.get('mode',''),v['slot']
    rows=read(TMP/'dev/rows.json')
    report={}
    for arm in ('M25','U1'):
        my={key(r):r for r in rows if r['arm']==arm}
        if arm=='M25':
            files=[V6/f'runs/m25_surgical_polish/.work/sm_{k}.json' for k in 'AC']
            old=sum([read(f) for f in files],[])
        else:
            files=[H/'DOCKING_ROWS.jsonl',H/'TASKS.jsonl']
            old=[r for f in files for r in map(json.loads,f.read_text().splitlines()) if r['arm']==arm and r.get('gate','D2')=='D2']
        result={'sources':{str(f.relative_to(V6)):sha(f) for f in files}}
        for panel in 'ABC':
            g=[(x,my[key(x)]) for x in old if key(x)[0]==panel]
            if panel=='B' and arm=='M25' and not g:continue
            check(len(g)==(90 if panel=='A' else 180),'historical slots')
            check(all((x['pocket'],x['seed'])==(y['pocket'],y['seed']) for x,y in g),'slot drift')
            if panel=='A':
                e=max(abs(x['RMSD']-y['RMSD']) for x,y in g)
                check(e==0.,'mode 1 reproduction')
                result[panel]=dict(n=len(g),max_abs=e)
            else:
                for x,y in g:
                    check(all(x['output'][k]==y['output'][k] for k in ('success','strict')),'pass parity')
                    if x['output']['success']:check(x['files']['full']['sha256']==y['files']['full']['sha256'],'world parity')
                result[panel]=dict(n=len(g),matched_world=sum(x['output']['success'] for x,y in g),status_mismatches=0)
        report[arm]=result
    write('TEST_DEV_PARITY.json',report)
if __name__=='__main__':verify()
