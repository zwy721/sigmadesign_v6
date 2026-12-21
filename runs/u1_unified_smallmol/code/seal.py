"""Validate published evidence and seal a file allowlist. Do not publish weights."""
from safety import R, TMP, check, read, write, sha, fixed
from pathlib import Path
import csv,json,sys,shutil,os
from collections import Counter
from xml.etree import ElementTree

def validate():
    for p,h in read('GENERATION_LOCK.json').items():fixed(R/p,h)
    for p,h in read('DECISION_LOCK.json')['weights'].items():fixed(R/p,h)
    check(read('UNIT_TESTS.json')['passed'] and not (R/'STOP.json').exists(),'preflight')
    check(read('SCORING.json')['decision_sha']==sha(R/'GENERATION_LOCK.json'),'score decisions')
    check(len(read('cases/index.json'))==3,'three cases')
    for case in read('cases/index.json'):
        for x in case['files']:fixed(R/x['file'],x['sha256'])
    curves=list(map(json.loads,(R/'VAL_CURVES.jsonl').read_text().splitlines()))
    check(curves[-1]['step']==16000 and set(range(0,16001,2000)).issubset({x['step'] for x in curves}),'validation grid')
    ranking=lambda x:(0,x['selection_score']) if max(x['ratios'].values())<=1.05 else (1,max(x['ratios'].values()),x['selection_score'])
    choice=min((x for x in curves if x['ema']),key=ranking)
    lock=read('DECISION_LOCK.json')
    check(choice['step']==lock['best']['joint']['step'] and choice['index']==lock['best']['joint']['index']
          and lock['fallback']==(ranking(choice)[0]==1),'EMA selection')
    g=read('SUMMARY.json')['groups']
    check(len(g)==18 and all(x['n']==90 and x['pockets']==30 for x in g.values()),'panel sizes')
    for name,n in [('METRICS.jsonl',1620),('TASKS.jsonl',1080),('DOCKING_ROWS.jsonl',270),('INFERENCE.jsonl',630)]:
        records=[json.loads(x) for x in (R/name).read_text().splitlines()]
        check(len(records)==n,'row count '+name)
    ci=list(csv.DictReader((R/'PAIRED_CI.csv').read_text().splitlines()))
    check(len(ci)>100 and any(v['metric']=='pass3' for v in ci),'pairing')
    ElementTree.parse(R/'CURVES.svg')
    report=(R/'REPORT_U1_UNIFIED_SMALLMOL_ZH.md').read_text()
    check(len(report)>3000 and ('降级选模' in report)==lock['fallback'],'report consistency')

def files():
    paths=[p for p in R.iterdir() if p.is_file() and p.name!='ARTIFACTS.sha256' and
           (p.name=='.gitignore' or p.suffix in ('.json','.jsonl','.csv','.svg','.md'))]
    for name in ('code','cases','incidents'):
        for p in (R/name).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                paths.append(p)
    for path in sorted(paths):
        check(not path.is_symlink() and path.resolve().is_relative_to(R) and
              path.suffix not in ('.pt','.pkl','.sqlite','.pth','.ckpt','.pyc') and path.stat().st_size<45*(1<<20),'publication boundary '+str(path))
        yield path

def seal():
    validate()
    lines=''.join(f'{sha(p)}  {p.relative_to(R)}\n' for p in files())
    write('ARTIFACTS.sha256',lines)
    print('files sealed',len(lines.splitlines()),sha(R/'ARTIFACTS.sha256'))

def clean():
    validate()
    check((TMP/'PUSHED').exists(),'cleanup only after push verification')
    for line in (R/'ARTIFACTS.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        fixed(R/p,h)
    # Preserve completed Vina journals, evidence, molecule files and the two models.
    for name in ('progress.pt','healthy.pt','smoke','torch','extensions','triton','numba','cuda','igso','geom.json','mpl','engine'):
        path=TMP/name
        check(path.resolve().parent==TMP and not path.is_symlink(),'temporary path escaped')
        if path.is_file():path.unlink()
        elif path.is_dir():shutil.rmtree(path)
    for p in (TMP/'evaluation').glob('**/*.pt'):
        check(p.resolve().is_relative_to(TMP/'evaluation') and not p.is_symlink(),'scratch trajectory path')
        p.unlink()
    for p in (TMP/'scoring').glob('*/receptor.pdbqt'):
        check(p.resolve().is_relative_to(TMP/'scoring') and not p.is_symlink(),'scratch receptor path')
        p.unlink()
    validate()

if __name__=='__main__':
    if sys.argv[1:]==['--clean']:clean()
    else:seal()
