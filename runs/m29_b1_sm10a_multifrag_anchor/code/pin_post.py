from safety import *
files=[R/'code'/p for p in 'after.sh eval.sh receptors29.py publish.sh cpu.sh incident.py precheck29.py post.py prepare29.py develop.py crystal.py scoring29.py report29.py vworker.py pin_post.py'.split()]
files+=[M28/'code'/p for p in 'panels.py probes.py backend.py boxes.py scoring.py cards28.py guide.py upstream.sha256'.split()]
files+=[M27/'code'/p for p in 'run.py select_ids.py energy.py'.split()]
files+=[M25/'code/empty_sites.py',V6/'runs/m26_pb428_docking_bench/code/bench.py',H/'code/sampler.py',H/'code/geometry.py',H/'code/score.py']
files += [M28/'task1b'/n for n in ('ASSETS.json','BOXES.json','DEV90_STANDARD.json','DEV_K7_10_PANEL.json')]
files += [R/'GATE0.json',R/'CONFIG.json',R/'CODE_LOCK.json']
payload={str(p):sha(p) for p in files}
if (R/'DECISION_LOCK.json').exists():
    from post import locked
    locked()
    old=TMP/'sparse_d1'
    fixed(R/'DECISION_LOCK.json',read('SEED0_AUDIT.json')['decision'])
    fixed(old/'BLIND_CODE_LOCK.json','54340b4c2d14e6e5cc42a1bf28a36ddfe4ec1e6003906bfd338364bec2878851')
    before=read(old/'BLIND_CODE_LOCK.json')
    changes={str(R/'code'/k) for k in ('prepare29.py','scoring29.py','report29.py','pin_post.py')}
    check(set(payload)==set(before)|{str(R/'code/receptors29.py')} and {k for k in before if payload[k]!=before[k]}==changes,'patch scope')
    check(not (TMP/'energy').exists(),'pre-scoring')
    pin('SLOTS_AUDIT.json',dict(previous=sha(old/'BLIND_CODE_LOCK.json'),decision=sha(R/'DECISION_LOCK.json'),
        resume_records=len(list((TMP/'gen').glob('*/*/*/summary.json'))),d1_stride=4,d2_stride=1,
        changed={Path(k).name:[before[k],payload[k]] for k in sorted(changes)},receptors=sha(R/'code/receptors29.py')))
    write('BLIND_CODE_LOCK.json',payload)
else:pin('BLIND_CODE_LOCK.json',payload)
names=['BLIND_CODE_LOCK.json','code/after.sh','code/eval.sh','code/post.py','code/env.sh','code/safety.py','code/control.py','code/watch267.py','code/publish.sh']
pin_text=''.join(f'{sha(R/name)}  {name}\n' for name in names)
write('BLIND_START.sha256',pin_text)
