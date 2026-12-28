from safety import *
files=[R/'code'/p for p in 'env.sh watch267.py resume.sh run.sh gpu.sh control.py fit29.py validation.py gate.py safety.py inventory.py b1.py pool.py recheck.py canonical.py pin.py check_bare.py pb_keys.py audit_gradient.py'.split()]
files+=[H/'code'/p for p in 'train.py runtime.py dataset.py frames.py objectives.py unified_model.py'.split()]
files+=[V6/'env.sh',V6/'runs/m2_smonly_ctrl/code/stream.py',R/'INPUT_LOCK.json',R/'ARCHIVES.json',R/'CANONICAL.json',R/'RECHECK.json',R/'DATA_INVENTORY.json']
files+=[R/p for p in ['FULL_THAW_AUDIT.json','PB_POCKET_AUDIT.json','BARE_AUDIT.json','SPLIT_AUDIT.json','ACCEPTANCE_PLAN.json']]
base=Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock'
files+=sorted(base.rglob('*.py'))
check(not (R/'GATE0.json').exists(),'frozen')
write('CODE_LOCK.json',{str(p):sha(p) for p in files})
