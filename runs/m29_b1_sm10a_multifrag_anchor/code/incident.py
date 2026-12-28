"""Summarize the stopped full-thaw attempt without forging a winner."""
from safety import *
import collections
if __name__=='__main__':
    a=read('FULL_THAW_AUDIT.json')
    check(a['zero_tensors']==72 and not a['all_trainable_nonzero'],'incident mismatch')
    rejects=read(TMP/'actual_bare_overlap.json')
    bare=read(TMP/'bare_keys.json')
    check(not any(rejects.values()) and len(bare)==read('SPLIT_AUDIT.json')['bare_n'],'bare intersection')
    pin('BARE_AUDIT.json',dict(passed=True,train_n=len(bare),unique_connectivity=len(set(bare.values())),
        overlap=rejects,keys_sha=sha(TMP/'bare_keys.json'),method='RDKit InChIKey14 of U1 reconstructed training core, queried against held-out full ligand identities'))
    rec=[]
    for rank in range(3):
        g=read(TMP/f'gradient{rank}.json')
        d=read(TMP/f'device{rank}.json')
        check(sorted(g['zero'])==a['zero'] and all(k.startswith('denoiser.model.') and 'b1_anchor' not in k for k in g['zero']),'gradient')
        check(d['physical']==[1,2,6][rank] and g['tensors']==len(g['rms']),'log')
        rec.append(dict(rank=rank,gpu=d['physical'],uuid=d['uuid'],pid=d['pid'],
            gradient_sha256=sha(TMP/f'gradient{rank}.json'),tensors=g['tensors'],zero=len(g['zero']),
            force_delta=a['parity'][rank]['anchor'][0],scalar_delta=a['parity'][rank]['anchor'][1],
            losses=dict(zip(('pose','linker','editor','deco','bag'),g['values'],strict=True))))
    pin('GATE0_FULL_THAW.json',dict(passed=False,stage='all_trainable_tensor_gradients',steps=0,
        workers=rec,source=sha(U1),split=sha(R/'SPLIT_AUDIT.json'),code=sha(R/'CODE_LOCK.json'),
        pending=['SE3 after update','BF16','k=10 stress','training','validation','selection','blind evaluation']))
