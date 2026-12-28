"""Explain zero derivatives by the U1 computation graph, independent of minibatch values."""
from safety import *
import torch,re
from collections import Counter
def branch(k):
    if not k.startswith('denoiser.model.'):return
    if re.search(r'\.rad_func\.10\.net\.\d+\.weight$',k):return 'inter_fragments_off'
    if not k.startswith('denoiser.model.force_block.'):return
    if re.search(r'\.so2_conv_1\.rad_func\.(2|6|7|8)\.net\.\d+\.(weight|bias)$',k):return 'non_ligand_force_targets'
    if k.endswith('.so2_conv_2.so2_m_conv.1.fc.weight'):return 'order_2_not_l1'
    if k.endswith('.proj.bias') and k=='denoiser.model.force_block.proj.bias':return 'scalar_bias_not_l1'
def explain():
    fixed(U1,read('INPUT_LOCK.json')[str(U1)])
    doc=torch.load(U1,weights_only=False,map_location='cpu')
    cfg=doc['hp']['equiformer_config']
    check(not cfg['ligand_ligand_interactions'] and cfg['mmax_list']==[2] and doc['hp']['denoiser_config']['cutoff_fragment_interactions']==-1,'model changed')
    grad=[read(TMP/f'gradient{i}.json') for i in range(3)]
    zeros=sorted(grad[0]['zero'])
    keys=sorted(k for k in doc['model'] if branch(k))
    check(all(sorted(r['zero'])==keys and r['tensors']==1192 for r in grad),'unexpected zero gradient set')
    out=dict(source_sha=sha(U1),train_steps=0,workers=3,tensors=1192,nonzero=1192-len(zeros),
        all_trainable_nonzero=False,zero_tensors=len(zeros),zero_elements=sum(doc['model'][k].numel() for k in zeros),
        counts=dict(Counter(branch(k) for k in keys)),zero=keys,shape_digest=digest({k:list(doc['model'][k].shape) for k in keys}),
        evidence=['oracle.py:239-254 and net/model.py:278-280, cutoff_fragment_interactions=-1',
          'net/transformer_block.py:327, chem/processing.py:215-246, diff/denoiser.py:_compute_forces',
          'net/so2_ops.py:194-215, m=2 requires l>=2 and rotation preserves degree',
          'net/so3.py:SO3_LinearV2.forward adds bias only to l=0. net/model.py:718-721 selects l=1'],
        parity=[read(TMP/f'verified_parity{i}.json') for i in range(3)])
    pin('FULL_THAW_AUDIT.json',out)
if __name__=='__main__':explain()
