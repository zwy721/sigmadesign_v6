"""Compare the archived forward sequence to paired RNG, unchanged-input and fixed-h controls."""
import copy
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .common import D, T, read, sha, write, now
from .network import features, finite
from .prepare import SEED

ARCHIVE=D/'runs/stopped_005743/runs/v6_1_decoration'
COORDS=('pos','tip','ppos')

def rng_state():
    return torch.get_rng_state(), torch.cuda.get_rng_state(0)

def set_state(state):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1],0)

def delta(x,y):
    return float(finite((x-y).abs().amax(),'diagnostic error'))

def moved(x,move):
    r,t=move
    return x@x.new_tensor(r)+x.new_tensor(t)

def raw_move(o,move):
    result=copy.copy(o)
    result.graph=o.graph.clone()
    result.graph.ref_pos=moved(o.graph.ref_pos,move)
    for k in ('core_pos','pocket_pos','tip'):
        setattr(result,k,moved(getattr(o,k),move))
    return result

def proof():
    return [
      "Assume fixed scalar node features h, chemistry, token order, graph, masks and weights. Transform all row coordinates X (ring), Y (tips), P (pocket) by g(v)=vR+t, RR^T=I and det R=1.",
      "||g(u)-g(v)||^2 = (u-v) RR^T (u-v)^T = ||u-v||^2. This also holds for the constructed tips x+1.45d because d transforms as dR.",
      "The only coordinate inputs to DecorationDecoder are D(X,X), D(Y,Y), D(X,P), D(Y,P) through radial bases. Hence both learned biases are invariant. Same-ring and adjacent flags, site/class inputs, validity and port occupancy are invariant.",
      "Induction on the three ConnectionLayer blocks: the initial projections are invariant. For invariant states all Q,K,V are invariant. Each head softmax(QK^T/sqrt(d)+bias)V over valid keys is invariant. Residuals, normalization, FFN and readout preserve equality. Therefore for every g in SE(3), logits(gX,gY,gP;h)=logits(X,Y,P;h).",
      "This proof is for exact arithmetic on real tokens with masked keys excluded. The batched implementation uses -1e6 for padding (softmax underflows to zero at these scales). FP tests check numerical behavior separately. No exact equivariance claim is made for the upstream encoder."
    ]

@torch.no_grad()
def diagnose(ds,enc,dec,obs):
    tick=time.monotonic()
    old=read(ARCHIVE/'UNIT_TESTS.json')
    ids=[o.id for o in obs]
    assert ids==old['ids']==[0,1,2,3]
    device=read(T/'DEVICE.json')
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    rng=np.random.default_rng(SEED+11)
    moves=[(Rotation.random(random_state=rng).as_matrix(),rng.normal(0,12,size=3)) for _ in range(3)]
    def evaluate(ob):
        h=enc(ob)
        flat=finite(torch.cat(h),'encoder scalars')
        f=[features(o,v) for o,v in zip(ob,h,strict=True)]
        return flat,f,dec(f)
    # Same four singletons, reference batch and three moves as the original gate.
    single=torch.cat([evaluate([o])[2] for o in obs])
    ref_state=rng_state()
    h,f,z=evaluate(obs)
    batch=delta(single,z)
    rows=[]
    count=[len(o.atom) for o in obs]
    states=[]
    for move in moves:
        ob=[ds.obs(i,move=move) for i in ids]
        states.append(rng_state())
        h1,f1,z1=evaluate(ob)
        byid=[delta(l,r) for l,r in zip(z.split(count),z1.split(count))]
        rows.append(dict(rotation=move[0].tolist(),translation=move[1].tolist(),
            canonical_pos_delta=max(delta(a.graph.ref_pos,b.graph.ref_pos) for a,b in zip(obs,ob)),
            canonical_tip_delta=max(delta(a.tip,b.tip) for a,b in zip(obs,ob)),
            encoder_fp32=delta(h,h1),end_to_end_fp32=delta(z,z1),logit_per_id=dict(zip(ids,byid)),
            logits_with_changed_h_only=delta(z,dec([dict(a,site=b['site'],pocket=b['pocket']) for a,b in zip(f,f1)])),
            decoder_canonical_fixed_h=delta(z,dec([dict(b,site=a['site'],pocket=a['pocket']) for a,b in zip(f,f1)]))))
    after=rng_state()
    try:
        # Promote the original coordinates, THEN rotate in the precision under test.
        for dtype,label,head in [(torch.float32,'fp32',dec),(torch.float64,'fp64',copy.deepcopy(dec).double())]:
            fixed=[{k:(v.to(dtype=dtype) if v.is_floating_point() else v) for k,v in r.items()} for r in f]
            base=head(fixed)
            for move,row in zip(moves,rows):
                transformed=[{k:(moved(v,move) if k in COORDS else v) for k,v in r.items()} for r in fixed]
                row['fixed_h_decoder_'+label]=delta(base,head(transformed))
        for move,row,state in zip(moves,rows,states):
            set_state(state)
            hrep,_,zrep=evaluate(obs)
            row['same_input_new_rng_encoder']=delta(h,hrep)
            row['same_input_new_rng_logits']=delta(z,zrep)
            set_state(state)
            _,_,zm=evaluate([ds.obs(i,move=move) for i in ids])
            row['matched_rng_control_difference']=delta(zrep,zm)
            set_state(ref_state)
            hm,_,zm=evaluate([ds.obs(i,move=move) for i in ids])
            row['paired_encoder']=delta(h,hm)
            row['paired_end_to_end']=delta(z,zm)
            # Auxiliary test bypasses the production protein reference frame entirely.
            set_state(ref_state)
            hr,_,zr=evaluate([raw_move(o,move) for o in obs])
            row['unframed_encoder_fp32']=delta(h,hr)
            row['unframed_end_to_end_fp32']=delta(z,zr)
    finally:
        set_state(after)
    maxima={k:max(r[k] for r in rows) for k,v in rows[0].items() if isinstance(v,float)}
    gate=dict(decoder_fp64_lt_1e_10=maxima['fixed_h_decoder_fp64']<1e-10,
              end_to_end_fp32_lt_5e_4=maxima['end_to_end_fp32']<5e-4,
              batch_lt_2e_4=batch<2e-4)
    explanation=('The original maximum is reproduced by a repeat on unchanged coordinates with the same new RNG states. '
                 'Restoring the reference RNG suppresses the discrepancy. The changing encoder scalars dominate the old pipeline error.'
                 if maxima['matched_rng_control_difference']<1e-6 and maxima['paired_end_to_end']<1e-6
                 and maxima['end_to_end_fp32']>1e-5 else 'See paired vs independent RNG trials. Attribution is not exact.')
    result=dict(ids=ids,seed=SEED,transform_seed=SEED+11,device=device,original=old,
        decoder_source_sha256=sha(D/'sigmadesign6/network.py'),batch=batch,trials=rows,max_abs=maxima,
        proof=proof(),attribution=explanation,scope='The original pipeline canonicalizes after each world transform. Fixed-h decoder tests rotate all three coordinate arrays directly without canonicalization. Unframed controls additionally rotate FP32 graph inputs directly.',
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        checks=gate,passed=all(gate.values()),seconds=time.monotonic()-tick,finished=now())
    write(T/'SE3_DIAGNOSIS.json',result)
    print('SE3_DIAGNOSIS',maxima,'batch',batch,gate,'seconds',result['seconds'],flush=True)
    return result
