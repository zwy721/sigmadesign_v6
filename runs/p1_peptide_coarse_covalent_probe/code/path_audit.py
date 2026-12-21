"""Trace the real pose readout, using forward hooks only. No synthetic gradient or extra loss."""
from collections import Counter
from safety import check
import torch
from sigmadock.chem.processing import get_lig_idxs

def cause(name):
    if '.rad_func.10.' in name:return 'no_inter_fragment_edges'
    if name.startswith('force_block.so2_conv_1.rad_func.') and name.split('.')[3] in ('2','6','7','8'):
        return 'force_destination_not_ligand_atom'
    if name.startswith('blocks.5.ga.so2_conv_1.rad_func.7.'):return 'last_protein_virtual_no_path_to_force'
    if name=='force_block.so2_conv_2.so2_m_conv.1.fc.weight':return 'm2_absent_from_l1'
    if name=='force_block.proj.bias':return 'l0_bias_absent_from_l1'
    return None

def structurally_zero(net):
    return {k:cause(k) for k,p in net.backbone.named_parameters() if cause(k)}

def trace(net):
    check(not net.backbone.ligand_ligand_interactions,'unexpected interfragment setting')
    trace_rows=[]
    def edges(m,args,kwargs):
        b=args[0] if args else kwargs['data']
        keep=b.mask[b.edge_index[0]]&b.mask[b.edge_index[1]]
        src,dst=b.edge_index[:,keep]
        types=b.edge_entity[keep]
        selected=torch.zeros_like(b.mask,dtype=torch.bool)
        selected[get_lig_idxs(b.node_entity,mask=b.mask)]=True
        first=torch.bincount(types[~selected[dst]],minlength=11)
        used=torch.bincount(types[selected[dst]],minlength=11)
        parents=selected.clone()
        parents[src[selected[dst]].unique()]=True
        prev=torch.bincount(types[parents[dst]],minlength=11)
        trace_rows.append(dict(totals=(first+used).tolist(),last=used.tolist(),penultimate=prev.tolist()))
    handle=net.backbone.register_forward_pre_hook(edges,with_kwargs=True)
    return trace_rows,handle

def confirm(net,nonzero,rows):
    names=[k for k,p in net.backbone.named_parameters()]
    expected=structurally_zero(net)
    actual={n:cause(n) for n,v in zip(names,nonzero.tolist(),strict=True) if not v}
    check(len(rows)==4,'forward trace')
    check(all(not r['totals'][10] and not r['penultimate'][7] and not any(r['last'][j] for j in [2,6,7,8])
              for r in rows),'edge graph connectivity mismatch')
    check(actual==expected,'unexpected inactive or active parameters '+str(set(actual)^set(expected)))
    return dict(names=actual,groups=Counter(actual.values()),edge_counts=rows)

def check_policy(cfg,gate):
    q=cfg['calibration']
    check(q['high_noise_excluded'] and abs(q['pooled_ratio']-.25)<1e-6,'incorrect calibration')
    seen=None
    for s in 'BC':
        t=q['by_mode'][s]
        report=t['structural']
        zeros=report['names']
        check(t['all_finite']==948 and t['finite_nonzero']==871 and t['per_pair']==[871]*4,'gradient counts')
        check(len(zeros)==77 and all(reason and cause(name)==reason for name,reason in zeros.items()),'unexplained zero')
        check(seen is None or zeros==seen,'B and C inactive sets differ')
        seen=zeros
        check(.20<=t['ratio']<=.30,'per-strategy calibration')
        check(len(report['edge_counts'])==4 and all(not r['totals'][10] and not r['penultimate'][7]
              and not any(r['last'][i] for i in [2,6,7,8]) for r in report['edge_counts']),'invalid routing')
    check(max(gate['p0_deltas'].values())<1.e-4,'P0 step 0 mismatch')
