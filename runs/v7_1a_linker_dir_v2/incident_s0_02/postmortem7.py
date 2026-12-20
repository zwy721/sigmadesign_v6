"""Read-only CPU reconstruction after the parity STOP. Does not resume or certify a GPU gate."""
from base7 import *
from types import SimpleNamespace
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and read('STOP.json')['reason']=='C0 parity'
import train7 as tr
from train7 import torch,lk,be,reader
import gpu4,model_v15

@torch.no_grad()
def inspect_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    files={pathkey(p):sha(p) for p in (C0,CKPT,LINK/'best_linker_c1b.pt',ARM/'best_armA_cd_scratch.pt')}
    lock=read('INPUT_LOCK.json')
    expected=historical(OLD,'FROZEN_AFTER.json')['before']
    dev=torch.device('cpu')
    enc=gpu4.encoder(dev)
    c0=lk.baseline(enc.width,dev)
    def load(m,p):
        m.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['decoder'])
        return m.eval().requires_grad_(False)
    edge=load(lk.C1(enc.width),LINK/'best_linker_c1b.pt')
    dec=load(model_v15.DecorationDecoder(enc.width),ARM/'best_armA_cd_scratch.pt')
    after={k:gpu4.finger(m) for k,m in dict(SigmaDock=enc,C1b=edge,C0=c0,Deco_ArmA=dec).items()}
    write('FROZEN_AFTER.json',dict(before=expected,after_cpu_reload=after,
        original_GPU_load_matched=True,post_stop_live_gpu_hash_available=False,
        checkpoint_before={k:lock[k] for k in files},checkpoint_after=files,
        files_match=all(lock[k]==v for k,v in files.items()),parameters_match=after==expected,
        training_steps=0,backward_executed=False,scope='Original process exited during no_grad. CPU reload only.'))
    be.engine=SimpleNamespace(enc=enc,direction=c0,dev=dev)
    tr.reset(SEED)
    v2=tr.head(learn=True)
    a,b=c0.state_dict(),v2.state_dict()
    diff=[k for k in a if not torch.equal(a[k],b[k])]
    report=dict(scope='CPU-only, independent feature evaluation on three training examples. Does not replace GPU test.',
        state_entries=len(a),differing_state_entries=diff,parameters=sum(p.numel() for p in c0.parameters()),
        training=[c0.training,v2.training],trainable_parameters=[sum(p.numel() for p in m.parameters() if p.requires_grad) for m in [c0,v2]],
        GPU_observed=read('UNIT_TESTS.json')['c0_max_diff'],GPU_reason_unresolved=True)
    write('CPU_DIAGNOSIS.json',report)
    db=reader.connect(B,'cd_linker_bare')
    rows=db.execute("SELECT id,parent,n FROM examples WHERE split='train' ORDER BY id LIMIT 3").fetchall()
    with (T/'pairs.csv').open() as f:
        ps={int(r['id']):r['pocket_sha256'] for r in csv.DictReader(f) if r['split']=='train'}
    be.sol=be.solver()
    be.pockets=SimpleNamespace(dbs=model_v15.Pockets().db)
    data=tr.Data({'train':{i:(g,None,ps[i],n) for i,g,n in rows}})
    xs=data.batch(data.index)
    obs=tr.obs_for(data,xs,[.05,.30,.75])
    hidden=enc(obs)
    def forward(m):
        return torch.cat([v for _,parts in lk.outputs(m,obs,hidden,xs,True) for v in parts])
    v,w=forward(c0),forward(v2)
    report.update(train_ids=data.index,CPU_slot_count=v.numel(),CPU_max_diff=float((v-w).abs().max()),
        CPU_mismatches=int(torch.count_nonzero(v!=w)),cuda_initialized=torch.cuda.is_initialized())
    write('CPU_DIAGNOSIS.json',report)
    print(report)
if __name__=='__main__':inspect_cpu()
