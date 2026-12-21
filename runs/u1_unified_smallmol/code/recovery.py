"""Bounded recovery, preserving effective minibatch size and the hard gates."""
import os, copy, types, json, traceback, time
from safety import TMP, R, read, write, Stop, status
LIMIT=5

def activation_checkpoint(backbone):
    from torch.utils.checkpoint import checkpoint
    import torch
    def wrap(forward):
        def run(self,x,edge,index,entity,batch):
            if not torch.is_grad_enabled() or not self.training:
                return forward(x,edge,index,entity,batch)
            def body(h,e):
                obj=copy.copy(x)
                obj.embedding=h
                return forward(obj,e,index,entity,batch).embedding
            out=copy.copy(x)
            out.embedding=checkpoint(body,x.embedding,edge,use_reentrant=False,preserve_rng_state=True)
            return out
        return run
    for block in backbone.blocks:
        block.forward=types.MethodType(wrap(block.forward),block)

def policy():
    path=R/'RECOVERY.json'
    if path.exists():return read(path)
    return dict(micro=4,activation_checkpoint=False,lr_scale=1.,clip=1.,counts={'GATE0':1})

def incident(exc):
    msg=str(exc)
    low=msg.lower()
    state=read('STATE.json')
    stage=state['stage']
    if stage in ('GPU_CHECK_ONLY','SYMMETRY','GRADIENT_MEMORY','DATA_PASS'):stage='GATE0'
    if stage=='VALIDATE':stage='STAGE1' if state['step']<=4000 else 'STAGE2'
    rec=dict(error=type(exc).__name__,reason=msg,at=state,trace=traceback.format_exc())
    data=policy()
    oom='out of memory' in low or 'peak memory gate' in low or '70 gib' in low
    divergence=any(x in low for x in ('nan','nonfinite','non-finite','non finite','infinite','inf in','inf detected'))
    protected=any(x in low for x in ('leakage','forbidden input','protected write','unapproved cd','outside active split',
                      'database outside','non-train','cd join','geom join','historical dataset loader','inherited exclusions'))
    n=data['counts'].get(stage,0)+1
    path=R/'incidents'/f'{stage}_{n}_{time.time_ns()}'
    path.mkdir(parents=True)
    write(path/'error.json',rec)
    for name in ('UNIT_TESTS.json','CONFIG.json','DEVICE.json','STATE.json','RECOVERY.json'):
        if (R/name).exists():write(path/name,read(name))
    if protected or n>LIMIT:
        write('STOP.json',rec)
        status('HARD_STOP' if protected or divergence else 'RETRY_LIMIT',reason=msg)
        return False
    data['counts'][stage]=n
    retry=False
    if oom:
        data['activation_checkpoint']=True
        retry=data['micro']>1
        data['micro']=max(1,data['micro']//2)
    elif divergence and stage in ('STAGE1','STAGE2'):
        data['lr_scale']*=.5
        data['clip']=max(.25,data['clip']*.5)
        retry=True
    write('RECOVERY.json',data)
    status('RETRY' if retry else 'ENGINEERING_REVIEW',stage_name=stage,count=n,reason=msg)
    return retry
