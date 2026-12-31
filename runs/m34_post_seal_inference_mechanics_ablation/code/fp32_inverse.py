"""Keep the original FP32 operation; isolate only failed CUDA eigenproblems."""
import torch,re
from safety import check,write,BL
from unittest.mock import patch

def guarded(field,keys):
    original=field.correct
    native=torch.linalg.pinv
    def call(pos,T,R,t):
        events=[]
        def inverse(x,*args,**kwargs):
            try:
                return native(x,*args,**kwargs)
            except torch.linalg.LinAlgError as exc:
                if (not x.is_cuda or x.dtype!=torch.float32 or x.ndim!=3 or x.shape[-2:]!=(3,3)
                    or kwargs!={'rtol':1.e-5,'hermitian':True} or args or 'converge' not in str(exc)):raise
                check(torch.isfinite(x).all(),'nonfinite inertia')
                # Keep the original batch size and ordering for unaffected matrices.
                y=x.clone()
                while True:
                    match=re.search(r'Batch element (\d+)',str(exc))
                    if not match:raise
                    j=int(match[1])
                    check(j not in events and 0<=j<len(x),'inertia index')
                    events.append(j)
                    y[j]=torch.eye(3,device=x.device,dtype=x.dtype)
                    try:
                        result=native(y,**kwargs)
                        break
                    except torch.linalg.LinAlgError as more:
                        if 'converge' not in str(more):raise
                        exc=more
                for j in events:
                    m=x[j].cpu()
                    inv=native(m,**kwargs)
                    check(inv.dtype==torch.float32 and torch.isfinite(inv).all(),'FP32 CPU pinv')
                    result[j]=inv.to(x.device)
                return result
        with patch.object(torch.linalg,'pinv',inverse):
            out=original(pos,T,R,t)
        if events:
            write(BL/'pinv_audit'/f'{keys[0][0]}_{keys[0][1]}_{len(field.stats)}.json',
                  dict(keys=keys,step=len(field.stats),t=float(t),indices=events,rtol=1e-5,dtype='float32',hermitian=True))
        return out
    field.correct=call
