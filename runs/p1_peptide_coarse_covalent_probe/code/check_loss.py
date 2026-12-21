"""Independent checks against NumPy geometry and central finite differences. CPU only."""
from safety import *
from covalent import terms,precalc
import numpy as np
import torch
from geometry import length,omega,signed

def reference(y,x):
    ix=x.ix
    d0=x.xyz
    f=lambda key:length(y,ix[key])-length(d0,ix[key])
    weight=np.array([1+(pair in ix['ring_cuts']) for pair in ix['all_cuts']])
    def ch(a):
        q=a[np.array(ix['ca'])]
        return signed(a,ix['ca'])/np.linalg.norm(q[:,1:]-q[:,:1],axis=2).prod(1)
    v,u=ch(y),ch(d0)
    return np.array([(weight*f('all_cuts')**2).mean(),(f('angle13')**2).mean(),
        (np.sin(np.deg2rad(omega(y,ix['omega'])))**2).mean(),
        np.mean((v-u)**2+np.maximum(.5*np.abs(u)-np.sign(u)*v,0)**2)])
def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'cpu')
    conf=read('CONFIG.json')
    fixed(W/'graphs.pt',conf['graph_sha'])
    data=torch.load(W/'graphs.pt',map_location='cpu',weights_only=False)
    errors=[]
    rng=np.random.default_rng(SEED)
    for key in conf['ids']:
        for s in 'BC':
            x=data[key][s]
            const=precalc(x,'cpu')
            idx,w,d,h,v=const
            # Use the exact same float constants when testing the prediction-coordinate Jacobian.
            z=x.xyz+rng.normal(0,.16,size=x.xyz.shape)
            y=torch.tensor(z,requires_grad=True)
            v=terms(y,const)
            diff=abs(v.detach().numpy()-reference(z,x)).max()
            r,_=np.linalg.qr(rng.normal(size=(3,3)))
            r[:,0]*=np.linalg.det(r)
            rotated=terms(torch.tensor(z@r+np.array([7.,-5.,1.])),const)
            inv=(rotated-v.detach()).abs().max().item()
            u=torch.tensor(rng.normal(size=z.shape))
            u/=u.norm()
            eps=1e-5
            fd=(terms(y.detach()+eps*u,const)-terms(y.detach()-eps*u,const))/(2*eps)
            grad=torch.stack([(torch.autograd.grad(t,y,retain_graph=True)[0]*u).sum() for t in v])
            err=float((grad-fd).abs().max())
            check(diff<1e-6 and err<1e-7 and inv<1.e-9,'sparse geometry derivative')
            errors.append([float(diff),err,inv])
    result=dict(n=len(errors),max_numpy_delta=max(x[0] for x in errors),
        max_directional_derivative_error=max(x[1] for x in errors),max_SE3_delta=max(x[2] for x in errors),
        fp64_cpu_test=True,training_dtype='FP32')
    write('COV_TESTS.json',result)
    status('LOSS_PASS',**result)
if __name__=='__main__':main()
