"""Metrics on corresponding heavy atoms. All edge arrays index the source molecule."""
import numpy as np
def signed(x,ca):
    p=x[np.asarray(ca,int).reshape(-1,4)]
    return np.linalg.det(p[:,1:]-p[:,:1])
def omega(x,ix):
    a,b,c,d=x[np.asarray(ix,int).reshape(-1,4)].transpose(1,0,2)
    v=c-b
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    n,m=np.cross(a-b,v),np.cross(d-c,v)
    return np.rad2deg(np.arctan2((np.cross(n,m)*v).sum(1),(n*m).sum(1)))
def length(x,edges):
    a,b=x[np.asarray(edges,int).reshape(-1,2)].transpose(1,0,2)
    return np.linalg.norm(a-b,axis=1)
def metrics(x,ref,ix):
    x=np.asarray(x,dtype=float)
    rot=omega(x,ix['omega'])
    delta=abs((rot-omega(ref,ix['omega'])+180)%360-180)
    plane=abs((rot+90)%180-90)
    cn=length(x,ix['CN'])
    v=signed(x,ix['ca'])
    s=signed(ref,ix['ca'])
    flip=int((v*s<0).sum())
    out=dict(rmsd_A=float(np.sqrt(np.square(x-ref).sum(1).mean())),
             CN_MAE_A=float(abs(cn-length(ref,ix['CN'])).mean()),
             CN_abs_1p33_A=float(abs(cn-1.33).mean()),omega_plane_deg=float(plane.mean()),
             omega_drift_max_deg=float(delta.max()),flips=flip,centers=len(v),
             flat_CA=int((abs(v)<1e-6).sum()),flip_rate=flip/len(v) if len(v) else None)
    for key in ('seam','closure','ring_cuts','all_cuts'):
        d=length(x,ix[key])
        err=abs(d-length(ref,ix[key]))
        out[key+'_mean_A']=float(d.mean()) if len(d) else None
        out[key+'_max_err_A']=float(err.max()) if len(d) else None
        if key in ('seam','closure'):
            out[key+'_lengths_A']=d.tolist()
            out[key+'_errors_A']=err.tolist()
    return out
