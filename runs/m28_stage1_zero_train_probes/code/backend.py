from panels import *
from cards28 import precision
import time
def make(stage,rank):
    os.environ['OUT']=str(TMP/f'engine_{stage}_{rank}')
    precision(stage+'_'+str(rank))
    import torch, sampler as sm, empty_sites
    from unified_model import UnifiedModel
    torch.set_grad_enabled(False)
    torch.manual_seed(642011)
    fixed(WEIGHT,W_SHA)
    doc=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    st=doc['model']
    net=UnifiedModel(doc['hp'],st['editor_head.chem'],st['editor_head.degree'])
    sd={k:v for k,v in st.items() if not k.startswith(('pep_editor_head.','pep_bag_head.'))}
    net.load_state_dict(sd,strict=True)
    check(all(torch.equal(v,sd[k]) for k,v in net.state_dict().items()),'small-molecule weight')
    net.denoiser.diffuser._so3_diffuser.set_device(torch.device('cuda'))
    net.eval().requires_grad_(False).to('cuda')
    check(all(not p.requires_grad and p.dtype==torch.float32 for p in net.parameters()),'frozen')
    src=get_src()
    pp=read(B/'ASSETS.json')['pocket_payload_sha256']
    src.allow=set(pp)
    for h in pp:
        for conn in src.pdb:
            blob=conn.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if blob:break
        check(hashlib.sha256(blob[0]).hexdigest()==pp[h],'payload')
    sm.Sampler.decorate=empty_sites.decorate
    e=sm.Sampler(src,net,.79)
    print('READY',stage,rank,flush=True)
    return sm,e

def tracer(e,task,k):
    import torch
    z=e.z;s=z.sample(task.i)
    ob=z.pose(s,task.T,task.R,k)
    x,y=ob.core_pos,ob.tips
    sel=task.h.sel
    ids=torch.tensor([int(s.off[i])+j for i,j in sel.items()],dtype=torch.long)
    d,_,ca,cb=z.assess.params(s,ids,x,y)
    a,b=s.atoms[s.col[ids]].T;u,v=s.opt[ids,:2].T
    prot=(x[:,None]-s.p).norm(dim=-1).amin(1)
    near=torch.stack([prot[s.f==i].min() for i in range(s.n)])
    return dict(k=k,t=float(ob.t) if hasattr(ob,'t') else z.spec('M2_OPEN_BASE')['time'][k],
        min_protein_A=float(prot.min()),max_nearest_A=float(near.max()),centroid_A=float((x.mean(0)-s.center).norm()),
        max_offset_A=float((task.T*z.SCALE-s.center).norm(dim=-1).max()),radius_A=s.radius,
        edges=list(sel),anchors_A=d.tolist(),cos_u=ca.tolist(),cos_v=cb.tolist(),
        u_to_b_A=(y[u]-x[b]).norm(dim=1).tolist(),v_to_a_A=(y[v]-x[a]).norm(dim=1).tolist(),
        bad_direction=int((((ca<.35)&(s.rank[s.f[a]]>=2))|((cb<.35)&(s.rank[s.f[b]]>=2))).sum()))
def diag(rank):
    from unittest.mock import patch
    sm,e=make('diag',rank)
    import dual
    z=e.z
    _,rows=load_panels()
    need=5
    old=dual.combine
    def observe(states,k,*args):
        trace.append(tracer(e,states[0],k))
        return old(states,k,*args)
    for r in rows[rank::2]:
        path=TMP/'diagnostic'/str(r['slot'])
        f=path/'row.json'
        if not f.exists():
            trace=[];h=r['pocket'];sd=r['seed']
            s=e.sample(h,r['bag'],e.src.pocket(h),path)
            prior=z.start(s.i,sd)
            with patch.object(dual,'combine',observe):
                row,v=e.simulate(s,sd,sm.MAIN,path/f'run{os.getpid()}',prior)
            check(row['status']!='severe_motion_guard','guard')
            write(f,dict(slot=r['slot'],k=len(r['bag']),seed=sd,main=row,trace=trace))
        row=read(f)['main']
        fail=row.get('bad_direction') or row.get('escaped')
        print('auditing',r['slot'],fail,flush=True)
        if fail:need-=1
        if not need:break
    check(not need,'not enough failing slots')
def audit():
    a=[]
    for f in sorted((TMP/'diagnostic').glob('*/row.json'),key=lambda f:int(f.parent.name)):
        x=read(f);q=x['main']
        if q.get('bad_direction') or q.get('escaped'):
            check([r['k'] for r in x['trace']]==list(range(17)),'trace')
            a.append({k:x[k] for k in ('slot','k','seed','trace')}|{k:q[k] for k in ['bad_direction','escaped','connected','terminal']})
    check(len(a)==10,'diagnostic')
    pr=read(protocol/'PROTOCOL.json');cal=read(protocol/'checks/calibration.json')
    grid=pr['grids']
    write(B/'CODE_AND_TRAJ_AUDIT.json',dict(pins=sha(R/'code/upstream.sha256'),MAIN=grid['M2_OPEN_BASE'],W=grid['M2_OPEN_W1_UNCOND'],
        choice='probe.refresh/choose, tree_decode.forest_open: stable descending Pair-NoBond >= -4.59511985 (terminal 0), acyclic capacity, tree DP port reassignment, open-component feasibility guard, aromatic fallback. W freezes connected terminal edges only and reassigns ports.',
        trigger='eligible = complete and connected. W iff eligible and (not success or E90 > 0). Already covers all eligible bad_direction and escaped. Disconnected cannot seed W.',
        native='dual.field: cross-fragment pairs. clamp(alpha * relu(c-r),0,cap), hop<=2 zero, hop3 c=2.2 A, hop>=4 c=2.6 A. t<=.35. MAIN gain zero. W gain L. force6 adds M * relu(.90*sum_Bondi-r) capped per pair, atom cap 2*cap. Global molecule scale.',
        caps=pr['caps'],cap=cal['cap'],alpha=cal['alpha'],trace_definition='pre-update; dynamic graph; protein masked heavy; lengths in A; direction gate .35 on rank>=2',
        trajectories=a,by_step=[dict(k=j,bad=sum(bool(x['trace'][j]['bad_direction']) for x in a),
            escaped=sum(u['max_nearest_A']>5 or u['max_offset_A']>u['radius_A']+1 for u in (x['trace'][j] for x in a))) for j in range(17)]))
    print('TRAJECTORY_AUDIT_DONE')
