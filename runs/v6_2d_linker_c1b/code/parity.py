"""Parity against actual v5 pose construction and encoder hook, at identical seeds."""
from runtime_c1b import *

@torch.no_grad()
def parity(data,z,enc,net,tests):
    z.c.dev=next(enc.parameters()).device
    z.c.enc=enc
    z.c.d=enc.native
    audit=[]
    for index,k in zip((0,11,22),(4,8,12)):
        i=panel(data)[index]
        s=z.sample(i)
        x=data.example('c','val',i)
        seed=z.basepath.move.rng(i,SIM_SEED,k,'connection_frame')
        t=z.c.ts[k]
        R,T,_=noise(enc,[x],t.reshape(1))[0]
        u=T/SCALE
        target=z.c.pose(s,u,R,k)
        obs=build(data,[x],[(R,SCALE*u,t)])[0]
        for attr in ('core_pos','tips','pocket_pos'):
            assert torch.equal(getattr(target,attr),getattr(obs,attr)),attr
        for attr in ('ref_pos','x','edge_entity','edge_index','frag_idx_map','mask'):
            assert torch.equal(target.graph[attr],obs.graph[attr]),attr
        obs.stream=seed
        h=z.c.connector_features([target],[seed],k)[0][1]
        row=dict(id=i,n=s.n,k=k,pose_exact=True,graph_exact=True)
        for name,item in [('pocket',obs),('old_ligand',ligand_frame(obs))]:
            torch.manual_seed(seed)
            value=encode(enc,[item])[0]
            row[name+'_frozen_max_abs']=float(finite(value-h,'frozen parity').abs().max())
            b,d=outputs(net,[item],[value],[x])[0]
            b0,d0=outputs(net,[target],[h],[x])[0]
            row[name+'_bond_max_abs']=float((b-b0).abs().max())
            row[name+'_template_max_abs']=float((torch.cat(d)-torch.cat(d0)).abs().max())
        audit.append(row)
        tests['frame_parity']=audit
        save(JOB/'UNIT_TESTS.json',tests)
        assert max(v for key,v in row.items() if key.startswith('pocket_'))<5.e-5,row
