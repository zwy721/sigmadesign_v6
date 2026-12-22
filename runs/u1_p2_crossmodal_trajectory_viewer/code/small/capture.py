"""Re-run the first qualifying sealed protein-only slot; record, never change, sampler states."""
from safety import *
import csv,protocol,infer
from unittest.mock import patch

def select():
    cfg=read('CONFIG.json')
    with (SEAL/'SLOTS.csv').open() as fp:
        hits=sorted((r for r in csv.DictReader(fp) if r['arm']=='C_U1_A3_D2'
            and int(r['id']) in cfg['panels']['strict']
            and all(float(r[v]) for v in ('success','edited','has_suffix','added'))),key=lambda r:int(r['slot']))
    r=hits[0]
    h=cfg['pockets'][int(r['id'])]['pocket']
    check(h==POCKET and int(r['slot'])==0 and int(r['seed'])==14317,'slot selection')
    lock,=[v for v in read(SEAL/'GENERATION_LOCK.json')['slots'] if v['arm']==r['arm'] and v['slot']==0]
    check(lock['D2']['world_sha256']==r['world_sha256'],'sealed digest')
    fixed(SEALED,r['world_sha256'])
    protocol.npz=lambda key:SEAL/'.work/protein'/(key+'.npz')
    fixed(protocol.npz(h),cfg['protein_npz'][h])
    infer.proteins=lambda:{h:protocol.unpack(h)}
    return r,len(hits)

def replay(engine,r,count,events,hooks):
    import numpy as np,torch
    from rdkit import Chem
    h=POCKET
    sd=int(r['seed'])
    z=engine.z
    bag=engine.propose(h,sd)
    archive=read(SEAL/'.work/C/0000/proposal.json')
    check(bag['bag']==archive['bag'] and bag['attempts'][0]['status']=='feasible','proposal')
    pk=engine.src.pocket(h)
    def world(x):
        return (x.cpu().double()@pk['frame']['axes'].double().T+pk['frame']['origin'].double()).numpy()
    parts=[]
    simulate=engine.simulate
    instrument=z.instrument
    finish=z.finish
    def snap(t,k,sel):
        s=z.sample(t.i)
        p=z.pose(s,t.T,t.R,k).core_pos
        pairs=[list(map(int,s.atoms[e].tolist())) for e in sel]
        w=world(p)
        check(np.isfinite(w).all() and len(w)==len(s.f),'state')
        parts[-1]['frames'].append(dict(k=k,t=float(z.spec(t.arm)['time'][k]),links=pairs,
            refresh=bool(t.fresh or k==17),world=w.tolist()))
    def observe(pack,k,debug):
        for t in pack:snap(t,k,t.h.sel)
        return instrument(pack,k,debug)
    def terminal(t):
        snap(t,17,t.output)
        return finish(t)
    def segment(s,sd,name,*args,**kw):
        parts.append(dict(arm=name,keys=list(s.keys),fid=s.f.tolist(),frames=[]))
        row,v=simulate(s,sd,name,*args,**kw)
        check(np.array_equal(world(v['core_A']),parts[-1]['frames'][-1]['world']),'segment endpoint')
        parts[-1]['terminal']=row['terminal']
        return row,v
    run=TMP/'C'/str(time.time_ns())
    with patch.object(z,'instrument',observe),patch.object(z,'finish',terminal),patch.object(engine,'simulate',segment):
        doc=engine.branch(h,sd,bag['bag'],run,True)
    check([len(p['frames']) for p in parts]==[18,10,12,10],'four complete segments')
    result=doc['results']['D2']
    audit=doc['audit']
    check(result['edited'] and result['output']['success'] and result['output']['strict'] and
          int(r['added'])==result['output']['added']==2,'sealed workflow')
    file=TMP/result['files']['full']['path']
    a,b=[Chem.Mol(f.read_bytes()) for f in (file,SEALED)]
    def identity(m):
        return ([u.GetAtomicNum() for u in m.GetAtoms()],
                sorted((u.GetBeginAtomIdx(),u.GetEndAtomIdx(),u.GetBondTypeAsDouble()) for u in m.GetBonds()),
                Chem.MolToSmiles(m))
    check(identity(a)==identity(b) and events==[MODEL.name],'chemical identity & one weight')
    delta=np.linalg.norm(a.GetConformer().GetPositions()-b.GetConformer().GetPositions(),axis=-1)
    err=float(delta.max())
    check(err<1e-4,'atomwise comparison')
    files=[run/k/'suffix/bare.rdmol' for k in ('common','edit_A3')]+[file]
    for path,segment in zip(files[:2],parts[1::2]):
        m=Chem.Mol(path.read_bytes())
        check(np.max(np.abs(m.GetConformer().GetPositions()-segment['frames'][-1]['world']))<1e-4,'bare')
    check(sha(file)==r['world_sha256'],'replay digest')
    write(TMP/'sm.json',dict(parts=parts,row=r,proposal=bag,pocket=h,qualifying=count,
          files=[str(f.relative_to(TMP)) for f in files],audit={k:audit[k] for k in
            ['index','before','after','current','candidate','threshold']},checks=dict(hooks=hooks,events=events,
            max_atom_error_A=err,errors_A=delta.tolist(),sha256=sha(file),sealed_sha256=r['world_sha256'],
            identical_topology=True),origin=pk['frame']['origin'].tolist(),axes=pk['frame']['axes'].tolist()))
    status('SEALED_PARITY',frames=[len(p['frames']) for p in parts],error=err)
if __name__=='__main__':
    hooks=hook_test()
    verify_code()
    for key,h in IGSO.items():fixed(TMP/'igso'/IG/key,h)
    row,count=select()
    dev=infer.setup()
    import torch
    with torch.no_grad():
        engine,events=infer.build(dev)
        replay(engine,row,count,events,hooks)
    infer.ownership()
