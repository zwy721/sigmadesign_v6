from geometry_s1a import *
from queue_s1a import job
import geometry
def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and read('GATE0.json')['passed'],'CPU Gate')
    pools,rs=execution()
    e=cpu_engine(rs)
    tasks=[[f'C2_{i}',arm,0] for i in pools['B'] for arm in ['B1','B2','B3','B4']]
    write(TMP/'deco.json',tasks)
    def pocket_gate(*args):
        mech.gates(*args)
        _,_,_,dest,protein,*_=args
        if int((np.linalg.norm(protein-dest,axis=1)<=4.5).sum())<2:args[-1].append('pocket_only')
    done={}
    for i in pools['B']:
        r=rs[f'C2_{i}']
        s,v,x,pk,q=original(e,r,TMP/'B_layout')
        xy=v['core_A'].numpy()
        sel=v['output']
        m=e.z.assess.compose(s,sel,v['core_A']).GetMol()
        Chem.SanitizeMol(m)
        links=[s.atoms[a].tolist() for a in sel]
        occ=set(sum(links,[]))
        for atom in m.GetAtoms():atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        pr=inputs(e,r,'deco')
        if not m.GetRingInfo().NumRings():
            p=dict(mol=m.ToBinary(),keep=list(range(len(xy))),atom=[],active=[])
            example=dict(xyz=xy)
        else:p,example,_=sm.observe(m,xy,s.f.tolist(),occ,pk)
        for arm,gamma in [('parity',1.),('B1',.50),('B2',.25),('B3',.10),('B4',.25)]:
            d=job(r.key,arm,0) if arm!='parity' else TMP/'B_parity'/r.key
            d.mkdir(parents=True,exist_ok=True)
            if not (d/'done.json').exists():
                b=pr.copy()
                if gamma!=1.:
                    b[:,0]*=np.float32(gamma)
                    b/=b.sum(1,keepdims=True)
                    check(np.array_equal(np.argsort(-b[:,1:],kind='stable'),np.argsort(-pr[:,1:],kind='stable')),'nonzero class order')
                with patch.dict(mech.enhanced.__globals__,gates=pocket_gate if arm=='B4' else mech.gates):
                    deco,actions,md,xd=mech.enhanced(p,example,s.pk.xyz.numpy(),b,True,s.rp.numpy(),mech.vdw(s.prot_z))
                sm.record(d/'DI_actions.json',actions)
                ct=sm.geom(md,xd,s.pk.xyz.numpy(),len(xy),links)
                check(deco['valid'] and not (ct['protein'] or ct['intra'] or ct['added_angles_lt85']),'decor gates')
                full,_=sm.stereo(md,xd)
                files={'full':sm.store_mol(full,pk,d/'DI.rdmol')}
                check(len(Chem.GetMolFrags(full))==1 and Chem.MolFromSmiles(Chem.MolToSmiles(full)) is not None,'valid')
                occ45,polar=final_contacts(s,pk,files)
                out=dict(success=1,strict=int(deco['attached']>0),added=deco['attached'],failure=[])
                sm.record(d/'done.json',dict(key=r.key,arm=arm,gamma=gamma,output=out,files=files,accept=1,
                    bag=r.bag,rank=0,occ=occ45,old_occ=old_contacts(r,s,pk)[0],polar=polar,terminal=r.terminal,
                    risk=mech.risk(e,s,v),actions=sha(d/'DI_actions.json')))
            if arm=='parity':
                check(sha(d/'DI.rdmol')==r.world_sha256 and (d/'DI_actions.json').read_bytes()==(Path(r.picked)/'DI_actions.json').read_bytes(),'CPU parity')
            else:done[f'{r.key}/{arm}/0']=sha(d/'done.json')
        if len(done)%40==0:status('DECO',n=len(done))
    check(len(done)==292,'B')
    write(TMP/'deco_done.json',done)
    status('DECO_PASS',n=len(done))
if __name__=='__main__':run()
