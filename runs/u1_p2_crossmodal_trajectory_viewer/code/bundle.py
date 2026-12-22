"""Make a sealed, portable data bundle. CPU only. All positions are in world angstroms."""
from safety import *
from peptide import P2,CASES,slot
import math, numpy as np, torch
from rdkit import Chem
from scipy.spatial.distance import cdist
from samples import sample
from depiction import molecule
from geometry import metrics,length
from force6 import soft, radii

def xyz(x,d=5):
    return np.asarray(x,dtype=float).round(d).tolist()

def vocab():
    fixed(BANK,HASHES[BANK])
    bank=torch.load(BANK,map_location='cpu',weights_only=True)
    del bank['920/C1CCCCCCCCC1']
    check(len(bank)==2183,'vocabulary size')
    return {Chem.MolToSmiles(Chem.MolFromSmiles(k.split('/',1)[1]),True) for k in bank}

class Pocket:
    def __init__(self,c,origin,axes,local,z,edges,target):
        self.o=np.asarray(origin).reshape(3)
        self.a=np.asarray(axes)
        self.p=torch.as_tensor(local).float()
        self.world=self.p.double().numpy()@self.a.T+self.o
        self.z=np.asarray(z).astype(int)
        self.edges=edges
        self.near=cdist(target,self.world).min(0)<=7.
        self.r=radii(self.z)
        self.c=c
    def frame(self,y,v,k,t,phase,**extra):
        m=self.c['models'][v]
        f=dict(x=xyz(y),v=v,k=k,t=t,phase=phase,clash=[],**extra)
        if len(y):
            local=torch.tensor((np.asarray(y)-self.o)@self.a,dtype=torch.float32)
            rad=radii(m['z'])
            stats=soft(local,self.p,rad,self.r)
            d=(local[:,None]-self.p[None]).norm(dim=2)
            pairs=torch.nonzero(d<.75*(rad[:,None]+self.r[None])).tolist()
            check(len(pairs)==stats['pairs75'],'soft contact pairs')
            for _,j in pairs:self.near[j]=True
            f.update(clash=pairs,e85=stats['E85'],near=stats['min_protein_A'])
            if not self.c['pep']:
                allowed=np.triu(np.ones((len(y),len(y)),bool),1)
                for a,b,_,typ in m['bonds']:
                    if typ!='link':allowed[min(a,b),max(a,b)]=False
                for a,b in extra['links']:allowed[min(a,b),max(a,b)]=False
                f.update(hardP=int((d<1.50).sum()),hardL=int(((cdist(y,y)<1.60)&allowed).sum()))
        self.c['frames'].append(f)
        return f
    def finish(self):
        # Use the final molecule's principal axes for the initial camera only.
        y=np.array(self.c['frames'][-1]['x'])
        _,_,cam=np.linalg.svd(y-y.mean(0),full_matrices=False)
        cam[2]=np.cross(cam[0],cam[1])
        self.c['camera']=xyz(cam,10)
        keep=np.flatnonzero(self.near)
        mapping={int(a):i for i,a in enumerate(keep)}
        b=[[mapping[i],mapping[j]] for i,j in np.asarray(self.edges).T.tolist() if i<j and i in mapping and j in mapping]
        self.c['pocket']=dict(z=self.z[keep].tolist(),x=xyz(self.world[keep],4),b=b,full=len(self.z))
        for f in self.c['frames']:
            f['clash']=[[i,mapping[j]] for i,j in f['clash']]
        return self.c

def peptide(k,data,config,known):
    row=next(e for e in read(P2/'.work/roster.json') if e[0]==k)
    r,ls,m,prot,_=sample(row)
    x=data[k]['Bplus']
    ref=x.xyz
    check(np.array_equal(ref,m.GetConformer().GetPositions()),'source atom mapping')
    g=x.graph
    model=molecule(m,g.frag_idx_map[x.P:x.P+x.N],known,ls,x.ix)
    check(model['z']==g.x[x.P:x.P+x.N,0].int().tolist(),'peptide element order')
    seed=config['seeds'][k][0]
    ident='4BVG' if k==CASES[0] else k.upper()
    kinds=['线肽','NCAA 肽','环肽','大环肽']
    title=['线肽对接','NCAA 肽对接','8 aa 环肽对接','14 aa 大环肽对接'][CASES.index(k)]
    c=dict(id=ident,key=k,kind=kinds[CASES.index(k)],title=title,pep=True,aa=r['aa'],seq=r['sequence'],
           seed=seed,models=[model],ref=xyz(ref),frames=[],centers=len(x.ix['ca']),src=row[1],
           cycle=r['closure_type'],refCut=length(ref,model['closure']).tolist())
    pk=Pocket(c,x.origin,x.axes,g.ref_pos[:x.P],g.x[:x.P,0],g.edge_index[:,g.edge_entity==6],ref)
    raw=np.load(W/(k+'.npy'),allow_pickle=False)
    check(raw.shape==(18,x.N,3) and np.isfinite(raw).all(),'world stack')
    for i,y in enumerate(raw):
        a=metrics(y,ref,x.ix)
        fr=pk.frame(y,0,i,config['grid']['time'][i],'反向扩散',rmsd=a['rmsd_A'],cn=a['CN_MAE_A'],
             omega=a['omega_plane_deg'],flip=a['flips'],seam=a['closure_mean_A'],
             err=a['closure_max_err_A'],worst=a['ring_cuts_max_err_A'],
             stretches=xyz(abs(length(y,model['ring'])-length(ref,model['ring'])),6))
    target=read(slot(k))['row']
    for key,field in [('rmsd','rmsd_A'),('e85','E85'),('omega','omega_plane_deg'),('cn','CN_MAE_A'),
                      ('flip','flips'),('err','closure_max_err_A'),('worst','ring_cuts_max_err_A')]:
        if fr[key] is not None:check(abs(fr[key]-target[field])<1e-5,k+' '+key)
    check(len(fr['clash'])==target['pairs75'],'terminal soft')
    return pk.finish()

def small(sm,known):
    r=sm['row']
    pk=np.load(Path(os.environ['V6'])/('runs/u1_official100_seal/.work/protein/'+sm['pocket']+'.npz'),allow_pickle=False)
    mol=[Chem.Mol((W/f).read_bytes()) for f in sm['files']]
    final=mol[-1].GetConformer().GetPositions()
    phases=sm['parts']
    model=[]
    for i,(m,part) in enumerate(zip(mol,[phases[0],phases[2],phases[3]])):
        ids=part['fid'][:]
        if i==2:ids.extend([2,3])
        bag=list(map(int,r['input_bag' if not i else 'final_bag'].split()))
        model.append(molecule(m,ids,known,bag=bag))
        check(ids==model[-1]['fid'],'ordered atoms')
    check(mol[-1].GetNumAtoms()==int(r['heavy']) and model[-1]['z'][-2:]==[17,17],'two terminal chlorines')
    c=dict(id='U1 · 0000',title='小分子生成',kind='小分子',seed=int(r['seed']),key='C_U1_A3_D2',
           pep=False,models=model,frames=[],ref=None,bag=sm['proposal']['bag'],proposal=sm['proposal']['attempts'][0],
           edit=sm['audit'],scores={v:float(r[v]) for v in ['score','min','dock','QED','SA']},hash=sm['pocket'])
    p=Pocket(c,sm['origin'],sm['axes'],pk['g_pos'],pk['element'],pk['g_edge_index'][:,pk['g_edge_entity']==6],final)
    p.frame([],0,None,None,'空白口袋',links=[])
    for i,seg in enumerate(phases):
        phase=['主轨扩散','A3 精修','换核回拨','换核后 A3'][i]
        fs=seg['frames']
        start=[0,8,6,8][i]
        check([f['k'] for f in fs]==list(range(start,18)),'segment times')
        for j,f in enumerate(fs):
            if i in (1,3) and j==0:
                check(c['frames'][-1]['x']==xyz(f['world']),'suffix input')
                c['frames'][-1]['nextStart']=dict(k=8,t=f['t'],links=f['links'],refresh=f['refresh'])
                continue
            ix=0 if i<2 else 1
            p.frame(f['world'],ix,f['k'],f['t'],phase,links=f['links'],refresh=f['refresh'],segment=i)
    f=phases[-1]['frames'][-1]
    bare=mol[1].GetConformer().GetPositions()
    check(np.max(np.abs(final[:len(bare)]-bare))<1e-4,'D2 mapping')
    p.frame(bare,1,None,None,'D2 挂接前',links=f['links'])
    end=p.frame(final,2,None,None,'D2 挂接后',links=f['links'])
    check(len(end['clash'])==int(r['pairs75']) and abs(end['e85']-float(r['E85']))<1e-5,'D2 contacts')
    return p.finish()

def main():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    torch.set_num_threads(1)
    known=vocab()
    cfg=read(P2/'CONFIG.json')
    fixed(P2/'.work/graphs.pt',cfg['graph_sha'])
    data=torch.load(P2/'.work/graphs.pt',map_location='cpu',weights_only=False)
    peps=[peptide(k,data,cfg,known) for k in CASES]
    sm=read(W/'sm.json')
    full=[small(sm,known),*peps]
    checks=read(W/'pep_check.json')
    for k,c in zip(CASES,peps):
        checks[k]['display_max_A']=float(np.linalg.norm(np.array(c['frames'][-1]['x'])-read(slot(k))['world'],axis=1).max())
    ref=Chem.Mol((W/sm['files'][-1]).read_bytes()).GetConformer().GetPositions()
    sc=sm['checks']
    sc['display_max_A']=float(np.linalg.norm(np.array(full[0]['frames'][-1]['x'])-ref,axis=1).max())
    check(sc['sha256']==sc['sealed_sha256'] and len(checks)==8,'inputs')
    maximum=max([sc['display_max_A'],sc['max_atom_error_A']]+[max(a.get('display_max_A',0),
        a.get('captured_max_A',0),a['max_atom_error_A'],a['delta_rmsd_A']) for a in checks.values()])
    check(maximum<1e-4,'endpoint gate')
    devices=[read(W/('device_'+k+'.json')) for k in ['pep','small']]
    check(devices[0]['uuid']==devices[1]['uuid'],'one device')
    write('PARITY_CHECK.json',dict(passed=True,checkpoint_sha256=HASHES[U1],threshold_A=1e-4,
         method='max_i ||world[i] - sealed[i]||2, atom order, no alignment',gpu=devices[0]['physical'],
         gpu_name=devices[0]['name'],deterministic_fp32=True,tf32=False,amp=False,max_including_html_A=maximum,
         U1=dict(sc,arm=sm['row']['arm'],seed=14317,slot=0,eligible=sm['qualifying'],pocket=sm['pocket'],
             links=[{k:v for k,v in f.items() if k!='world'} for seg in sm['parts'] for f in seg['frames']],
             segment_terminal_hashes=[v['terminal'] for v in sm['parts']]),
         P2=dict(training=read(W/'trained.json'),original_seeds=checks),
         cases=[dict(key=c['key'],seed=c['seed'],frames=len(c['frames']),final={k:v for k,v in c['frames'][-1].items()
            if k not in ('x','stretches')}) for c in full]))
    (W/'data.json').write_text(json.dumps(full,separators=(',',':'),ensure_ascii=False,allow_nan=False))
    for c in full:print(c['id'],len(c['frames']),len(c['pocket']['z']),c['frames'][-1].get('rmsd'),c['frames'][-1]['e85'])
if __name__=='__main__':main()
