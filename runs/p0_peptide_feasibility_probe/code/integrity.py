"""Independent CPU check of the native fragment map, ports and reversible transforms."""
from safety import *
from samples import sample,group,name
from geometry import metrics,signed
from collections import defaultdict,Counter
import numpy as np
from rdkit import Chem
import torch
from torch_geometric.data import Batch
from sigmadock.diff.denoiser import SigmaDockDenoiser as Denoiser
from sigmadock.oracle import HPARAMS
from scipy.spatial.transform import Rotation

def check_frame(x,i):
    b=Batch.from_data_list([x.graph.clone()])
    z=b.ref_pos/HPARAMS.general.dimensional_scale
    c,_=Denoiser.get_fragment_com_and_rot(z,b)
    t=c[0]
    u=torch.tensor(Rotation.random(len(t),random_state=SEED+i).as_matrix()).float()
    dt=torch.from_numpy(np.random.default_rng(SEED+i).normal(0,1.3,size=t.shape)).float()
    f=Denoiser.get_transformations_from_rototranslations
    moved=f(z,b,t,u,dt)
    back=f(moved,b,t+dt,u.transpose(1,2),-dt)
    check(torch.equal(z[:x.P],moved[:x.P]),'receptor moved')
    w=(back[x.P:x.P+x.N].double()*HPARAMS.general.dimensional_scale@x.axes.T+x.origin).numpy()
    stats=metrics(w,x.xyz,x.ix)
    mx=float(np.linalg.norm(w-x.xyz,axis=1).max())
    check(mx<1e-4 and stats['flips']==0 and (stats['ring_cuts_max_err_A'] or 0)<1e-4,'native inverse')
    # Isolate FP32 rounding from the algebra of reversible rigid transforms.
    exact=z.double()
    scale=HPARAMS.general.dimensional_scale
    exact[x.P:x.P+x.N]=((torch.from_numpy(x.xyz)-x.origin)@x.axes)/scale
    R64=torch.tensor(Rotation.random(len(t),random_state=SEED+i).as_matrix())
    T64=t.double()
    dt64=dt.double()
    moved64=f(exact,b,T64,R64,dt64)
    back64=f(moved64,b,T64+dt64,R64.transpose(1,2),-dt64)
    w64=(back64[x.P:x.P+x.N]*scale@x.axes.T+x.origin).numpy()
    double_stats=metrics(w64,x.xyz,x.ix)
    check(double_stats['omega_drift_max_deg']<1e-9 and double_stats['flips']==0,'FP64 rigid frame')
    # Independently check both incoming/outgoing port tips in the actual fragment map.
    pos=b.ref_pos[x.P:]
    ids=b.frag_idx_map[x.P:]
    parent=ids[:x.N]
    def port(anchor,neighbor):
        if parent[anchor]==parent[neighbor]:return True
        return bool(((ids[x.N:]==parent[anchor]) & (pos[x.N:]==pos[neighbor]).all(1)).any())
    ca=sum(all(port(k,i) for i in nbr) for k,*nbr in x.ix['ca'])
    plane=sum(parent[c]==parent[n] and port(c,a) and port(n,d) for a,c,n,d in x.ix['omega'])
    tags=metrics(x.xyz,x.xyz,x.ix)
    check(ca==len(x.ix['ca']) and plane==len(x.ix['CN']),'missing CA or amide ports')
    return dict(fp64_omega_deg=double_stats['omega_drift_max_deg'],native_roundtrip_A=mx,native_omega_max_deg=stats['omega_drift_max_deg'],
          native_max_ring_err_A=stats['ring_cuts_max_err_A'],CA_complete=ca,CN_plane_complete=plane,
          initial_plane_deg=tags['omega_plane_deg'],initial_CN_abs_1p33_A=tags['CN_abs_1p33_A'],
          initial_closure_A=tags['closure_lengths_A'],CA_flips=stats['flips'])

def main():
    cfg=read('CONFIG.json')
    fixed(W/'graphs.pt',cfg['graph_sha256'])
    bank=torch.load(BANK,map_location='cpu',weights_only=True)
    degrees=defaultdict(set)
    for key,b in bank.items():
        if key=='920/C1CCCCCCCCC1':continue
        sm=Chem.MolToSmiles(Chem.MolFromSmiles(key.split('/',1)[1]),True)
        degrees[sm].update(len(p) for p in b['patterns'])
    stats=[];miss=Counter();seen=Counter();evidence={}
    for i,entry in enumerate(read(W/'selection.json')['entries']):
        row,d,v,caps=torch.load(W/f'pair{i:02d}.pt',map_location='cpu',weights_only=False)
        x=v['B']
        rec=check_frame(x,i)
        details,ls,m,pr,info=sample(entry)
        check(details=={k:v for k,v in row.items() if k!='bounds'},'regenerated metadata '+entry[0])
        check(all(m.GetAtomWithIdx(j[0]).GetChiralTag() for j in x.ix['ca']),'stereo tag loss')
        rec['id']=row['id']
        z=signed(x.xyz,x.ix['ca'])
        rec['min_abs_CA_volume']=float(abs(z).min()) if len(z) else None
        rec['positive_O_source']=[a[12:27] for a in ls if a[76:80].strip()=='O1+']
        if row['ncaa_label']:
            evidence[row['id']]=[l.strip() for l in Path(entry[2]).read_text().splitlines()
                if (l.startswith('MODRES') and l[16]==entry[4]) or
                   (l.startswith('LINK') and l[21]==entry[4] and l[51]==entry[4])]
        f=x.graph.frag_idx_map[x.P:x.P+x.N].tolist()
        counts=Counter(f[k] for pair in x.ix['all_cuts'] for k in pair)
        check(len(counts)==len(caps),'component count')
        # RDKit fragment order is the same as the native order (first surviving atom).
        check(list(dict.fromkeys(f))==list(range(len(caps))),'fragment order')
        for j,(_,sm,side) in enumerate(caps):
            seen[sm]+=1
            if sm in degrees and counts[j] not in degrees[sm]:
                miss[sm+' degree '+str(counts[j])]+=1
        stats.append(rec)
    write('INTEGRITY.json',dict(rows=stats,source_NCAA=evidence,fragment_counts=seen,
        missing_degree_despite_smiles=miss,degree_misses=sum(miss.values()),
        native_max_A=max(r['native_roundtrip_A'] for r in stats),
        native_max_ring_err_A=max((r['native_max_ring_err_A'] or 0) for r in stats),
        native_max_omega_deg=max(r['native_omega_max_deg'] for r in stats),
        all_ca=sum(r['CA_complete'] for r in stats),all_planes=sum(r['CN_plane_complete'] for r in stats)))
    status('INTEGRITY',n=len(stats),degree_misses=miss)
if __name__=='__main__':main()
