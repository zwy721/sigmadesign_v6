"""Blind graph preparation only. Discard native conformers before sampling."""
from safety import *
import random,shutil,csv,numpy as np,torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from concurrent.futures import ProcessPoolExecutor
from sigmadock.data import SigmaDataset
from sigmadock.chem.ligalign import ConformerOptimizer
from torch_geometric.data import Batch
dump=write
def seed(s):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
def graph(k,s,g,loc):
    import torch
    from sigmadock.data import SigmaDataset
    from sigmadock.chem.ligalign import ConformerOptimizer
    from sigmadock.chem.parsing import get_coordinates
    from torch_geometric.data import Batch
    loc.mkdir(parents=True,exist_ok=True)
    if (loc/'meta.json').exists():return
    seed(0)
    lig,pdb=paths(k)
    ds=SigmaDataset([(str(lig),str(pdb),None)],pocket_com_noise=0.,pocket_distance_cutoff=5. if g=='G1' else 10.,
        pocket_distance_noise=0.,prot_coordinate_distance_noise=0.,fragmentation_strategy='canonical',
        alignment_tries=0,pb_check=False,get_mol_info=True,force_retry=False,skip_bounds_check=True,seed=s)
    pocket,native,center,_=ds.parse_complex(lig,pdb)
    seed(s)
    truth=native.GetConformer().GetPositions()
    with Chem.SDWriter(str(loc/'ref.sdf')) as writer:writer.write(native)
    topology=Chem.Mol(native)
    topology.RemoveAllConformers()
    topology.ClearComputedProps()
    for a in topology.GetAtoms():
        for prop in a.GetPropNames(includePrivate=True):a.ClearProp(prop)
    Chem.SanitizeMol(topology)
    Chem.AssignStereochemistry(topology,cleanIt=True,force=True)
    assert topology.GetNumConformers()==0
    mol=ConformerOptimizer(topology,seed=s)._generate_conformer()
    assert Chem.MolToSmiles(mol)==Chem.MolToSmiles(topology)
    n=mol.GetNumAtoms()
    assert n==mol.GetNumHeavyAtoms()
    initial=mol.GetConformer().GetPositions()
    delta=float(np.sqrt(np.mean(np.sum((truth-initial)**2,axis=1))))
    assert delta>0.1
    ds.parse_complex=lambda **kw:(pocket,mol,center,None)
    data=ds[0]
    if data is None:raise ValueError('SigmaDataset graph or fragmentation failed')
    nf=int(data.mol_info['num_fragments'])
    data.mol_info=None
    real=(data.frag_idx_map!=-1)&(data.node_entity<=1)
    assert real.sum()==n and np.max(abs(data.ref_pos[real].numpy()-initial))<1e-4
    batch=Batch.from_data_list([data])
    torch.save(batch,loc/'graph.pt')
    (loc/'lig.bin').write_bytes(mol.ToBinary())
    dump(loc/'meta.json',dict(n=n,fragments=nf,rotors=rdMolDescriptors.CalcNumRotatableBonds(mol),
          initial_rmsd=delta,center=center.tolist(),graph=sha(loc/'graph.pt'),reference=sha(loc/'ref.sdf'),
          pocket_atoms=pocket.GetNumAtoms(),input_sha=[sha(p) for p in paths(k)]))
def run(job):
    k,s=job
    rec=IDS[k]
    base=PB_ROOT/'.work/inputs'/k/'0'
    fixed(base/'meta.json',rec['seed0_meta'])
    meta=read(base/'meta.json')
    check([sha(p) for p in paths(k)]==rec['source_sha'],'source')
    ret={}
    for g in (['G1'] if s else ['G1','G2','L0']):
        d=loc(g,k,s)
        if not d.exists():
            old=M27/'.work'/g/'inputs'/k/str(s) if g!='L0' else base
            stage=d.with_name(str(s)+'.stage.'+str(os.getpid()))
            stage.mkdir(parents=True)
            if (old/'meta.json').exists():
                for f in ['graph.pt','lig.bin','meta.json']:shutil.copyfile(old/f,stage/f)
            else:graph(k,s,g,stage)
            stage.rename(d)
        a=read(d/'meta.json')
        check(a['input_sha']==rec['source_sha'] and a['reference']==meta['reference'],'native sha')
        fixed(d/'graph.pt',a['graph'])
        if not s:fixed(d/'lig.bin',sha(base/'lig.bin'))
        ret[g]=a['graph']
    ret['lig']=sha(loc('G1',k,s)/'lig.bin')
    if key(k,s) in pins:
        check([ret['G1' if s else 'G2'],ret['G1' if s else 'L0'],ret['lig'],*rec['source_sha']]==pins[key(k,s)],'m28 inputs')
    return key(k,s),ret
if __name__=='__main__':
    check(MODE=='prep' and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    torch.set_num_threads(1)
    ROOTS[M28]='6cfaaa9920df5e25262c21c317c28ea4589907626f6d508ee6946ab1f6f083f2'
    proto=read(checked(M28,'task1a/PROTOCOL.json'))
    fixed(M28/'.work/A_assets.json',proto['sha'])
    pins=read(M28/'.work/A_assets.json')
    priors={key(r['id'],int(r['seed'])):r['prior_sha256'] for r in csv.DictReader(checked(M28,'task1a/PB308_M25_10A_PER_COMPLEX.csv').open()) if r['model']=='M2.5_M2.6_Unified'}
    check(len(priors)==600,'historical prior count')
    sel=M27/'.work/selection.json'
    fixed(sel,'f9274a8ed232f7d8042d18cd72e5d995580ed7f7936b0ad051ebde1d50404f5d')
    sub=proto['ids']
    jobs=[]
    for pool in [read(sel)['ids'],[k for k in IDS if k not in sub]]:
        for i in range(0,len(pool),8):
            grp=[[k,0] for k in pool[i:i+8] if pool!=read(sel)['ids'] or k in sub]
            if grp:jobs.append(grp)
    jobs+=[[[k,s] for s in range(1,20)] for k in IDS]
    pairs=[tuple(x) for group in jobs for x in group]
    check(len(set(pairs))==len(pairs)==6140 and all(k in IDS for k,s in pairs),'pairs')
    assets={}
    with ProcessPoolExecutor(16) as p:
        for i,(k,v) in enumerate(p.map(run,pairs),1):
            assets[k]=v
            if i%200==0:print(i,flush=True)
    pin(W/'inputs.json',dict(assets=assets,jobs=jobs,priors=priors))
    pin('PB_INPUTS.json',dict(jobs=len(jobs),count=len(pairs),sha256=sha(W/'inputs.json'),m28_matching=600,
        protocol=sha(R/'PB_PROTOCOL.json'),preprocessor=sha(Path(__file__))))
