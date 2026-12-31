"""Shared hard-cutoff geometry. No coordinates from any ground-truth ligand."""
import numpy as np
from rdkit import Chem
from collections import defaultdict,Counter
from safety import check
AA=set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
METALS=set([3,4,11,12,13,19,20,31,37,38,49,50,55,56,81,82,83,87,88])|set(range(21,31))|set(range(39,49))|set(range(57,81))|set(range(89,113))
NAMES=('organic_cofactors','inorganic_cofactors')
GAIN=dict(organic=.32,inorganic=.32,hop3=.18,hop4=.32)

def extract(p,k):
    pt=Chem.GetPeriodicTable()
    groups=defaultdict(list)
    for line in p.read_text().splitlines():
        if not line.startswith(('HETATM','ATOM  ')):continue
        res=line[17:20].strip()
        if res==k.split('_')[1]:
            check(line[76:78].strip().capitalize() in ('H','D','T'),'target heavy atom present '+k)
        if not line.startswith('HETATM') or res in AA|{'HOH','WAT','DOD'}:continue
        name=line[76:78].strip().capitalize()
        if name in ('D','T','H'):continue
        z=pt.GetAtomicNumber(name)
        check(z>1,'bad HET element')
        groups[line[17:27]].append([z,*[float(line[i:i+8]) for i in (30,38,46)]])
    ans={name:[] for name in NAMES}
    for rows in groups.values():
        for row in rows:ans[NAMES[int(row[0] in METALS or len(rows)==1)]].append(row)
    return ans

def radii(z,kind):
    check(kind in ('vdw','covalent'),'radii')
    pt=Chem.GetPeriodicTable()
    f=pt.GetRcovalent if kind=='covalent' else pt.GetRvdw
    return np.array([f(int(i)) for i in z])
def cutoff(a,b,cfg):
    radii_sum=radii(a,cfg['radius_type'])[:,None]+radii(b,cfg['radius_type'])[None,:]
    return cfg['radius_scale']*cfg['clash_cutoff']*radii_sum
def limits(a,b,cfg,kind):
    hard=cutoff(a,b,cfg)
    if kind==NAMES[0]:return hard*(.88/.75)
    return np.minimum(1.95,1.05*hard)
def pb7_extra(x,z,het,config):
    ans=[]
    for name in NAMES:
        h=np.array(het[name]).reshape(-1,4)
        dist=np.linalg.norm(x[:,None]-h[None,:,1:],axis=-1)
        ans.append(int(not np.any(dist<cutoff(z,h[:,0],config[name]))))
    return ans

def wall(delta,threshold,gain):
    dist=delta.norm(dim=-1)
    return ((threshold-dist).relu()*gain)[:,:,None]*delta/dist.clamp_min(1.e-7)[:,:,None]

def metal_test(config):
    import torch
    tests={}
    for z,symbol in [(30,'Zn'),(12,'Mg')]:
        cfg=config[NAMES[1]]
        cut=limits([8],[z],cfg,NAMES[1])
        hard=cutoff([8],[z],cfg)
        for d in [1.95,2.00]:
            flags=pb7_extra(np.zeros((1,3)),[8],{NAMES[0]:[],NAMES[1]:[[z,d,0.,0.]]},config)
            f=wall(torch.tensor([[[-d,0.,0.]]]),torch.tensor(cut,dtype=torch.float32),GAIN['inorganic'])
            check(flags==[1,1] and f.count_nonzero()==0,'normal coordination')
        check(wall(torch.tensor([[[-1.,0.,0.]]]),torch.tensor(cut,dtype=torch.float32),GAIN['inorganic']).norm()>0,'penetration')
        tests[symbol+'-O']=dict(hard_A=float(hard[0,0]),repel_A=float(cut[0,0]),at_2A_pass=True,at_2A_force=0.,at_1_95A_force=0.)
    return tests
