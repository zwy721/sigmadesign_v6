"""Independent checks on the final serialized world coordinates, outside inference."""
from inputs33 import *
from functools import lru_cache
from rdkit import Chem
import numpy as np
import io,zlib,torch
from force6 import BONDI

@lru_cache(None)
def pocket(h):
    entry=read(B/'ASSETS.json')['pocket_payload_sha256'][h]
    check(h in read(B/'BOXES.json'),'non-development pocket')
    for file in (TRAIN_DB,EXTRA_DB):
        connection=db(file)
        try:row=connection.execute('SELECT payload FROM pockets WHERE sha=?',(h,)).fetchone()
        finally:connection.close()
        if row:break
    check(row and hashlib.sha256(row[0]).hexdigest()==entry,'pocket')
    p=torch.load(io.BytesIO(zlib.decompress(row[0])),map_location='cpu',weights_only=True)
    f=p['frame']
    xyz=p['graph']['pos'].double()@f['axes'].double().T+f['origin'].double()
    z=p['element'].tolist()
    return xyz.numpy(),vdw(z),np.array([BONDI.get(int(i),1.70) for i in z])

def vdw(z):
    return np.array([Chem.GetPeriodicTable().GetRvdw(int(i)) for i in z])

def inspect_world(r,x):
    files=x['row']['files']
    stats={'added_hop3_pairs':0,'added_hop4_pairs':0,'added_protein_pairs':0,'added_conflict':0}
    if 'full' not in files:return stats
    def load(key):
        item=files[key]
        fixed(TMP/item['path'],item['sha256'])
        return Chem.Mol((TMP/item['path']).read_bytes())
    bare,mol=load('bare'),load('full')
    n=bare.GetNumAtoms()
    xyz=mol.GetConformer().GetPositions()
    check(mol.GetNumAtoms()==mol.GetNumHeavyAtoms()==n+x['row']['output']['added'],'added heavy atoms')
    check(np.array_equal(xyz[:n],bare.GetConformer().GetPositions()),'moved core')
    prot,vp,bp=pocket(r['pocket'])
    z=[t.GetAtomicNum() for t in mol.GetAtoms()]
    vl=vdw(z)
    # New groups are terminal atoms. Recompute their shortest paths on the final graph.
    h=Chem.GetDistanceMatrix(mol,force=True)
    i,j=np.triu_indices(len(z),1)
    d=np.linalg.norm(xyz[i]-xyz[j],axis=1)
    p=np.linalg.norm(xyz[:,None]-prot,axis=-1)
    rad=vl[i]+vl[j]
    tol=1.e-5
    for name,mask,cut in [('hop3',h[i,j]==3,.75),('hop4',h[i,j]>=4,.80)]:
        delta=d-cut*rad
        stats['added_'+name+'_pairs']=int(((j>=n)&mask&(delta < -tol)).sum())
        expected=x['metrics']['pairs_'+name+'_rvdw'+str(int(cut*100))]
        core=mask&(j<n)
        check((core&(delta < -tol)).sum()<=expected<=(core&(delta<tol)).sum(),'core hop counts')
    delta=p-.78*(vl[:,None]+vp[None])
    expected=x['metrics']['pairs_prot_rvdw78']
    check((delta[:n]<-tol).sum()<=expected<=(delta[:n]<tol).sum(),'core protein counts')
    bv=np.array([BONDI.get(t,1.7) for t in z])
    stats['added_protein_pairs']=int((np.minimum(delta,p-.75*(bv[:,None]+bp[None]))[n:] < -tol).sum())
    stats['added_conflict']=int(any(stats.values()))
    check(x['arm']==0 or not stats['added_conflict'],'remaining added clash')
    return stats

if __name__=='__main__':
    for a in range(4):
        for p in EXPECTED:
            results=[]
            for r in panels():
                path=folder(r,a)/'summary.json'
                if r['panel']==p and path.is_file():results.append(inspect_world(r,read(path)))
            print(a,p,len(results),sum((Counter(q) for q in results),Counter()))
