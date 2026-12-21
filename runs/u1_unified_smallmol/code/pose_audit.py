"""CPU chemistry audit for exactly the CD identities scheduled for Stage 2."""
from safety import roster,read,db,GEOM,check,write,TMP
import random,numpy as np,torch
from dataset import molecule,reader,pose_graph
from sigmadock.data import SigmaDataset
from types import SimpleNamespace as NS
from rdkit import Chem
import vocab4

def main():
    rows=roster()['train']
    check(len(rows)==read('SPLIT_AUDIT.json')['kept']['train'],'unexpected split size')
    conn=db(GEOM/'cd_linker_bare.sqlite')
    bank=vocab4.bank4()
    seen=set();fail=[]
    cfg=NS(fragmentation_strategy='random',ignore_conjugated_torsion=False,verbose=False,triangulate_dummies=False)
    for i in range(12000):
        seed=20261221+4001+i
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        n=6+int(i%5 in (2,4))
        for idx in np.random.default_rng(seed).integers(len(rows),size=n):
            r=rows[idx]
            if r['id'] in seen:continue
            seen.add(r['id'])
            x=reader.get_example(conn,r['original'],int(r['id']))
            check(x['pocket_sha256']==r['pocket'] and x['inchi14']==r['inchi14'] and x['split']=='train','CD join failed')
            try:
                m=molecule(bank,x['keys'],x['edges'],x['xyz'])
                fm,g,info=SigmaDataset.fragment_and_annotate(cfg,m,x['id'])
                if int(min(g['real_frag_sizes']))<2:raise ValueError('native mass')
            except Exception as exc:
                fail.append(dict(id=r['id'],error=type(exc).__name__,detail=str(exc)))
        if i%500==0 or i==11999:
            write(TMP/'pose_audit.json',dict(through_step=4001+i,unique=len(seen),failures=fail))
            print(i,len(seen),len(fail),flush=True)
if __name__=='__main__':main()
