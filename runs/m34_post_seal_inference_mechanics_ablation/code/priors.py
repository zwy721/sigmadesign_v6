"""Isolated post-selection audit of t=1 stationary draws, independent of input conformers."""
from safety import *
import numpy as np
from rdkit import Chem
def main():
    values=[]
    done=read(BL/'ranking_complete.json')
    for r in read(manifest(M,'PB_PANEL.json')):
        k=r['id']
        fixed(SEAL/(k+'.json'),done[k])
        fixed(ref(k).parent/'meta.json',r['seed0_meta'])
        fixed(ref(k),read(ref(k).parent/'meta.json')['reference'])
        m=Chem.MolFromMolBlock(ref(k).read_text(),sanitize=False,removeHs=False)
        y=m.GetConformer().GetPositions()
        for s in range(40):
            d=pred(k,s,'repel')
            x=np.load(d/'prior.npy',allow_pickle=False)
            check(hashlib.sha256(x.tobytes()).hexdigest()==read(d/'pred.json')['prior_sha'] and x.shape==y.shape,'prior')
            values.append(float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1)))))
    check(len(values)==12280 and min(values)>.1,'initial RMSD')
    write(EV/'priors.json',dict(pairs=len(values),minimum_A=min(values),below_2A=sum(v<2 for v in values),median_A=float(np.median(values)),digest=digest(values)))
if __name__=='__main__':main()
