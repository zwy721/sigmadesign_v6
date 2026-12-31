from safety import *
from rdkit import Chem
import numpy as np
from posebusters import PoseBusters
from posebusters.modules.flatness import check_flatness
CONF=PoseBusters(config='redock').config
FLAT=[x for x in CONF['modules'] if x['function']=='flatness']
def flat(m):
    out=[]
    for mod in FLAT:
        q=check_flatness(Chem.Mol(m),**mod['parameters'])['results']['flatness_passes']
        check(isinstance(q,(bool,np.bool_)),'flatness missing')
        out.append(int(q))
    return out
def test():
    m=Chem.MolFromSmiles('C1CCCCC1')
    c=Chem.Conformer(6)
    for i in range(6):
        a=i*np.pi/3.
        c.SetAtomPosition(i,(1.5*np.cos(a),1.5*np.sin(a),.01*(-1)**i))
    m.AddConformer(c)
    weak=flat(m)
    for i in range(6):
        p=c.GetAtomPosition(i)
        m.GetConformer().SetAtomPosition(i,(p.x,p.y,.3*(-1)**i))
    chair=flat(m)
    check(weak==[1,0,1] and chair==[1,1,1],'nonflat unit')
    return dict(modules=FLAT,distorted_near_planar=weak,puckered_control=chair,reference=False)
