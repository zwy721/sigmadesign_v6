"""Read-only diagnosis of the blocked template predicate. No inference or candidate substitution."""
from inputs_s1a import *
from inputs_s0 import setup
setup()
from networks import Dev,np
from rdkit import Chem
fixed(A/'core_static.npz',PINS[A/'core_static.npz'])
src=Dev(set())
out=defaultdict(list)
for j in np.argsort(src.arr['rank'],kind='stable').tolist():
    m=src.sol.bank.reference_mol(src.keys[j])
    Chem.SanitizeMol(m)
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    smiles=Chem.MolToSmiles(m)
    atoms=[a.GetAtomicNum() for a in m.GetAtoms()]
    rings=m.GetRingInfo().AtomRings()
    arom=any(a.GetIsAromatic() for a in m.GetAtoms())
    n=m.GetNumHeavyAtoms()
    deg=int(src.deg[j])
    check(int(src.arr['heavy'][j])==n and np.array_equal(src.sol.mat[j],src.arr['compatible'][j]),'matrix')
    if deg<1:continue
    for category,ok in {
        'P1_carbon':n in (3,4) and not arom and set(atoms)=={6},
        'P1_nonaromatic':n in (3,4) and not arom,
        'P2_phenyl':n==6 and all(a.GetIsAromatic() and a.GetAtomicNum()==6 for a in m.GetAtoms()) and 6 in map(len,rings),
        'P3_het5':n==5 and arom and bool({7,8,16}&set(atoms)) and 5 in map(len,rings),
        'P3_relaxed_ring_size':n==5 and arom and bool({7,8,16}&set(atoms)),
        'P4_het6':n==6 and 7 in atoms and 6 in map(len,rings),
        'P4_relaxed_ring_size':n==6 and 7 in atoms and len(rings)>0,
        'P5_polar':3<=n<=5 and not arom and bool({7,8}&set(atoms)),
        'P6_aromatic':n in (9,10) and len(rings)>=2 and arom,
        'P6_any_bicyclic':n in (9,10) and len(rings)>=2}.items():
        if ok:out[category].append(dict(id=j,key=src.keys[j],smiles=smiles,rank=int(src.arr['rank'][j]),compatible=int(src.sol.mat[j].sum()),degree=deg,heavy=n))
for cat,rows in out.items():
    passed=[x for x in rows if x['compatible']*2>=2183]
    print(cat,len(rows),len(passed),passed[0] if passed else max(rows,key=lambda x:x['compatible']))
