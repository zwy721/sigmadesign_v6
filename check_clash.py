"""Identify possible contacts consistent with the minimum distance saved by test C."""
from sigmadesign6.common import T, rows, write
from sigmadesign6.chemistry import Chem,LABELS,np
from sigmadesign6.physical import attach3
import pickle
with (T/'cache.pkl').open('rb') as f:
    plans,samples,_=pickle.load(f)
row,=[r for r in rows(T/'physical_200.csv') if int(r['new_intra_clash'])]
s=samples[int(row['id'])]
p=plans[s['g']]
mol=Chem.Mol(p['mol'])
xyz=s['xyz'][p['keep']].astype(float)
pts=[]
for slot in np.flatnonzero(p['active']):
    for t in range(1,len(LABELS)):
        pred=np.zeros(len(p['atom']),dtype=int)
        pred[slot]=t
        _,pos,_,_=attach3(p,s,pred)
        pts.append((int(slot),int(p['atom'][slot]),LABELS[t],pos[-1]))
hits=[]
for k,(slot,i,name,pt) in enumerate(pts):
    for j,v in enumerate(xyz):
        if j==i or abs(np.linalg.norm(v-pt)-float(row['intra_min']))>=1e-6: continue
        unit=lambda x:x/np.linalg.norm(x)
        a=mol.GetAtomWithIdx(i)
        neighbors=[n.GetIdx() for n in a.GetNeighbors()]
        angle=float(np.rad2deg(np.arccos(np.clip(np.dot(unit(pt-xyz[i]),unit(v-xyz[i])),-1,1))))
        hits.append(dict(slot=slot,anchor=i,group=name,contact_atom=j,contact_element=mol.GetAtomWithIdx(j).GetSymbol(),
                         path_to_anchor=list(Chem.GetShortestPath(mol,i,j)),angle_deg=angle,hybridization=str(a.GetHybridization()),
                         neighbor_vector_sum_norm=float(np.linalg.norm(sum(unit(xyz[n]-xyz[i]) for n in neighbors))),
                         original_class=LABELS[int(s['target_dec'][slot])],distance_A=float(np.linalg.norm(v-pt))))
    for slot2,j,name2,v in pts[:k]:
        if slot2!=slot and abs(np.linalg.norm(v-pt)-float(row['intra_min']))<1e-6:
            hits.append(dict(slot=slot,anchor=i,group=name,other_slot=slot2,other_anchor=j,other_group=name2))
result=dict(id=int(row['id']),graph=s['g'],bare_smiles=p['bare'],tolerance_A=1e-6,
    candidate_positions=len(pts),matches=hits,method='Enumerate all active substitutions under test C geometry. Match saved minimum to a new-to-scaffold or new-to-new pair. Zero-based bare indices. This is an inference from the distance, not a saved prediction trace.')
print(result)
write(T/'CLASH_DIAGNOSIS.json',result)
