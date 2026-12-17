"""Score every trajectory, keeping failures in the denominators. Inference inputs contain no reference links."""
from panels import *
from placement import place_decor,distances,conformer
from sigmadock.chem.processing import mol_to_chemical_graph
from rdkit.Chem import QED,rdFingerprintGenerator
from rdkit import DataStructs,rdBase
from rdkit.Contrib.SA_Score import sascorer
import assembly
import pickle

generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def props(m):
    d=dict(qed=float(QED.qed(m)),sa=float(sascorer.calculateScore(m)))
    if not np.isfinite(list(d.values())).all():raise FloatingPointError('QED/SA')
    return d
def constitution(m):return Chem.MolToSmiles(m,canonical=True,isomericSmiles=False)
def compare(m,truth):
    sim=float(DataStructs.TanimotoSimilarity(generator.GetFingerprint(m),generator.GetFingerprint(truth)))
    assert 0<=sim<=1
    return dict(**props(m),tanimoto=sim,exact_2d=int(constitution(m)==constitution(truth)),exact=int(smi(m)==smi(truth)))

def observe(mol,xyz,frag,occupied,pk):
    # As in prepare.plan, one contextual token for locked sites and one token per replaceable H.
    m=conformer(mol,xyz)
    Chem.SanitizeMol(m)
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    g=mol_to_chemical_graph(m)
    rings=list(map(set,m.GetRingInfo().AtomRings()))
    site=sites(m,occupied)
    atom=[];side=[];occ=[];active=[];labelidx={}
    for i,o,n,nb in site:
        assert bool(o)==(i in occupied) and not (o and n)
        labelidx[i]=len(atom)
        for j in range(max(1,n)):
            atom.append(i);side.append(1-2*j if n==2 else 0);occ.append(o);active.append(n>0)
    assert len(atom)>0
    ss=np.array([[(any(i in ring and j in ring for ring in rings),i!=j and m.GetBondBetweenAtoms(i,j) is not None)
                   for j in atom] for i in atom],dtype=np.float32)
    p=dict(mol=m.ToBinary(),frag=np.array(frag,dtype=np.int64),atom=np.array(atom),side=np.array(side),active=np.array(active),
        port_occupied=np.array(occ),ss=ss,site=site,labelidx=labelidx,keep=list(range(len(xyz))),x=g['atom_features'].numpy(),
        edge=g['edge_index'].numpy(),attr=g['bond_features'].numpy().astype(np.float32))
    sample=dict(g=0,xyz=xyz.astype(np.float32))
    sample['tips']=tips_v2(p,sample)
    ds=SimpleNamespace(samples={0:sample},parents={0:p},pocket=lambda i:dict(graph=pk.graph))
    ob=Dataset.obs(ds,0)
    assert not (ob.active&ob.occ.bool()).any()
    return p,sample,ob

def decorate(models,mol,xyz,frag,occupied,pk,seed):
    p,s,ob=observe(mol,xyz,frag,occupied,pk)
    enc,dec=models
    torch.manual_seed(seed)
    logits=dec(encode(enc,[ob]))
    assert logits.dtype==torch.float32
    probs=finite(logits.softmax(-1),'official probabilities').cpu().numpy()
    details=dict(occupied=sorted(occupied),ring_occupied=int(sum(p['port_occupied'])),active=int(sum(p['active'])),
                 occupied_edits=0)
    structures={}
    pocket=pk.xyz.numpy().astype(float)
    for mode in ('raw','gated'):
        v,actions,m,x=place_decor(p,s,pocket,probs,mode=='gated')
        assert not {a['anchor'] for a in actions}&set(occupied)
        v.update(actions=actions)
        v['physical_final']=int(v['valid'] and not v['protein_clash'] and not v['intra_clash'])
        details[mode]=v
        structures[mode]=(m,x)
    return details,structures

def score(details,structures,truth,passed):
    for mode,(m,x) in structures.items():
        v=details[mode]
        v['e2e_success']=int(passed and v['physical_final'])
        if v['valid']:v.update(compare(m,truth))

def world(m,x,frame):
    return conformer(m,frame.world_points(torch.tensor(x,dtype=torch.float64)).numpy())

def main():
    preflight('decoration')
    raw=read(R/'ASSEMBLY.json')
    assert len(raw)==147
    ids=assembly.build_inputs()
    z=assembly.z
    rdBase.EnableLog('rdApp.error')
    configure()
    models=load_models()
    _,test=official()
    lib,_=catalogue()
    original=F/'official/PER_TRAJECTORY_RESULTS.csv'
    assert sha(original)==dict((name,h) for h,name in (line.split('  ',1) for line in (F/'DELIVERABLES.sha256').read_text().splitlines()))['./official/PER_TRAJECTORY_RESULTS.csv']
    prev={(int(v['id']),int(v['seed']),v['arm']):v for v in rows(original)}
    trajectories={(v['id'],v['seed']):v for v in raw}
    assert set(trajectories)=={(i,seed) for i in ids for seed in SEEDS}
    keys='connected physical success valid region_ok bad_length bad_direction pocket_clashes nonbond_clashes'.split()
    out=[];oracles={};stored={}
    for i in ids:
        s=z.sample(i)
        item=test[i]
        pk,frame=read_pocket(DATA/item['pocket'],sha(DATA/item['pocket']))
        assert torch.equal(pk.xyz,s.pk.xyz)
        obs,parts,(bare,edits,keep,blocked)=fragments(lib,item)
        truth=obs.molecule
        assert len(keep)==len(s.f)
        owner={a:j for j,v in enumerate(parts) for a in v['source_kept']}
        coords=frame.local_points(torch.tensor(obs.xyz,dtype=torch.float64)).numpy()[keep]
        assert all(np.isfinite(v).all() for v in (coords,pk.xyz.numpy()))
        # Reference pose is a separate frozen-head diagnostic, never fed into sampling or selection.
        control=dict(id=i,ref_added=truth.GetNumAtoms()-len(keep),ref=props(truth),bare=compare(bare,truth))
        for tag in ('observed','clear'):
            core=Chem.Mol(bare)
            if tag=='clear':
                for a in core.GetAtoms():a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            data,structures=decorate(models,core,coords,[owner[a] for a in keep],blocked,pk,SEEDS[0])
            score(data,structures,truth,True)
            control[tag]=data
        oracles[i]=control
        for seed in SEEDS:
            v=trajectories[i,seed];r=v['gated']
            row=dict(id=i,N=s.n,panel='unlocked' if i in UNLOCK else 'subset',strict=int(item['OFFICIAL_C0_UNSEEN_STRICT']),
                 seed=seed,ref_added=control['ref_added'],ref=control['ref'],trigger=v['trigger'],adopt=v['adopt'],
                 assembly_raw={k:v['raw'].get(k,0) for k in keys},bare={k:r.get(k,0) for k in keys},
                 status=r['status'],error=r['error'],scored=0,reason='',ports=[],raw=dict(e2e_success=0),gated=dict(e2e_success=0))
            if i not in UNLOCK:
                for name,arm in [('v5_raw',assembly.BASELINE),('v5','M2_OPEN_W1_TRIG')]:
                    prior=prev[i,seed,arm]
                    assert int(prior['N'])==s.n
                    row[name]={k:int(prior[k]) for k in keys}
            out.append(row)
            if not (r['complete'] and r['connected'] and r['valid']):
                row['reason']=r['error'] or ('disconnected' if not r.get('connected') else 'invalid')
            else:
                state=z.saved(z.loc(v['selected'],i,seed).with_suffix('.pt'))
                sel=state['output']
                assert z.hash_t(state['T'],state['R'])==r['terminal']
                x=state['core_A']
                assert torch.equal(z.validate(s,state['T'],state['R'])[0],x)
                m=z.assess.compose(s,sel,x).GetMol()
                Chem.SanitizeMol(m)
                assert len(Chem.GetMolFrags(m))==1
                for e,slot in sel.items():
                    a,b=s.atoms[e].tolist()
                    row['ports'].append(dict(edge=e,slot=slot,atoms=[a,b],candidates=s.l.options[e][slot,:2].tolist()))
                occ={a for pair in row['ports'] for a in pair['atoms']}
                assert occ=={a for b in m.GetBonds() for u,vv in [(b.GetBeginAtomIdx(),b.GetEndAtomIdx())] if s.f[u]!=s.f[vv] for a in (u,vv)}
                x=x.numpy()
                row['bare'].update(compare(m,truth),**distances(m,x,pk.xyz.numpy(),len(x)))
                row['bare']['reference_constitution']=int(constitution(m)==constitution(bare))
                data,structures=decorate(models,m,x,s.f.numpy(),occ,pk,seed)
                score(data,structures,truth,r['success'])
                row.update(data,scored=1)
                if row['gated']['valid']:
                    md,xd=structures['gated']
                    stored[i,seed]=(world(m,x,frame),world(md,xd,frame),conformer(truth,obs.xyz))
            print(i,seed,row['scored'],row['reason'],row['gated']['e2e_success'],flush=True)
    with (tmp/'structures.pkl').open('wb') as f:pickle.dump(stored,f)
    write(R/'TRUE_BARE_CONTROL.json',oracles)
    write(R/'E2E_TRAJECTORIES.json',dict(v5_records_sha256=sha(original),trajectories=out))
    print(now(),'complete',len(out),sum(r['scored'] for r in out))
if __name__=='__main__':main()
