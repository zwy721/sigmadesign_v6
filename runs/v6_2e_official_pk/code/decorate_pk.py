"""Post-hoc metrics. No reference links or targets enter the sampling path."""
from pk_inputs import *
from panels import catalogue, fragments, read_pocket, SEEDS
import decorate as legacy
import model_v15
from rdkit import Chem
from placement import place_decor, distances, conformer
import pickle

def references(z):
    manifest=OFF/'test_manifest.csv'
    assert sha(manifest)==read(OFF/'TEST_LOCK.json')['files']['test_manifest.csv']
    items=rows(manifest)
    lib,_=catalogue()
    result={}
    for i in z.rows:
        item=items[i]
        assert i==int(item['id'])
        obs,parts,(bare,edits,keep,blocked)=fragments(lib,item)
        pk,frame=read_pocket(DATA/item['pocket'],sha(DATA/item['pocket']))
        s=z.sample(i)
        assert torch.equal(pk.xyz,s.pk.xyz) and [p['key'] for p in parts]==list(s.keys)
        owner={a:j for j,p in enumerate(parts) for a in p['source_kept']}
        xyz=frame.local_points(torch.tensor(obs.xyz,dtype=torch.float64)).numpy()[keep]
        assert np.isfinite(xyz).all() and len(xyz)==len(s.f)
        result[i]=(obs,pk,frame,bare,xyz,[owner[a] for a in keep],blocked)
    return result

def inputs(mol,xyz,frag,occupied,pk):
    ports={i for edge in mol.GetBonds() for a,b in [(edge.GetBeginAtomIdx(),edge.GetEndAtomIdx())] if frag[a]!=frag[b] for i in (a,b)}
    assert ports==occupied,(ports,occupied)
    core=Chem.Mol(mol)
    for a in core.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    p,s,ob=legacy.observe(core,xyz,frag,occupied,pk)
    features=ob.graph.x[len(ob.pocket_pos):]
    assert features.shape==(len(xyz),10) and not features[:,9].count_nonzero() and not p['x'][:,9].any()
    port_occupied=np.isin(np.arange(len(xyz)),list(ports))
    assert int(port_occupied.sum())==len(ports)
    assert np.array_equal(p['port_occupied'].astype(bool),port_occupied[p['atom']])
    assert torch.equal(ob.occ.bool(),torch.from_numpy(port_occupied[p['atom']]))
    assert not (ob.occ.bool()&ob.active).any()
    assert np.isfinite(s['tips']).all() and np.isfinite(xyz).all()
    return p,s,ob

def reconstruct(z,r,folder):
    i,sd=r['id'],r['seed']
    h=r['gated'];s=z.sample(i)
    state=z.saved(folder/r['selected']/f'{i}_{sd}.pt')
    assert state['protocol']==z.version and (state['id'],state['seed'])==(i,sd)
    x=state['core_A']
    assert z.hash_t(state['T'],state['R'])==h['terminal'] and torch.equal(z.validate(s,state['T'],state['R'])[0],x)
    sel=state['output']
    assert sel==z.assess.signature(json.loads(h['output']))
    z.check(s,sel)
    m=z.assess.compose(s,sel,x).GetMol()
    Chem.SanitizeMol(m)
    assert len(Chem.GetMolFrags(m))==1
    ports=[dict(edge=e,slot=k,atoms=s.atoms[e].tolist(),candidates=s.l.options[e][k,:2].tolist()) for e,k in sel.items()]
    occ={a for pair in ports for a in pair['atoms']}
    return m,x.numpy(),s.f.numpy(),occ,ports

def predict(enc,dec,mol,xyz,frag,occ,pk,truth,passed):
    p,s,ob=inputs(mol,xyz,frag,occ,pk)
    f=model_v15.encode(enc,[ob])
    assert not f[0]['chem'][:,9].count_nonzero()
    logits=model_v15.finite(dec(f),'Arm A')
    assert logits.dtype==torch.float32
    probs=model_v15.finite(logits.softmax(-1),'Arm A probabilities').cpu().numpy()
    out=dict(occupied=sorted(occ),ring_occupied=int(sum(p['port_occupied'])),active=int(sum(p['active'])),
             chiral_nonzero=0,occupied_edits=0,logits_sha256=hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest())
    structs={}
    for key in ('raw','gated'):
        v,actions,m,x=place_decor(p,s,pk.xyz.numpy().astype(float),probs,key=='gated')
        assert np.isfinite(x).all()
        assert not {a['anchor'] for a in actions}.intersection(occ)
        for b in m.GetBonds():
            a,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            if max(a,j)>=len(xyz):assert min(a,j) not in occ
        for a in actions:
            if key=='gated' and a['chosen']:
                t=a['trials'][-1]
                assert not t['rejected_by'] and t['label']==a['chosen']
                best=t['best']
                assert best['min_angle']>=85 and best['protein_min']>=1.50 and best['intra_min']>=1.60
        v.update(physical_final=int(v['valid'] and not v['protein_clash'] and not v['intra_clash']),
                 edits=[[a['anchor'],a['slot'],a['top'],a['chosen']] for a in actions],
                 rejections=[dict(anchor=a['anchor'],trials=[t['rejected_by'] for t in a['trials']]) for a in actions if a['chosen']!=a['top']])
        out[key]=v
        structs[key]=(m,x)
    legacy.score(out,structs,truth,passed)
    return out,structs['gated']

def truth_control(enc,dec,refs):
    results={}
    hist=read(OLD/'TRUE_BARE_CONTROL.json')
    for i,(obs,pk,frame,bare,xyz,frag,occ) in refs.items():
        pred,_=predict(enc,dec,bare,xyz,frag,occ,pk,obs.molecule,True)
        assert legacy.compare(bare,obs.molecule)==hist[str(i)]['bare']
        results[i]=dict(id=i,ref_added=obs.molecule.GetNumAtoms()-len(xyz),**pred)
    write(R/'TRUTH_ARMA.json',results)

def score_arm(z,enc,dec,name,summaries,folder,refs):
    progress('Arm A',arm=name)
    old={(r['id'],r['seed']):r for r in read(OLD/'E2E_TRAJECTORIES.json')['trajectories']}
    results=[];mols={}
    for r in summaries:
        i,sd=r['id'],r['seed']
        v=r['gated']
        obs,pk,frame,bare,*_=refs[i]
        q=dict(id=i,seed=sd,scored=0,ports=[],bare={},raw=dict(e2e_success=0),gated=dict(e2e_success=0))
        results.append(q)
        if not (v['complete'] and v['connected'] and v['valid']):
            continue
        mol,x,frag,occ,ports=reconstruct(z,r,folder)
        pred,(md,xd)=predict(enc,dec,mol,x,frag,occ,pk,obs.molecule,v['success'])
        topo=int(legacy.constitution(mol)==legacy.constitution(bare))
        q.update(ports=ports,scored=1,bare=dict(reference_constitution=topo,**legacy.compare(mol,obs.molecule),
                 **distances(mol,x,pk.xyz.numpy(),len(x))),**pred)
        if name==NAMES[-1]:
            h=old[i,sd]
            assert h['ports']==ports and all(h['bare'][k]==val for k,val in q['bare'].items()),(i,sd)
        if q['gated']['valid']:
            mols[i,sd]=(legacy.world(mol,x,frame),legacy.world(md,xd,frame),conformer(obs.molecule,obs.xyz))
    assert len(results)==147
    if name==NAMES[-1]:
        assert [r['scored'] for r in results]==[x['scored'] for x in old.values()]
    with (BIG/(name+'.pkl')).open('wb') as f:
        pickle.dump(mols,f)
    write(R/('E2E_'+name+'.json'),results)
    progress('scored',arm=name,scored=sum(r['scored'] for r in results),success=sum(r['gated']['e2e_success'] for r in results))
