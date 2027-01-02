from inputs_s1a import *
from inputs_s0 import setup,locate,pose
from types import SimpleNamespace as NS

def select_probes(src):
    import numpy as np
    from rdkit import Chem
    probes={}
    check(len(src.keys)==2183,'vocab')
    for j in np.argsort(src.arr['rank'],kind='stable').tolist():
        degree=int(src.deg[j])
        compat=float(src.sol.mat[j].astype(bool).mean())
        if degree<1 or compat<.45:continue
        m=src.sol.bank.reference_mol(src.keys[j])
        Chem.SanitizeMol(m)
        smiles=Chem.MolToSmiles(m)
        n=m.GetNumHeavyAtoms()
        atoms=[a.GetAtomicNum() for a in m.GetAtoms()]
        cycles=m.GetRingInfo().NumRings()
        aromatic=any(a.GetIsAromatic() for a in m.GetAtoms())
        checks={'P1_aliph':n in (3,4) and not aromatic and set(atoms)=={6},
          'P2_phenyl':smiles=='c1ccccc1',
          'P3_het5':n==5 and aromatic and any(k in (7,8,16) for k in atoms) and any(len(r)==5 for r in m.GetRingInfo().AtomRings()),
          'P4_het6':n==6 and 7 in atoms and any(len(r)==6 for r in m.GetRingInfo().AtomRings()),
          'P5_polar':3<=n<=5 and not aromatic and bool({7,8}&set(atoms)),
          'P6_bicyclic':n in (9,10) and cycles>=2 and aromatic}
        for name,yes in checks.items():
            threshold=.45 if name in ('P2_phenyl','P3_het5') else .5
            if yes and compat>=threshold and name not in probes:
                probes[name]=dict(core_id=j,key=src.keys[j],SMILES=smiles,heavy=n,degree=degree,
                  min_compatibility=threshold,compatible=int(src.sol.mat[j].sum()),rank=int(src.arr['rank'][j]),compatible_fraction=compat)
        if len(probes)==6:break
    check(len(probes)==6 and len({p['core_id'] for p in probes.values()})==6,'six probes')
    return dict(sorted(probes.items()))
def execution():
    g=read('GATE0.json')
    fixed(TMP/'pools.json',g['cohort_sha256'])
    fixed(TMP/'internal.json',g['internal_sha256'])
    return read(TMP/'pools.json'),{k:NS(**v) for k,v in read(TMP/'internal.json').items()}
def lock(g):
    check(g['input_pass'] and g['status']=='PENDING_SMOKE','preflight')
    fixed(TMP/'pools.json',g['cohort_sha256'])
    assets()
    setup()
    from networks import Dev,sm
    rs=data()
    src=Dev({r.pocket for r in rs})
    g['probes']=select_probes(src)
    for name,item in g['probes'].items():print(name,item,flush=True)
    z,_=sm.runtime()
    z.c.layouts=z.c.m2=src.sol.layouts
    z.c.refs=src.sol.bank.refs
    pools=read(TMP/'pools.json')
    internal={}
    hashes={}
    fragments=defaultdict(list)
    ports=defaultdict(list)
    for f in records(F):
        key=f['panel']+'_'+f['slot']
        fragments[key].append(dict(frag_idx=int(f['frag_idx']),core=int(f['core_id']),size=int(f['n_heavy']),
            degree=int(f['graph_degree']),fail=int(f['n_engine_fail_flags']),pairs=int(f['frag_clash_pairs']),
            energy=float(f['frag_E_total']),near=float(f['min_prot_dist'])))
    for x in records(P):
        if x['panel']=='C2' and x['label']=='True-Subpocket':
            ports[int(x['slot'])].append(dict(i=int(x['frag_idx']),u=int(x['port_idx']),atom=int(x['host_atom']),
                score=int(x['unocc_prot_atoms_5A'])*float(x['enclosure_8A']),clear=float(x['d_clear_eff']),
                vec=[float(x['u'+k]) for k in 'xyz']))
    for r in rs:
        v,d,doc=pose(z,r)
        pt=locate(r)[0]
        hashes[r.key]=[r.a['terminal'],sha(pt),r.a['world_sha256'],sha(d/'DI_actions.json') if r.a['world_sha256'] else '']
        check(r.bag==[f['core'] for f in fragments[r.key]],'fragments')
        internal[r.key]=dict(key=r.key,bag=r.bag,panel=r.panel,slot=r.slot,pocket=r.pocket,seed=r.seed,
          tensor=str(pt),picked=str(d),pt_sha=hashes[r.key][1],fragments=fragments[r.key],
          ports=sorted(ports[r.slot],key=lambda p:(-p['score'],-p['clear'],p['i'],p['u'])) if r.panel=='C2' else [],
          **{k:r.a[k] for k in ['terminal','world_sha256','success','clash_pairs','E_total','added']})
    fixed(S0/'GATE0.json',next(line.split()[0] for line in (S0/'ARTIFACTS.sha256').read_text().splitlines() if line.endswith('  GATE0.json')))
    check(digest(hashes)==read(S0/'GATE0.json')['slots_digest'],'S0 terminal ledger')
    write(TMP/'internal.json',internal)
    g.update(internal_sha256=sha(TMP/'internal.json'),terminals=len(hashes),terminal_digest=digest(hashes),
             precision='deterministic FP32',allow_tf32=False,autocast=False,math_sdp=True,grad=False,time=z.spec(sm.MAIN)['time'])
if __name__=='__main__':
    g=read('GATE0.json')
    try:lock(g)
    except Exception as exc:
        g.update(status='STOP',error=str(exc))
        write('GATE0.json',g)
        raise
    write('GATE0.json',g)
    status('LOCK_PASS')
