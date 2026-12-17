from .common import *
from .identity import official
from .chemistry import *
from types import SimpleNamespace
from sigmadesign.joint.release_graphs import read_observation
from sigmadesign5.templates import isolated_core,body_key
from rdkit import rdBase

def coverage():
    gate=read(A/'GATE0.json')
    assert gate['pass_gate'] and sha(A/'VOCAB_LOCK.json')==gate['lock_sha256']
    rdBase.DisableLog('rdApp.warning')
    _,test=official()
    lib=SimpleNamespace(release=L,templates_by_condition={(int(r['core_id']),r['condition_id']) for r in rows(A/'release_rows.csv')})
    body={r['body'] for r in rows(A/'bodies.csv') if not r['excluded']}
    bare={(int(r['core_id']),r['bare']) for r in rows(A/'bodies.csv') if r['bare'] and not r['excluded']}
    out=[]
    for r in test:
        if int(r['supported']): continue
        obs=read_observation(lib,DATA/r['ligand'])
        ports={p['source_anchor'] for u in obs.rep.units for p in u.record['ports']}
        miss=[]; left=[]
        for u in obs.rep.units:
            if u.core_id is None:
                left.append('no_core/'+u.core_key)
                continue
            indices=list(u.rigid_atom_set)
            m=isolated_core(obs.molecule,indices)
            key=body_key(u.core_id,m)
            if key in body: continue
            mods=[(indices.index(a),indices.index(b)) for a,b in (x['source_atoms'] for x in u.record['modifications'])]
            mb,e,_,_=strip(m,mods,{j for j,a in enumerate(indices) if a in ports})
            miss.append(key)
            if smi(restore(mb,e))!=smi(m) or (u.core_id,smi(mb)) not in bare:
                left.append(body_key(u.core_id,mb))
        ok=all(u.core_id is not None for u in obs.rep.units)
        out.append(dict(id=r['id'],historical=r['reason'],all_core_ids_present=int(ok),missing_body=json.dumps(miss),unresolved=json.dumps(left),
            v6_1_static_match=int(ok and bool(miss) and not left)))
    assert len(out)==23
    table(A/'official_23.csv',out)
    stats=dict(all_core_ids_present=sum(x['all_core_ids_present'] for x in out),v6_1_static_match=sum(x['v6_1_static_match'] for x in out))
    print(stats)
    write(A/'coverage.json',stats)
if __name__=='__main__':coverage()
