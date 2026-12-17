from runtime_v6a import *
from sigmadesign6.identity import official
from sigmadesign.joint.release_graphs import read_observation
from sigmadesign5.templates import body_key,isolated_core,normalize_capped,atom_orders
from types import SimpleNamespace
from collections import Counter
from sigmadesign5.connection_data import read_pocket
from sigmadesign.joint.pocket_frame import ProteinFrame

OFF=path('OFF')
SEEDS=[14317,28109,46703]
UNLOCK=[0,3,7,8,41,72,88]
def catalogue():
    data=rows(A/'release_rows.csv')
    lib=SimpleNamespace(release=L,templates_by_condition={(int(r['core_id']),r['condition_id']) for r in data})
    return lib,{int(r['row']):r for r in data}

def fragments(lib,r):
    obs=read_observation(lib,DATA/r['ligand'])
    assert smi(obs.molecule)==r['canonical']
    ports={p['source_anchor'] for u in obs.rep.units for p in u.record['ports']}
    parts=[];allmods=[]
    for u in obs.rep.units:
        ix=list(u.rigid_atom_set)
        m=isolated_core(obs.molecule,ix)
        mods=[z['source_atoms'] for z in u.record['modifications']]
        pairs=[(ix.index(a),ix.index(b)) for a,b in mods]
        blocked={j for j,a in enumerate(ix) if a in ports}
        bare,e,keep,used=strip(m,pairs,blocked)
        assert smi(restore(bare,e))==smi(m)
        bare=normalize_capped(bare)
        key=body_key(u.core_id,bare)
        parts.append(dict(core=u.core_id,original=body_key(u.core_id,m),key=key,removed=len(ix)-len(keep),
             source_kept=[ix[j] for j in keep],mol=bare))
        allmods.extend(mods)
    mb,edits,keep,blocked=strip(obs.molecule,allmods,ports)
    assert smi(restore(mb,edits))==smi(obs.molecule)
    assert set(keep)=={a for part in parts for a in part['source_kept']}
    return obs,parts,(mb,edits,keep,blocked)

def main():
    _,test=official()
    lib,_=catalogue()
    keys={x['body'] for x in rows(A/'bodies.csv') if not x['excluded']}
    assert UNLOCK==[int(x['id']) for x in rows(A/'official_23.csv') if int(x['v6_1_static_match'])]
    audit=[]
    for i,r in enumerate(test):
        n=int(r['N'])
        line=dict(id=i,N=n,supported=int(r['supported']),strict=int(r['OFFICIAL_C0_UNSEEN_STRICT']),removed='',direct='',crop='',panel='excluded',reason=r['reason'])
        audit.append(line)
        if i not in UNLOCK and not int(r['OFFICIAL_ALL_MULTI']):
            if int(r['supported']):line['reason']='original single'
            continue
        obs,parts,_=fragments(lib,r)
        assert len(parts)==n,(i,n,len(parts))
        if i not in UNLOCK:
            data=OFF/'inputs'/f'{i}.pt'
            assert sha(data)==r['input_sha']
            original=torch.load(data,weights_only=True,map_location='cpu')['keys']
            assert [p['original'] for p in parts]==list(original),(i,parts,original)
        removed=sum(p['removed'] for p in parts)
        missing=[p['key'] for p in parts if p['key'] not in keys]
        line.update(removed=removed,direct=n-len(missing),crop=len(missing),panel='unlocked' if i in UNLOCK else 'subset' if removed else 'excluded',reason='' if removed else 'no removable decoration')
        if missing or i in UNLOCK: print(i,n,removed,missing,flush=True)
    assert sum(x['supported'] and x['N']>1 for x in audit)==73
    print(Counter(x['panel'] for x in audit))
    table(R/'panel_selection.csv',audit)
if __name__=='__main__':main()
