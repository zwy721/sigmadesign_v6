"""Orthogonal decoration safety checks. Reuse exactly the cached probabilities and bare coordinates."""
from common6 import *
from force6 import *
import copy,ast
from rdkit import Chem
from sigmadesign6.chemistry import SPEC
from backend4 import prepare_deco,stereo,geom,to_world,OLD
from smoke4 import normalize_stereo,stereo_key

def place_factory():
    # Compile the frozen placement function with just one extra rejection test.
    _,orig=prepare_deco()
    text=(OLD/'placement.py').read_text()
    fn,=[t for t in ast.parse(text).body if isinstance(t,ast.FunctionDef) and t.name=='place_decor']
    src=ast.get_source_segment(text,fn).replace('.astype(float)','.astype(np.float32)')
    needle="            log['trials'].append("
    assert src.count(needle)==1
    add="""            if extra_reject(t,dest,pocket,z):fail.append('new_protein_gate')
"""
    env={**orig.__globals__}
    exec(compile(src.replace(needle,add+needle),'v6-6a/placement','exec'),env)
    def use(x,arm):
        zprot=x['prot_z']
        rp=radii(zprot).numpy()
        def reject(t,dest,pocket,z):
            if arm=='D0':return False
            if arm=='D1':return z['protein_min']<2.20
            assert arm=='D2'
            cut=np.float32(.75)*(rp+np.float32(BONDI[SPEC[t][0]]))
            return bool((np.linalg.norm(pocket-dest,axis=1)<cut).any())
        env['extra_reject']=reject
        return env['place_decor'](x['p'],x['sample'],x['pocket'],x['probs'],True)
    return use

def modify(src,arm,pk,use):
    row=copy.deepcopy(src);row.update(arm=arm,source=src['arm'],additional_diffusion=0)
    y=row['output'];slot=row['slot']
    plan=BIG/src['arm']/str(slot)/'placement.pt'
    if not plan.is_file():
        assert not y.get('added') and (not y.get('valid_final') or y.get('deco',{}).get('reason')=='no_ring_sites')
        row['gate_rejections']=0
        return row
    inp=torch.load(plan,weights_only=False,map_location='cpu')
    assert torch.equal(inp['prot_z'],pk['element']) and np.array_equal(inp['pocket'],pk['graph']['pos'].numpy())
    d,acts,m,x=use(inp,arm)
    n=len(y['frag']);xy=inp['sample']['xyz'][inp['p']['keep']].astype(np.float32)
    assert x.dtype==np.float32 and np.array_equal(x[:n],xy)
    prior=y['deco'];occ=prior['occupied']
    assert not set(occ).intersection(a['anchor'] for a in acts)
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if max(i,j)>=n:assert min(i,j) not in occ
    c=geom(m,x,inp['pocket'],n,y['links'])
    assert not(c['new_protein'] or c['new_intra'] or c['added_angles_lt85'])
    g=soft(torch.from_numpy(x),torch.from_numpy(inp['pocket']),radii(elements(m)),radii(inp['prot_z']))
    if arm=='D1' and len(x)>n:assert np.linalg.norm(x[n:,None]-inp['pocket'][None],axis=2).min()>=2.20
    if arm=='D2':assert g['pairs75']==row['geometry']['bare']['pairs75']
    d.update({k:prior[k] for k in ('chiral_nonzero','occupied_edits','occupied','ring_occupied')})
    d['actions']=[[a[k] for k in ('anchor','slot','top','chosen')] for a in acts]
    row['gate_rejections']=sum('new_protein_gate' in q['rejected_by'] for a in acts for q in a['trials'])
    y.update(deco=d,final_contacts=c,added=d['attached'])
    pre=[k for k in y['failure'] if k not in ('invalid_decoration','invalid_final','absolute_protein_clash','absolute_intra_clash')]
    y.update(failure=pre,valid_final=0,success=0,strict=0)
    y.pop('final_stereo',None)
    if d['valid']:
        dec,y['final_stereo']=stereo(m,x)
        y['valid_final']=int(Chem.MolFromSmiles(Chem.MolToSmiles(dec)) is not None and len(Chem.GetMolFrags(dec))==1)
        if not y['valid_final']:pre.append('invalid_final')
        if c['protein']:pre.append('absolute_protein_clash')
        if c['intra']:pre.append('absolute_intra_clash')
        ok=int(y['valid_final'] and y['bare_success'] and not (c['protein'] or c['intra']))
        y.update(success=ok,strict=int(ok and y['added']>0),all_angles_sensitivity=int(ok and not c['angles_lt85']),
                status='success' if ok else ('fail_assembly' if not y['bare_success'] else 'fail_final'))
    else:
        y['status']='fail_decoration';pre.append('invalid_decoration')
    if y['valid_final']:
        world=to_world(dec,pk['frame'])
        row['geometry']['full']=g
        if arm!='D0':
            p=BIG/arm/str(slot)/'full.rdmol';p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(world.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
            row['files']['full']=dict(path=str(p.relative_to(BIG)),sha256=sha(p))
        else:
            src_m=Chem.Mol((BIG/src['files']['full']['path']).read_bytes())
            assert np.array_equal(world.GetConformer().GetPositions(),src_m.GetConformer().GetPositions())
            assert stereo_key(normalize_stereo(world))==stereo_key(normalize_stereo(src_m))
    else:
        row['geometry'].pop('full',None);row['files'].pop('full',None)
    if arm=='D0':
        assert json.loads(json.dumps(y,default=lambda a:a.item()))==src['output']
        assert row['geometry']==src['geometry']
    return row
def run_dec(jobs,pks,winner):
    use=place_factory()
    out=[]
    for j in jobs:
        if j['arm']!=winner:continue
        for arm in DECO:
            v=modify(j,arm,pks[j['pocket']],use)
            assert v['files'].get('bare')==j['files'].get('bare')
            out.append(v)
    assert len(out)==270
    return out
