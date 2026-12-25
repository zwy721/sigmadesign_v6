"""Comparison access is activated after the generation and scoring locks."""
from locked import *
from collections import Counter
from pathlib import Path
import shutil
M25SEAL=V6/'runs/m25_official100_seal'
def baseline_manifest():
    sealed()
    check((R/'CASE_INDEX.json').is_file(),'case lock')
    files=['ARTIFACTS.sha256','SUMMARY.json','SLOTS.csv','GEOMETRY.json','AUDIT.json','CONFIG.json']
    BASEFILES.update({M25SEAL/n for n in files})
    mf=sha(M25SEAL/'ARTIFACTS.sha256')
    pin(TMP/'comparison_manifest.json',dict(archive=mf))
    ROOTS[M25SEAL]=mf
    cfg=read(checked(M25SEAL,'CONFIG.json'))
    here=read('SEAL_CONFIG.json')
    for k in ('panels','pockets','seeds','boxes_sha','protein_cache','protein_npz','B_pair_digest','bootstrap','vina','steps','proposal','A3'):
        check(here[k]==cfg[k],'M25 protocol drift '+k)

def v7_geometry(base):
    # The v7-final scratch directory was retired. Reconstruct generated D2
    # files from *generated* bare archives and the immutable action ledger.
    # Accept only a byte-identical RDKit record from the generation lock.
    import audit,numpy as np
    import geometry,ast
    from unittest.mock import patch
    # v7-final used backend4.fragment(..., fp32=True) for all three helpers.
    local={'np':np}
    src=(V6/'sigmadesign6/chemistry.py').read_text()
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in ('directions','bridge_normal','directions_v2'):
            body=ast.get_source_segment(src,fn).replace('.astype(float)','.astype(np.float32)').replace('dtype=np.float64','dtype=np.float32')
            body=body.replace('np.sqrt(3)','np.sqrt(np.float32(3))').replace('np.sqrt(2/3)','np.sqrt(np.float32(2/3))')
            exec(compile(body,'archived geometry','exec'),local)
    from geometry import geom,observe,place_decor,to_world,stereo
    from rdkit import Chem
    from protocol import lines
    gate=read(checked(F,'DECISION_LOCK.json'))
    edits={x['slot']:x for x in lines(checked(J,'TASKS.jsonl'))}
    common={x['slot']:x for x in lines(checked(Q,'TASKS.jsonl')) if x['arm']=='A3_D0'}
    train=audit.training_hashes()
    pks=proteins()
    boxes=read(TMP/'boxes.json')
    folder=TMP/'pb_v7'
    folder.mkdir(exist_ok=True)
    recovered={}
    discrepancies=[]
    for r in base['v7-final']:
        slot=r['slot']
        source=edits[slot]
        method='V7_Edit_Active'
        tried=int(source['fire'][method])
        check(int(source['use'][method])==r['edited']<=tried,'historical edit disposition')
        r.update(tried=tried,rollback=tried-r['edited'],
                 rescued=int(source['why'][method]=='rescue'))
        key=gate['index']['Active'][slot]
        if not key:continue
        d0,d2=[gate['records'][key][k] for k in ['DecoV2_D0','DecoV2_D2']]
        check(d2['success']==r['success'],'historical D2')
        r.update(D0_success=d0['success'],D0_new=int(d0['success'] and d0['post']['pairs']>0),
                 D2_new=int(d2['success'] and d2['post']['pairs']>0))
        if not r['success']:continue
        edited=key.startswith('e')
        row=edits[slot]['edit'] if edited else common[slot]
        ref=row['files']['bare']
        root=CACHE/J.name if edited else Q/'tmp/work'
        rel=('edit' if edited else 'A3_D0')+f'/{slot}/bare.rdmol'
        check(ref['path']==rel and key==('e' if edited else 'a')+str(slot),'bare archive provenance')
        src=root/rel
        check(src.resolve()==src,'generated path')
        p=pks[boxes[str(r['id'])]['pocket']]
        fr=p['frame']
        target=d2['full']['sha256']
        dst=folder/(target+'.rdmol')
        if not dst.exists():
            if not src.is_file():continue
            # Allow just this checksum-pinned generated file in the CPU audit.
            BASEFILES.add(src)
            GENERATED_BARES.add(src)
            try:
                fixed(src,ref['sha256'])
                m=Chem.Mol(src.read_bytes())
            finally:
                BASEFILES.discard(src)
                GENERATED_BARES.discard(src)
            Chem.RemoveStereochemistry(m)
            xyz=((m.GetConformer().GetPositions()-fr['origin'].numpy())@np.linalg.inv(fr['axes'].double().numpy().T)).astype('f4')
            sel=[(a,k,t) for a,k,_,t in d2['actions'] if t]
            if sel:
                out=row['output']
                with patch.object(geometry,"directions_v2",local["directions_v2"]):
                    tokens,s,_=observe(m,xyz,out['frag'],{a for edge in out['links'] for a in edge},p)
                # Replay chosen actions in ledger order, without learning or scoring.
                order=np.zeros((len(tokens['atom']),6))
                for j,(a,k,t) in enumerate(sel):
                    check(a==tokens['atom'][k],'v7 action anchor')
                    order[k,t]=len(sel)-j
                _,acts,m,xyz=place_decor(tokens,s,p['graph']['pos'].numpy(),order,True)
                check([a['chosen'] for a in acts]==[t for _,_,t in sel],'v7 action replay')
            world=to_world(stereo(m,xyz)[0],fr)
            binary=world.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble))
            if hashlib.sha256(binary).hexdigest()!=target:
                _,code=identity(r['id'],row['pocket'],world)
                discrepancies.append(dict(slot=slot,exact=code==r['exact_sha'],smiles=Chem.MolToSmiles(world)))
                continue
            dst.write_bytes(binary)
        fixed(dst,target)
        f=dict(path=str(dst.relative_to(TMP)),sha256=target)
        path=dst.with_suffix('.json')
        if not path.exists():
            m=molecule(f)
            xyz=((m.GetConformer().GetPositions()-fr['origin'].numpy())@fr['axes'].numpy()).astype('f4')
            ct=geom(m,xyz,p['graph']['pos'].numpy(),len(xyz))
            write(path,audit.diagnostics(f,ct,train))
        vals=read(path)
        for k in ('bad_bonds','bad_angles','pb_clashes','hard_protein','hard_intra','valence_ok','sanitize_ok','stereo_ok'):
            r[k]=vals[k]
        recovered[slot]=target
    write('V7_REPLAY.json',dict(verified=recovered,n=len(recovered),required=int(sum(r['success'] for r in base['v7-final'])),unmatched=discrepancies))
    if len(recovered)!=sum(r['success'] for r in base['v7-final']):
        for r in base['v7-final']:r.pop('bad_bonds',None)
    return len(recovered)
