"""Read-only checks for the release and its paired denominators. --seal writes digests."""
import argparse,ast,csv,hashlib,json,math,sys,subprocess
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem

R=Path(__file__).resolve().parents[1]
OLD=R.parent/'v6_1a_geom_and_e2e'
D=R.parents[1]
sys.path.insert(0,str(D))
from sigmadesign6.bare_bank import BareBank,tally,digest

def read(p):
    return json.loads((R/p).read_text())
def rows(p):
    with (R/p).open() as f:return list(csv.DictReader(f))
def finite(x):
    if isinstance(x,dict):
        for y in x.values():finite(y)
    elif isinstance(x,list):
        for y in x:finite(y)
    elif isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,str):assert x.strip().lower() not in ('inf','-inf','nan','infinity','-infinity')

def files():
    return sorted(p for p in R.rglob('*') if p.is_file() and p.relative_to(R).parts[0] not in ('tmp','logs')
                 and '__pycache__' not in p.parts and p.name!='ARTIFACTS.sha256')
def group(seq):
    z={(row['id'],row['seed']):row for row in seq}
    assert len(seq)==len(z)==147
    return z

def verify_bank():
    audit=read('BANK_AUDIT.json')
    assert audit['static_gate'] and audit['chemistry_gate']
    assert audit['inputs']['bare_bank.py']==digest(D/'sigmadesign6/bare_bank.py')
    assert audit['inputs']['release_rows.csv']==digest(D/'runs/v6_0_audit/release_rows.csv')
    assert audit['inputs']['VOCAB_LOCK.json']==digest(D/'runs/v6_0_audit/VOCAB_LOCK.json')
    bank=BareBank.load(R)
    assert tally(bank.bodies)==audit['union']
    assert '1481/C[P@H2]=O' in bank.bodies
    assert audit['cache_bytes']==(R/'bodies_bare_union.pt').stat().st_size
    assert not (audit['new_clashes'] or audit['lost_anchors'] or audit['nonfinite'] or audit['invalid_graphs'])
    inherited=[]
    for name,body in bank.bodies.items():
        m=bank.reference_mol(name)
        Chem.SanitizeMol(m)
        assert name.split('/',1)[1]==Chem.MolToSmiles(m) and m.GetNumAtoms()==len(body['q'])
        for v in body.values():
            if torch.is_tensor(v):assert torch.isfinite(v).all()
        assert sorted(set(body['patterns']))==body['patterns']
        assert {x for pat in body['patterns'] for x in pat}==set(range(len(body['tip'])))
        assert len(body['origins'])==len(body['codes'])==len(body['desc'])==len(body['tip'])
        for j,a in enumerate(body['site'].tolist()):
            nb=[n.GetIdx() for n in m.GetAtomWithIdx(a).GetNeighbors()]
            if not nb:continue
            lo,hi=body['offsets'][j:j+2]
            x=body['tip'][lo:hi].numpy().astype(float)
            neigh=body['q'][nb].numpy().astype(float)
            ds=np.linalg.norm(x[:,None]-neigh,axis=-1).min(1)
            for pos in np.flatnonzero(ds<1.6):
                inherited.append(dict(key=name,anchor=a,candidate=int(lo+pos),distance=float(ds[pos])))
    assert inherited==audit['inherited_unchanged']==audit['union_clashes']
    assert all(v in audit['old_clashes'] for v in inherited)
    assert len(rows('bank_by_core.csv'))==len(bank.bodies)
    assert len(rows('m2_rejections.csv'))==audit['m2_filtered']
    donors=rows('donors.csv')
    assert len(donors)==len({r['row'] for r in donors})==audit['donors']['rows']
    assert sum(int(r['ports']) for r in donors)==audit['donors']['donor_ports']
    assert sum(int(r['orders'])-int(r['accepted']) for r in donors)==audit['m2_filtered']
    assert sum(int(r['accepted']) for r in donors)-audit['exact_duplicates']==audit['union']['patterns']
    assert len(rows('growth_top15.csv'))==15
    retention=read('PORT_RETENTION.json')
    assert not any(retention[k] for k in ['removed_reference_sets','missing_code_dirs','not_within_radius','lost_pairs',
                                         'inherited_short_contact_bodies_in_panel','zero_pattern_bodies_in_panel'])
    print('bank verified',len(bank.bodies),len(inherited),'inherited contacts')
    return audit

def main(seal,only):
    if not __debug__:raise RuntimeError('Run without -O')
    audit=verify_bank()
    if only:return
    for f in files():
        assert f.stat().st_size and not f.is_symlink()
        if f.suffix=='.json':finite(read(f))
        elif f.suffix=='.csv':
            data=rows(f)
            assert all(None not in r and None not in r.values() for r in data)
            finite(data)
        elif f.suffix=='.py':ast.parse(f.read_text())
        elif f.suffix=='.sh':subprocess.run(['bash','-n',str(f)],check=True)
    ck=digest(D/'runs/v6_1_decoration/best_decoration.pt')
    assert ck==read(D/'runs/v6_1_decoration/RESULTS.json')['checkpoint_sha256']
    for stage in ('union','control','decoration'):
        dev=read('DEVICE_'+stage+'.json')
        assert dev['checkpoint_sha256']==ck and dev['uuid_matches_v61_and_runtime']
        assert not dev['tf32_matmul'] and not dev['tf32_cudnn'] and dev['physical_index']==dev['training_steps']==0
        assert dev['name']=='NVIDIA A100-SXM4-80GB' and dev['dtype']=='float32'
    old=group(read(OLD/'ASSEMBLY.json'))
    ctrl=group(read('ASSEMBLY_control.json'))
    new=group(read('ASSEMBLY.json'))
    data=group(read('E2E_TRAJECTORIES.json')['trajectories'])
    before=group(read(OLD/'E2E_TRAJECTORIES.json')['trajectories'])
    assert list(old)==list(ctrl)==list(new)==list(before)==list(data)
    reach=rows('reachability_compare.csv')
    assert len(reach)==49 and list(old)==[(int(x['id']),s) for x in reach for s in [14317,28109,46703]]
    assert len(rows('paired_147.csv'))==147
    for k,r in new.items():
        assert old[k]['raw']['init']==r['raw']['init']==ctrl[k]['raw']['init']
        for stage in ('raw','gated'):
            for name in ['terminal','output','init','connected','physical','success']:
                assert old[k][stage].get(name)==ctrl[k][stage].get(name)
        b,t=r['raw'],r['suffix']
        assert bool(r['trigger'])==bool(b.get('eligible') and not b['success'])==bool(t)
        take=bool(t and t['complete'] and (t['success'] or (t['min_nonbond_A'] or 0)>(b['min_nonbond_A'] or 0)))
        assert take==bool(r['adopt']) and (t if take else b)==r['gated']
        y=data[k]
        for name in ['connected','physical','success','valid']:assert y['bare'][name]==r['gated'][name]
        assert y.get('v5')==before[k].get('v5') and y.get('v5_raw')==before[k].get('v5_raw')
        assert y['ref']==before[k]['ref'] and y['ref_added']==before[k]['ref_added']
        assert bool(y['scored'])==bool(y['bare']['connected'] and y['bare']['valid'])
        if not y['scored']:
            assert y['reason'] and not (y['raw']['e2e_success'] or y['gated']['e2e_success'])
            continue
        assert set(y['occupied'])=={a for e in y['ports'] for a in e['atoms']}
        for mode in ('raw','gated'):
            a=y[mode]
            assert a['attached']==sum(int(v['chosen']>0) for v in a['actions'])
            assert a['e2e_success']==int(bool(y['bare']['success'] and a['valid'] and a['protein_min']>=1.50 and a['intra_min']>=1.60))
            assert not set(y['occupied'])&{v['anchor'] for v in a['actions']}
            if mode=='gated':
                assert not (a['new_protein_clash'] or a['new_intra_clash'])
                for event in a['actions']:
                    if event['chosen']:
                        z=event['trials'][-1]['best']
                        assert z['min_angle']>=85 and z['intra_min']>=1.60 and z['protein_min']>=1.50
    paired=read('PAIRED_COMPARE_V6_1A_VS_V6_2A.json')
    for section,total in paired['groups'].items():
        records=[k for k in new if k[0] in total['ids']]
        assert len(records)==total['trajectories']==3*total['complexes']
        changes=list(total['paired_endpoint_changes'].values())
        assert sum(c['n'] for c in changes)==len(records)
        for count,flip in [('gains','gained'),('losses','lost')]:
            assert sum(c[count] for c in changes)==len(total['flips_gated'][flip])
        for version,values in [('v6_1a',before),('v6_2a',data)]:
            q=total[version]
            assert sum(c[version]['correct'] for c in changes)==q['topology_2d']
            for f in ['raw','gated']:
                assert sum(c[version][f] for c in changes)==q[f]['success']
            for metric in ['connected','physical','success']:
                assert q['W1'][metric]==sum(values[k]['bare'][metric] for k in records)
                if 'v5' in total:assert total['v5']['W1'][metric]==sum(values[k]['v5'][metric] for k in records)
            for mode in ['raw','gated']:
                hits=[k for k in records if values[k][mode]['e2e_success']]
                assert q[mode]['success']==len(hits) and q[mode]['pass3']==len({k[0] for k in hits})
            assert q['topology_2d']==sum(values[k]['bare'].get('reference_constitution',0) for k in records)
    assert paired['groups']['old_reachable']['complexes']==31 and paired['groups']['old_unreachable']['complexes']==11
    assert paired['groups']['strict']['complexes']==9
    for panel,target,n in [('unlocked','7_UNLOCKED',21),('subset','BARE_SUBSET',126)]:
        result=read('E2E_OFFICIAL_'+target+'.json')
        assert len(result['trajectories'])==len(rows('official_'+target.lower()+'.csv'))==n
        for mode in ('raw','gated'):
            assert result['total'][mode]['e2e_success']==paired['groups'][panel]['v6_2a'][mode]['success']
    for tag in ['union','control']:
        t=read('TIMING_'+tag+'.json')
        assert t['matched_priors']==147 and abs(sum(t['phase_s'].values())-t['wall_s'])<1e-5
        assert sum(v['count'] for v in t['batches'])==147+t['triggered']
        assert 0<t['dp_s']<t['sim_s']<=t['wall_s']
    cases=rows('cases/index.csv')
    assert len(cases)==len(list((R/'cases').rglob('*.sdf')))==paired['cases']['files']<=24
    assert len(cases)==3*len({r['id'] for r in cases})
    for case in cases:
        k=int(case['id']),int(case['seed'])
        assert data[k]['gated']['e2e_success'] and not before[k]['gated']['e2e_success']
        f=R/case['path']
        assert digest(f)==case['sha256'] and float(case['max_A'])<.001
        m,=list(Chem.SDMolSupplier(str(f),removeHs=False,strictParsing=True))
        assert m is not None and m.GetNumAtoms()==int(case['atoms']) and m.GetConformer().Is3D()
        assert np.isfinite(m.GetConformer().GetPositions()).all()
    if seal:
        doc=dict(verified=True,bodies=audit['union']['bodies'],cache_sha256=audit['files']['bodies_bare_union.pt'],
                 decoration_sha256=ck,matched_priors=147,control_terminals_reproduced=147,
                 scored=sum(q['scored'] for q in data.values()),sdf_count=len(cases),max_sdf_error_A=paired['cases']['max_A'])
        (R/'VERIFICATION.json').write_text(json.dumps(doc,indent=2)+'\n')
    text=''.join(digest(f)+'  '+f.relative_to(R).as_posix()+'\n' for f in files())
    if seal:(R/'ARTIFACTS.sha256').write_text(text)
    assert text==(R/'ARTIFACTS.sha256').read_text()
    print('verified',len(files()),'files, 147 paired trajectories,',len(cases),'SDF')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seal',action='store_true')
    p.add_argument('--bank-only',action='store_true')
    opt=p.parse_args()
    main(opt.seal,opt.bank_only)
