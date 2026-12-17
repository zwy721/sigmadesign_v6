"""Independent offline validation. No model imports or writes unless --seal is specified."""
import argparse,ast,csv,hashlib,json,math,subprocess
from pathlib import Path
from rdkit import Chem

R=Path(__file__).resolve().parents[1]
V6=R.parents[1]
T=R.parent/'v6_1_decoration'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(file):return json.loads((R/file).read_text())
def rows(file):
    with (R/file).open() as f:return list(csv.DictReader(f))
def finite(x):
    if isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)
    elif isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,str):assert x.strip().lower() not in ('-inf','inf','nan','infinity','-infinity')

def outputs():
    return sorted(p for p in R.rglob('*') if p.is_file() and p.relative_to(R).parts[0] not in ('tmp','logs','__pycache__')
                  and '__pycache__' not in p.parts and p.name!='ARTIFACTS.sha256')

def verify(seal=False):
    for p in outputs():
        assert p.stat().st_size and not p.is_symlink()
        if p.suffix=='.py':ast.parse(p.read_text())
        elif p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
        elif p.suffix=='.json':finite(read(p))
        elif p.suffix=='.csv':
            values=rows(p)
            assert values and all(None not in v and None not in v.values() for v in values)
            finite(values)
    ck=sha(T/'best_decoration.pt')
    assert ck==read(T/'RESULTS.json')['checkpoint_sha256']
    for stage in ['validation','assembly','decoration']:
        dev=read('DEVICE_'+stage+'.json')
        assert dev['checkpoint_sha256']==ck and dev['uuid_matches_v61_and_runtime']
        assert dev['physical_index']==dev['training_steps']==0 and not (dev['tf32_matmul'] or dev['tf32_cudnn'])
        assert dev['name']=='NVIDIA A100-SXM4-80GB' and dev['dtype']=='float32'
        assert dev['chemistry_sha256']==sha(V6/'sigmadesign6/chemistry.py')
    assert hashlib.sha256((V6/'sigmadesign6/chemistry.py').read_bytes().split(b'\ndef bridge_normal(')[0]).hexdigest()==read(R.parent/'v6_0_audit/VOCAB_LOCK.json')['chemistry_sha256']
    g=read('GEOM_FIX_200.json')
    old=rows(T/'physical_200.csv');current=rows('physical_200_v2.csv')
    assert len(current)==len(old)==len(set(r['graph'] for r in current))==200
    for a,b in zip(old,current,strict=True):
        for k,v in a.items():assert float(b[k if k in ['id','graph'] else 'old_'+k])==float(v)
    for mode in ['raw','gated']:
        for k in ['valid','attached','protein_clash','intra_clash','fallbacks']:
            assert sum(int(v[mode+'_'+k]) for v in current)==g[mode][k]
    assert len(rows('bridge_all_including_masked.csv'))==g['all_sp3_3_including_masked']['n']
    assert len(rows('bridge_angles.csv'))==g['diagnosis']['n']
    d=read('DEEP_AUDIT.json')
    assert not any(d['overlap'].values()) and d['train_parents']==7600 and len(rows('murcko_val.csv'))==512
    assert d['all']['pairs']==5600 and d['seen']['parents']+d['unseen']['parents']==512
    for k in ['normal','zero','shuffle','clear']:
        assert d['all'][k]['sites']==d['seen'][k]['sites']+d['unseen'][k]['sites']==sum(t[k]['sites'] for t in d['layers'].values())==63139
    plan=rows('panel_selection.csv')
    assert sorted(int(x['id']) for x in plan)==list(range(100))
    meta=read('TEMPLATE_MAPPING.json')
    assert len(meta['summary'])==49 and all(t['direct']+t['crop']==t['N'] and not t['failed'] for t in meta['summary'])
    a=read('ASSEMBLY.json');e=read('E2E_TRAJECTORIES.json')['trajectories']
    assert len(a)==len(e)==147
    expected={(int(r['id']),s) for r in plan if r['panel']!='excluded' for s in [14317,28109,46703]}
    assert expected=={(r['id'],r['seed']) for r in a}=={(r['id'],r['seed']) for r in e}
    for v,r in zip(a,e,strict=True):
        assert (v['id'],v['seed'])==(r['id'],r['seed'])
        b,t=v['raw'],v['suffix']
        assert bool(v['trigger'])==bool(b.get('eligible') and not b['success'])==bool(t)
        take=bool(t and t['complete'] and (t['success'] or (t['min_nonbond_A'] or 0)>(b['min_nonbond_A'] or 0)))
        assert take==bool(v['adopt']) and v['gated']==(t if take else b)
        for k in ['connected','physical','success','valid']:assert v['gated'][k]==r['bare'][k]
        assert bool(r['scored'])==bool(r['bare']['connected'] and r['bare']['valid'])
        if not r['scored']:
            assert r['reason'] and not (r['raw']['e2e_success'] or r['gated']['e2e_success'])
            continue
        assert set(r['occupied'])=={a for q in r['ports'] for a in q['atoms']}
        for tag in ['raw','gated']:
            y=r[tag]
            assert y['e2e_success']==int(bool(r['bare']['success'] and y['valid'] and y['intra_min']>=1.60 and y['protein_min']>=1.50))
            assert y['attached']==sum(t['chosen']!=0 for t in y['actions'])
            assert not set(r['occupied']) & {q['anchor'] for q in y['actions']}
            if tag=='gated':
                assert not (y['new_protein_clash'] or y['new_intra_clash'])
                for act in y['actions']:
                    if act['chosen']:
                        v=act['trials'][-1]['best']
                        assert v['min_angle']>=85 and v['intra_min']>=1.6 and v['protein_min']>=1.5
    for panel,name,n in [('unlocked','7_UNLOCKED',21),('subset','BARE_SUBSET',126)]:
        summary=read('E2E_OFFICIAL_'+name+'.json')
        g=[v for v in e if v['panel']==panel]
        tab=rows('official_'+name.lower()+'.csv')
        assert n==len(g)==len(tab)==len(summary['trajectories'])
        for row,record in zip(tab,summary['trajectories'],strict=True):
            assert all(str(record.get(k,''))==v for k,v in row.items())
        total=summary['total']
        for tag in ['raw','gated']:
            assert total[tag]['e2e_success']==sum(r[tag]['e2e_success'] for r in g)
            assert total[tag]['pass3']==len({r['id'] for r in g if r[tag]['e2e_success']})
    cases=rows('cases/index.csv')
    assert len(cases)==len(list((R/'cases').rglob('*.sdf')))==21
    assert {int(r['id']) for r in cases if r['panel']=='unlocked'}=={r['id'] for r in e if r['panel']=='unlocked' and r['gated']['e2e_success']}
    for case in cases:
        p=R/case['path']
        assert sha(p)==case['sha256'] and float(case['max_A'])<.001
        m,=list(Chem.SDMolSupplier(str(p),removeHs=False,strictParsing=True))
        assert m is not None and m.GetNumAtoms()==int(case['atoms']) and m.GetConformer().Is3D()
        assert all(math.isfinite(x) for x in m.GetConformer().GetPositions().flat)
    if seal:
        payload=dict(validation_pairs=5600,active=63139,physical_pairs_checked=200,official_screened=100,
                     trajectory_keys=len(expected),unscored_failures=sum(not r['scored'] for r in e),
                     sdf_checked=len(cases),max_error_A=max(float(c['max_A']) for c in cases),
                     pass_checks=True,checkpoint_sha256=ck,chemistry_sha256=dev['chemistry_sha256'])
        (R/'VERIFICATION.json').write_text(json.dumps(payload,indent=2)+'\n')
    computed=''.join(sha(p)+'  '+p.relative_to(R).as_posix()+'\n' for p in outputs())
    if seal:(R/'ARTIFACTS.sha256').write_text(computed)
    assert computed==(R/'ARTIFACTS.sha256').read_text()
    print('verified',len(outputs()),'files,',len(e),'trajectories,',len(cases),'SDF')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    verify(parser.parse_args().seal)
