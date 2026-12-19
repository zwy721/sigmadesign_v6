"""Predetermined pretraining adapter and rejection tests on the development domain."""
from backend4 import *
from vocab4 import tab
from rdkit import Chem
import gzip,csv

def plan():
    assert read('WITNESS_TESTS.json')['passed']
    assert len(read('EXPOSURE_AUDIT.json')['per_pocket'])==30
    sol=Solver();cap=read('CONFIG.json')['search_limit']
    split=read('POCKET_SPLIT_AUDIT.json')
    xs=[];registered=set()
    for s in ['train','val_select']:
        assert sha(R/(s+'.csv.gz'))==split['digests'][s+'.csv.gz']
        assert sha(R/(s+'_tokens.csv.gz'))==read('VOCAB_AUDIT.json')['labels_sha'][s]
        for a,b in zip(tab(s),tab(s+'_tokens'),strict=True):
            assert a['id']==b['id']
            bag=tuple(map(int,b['bag'].split()))
            xs.append((a['pocket'],bag))
            registered.add(bag)
    xs.sort(key=lambda z:digest(642013,z[0],z[1]))
    items=[]
    for n in [3,6]:
        for h,bag in xs:
            if len(bag)!=n:continue
            w=sol(bag,cap,True)
            if w['status']=='feasible':
                items.append(dict(kind='dev_reference',pocket=h,bag=bag,witness=w))
                break
    assert len(items)==2
    for m,n in enumerate((3,4,5)):
        for j,(h,a) in enumerate(xs):
            if len(a)<n-1:continue
            b=xs[(j+13*m+1)%len(xs)][1]
            tokens=list(a[:n-1])+[a[0] if m==0 else b[0]]
            bag=tuple(sorted(tokens,key=sol.rank.__getitem__))
            if bag in registered or any(it['bag']==bag or it['pocket']==h for it in items):continue
            w=sol(bag,cap,True)
            if w['status']=='feasible':
                items.append(dict(kind='recombined',pocket=h,bag=bag,witness=w));break
    assert len(items)==5 and any(len(set(x['bag']))<len(x['bag']) for x in items[2:])
    for j,x in enumerate(items):x.update(seed=642013+j,known=x['bag'] in registered)
    write('SMOKE_PLAN.json',dict(items=items,scope='Only final CD train + val_select, no official or test-dev bags',
        entries=len(xs),bags=len(registered),sha=digest(sorted(registered))))
    print('smoke',[(row['kind'],row['bag'],row['known']) for row in items])

def normalize_stereo(mol):
    m=Chem.Mol(mol)
    assert m.GetNumConformers()==1 and m.GetConformer().Is3D()
    for atom in m.GetAtoms():atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True)
    Chem.AssignStereochemistry(m,force=True,cleanIt=True)
    return m
def stereo_key(mol):
    assert all(a.GetAtomMapNum()==0 for a in mol.GetAtoms())
    return Chem.MolToSmiles(mol,isomericSmiles=True,canonical=True)
def sdf_check(mol,path,tag):
    m=normalize_stereo(mol)
    m.SetProp('_Name',tag)
    with Chem.SDWriter(str(path)) as writer:writer.write(m)
    back,=list(Chem.SDMolSupplier(str(path),sanitize=True,removeHs=False,strictParsing=True))
    assert back is not None and back.GetProp('_Name')==tag
    assert back.GetNumAtoms()==m.GetNumAtoms()==mol.GetNumAtoms()
    assert all(a.GetAtomMapNum()==0 for a in back.GetAtoms())
    back=normalize_stereo(back)
    def basic(x):
        return ([(a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsotope()) for a in x.GetAtoms()],
          sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),str(b.GetBondType())) for b in x.GetBonds()))
    assert basic(mol)==basic(m)==basic(back)
    assert stereo_key(m)==stereo_key(back),(tag,stereo_key(m),stereo_key(back))
    diff=float(np.linalg.norm(m.GetConformer().GetPositions()-back.GetConformer().GetPositions(),axis=1).max())
    assert diff<1.e-4
    return dict(max_error_A=diff,atom_order='input index, 0 based',atoms=m.GetNumAtoms(),
        elements_bonds_charge_maps_stereo=True,all_atom_maps_zero=True,stereo_smiles=stereo_key(m),sha256=sha(path))
def phosphate_regression():
    src=R/'incident_smoke_atommap/smoke_sdf/smoke_1_bare.sdf'
    old,=list(Chem.SDMolSupplier(str(src),sanitize=True,removeHs=False,strictParsing=True))
    assert old.GetNumAtoms()==27 and old.GetAtomWithIdx(14).GetAtomMapNum()==15
    assert old.GetAtomWithIdx(14).GetAtomicNum()==15
    clean=normalize_stereo(old)
    assert clean.GetAtomWithIdx(14).GetChiralTag()==Chem.ChiralType.CHI_UNSPECIFIED
    path=R/'phosphate_regression.sdf'
    info=sdf_check(clean,path,'phosphate_no_maps')
    assert info['stereo_smiles']==stereo_key(clean)
    info.update(source_sha=sha(src),mapped_tag=str(old.GetAtomWithIdx(14).GetChiralTag()),
        normalized_tag=str(clean.GetAtomWithIdx(14).GetChiralTag()),phosphorus_index=14,passed=True)
    write('PHOSPHATE_REGRESSION.json',info)
    return info
def negatives(sol,cap):
    invalid=sol([0,2185],cap)
    assert invalid['reason']=='constraint_inactive_token'
    terminal=sol.deg.index(1)
    impossible=sol([terminal]*3,cap)
    assert impossible['status']=='proven_infeasible' and impossible['reason']=='insufficient_degree'
    obj=Chem.MolFromSmiles('CCC')
    points=np.array([[0.,0,0],[1.5,0,0],[.1,0,0]],np.float32)
    contacts=geom(obj,points,points[:1],2)
    assert contacts['protein'] and contacts['intra'] and contacts['new_intra'] and contacts['new_protein']
    return dict(invalid=invalid,impossible=impossible,collision=dict(status='reject_collision',**contacts))

def run():
    assert not (R/'BACKEND_SMOKE_TEST.json').exists() and not (R/'ERROR.json').exists()
    assert read('UNIT_TESTS.json')['protein']['passed']
    assert (R/'logs/cache_dev.exit').read_text().strip()=='0'
    plan0=read('SMOKE_PLAN.json')
    state('0.5','冻结后端冒烟，5 个已锁定开发袋')
    folder=BIG/'smoke_unmapped'
    sol=Solver();source=Pockets()
    cap=read('CONFIG.json')['search_limit']
    out=dict(passed=False,inputs_sha=sha(R/'SMOKE_PLAN.json'),backend_sha=sha(R/'BACKEND_LOCK.json'),
        backend_code=sha(R/'code/backend4.py'),negative=negatives(sol,cap),reference_geometry=False,plans=[],sdf_count=0,
        phosphate=read('PHOSPHATE_REGRESSION.json'))
    assert out['phosphate']['passed'] and read('RESUME_AUDIT.json')['passed']
    write('BACKEND_SMOKE_TEST.json',out)
    z,rc=protocol(folder/'run')
    dev=gpu('smoke')
    engine=Engine(sol,z,rc,dev)
    out['before']=engine.identity
    (R/'smoke_sdf').mkdir(exist_ok=False)
    for i,r in enumerate(plan0['items']):
        h=r['pocket'];sd=r['seed'];bag=r['bag']
        p=source.get(h)
        w=sol(bag,cap,True)
        assert w['status']=='feasible' and w['witness']==r['witness']['witness']
        keys=[sol.keys[t] for t in bag]
        outcome,core,molecule=engine.run(keys,{k:p[k] for k in ('graph','element')},sd,h,folder/f'case_{i}')
        checks={}
        for key,m in [('bare',core),('full',molecule)]:
            if m is None:continue
            tag=f'smoke_{i}_{key}'
            checks[key]=sdf_check(to_world(m,p['frame']),R/'smoke_sdf'/(tag+'.sdf'),tag)
            out['sdf_count']+=1
        out['plans'].append(dict(index=i,kind=r['kind'],pocket=h,bag=bag,seed=sd,output=outcome,readback=checks))
        write('BACKEND_SMOKE_TEST.json',out)
        print('outcome',i,r['kind'],outcome['status'],outcome['failure'],flush=True)
    engine.verify();out.update(after=engine.fingers())
    out['deco_checked']=sum('deco' in row['output'] and 'actions' in row['output']['deco'] and 'reason' not in row['output']['deco'] for row in out['plans'])
    if not out['sdf_count'] or not out['deco_checked']:raise Blocked('No exportable SDF or untested decoration interface')
    out['passed']=True
    write('BACKEND_SMOKE_TEST.json',out)
    state('0.5','后端冒烟与预期拒绝检查完成',exports=out['sdf_count'])
if __name__=='__main__':
    if sys.argv[1:]==['plan']:execute('0-smoke-plan',plan)
    elif sys.argv[1:]==['run']:execute('0.5',run)
    else:raise SystemExit('plan|run')
