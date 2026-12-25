"""Blind case selection, per-molecule diagnostics and generation-only audit."""
from locked import *
import numpy as np,gzip,itertools,importlib.metadata
from rdkit import Chem,rdBase
from rdkit.Chem import QED,inchi
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.Contrib.SA_Score import sascorer

def casepack(lock):
    # No energy data are inputs to this function.
    cfg=read('SEAL_CONFIG.json')
    by_slot=defaultdict(dict)
    for rec in lock['slots']:
        if rec['D2']['success']:by_slot[rec['slot']][rec['arm']]=rec
    a,b=[set(cfg['panels'][n]) for n in ('missing23','strict')]
    groups=[set(range(100))-a-b,a-b,b-a]
    result=[]
    for name,ids in zip(('ordinary','missing23','strict'),groups):
        candidates=[s for s in range(1000) if s//10 in ids and len(by_slot[s])==4]
        check(candidates,'no common slot for '+name)
        s=candidates[0]
        i=s//10
        h=cfg['pockets'][i]['pocket']
        p=R/'cases'/f'{name}_P{i:03}_S{s:04}.sdf'
        xyz=[]
        with Chem.SDWriter(str(p)) as w:
            for arm in ARMS:
                panel,_,mode,_=arm.split('_')
                f=TMP/panel/f'{s:04}'/(mode+'.json')
                fixed(f,by_slot[s][arm]['decision_sha'])
                v=read(f)['results']['D2']
                for kind in ('bare','full'):
                    mol=molecule(v['files'][kind])
                    mol.SetProp('_Name',arm+'_'+kind)
                    for k,val in dict(arm=arm,kind=kind,pocket=h,id=i,slot=s,seed=SEEDS[s%10],
                         frame='world_A',source_sha256=v['files'][kind]['sha256']).items():mol.SetProp(k,str(val))
                    xyz.append(mol.GetConformer().GetPositions())
                    w.write(mol)
        reread=list(Chem.SDMolSupplier(str(p),sanitize=True,removeHs=False))
        check(len(reread)==len(xyz)==8 and all(m is not None for m in reread),'case round trip')
        err=max(float(np.abs(m.GetConformer().GetPositions()-x).max()) for m,x in zip(reread,xyz))
        check(err<1.e-4,'SDF precision')
        result.append(dict(file=str(p.relative_to(R)),sha256=sha(p),id=i,pocket=h,slot=s,seed=SEEDS[s%10],
                      group=name,eligible=len(candidates),max_abs_A=err))
    check(len(set(x['id'] for x in result))==3,'case ID coverage')
    pin('CASE_INDEX.json',dict(selection=cfg['cases'],order=ARMS,per_arm=['bare','full'],cases=result))
    status('CASES_LOCKED',ids=[x['id'] for x in result])

def training_hashes():
    seen=[set(),set()]
    for name in ['train.csv.gz','geom_train_tokens.csv.gz']:
        with gzip.open(checked(A,name),'rt') as f:
            for v in csv.DictReader(f):
                seen[0].add(v['inchi14'])
                seen[1].add(v['scaffold'])
    return seen

def diagnostics(f,contacts,train):
    from posebusters.modules.distance_geometry import check_geometry
    from posebusters.modules.sanity import check_chemistry_using_rdkit
    m=molecule(f)
    orig=Chem.Mol((TMP/f['path']).read_bytes())
    check(len(Chem.GetMolFrags(m))==1,'disconnected passing molecule')
    achiral=Chem.Mol(m)
    Chem.RemoveStereochemistry(achiral)
    key=inchi.MolToInchiKey(achiral)[:14]
    sc=MurckoScaffoldSmiles(mol=achiral,includeChirality=False)
    sc=hashlib.sha256(sc.encode()).hexdigest()
    out=dict(QED=float(QED.qed(m)),SA=float(sascorer.calculateScore(m)),
             molecule_novel=int(key not in train[0]) if key else None,scaffold_novel=int(sc not in train[1]),
             smiles_2d=Chem.MolToSmiles(achiral,isomericSmiles=False),heavy=m.GetNumHeavyAtoms())
    sanity=check_chemistry_using_rdkit(m)['results']
    test=check_geometry(Chem.Mol(m),threshold_bad_bond_length=.25,threshold_bad_angle=.25,
         threshold_clash=.30,bound_matrix_params=dict(set15bounds=True,scaleVDW=True,
         doTriangleSmoothing=True,useMacrocycle14config=False),ignore_hydrogens=True,sanitize=True)['results']
    for k in ('bond_lengths_within_bounds','bond_angles_within_bounds','no_internal_clash'):
        check(isinstance(test[k],(bool,np.bool_)),'no geometry assessment '+k)
    stereo=Chem.FindPotentialStereo(m)
    # Absolute configuration consistency of the generated file with its own 3D coordinates.
    before=Chem.MolToSmiles(orig,isomericSmiles=True,canonical=True)
    after=Chem.MolToSmiles(m,isomericSmiles=True,canonical=True)
    out.update(valence_ok=int(sanity['passes_valence_checks']),sanitize_ok=int(sanity['passes_rdkit_sanity_checks']),
          stereo_ok=int(before==after),potential_stereo=len(stereo),
          undefined_stereo=sum(str(x.specified)!='Specified' for x in stereo),
          undefined_centers=sum(str(x.specified)!='Specified' and 'Tetrahedral' in str(x.type) for x in stereo),
          bad_bonds=int(test['number_short_outlier_bonds']+test['number_long_outlier_bonds']),
          bad_angles=int(test['number_outlier_angles']),pb_clashes=int(test['number_clashes']),
          hard_protein=contacts['protein'],hard_intra=contacts['intra'],min_nonbond=contacts['min_nonbond'],
          angles_lt85=contacts['angles_lt85'])
    check(all(math.isfinite(x) for x in out.values() if isinstance(x,float)),'nonfinite property')
    return out

def extras(v):
    g=v.get('geometry',{})
    if 'full' not in g:return None
    n=g['full']['pairs75']-g['bare']['pairs75']
    check(n>=0,'decoration changed bare contacts')
    return n
def summarize_audit(records):
    def count(name):return sum(bool(r.get(name)) for r in records)
    passing=[x for x in records if x['success']]
    report=dict(slots=len(records),before_pass=count('before_pass'),tried=count('tried'),accepted=count('edited'),
        rollback=count('tried')-count('edited'),rescued=sum(x['success'] and not x['before_pass'] for x in records),
        lost=sum(x['before_pass'] and not x['success'] for x in records),reasons=Counter(r['decision'] for r in records),
        passed=len(passing),D0_pass=count('D0_success'),D0_new=count('D0_new'),D2_new=count('D2_new'),
        D0_same_core_new=count('D0_same_core_new'),D0_same_core_n=count('D0_same_core_pass'),
        D0_all_valid_new=count('D0_valid_new'),D2_all_valid_new=count('D2_valid_new'),
        D0_all_valid=count('D0_valid'),D2_all_valid=count('D2_valid'),
        D0_other_edit=count('D0_other_edit'),shared_main=count('has_main'),suffixes=count('has_suffix'),
        no_ring_sites=count('no_ring_sites'),initial_no_ring_sites=count('initial_no_ring_sites'))
    check(not report['lost'] and report['tried']>=report['accepted'],'editor accounting')
    g=report['geometry']={}
    for k in ('bad_bonds','bad_angles','pb_clashes','hard_protein','hard_intra','undefined_stereo','undefined_centers','angles_lt85'):
        g[k]=sum(bool(r[k]) for r in passing)
        g[k+'_events']=sum(r[k] for r in passing)
    for k in ('valence_ok','sanitize_ok','stereo_ok'):g[k]=sum(r[k] for r in passing)
    v=[r['min_nonbond'] for r in passing if r.get('min_nonbond') is not None]
    g['min_nonbond_min_A']=min(v,default=None)
    g['min_nonbond_median_A']=float(np.median(v)) if v else None
    g['geometry_joint_pass']=sum(not any(r[k] for k in ('bad_bonds','bad_angles','pb_clashes','hard_protein','hard_intra'))
             and all(r[k] for k in ('valence_ok','sanitize_ok','stereo_ok')) for r in passing)
    return report
def bag_summary(lock,cfg):
    bagrows=[]
    for rec in lock['slots']:
        if rec['arm']!=ARMS[2]:continue
        s=rec['slot']
        q=TMP/'C'/f'{s:04}'/'proposal.json'
        fixed(q,rec['proposal_sha'])
        v=read(q)
        tests=v['attempts']
        first=tests[0]['status']=='feasible'
        valid=v['bag'] is not None
        check(1<=len(tests)<=8 and (valid or len(tests)==8) and all(t['status']!='feasible' for t in tests[:-1])
            and (not valid or v['bag']==tests[-1]['bag']),'proposal policy')
        bagrows.append(dict(slot=s,id=s//10,first=int(first),valid=int(valid),attempts=len(tests),bag=v['bag'],
                  statuses=[a['status'] for a in tests]))
    check(len(bagrows)==1000,'C proposal count')
    summary={}
    for name,ids in cfg['panels'].items():
        rr=[v for v in bagrows if v['id'] in ids]
        good=[v for v in rr if v['valid']]
        bags=[tuple(sorted(v['bag'])) for v in good]
        byid=[len(set(tuple(sorted(v['bag'])) for v in good if v['id']==i)) for i in ids]
        summary[name]=dict(n=len(rr),first=sum(v['first'] for v in rr),valid=len(good),attempts=Counter(v['attempts'] for v in rr),
              attempt_status=Counter(k for v in rr for k in v['statuses']),unique=len(set(bags)),
              top_frequency=max(Counter(bags).values(),default=0),unique_fragments=len(set(itertools.chain.from_iterable(bags))),
              pocket_unique_mean=float(np.mean(byid)),one_or_zero=sum(n<=1 for n in byid),
              size=Counter(map(len,bags)))
    return summary,bagrows
def run():
    lock=sealed()
    cfg=read('SEAL_CONFIG.json')
    if not (R/'CASE_INDEX.json').exists():casepack(lock)
    train=training_hashes()
    rdBase.DisableLog('rdApp.warning')
    own=defaultdict(list)
    cache=TMP/'chemistry'
    cache.mkdir(exist_ok=True)
    bags,bagrows=bag_summary(lock,cfg)
    for idx,(rec,d) in enumerate(rows(lock)):
        x=d['results']['D2']
        y=d['results']['D0']
        a=d['audit']
        o=x['output']
        s=rec['slot']
        base=a.get('base',{}).get('D2',{})
        other=a['edit' if x['edited'] else 'base']['D0'] if a else y
        z=dict(arm=rec['arm'],slot=s,id=s//10,seed=SEEDS[s%10],success=o['success'],strict=o['strict'],
            before_pass=x['before_pass'],edited=int(x['edited']),tried=int(x['tried']),
            decision=x.get('reason','proposal_failure'),added=o['added'],failure='|'.join(o['failure']),
            no_ring_sites=int(o.get('deco',{}).get('reason')=='no_ring_sites'),
            initial_no_ring_sites=int(base.get('output',{}).get('deco',{}).get('reason')=='no_ring_sites'),
            D0_success=y['output']['success'],D0_other_edit=int(x['edited']!=y['edited']),
            has_main=int(base.get('main_steps',0)==17),has_suffix=int(base.get('suffix_steps',0)==9),
            D0_same_core_pass=other['output']['success'],D0_same_core_new=int(other['output']['success'] and bool(extras(other))),
            D0_new=int(y['output']['success'] and bool(extras(y))),D2_new=int(o['success'] and bool(extras(x))),
            D0_valid=int(extras(y) is not None),D2_valid=int(extras(x) is not None),
            D0_valid_new=int(bool(extras(y))),D2_valid_new=int(bool(extras(x))),
            input_bag=' '.join(map(str,d['initial_bag'] or [])),final_bag=' '.join(map(str,x.get('bag',[]))))
        if rec['arm'].startswith('C'):
            br=bagrows[s]
            check(br['slot']==s and br['bag']==d['initial_bag'],'C source')
            z.update(first_feasible=br['first'],feasible=br['valid'],attempts=br['attempts'])
        if o['success']:
            f=x['files']['full']
            p=cache/(f['sha256']+'.json')
            if not p.exists():write(p,diagnostics(f,o['final_contacts'],train))
            z.update(read(p))
            z.update(x['geometry']['full'])
            z.update(extra_pairs=extras(x),clash75=int(z['pairs75']>0),world_sha256=f['sha256'])
        own[z['arm']].append(z)
        if (idx+1)%500==0:status('GEOMETRY',records=idx+1)
    audit=dict(proposals=bags,training_union=dict(inchi14=len(train[0]),murcko=len(train[1])),
        versions=dict(posebusters=importlib.metadata.version('posebusters'),rdkit=rdBase.rdkitVersion),
        criteria=dict(bonds=.25,angles=.25,internal_clash=.30,hard_protein_A=1.5,hard_intra_A=1.6,
            stereo='isomeric SMILES preserved after reassignment from generated 3D; no native comparison'),
        panels={name:{k:summarize_audit([r for r in data if r['id'] in ids]) for k,data in own.items()}
                for name,ids in cfg['panels'].items()})
    write(TMP/'generated.json',own)
    check(audit['training_union']=={'inchi14':142890,'murcko':49507},'novelty universe')
    check(audit['versions']['posebusters']=='0.6.5','geometry version')
    write('GEOMETRY.json',audit|dict(rows_sha=sha(TMP/'generated.json')))
    status('AUDIT_DONE')
if __name__=='__main__':guard(lambda:casepack(sealed()) if 'cases' in sys.argv else run(),'audit')
