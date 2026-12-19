"""Post-generation evaluation. This is the only path that reconstructs test reference poses."""
from base4 import *
from release4 import sealed
from draw4 import jaccard
from stats4 import avg,dist,paired,describe_bags,basicbag
from smoke4 import normalize_stereo,sdf_check,stereo_key
from backend4 import Pockets,to_world,geom
from sigmadesign6.physical import conformer
from sigmadesign6.chemistry import strip,smi
from sigmadesign.joint.release_graphs import publication_scripts
from vocab4 import tab
import numpy as np,torch,reader,gzip,re
from rdkit import Chem,DataStructs,rdBase
from rdkit.Chem import QED,Descriptors,rdFingerprintGenerator,inchi
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.Contrib.SA_Score import sascorer
from collections import Counter,defaultdict
from itertools import combinations
rdBase.DisableLog('rdApp.warning')
L=Path(os.environ['SIGMADESIGN_LIBRARY'])
FIX=V/'experiments/2026-12/12/library_label_fix/runs'
DATA=Path(os.environ['CROSSDOCKED_ROOT'])
MORGAN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def tag(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()
def records(path):
    with (R/path).open() as f:return [json.loads(l) for l in f]
def protein_xyz(p):
    g=p['graph']
    raw=g['pos'].double()@p['frame']['axes'].double().T+p['frame']['origin'].double()
    mask=(p['element']>1)&g['mask']&(g['node_entity']==4)
    assert torch.isfinite(raw).all() and mask.any()
    return raw.float().numpy(),mask.numpy()
def native_data(plan,pockets):
    # Only the test-specific records identified by the sealed panel are decoded.
    assert (R/'logs/denovo4.exit').read_text().strip()=='0'
    assert sha(R/'TASKS.jsonl')==read('FROZEN_AFTER.json')['jobs_sha']
    publication_scripts()
    from slot_codec import decode
    targets={int(r['id']):r for r in plan}
    gs={int(r['parent']) for r in plan}
    meta=read(L/'manifest.json')['files']
    def fetch(name,key,want):
        f=L/name
        assert sha(f)==meta[name]
        result={}
        pattern=re.compile(rb'"'+key.encode()+rb'"\s*:\s*(\d+)')
        with gzip.open(f,'rb') as stream:
            for line in stream:
                hits=pattern.findall(line)
                if any(int(i) in want for i in hits):
                    value=json.loads(line)
                    if value[key] in want:result[value[key]]=value
        assert set(result)==set(want),(name,len(want),len(result))
        return result
    docs=fetch('library/molecules.jsonl.gz','graph_id',gs)
    pairs=fetch('replay_inputs/library_r1/pairs.jsonl.gz','pair_id',targets)
    assert sha(FIX/'frames.sqlite')==read(FIX/'ledger.json')['frame_sha256']
    db=reader.connect(FIX,'frames')
    refs={};details={};files={}
    for i,r in targets.items():
        h=r['pocket'];g=int(r['parent']);p=pockets[h]
        doc=docs[g];pair=pairs[i]
        assert pair['graph_id']==g and tag(doc['canonical'])==r['identity']
        digest0,psha,indices,blob,error=db.execute('select digest,psha,indices,xyz,error from frames where id=?',(i,)).fetchone()
        assert not error and digest0==pair['sdf_sha256'] and psha==h
        xyz=np.frombuffer(blob,dtype='<f8').reshape(-1,3).astype('f4')
        assert np.isfinite(xyz).all()
        full=decode(doc)
        assert smi(full)==doc['canonical'] and len(xyz)==full.GetNumAtoms()
        ports={p0['source_anchor'] for slot in doc['slots'] for p0 in slot['ports']}
        mods=[x['source_atoms'] for slot in doc['slots'] for x in slot['modifications']]
        bare,edits,keep,blocked=strip(full,mods,ports)
        # Preserve the original atom indices of reference heavy atoms, and use the fixed inverse protein transform.
        b=to_world(conformer(bare,xyz[keep]),p['frame'])
        m=to_world(conformer(full,xyz),p['frame'])
        refs[h]=dict(bare=normalize_stereo(b),full=normalize_stereo(m))
        orig=np.frombuffer(indices,dtype='<i4').tolist()
        assert len(orig)==len(xyz)
        details[h]=dict(id=i,parent=g,source_ligand_sha=digest0,source_pocket_sha=h,bare_to_ligand=keep,
                         ligand_to_source_atom=orig,canonical_hash=r['identity'],frame_blob_sha=hashlib.sha256(blob).hexdigest())
        files[h]=DATA/pair['pocket']
    db.close()
    return refs,details,files

def getmol(record,key):
    if key not in record['files']:return None
    v=record['files'][key];f=BIG/v['path']
    assert sha(f)==v['sha256']
    mol=Chem.Mol(f.read_bytes())
    assert len(Chem.GetMolFrags(mol))==1 and mol.GetNumConformers()==1
    assert np.isfinite(mol.GetConformer().GetPositions()).all()
    return normalize_stereo(mol)
def describe(m,training,native=None):
    assert len(Chem.GetMolFrags(m))==1 and all(a.GetAtomMapNum()==0 for a in m.GetAtoms())
    fp=MORGAN.GetFingerprint(m)
    smiles=stereo_key(m)
    achiral=Chem.Mol(m);Chem.RemoveStereochemistry(achiral)
    ik=inchi.MolToInchiKey(achiral)[:14]
    sc=MurckoScaffoldSmiles(mol=achiral,includeChirality=False)
    stereo=Chem.FindPotentialStereo(m)
    info=dict(MW=Descriptors.MolWt(m),QED=QED.qed(m),SA=sascorer.calculateScore(m),heavy=m.GetNumHeavyAtoms(),
        smiles=smiles,smiles_2d=Chem.MolToSmiles(achiral,isomericSmiles=False),inchi14=ik or None,scaffold=sc,
        molecule_novel=int(ik not in training[0]) if ik else None,scaffold_novel=int(tag(sc) not in training[1]),
        undefined_stereo=sum(str(x.specified)!='Specified' for x in stereo),potential_stereo=len(stereo))
    if not ik:info['novelty_missing']='No InChIKey returned'
    if native is not None:
        ref,r=native
        info.update(Tanimoto=DataStructs.TanimotoSimilarity(fp,r),exact_2d=int(info['smiles_2d']==ref['smiles_2d']),
            exact_stereo=int(smiles==ref['smiles']),MW_delta=info['MW']-ref['MW'],QED_delta=info['QED']-ref['QED'],SA_delta=info['SA']-ref['SA'])
    for k,v in info.items():
        if isinstance(v,float) and not np.isfinite(v):raise FloatingPointError('molecular metric '+k)
    return info,fp

def internal(fps):
    n=len(fps)
    if n<2:return None
    return 1-sum(sum(DataStructs.BulkTanimotoSimilarity(v,fps[:i])) for i,v in enumerate(fps) if i)/(n*(n-1)/2)
def molecular(rows,features):
    if not rows:return dict(n=0,means=None,diversity=None,reason='no eligible molecules')
    allfp=[];groups=defaultdict(list);xs=[]
    for key,h in rows:
        x,fp=features[key]
        allfp.append(fp);groups[h].append(fp);xs.append(x)
    per=[internal(v) for v in groups.values() if len(v)>1]
    names='MW QED SA heavy Tanimoto exact_2d exact_stereo MW_delta QED_delta SA_delta molecule_novel scaffold_novel undefined_stereo potential_stereo'.split()
    return dict(n=len(rows),pockets=len(groups),means={k:avg(v[k] for v in xs) for k in names if k in xs[0]},
        counts={k:sum(v[k] for v in xs if v.get(k) is not None) for k in ('molecule_novel','scaffold_novel','undefined_stereo','exact_2d','exact_stereo') if k in xs[0]},
        novelty_n=sum(v['molecule_novel'] is not None for v in xs),stereo_incomplete=sum(v['undefined_stereo']>0 for v in xs),
        unique_smiles=len({v['smiles_2d'] for v in xs}),unique_scaffolds=len({v['scaffold'] for v in xs}),
        diversity=internal(allfp),within_pocket_diversity=avg(per),within_pockets=len(per),na='Diversity requires at least two structures')
def check_logs(doc,plan):
    fz=read('FROZEN_AFTER.json')
    assert fz['before']==fz['after']==read('BACKEND_SMOKE_TEST.json')['before']
    assert fz['jobs_sha']==sha(R/'TASKS.jsonl') and fz['proposals_sha']==sha(R/'PROPOSALS.jsonl')
    assert fz['test_tasks_sha']==sha(R/'TEST_TASKS.json')
    jobs=records('TASKS.jsonl')
    slots=read('TEST_TASKS.json')['slots'];assert len(jobs)==len(slots)==360
    attempts=defaultdict(list)
    for a in records('PROPOSALS.jsonl'):attempts[a['slot']].append(a)
    assert len(attempts)==360
    bags=read('REFERENCE_BAGS.json');donor=read('test_dev_DONORS.json')
    for i,(v,w) in enumerate(zip(jobs,slots,strict=True)):
        assert all(v[k]==w[k] for k in w) and v['slot']==i
        h=v['pocket'];a=attempts[i];o=v['output'];mode=v['condition']
        assert v['backend_target']==h and v['attempts']==len(a) and v['bag']==a[-1]['bag']
        assert v['conditioning_id']==({'Real':h,'Null':None,'Donor':donor[h],'Reference-Bag':None}[mode])
        assert all(z['pocket']==h and z['method']==v['method'] and z['seed']==v['seed'] and z['attempt']==j+1 for j,z in enumerate(a))
        assert 1<=len(a)<=8 and all(z['status']!='feasible' for z in a[:-1])
        if mode=='Reference-Bag':assert v['bag']==bags[h] and len(a)==1
        elif not v['accepted']:assert len(a)==8
        assert (a[0]['status']=='feasible')==bool(v['first_ok'])
        assert v['accepted']==(a[-1]['status']=='feasible')==bool(o['backend'])==(o['status']!='fail_proposal')
        assert o['success']==(o['status']=='success') and o['strict']==bool(o['success'] and o['added'])
        assert o['valid_bare']==('bare' in v['files']) and o['valid_final']==('full' in v['files'])
        for key in ('chiral_nonzero','occupied_edits'):assert not o.get('deco',{}).get(key)
        for key in ('new_protein','new_intra','added_angles_lt85'):assert not o.get('final_contacts',{}).get(key)
    assert sum(v['output']['backend'] for v in jobs)==fz['calls']
    return jobs,attempts

def prepare():
    doc,plan=sealed()
    assert read('STATE.json')['status']=='RUNNING' and (R/'logs/denovo4.exit').read_text().strip()=='0'
    jobs,attempts=check_logs(doc,plan)
    assert not torch.cuda.is_initialized()
    source=Pockets(final=True);pockets={r['pocket']:source.get(r['pocket']) for r in plan}
    refs,detail,files=native_data(plan,pockets)
    gs=tab('geom_train_tokens');cs=tab('train_tokens')
    training=({x['inchi14'] for x in cs+gs},{x['scaffold'] for x in cs+gs})
    known={tuple(map(int,x['bag'].split())) for x in cs+gs}
    return doc,plan,jobs,attempts,pockets,refs,detail,files,training,known

def frame_info(p):
    f=p['frame']
    return dict(origin=f['origin'].double().tolist(),axes=f['axes'].double().tolist(),
                rule='world row = local row @ axes.T + origin',anchors=list(map(int,f['anchors'])))
def cases(jobs,plan,refs,pockets,detail):
    folder=R/'cases';folder.mkdir()
    items=[];seen=set()
    for row in jobs:
        h=row['pocket']
        if row['method']!='Proposer-Real' or not row['output']['strict'] or h in seen:continue
        seen.add(h)
        n=len(items);slot=row['slot']
        case=folder/f'{n+1:02}_slot_{slot:03}';case.mkdir()
        bare=getmol(row,'bare');full=getmol(row,'full')
        names=dict(bare_assembled=bare,e2e_decorated=full,reference_bare=refs[h]['bare'],reference_ligand=refs[h]['full'])
        checks={k:sdf_check(v,case/(k+'.sdf'),k) for k,v in names.items()}
        meta=dict(source=detail[h],task=slot,pocket=h,seed=row['seed'],method=row['method'],tokens=row['bag'],
            source_hashes={f:sha(R/f) for f in ['FINAL_SELECTION.json','TEST_REFERENCES.json','TASKS.jsonl','BACKEND_LOCK.json','code/smoke4.py']},
            inverse_protein_transform=frame_info(pockets[h]),atom_indices='zero based in SDF order. SDF AtomMapNum = 0.',
            heavy_bare_to_decorated=list(range(bare.GetNumAtoms())),fragment_by_bare_index=row['output']['frag'],
            added_indices=list(range(bare.GetNumAtoms(),full.GetNumAtoms())),checks=checks)
        assert full.GetNumAtoms()-bare.GetNumAtoms()==row['output']['added']
        write(case/'case.json',meta)
        items.append(dict(path=str(case.relative_to(R)),pocket=h,slot=slot,seed=row['seed'],added=row['output']['added'],
            max_error_A=max(x['max_error_A'] for x in checks.values()),meta_sha=sha(case/'case.json')))
        if len(items)==8:break
    count=len({r['pocket'] for r in jobs if r['method']=='Proposer-Real' and r['output']['strict']})
    assert len(items)==min(8,count)
    result=dict(available=count,exported=len(items),sdf_files=4*len(items),items=items,
        note='SDF round-trip error only. Sealed order, first strict Real success per pocket, capped at 8. No resampling.')
    write('CASE_INDEX.json',result)
    return result
def metrics_of(rows,attempts,heavy,known,refs,features):
    def tally(k):return sum(x['output'][k] for x in rows)
    def clusters(k):return {h:max(o[k] for o in os) for h,os in by.items()}
    by=defaultdict(list);first=defaultdict(list);accepted=defaultdict(list);last=defaultdict(list)
    why=Counter();st=Counter();flags=Counter();errors=Counter();attempts_hist=Counter()
    outpaths=Counter();retr=[];secs=[];candidates=[];gates=Counter()
    for v in rows:
        h=v['pocket'];o=v['output']
        by[h].append(o);first[h].append(tuple(v['first_bag']));last[h].append(tuple(v['bag']))
        if v['accepted']:accepted[h].append(tuple(v['bag']))
        outpaths[o['status']]+=1
        if not o['success']:flags.update(set(o['failure']))
        if not v['accepted']:
            errors.update(set(t for t,x in v['proposal_failures']))
        retr.append(v['attempts']-1)
        for x in attempts[v['slot']]:
            st[x['status']]+=1
            if x['rejection']:why[x['reason']]+=1
            secs.append(x['seconds'])
            if x['layout_total'] is not None:candidates.append(x['layout_total'])
        q=o.get('suffix') if o.get('adopt') else o.get('raw')
        if q:
            for k in ('hard_overlaps','nonbond_clashes','pocket_clashes','bad_direction','bad_length','n_targets_bad','short','long','excess','escaped'):
                if q.get(k):gates[k]+=1
    assert all(len(z)==3 for z in by.values())
    n=len(rows);p=len(by)
    totals={k:tally(k) for k in ['backend','trigger','adopt','connected','physical','bare_success','valid_bare','valid_final','success','strict','added']}
    totals['first_ok']=sum(x['first_ok'] for x in rows)
    totals['all_angles_sensitivity']=sum(x['output'].get('all_angles_sensitivity',0) for x in rows)
    summaries={};pairs={};cuts={}
    for key in ('bare_contacts','final_contacts'):
        vals=[v['output'][key] for v in rows if key in v['output']]
        summaries[key]=dict(n=len(vals),pair_or_angle_counts={k:sum(z[k] for z in vals) for k in
            ['protein','intra','new_protein','new_intra','hop2_angles','angles_lt85','cross_angles_lt85','added_angles_lt85']},
            affected_slots={k:sum(z[k]>0 for z in vals) for k in ('protein','intra','new_protein','new_intra','angles_lt85','cross_angles_lt85','added_angles_lt85')})
    m={}
    for label,key in [('bare','bare_success'),('full','success')]:
        m[label]={}
        for pop,cond in [('valid',lambda v:True),('passed',lambda v: v['output'][key])]:
            take=[(v['slot'],v['pocket']) for v in rows if label in v['files'] and cond(v)]
            m[label][pop]=molecular(take,features[label])
    p3={k:sum(clusters(k).values()) for k in ('bare_success','success','strict')}
    bags={name:describe_bags(d,refs,heavy,known)[0] for name,d in [('first',first),('last_including_rejected',last),('accepted',accepted)]}
    b=totals['backend'];t=totals['trigger']
    return dict(slots=n,pockets=p,counts=totals,rates={k:x/n for k,x in totals.items() if k!='added'},
        proposals=sum(st.values()),retries=dist(retr),retry_histogram=Counter(retr),solver=st,solver_reasons=why,
        proposal_failure_slots=errors,pass3=p3,pass3_rate={k:v/p for k,v in p3.items()},
        conditional_backend=totals['success']/b if b else None,conditional_bare=totals['bare_success']/b if b else None,
        trigger_per_backend=t/b if b else None,adopt_per_trigger=totals['adopt']/t if t else None,
        status=outpaths,failure_slots=flags,physical_tags=gates,contacts=summaries,
        fallbacks=sum(v['output'].get('deco',{}).get('fallbacks',0) for v in rows),
        elapsed=dict(proposal_s=sum(v['proposal_s'] for v in rows),solver_s=dist(secs),layout=dist(candidates),
            raw_s=tally('raw_s'),w1_s=tally('w1_s'),backend_total_s=sum(v['total_backend_s'] for v in rows),
            conditional_s=dist([v['total_backend_s'] for v in rows if v['accepted']])),
        bags=bags,molecules=m)
def group_compare(methods,hs):
    pairs={}
    for a,b in combinations(methods.keys(),2):
        def col(rows,k,p3):
            d=defaultdict(list)
            for v in rows:
                if v['pocket'] in hs:d[v['pocket']].append(v['first_ok'] if k=='first_ok' else v['output'][k])
            return {h:(max(v) if p3 else avg(v)) for h,v in d.items()}
        current={}
        for k in ('first_ok','backend','connected','physical','bare_success','success','strict'):
            for p3 in ([False,True] if k in ('success','strict','bare_success') else [False]):
                x=col(methods[a],k,p3);y=col(methods[b],k,p3)
                assert set(x)==set(y)==set(hs)
                win=sum(x[h]>y[h] for h in hs);loss=sum(x[h]<y[h] for h in hs)
                current[k+('_pass3' if p3 else '')]=dict(**paired(x,y),win=win,loss=loss,tie=len(hs)-win-loss)
        pairs[a+' minus '+b]=current
    return pairs

def analyze():
    state('4-analysis','核对逐任务分母、固定参考结构与世界坐标 SDF')
    doc,plan,jobs,attempts,pockets,refs,detail,files,training,known=prepare()
    heavy=np.load(R/'core_static.npz')['heavy']
    ref_bags={h:[tuple(t)] for h,t in read('REFERENCE_BAGS.json').items()}
    features={'bare':{},'full':{}}
    info={}
    for h in refs:
        for label in features:
            features[label][h]=describe(refs[h][label],training)
        info[h]=dict(detail[h],**{k:features[k][h][0] for k in features})
        assert info[h]['bare']['heavy']==sum(heavy[j] for j in ref_bags[h][0])
    write('REFERENCE_RESULTS.json',info)
    with (R/'MOLECULES.jsonl').open('x') as f:
        for row in jobs:
            h=row['pocket'];slot=row['slot']
            for label in row['files']:
                m=getmol(row,label)
                features[label][slot]=describe(m,training,features[label][h])
                rec=dict(pocket=h,slot=slot,method=row['method'],seed=row['seed'],kind=label,
                    passed=row['output']['bare_success' if label=='bare' else 'success'],metrics=features[label][slot][0])
                f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
    panel=cases(jobs,plan,refs,pockets,detail)
    strict=set(read('EXPOSURE_AUDIT.json')['strict_pockets'])
    methods={m:[v for v in jobs if v['method']==m] for m in doc['sampler']['groups']}
    strata={}
    for name,hs in [('all',set(refs)),('proposer_double_unseen',{r['pocket'] for r in plan if r['scaffold'] not in training[1]}),('pipeline_strict',strict)]:
        n=len(hs)
        if not n:
            strata[name]=dict(n=0,slots_per_method=0,metrics=None,reason='No pocket clean across all required historical components and dimensions')
            continue
        tab0={k:metrics_of([v for v in vs if v['pocket'] in hs],attempts,heavy,known,ref_bags,features) for k,vs in methods.items()}
        for k,o in tab0.items():
            assert o['slots']==n*3 and o['pockets']==n and sum(o['status'].values())==n*3
            assert o['counts']['strict']<=o['counts']['success']<=o['counts']['bare_success']<=o['counts']['backend']<=n*3
            assert o['molecules']['full']['passed']['n']==o['counts']['success']
        strata[name]=dict(n=n,slots_per_method=3*n,metrics=tab0,paired=group_compare(methods,hs),
            reference={k:molecular([(h,h) for h in sorted(hs)],v) for k,v in features.items()})
    assert strata['all']['n']==30 and strata['proposer_double_unseen']['n']==read('VOCAB_AUDIT.json')['CD_exposure_against_combined_train']['test_dev']['double_unseen']['pockets']
    docout=dict(groups=strata,case_index=panel,slots=len(jobs),frozen=read('FROZEN_AFTER.json'),
        interpretation='Unconditional slot rates and pocket-level Pass@3. Conditional success uses actual backend calls only. Empty subsets are NA.',
        paired='2000 equal-weight pocket replicates, percentile CI. Keep all methods and seeds in each sampled pocket.',
        metrics='All valid connected vs passing molecules separately, matched to fixed reference of same type. N and heavy composition from bare atom counts, no MW before connectivity.',
        known=dict(CD_GEOM_bags=len(known),CD_GEOM_inchi14=len(training[0]),CD_GEOM_scaffolds=len(training[1])),
        novelty=doc['sampler']['novelty'],protocol=doc['gates'],extra_coverage=read('EXPOSURE_AUDIT.json')['limitations'])
    write('DENOVO_30_RESULTS.json',docout)
    print('fixed tasks',len(jobs),'exported',panel['exported'])
    state('4-analysis','端点、配对统计、药化和案例核验完成')
if __name__=='__main__':execute('4-analysis',analyze)
