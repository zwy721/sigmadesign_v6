"""Verify independent journals, score exact pairs, publish small ledgers only."""
from safety import *
from metrics import *
from history import verify_base,orig5
from collections import Counter
from rdkit import Chem,RDLogger
RDLogger.DisableLog("rdApp.*")

def historical():
    d=verify_base()
    print(d,flush=True)
    return d

if __name__=='__main__' and sys.argv[1:]==['check-base']:
    historical()
    raise SystemExit

def build(k,gate,old,tests,checks):
    seal=TMP/'sealed'/(k+'.json')
    frozen=read(seal)
    lock=sha(seal)
    records={}
    scores={}
    for a in ('base','repel','orig'):
        for s in range(20 if a=='orig' else 40):
            d=pred(k,s,a)
            doc=read(d/'pred.json')
            fixed(d/'pred.sdf',doc['sha'])
            if a!='orig':
                b=TMP/'blind'/a/k/str(s)
                r=records[a,s]=read(b/'blind.json')
                check(r['raw']['sha']==doc['sha'] and r['min_key']==r['orig_key'] and r['min_key'],'SDF lock')
                fixed(b/'min.sdf',r['min']['sha'])
                for source in (d/'pred.sdf',b/'min.sdf'):
                    mol=Chem.MolFromMolBlock(source.read_text(),sanitize=False,removeHs=False)
                    check(Chem.MolToInchiKey(mol)==r['orig_key'],'serialized key')
                checks['serialized_key_parity']+=1
                fixed(b/'perm.json',r['perm_sha'])
                perm=read(b/'perm.json')
                check(sorted(perm['perm'])==list(range(len(perm['tags']))) and perm['max_error']==r['error']<.001,'permutation')
                fixed(b/'pred.pdbqt',perm['pdbqt'])
                checks['permutations']+=1
                checks['max_perm_error_A']=max(checks['max_perm_error_A'],r['error'])
                if a=='base' and s<20:
                    expected=read(M28/'.work/G2/40/M2.5_M2.6_Unified'/k/str(s)/'pred.json')
                    check(doc['prior_sha']==expected['prior_sha'],'m28 prior replay')
                    checks['replayed_priors']+=1
                if a=='repel':
                    expected=read(pred(k,s,'base')/'pred.json')['prior_sha']
                    check(doc['prior_sha']==expected,'prior')
                    checks['paired_priors']+=1
                    stats=doc['stats']
                    check(stats['active_steps']==25 and stats['delta_T_A']<=.12 and stats['delta_COM_A']<=.12
                          and stats['omega_rad']<=.06 and stats['intra_residual']<1e-4,'force bounds')
                    for name,v in stats.items():checks[name]=max(checks[name],v)
            for mode in (['raw'] if a=='orig' else ['raw','min']):
                u=read(TMP/'eval'/k/a/str(s)/mode/'final.json')
                scores[a,s,mode]=u
                check(u['seal']==lock and u['sha']==(doc['sha'] if mode=='raw' else r['min']['sha']),'seal or output')
                t=u['checks']
                check(len(t)==27 and list(t)==tests and u['valid_27']==all(v is True for v in t.values()) and
                    u['hit']==(u['rmsd']<2.) and u['joint']==u['valid_27']*u['hit'],'redock validation')
                checks['redock_candidates']+=1
                checks['missing_checks']+=sum(x is None for x in t.values())
                if a=='orig':continue
                z=r[mode]
                ok=z['flags']
                check(len(ok)==7 and sum(ok[:5])/5==z['p5'] and sum(ok)/7==z['p7'],'PB7')
                E,p=z['energy'],z['p7']
                check(z['score']==(-E*p**4 if E<0 else -E-1000*(1-p**4)) and z['old7']==-E*p**4 and
                      z['old5']==-E*z['p5']**4,'blind formula')
                for j,name in enumerate(['bond_lengths','bond_angles','internal_steric_clash','minimum_distance_to_protein',
                                          'minimum_distance_to_organic_cofactors','minimum_distance_to_inorganic_cofactors'],1):
                    if bool(t[name])!=bool(ok[j]):checks['blind_redock_diff_'+name]+=1
    check(digest(list(records.values()))==frozen['inputs'],'pool lock')
    nf=gate['receptors'][k]['fragments']
    band='1-3' if nf<=3 else '4-6' if nf<=6 else '7+'
    check(band==old[k]['bin'],'stratum')
    rows=[]
    for mode in ['raw','min']:
        selection=frozen['choices'][mode]
        for name in (['Orig5'] if mode=='raw' else [])+METHODS:
            n=40 if name in ['Base_N40','Arm3','Arm3_pure'] else 20
            is_guard=name in ('Arm2','Arm3')
            orig=name=='Orig5'
            source='orig' if orig else 'repel' if name.startswith(('Arm2','Arm3')) else 'base'
            fallback=False
            rule='old5' if name=='Arm0' else 'old7' if name=='PB7_only' else 'score'
            peaks=[max(records[a,s][mode]['p7'] for s in range(n)) for a in ['base','repel']]
            if is_guard:
                fallback=peaks[1]<peaks[0]
                guard=selection['guard'+str(n)]
                check((guard['max_base'],guard['max_repel'],guard['fallback'])==(*peaks,fallback),'guard')
            a='base' if fallback else source
            if orig:
                s=int(old[k]['orig_seed'])
                q={}
            else:
                q=selection['picks'][name]
                best=max([records[a,j][mode] for j in range(n)],key=lambda z:z[rule])
                check(best==q and q['source']==a,'blind pick')
                s=q['seed']
            r=scores[a,s,mode]
            if orig:check(r['joint']==int(old[k]['orig_joint']),'Orig 5 A parity '+k)
            pool=[scores[a,j,mode] for j in range(n)]
            upper=min(pool,key=lambda z:(-z['joint'],z['rmsd'],z['seed']))
            nearest=min(pool,key=lambda z:z['rmsd'])
            t=r['checks']
            fails=[c for c,v in t.items() if v is not True]
            entry=dict(mode=mode,method=name,id=k,bin=band,fragments=nf,n=n,source=a,seed=s,fallback=int(fallback),
                max_p7_base=peaks[0] if not orig else None,max_p7_repel=peaks[1] if not orig else None,
                p5=q.get('p5'),p7=q.get('p7'),vinardo=q.get('energy'),rank=q.get(rule),
                nonnegative_energy=int(q.get('energy',-1.)>=0),rmsd_A=r['rmsd'],hit=r['hit'],valid_27=r['valid_27'],joint=r['joint'],
                oracle_joint=upper['joint'],oracle_seed=upper['seed'],oracle_selected_rmsd_A=upper['rmsd'],
                oracle_hit=nearest['hit'],oracle_rmsd_A=nearest['rmsd'],oracle_valid=max(v['valid_27'] for v in pool),
                pool_oracle_joint=max(scores[source,j,mode]['joint'] for j in range(n)),fail_cofactor=int(any('cofactor' in key for key in fails)),
                fail_protein=int('minimum_distance_to_protein' in fails),fail_intra=int('internal_steric_clash' in fails),
                fail_stereo=int('tetrahedral_chirality' in fails),failed_checks='|'.join(fails),
                missing='|'.join(c for c in t if t[c] is None),sha256=r['sha'],prior_sha=read(pred(k,s,a)/'pred.json')['prior_sha'],
                blind_seal_sha256=lock,**{key:None if v is None else int(v) for key,v in t.items()})
            for i,key in enumerate(['stereo_tetrahedral','bond_lengths','bond_angles','internal_steric_clash',
                'minimum_distance_to_protein','min_dist_organic_cofactor_ok','min_dist_inorganic_cofactor_ok']):
                entry['blind_'+key]=q['flags'][i] if q else None
            check(entry['joint']<=entry['oracle_joint'],'oracle')
            rows.append(entry)
    return rows

def finish():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and boundary_tests()==6,'boundary')
    gate=read(TMP/'gpu_gate.json')
    fixed(TMP/'gpu_gate.json',read(TMP/'gpu_done.json')['gate'])
    check(gate['inference_gate'] and gate['canaries']==6 and gate['initial']['checked']==1200,'gate')
    fixed(START,W_SHA)
    for name,h in PLAN['binaries'].items():fixed(BIN/name,h)
    gate['baseline_replay']=historical()
    gate['blind_ranking_inputs']=['topology without conformers','predicted SDF','receptor PDB and PDBQT']
    gate['ref_sdf_access']=['isolated post-generation initial displacement audit','post-seal redock evaluation']
    gate['base_batch_sizes_seed0']=[5,5,5,5,6,4]
    gate['arm3_protection']='same strict max-p7 comparison as Arm2, with Base_N40 as fallback'
    gate['metadata_preview']='During setup the first record of the mixed m28 A_assets checksum index was displayed. No off-panel structure was opened. Per-ID metadata used instead.'
    old=orig5()
    sealed=read(TMP/'blind_done.json')
    tests=read(TMP/'eval/done.json')['checks']
    checks=Counter()
    data=[]
    for k in IDS:
        fixed(TMP/'sealed'/(k+'.json'),sealed[k])
        fixed(protein(k),gate['receptors'][k]['protein_sha256'])
        info=read(TMP/'rec'/k/'rec.json')
        gate['receptors'][k].update(info)
        data.extend(build(k,gate,old,tests,checks))
    check(len(data)==510 and len(sealed)==30 and checks['redock_candidates']==5400 and checks['paired_priors']==1200
          and checks['permutations']==2400,'coverage')
    table,ci=aggregate(data)
    for name in ['Arm0','Orig5']:
        q,=[q for q in table if q['mode']=='raw' and q['method']==name and q['bin']=='all']
        check(q['joint']==19,'control joint')
    with (M29/'PB30_B1.csv').open() as f:b1={r['pocket']:r for r in csv.DictReader(f) if r['model']=='B1'}
    for x in data:
        if x['mode']=='raw' and x['method']=='Arm0':
            prev=b1[x['id']]
            check(x['seed']==int(prev['seed']) and x['joint']==int(prev['joint']) and x['oracle_joint']==int(prev['oracle'])
                  and abs(x['rmsd_A']-float(prev['rmsd']))<1.e-5,'selected replay '+x['id'])
    gate.update(passed=True,redock_B1_joint=19,orig_5A_joint=19,
        vina_local=dict(requested='--minimize',supported=False,actual='--local_only --autobox --out min.pdbqt',
            cpu=1,seed=1,rescore='--score_only --autobox',scoring='vinardo'))
    write('GATE0.json',gate)
    for name,rows in [('SUMMARY',table),('PAIRED_CI',ci),('PER_COMPLEX',data)]:write(name+'_M33B.csv',csv_text(rows))
    result=dict(passed=True,canaries=6,training_steps=0,reselection=False,fp32=True,model_sha256=W_SHA,
        gate_sha256=sha(R/'GATE0.json'),prior_replay=600,base_n20_joint=19,orig5_joint=19,initial_rmsd=gate['initial'],
        unrelaxed=2400,relaxed=2400,orig5_candidates=600,unique_complexes=30,per_complex_rows=len(data),
        summary_rows=len(table),ci_rows=len(ci),checks=tests,blind_seals=sealed,bootstrap=dict(repeats=N,seed=SEED,n=30),
        **dict(checks))
    write('FINAL_CHECKS.json',result)
    from report import render
    write('REPORT_M33B_DOCKING_ABLATION_ZH.md',render(data,table,ci,gate,result))
    public=['.gitignore','GATE0.json','FINAL_CHECKS.json','REPORT_M33B_DOCKING_ABLATION_ZH.md',
            'SUMMARY_M33B.csv','PAIRED_CI_M33B.csv','PER_COMPLEX_M33B.csv']
    for p in sorted((R/'code').iterdir()):
        if p.name=='__pycache__':continue
        check(p.suffix in ('.sh','.py') and not p.is_symlink(),'public code')
        public.append(str(p.relative_to(R)))
    write('ARTIFACTS.sha256',''.join(f'{sha(R/p)}  {p}\n' for p in public))
    print('M33B verified',checks)
def check_completed():
    gate=read(TMP/'gpu_gate.json')
    checks=Counter()
    old=orig5()
    n=0
    for k in IDS:
        files=list((TMP/'eval'/k).glob('*/*/*/final.json'))
        if len(files)!=180:continue
        data=build(k,gate,old,list(read(files[0])['checks']),checks)
        check(len(data)==17,'rows')
        if k in ('7KQU_YOF','8HO0_3ZI','8AUH_L9I','7EPV_FDA','8DP2_UMA'):
            for mode in ['raw','min']:
                print(k,mode,[(x['method'],x['seed'],round(x['rmsd_A'],2),x['joint']) for x in data if x['mode']==mode])
        n+=1
    print('Verified completed complexes',n,dict(checks))
if __name__=='__main__':
    if sys.argv[1:]==['check-completed']:check_completed()
    else:finish()
