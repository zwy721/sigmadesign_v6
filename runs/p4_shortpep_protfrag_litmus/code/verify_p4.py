"""Independent postflight: check matched slots, bootstrap intervals, artifacts and publish boundary."""
from p3core import *
from replay_p4 import ARMS,PANELS
from timing import journal
import ast,math,subprocess
from xml.etree import ElementTree
from rdkit import Chem

def stage_checks(lock,cfg,a):
    fixed(U1,SHA)
    fixed(WEIGHT,lock['selected']['sha256'])
    fixed(W/'sets.json',a['set_digest']);fixed(W/'graphs.json',a['graph_digest'])
    check(a['passed'] and a['hook_denials']>0 and not a['official_access'] and a['device']=='CPU','CPU pass')
    for block in [a['intersections'],a['sm']['overlap']]:check(not any(any(q.values()) for q in block.values()),'overlap')
    sets=read(W/'sets.json');g=read(W/'graphs.json')
    tr,va=sets['train'],sets['pep_val_4_6']
    check(len(tr)==1176 and len(va)==38 and len(g)==1214 and len(sets[PANELS[0]])==21 and len(sets[PANELS[1]])==12,'split')
    for key in ['pdb','pocket','sequence']:
        check(not {g[k][key] for k in tr}.intersection(g[k][key] for k in va),'train val '+key)
    check(all(q['roundtrip']<1e-4 and 4<=q['aa']<=6 and not q['rings'] for q in g.values()),'short train cache')
    check(sum(q['origin']=='ProtFrag' for q in g.values())==a['ProtFrag']['passed']==714,'all eligible')
    p=a['ProtFrag']
    check(sum(p['chain_lengths'].values())==70498 and p['passed']+sum(p['drops'].values())==p['inspected']==731,'census')
    c=cfg['calibration'];b=c['pairs']
    ratio=c['alpha']*math.sqrt(sum(z['cov']**2 for z in b)/sum(z['native']**2 for z in b))
    ids=[k for r in b for k in r['keys']]
    check(len(b)==8 and len(ids)==len(set(ids))==32 and set(ids)<=set(tr) and abs(ratio-.25)<1e-9,'calibration')
    checkpoint=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    check(checkpoint['step']==lock['selected']['step'] and checkpoint['config']==lock['config'],'checkpoint digest')
    base=torch.load(U1,map_location='cpu',weights_only=False)['model']
    heads=[k for k in base if k.split('.')[0] in ['deco_head','bag_head','linker_head','editor_head']]
    check(len(heads)==248 and all(torch.equal(base[k],checkpoint['model'][k]) for k in heads),'frozen states')
    v=list(map(json.loads,MONITOR.read_text().splitlines()))
    check(all(x['FP32'] and all(x['sm_ratios'][k]==x['sm'][k]/v[0]['sm'][k] for k in x['sm']) for x in v),'validation')
    u=read(H/'DECISION_LOCK.json')['best']['joint']
    check(all(v[0]['sm'][k]==u[k] for k in v[0]['sm']),'exact SM val parity')
    for r in v[1:]:fixed(W/f"ema_{r['step']}.pt",r['sha256'])
    good=[r for r in v[1:] if max(r['sm_ratios'].values())<=1.05]
    check([z['step'] for z in good]==lock['eligible'] and (not good)==lock['diagnostic_only'],'selection')
    if good:check(min(good,key=lambda t:t['pep']['median'])==lock['selected'],'selected')
    events=journal(R)
    steps=[q['stage'] for q in events]
    check(steps.index('GATE_PASS')<steps.index('GPU_CHECK_ONLY')<steps.index('LOCKED')<steps.index('BLIND')
          <steps.index('EVAL_DONE')<steps.index('RELEASED'),'execution order')
    check(any(v['workers']==4 and v['persistent'] and v['pin'] for v in events if v['stage']=='PREFETCH'),'loader')
    info=read('DEVICE.json')
    check(info['fp32_check'] and not info['tf32'] and info['deterministic'],'device')
    f=LOCKS/('gpu_%s.lock'%info['physical'])
    if f.exists():check(read(f).get('pid')!=info['pid'],'release')
    return sets

def recheck(doc,sets):
    with (R/'PAIRED_CI.csv').open() as f:rows=list(csv.DictReader(f))
    expected=set(itertools.product(ARMS,[k for tag in PANELS for k in sets[tag]],PEP_SEEDS))
    pockets=sorted(r['pocket'] for r in roster()['test_dev'])
    expected.update(itertools.product(ARMS,pockets,SM_SEEDS))
    slot={(q['arm'],q['id'],q['seed']):q for q in doc['rows']}
    check(len(slot)==doc['slots']==len(doc['rows']) and set(slot)==expected,'paired slots')
    check(all(q['hit2']==(q['rmsd']<2.) and q['hit4']==(q['rmsd']<4.) and q['soft']==(q['pairs75']>0)
              for q in slot.values()),'thresholds')
    check(doc['U1_replayed']['world_sha_matches']==90 and doc['U1_replayed']['max_rmsd_delta']==0,'U1 archive')
    by={(r['panel'],r['reference'],r['metric']):r for r in rows}
    check(len(by)==len(rows),'duplicate CI')
    for (tag,ref,k),r in by.items():
        g=doc['summary'][tag]
        check(int(r['n_boot'])==2000 and int(r['seed'])==642011 and int(r['clusters'])==g[ref]['n']
              and math.isclose(g['P4_EMA'][k]-g[ref][k],float(r['estimate']),abs_tol=1.e-12)
              and float(r['low'])<=float(r['high']),'CI schema')
    for tag in PANELS+[SM]:
        ids=sets[tag] if tag!=SM else pockets
        seeds=PEP_SEEDS if tag!=SM else SM_SEEDS
        draws=np.random.default_rng(642011).integers(len(ids),size=(2000,len(ids)))
        for k in ['median','hit2','hit4','soft']+(['centroid','fold'] if tag!=SM else []):
            vals={}
            for model in ARMS:
                x='rmsd' if k=='median' else k
                m=np.array([[slot[model,v,sd][x] for sd in seeds] for v in ids])
                vals[model]=(np.median if k=='median' else np.mean)(m[draws],axis=(1,2))
            for base in ('U1','P3_EMA','SigmaDock'):
                r=by[tag,base,k]
                lo,hi=np.percentile(vals['P4_EMA']-vals[base],[2.5,97.5])
                check(max(abs(lo-float(r['low'])),abs(hi-float(r['high'])))<1e-10,'cluster interval')
        if tag!=SM:
            for q in doc['summary'][tag].values():
                check(abs(sum(q[z+'_fraction'] for z in ('translation','rotation','folding'))-1.)<1.e-8,'components')
    check(sets[PANELS[0]][:3]==[Path(q['path']).stem for q in doc['cases']],'case order')
    for q in doc['cases']:
        path=R/q['path']
        fixed(path,q['sha256'])
        ms=list(Chem.SDMolSupplier(str(path),sanitize=False,removeHs=False))
        check(len(ms)==3 and [m.GetProp('model') for m in ms]==['U1','P3_EMA','P4_EMA'] and q['max_A']<1e-4,'SDF')
        for m in ms:
            check(int(m.GetProp('seed'))==PEP_SEEDS[0],'SDF seed')
            side=read(W/'replay'/f"{m.GetProp('model')}_{path.stem}_{PEP_SEEDS[0]}.json")
            check(np.linalg.norm(m.GetConformer().GetPositions()-np.array(side['world']),axis=1).max()<1e-4,'SDF coordinates')
    return len(rows)

def main():
    check(not torch.cuda.is_initialized(),'CPU postflight')
    lock=open_blind()
    a=read('SPLIT_AUDIT.json');cfg=read('CONFIG.json')
    sets=stage_checks(lock,cfg,a)
    doc=read('EVAL_P4.json')
    count=recheck(doc,sets)
    check(ElementTree.parse(R/'CURVES_P4.svg').getroot().tag.endswith('svg'),'SVG')
    check('工程裁决' in (R/'REPORT_P4_LITMUS_ZH.md').read_text(),'report')
    err=[dict(phase=q['phase'],step=q['step'],error=q['error'],detail=q['trace'].strip().splitlines()[-1])
         for path in sorted(W.glob('failure_*.json')) for q in [read(path)]]
    write('VALIDATION.json',dict(passed=True,checkpoint_sha256=sha(WEIGHT),steps=6000,slots=doc['slots'],ci_rows=count,
        paired_intervals_rechecked=True,decision_locked=True,SM_baseline=doc['U1_replayed'],split_audited=True,
        official_access=False,TF32_training=True,FP32_validation_and_replay=True,frozen_heads_equal=248,
        optimizer_tensors=948,case_export=doc['cases'],GPU_released=True,engineering_recoveries=err))
    names=['.gitignore','REPORT_P4_LITMUS_ZH.md','SPLIT_AUDIT.json','TIMING.json','CONFIG.json','VAL_CURVES.jsonl',
           'DECISION_LOCK.json','EVAL_P4.json','PAIRED_CI.csv','VALIDATION.json','DEVICE.json','CURVES_P4.svg']
    names.extend(q['path'] for q in doc['cases'])
    names.extend(str(p.relative_to(R)) for p in (R/'code').iterdir() if p.suffix in ('.py','.sh'))
    for n in names:
        p=R/n
        check(not p.is_symlink() and p.is_file() and 0<p.stat().st_size<1000000 and p.resolve().is_relative_to(R),'file '+n)
        txt=p.read_text()
        check(txt.endswith('\n') and not txt.endswith('\n\n') and all(s==s.rstrip() for s in txt.splitlines()),'whitespace '+n)
        if p.suffix=='.py':ast.parse(txt)
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
        if p.suffix=='.json':json.dumps(read(p),allow_nan=False)
    write('ARTIFACTS.sha256',''.join(sha(R/n)+'  '+n+'\n' for n in sorted(names)))
    status('VERIFIED',artifacts=len(names),slots=doc['slots'])
if __name__=='__main__':guard(main)
