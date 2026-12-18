"""Build a fresh validation-only archive for the v5 frozen OPEN / W1 sampler."""
from linker import *
PREVIOUS=JOB.parent/"v6_2c_linker_c1"
import csv,shutil
from rdkit import Chem
MAIN='M2_OPEN_BASE'
W1='M2_OPEN_W1_SPARSE'
SIM_SEED=14317
def group(n):return '2-3' if n<=3 else '4-6' if n<=6 else '7+'

def panel(data):
    rng=np.random.default_rng(SEED+32)
    result=[];parents=set()
    for s,n in zip(('2-3','4-6','7+'),(11,11,10)):
        rows=[x for x in data.val['c'] if x[-1]==0 and group(x[2])==s]
        rng.shuffle(rows)
        for i,p,*_ in rows:
            if p not in parents:
                result.append(i);parents.add(p)
                n-=1
                if n==0:break
        assert n==0
    return result

def setup_sampler(data):
    out=Path(os.environ['OUT']);mirror=Path(os.environ['MIRROR'])
    assert out.is_relative_to(BIG) or out.is_relative_to(JOB/'tmp')
    (out/'inputs').mkdir(parents=True,exist_ok=True)
    (out/'checks').mkdir(exist_ok=True)
    for p in ('CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','checks/calibration.json'):
        shutil.copyfile(mirror/p,out/p)
    m=read(mirror/'PROTOCOL.json')
    cfg={k:m[k] for k in ('scale','calibration','caps','force','precision')}
    cfg.update(arms=[MAIN,W1],grids={MAIN:m['grids']['M2_MAIN'],W1:m['grids']['M2_W1']},
        repulsion=[W1],sources={W1:MAIN},seeds=[SIM_SEED],archive={},training=False)
    assert cfg['grids'][MAIN]['start']==0 and cfg['grids'][W1]['start']==8
    assert all(v['terminal']==17 for v in cfg['grids'].values())
    save(out/'PROTOCOL.json',cfg)
    rows=[]
    for i in panel(data):
        r=data.record('c','val',i)
        assert r['seen_murcko']==0
        pk=data.pocket(r['pocket_sha256'])
        fp=out/'inputs'/f'{i}.pt'
        torch.save(dict(keys=r['keys'],graph=pk['graph'],element=pk['element']),fp)
        rows.append(dict(id=i,complex=i,parent=r['parent'],mono=int(any(len(data.bank.body(k)['q'])==1 for k in r['keys'])),
                         panel='cd_val_unseen',stratum=group(r['n']),input_sha=sha(fp)))
    with (out/'INPUT_MANIFEST.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import probe as z
    assert Path(z.__file__).parent==Path(os.environ['FINAL'])/'code'
    z.c.archive=out;z.c.refs=data.bank.refs
    z.c.layouts=z.c.m2=data.layouts
    z.c.sample.cache_clear()
    z.activate(MAIN)
    assert len(z.rows)==32 and set(z.rows)==set(panel(data))
    for i in z.rows:assert z.sample(i).n>=2
    return z

def topology(s,sel,r):
    # Compare sanitized, non-stereo constitutional graphs, allowing equivalent
    # atom/fragment permutations. Only used after the sampler selected its tree.
    import assess
    key=lambda m:Chem.MolToSmiles(m,canonical=True,isomericSmiles=False)
    def smi(edges):
        m=assess.compose(s,edges,s.l.q)
        if Chem.SanitizeMol(m,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:return None
        return key(m)
    pairs={tuple(v):j for j,v in enumerate(s.atoms.tolist())}
    offsets=np.cumsum([0]+[len(b['q']) for b in s.l.bodies])
    ref={pairs[tuple(sorted((a+offsets[f],b+offsets[g])))]:0 for f,a,g,b,*_ in r['edges']}
    target=smi(ref)
    assert target is not None
    pred=smi(sel)
    return int(target==pred),target,pred

def simulate(data,z,enc,models,progress):
    import rescore
    z.c.dev=next(enc.parameters()).device
    z.c.enc=enc
    z.c.d=enc.native
    z.c.d.diffuser._so3_diffuser.set_device(z.c.dev)
    priors={(i,SIM_SEED):z.start(i,SIM_SEED) for i in panel(data)}
    def prior(i,seed,write):
        assert not write
        return tuple(v.clone() for v in priors[i,seed])
    z.prior=prior
    expected={r['id']:r['prior'] for r in read(PREVIOUS/'RESULTS_C1.json')['sampling']['C1']['rows']}
    assert {i:z.hash_t(*v) for (i,_),v in priors.items()}==expected
    def heads(s,o,h):
        b,seq=outputs(z.c.dec,[o],[h],[NS(l=s.l)],True)[0]
        if direction_net is not None:
            _,seq=outputs(direction_net,[o],[h],[NS(l=s.l)],True)[0]
        logits=finite(torch.cat((b[:,1]-b[:,0]+bias,*seq)),'sampler scores').cpu().numpy()
        return logits[:len(b)],np.split(logits[len(b):],s.off[1:-1])
    z.basepath.move.heads=heads
    result={}
    for name,(net,bias,direction_net) in models.items():
        z.c.dec=net.eval().requires_grad_(False)
        jobs=list(priors);triggers=[];rows=[]
        for arm in (MAIN,W1):
            todo=jobs if arm==MAIN else triggers
            for j in range(0,len(todo),4):
                progress('3D',model=name,arm=arm,finished=j,total=len(todo))
                batch=todo[j:j+4]
                for (i,seed),item in zip(batch,z.simulate(batch,arm,False),strict=True):
                    row=item['row']
                    if arm==MAIN:
                        assert row['init']==z.hash_t(*priors[i,seed])
                    else:
                        origin=z.readj(z.loc(MAIN,i,seed))['row']
                        assert origin['init']==z.hash_t(*priors[i,seed])
                        assert origin['eligible'] and not origin['success']
                        assert row['init']==origin['terminal']==item['steps'][0]['pre']
                    z.dump(z.loc(arm,i,seed),item)
                    if arm==MAIN and row.get('eligible') and not row['success']:triggers.append((i,seed))
        for i,seed in jobs:
            raw=z.readj(z.loc(MAIN,i,seed))['row']
            tail=z.readj(z.loc(W1,i,seed))['row'] if (i,seed) in triggers else None
            row=tail if rescore.choose(raw,tail) else raw
            s=z.sample(i)
            top,target,pred=topology(s,z.assess.signature(json.loads(row.get('output','{}'))),data.record('c','val',i))
            rows.append(dict(id=i,seed=seed,prior=raw['init'],n=s.n,stratum=group(s.n),status=row['status'],
                        connected=int(row.get('connected',0)),physical=int(row['physical']),success=int(row['success']),
                        topology=top,ref_smiles=target,output_smiles=pred,steps=raw['steps'],W1_steps=tail['steps'] if tail else 0,
                        adopted=int(row is tail)))
        assert len(rows)==32
        result[name]=dict(rows=rows,rates={k:sum(r[k] for r in rows)/32 for k in ('connected','physical','success','topology')})
        (z.O/'samples').rename(z.O/('samples_'+name))
        result[name]=audit_group(z.O/('samples_'+name),result[name])
        result[name].update(bias=bias,direction='C0' if direction_net is not None else 'native')
        save(BIG/(name+'.json'),result[name])
    return result
SCORES=('connected','physical','success','topology')
GUARDS=('collision_ok','ok_overlap','ok_target','ok_direction','absolute','ok_nonbond','ok_protein','region_ok')
FLAGS=tuple('failed_'+k for k in GUARDS)
def audit_group(base,arm):
    import rescore
    old=read(PREVIOUS/'RESULTS_C1.json')['sampling']['C1']['rows']
    rows=arm['rows']
    assert len(rows)==len(old)==32
    for r,original in zip(rows,old,strict=True):
        assert all(r[k]==original[k] for k in ('id','seed','n','stratum','prior','ref_smiles'))
        assert r['seed']==SIM_SEED and r['topology']==int(r['ref_smiles']==r['output_smiles'])
        file=f"{r['id']}_{SIM_SEED}.json"
        a=read(base/MAIN/file)
        raw=a['row']
        assert raw['init']==r['prior'] and raw['complete'] and r['steps']==17
        assert [s['k'] for s in a['steps']]==list(range(17)) and all(s['alpha']==0 for s in a['steps'])
        tail=None
        if raw['eligible'] and not raw['success']:
            b=read(base/W1/file)
            tail=b['row']
            assert tail['init']==raw['terminal']==b['steps'][0]['pre'] and r['W1_steps']==9
            assert [s['k'] for s in b['steps']]==list(range(8,17)) and any(s['alpha']>0 for s in b['steps'])
        else:assert r['W1_steps']==0
        assert r['adopted']==rescore.choose(raw,tail)
        sel=tail if r['adopted'] else raw
        assert all(r[k]==sel[k] for k in SCORES[:-1])
        r.update({'failed_'+k:int(not sel[k]) for k in GUARDS})
        r.update(parent=raw['parent'],main_success=raw['success'],main_connected=raw['connected'],
                 success_topology=r['success']*r['topology'],hard_overlaps=sel['hard_overlaps'],
                 terminal=sel['terminal'],output_hash=sel['output_hash'],W1=int(tail is not None),
                 main_components=[d['components'] for d in a['decisions'].values()])
    assert len({r['parent'] for r in rows})==32
    counts={k:sum(r[k] for r in rows) for k in SCORES+FLAGS+('W1','adopted','main_success','main_connected','success_topology')}
    assert all(arm['rates'][k]==counts[k]/32 for k in SCORES)
    arm.update(counts=counts,rates={k:v/32 for k,v in counts.items()})
    return arm

def delta(a,b):
    return {k:dict(gain=a['counts'][k]-b['counts'][k],
                   gained_ids=[x['id'] for x,y in zip(a['rows'],b['rows']) if x[k]>y[k]],
                   lost_ids=[x['id'] for x,y in zip(a['rows'],b['rows']) if x[k]<y[k]])
            for k in SCORES+FLAGS}

def compare_arms(arms):
    return {name+' minus '+ref:delta(a,arms[ref]) for name,a in arms.items()
            for ref in ['C0','C1_raw','C1_bias_1.75'] if name!=ref}
