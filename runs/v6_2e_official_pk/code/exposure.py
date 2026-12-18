"""Audit training populations and reconstruct training index draws, CPU-only."""
import hashlib, json, gzip
from collections import defaultdict,Counter
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds import MurckoScaffold as MS
from sigmadesign6.common import path,read,rows,table,write,sha,D,T,F,L,DATA
import reader
rdBase.DisableLog('rdApp.warning')
R,OFF,BIG,PRE,LINK,DECO=map(path,('R','OFF','BIG','PRE','LINK','DECO'))
BANK=BIG.parent/'v6_2b_geom_cache'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def fp(s):
    m=Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(m)
    return (Chem.MolToSmiles(m,isomericSmiles=False),inchi.MolToInchiKey(m)[:14],
            MS.MurckoScaffoldSmiles(mol=m,includeChirality=False))

def verified_pool(name,expected,h):
    assert sha(BANK/(name+'.sqlite'))==h
    db=reader.connect(BANK,name)
    idx=reader.sample_index(db,'train')
    assert len(idx)==expected
    info={}
    for i,p,n,w,_ in idx:
        r=reader.get_example(db,'train',i)
        assert r['id']==i and r['parent']==p and r['split']=='train'
        info[i]=(p,r['inchi14'],r['murcko'])
    db.close()
    print(name,len(idx),'unique parents',len(set(p for p,_,_ in info.values())))
    return idx,info

def replay(cd,ge):
    # Recreate the seed+stage streams. Only indices and dropout counts are needed.
    a=defaultdict(set)
    w=np.array([x[3] for x in ge]);cdf=np.cumsum(w)/w.sum()
    for stage,run,last in [(1,'v6_2c_linker_c1',21000),(2,'v6_2d_linker_c1b',16000)]:
        rng=np.random.default_rng(20261217+stage)
        k=0 if stage==1 else 7
        cumulative=0
        with (BIG.parent/run/'training.jsonl').open() as f:
            for step in range(1,last+1):
                trace=json.loads(next(f))
                indices=rng.integers(len(cd),size=k)
                drops=rng.random(k)<.05
                cumulative+=int(drops.sum())
                assert (trace['stage'],trace['step'],trace['cd_drops'])==(stage,step,cumulative),(stage,step)
                a['cd'].update(cd[j][0] for j in indices)
                a['geom'].update(ge[j][0] for j in np.searchsorted(cdf,rng.random(8-k)))
                rng.random(8);rng.random(8)
    with (DECO/'train_A.jsonl').open() as f:
        for j,line in enumerate(f,1):
            row=json.loads(line)
            assert j==row['step']
            a['armA'].update(row['ids'])
    assert j==20000
    return a

def run():
    assert sha(OFF/'test_manifest.csv')==read(OFF/'TEST_LOCK.json')['files']['test_manifest.csv']
    items=rows(OFF/'test_manifest.csv')
    panel=read(PRE/'tmp/sampler_inputs.json')
    ids=[int(i) for i in panel]
    old=read(OFF/'tmp/black.json')
    parents={int(r['graph']):r['canonical'] for r in rows(T/'parents.csv') if r['split']=='train'}
    assert len(parents)==7600
    fps={g:fp(s) for g,s in parents.items()}
    assert not set(read(T/'SPLIT_AUDIT.json')['excluded_test_graphs']).intersection(parents)
    aliases=set()
    with gzip.open(L/'library/parents.jsonl.gz') as f:
        for x in map(json.loads,f):
            if x['graph_id'] in parents:
                assert x['canonical']==parents[x['graph_id']]
                aliases.update([x['canonical'],*x['source_aliases']])
    cfg=read(LINK/'CONFIG.json')
    assert cfg['initial_step']==21000 and cfg['seed']==20261217
    h=cfg['inputs']
    c,cc=verified_pool('cd_linker_bare',77279,h[str(BANK/'cd_linker_bare.sqlite')])
    g,gg=verified_pool('geom_linker',137260,h[str(BANK/'geom_linker.sqlite')])
    _,aa=verified_pool('cd_deco_clean',84662,read(DECO/'CONFIG.json')['inputs'][str(BANK/'cd_deco_clean.sqlite')])
    assert all((ik,sc)==fps[p][1:] for d in [cc,aa] for p,ik,sc in d.values())
    visited=replay(c,g)
    totals={}; lookup={}; cdsets={}
    for group,pool in [('cd',cc),('geom',gg),('armA',aa)]:
        seen=visited[group]
        assert seen<=pool.keys()
        def counts(ii):
            return dict(rows=len(ii),parents=len({pool[j][0] for j in ii}),scaffolds=len({pool[j][2] for j in ii}))
        totals[group]=dict(pool=counts(pool),sampled_unique=counts(seen))
        if group!='geom':
            cdsets[group]=({p for p,_,_ in pool.values()},{pool[j][0] for j in seen})
        hits=defaultdict(set);sampled=defaultdict(set)
        for j,(p,_,sc) in pool.items():
            hits[sc].add(p)
            if j in seen:sampled[sc].add(p)
        lookup[group]=(hits,sampled,{ik for p,ik,sc in pool.values()})
    print(totals)
    audit=[]
    for i in ids:
        v=items[i]
        canonical=v['canonical']
        sm,ik,sc=fp(canonical)
        sh=digest(sc or '<acyclic>')[:24]
        assert v['scaffold']==sh
        assert (canonical in old['smiles'])==bool(int(v['connector_seen']))
        assert (sh in old['scaffolds'])==bool(int(v['scaffold_hit']))
        a=dict(id=i,parent=int(v['parent']),panel=panel[str(i)]['panel'],N=int(v['N']),scaffold_sha256=digest(sc),
               c0_parent=int(v['connector_seen']),c0_scaffold=int(v['scaffold_hit']))
        a['c0_strict']=int(not (a['c0_parent'] or a['c0_scaffold']))
        if a['panel']=='subset':
            assert int(v['C0_SEEN'])==a['c0_parent'] and int(v['OFFICIAL_C0_UNSEEN_STRICT'])==a['c0_strict']
        for label,(hits,sampled,keys) in lookup.items():
            a[label+'_parent_inchi14']=int(ik in keys)
            a[label+'_scaffold_parents']=len(hits[sc])
            a[label+'_sampled_scaffold_parents']=len(sampled[sc])
        a['cd_exact_parent']=int(canonical in parents.values())
        a['cd_nonstereo_parent']=int(any(f[0]==sm for f in fps.values()))
        from sigmadesign.joint.release_graphs import _read_source
        _,mol=_read_source(DATA/v['ligand'])
        a['cd_alias_parent']=int(bool(aliases.intersection((canonical,Chem.MolToSmiles(mol)))))
        for label,(allowed,seen) in cdsets.items():
            for kind,field,target in [('nonstereo',0,sm),('inchi14',1,ik)]:
                matches={g for g in allowed if fps[g][field]==target}
                a[label+'_'+kind+'_train']=len(matches)
                a[label+'_'+kind+'_drawn']=len(matches&seen)
        a['c1b_strict']=int(not any(a[p+s] for p in ('cd','geom') for s in ('_scaffold_parents','_parent_inchi14')))
        a['armA_strict']=int(not (a['armA_scaffold_parents'] or a['armA_parent_inchi14']))
        a['both_strict']=a['c0_strict']*a['c1b_strict']
        a['all_strict']=a['both_strict']*a['armA_strict']
        audit.append(a)
    keys=['c0_parent','c0_scaffold','c0_strict','cd_exact_parent','cd_alias_parent','cd_nonstereo_parent','c1b_strict','armA_strict','both_strict','all_strict']
    keys.extend(k for k in audit[0] if k.endswith(('_parent_inchi14','_scaffold_parents','_train','_drawn')))
    summary={panel:{k:[a['id'] for a in audit if a[k] and a['panel']==panel] for k in keys} for panel in ('unlocked','subset')}
    table(R/'EXPOSURE_49.csv',audit)
    doc=dict(official_manifest=sha(OFF/'test_manifest.csv'),sources={p.name:sha(p) for p in [BANK/'cd_linker_bare.sqlite',BANK/'geom_linker.sqlite',BANK/'cd_deco_clean.sqlite']},
         cases=49,unique_parents=len(set(a['parent'] for a in audit)),pool=totals,
         criterion='C0 archived original/template/edge exposure. C1b full CD+GEOM train and Arm A full CD train; Murcko excludes stereochemistry. Also reconstruct draws to selected steps 21000/16000 and Arm A 20000.',
         ids=summary)
    write(R/'EXPOSURE.json',doc)
    print(summary)
    assert len(summary['subset']['c0_strict'])==9
    assert not any(d['cd_exact_parent'] or d['cd_alias_parent'] or d['geom_parent_inchi14'] for d in summary.values())
if __name__=='__main__':run()
