"""Compute paired slot outcomes. Failed slots remain in the denominators."""
from safety import R,TMP,CACHE71,roster,check,read,write,sha,fixed
from score import rows,pockets,historical,molecule,ENERGY,pinned
from collections import defaultdict,Counter
from itertools import combinations
import csv,io,json,hashlib,math
import numpy as np
import torch
from rdkit import Chem,DataStructs
from rdkit.Chem import inchi,rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from force6 import soft,radii,elements
PROP=['QED','SA','novel','novel_scaffold']
GEOM=['soft75','pairs75','E75','E85','E90','min_protein_A']
V7='v7-1b_Combined'
U='B_U1_A3_D2'
C='C_U1_A3_D2'

def avg(values):
    xs=[float(x) for x in values if x is not None]
    return float(np.mean(xs)) if xs else None

def export(rows,name):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    write(name,stream.getvalue())

def diversity(fps):
    if len(fps)<2:return None
    return avg(1.-v for i,x in enumerate(fps) for v in DataStructs.BulkTanimotoSimilarity(x,fps[:i]))

def compare(groups):
    roster=sorted({x['pocket'] for x in next(iter(groups.values())).values()})
    check(len(roster)==30,'bootstrap pockets')
    draws=np.random.default_rng(642011).integers(0,30,(2000,30))
    data=[]
    def delta(ref,alt,subset,field,pairs,median=False):
        pairs=[(h,u,v) for h,u,v in pairs if u is not None and v is not None]
        out=dict(reference=ref,comparison=alt,subset=subset,metric=field,n=len(pairs),
                 clusters=len({h for h,u,v in pairs}),reference_value=None,comparison_value=None,
                 delta=None,lo95=None,hi95=None,nonempty_draws=0)
        if pairs:
            ii=np.array([roster.index(h) for h,u,v in pairs])
            x=np.array([u for h,u,v in pairs],float)
            y=np.array([v for h,u,v in pairs],float)
            if median:
                # Difference of the two medians, retaining all three slots within a pocket.
                check(np.all(np.bincount(ii,minlength=30)==3),'median panel')
                order=np.argsort(ii).reshape(30,3)[draws].reshape(len(draws),90)
                sample=np.median(y[order],axis=1)-np.median(x[order],axis=1)
                stat=np.median
            else:
                n=np.bincount(ii,minlength=30)[draws].sum(1)
                total=np.bincount(ii,weights=y-x,minlength=30)[draws].sum(1)
                sample=total[n>0]/n[n>0]
                stat=np.mean
            out.update(reference_value=float(stat(x)),comparison_value=float(stat(y)),
                       delta=float(stat(y)-stat(x)),nonempty_draws=len(sample))
            if len(sample):out.update(zip(['lo95','hi95'],map(float,np.quantile(sample,[.025,.975]))))
        data.append(out)
    for a,b in combinations(groups,2):
        if a.startswith('A_')!=b.startswith('A_'):continue
        left,right=groups[a],groups[b]
        check(set(left)==set(right),'slot identity')
        paired=[(r,right[i]) for i,r in left.items()]
        check(all((x['pocket'],x['seed'])==(y['pocket'],y['seed']) for x,y in paired),'unpaired seeds')
        if a.startswith('A_'):
            for k in ['RMSD','hit',*GEOM,'Score']:
                delta(a,b,'all90',k,[(x['pocket'],x[k],y[k]) for x,y in paired])
            delta(a,b,'all90','median_RMSD',[(x['pocket'],x['RMSD'],y['RMSD']) for x,y in paired],True)
        else:
            for k in ['success','strict','added']:
                delta(a,b,'all90',k,[(x['pocket'],x[k],y[k]) for x,y in paired])
            delta(a,b,'30_pockets','pass3',[(h,*[int(any(x['success'] for x in g.values() if x['pocket']==h))
                                                    for g in (left,right)]) for h in roster])
            for k in GEOM+ENERGY+PROP:
                delta(a,b,'common_pass',k,[(x['pocket'],x.get(k),y.get(k)) for x,y in paired
                                             if x['success'] and y['success']])
    return data

def summarize(g,mode1):
    allrows=list(g.values())
    ok=allrows if mode1 else [x for x in allrows if x['success']]
    check(len(g)==90 and set(Counter(x['pocket'] for x in allrows).values())=={3},'denominator')
    out=dict(n=90,pockets=30,available={})
    fields=GEOM+(['Score','hit','RMSD'] if mode1 else ENERGY+PROP)
    for k in fields:
        out[k]=avg(x.get(k) for x in ok)
        out['available'][k]=sum(x.get(k)!=None for x in ok)
    if mode1:
        out.update(hits=sum(x['hit'] for x in ok),median_RMSD=float(np.median([x['RMSD'] for x in ok])),
                   soft_count=sum(x['soft75'] for x in ok))
    else:
        pockets=sorted({x['pocket'] for x in allrows})
        at3=len({x['pocket'] for x in ok})
        distinct={x['ik'] for x in ok if x['ik']}
        failures=Counter(x.get('failure','historical_failure') for x in allrows if not x['success'])
        out.update(success=len(ok),strict=sum(x['strict'] for x in ok),pass_rate=len(ok)/90.,
                   strict_rate=sum(x['strict'] for x in ok)/90.,pockets_passed=at3,pass3=at3/30.,
                   attempted_edits=sum(x.get('tried',0) for x in allrows),accepted_edits=sum(x['edited'] for x in allrows),
                   added=avg(x['added'] for x in allrows),soft_count=sum(x['soft75'] for x in ok),
                   unique=len(distinct),uniqueness=len(distinct)/len(ok) if ok else None,
                   diversity=diversity([x['fp'] for x in ok]),
                   within_pocket_diversity=avg(diversity([x['fp'] for x in ok if x['pocket']==h]) for h in pockets),
                   failures=dict(failures))
    return out

def build():
    pinned()
    scores=read('SCORING.json')
    fixed(R/'GENERATION_LOCK.json',scores['decision_sha'])
    boxes,proteins=pockets()
    bases,archive=historical(boxes)
    train=roster()['train']
    known={x['inchi14'] for x in train}
    skeletons={x['scaffold'] for x in train}
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    names=['A_SigmaDock','A_Frozen','A_U1','v6-6a_A3_D0','v7-2_Active',V7]
    names+=[f'{p}_{v}_{k}_{d}' for p,v in [('B','Frozen'),('B','U1'),('C','U1')]
                for k in ('NN','A3') for d in ('D0','D2')]
    groups={n:{} for n in names}
    def place(name,r,ref,root=TMP,mode1=False):
        h=r['pocket']
        if ref:
            pk=proteins[h]
            m=molecule(ref,root)
            token=scores['ref'][ref['sha256']+'_'+h]
            meta=scores['items'][token]
            check(meta['pocket']==h,'scoring pocket')
            fr=pk['frame']
            xyz=((torch.from_numpy(m.GetConformer().GetPositions())-fr['origin'].double())@fr['axes'].double()).float()
            geom=soft(xyz,pk['graph']['pos'],radii(elements(m)),radii(pk['element']))
            if 'original_geom' in r:
                check(abs(geom['min_protein_A']-r['original_geom']['min_protein_A'])<2.e-5,'coordinate roundtrip')
                geom=r.pop('original_geom')
            r.update(geom,soft75=int(geom['pairs75']>0),token=token)
            if mode1:
                r.update(Score=meta['Score'])
            else:
                Chem.RemoveStereochemistry(m)
                ik=inchi.MolToInchiKey(m)[:14]
                scaffold=MurckoScaffoldSmiles(mol=m,includeChirality=False)
                sh=hashlib.sha256(scaffold.encode()).hexdigest()
                r.update({k:meta[k] for k in ENERGY+['QED','SA','smiles']})
                r.update(fp=gen.GetFingerprint(m),ik=ik,novel=int(ik not in known) if len(ik)==14 else None,
                         novel_scaffold=int(sh not in skeletons))
        g=groups[name]
        check(r['slot'] not in g,'duplicate slot')
        g[r['slot']]=r
    for a in rows('DOCKING_ROWS.jsonl'):
        a['original_geom']=a.pop('geometry')
        place('A_'+a['arm'],a,a['file'],mode1=True)
    for x in bases:place(x['arm'],x,x['file'] if x['success'] else None,CACHE71)
    proposals={}
    for x in rows('TASKS.jsonl'):
        o=x['output']
        r={k:x[k] for k in ('pocket','slot','seed','edited','tried','before_pass')}
        r.update({k:o[k] for k in ('success','strict','added')})
        r.update(failure=o['status'] if not o['success'] else '',file=None)
        if x['panel']=='C':proposals[r['slot']]=(x['attempts'],x['initial_bag'])
        if o['success']:
            r.update(file=x['files']['full'],original_geom=x['geometry']['full'])
        place('_'.join(x[k] for k in ('panel','arm','mode','gate')),r,r['file'])
    data=compare(groups)
    export(data,'PAIRED_CI.csv')
    stats={k:summarize(g,k.startswith('A_')) for k,g in groups.items()}
    docking={k[2:]:v for k,v in stats.items() if k.startswith('A_')}
    write('DOCKING_BENCH.json',dict(summary=docking,slots={k[2:]:list(g.values()) for k,g in groups.items() if k.startswith('A_')}))
    write('METRICS.jsonl',''.join(json.dumps(dict(group=k,**{n:v for n,v in r.items() if n!='fp'}),
          ensure_ascii=False,allow_nan=False)+'\n' for k,g in groups.items() for r in g.values()))
    config=read('EVAL_CONFIG.json')
    counts=dict(first=sum(a==1 and bool(b) for a,b in proposals.values()),feasible=sum(bool(b) for a,b in proposals.values()),
                unique=len({tuple(b) for a,b in proposals.values() if b}),attempts=sum(a for a,b in proposals.values()))
    summary=dict(decision=read('DECISION_LOCK.json'),audited=read('SPLIT_AUDIT.json')['kept'],
                 n_slots=90,bootstrap=config['bootstrap'],groups=stats,proposals=counts,
                 definitions=dict(novel='InChIKey14 absent from isolated CD training set',
                     novel_scaffold='achiral Murcko SHA absent from isolated CD training set',
                     diversity='mean pairwise 1 - Tanimoto, Morgan radius 2 / 2048 bits, across all passes',
                     strict='success with at least one added substituent',pass3='at least one pass among three seeds',
                     soft75='any heavy ligand/protein pair strictly below 0.75 times sum of Bondi radii, including CA',
                     energies='mean over scoreable successes, matched common passes for paired deltas',
                     ci='comparison minus reference. Paired resampling of 30 pockets with all three seeds.'))
    write('SUMMARY.json',summary)
    return groups,summary,data

