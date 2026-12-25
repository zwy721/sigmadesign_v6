"""Cluster bootstrap. Each draw resamples complete complexes, including all seeds, positions and mutations."""
from panel26 import *
from stats_m2 import key,means,paired,old,avg,generation_stats,BOOT,CI_SEED
from collections import defaultdict
from scipy.stats import rankdata
import csv,io,math
from itertools import combinations

def summarize_inverse(records,cut,idx):
    # The exact pooled AUROC for any bootstrap draw is a bilinear form in complex multiplicities.
    n=len(records)
    P=[];N=[];rows=[]
    for v in records:
        seq=v['seq']
        masks=v['mutations']
        pos=np.array([z['risk'] for z in masks if z['y']])
        neg=np.array([z['risk'] for z in masks if not z['y']])
        P.append(pos);N.append(neg)
        def correct(s):return sum(a==b for a,b in zip(s,seq,strict=True))
        first=v.get('positions',[0])[0]
        x=v['nll'][first]
        rows.append([len(seq),correct(v['greedy']),avg(correct(a) for a in v['sampled']),sum(v['nll']),
              sum(v.get('uncalibrated',v['nll'])),x,sum(v['nll'])-x,len(pos),len(neg),
              (pos>=cut).sum(),(neg>=cut).sum()])
    a=np.asarray(rows,dtype=float)
    wins=np.array([[np.sum(p[:,None]>q)+.5*np.sum(p[:,None]==q) for q in N] for p in P])
    count=np.vstack((np.ones(n),np.stack([np.bincount(t,minlength=n) for t in idx])))
    total,hit,sample,loss,raw,first,rest,positive,negative,tp,fp=(count@a).T
    out=dict(greedy=hit/total,sampled=sample/total,nll=loss/total,perplexity=np.exp(loss/total),
        raw_perplexity=np.exp(raw/total),first_NLL=first/n,rest_NLL=rest/(total-n),
        auroc=((count@wins)*count).sum(1)/(positive*negative),f1=2*tp/(tp+fp+positive))
    return dict(complexes=n,n=int(total[0]),hits=int(hit[0]),threshold=cut,
                **{k:float(v[0]) for k,v in out.items()}),out

def inverse26(d,keys,long,ci,slots):
    cut={a['arm']:a['chosen']['threshold'] for a in d['arms']}
    historical={k:read(sealed(root,'SUMMARY_'+k+'.json'))['inverse']['LNR'] for k,root in
                [('M1',M1_ROOT),('M2',M2ROOT),('M25',M25)]}
    cut.update({k:r['threshold'] for k,r in historical.items()})
    out={}
    for group,subset in [('4_6',keys),('7_12',long),('4_12',keys+long)]:
        data={}
        idx=np.random.default_rng(CI_SEED).integers(len(subset),size=(BOOT,len(subset)))
        for label in (['M1','M2'] if group=='4_6' else [])+['M25','V3a','V3b']:
            root={'M1':M1_ROOT/'.work/bench','M2':M2ROOT/'.work/bench'}.get(label)
            records=[read(root/k/'inverse.json' if root else W/'bench'/label/(k+'.json')) for k in subset]
            def signature(v):return v['id'],v['seq'],[(q['seed'],q['mode'],q['y']) for q in v['mutations']]
            if not data:signatures=list(map(signature,records))
            check(signatures==list(map(signature,records)),'mutation alignment '+label)
            row,data[label]=summarize_inverse(records,cut[label],idx)
            if group=='4_6' and label in historical:
                check(row['n']==104 and all(abs(row[k]-historical[label][k])<1e-5 for k in
                    ['greedy','sampled','perplexity','auroc','f1']),'archive metrics '+label+' '+str(row))
            out.setdefault(group,{})[label]=row
            if group!='4_12':
                for v in records:
                    slots.append(dict(panel='2B',group=group,arm=label,id=v['id'],length=len(v['seq']),
                        correct=[int(a==b) for a,b in zip(v['greedy'],v['seq'])],positions=v.get('positions',list(range(len(v['seq'])))),
                        nll=v['nll'],raw=v.get('uncalibrated',v['nll']),
                        sample_hits=[sum(i==j for i,j in zip(seq,v['seq'])) for seq in v['sampled']],
                        mutations=v['mutations']))
        for label in ['V3a','V3b']:
            for prev in [k for k in data if k not in (label,'V3b')]:
                for metric,v in data[label].items():
                    delta=v-data[prev][metric]
                    lo,hi=np.quantile(delta[1:],[.025,.975])
                    ci.append(dict(panel='2B_'+group,contrast=label+'-'+prev,metric=metric,clusters=len(subset),
                          slots=row['n'],delta=float(delta[0]),lo95=float(lo),hi95=float(hi),draws=BOOT,seed=CI_SEED))
    return out

def pick(v):return (-v['blind_pass'],-v['geom'],v['max_risk'],v['E85'],v['cut'],v['seed'])
def distance(v):
    by=defaultdict(list)
    for r in v:by[r['id']].append(r['seq'])
    return [dict(id=k,seed=0,diversity=avg(sum(x!=y for x,y in zip(a,b))/len(a) for a,b in combinations(group,2)))
           for k,group in by.items()]
def generation26(d,keys,peptides,ci,slots):
    pool={'M25':[r for r in readrows(sealed(M25,'SLOTS_M25.jsonl')) if r['panel']=='3']}
    for label in ['M1','M2']:pool[label]=old('3',label)
    for arm in ['V3a','V3b']:pool[arm]=[v for v in peptides if v['group']=='LNR' and v['arm']==arm]
    table={};metrics={}
    rank=['M1','M2','M25','V3a','V3b']
    for label in rank:
        metrics[label]={}
        for mode in ('NN','A3Pep'):
            if label==d['runnerup'] and mode!='NN':continue
            rows=[]
            for q in pool[label]:
                if q['id'] not in keys or q['pipe']!='II' or q['mode']!=('A3' if label=='M1' and mode=='A3Pep' else mode):continue
                geom=int(q['valid'] and q['connected'] and q['assembled'] and not any(q[k] for k in ('hard_intra','hard_prot','flips')))
                ok=int(geom and q['coverage']>=.5)
                r=dict(q,geom=geom,success=ok,old_center=q.get('old_center',q['success']),strict=int(ok and not q['soft']))
                rows.append(r)
                if label in ('V3a','V3b'):
                    slots.append(dict(panel='3',**{k:v for k,v in r.items() if k not in ('file','tag','chi1')}))
            check(len(rows)==63 and {(r['id'],r['seed']) for r in rows}==set(itertools.product(keys,PEP_SEEDS)),'pairs '+label)
            table[label,'II_'+mode]=rows
            if label=='M1':continue
            best=[min([v for v in rows if v['id']==k],key=pick) for k in keys]
            if label not in ('M1','M2'):check(all(v['best3'] for v in best),'Best3 lock')
            table[label,'Best3_II'+mode]=[dict(v,seed=0) for v in best]
    fields=('success strict old_center cut assembled omega hard_prot hard_intra soft E85 coverage aar novel train_novel '
            'Score Min deltaScore deltaMin IMPMin IMPScore fraction/flips:centers fraction/rama_allowed:rama_total')
    for (label,mode),rows in table.items():
        one=mode.startswith('Best')
        z=generation_stats(rows,one)
        metrics[label][mode]=z
        if label not in ('V3a','V3b'):continue
        panel='3_'+mode
        for prev in rank[:rank.index(label)]:
            if (prev,mode) not in table:continue
            ref=table[prev,mode]
            paired(ci,panel,label+'-'+prev,rows,ref,fields+('' if one else ' pass3/success'))
            if not one:paired(ci,panel,label+'-'+prev,distance(rows),distance(ref),'diversity')
        paired(ci,panel,label+'-native',rows,[dict(r,Score=r.get('NativeScore'),Min=r.get('NativeMin')) for r in rows],'Score Min')
    for x,y in [('II_A3Pep','II_NN'),('Best3_IIA3Pep','Best3_IINN')]:
        arm=d['winner']['arm']
        paired(ci,'3_'+arm,x+'-'+y,table[arm,x],table[arm,y],fields)
    return metrics
def write_case(group,index,sm,pep):
    k=pep['id']
    folder=W/'vina_pep'/k
    f=R/'cases'/f'{group}_{index}.sdf'
    f.parent.mkdir(exist_ok=True)
    prot=f.with_suffix('.pdb')
    txt=(folder/'reference.pdb').read_text()
    write(prot,'\n'.join(l.rstrip() for l in txt.splitlines())+'\n')
    cfg=read(folder/'score_plan.json')
    coords=[]
    with Chem.SDWriter(str(f)) as writer:
        writer.SetForceV3000(True)
        for kind,r in [('SM',sm),('PEP',pep)]:
            mol=molecule(r['file'])
            coords.append(mol.GetConformer().GetPositions().copy())
            mol.SetProp('_Name',f"M26 {kind} {k} {pep['seed']}")
            for label,item in dict(pocket=k,seed=r['seed'],frame='source world, raw, unaligned',receptor=prot.name,
                    center=cfg['center'],box=cfg['size'],sequence=r.get('seq',''),pipeline=r.get('pipe','C'),
                    pass_raw=r['success'],Score=r.get('Score'),Min=r.get('Min'),E85=r.get('E85')).items():
                mol.SetProp(label,str(item))
            writer.write(mol)
    write(f,'\n'.join(v.rstrip() for v in f.read_text().splitlines())+'\n')
    check_mols=list(Chem.SDMolSupplier(str(f),sanitize=False,removeHs=False))
    err=max(float(np.linalg.norm(x-m.GetConformer().GetPositions(),axis=1).max()) for x,m in zip(coords,check_mols,strict=True))
    check(err<1e-4,'SDF roundtrip')
    return dict(pocket=k,seed=sm['seed'],file=str(f.relative_to(R)),protein=str(prot.relative_to(R)),max_error_A=err)

def cross(rows,peptide,win,ci,export):
    result={};examples=[]
    a=list(dict.fromkeys(j['pocket'] for j in jobs()))[:10]
    for group,keys,seeds in [('LNR',panels()['LNR'][:10],PEP_SEEDS),('SM',a,SM_SEEDS)]:
        x={key(r):r for r in rows if r['pocket'] in keys and r['panel']!='A' and r['mode']=='A3'}
        y={key(r):r for r in peptide if r['id'] in keys and r['pipe']+'_'+r['mode']==win}
        check(set(x)==set(y)==set(itertools.product(keys,seeds)),'panel 4 pairs')
        used=set()
        for k,sd in itertools.product(keys,seeds):
            r=x[k,sd];q=y[k,sd]
            if r['success'] and k not in used and len(used)<3:
                used.add(k)
                examples.append(write_case(group,len(used),r,q))
            for mod,obj in [('SM',r),('pep',q)]:
                export.append(dict(panel='4',group=group,pocket=k,seed=sd,modality=mod,success=obj['success'],
                            soft=obj.get('soft',obj.get('soft75')),Score=obj.get('Score'),Min=obj.get('Min'),
                            coverage=obj.get('coverage'),receptor_fraction=obj.get('receptor_fraction')))
        check(len(used)==3,'fewer than three paired cases')
        fields='coverage receptor_fraction Score Min'
        common=[k for k in x if x[k]['success']]
        entry=result[group]=dict(slots=30,paired_available=len(common),
               SM=dict(pass_rate=avg(z['success'] for z in x.values()),soft=avg(z.get('soft75') for z in x.values()),
                   **means(x.values(),fields)),
               PEP=means(y.values(),fields+' success soft'),
               SM_matched=means([x[k] for k in common],fields+' soft75'),
               PEP_matched=means([y[k] for k in common],fields+' soft'))
        paired(ci,'4_'+group,'peptide-SM',list(y.values()),[dict(r,soft=r.get('soft75')) for r in x.values()],fields+' soft success')
    return result,examples

def main():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    d=lock26()
    stat=read('SCORING.json')
    fixed(W/'scored.json',stat['rows'])
    fixed(R/'GENERATION_LOCK.json',stat['generation_lock'])
    for file,h in read('GENERATION_LOCK.json')['files'].items():fixed(W/file,h)
    keys,long,sm=plan26()
    ci=[];slots=[]
    inv=inverse26(d,keys,long,ci,slots)
    rows=read(W/'scored.json')
    peps=rows['pep']
    gen=generation26(d,keys,peps,ci,slots)
    winner=d['winner']['arm']
    pairs,cases=cross(rows['sm'],[r for r in peps if r['arm']==winner],'II_NN',ci,slots)
    out=dict(weight=d['sha256'],winner=winner,runnerup=d['runnerup'],selection=d['arms'],inverse=inv,generation=gen,
          cross=pairs,cases=cases,bootstrap=dict(draws=BOOT,seed=CI_SEED,unit='complex'),score=stat)
    write('SUMMARY_M26.json',out)
    write('SLOTS_M26.jsonl',''.join(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n' for v in slots))
    buf=io.StringIO()
    wr=csv.DictWriter(buf,fieldnames=ci[0],lineterminator='\n')
    wr.writeheader();wr.writerows(ci)
    write('PAIRED_CI.csv',buf.getvalue())
    status('PAIRED',slots=len(slots),contrasts=len(ci))
if __name__=='__main__':guard(main)
