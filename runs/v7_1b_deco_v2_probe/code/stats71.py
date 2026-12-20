from score71 import *
from collections import OrderedDict
PROPS=['QED','SA','MW','LogP']
NET=['dScore','dMin','dDock']
FLAGS=['success','strict','added','fallbacks','raw_n','raw_pairs','post_pairs','raw_atoms','post_atoms','raw_hard','post_hard']
DETAIL=ENERGY+NET+PROPS
BASE='ArmA_D0'
V2='DecoV2_D2'
def avg(x):
    a=[v for v in x if v is not None]
    return float(np.mean(a)) if a else None
def fmt(x):
    return 'NA' if x is None else f'{x:.3f}'
def diff(x,y):
    return None if x is None or y is None else x-y
def enrich(rows,score):
    out=OrderedDict()
    for x in rows:
        def find(k):
            return score['items'][score['ref'][x[k]['sha256']+'_'+x['pocket']]] if x[k] else {}
        b=find('bare');f=find('full')
        x['bare_score']=b
        for k in ENERGY+PROPS+['smiles']:x[k]=f.get(k) if x['success'] else None
        for k in ENERGY:x['d'+k]=diff(x[k],b.get(k))
        for q in ('raw','post'):
            for k in ('pairs','atoms','hard'):x[q+'_'+k]=(x[q] or {}).get(k,0)
        out.setdefault(x['panel']+'/'+x['arm'],{})[x['slot']]=x
    require(len(out)==6 and all(len(g)==90 for g in out.values()),'panel counts')
    return out
def summary(groups):
    result={}
    for name,g in groups.items():
        rows=list(g.values())
        require(not any(x['post_hard'] for x in rows),'hard collision')
        counts={k:sum(x[k] for x in rows) for k in FLAGS+['eligible']}
        counts.update(pass_rate=counts['success']/90,strict_rate=counts['strict']/90,added_mean=counts['added']/max(1,counts['eligible']),fallback_rate=counts['fallbacks']/max(1,counts['raw_n']),
                      pass3=len({x['pocket'] for x in rows if x['success']})/30)
        for tag,subset in [('all',[x for x in rows if x['success']]),('added_subset',[x for x in rows if x['strict']])]:
            counts[tag]=dict(n=len(subset),**{k:avg(x[k] for x in subset) for k in DETAIL},available={k:sum(x[k]!=None for x in subset) for k in DETAIL})
        result[name]=counts
    write('SUMMARY.json',result)
    return result
def paired(groups):
    pockets=sorted({x['pocket'] for x in next(iter(groups.values())).values()})
    require(len(pockets)==30,'cluster count')
    draws=np.random.default_rng(71192026).integers(0,30,(2000,30))
    data=[]
    def row(panel,ref,alt,subset,field,pairs):
        pairs=[(h,x,y) for h,x,y in pairs if x is not None and y is not None]
        value=dict(panel=panel,reference=ref,comparison=alt,subset=subset,metric=field,n=len(pairs),clusters=len({h for h,x,y in pairs}),reference_mean=None,comparison_mean=None,delta=None,lo95=None,hi95=None,nonempty_draws=0)
        if pairs:
            den=np.zeros(30);num=np.zeros(30)
            for h,x,y in pairs:
                i=pockets.index(h);den[i]+=1;num[i]+=y-x
            n=den[draws].sum(1);ok=n>0
            sample=num[draws].sum(1)[ok]/n[ok]
            lo,hi=np.quantile(sample,[.025,.975])
            value.update(reference_mean=avg(x for h,x,y in pairs),comparison_mean=avg(y for h,x,y in pairs),delta=float(num.sum()/den.sum()),lo95=float(lo),hi95=float(hi),nonempty_draws=len(sample))
        data.append(value)
    for panel in ['main','combined']:
        variants=[BASE,'ArmA_D2','DecoV2_D0',V2] if panel=='main' else [BASE,V2]
        for ref,alt in itertools.combinations(variants,2):
            a,b=[groups[panel+'/'+n] for n in (ref,alt)]
            both=[(x,b[i]) for i,x in a.items()]
            require(all(x['pocket']==y['pocket'] and x['bare']==y['bare'] for x,y in both),'unpaired cores')
            for k in FLAGS:
                row(panel,ref,alt,'all90',k,[(x['pocket'],x[k],y[k]) for x,y in both])
            for q in ('eligible','success','strict','either_added','alt_added','ref_added'):
                use=[(x,y) for x,y in both if (x[q] and y[q] if q in ('eligible','success','strict') else x['success'] and y['success'] and (y['added'] if q=='alt_added' else x['added'] if q=='ref_added' else x['added']+y['added']))]
                for k in (FLAGS if q=='eligible' else DETAIL):
                    row(panel,ref,alt,q,k,[(x['pocket'],x[k],y[k]) for x,y in use])
    for tag,g in groups.items():
        panel,name=tag.split('/')
        for q in ['success','strict']:
            for k in ENERGY:
                row(panel,'bare',name,q,k,[(x['pocket'],x['bare_score'].get(k),x[k]) for x in g.values() if x[q]])
    # Difference of decoration effects on the common successful terminal slots.
    for k in DETAIL:
        pairs=[]
        for i,a in groups['main/'+BASE].items():
            b,c,d=[groups[key][i] for key in ['main/'+V2,'combined/'+BASE,'combined/'+V2]]
            if all(x['success'] for x in [a,b,c,d]):
                pairs.append((a['pocket'],diff(b[k],a[k]),diff(d[k],c[k])))
        row('interaction','main','combined','common_success',k,pairs)
    with (R/'PAIRED_CI.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    return data
def export(folder,key,ref):
    m=mol(ref)
    m.SetProp('_Name',key)
    path=folder/(key+'.sdf')
    with Chem.SDWriter(str(path)) as w:w.write(m)
    back,=list(Chem.SDMolSupplier(str(path),removeHs=False,sanitize=True,strictParsing=True))
    require(back is not None and back.GetNumAtoms()==m.GetNumAtoms(),'SDF parsing')
    Chem.RemoveStereochemistry(back)
    Chem.AssignStereochemistryFrom3D(back,replaceExistingTags=True)
    Chem.AssignStereochemistry(back,force=True,cleanIt=True)
    err=float(np.linalg.norm(m.GetConformer().GetPositions()-back.GetConformer().GetPositions(),axis=1).max())
    require(err<.0001 and Chem.MolToSmiles(back)==Chem.MolToSmiles(m),'world coordinates or stereo')
    return dict(file=str(path.relative_to(R)),max_error_A=err,sha256=sha(path),smiles=Chem.MolToSmiles(m))
def cases(groups):
    pool=[]
    for panel in ['main','combined']:
        for i,a in groups[panel+'/'+BASE].items():
            b=groups[panel+'/'+V2][i]
            if not a['success'] or not b['success'] or b['post_pairs'] or any(x[k] is None for x in [a,b] for k in ['Score','Min']):continue
            if panel=='combined' and not a['edited']:continue
            wall=a['post_pairs']>0
            extra={s[0] for s in b['actions'] if s[-1]}-{s[0] for s in a['actions'] if s[-1]}
            if not (wall or extra):continue
            gain=[a[k]-b[k] for k in ['Score','Min']]
            pool.append((min(gain),sum(gain),wall,panel,i,a,b))
    pool.sort(key=lambda e:e[:3],reverse=True)
    picks=[];used=set()
    for g,total,wall,panel,i,a,b in pool:
        if i in used or len(picks)>=3:continue
        used.add(i)
        folder=R/'cases'/f'slot_{i}';folder.mkdir(exist_ok=True,parents=True)
        rec=dict(panel=panel,slot=i,pocket=a['pocket'],reason='ArmA_soft_contact' if wall else 'additional_clear_anchor',both_improved=g>0,minimum_gain_at_least_0_5=g>=.5,
                 bare=dict(export(folder,'bare',a['bare']),**{k:a['bare_score'].get(k) for k in ENERGY}))
        for name,x in [(BASE,a),(V2,b)]:
            rec[name]=dict(export(folder,name,x['full']),**{k:x[k] for k in ENERGY+['actions','raw','post','added']})
        rec['delta']={k:diff(b[k],a[k]) for k in ENERGY}
        picks.append(rec)
    out=dict(criteria='Rank by minimum of Score and Min improvements then sum. Flag both >=0.5 kcal/mol separately. Additional clear host is a proxy for a missed site, not evidence of a binding cavity.',eligible=len(pool),cases=picks)
    write('CASE_INDEX.json',out)
    return picks
def plots(hist,chosen,stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'v71b','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
    for ax,fields,title in zip(axes,[['quality','pr_auc','macro_f1'],['raw_soft_rate','raw_hard_rate'],['fallback_rate']],['Classification','Raw clashes / non-H','D0 fallback / non-H']):
        for j,k in enumerate(fields):
            col=['#007d73','#cf6216','#4746a9'][j]
            ax.plot([r['step']/1000 for r in hist[1:]],[r[k] for r in hist[1:]],marker='o',markersize=4,label=k,color=col)
            ax.axhline(hist[0][k],color=col,linestyle=':',lw=1.4)
        ax.set_title(title);ax.axvline(chosen/1000,color='#7a8590',lw=1,ls='--');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_xlabel('Training step (thousands)')
    fig.suptitle('Validation   |   dotted lines = ArmA, dashed line = selected DecoV2')
    fig.savefig(R/'validation.svg',metadata={'Date':None});plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,k in zip(axes,ENERGY):
        xx=[r for r in stats if r['metric']==k and r['reference']==BASE and r['subset']=='success']
        labels=[]
        ax.axvline(0,ls=':',color='#586574')
        for j,r in enumerate(xx):
            labels.append(('A3 ' if r['panel']=='main' else 'Active ')+r['comparison'])
            if r['delta'] is None:continue
            ax.plot([r['lo95'],r['hi95']],[j,j],lw=2,color='#007d73');ax.scatter(r['delta'],j,c='#cc560f',s=36,zorder=4)
        ax.set_yticks(range(len(labels)),labels if ax==axes[0] else ['']*len(labels))
        ax.set_title(k);ax.set_xlabel('Difference (kcal/mol)');ax.grid(axis='y',alpha=.15);ax.margins(y=.24)
    fig.suptitle('Paired differences vs ArmA_D0   |   95% pocket bootstrap intervals')
    fig.savefig(R/'paired.svg',metadata={'Date':None});plt.close(fig)
