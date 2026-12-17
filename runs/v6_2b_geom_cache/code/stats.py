from shared import *
import pandas as pd
def number(series):return int(series.sum())
def frac(a,b):return dict(n=int(a),total=int(b),rate=float(a/b) if b else None)
def metrics(g):
    n=len(g);parents=g.parent.nunique()
    eligible=g[(g.n>=2)&(g.full==1)&(g.single==1)&(g.tree==1)]
    fit=eligible[(eligible.min_fit<=.50)&(eligible.n<=12)]
    out=dict(total=n,parents=parents,full=number(g.full),chemical_candidates=len(eligible),fit_candidates=len(fit),
             chemical_parents=eligible.parent.nunique(),fit_parents=fit.parent.nunique())
    for tag in ('old','s2','s3'):
        trees=g[g[tag+'_tree']==1];usable=g[g[tag+'_usable']==1]
        assert len(usable)<=len(trees)
        out[tag]=dict(static_parents=frac(trees.parent.nunique(),parents),
                      static_among_eligible_parents=frac(trees.parent.nunique(),eligible.parent.nunique()),
                      static_records=frac(len(trees),n),usable=frac(len(usable),n),usable_parents=usable.parent.nunique(),
                      static_and_min_fit=number(fit[tag+'_tree']),fit_symmetry_conflicts=number(fit[tag+'_tree'])-len(usable))
    return out
def counts(g):
    return dict(records=len(g),parents=g.parent.nunique(),scaffolds=g.murcko.nunique(),
        band=freq(g.band),labels={k:number(g['label'+str(i)]) for i,k in enumerate(LABELS)},
        seen_murcko=int((g.seen==1).sum()),unseen_murcko=int((g.seen==0).sum()),full=number(g.full))
def freq(g):return {str(k):int(v) for k,v in g.value_counts().sort_index().items()}
def main():
    result={};flat=[];cache_sizes={}
    for source in ('geom','cd'):
        data=pd.read_csv(H/(source+'_coverage.csv'),keep_default_na=False,na_values={'min_fit':[''],'seen':['']})
        data['band']=data.n.map(band)
        result[source]={}
        for split,g in data.groupby('split'):
            assert g.id.is_unique
            d=dict(overall=metrics(g),strata={k:metrics(u) for k,u in g.groupby('band')},
                missing=freq(g.missing[g.missing!='']),direction_rejected=freq(g.reason[g.reason!='']))
            for task in ('deco','linker'):
                name=source+'_'+task if source=='geom' else ('cd_deco_clean' if task=='deco' else 'cd_linker_bare')
                info=counts(g[g[task]==1])
                cache_sizes.setdefault(name,{})[split]=info
                assert read(Q/(source.upper()+'_BUILD.json'))['counts'][name+'_'+split]==info['records']
            result[source][split]=d
            for tag,t in [('all',d['overall']),*d['strata'].items()]:
                z=dict(source=source,split=split,N=tag,total=t['total'],parents=t['parents'],chemical_candidates=t['chemical_candidates'],fit_candidates=t['fit_candidates'])
                for arm in ('old','s2','s3'):
                    for metric in ('static_parents','static_records','usable'):z[arm+'_'+metric]=t[arm][metric]['n']
                    z[arm+'_usable_parents']=t[arm]['usable_parents']
                    z[arm+'_fit_symmetry_conflicts']=t[arm]['fit_symmetry_conflicts']
                flat.append(z)
            print(source,split,d['overall']['total'],[d['overall'][k]['usable']['n'] for k in ('old','s2','s3')])
    save('CACHE_INDEX_SUMMARY.json',dict(caches=cache_sizes,coverage=result))
    table('coverage_by_N.csv',flat)
    audit=read(Q/'GEOM_PORT_EXPANSION_AUDIT.json')
    audit['coverage']={k:{s:v['overall'] for s,v in u.items()} for k,u in result.items()}
    save('GEOM_PORT_EXPANSION_AUDIT.json',audit)
if __name__=='__main__':main()
