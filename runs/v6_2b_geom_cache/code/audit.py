from shared import *
import reach,port_dp
def main():
    reach.setup()
    prior.setup()
    ref=rows(B/'reachability_compare.csv')
    official=rows(O/'test_manifest.csv')
    parsed=[]
    for rec in ref:
        i=int(rec['id'])
        obs=rg.read_observation(prior.lib,DATA/official[i]['ligand'])
        r,why=partition(obs)
        assert r and r['full'] and r['n']==int(rec['N']),(i,why)
        parsed.append(r)
    results=[dict(id=int(x['id']),panel=x['panel'],N=int(x['N'])) for x in ref]
    doc=read(Q/'EXPANSION.json')
    for t,tag in enumerate(['old','support2','support3']):
        bank=reach.banks[t];layouts=bank.layouts()
        port_dp.bind(bank);port_dp.options.cache_clear();port_dp.local.cache_clear()
        for r,x,v in zip(parsed,ref,results):
            keys=tuple(p[0] for p in r['parts'])
            tick=time.perf_counter();layout=layouts._make(keys);elapsed=time.perf_counter()-tick
            num=sum(len(u) for u in layout.options)
            if r['n']==1:pa=tr=True
            else:
                inputs=[dict(key=k,orders=np.array(orders)) for k,ids,orders in r['parts']]
                d=port_dp.diagnose(inputs,r['links'],False)
                pa,tr=d['true_pairs_available'],d['true_tree_assignable']
                p=reach.problem(r)
                assert tr==(reach.sweep(reach.compile_problem(p,t)) is not None)
                if t==0:
                    assert int(tr)==int(x['union_true_tree_assignable']) and int(pa)==int(x['union_true_pairs_available'])
                else:assert tr or not v['old_tree']
            v.update({tag+'_pairs':int(pa),tag+'_tree':int(tr),tag+'_edges':len(layout.pairs),
                      tag+'_options':num,tag+'_layout_s':elapsed})
        info=dict(max_layout_s=max(v[tag+'_layout_s'] for v in results),
                  total_layout_s=sum(v[tag+'_layout_s'] for v in results),max_options=max(v[tag+'_options'] for v in results))
        for panel in ('unlocked','subset'):
            g=[v for v in results if v['panel']==panel and v['N']>=2]
            assert len(g)==(6 if panel=='unlocked' else 42)
            info[panel]=dict(total=len(g),pairs=sum(v[tag+'_pairs'] for v in g),trees=sum(v[tag+'_tree'] for v in g),
                recovered=[v['id'] for v in g if v[tag+'_tree'] and not v['old_tree']])
        doc[tag]['static_official']=info
        stamp(tag,info)
    assert len(results)==49
    table('official_49_static.csv',results)
    save('GEOM_PORT_EXPANSION_AUDIT.json',doc)
if __name__=='__main__':main()
