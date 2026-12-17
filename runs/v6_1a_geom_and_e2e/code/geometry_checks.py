from placement import *
from collections import Counter

def main():
    ds=Dataset()
    records=[];both=[];test=[]
    for i in ds.split['val_unseen_parents']:
        s=ds.samples[i];p=ds.parents[s['g']];xyz=s['xyz'][p['keep']].astype(float)
        m=Chem.Mol(p['mol'])
        for a,o,n,nb in p['site']:
            if len(nb)!=3 or m.GetAtomWithIdx(a).GetHybridization()!=SP3:continue
            v,amb,norm=bridge_normal(xyz,a,nb)
            d=float(angle(directions(xyz,a,nb,1)[0],v))
            rec=dict(id=i,graph=s['g'],anchor=a,active=int(n>0),occupied=o,angle=d,near_planar_ambiguous=int(amb),triangle_norm=norm)
            records.append(rec)
            if amb and n:
                # Exercise both signs even if the real argmax is H. This never changes model scores.
                pocket=ds.pocket(i)['graph']['pos'].numpy().astype(float)
                probs=np.zeros((len(p['atom']),6));probs[:,0]=1
                probs[p['labelidx'][a]]=[.1,0,0,.9,0,0]
                v,actions,_,_=place_decor(p,dict(s,tips=tips_v2(p,s)),pocket,probs,False)
                assert len(actions)==1 and len(actions[0]['trials'][0]['alternatives'])==2
                both.append(dict(id=i,trial=actions[0]))
    table(R/'bridge_all_including_masked.csv',records)
    def group(g):
        if not g:return dict(n=0)
        return dict(n=len(g),ambiguous=sum(r['near_planar_ambiguous'] for r in g),degenerate=sum(r['triangle_norm']<=1e-6 for r in g),
          degrees=dict(zip(['p50','p95','p99','max'],np.percentile([r['angle'] for r in g],[50,95,99,100]).tolist())))
    g=read(R/'GEOM_FIX_200.json')
    g['all_sp3_3_including_masked']=group(records)
    g['masked_sp3_3']=group([r for r in records if not r['active']])
    assert sum(r['active'] for r in records)==g['diagnosis']['n']
    g['hypothetical_planar_methyl']=both
    # Controlled clashing tips exercise runner-up and NONE, with fixed site geometry.
    s=ds.samples[9167];p=ds.parents[s['g']];k=p['labelidx'][23]
    s=dict(s,tips=tips_v2(p,s));x=s['xyz'][p['keep']][23];u=s['tips'][k]
    for dist,expected in [(3.0,1),(2.7,0)]:
        probs=np.zeros((len(p['atom']),6));probs[:,0]=1
        probs[k]=[.1,.3,0,.6,0,0]
        values=[]
        for gated in (False,True):
            v,actions,_,_=place_decor(p,s,np.array([x+u*dist]),probs,gated)
            assert actions[0]['chosen']==(expected if gated else 3)
            values.append(dict(results=v,actions=actions))
        test.append(dict(synthetic_distance=dist,raw=values[0],gated=values[1]))
    g['synthetic_gate_tests']=test
    write(R/'GEOM_FIX_200.json',g)
    print(g['all_sp3_3_including_masked'])
if __name__=='__main__':main()
