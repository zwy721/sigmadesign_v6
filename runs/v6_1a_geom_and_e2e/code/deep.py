from placement import *
from sigmadesign6.metrics import metrics
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import Counter
import random

def prefixed(d,k):return {k+'_'+name:v for name,v in d.items()}

def replay(ds,ids,probs,diagnosis):
    groups=defaultdict(list)
    for i in ids:groups[ds.samples[i]['g']].append(i)
    rnd=random.Random(62003)
    chosen=[rnd.choice(groups[g]) for g in rnd.sample(sorted(groups),200)]
    assert len(set(ds.samples[i]['g'] for i in chosen))==200
    paired=[];events=[];special={}
    for i,prior in zip(chosen,rows(T/'physical_200.csv'),strict=True):
        s=ds.samples[i];p=ds.parents[s['g']]
        assert i==int(prior['id']) and s['g']==int(prior['graph'])
        pocket=ds.pocket(i)['graph']['pos'].numpy().astype(float)
        row=dict(id=i,graph=s['g'])
        row.update(prefixed({k:float(v) if k.endswith('min') else int(v) for k,v in prior.items() if k not in row},'old'))
        if i==9167:
            assert s['g']==960
            k=p['labelidx'][23];x=s['xyz'][p['keep']].astype(float)
            nb=next(t[3] for t in p['site'] if t[0]==23)
            special=dict(id=i,graph=960,anchor=23,neighbors=nb,methyl_length=1.53,old_record=prior,
                argmax_v2=LABELS[probs[i][k].argmax()],old_methyl=trial(23,nb,x,pocket,1.53*s['tips'][k])[1])
        s['tips']=tips_v2(p,s)
        if i==9167:special['v2_methyl']=trial(23,nb,x,pocket,1.53*s['tips'][k])[1]
        for mode in ['raw','gated']:
            vals,actions,_,_=place_decor(p,s,pocket,probs[i],mode=='gated')
            row.update(prefixed(vals,mode))
            if i==9167:special[mode]=dict(results=vals,actions=actions)
            for ac in actions:
                if ac['chosen']!=ac['top'] or ac['near_planar_ambiguous'] or ac['trials'][0]['rejected_by']:
                    events.append(dict(id=i,graph=s['g'],mode=mode,**ac))
        paired.append(row)
    table(R/'physical_200_v2.csv',paired)
    res=dict(seed=62003,paired=200,verified_original_order=True,diagnosis=diagnosis,example=special,events=events)
    for mode in ('old','raw','gated'):
        ks=['valid','attached','protein_clash','intra_clash','new_protein_clash','new_intra_clash']
        if mode!='old':ks+=['fallbacks','ambiguous_placements']
        res[mode]={k:sum(v[mode+'_'+k] for v in paired) for k in ks}
        res[mode]['decorated']=sum(v[mode+'_attached']>0 for v in paired)
    res['fallback_ids']=[r['id'] for r in paired if r['gated_fallbacks']]
    write(R/'GEOM_FIX_200.json',res)
    print('9167',special,flush=True)

def scaffold(s):
    m=Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(m)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False)

def main():
    ds=Dataset()
    ids=ds.split['val_unseen_parents']
    gp=lambda i:ds.samples[i]['g']
    train={gp(i) for i in ds.split['train']}
    val={gp(i) for i in ids}
    assert not val&train and len(train)==7600 and len(val)==512
    scaff={g:scaffold(ds.parents[g]['canonical']) for g in train|val}
    known={scaff[g] for g in train}
    seen={g for g in val if scaff[g] in known}
    table(R/'murcko_val.csv',[dict(graph=g,seen=int(g in seen),scaffold=scaff[g]) for g in sorted(val)])
    drift=[];info=[];dev=[];tags=[];categories=[];parents=[];pairs=[];degenerate=[];ambiguous=[]
    for i in ids:
        s=ds.samples[i];p=ds.parents[gp(i)]
        xyz=s['xyz'][p['keep']]
        new=tips_v2(p,s)
        mol=Chem.Mol(p['mol'])
        for a,o,n,nb in p['site']:
            if not n:continue
            k=p['labelidx'][a]
            sp3=mol.GetAtomWithIdx(a).GetHybridization()==SP3
            layer='sp3_3' if sp3 and len(nb)==3 else 'sp3_2' if sp3 else 'sp2'
            if layer=='sp3_3':
                assert n==1
                v,amb,norm=bridge_normal(xyz,a,nb)
                d=float(angle(s['tips'][k].astype(float),v))
                entry=dict(id=i,graph=gp(i),anchor=a,angle=d,near_planar_ambiguous=int(amb),triangle_norm=norm)
                if norm<=1e-6:degenerate.append(entry)
                if amb:ambiguous.append(entry)
                info.append(entry);dev.append(d)
            else:
                assert len(nb)==2 and np.array_equal(directions(xyz,a,nb,n).astype(np.float32),new[k:k+n])
                drift.extend(np.abs(s['tips'][k:k+n]-new[k:k+n]).max(1).tolist())
            categories.extend([layer]*n);parents.extend([gp(i)]*n);pairs.extend([i]*n)
            tags.extend([int(p['x'][a,9])]*n)
    table(R/'bridge_angles.csv',info)
    diagnosis=dict(two_neighbor_v1_v2_same_input_max_abs=0.,two_neighbor_cached_rounding_max_abs=max(drift),n=len(dev),near_planar_ambiguous=len(ambiguous),ambiguous=ambiguous,degenerate=degenerate,
        degrees=dict(zip(('p50','p95','p99','max'),np.percentile(dev,[50,95,99,100]).tolist())))
    y=np.concatenate([ds.samples[i]['target_dec'] for i in ids])
    keep=y>=0
    assert len(tags)==int(keep.sum())==63139
    probs={}
    for mode in ('normal','zero','shuffle','clear'):
        saved=np.load(tmp/(mode+'.npz'))
        assert np.array_equal(saved['ids'],ids) and np.array_equal(saved['y'],y)
        preds=saved['p']
        probs[mode]=preds[keep]
        if mode=='normal':
            steps=np.cumsum([len(ds.samples[i]['target_dec']) for i in ids])
            replay(ds,ids,dict(zip(ids,np.split(preds,steps[:-1]),strict=True)),diagnosis)
    y=y[keep];p=np.array(parents);pair=np.array(pairs);cat=np.array(categories);tag=np.array(tags)
    def group(mask):
        out=dict(parents=len(set(p[mask])),pairs=len(set(pair[mask])),scaffolds=len({scaff[g] for g in p[mask]}),
             tag_by_target={k:np.bincount(tag[mask&cond],minlength=3).tolist() for k,cond in [('H',y==0),('nonH',y>0)]})
        for mode,arr in probs.items():
            out[mode]=metrics(y[mask],arr[mask])
            if mode!='normal':out['drop_'+mode]={k:out['normal'][k]-out[mode][k] for k in ('pr_auc','nonH_f1','macro_f1')}
        return out
    seen_mask=np.isin(p,list(seen))
    audit=dict(train_parents=len(train),val_parents=len(val),train_scaffolds=len(known),val_scaffolds=len({scaff[g] for g in val}),
        feature_order=['atomic_number','degree','formal_charge(0 neutral,1 negative,2 positive)','hybridization(1 SP,2 SP2,3 SP3,4 SP3D,5 SP3D2)','implicit_valence','explicit_valence','aromatic','ring','num_rings','ChiralTag(0 unspecified,1 CW,2 CCW)'],
        clear_atoms=sum(int(x['atoms']) for x in rows(R/'chiral_clear.csv')),tags_removed=sum(int(x['tags_cleared']) for x in rows(R/'chiral_clear.csv')),
        all=group(keep[keep]),seen=group(seen_mask),unseen=group(~seen_mask),v1=read(T/'RESULTS.json')['normal'],
        overlap=ds.audit['overlap'],shuffle_sha256=sha(T/'shuffle.csv'),degrees=diagnosis['degrees'],
        layers={layer:group(cat==layer) for layer in sorted(set(categories))})
    audit['v2_minus_v1']={k:audit['all']['normal'][k]-audit['v1'][k] for k in ('pr_auc','nonH_f1','macro_f1')}
    write(R/'DEEP_AUDIT.json',audit)
    print('audit',audit['v2_minus_v1'],len(seen))
if __name__=='__main__':main()
