"""Contract B side-chain cuts on the observed graph. No vocabulary or docking scores enter selection."""
from itertools import combinations
from collections import defaultdict,Counter
from unittest.mock import patch
import numpy as np
from rdkit import Chem
import torch,cleave
from samples import name,group,CAP,res,sample
from integrity import check_frame
from safety import *
from sigmadock.chem.processing import get_global_protein_graph

def parts(m,cuts):
    g=[[] for a in m.GetAtoms()]
    for b in m.GetBonds():
        if b.GetIdx() in cuts:continue
        a,c=cleave.edge(b)
        g[a].append(c);g[c].append(a)
    remaining=set(range(len(g))); groups=[]
    while remaining:
        i=min(remaining); stack=[i];seen={i}
        while stack:
            for j in g[stack.pop()]:
                if j not in seen:seen.add(j);stack.append(j)
        groups.append(seen)
        remaining-=seen
    return groups
def cuts_c(m,ls,ix):
    base=set(cleave.select_b(m,ls,ix))
    mandatory=set();protected=set();backbone=set();excluded_ring=[]
    pair={b.GetIdx():cleave.edge(b) for b in m.GetBonds()}
    def names(i): return {name(ls[j]) for j in pair[i]}
    for i in base:
        b=m.GetBondWithIdx(i)
        if names(i)=={'CA','CB'}:
            protected.add(i)
            if b.IsInRing():excluded_ring.append(pair[i])
        elif names(i) in ({'CA','C'},{'CA','N'}):
            mandatory.add(i);backbone.add(i)
        elif b.IsInRing():mandatory.add(i)
    optional=base-mandatory-protected
    features=[set(v) for v in m.GetRingInfo().AtomRings() if len(v)<8]
    for sm in ['[P](~O)(~O)(~O)~O','[C](~N)(~N)~N','[N+;X4]','[C](=O)-[N]','[C](=O)-[O]']:
        features.extend(set(v) for v in m.GetSubstructMatches(Chem.MolFromSmarts(sm))
                        if all(name(ls[k]) not in ('CA','C','N','O','OXT') for k in v))
    # Enumerate the small set of optional cuts in each block AFTER all mandatory cuts.
    # Both final blocks must have >=3 atoms. The only 2-atom exception is CA-CB
    # attached to an intact ring/functional block. No optional singleton is allowed.
    chosen=set()
    for block in parts(m,mandatory):
        opts=sorted(i for i in optional if pair[i][0] in block)
        if not opts:continue
        motifs=[f for f in features if f<=block]
        best=None
        for k in range(len(opts),-1,-1):
            for candidate in combinations(opts,k):
                v=[s for s in parts(m,mandatory|set(candidate)) if s<=block]
                if len(v)!=k+1:continue
                if not k:
                    best=((0,0),());break
                if any(len(p)<2 for p in v) or any(not any(f<=p for p in v) for f in motifs):continue
                comp={a:p for p in v for a in p}
                good=True
                for b in candidate:
                    i,j=pair[b]
                    for a,c in [(i,j),(j,i)]:
                        p=comp[a]
                        if len(p)<3 and not ({name(ls[t]) for t in p}=={'CA','CB'} and
                                               any(f<=comp[c] for f in motifs)):
                            good=False
                if not good:continue
                # Prefer exposing intact distal motifs, then balance remaining block sizes.
                score=(sum(p==f for p in v for f in motifs),-sum(len(p)**2 for p in v))
                if best is None or score>best[0]:best=(score,candidate)
            if best is not None:break
        chosen.update(best[1])
    sel=mandatory|chosen
    for i in base-sel:
        check(i in protected or not m.GetBondWithIdx(i).IsInRing(),'dropped ring torsion')
    for i in sel:
        check(names(i)!={'CA','CB'},'C-alpha C-beta')
    return sorted(sel),dict(phi_psi=len(backbone),protected_CA_CB=len(protected),protected_ring_CA_CB=excluded_ring,
                             optional_candidates=len(optional),optional_kept=len(chosen))

def build(pair):
    i,entry,record,prev=pair
    row,ls,m,protein,ix=sample(entry)
    key=entry[0]
    check(row=={k:v for k,v in record.items() if k!='bounds'},'P0 sample '+key)
    g=get_global_protein_graph(protein,pdb=row['file'],distance_cutoff=15.)
    cuts,rules=cuts_c(m,ls,ix)
    ex={};caps={};d=dict(id=key,source=row['source'],aa=row['aa'],rules=rules)
    for mode in 'BC':
        def make():return cleave.strategy(m,ls,ix,g,row,'B',i)
        if mode=='C':
            with patch.object(cleave,'select_b',lambda *args:cuts):
                x,r,frags=make()
        else:
            x,r,frags=make()
            check(r==prev['B'],'rebuilt B mismatch '+key)
        check(not any(q['invalid'] for q in r['bounds'].values()),'feature range')
        check(not r['amide_cut'] and not r['tag_loss'],'amide/tag changed')
        mapping=x.graph.frag_idx_map[x.P:x.P+x.N].tolist()
        check(list(dict.fromkeys(mapping))==list(range(len(frags))),'native fragment order')
        clusters=[[a for a,k in enumerate(mapping) if k==j] for j in range(len(frags))]
        single=[a[0] for a in clusters if len(a)==1 and m.GetAtomWithIdx(a[0]).GetAtomicNum()==6]
        if mode=='C':
            check(all(mapping[ca]==mapping[cb] for ca,_,_,cb in ix['ca']),'unbound beta')
            check_frame_stats=check_frame(x,i)
            r['native']=check_frame_stats
            check(all(name(ls[j])=='CA' and res(ls[j])=='GLY' or m.GetAtomWithIdx(j).IsInRing()
                      for j in single),'unnecessary isolated C')
        r.update(single_C=len(single),single_C_locations=[ls[j][12:27] for j in single],
                 single_heavy=sum(len(v)==1 for v in clusters),amide_count=len(ix['amides']),
                 CA_count=len(ix['ca']),all_cuts=x.ix['all_cuts'])
        # Each 1-3 observation is indexed by its generating cut and endpoint.
        pairs=[]
        for a,b in x.ix['all_cuts']:
            for u,v in [(a,b),(b,a)]:
                pairs.extend([peer.GetIdx(),v] for peer in m.GetAtomWithIdx(u).GetNeighbors() if peer.GetIdx()!=v)
        check(all(mapping[a]!=mapping[b] for a,b in pairs),'1-3 should span fragments')
        x.ix['angle13']=pairs
        r['angle13_count']=len(pairs)
        x.key=key
        ex[mode]=x;d[mode]=r;caps[mode]=frags
    check(torch.equal(ex['B'].axes,ex['C'].axes) and torch.equal(ex['B'].origin,ex['C'].origin),'P0 frame changed')
    check(len(d['B']['ring_cuts'])==len(d['C']['ring_cuts'])+len(rules['protected_ring_CA_CB']),'macro cut accounting')
    torch.save((ex,d,caps),W/f'pair{i}.pt')
    return key

def vocabulary(caps):
    bank=torch.load(BANK,map_location='cpu',weights_only=True)
    del bank['920/C1CCCCCCCCC1']
    ms=[Chem.MolFromSmiles(k.split('/',1)[1]) for k in bank]
    check(len(ms)==2183 and np.load(STATIC)['feat'].shape==(2183,270),'dictionary')
    out={}
    for i,mode in enumerate(('nonisomeric','isomeric')):
        known={Chem.MolToSmiles(m,bool(i)) for m in ms}
        result={}
        for label,side in [('all',None),('backbone_hub',False),('distal',True)]:
            counts=Counter(x[i] for x in caps if side is None or side==x[2])
            missing=Counter({k:n for k,n in counts.items() if k not in known})
            result[label]=dict(n=counts.total(),hits=counts.total()-missing.total(),coverage=1-missing.total()/counts.total(),
                unique=len(counts),unique_hits=len(counts)-len(missing),missing=missing.most_common())
        out[mode]=result
    return out
