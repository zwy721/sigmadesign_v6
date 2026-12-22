"""Read-only reconstruction of P0 and P1. Only optional B side-chain cuts may contract."""
from safety import *
from coarse import parts,build,vocabulary
from samples import sample,name,res
from audit import entries,dist
from integrity import check_frame
from edges_p2 import static_check,CUTOFF,SCALE
from itertools import combinations
from unittest.mock import patch
from collections import Counter
from rdkit import Chem
from sigmadock.chem.processing import get_global_protein_graph
import torch,cleave,shutil,multiprocessing as mp

def select(m,ls,ix):
    B=set(cleave.select_b(m,ls,ix))
    ab=set()
    backbone=set()
    mandatory=set()
    pairs={b.GetIdx():cleave.edge(b) for b in m.GetBonds()}
    for i in B:
        b=m.GetBondWithIdx(i)
        names={name(ls[j]) for j in pairs[i]}
        if names=={'CA','CB'}:ab.add(i)
        if names in ({'CA','C'},{'N','CA'}):backbone.add(i)
        if b.IsInRing():mandatory.add(i)
    mandatory|=ab|backbone
    feats=[set(r) for r in m.GetRingInfo().AtomRings() if len(r)<8]
    for smiles in ('[P](~O)(~O)(~O)~O','[C](~N)(~N)~N','[N+;X4]','[C](=O)-[N]','[C](=O)-[O]'):
        feats.extend(set(p) for p in m.GetSubstructMatches(Chem.MolFromSmarts(smiles)) if
                     all(name(ls[j]) not in ('CA','N','C','O','OXT') for j in p))
    optional=set()
    for block in parts(m,mandatory):
        if any(name(ls[j]) in ('CA','N','C','O','OXT') for j in block):continue
        cand=sorted(i for i in B-mandatory if pairs[i][0] in block)
        motifs=[f for f in feats if f<=block]
        if not motifs:continue
        best=None
        for size in range(len(cand),0,-1):
            for cut in combinations(cand,size):
                groups=[v for v in parts(m,mandatory|set(cut)) if v<=block]
                if len(groups)!=size+1 or min(map(len,groups))<2:continue
                if not all(any(f<=v for v in groups) for f in motifs):continue
                exposed={j for v in groups if any(f<=v for f in motifs) for j in v}
                if not all(set(pairs[i])&exposed for i in cut):continue
                score=(sum(v==f for v in groups for f in motifs),-sum(len(v)**2 for v in groups))
                if best is None or score>best[0]:best=(score,cut)
            if best is not None:
                optional.update(best[1])
                break
    out=mandatory|optional
    reasons=Counter()
    for ca,n,c,cb in ix['ca']:
        b=m.GetBondBetweenAtoms(ca,cb)
        if b.GetIdx() not in ab:
            reasons['small_ring' if any(b.GetIdx() in r and len(r)<8 for r in m.GetRingInfo().BondRings())
                    else 'terminal' if m.GetAtomWithIdx(cb).GetDegree()==1 else 'B_not_rotatable']+=1
    return sorted(out),dict(phi_psi=len(backbone),CA_CB=len(ab),CA_CB_retained=dict(reasons),
                            mandatory=len(mandatory),optional=len(optional),merged=len(B-out))

def assemble(a):
    i,entry,source,ref,prior=a
    key=build((i,entry,source,ref))
    ex,row,caps=torch.load(W/f'pair{i}.pt',map_location='cpu',weights_only=False)
    check(row==prior,'P1 graph audit '+key)
    meta,ls,m,prot,ix=sample(entry)
    cuts,rules=select(m,ls,ix)
    g=get_global_protein_graph(prot,pdb=meta['file'],distance_cutoff=15.)
    with patch.object(cleave,'select_b',lambda *args:cuts):
        x,r,frags=cleave.strategy(m,ls,ix,g,meta,'B',i)
    check(not any(v['invalid'] for v in r['bounds'].values()),'B+ feature bounds')
    check(r['ring_cuts']==row['B']['ring_cuts'] and r['closure']==row['B']['closure'],'lost ring edge')
    check(torch.equal(x.axes,ex['B'].axes) and torch.equal(x.origin,ex['B'].origin),'world frame')
    check(not r['amide_cut'] and not r['backbone_CN_cut'] and not r['tag_loss'],'amide or chirality changed')
    x.key=key
    x.ix['angle13']=[[j.GetIdx(),v] for a,b in x.ix['all_cuts'] for u,v in [(a,b),(b,a)]
                     for j in m.GetAtomWithIdx(u).GetNeighbors() if j.GetIdx()!=v]
    r.update(amide_count=len(ix['amides']),CA_count=len(ix['ca']),native=check_frame(x,i),
             all_cuts=x.ix['all_cuts'],angle13_count=len(x.ix['angle13']))
    caps['Bplus']=frags
    ex['Bplus']=x
    out=dict(id=key,rules=rules,aa=meta['aa'],N_lig=x.N,N_prot=x.P)
    for s,v in ex.items():
        t=r if s=='Bplus' else row[s]
        clusters=Counter(v.graph.frag_idx_map[v.P:v.P+v.N].tolist())
        ids=v.graph.frag_idx_map[v.P:v.P+v.N].tolist()
        singles=[a for a in range(v.N) if clusters[ids[a]]==1 and m.GetAtomWithIdx(a).GetAtomicNum()==6]
        ca=sum(name(ls[a])=='CA' for a in singles)
        check(all(ids[u]!=ids[w] for u,w in v.ix['angle13']),'1-3 assignment')
        if s!='Bplus':check(len(singles)==t['single_C'],'singleton drift')
        out[s]={k:t[k] for k in ('n_frag','graph_edges','graph_nodes','ring_cuts','closure','all_cuts',
              'amide_count','amide_cut','CA_count','angle13_count')}
        out[s].update(single_C=len(singles),singleton_CA=ca,singleton_side=len(singles)-ca,
             singleton_atoms=[ls[a][12:27].strip() for a in singles],spatial=static_check(v,m))
        if s=='Bplus':out[s]['native']=r['native']
    check(out['Bplus']['singleton_CA']==out['B']['singleton_CA'],'lost CA hub')
    torch.save((ex,out,caps),W/f'pair{i}.pt')
    return key

def main():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    dig=verify_inputs()
    cfg=read(I/'CONFIG.json')
    old=read(I/'CLEAVAGE_C_AUDIT.json')
    d=read(O/'DATA_AUDIT.json')
    b=read(O/'CLEAVAGE_AUDIT.json')
    roster=entries(d)
    check([e[0] for e in roster]==cfg['ids'] and len(roster)==30,'P1 cohort')
    write(W/'roster.json',roster)
    with mp.get_context('fork').Pool(6) as pool:
        for k in pool.imap_unordered(assemble,[(i,e,d['rows'][i],b['rows'][i],old['rows'][i]) for i,e in enumerate(roster)]):
            status('AUDIT',id=k)
    rows=[];data={};caps={k:[] for k in ('B','Bplus','C')}
    for i,k in enumerate(cfg['ids']):
        ex,row,cs=torch.load(W/f'pair{i}.pt',map_location='cpu',weights_only=False)
        data[k]=ex;rows.append(row)
        for s in caps:caps[s]+=cs[s]
    summaries={}
    for s in caps:
        v=[r[s] for r in rows]
        def count(key):return sum(t[key] for t in v)
        t=dict(n_frag=dist([t['n_frag'] for t in v]),graph_edges=dist([t['graph_edges'] for t in v]),
               total=count('n_frag'),single_C=count('single_C'),single_fraction=count('single_C')/count('n_frag'),
               singleton_CA=count('singleton_CA'),singleton_side=count('singleton_side'),
               ring_cuts=sum(len(t['ring_cuts']) for t in v),opened=sum(bool(t['ring_cuts']) for t in v),
               closure=sum(len(t['closure']) for t in v),amides=count('amide_count'),amide_cut=count('amide_cut'),
               CA_count=count('CA_count'),edge10=dist([u['spatial']['directed'] for u in v]),
               edge10_max_neighbors=max(u['spatial']['max_neighbours'] for u in v),vocab=vocabulary(caps[s]))
        if s!='Bplus':check(t['vocab']==readback(old['summary'][s]['vocab']),'vocab drift')
        summaries[s]=t
    q=summaries['Bplus']
    n=[r['Bplus']['native'] for r in rows]
    q.update(phi_psi=sum(r['rules']['phi_psi'] for r in rows),CA_CB=sum(r['rules']['CA_CB'] for r in rows),
             CA_CB_retained=sum((Counter(r['rules']['CA_CB_retained']) for r in rows),Counter()),
             flips=sum(r['CA_flips'] for r in n),max_roundtrip_A=max(r['native_roundtrip_A'] for r in n),
             max_ring_A=max(r['native_max_ring_err_A'] or 0 for r in n))
    check([q[k] for k in ('phi_psi','CA_CB','ring_cuts','opened','closure','amides','amide_cut','CA_count','flips')]
             ==[593,250,311,12,12,338,0,293,0],'B+ integrity')
    check(max(q['max_roundtrip_A'],q['max_ring_A'])<1e-4,'B+ inverse')
    torch.save(data,W/'graphs.pt')
    shutil.copytree(K/'v7_1b_deco_v2_probe/igso_cache',W/'igso',dirs_exist_ok=True)
    write('CLEAVAGE_BPLUS_AUDIT.json',dict(passed=True,summary=summaries,rows=rows))
    conf={k:cfg[k] for k in ('ids','train','stress','cases','grid','seed','seeds','optimizer','steps','batch','lr','wd',
            'min_lr','cosine_steps','ema','clip','loss','monitors','precision','tf32','amp','A3','acceptance')}
    conf.update(inputs=dig,graph_sha=sha(W/'graphs.pt'),arms=MODES,eval_steps=[0,600,1200],
        cpu_sha=sha(R/'CLEAVAGE_BPLUS_AUDIT.json'),alpha=cfg['calibration']['alpha'],
        spatial=dict(inter_fragments=10,ligand_ligand_interactions=[False,True,True],cutoff_fragment_interactions_A=CUTOFF,
        dimensional_scale=SCALE,internal_radius=CUTOFF/SCALE,cutoff_complex_interactions_A=4.,original_fragment_cutoff_A=-1,
        upstream_radial_rmax_A=4.,p2_radial_rmax_A=CUTOFF,exclude='dummies, virtual, masked, same fragment, different batch, all covalent and existing directed pairs',
        normalization='independent type 10 softmax + bias-free residual on existing SO(2) attention; independent RNG',
        projection='8 radial net.6.weight tensors, sequential gradient test on discarded clone'))
    write(W/'plan.json',conf)
    status('CPU_PASS',**{k:v for k,v in q.items() if k!='vocab'})
def readback(v):
    for m in v.values():
        for group in m.values():group['missing']=[tuple(q) for q in group['missing']]
    return v
if __name__=='__main__':main()
