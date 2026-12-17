from .common import *
from .chemistry import *
from collections import Counter
import pickle
from rdkit import rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

def fmt(m,i,j):
    v=m.GetAtomWithIdx(j)
    return ('=' if m.GetBondBetweenAtoms(i,j).GetBondType()==Chem.BondType.DOUBLE else '-')+v.GetSymbol()+('H'+(str(v.GetTotalNumHs()) if v.GetTotalNumHs()>1 else '') if v.GetTotalNumHs() else '')+('-' if v.GetFormalCharge()<0 else '')
def carbonyl(m,i,j,tauts):
    a=m.GetAtomWithIdx(i)
    amide=any(n.IsInRing() and n.GetAtomicNum()==7 for n in a.GetNeighbors())
    enol=any(t.GetBondBetweenAtoms(i,j).GetBondType()==Chem.BondType.SINGLE and t.GetAtomWithIdx(j).GetTotalNumHs() for t in tauts)
    ar=a.GetIsAromatic()
    # Diagnostic replacement of the carbonyl oxygen with two H. Never part of the lock.
    r=Chem.RWMol(m)
    v=r.GetAtomWithIdx(i)
    v.SetNumExplicitHs(a.GetTotalNumHs()+2)
    v.SetNoImplicit(True)
    r.RemoveAtom(j)
    before=[u.GetIsAromatic() for u in m.GetAtoms() if u.GetIdx()!=j]
    with rdBase.BlockLogs(): err=Chem.SanitizeMol(r,catchErrors=True)
    change=bool(err) or before!=[u.GetIsAromatic() for u in r.GetAtoms()]
    return dict(aromatic=ar,lactam=amide,oxo_to_OH=enol,aromatic_change_or_invalid=change,risk=ar or change or enol or amide)

def audit():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    inv=read(A/'inventory.json')
    with (D/'tmp/catalog.pkl').open('rb') as fh: cat=pickle.load(fh)
    counts=Counter(v[1] for v in cat.values())
    freq=Counter(); details=Counter(); stats=Counter();multi=Counter(); carb=[]; out=[]; errors=[]
    tally=defaultdict(Counter)
    ports=read(A/'port_tests.json')
    enum=rdMolStandardize.TautomerEnumerator()
    enum.SetMaxTautomers(256)
    for k,(m,c,pairs,src) in sorted(cat.items()):
        ring=m.GetRingInfo().NumRings()>0
        multiple=ring and counts[c]>1
        groups=defaultdict(list)
        tauts=None
        for i,j in pairs:
            a=m.GetAtomWithIdx(i)
            if not a.IsInRing():continue
            lab=fmt(m,i,j)
            groups[i].append(lab)
            if lab=='=O' and a.GetAtomicNum()==6:
                if tauts is None:tauts=enum.Enumerate(m)
                carb.append(dict(body=k,anchor=i,oxygen=j,**carbonyl(m,i,j,tauts)))
        st=Counter()
        for i,labs in groups.items():
            a=m.GetAtomWithIdx(i)
            sp3=a.GetHybridization()==SP3
            stereo=bool(int(a.GetChiralTag()))
            st['mod_atoms']+=len(labs)
            st['mod_sites']+=1
            st['sp3_sites']+=sp3
            st['sp3_stereo']+=sp3 and stereo
            st['sp3_gem']+=sp3 and len(labs)==2 and all(l.startswith('-') for l in labs)
            freq.update(labs)
            name='+'.join(sorted(labs))
            if len(labs)==2 and labs[0]==labs[1] and labs[0].startswith('-'):
                name='gem-'+{'-CH3':'Me'}.get(labs[0],labs[0][1:])+'2'
            details[(name,a.GetSymbol(),str(a.GetHybridization()),'chiral' if stereo else 'unspecified',int(a.GetIsAromatic()))]+=1
        st['ring_bodies']=int(ring)
        st['bodies']=1
        st['modified_bodies']=int(bool(groups))
        st['multi_body']=int(multiple)
        st['carbonyl_bodies']=int(any('=O' in l for l in groups.values()))
        st['stereo_bodies']=int(st['sp3_stereo']>0)
        st['gem_bodies']=int(st['sp3_gem']>0)
        stats.update(st)
        tally[c].update(st)
        rec=barekey=reason=''
        n=0
        if ring:
            try:
                b,e,_,_=strip(m,pairs)
                barekey=smi(b)
                n=sum(len(ls) for _,_,ls in e)
                rec=smi(restore(b,e))
                if rec!=smi(m):reason='canonical stereochemistry mismatch'
            except (ValueError,RuntimeError) as exc:reason=str(exc)
            if reason:errors.append(dict(body=k,reason=reason,restored=rec))
            if multiple:
                multi['checked']+=1
                multi['passed']+=int(not reason)
                multi['stripped']+=int(n>0)
                multi['stripped_ok']+=int(n>0 and not reason)
            # Force occupancy on each positive site independently (including gem).
            for anchor in set(i for i,j in pairs if child_id(m,i,j)):
                mb,labels,kept,mask=strip(m,pairs,{anchor})
                active={a for a,_,h,_ in sites(mb,mask) if h}
                ports['synthetic']=ports.get('synthetic',0)+1
                ports['failures']+=int(any(kept[i]==anchor for i in active|{a for a,_,_ in labels}))
        out.append(dict(body=k,core_id=c,source_row=src,ring=int(ring),multiple=int(multiple),mod_atoms=st['mod_atoms'],stripped=n,bare=barekey,restored=rec,excluded=reason))
    for s in ('-F','-Cl','-Br','-I','-CH3','-OH','-NH2','=O'):freq.setdefault(s,0)
    table(A/'modifications.csv',[dict(label=k,atoms=v,share=v/stats['mod_atoms']) for k,v in freq.most_common()])
    top=[dict(label=k,anchor=a,hybridization=h,stereo=s,aromatic=ar,sites=n,share=n/stats['mod_sites']) for (k,a,h,s,ar),n in details.most_common()]
    table(A/'top30.csv',top[:30])
    table(A/'all_site_types.csv',top)
    table(A/'carbonyl.csv',carb)
    table(A/'bodies.csv',out)
    table(A/'cores.csv',[dict(core_id=k,**{c:v[c] for c in stats}) for k,v in sorted(tally.items())])
    table(A/'exceptions.csv',errors,['body','reason','restored'])
    rates=rows(A/'candidate_rates.csv')
    lock=dict(version='v6-1',id_to_label=LABELS,label_to_id={k:i for i,k in enumerate(LABELS)},
        anchor='uncharged ring C/N SP2 or SP3, no occupied port',source='r7.2 declared terminal mods only, neutral single bond, no isotope',
        retained=['=O (all)','=S','=NH','=CH2','charged or rare groups','-Br and -I absent','-SH','occupied port','non-ring'],
        sp3='two H positions on CH2 ordered by + and - normal of increasing neighbor indices, separate labels; tag parity retained for 2D roundtrip',
        candidate_rates=rates,qualification='official train only, exclude canonical test parents; >=99% exact per class',
        exceptions=[r['body'] for r in errors],chemistry_sha256=sha(D/'sigmadesign6/chemistry.py'))
    write(A/'VOCAB_LOCK.json',lock)
    rate=multi['passed']/multi['checked']
    carbon=dict(total=len(carb),**{p:sum(bool(r[p]) for r in carb) for p in list(carb[0])[3:]})
    ok=(multi['checked']==stats['multi_body'] and rate>=.995 and ports['failures']==0 and ports['ring_port_atoms']>0
        and all(float(r['rate'])>=.99 for r in rates))
    result=dict(pass_gate=ok,rate=rate,multi_ring_cores=sum(v['multi_body']>0 for v in tally.values()),multi=multi,ports=ports,
        stats=stats,carbonyl=carbon,lock_sha256=sha(A/'VOCAB_LOCK.json'),date=now())
    write(A/'GATE0.json',result)
    print(result)
    if not ok:raise SystemExit('Gate 0 未通过')
if __name__=='__main__': audit()
