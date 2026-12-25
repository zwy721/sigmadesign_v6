"""Materialize only the fixed M2.5 diagnostic panel after locking both arms."""
import safety as s
from blind_data import *
from device_m2 import preflight,setup
from metadata import recmeta,STD

def lock26():
    preflight(blind=True)
    d=read(LOCK)
    fixed(R/'GATE0_M26.json',d['gate'])
    fixed(R/'CONFIG.json',d['config'])
    check(read('GATE0_M26.json')['passed'] and d['frozen_unchanged'] and d['init']==HASH0,'gate')
    for item in d['arms']:
        fixed(WEIGHT if item['arm']==d['winner']['arm'] else W/'best_m26_runnerup.pt',item['sha256'])
    fixed(M25/'ARTIFACTS.sha256',M25MF)
    return d

def plan26():
    keys=panels()['LNR']
    plan=read(P5/'SPLIT_AUDIT.json')['panels']
    long=plan['LNR_7_9']+plan['LNR_10_12']
    sm=list(dict.fromkeys(j['pocket'] for j in jobs()))[:10]
    check(len(set(keys+long))==48 and len(keys)==21 and len(long)==27 and len(sm)==10,'panel definition')
    return keys,long,sm

def cropped(c):
    lines=[r for r in c.prot.splitlines() if r.startswith(('ATOM  ','HETATM'))]
    ref={int(l[6:11]):l for l in lines}
    rows=[];serial=np.asarray(c.p['atom_ids'])
    for index,lab in enumerate(dict.fromkeys(c.labels)):
        js=np.flatnonzero(np.array(c.labels)==lab)
        if '@' in lab:
            atoms={k:int(j) for j,k in zip(js,['N','CA','C','O']+['side'+str(i) for i in range(len(js))])}
        else:
            atoms={name(ref[int(serial[j])]):int(j) for j in js}
        check(len(atoms)==len(js) and 'CA' in atoms,'SM label mapping')
        rows.append(dict(atoms=atoms,side=[j for key,j in atoms.items() if key not in ['N','CA','C','O','OXT']],
               index=index if '@' in lab else int(lab[5:9]),chain='@' if '@' in lab else lab[4],
               aa=STD.index(lab[:3]) if lab[:3] in STD else 20))
    return rows

def prepare():
    d=lock26()
    keys,long,sm=plan26()
    meta=read(P5W/'blind/records.json')
    root=W/'blind';root.mkdir(exist_ok=True)
    seqs={};files={};miss=Counter();maximum=0.;total=0
    for k in keys+long:
        case=pep_case(k)
        _,_,path,pr,li,*rest=meta[k]['entry']
        r,chains=recmeta(k,case.x,Path(path),pr,li,meta[k]['sha256'])
        seqs.update(chains)
        maximum=max(maximum,r['max_A']);total+=len(r['rows']);miss.update(r['fallback'])
        f=root/(k+'.json')
        pin(f,r);files[k]=sha(f)
    boxes,_=score.pockets()
    src=Source(test=True)
    for k in sm:
        c=cross_sm(src,k,boxes)
        rows=cropped(c)
        check(len(rows) and all('window' not in a for a in rows),'cropped null')
        f=root/(k+'.json')
        pin(f,dict(rows=rows));files[k]=sha(f)
    from embed import embed
    device,card=setup(2)
    now=time.monotonic()
    features=embed(device,seqs)
    pin(root/'manifest.json',dict(files=files,windows=features))
    e=read('ESM2_STATUS.json')
    if not isinstance(e['blind'],dict):
        e['blind']=dict(receptor_only=True,residues=total,covered=len(features),windows=len(seqs),
           coverage=len(features)/len(seqs),max_A=maximum,elapsed=time.monotonic()-now,
           fallback=miss,SM_cropped=10,inputs=sha(root/'manifest.json'),decision=sha(LOCK))
        write('ESM2_STATUS.json',e)
    fixed(root/'manifest.json',e['blind']['inputs'])
    status('HELDOUT_META',**e['blind'])
if __name__=='__main__':guard(prepare)
