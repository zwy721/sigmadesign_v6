"""Full 16-process chain census, P3 identity rules and split isolation before CUDA."""
import safety as s
from safety import *
import audit_p3 as a
import torch,random,multiprocessing as mp
from collections import Counter
from rdkit import RDLogger
PF=D/'ProtFrag'
SHORT='pep_val_4_6'
SHORT_SEED=642041

def lengths(v):
    i,k,rec,lig,n=v
    p=PF/'pdbs'/(k+'.pdb')
    # Count distinct ATOM residues instead of assuming that the name spans the observed chain.
    with p.open('rb') as handle:
        data=handle.read().split(b'ENDMDL',1)[0]
    ch=ord(lig)
    residues={l[22:27] for l in data.splitlines() if l.startswith(b'ATOM  ') and l[21]==ch and l[16] in (32,65)}
    return len(residues)

def candidate(v):
    i,k,pr,lig,_=v
    try:
        r=a.identity((i,('train',[k,'ProtFrag',str(PF/'pdbs'/(k+'.pdb')),pr,lig,None,None])))
        r['pdb']=k[3:7].lower()
        return r
    except (Boundary,FloatingPointError,OSError):raise
    except Stop as e:
        if str(e).startswith(('incomplete deny key','empty receptor key')):return dict(id=k,drop='empty_chain_or_pocket')
        raise

def census(pool):
    roster=[]
    text=PF/'all.txt'
    for i,line in enumerate(text.read_text().splitlines()):
        k,pr,lig,_=line.split()
        m=re.fullmatch(r'pdb([A-Za-z0-9]{4})_(\d+)_(\d+)',k)
        check(m and len(lig)==1 and (pr,lig)==('R','L'),'ProtFrag id '+k)
        roster.append((i,k,pr,lig,int(m[3])-int(m[2])+1))
    check(len(roster)==70498,'ProtFrag count')
    unique=list({r[1]:r for r in roster}.values())
    nominal=Counter(v[-1] for v in roster)
    status('LENGTH_INDEX',nominal=nominal,unique=len(unique))
    counts=[]
    for n in pool.imap(lengths,unique,chunksize=32):
        counts.append(n)
        if len(counts)%10000==0:status('LENGTH_SCAN',done=len(counts))
    lookup={v[1]:n for v,n in zip(unique,counts,strict=True)}
    observed=Counter(lookup[v[1]] for v in roster)
    mismatches=sum(v[-1]!=lookup[v[1]] for v in roster)
    # Resolve incomplete records and end-index discrepancies via P0 residue extraction.
    raw=[v for v,n in zip(unique,counts,strict=True) if 4<=n<=6 or n!=v[-1]]
    random.Random(SHORT_SEED).shuffle(raw)
    status('LENGTHS',actual=observed,inconsistent=mismatches,inspect=len(raw))
    return raw,dict(manifest_sha256=sha(text),records=len(roster),unique=len(unique),
        inclusive_name_lengths=dict(sorted(nominal.items())),chain_lengths=dict(sorted(observed.items())),
        mismatches=mismatches,eligible_length=sum(observed[i] for i in (4,5,6)))

def audit():
    t=time.monotonic()
    s.PHASE='audit'
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU gate')
    hook=test_boundary()
    fixed(U1,SHA)
    torch.set_num_threads(1);RDLogger.DisableLog('rdApp.warning')
    old=read(archived('SPLIT_AUDIT.json'))
    for p,h in [('sets.json',old['set_digest']),('graphs.json',old['graph_digest'])]:fixed(P3W/p,h)
    sets,graphs=[read(P3W/name) for name in ('sets.json','graphs.json')]
    for p in ('audit_p3.py','p3core.py','fit.py','blind.py','analysis_p3.py'):archived('code/'+p)
    base=a.sources()
    sm=a.small()
    check(sm==old['sm'],'small molecule split parity')
    cache=W/'pep_cache'
    for folder in [cache,W/'blind',W/'audit_graphs']:folder.mkdir(exist_ok=True)
    pb=[k for k in sets['train'] if 4<=graphs[k]['aa']<=6]
    sel=[k for k in sets[a.VAL] if 4<=graphs[k]['aa']<=6]
    check(len(sel)==8 and len(pb)==sum(old['training_length_counts'][str(i)] for i in (4,5,6)),'P3 subset')
    want=set(pb)
    entries=[(i,v) for i,v in enumerate(a.registry()) if v[0]!='train' or v[1][0] in want]
    with mp.get_context('fork').Pool(16) as pool:
        raw,cnt=census(pool)
        cross=pool.map(a.identity,entries,chunksize=4)
        held=[r for r in cross if r['part']!='train']
        check(len(held)==310,'deny set')
        byid={r['id']:r for r in cross}
        keep=[byid[k] for k in pb];val=[byid[k] for k in sel]
        for r in keep+val:
            k=r['id'];g=graphs[k]
            check(g['source']==r['sha256'] and g['aa']==r['aa'] and not g['rings'] and
                  g['roundtrip']<1e-4 and g['path'].split('/')[0] in ('train','val'),'P3 graph '+k)
            fixed(P3W/g['path'],g['sha256'])
            r['graph']=g
        denied=a.values(held)
        check(not any(a.overlap(a.values(keep),denied).values()),'P3 train overlap')
        rows=pool.map(candidate,raw,chunksize=4)
        drops=Counter();reasons=Counter();clean=[]
        for r in rows:
            if 'drop' in r:drops[r['drop']]+=1;continue
            if not 4<=r['aa']<=6:drops['length']+=1;continue
            hits=a.blockers(r,denied)
            if hits:drops['leakage']+=1;reasons.update(hits);continue
            clean.append(r)
        built=pool.map(a.build,clean,chunksize=3)
        passed=[]
        for r,b in zip(clean,built,strict=True):
            if 'drop' in b:drops[b['drop']]+=1
            else:r['graph']=b;passed.append(r)
    check(sum(drops.values())+len(passed)==len(raw),'ProtFrag partition')
    prot=passed[:10000]
    # Prefer validation members unique on every key across the combined pool.
    candidates=prot+keep
    counts={k:Counter(r[k] for r in candidates) for k in a.KEYS}
    distinct=[r for r in prot if all(counts[k][r[k]]==1 for k in a.KEYS)]
    selected=distinct[:30]
    if len(selected)<30:
        for r in prot:
            if not a.blockers(r,a.values(selected)):selected.append(r)
            if len(selected)==30:break
    check(len(selected)==30,'insufficient ProtFrag validation')
    vkeys=a.values(selected)
    train=[r for r in candidates if not a.blockers(r,vkeys)]
    valid=selected+val
    trainkeys=a.values(train)
    exclusions={g:a.overlap(trainkeys,a.values([r for r in held if r['part']==g])) for g in ['valid',a.LN,a.NC,'CPSea']}
    exclusions[SHORT]=a.overlap(trainkeys,a.values(valid))
    exclusions['ProtFrag_val_to_external']=a.overlap(vkeys,denied)
    check(not any(any(v.values()) for v in exclusions.values()) and train,'split overlap')
    cache_index={}
    for r in train+valid:
        k=r['id'];g=r['graph'];pg=(r['entry'][1]=='ProtFrag')
        src=a.graph_path(r) if pg else P3W/g['path']
        dst=cache/(k+'.pt')
        shutil.copyfile(src,dst)
        fixed(dst,g['sha256'])
        check(k not in cache_index and not g['rings'] and g['roundtrip']<1e-4,'invalid graph')
        cache_index[k]=dict(g,path=str(dst.relative_to(W)),origin=r['entry'][1],pdb=r['pdb'],
                            pocket=r['pocket'],sequence=r['sequence'])
    short=[k for k in sets[a.LN] if 4<=graphs[k]['aa']<=6]
    mid=[k for k in sets[a.LN] if 7<=graphs[k]['aa']<=9]
    cyclic=[r for r in held if r['part']=='CPSea']
    cp=[r['id'] for r in cyclic if 5<=r['aa']<=9] or [r['id'] for r in sorted(cyclic,key=lambda r:r['aa'])[:6]]
    check(len(short)==21 and len(mid)==12 and len(cp)>0,'panel size')
    splits=dict(train=[r['id'] for r in train],pep_val_4_6=[r['id'] for r in valid],
                LNR_4_6=short,LNR_7_9=mid,CPSea_short=cp)
    write(W/'blind/records.json',{k:byid[k] for k in short+mid+cp})
    write(W/'sets.json',splits)
    write(W/'graphs.json',cache_index)
    cnt.update(estimated_cap=10000,inspected=len(raw),drops=dict(drops),overlapping_reasons=dict(reasons),
               passed=len(passed),used=len(prot),training=sum(r['entry'][1]=='ProtFrag' for r in train))
    check(not torch.cuda.is_initialized(),'audit CUDA')
    result=dict(passed=True,workers=16,device='CPU',official_access=False,hook_denials=hook,seed=SHORT_SEED,
        source_hashes=base,P3_manifest=P3HASH,sm=sm,ProtFrag=cnt,PepBench_candidates=len(pb),
        PepBench_training=len(train)-cnt['training'],extra_removals_for_validation=len(candidates)-len(train)-30,
        counts={k:len(v) for k,v in splits.items()},lengths=dict(Counter(r['aa'] for r in train)),
        validation=dict(protfrag_val_4_6=splits[SHORT][:30],pep_val_select_4_6=sel),
        intersections=exclusions,pocket=old['pocket'],sequence=old['sequence'],pdb='ProtFrag pdbXXXX_start_end uses XXXX',
        CPSea_id=old['CPSea_id'],external_counts=dict(Counter(r['part'] for r in held)),
        train_unique={k:len(v) for k,v in trainkeys.items()},max_roundtrip_A=max(g['roundtrip'] for g in cache_index.values()),
        train_cyclic=0,aa_4_6=True,cases=short[:3],panels={k:v for k,v in splits.items() if k!='train'},
        train_digest=digest(splits['train']),set_digest=sha(W/'sets.json'),graph_digest=sha(W/'graphs.json'),
        blind_digest=sha(W/'blind/records.json'),elapsed_seconds=time.monotonic()-t)
    write('SPLIT_AUDIT.json',result)
    status('CPU_PASS',counts=result['counts'],ProtFrag=cnt)
if __name__=='__main__':guard(audit)
