"""Stage 0. Project only exclusion identifiers and split metadata. No test-dev payload."""
from base4 import *
from collections import Counter, defaultdict
import csv,gzip,re,reader,io
from rdkit import Chem,rdBase
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
rdBase.DisableLog('rdApp.warning')
T=D/'runs/v6_1_decoration'
L=Path(os.environ['SIGMADESIGN_LIBRARY'])
SEED=20261218
COLUMNS='id original pocket parent identity inchi14 scaffold n target pdb'.split()

def write_csv(name,xs):
    with (R/name).open('wb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as gz,io.TextIOWrapper(gz,encoding='utf8') as wf:
        w=csv.DictWriter(wf,fieldnames=list(xs[0]),lineterminator='\n')
        w.writeheader();w.writerows(xs)

def ids(sm):
    m=Chem.MolFromSmiles(sm)
    Chem.RemoveStereochemistry(m)
    ik=inchi.MolToInchiKey(m)[:14]
    assert len(ik)==14
    return ik,MurckoScaffoldSmiles(mol=m,includeChirality=False)
def target(p):
    return Path(p).parts[0].split('_')[0:2],Path(p).name.split('_')[0].lower()
def protein(p):
    parts,pdb=target(p)
    return '_'.join(parts).upper(),pdb
def tagged(s):return hashlib.sha256(s.encode('utf8')).hexdigest()

def exclusions():
    path=OFF/'test_manifest.csv'
    assert sha(path)==read(OFF/'TEST_LOCK.json')['files']['test_manifest.csv']
    with path.open() as f:
        fixed=[(r['canonical'],r['scaffold'],protein(r['pocket'])) for r in csv.DictReader(f)]
    # Extract only the pre-existing name/value field, without deserializing plans or opening reference structures.
    index=V/'experiments/2026-12/12/library_label_fix/runs/test_plans.json'
    with index.open('rb') as f:
        hx=[h.decode() for line in f for h in re.findall(rb'"psha"\s*:\s*"([0-9a-f]{64})"',line)]
    if len(hx)!=100 or len(fixed)!=100:raise Blocked('Incomplete exclusion metadata')
    db=reader.connect(V/'runs/crossdocked2020/data/test','official')
    known=dict(db.execute("SELECT id,json_extract(record,'$.inputs.pocket_sha256') FROM examples WHERE ok=1"))
    assert all(hx[i]==h for i,h in known.items())
    db.close()
    m=[ids(s) for s,sc,_ in fixed]
    assert all(tagged(sc or '<acyclic>')[:24]==short for (_,sc),(_,short,_) in zip(m,fixed))
    return dict(pocket=set(hx),identity={tagged(x[0]) for x in fixed},inchi14={x[0] for x in m},scaffold={tagged(x[1]) for x in m},
                target={x[2][0] for x in fixed},pdb={x[2][1] for x in fixed})

def summary(items):
    n=len(items);pairs=Counter((x['pocket'],x['identity']) for x in items)
    return dict(rows=n,unique={k:len({x[k] for x in items}) for k in ('pocket','identity','inchi14','scaffold','target','pdb')},
                pocket_parent=len(pairs),duplicate_rows=n-len(pairs),repeated_pairs=sum(c>1 for c in pairs.values()),
                N=dict(sorted(Counter(x['n'] for x in items).items())))
def domains(xs):
    return {k:{x[k] for x in xs} for k in ('pocket','identity','inchi14','scaffold','target','pdb')}
def overlap(a,b):return {k:len(v&b[k]) for k,v in a.items() if k in b}
def metadata():
    assert sha(T/'pairs.csv')=='d30cd82b2d9576c344964a0a301ccd8ff116ab06f445e6c87a8f71fd1877f090'
    assert sha(T/'parents.csv')=='c4eab83cfaa6385448939f840d3cc279ab4989b19aef1cdccb8a4aa4bb77d300'
    ledger=L/'replay_inputs/library_r1/pairs.jsonl.gz'
    assert sha(ledger)==read(L/'manifest.json')['files']['replay_inputs/library_r1/pairs.jsonl.gz']
    with gzip.open(ledger) as f:
        names={x['pair_id']:(x['graph_id'],*protein(x['pocket'])) for x in map(json.loads,f)}
    with (T/'parents.csv').open() as f:
        parents={int(x['graph']):x['canonical'] for x in csv.DictReader(f)}
    fps={k:ids(s) for k,s in parents.items()}
    with (T/'pairs.csv').open() as f:
        pairs={int(x['id']):(int(x['graph']),x['pocket_sha256']) for x in csv.DictReader(f)}
    return names,parents,fps,pairs
def reference(xs,parents):
    options=defaultdict(dict)
    for x in xs:
        options[x['pocket']].setdefault(x['identity'],x)
    return {h:min(d.values(),key=lambda x:digest(SEED,h,parents[x['parent']])) for h,d in options.items()}
def band(n):return 0 if n<=3 else 1 if n<=6 else 2
def initial():
    config=dict(version='v6-4a.1',split_seed=SEED,case_seeds=[14317,28109,46703],hash='SHA256(compact JSON array utf8)',
        parent='sealed canonical isomeric SMILES; additionally exclude InChIKey14 hits against official and from GEOM',
        reference='dedup canonical, take lowest record id then minimum SHA256([seed,pocket_sha256,canonical])',
        split='Use original unseen val if >=80 pockets and >=300 rows. Else move ceil(10% train pockets) sorted by SHA(seed,holdout,pocket) once.',
        bands=[[2,3],[4,6],[7,10]],sampling='first ten per band by SHA(seed,test,band,pocket); fill deficit by global SHA(seed,fill,pocket)',
        donor='exclude same SHA, known target and receptor PDB; minimize squared log ratios of real node count and radius of gyration, then SHA(20261218,donor,h,donor). Use same split.',
        target='first two fields of CrossDocked directory, PDB stem. No sequence identity inference.',
        N=[2,10],M=2183,BOS=2183,EOS=2184,PAD=2185,EOS_class=2183,ignore=-100,
        order='-heavy atoms, -CD train count, id',geom_K=5,layout_limit=250000,
        random_streams=dict(split=SEED,frame='sha256(stable pocket id)',transform=642000,probe_init=642001,
        formal_init=642002,geom_init=642003,cd_batches=642004,cd_drop=642005,geom_batches=642006,
        probe_model=642007,A_model=642008,GEOM_model=642009,B_model=642010,bootstrap=642011,
        proposal='hash(pocket,seed,proposal,retry)',backend='v5 per-task streams with target id and fixed seed',smoke=642013),
        time=1.0,precision='FP32, no TF32/AMP, deterministic',effective_batch=16,dim=256,heads=8,ffn=1024,encoder_layers=2,decoder_layers=4,dropout=.1,
        huber=.1,p_drop=.05,wd=1e-4,clip=1,optimizer='AdamW, cosine inclusive endpoints',
        stages={'EqV2':[8000,2000,3e-4,1e-6],'GeomOnly':[8000,2000,3e-4,1e-6],'Proposer_A':[20000,2000,3e-4,1e-6],
                'GEOM':[20000,2000,3e-4,1e-5],'Proposer_B':[15000,1500,1e-4,1e-6]},
        metric='sequence avg NLL (EOS included) then record mean by pair, parent mean by pocket, pocket mean. Earlier checkpoint on exact tie.',
        choice='Real macro NLL min, abs difference <=1e-6 then higher Donor-Real then GeomOnly for probe; A for formal',
        temperatures=[.75,.90,1.0],top_p=.9,retries=8,temperature_order=['max witness first','min heavy MAE','max bag diversity','min abs(T-1)'],
        bootstrap=2000,novelty='key multiset, InChIKey14, nonstereo Murcko including one empty sentinel; molecular similarity Morgan r=2 2048 nonstereo',
        inputs='all nodes with h, x, entity, residue; real-only centroid, log count, descending centered singular values/sqrt(n) in A, Rg in A, densities among real atoms excluding self; assigned to all nodes; train z-scores',
        engines=['gnina','smina','vina'],cases='first successful new decoration by fixed test order and seed, unique pocket, at most 8')
    write('CONFIG.json',config)

def run():
    assert all(x['match'] for x in read('INPUT_LOCK.json').values())
    initial()
    state('0','仅用元数据切分口袋并固定参考父体')
    excl=exclusions()
    names,parents,fp,pairs=metadata()
    db=reader.connect(B,'cd_linker_bare')
    raw={'train':[],'val':[]};clean={'train':[],'val':[]};why={'train':Counter(),'val':Counter()}
    for i,s,g,sc,n in db.execute('SELECT id,split,parent,scaffold,n FROM examples ORDER BY id'):
        a,h=pairs[i];p,t,pdb=names[i];ik,msc=fp[g]
        assert a==p==g and msc==sc and len(h)==64
        x=dict(zip(COLUMNS,(i,s,h,g,tagged(parents[g]),ik,tagged(sc),n,t,pdb)))
        raw[s].append(x)
        hits=[k for k in ('pocket','identity','inchi14') if x[k] in excl[k]]
        if n>10:hits.append('N>10')
        if n<2:hits.append('N<2')
        if hits:why[s].update(hits)
        else:clean[s].append(x)
    db.close()
    audit=dict(sources={s:summary(v) for s,v in raw.items()},clean={s:summary(v) for s,v in clean.items()},
        exclusions={k:len(v) for k,v in excl.items()},exclusion_digest=digest({k:sorted(v) for k,v in excl.items()}),
        official_overlap_before={s:overlap(domains(xs),excl) for s,xs in raw.items()},filtered={s:dict(reasons_nonexclusive=why[s],
        removed=len(v)-len(clean[s]),rate=1-len(clean[s])/len(v)) for s,v in raw.items()},
        eligibility='CD linker cache already limited to full, non-quarantined legal single-bond trees with accepted fits. No target/pose read for test.',
        target='PDB + CrossDocked target group only; hashes do not establish distinct biological targets. Sequence alignment unavailable.')
    train=clean['train'];ps={x['pocket'] for x in train}
    candidates=[x for x in clean['val'] if x['pocket'] not in ps]
    audit['initial_candidate']=summary(candidates)
    def sufficient(v):return len(v)>=300 and len({x['pocket'] for x in v})>=80
    hold=set()
    if not sufficient(candidates):
        hold=set(sorted(ps,key=lambda h:digest(SEED,'holdout',h))[:(len(ps)+9)//10])
        candidates.extend(x for x in train if x['pocket'] in hold)
        train=[x for x in train if x['pocket'] not in hold]
    audit.update(moved=len(hold),candidate=summary(candidates))
    write('POCKET_SPLIT_AUDIT.json',audit)
    if not sufficient(candidates):raise Blocked('Candidate pool below 80 unique pockets or 300 pairs')
    refs=reference(candidates,parents)
    cells=[sorted([h for h,x in refs.items() if band(x['n'])==j],key=lambda h:digest(SEED,'test',j,h)) for j in range(3)]
    if not all(cells):raise Blocked('Missing N stratum')
    select=[h for cell in cells for h in cell[:10]]
    select+=sorted(set(refs)-set(select),key=lambda h:digest(SEED,'fill',h))[:30-len(select)]
    if len(set(select))!=30:raise Blocked('Missing test pockets')
    chosen=set(select)
    data=dict(train=train,val_select=[x for x in candidates if x['pocket'] not in chosen],test_dev=[x for x in candidates if x['pocket'] in chosen])
    dom={s:domains(xs) for s,xs in data.items()}
    audit['overlap']={a+'__'+b:overlap(dom[a],dom[b]) for a in dom for b in dom if a<b}
    assert all(x['pocket']==0 for x in audit['overlap'].values())
    audit['official_overlap']={s:overlap(d,excl) for s,d in dom.items()}
    assert all(not v[k] for v in audit['official_overlap'].values() for k in ['pocket','identity','inchi14'])
    test=[refs[h] for h in select]
    audit.update(final={k:summary(v) for k,v in data.items()},test_reference=summary(test),candidate_bands=list(map(len,cells)),
                 test_bands=[sum(band(x['n'])==i for x in test) for i in range(3)],unused_seen_val=len(clean['val'])-sum(x['original']=='val' for x in candidates))
    for s,items in data.items():write_csv(s+'.csv.gz',items)
    write('TEST_REFERENCES.json',test)
    write_csv('val_references.csv.gz',[refs[h] for h in sorted(set(refs)-chosen)])
    files=[s+'.csv.gz' for s in data]+['TEST_REFERENCES.json','val_references.csv.gz']
    audit['digests']={n:sha(R/n) for n in files}
    write('POCKET_SPLIT_AUDIT.json',audit)
    # Only hashed exclusion identifiers required by the GEOM metadata filter.
    write('tmp/deny.json',{k:sorted(excl[k]) for k in ('inchi14','scaffold')})
    state('0','口袋成员与 30 个参考父体已锁定，测试特征仍封存',counts={k:len(v) for k,v in data.items()},bins=audit['test_bands'])
if __name__=='__main__':execute('0-split',run)
