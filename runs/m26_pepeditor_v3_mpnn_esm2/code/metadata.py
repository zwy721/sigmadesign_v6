"""Reconcile source receptor atoms with the frozen P5 graphs, and separate all ligand tokens before language modelling."""
import safety as s
from safety import *
import numpy as np,torch,multiprocessing as mp
from collections import Counter,defaultdict
from samples import records,AA,CAP,res,coord,name,group
from scipy.spatial import cKDTree
STD=list(AA)[:20]
PARENT={'M3L':'LYS','HYP':'PRO','SEP':'SER'}
CODE=dict(zip(STD,'ARNDCQEGHILKMFPSTWYV'))
def verified(root,filename):
    h,=[line.split()[0] for line in (root/'ARTIFACTS.sha256').read_text().splitlines() if line.split()[1]==filename]
    fixed(root/filename,h)
    return read(root/filename)

def audit():
    s.PHASE='audit'
    test_boundary()
    fixed(INITIAL,HASH0)
    fixed(M25/'ARTIFACTS.sha256',M25MF)
    a=verified(M25,'SPLIT_AUDIT.json')
    check(verified(M25,'DECISION_LOCK.json')['sha256']==HASH0,'M25 seal')
    for f in ['chains','sets','geom']:
        src=M25W/(f+'.json')
        if f=='geom':check(digest(read(src))==a['geom_digest'],'GEOM')
        else:fixed(src,a[f])
        if not (W/src.name).exists():shutil.copyfile(src,W/src.name)
        fixed(W/src.name,sha(src))
    shutil.copytree(CACHE71/'igso_cache',W/'igso',dirs_exist_ok=True)
    fixed(P5W/'graphs.json',a['graphs'])
    fixed(P3W/'raw.json',a['registry'])
    gs=read(P5W/'graphs.json');ss=read(W/'sets.json');chains=read(W/'chains.json')
    ext=[x for x in read(P3W/'raw.json') if x['part']!='train']
    for k,r in chains.items():gs[k]['parent_sequence']=r['parent_sequence']
    val=ss['val'];train=ss['train']
    check(len(set(train))==27848 and len(set(val))==38 and not set(train)&set(val),'split size')
    check(Counter(gs[k]['origin'] for k in train)==dict(pepbench=2485,ProtFrag=25363) and
          Counter(gs[k]['origin'] for k in val)==dict(pepbench=8,ProtFrag=30),'split domains')
    check(set(sum(ss['bins'],[]))==set(train) and list(map(len,ss['bins']))==[1176,12332,14340],'bins')
    after={}
    for part in a['after']:
        other=[gs[k] for k in val] if part=='P4_validation' else [x for x in ext if x['part']==part]
        check(bool(other),'missing exclusion group')
        after[part]={f:len({gs[k][f] for k in train}&{x[f] for x in other if x[f]}) for f in a['after'][part]}
    check(after==a['after'] and not any(sum(v.values()) for v in after.values()),'overlap')
    p5=read(P5/'SPLIT_AUDIT.json')['panels']
    check(set(p5['LNR_4_6']+p5['LNR_7_9']+p5['LNR_10_12'])==set(p5['LNR_test']) and len(set(p5['LNR_test']))==48,'LNR audit')
    a.update(init=HASH0,m25_split_sha=sha(M25/'SPLIT_AUDIT.json'),after=after,lnr={k:len(v) for k,v in p5.items() if k.startswith('LNR')})
    pin('SPLIT_AUDIT.json',a)
    status('SPLIT_PASS',train=a['source'],val=a['val'],lnr=a['lnr'])
    return gs,train+val
def recmeta(k,x,path,pr,li,source):
    fixed(path,source)
    atoms=records(path.read_text())
    check(li not in pr,'chain overlap')
    lig=[r for r in atoms if r[21]==li and res(r) in AA.keys()|CAP]
    prot=[r for r in atoms if r[21] in pr and res(r) in AA]
    use={group(r) for r,d in zip(prot,cKDTree(coord(lig)).query(coord(prot))[0]) if d<=10.}
    pk=[r for r in prot if group(r) in use]
    check(x.P==len(pk) and len(lig)==x.N,'pocket count '+k)
    world=(x.graph.ref_pos[:x.P].double()@x.axes.double().T+x.origin.double()).numpy()
    err=float(abs(world-coord(pk)).max())
    check(err<1e-4,'atom mismatch '+k+' '+str(err))
    chains=defaultdict(dict)
    for r in prot:
        chain=r[21]
        chains[chain].setdefault(group(r),len(chains[chain]))
    idx=defaultdict(dict)
    for i,r in enumerate(pk):idx[group(r)][name(r)]=i
    seqs={};windows={};gaps=0
    for ch,full in chains.items():
        indices=[full[r] for r in idx if r[4]==ch]
        if not indices:continue
        check(ch in pr and ch!=li,'ligand chain')
        seq=''.join(CODE[PARENT.get(r[:3],r[:3])] for r in full)
        cid=hashlib.sha256(seq.encode()).hexdigest()
        nums=[int(r[5:9]) for r in full if r[5:9].strip().lstrip('-').isdigit()]
        gaps+=sum(b-a>1 for a,b in zip(nums,nums[1:]))
        missing=indices.copy()
        while missing:
            mid=int(np.median(missing)) if max(missing)-min(missing)<1022 else missing[len(missing)//2]
            start=max(0,min(mid-511,len(seq)-1022))
            window=seq[start:start+1022]
            key=hashlib.sha256(window.encode()).hexdigest()
            seqs[key]=window
            covered=[j for j in missing if start<=j<start+len(window)]
            check(covered,'empty mapping')
            for j in covered:windows[ch,j]=(key,j-start,cid,len(seq),start)
            missing=[j for j in missing if j not in covered]
    rows=[];fallback=Counter()
    for r,atoms in idx.items():
        ch=r[4];j=chains[ch][r]
        hs,off,cid,size,start=windows[ch,j]
        aa=PARENT.get(r[:3],r[:3])
        check(seqs[hs][off]==CODE[aa],'residue map')
        for a in ['N','CA','C','O','CB']:
            if a not in atoms:fallback[a]+=1
        side=[i for a,i in atoms.items() if a not in ('N','CA','C','O','OXT')]
        rows.append(dict(chain=ch,index=j,id=r,aa=STD.index(aa),atoms=atoms,side=side,
                         window=hs,offset=off,chain_hash=cid,size=size,start=start))
    return dict(rows=rows,max_A=err,p=x.P,gaps=gaps,fallback=dict(fallback)),seqs
def item(k):
    g=gs[k]
    if g['origin']=='ProtFrag':path,pr,li=D/'ProtFrag/pdbs'/(k+'.pdb'),'R','L'
    else:_,_,path,pr,li,*_=raw[k]['entry']
    f=P5W/g['path']
    fixed(f,g['sha256'])
    x=torch.load(f,map_location='cpu',weights_only=False)
    result,seqs=recmeta(k,x,Path(path),pr,li,g['source'])
    f=W/'meta'/(k+'.json')
    write(f,result)
    return k,result['max_A'],result['p'],len(result['rows']),result['fallback'],seqs,sha(f),result['gaps'],{v['chain_hash']:v['size'] for v in result['rows']}
def prepare():
    global gs,raw
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    gs,keys=audit()
    raw={r['id']:r for r in read(P3W/'raw.json')}
    (W/'meta').mkdir(exist_ok=True)
    seqs={};files={};full={};largest=0;count=0;nprot=0;gaps=0;miss=Counter()
    with mp.get_context('fork').Pool(16) as pool:
        for i,(k,err,p,n,fallback,chains,h,g,hashes) in enumerate(pool.imap(item,keys,chunksize=12),1):
            seqs.update(chains);largest=max(largest,err);count+=n;nprot+=p;miss.update(fallback);gaps+=g
            full.update(hashes);files[k]=h
            if i%2500==0:status('ALIGN',n=i,max_A=largest,windows=len(seqs))
    check(len(files)==27886 and largest<1e-4,'coverage')
    pin(W/'sequences.json',seqs);pin(W/'meta_hashes.json',files)
    stat=dict(complexes=len(files),residues=count,atoms=nprot,max_abs_A=largest,fallback=miss,full_chains=len(full),
          long_chains=sum(n>1022 for n in full.values()),numbering_gaps=gaps,windows=len(seqs),seq=sha(W/'sequences.json'),
          files=sha(W/'meta_hashes.json'),policy='Complete observed PDB receptor chains only. No peptide tokens, no gap filling. Median pocket index, additional windows as needed.')
    pin('RECEPTORS.json',stat)
    status('METADATA_READY',**stat)
if __name__=='__main__':guard(prepare)
