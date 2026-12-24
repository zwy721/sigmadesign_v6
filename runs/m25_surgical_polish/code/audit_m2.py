"""Validate frozen identity registries. No blind graphs or model outputs are opened."""
import safety as s
from safety import *
s.PHASE='audit'
from samples import AA,CAP,records,coord,res,residue_map,letters,name,group
from collections import Counter
from scipy.spatial import cKDTree
import multiprocessing as mp
import numpy as np

CODE=dict(zip(list(AA)[:20],'ARNDCQEGHILKMFPSTWYV'))
PARENT={'M3L':'LYS','HYP':'PRO','SEP':'SER'}
FIELDS=['pdb','sequence','parent_sequence','pocket']

def verify(root,h):
    mf=root/'ARTIFACTS.sha256'
    fixed(mf,h)
    for row in mf.read_text().splitlines():
        he,f=row.split()
        if f.startswith('code/') or f=='SPLIT_AUDIT.json':fixed(root/f,he)

def load_chain(k):
    meta=graphs.get(k)
    if k.startswith('pdb') and meta and meta['origin']=='ProtFrag':
        path=D/'ProtFrag/pdbs'/(k+'.pdb')
        pr,li='R','L'
    else:
        _,_,path,pr,li,*_=byid[k]['entry']
        path=Path(path)
    fixed(path,meta['source'] if meta else byid[k]['sha256'])
    atoms=records(path.read_text())
    ls=[a for a in atoms if a[21]==li and res(a) in AA.keys()|CAP]
    g=residue_map(ls)
    keys=letters(g)
    aa=[x[:3] for x in keys]
    check(digest(aa)==(meta or byid[k])['sequence'],'P5 sequence '+k)
    parent=[PARENT.get(x,x) for x in aa]
    if not meta:
        return ''.join(CODE[x] for x in parent) if aa==parent else None
    fixed(P5W/meta['path'],meta['sha256'])
    check(meta['n']==len(ls) and meta['aa']==len(keys) and meta['roundtrip']<1e-4 and not meta['rings'],'graph '+k)
    if k in smoke_pockets:
        ps=[a for a in atoms if a[21] in pr and res(a) in AA]
        mask=cKDTree(coord(ls)).query(coord(ps))[0]<=10.
        use={group(a) for a,b in zip(ps,mask) if b}
        pk=[a for a in ps if group(a) in use]
        check(len(pk)==meta['p'],'smoke protein')
        write(W/(k+'.pdb'),'\n'.join(pk)+'\nEND\n')
    return (k,dict(seq=''.join(CODE[x] for x in parent),index=[g[t] for t in keys],
                   parent_sequence=digest(parent),modified=aa!=parent))

def audit():
    global graphs,byid,smoke_pockets
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    status('AUDIT',blocked_canaries=test_boundary())
    for path,h in [(H,'759b4e92e84008ee84389834999b168ac6f31ae7cc5bbded6d871ea06a3bab3d'),
       (P3,P3HASH),(P4,'386e98cf85c0778502531845ab142ddf8a59767c637f133c3cca2bafbdc306aa'),
       (P5,'f5e41a0ed86d4811b922cd70c6a3941b3fb8a7444a8d4247633f8ecfabb863dc')]:
        verify(path,h)
    verify(M2ROOT,M2MF)
    fixed(INITIAL,HASH0)
    fixed(U1,SHA)
    fixed(P3W/'raw.json','283b9bb64e48c529ae1c62e744015a6f565c835b3d00282f8b8b75c0e876e914')
    byid={q['id']:q for q in read(P3W/'raw.json')}
    external=[r for r in byid.values() if r['part']!='train']
    a=read(P5/'SPLIT_AUDIT.json')
    check(Counter(x['part'] for x in external)==a['external_counts'],'external roster')
    for root in (P4,P5):
        fixed(root/'.work/sets.json',read(root/'SPLIT_AUDIT.json')['set_digest'])
    fixed(P5W/'graphs.json',a['graph_digest'])
    graphs=read(P5W/'graphs.json')
    pool=read(P5W/'sets.json')['train']
    p4=read(P4W/'sets.json')
    val=p4['pep_val_4_6']
    check(len(val)==38 and len(pool)==28211 and digest(pool)==a['train_digest'],'base roster')
    smoke_pockets=set(p4['train'][:5])
    candidates=[q['id'] for q in external if q['part']=='LNR_test' and 4<=q['aa']<=6
                 and q['id'] not in a['panels']['LNR_4_6']]
    smoke=[(k,seq) for k in candidates if (seq:=load_chain(k))][:5]
    check(len(smoke)==5,'need five off-panel LNR sequences')
    status('IDENTITY_VERIFY',pool=len(pool),smoke=[k for k,_ in smoke])
    with mp.get_context('fork').Pool(16) as workers:
        data=dict(workers.imap(load_chain,sorted(set(pool+val)),chunksize=32))
    write(W/'chains.json',data)
    for k,v in data.items():graphs[k]['parent_sequence']=v['parent_sequence']
    denied={part:[r for r in external if r['part']==part] for part in a['external_counts']}
    denied['P4_validation']=[graphs[k] for k in val]
    sets={part:{f:{r[f] for r in rs if r[f]} for f in FIELDS} for part,rs in denied.items()}
    def conflicts(keys):
        return {part:{f:len({graphs[k][f] for k in keys}&d) for f,d in items.items()}
                for part,items in sets.items()}
    rejected=[k for k in pool if any(graphs[k][f] in d for vs in sets.values() for f,d in vs.items())]
    train=sorted(set(pool)-set(rejected))
    c=conflicts(train)
    check(not any(any(v.values()) for v in c.values()),'training leakage')
    check(set(k for k in train if graphs[k]['aa']<=6)==set(p4['train']),'P4 identity')
    check(set(train)>=smoke_pockets,'smoke pocket split')
    bins=[[k for k in train if lo<=graphs[k]['aa']<=hi] for lo,hi in [(4,6),(7,9),(10,12)]]
    write(W/'sets.json',dict(bins=bins,val=val,train=train,rejected=rejected,
          smoke=list(zip(sorted(smoke_pockets),smoke)),pool=pool))
    status('PEPTIDE_SPLIT',bins=list(map(len,bins)),rejected=len(rejected))
    sm=small_audit()
    check(sm==read(H/'SPLIT_AUDIT.json'),'U1 roster or GEOM mismatch')
    info=dict(passed=True,official_access=False,sm=sm,geom_digest=sm['geom_digest'],U1_SHA256=SHA,
        external_counts=a['external_counts'],CPSea_id=a['CPSea_id'],before=conflicts(pool),after=c,
        nominal=len(pool),val=len(val),train=len(train),lengths=list(map(len,bins)),novelty_bank=len(pool),
        source=Counter(graphs[k]['origin'] for k in train),modified_parents=sum(data[k]['modified'] for k in train),
        rejected_by_length=Counter(graphs[k]['aa'] for k in rejected),rejected_sha=digest(rejected),
        smoke_sequences_excluded_from_LNR_test=[k for k,_ in smoke],smoke_pockets='P4 train only',
        registry=sha(P3W/'raw.json'),graphs=a['graph_digest'],sets=sha(W/'sets.json'),chains=sha(W/'chains.json'))
    fixed(M1_ROOT/'SPLIT_AUDIT.json','7fa88b4883d4fa73bad1f74f0ad1ad083276fe4a4c28092c91a9bea333422b47')
    check(json.loads(json.dumps(info))==read(M1_ROOT/'SPLIT_AUDIT.json') and info['lengths']==[1176,12332,14340],'M1 audit drift')
    check(json.loads(json.dumps(info))==read(M2ROOT/'SPLIT_AUDIT.json'),'M2 input drift')
    rows=[json.loads(r) for r in (M2ROOT/'VAL_CURVES.jsonl').read_text().splitlines()]
    row,=[r for r in rows if r.get('sha256')==HASH0]
    check(row['eligible'] and row['arm']=='Arm2_Balanced' and row['joint_step']==14000,'not selected base')
    groups={o:[k for k in val if graphs[k]['origin']==o] for o in info['source']}
    check(len(groups['pepbench'])==8 and len(groups['ProtFrag'])==30 and
          info['source']==dict(pepbench=2485,ProtFrag=25363),'domain sizes')
    info.update(val_domains=groups,base=HASH0,passed_M2_selection_gates=True,
        by_length={o:[sum(graphs[k]['origin']==o for k in ids) for ids in bins] for o in groups})
    write('SPLIT_AUDIT.json',info)
    status('AUDIT_PASS',train=len(train),validation=len(val),sm=sm['kept'])
if __name__=='__main__':guard(audit)
