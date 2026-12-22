"""No model or GPU in this phase. Raw rosters precede chemistry eligibility."""
import safety as s
from safety import *
import multiprocessing as mp, random, collections
from collections import Counter
from unittest.mock import patch
import torch, numpy as np
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from samples import records,coord,letters,residue_map,group,res,name,AA,CAP,unpack,sample
import cleave
from prepare_p2 import select
from integrity import check_frame
from sigmadock.chem.processing import get_global_protein_graph,get_atom_features,get_bond_features

PEP='pep_val_heldout'
VAL='pep_val_select'
LN='LNR_test'
NC='LNR_NCAA'
CP='CPSea_zeroshot'
HIST='CPSea_P0_P2'
KEYS=('pdb','pocket','sequence','shape','parent_sequence')
BINS=[(4,6),(7,9),(10,12)]
EXTRA={'3ask':('A','P'),'3v7d':('B','E'),'5gr9':('B','C')}

def sources():
    files={}
    for root,pinsha in [(O,'c05e1bfc7174bf549b8516e4ff63916828a53891a2647723364408152dfd5076'),
        (I,'881cce99f6bb7957740d7911710343bd7b1d7382648ad612b7a95458fa5e6caa'),
        (P2,'b7ba839e2bf12fe2ac10b4697db34f230d6942a39f76f03d56b1c9a28809043e'),
        (H,'759b4e92e84008ee84389834999b168ac6f31ae7cc5bbded6d871ea06a3bab3d')]:
        mf=root/'ARTIFACTS.sha256'
        fixed(mf,pinsha)
        for line in mf.read_text().splitlines():
            h,f=line.split()
            if f.startswith('code/') or f in ('CONFIG.json','SPLIT_AUDIT.json'):fixed(root/f,h)
        files[root.name]=pinsha
    for p,h in [(U1,SHA),(T,'e1caed968c2cd2d651c1912751474e5a1ee2b03a1100a4e9eeefcbf332936297'),
      (BANK,'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05'),
      (STATIC,'a6772ac95667dfa4a4341c8d62b405d1b3cbe21d8a69d366493c748aee7ec499'),
      (CACHE72/'pools.pt','96e84afb9f7132dcdbf2950a48006bce7007d2ff2fd66bfbcfa453b2f47d07ed'),
      (GEOM/'cd_linker_bare.sqlite','39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df'),
      (GEOM/'cd_deco_clean.sqlite','7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a')]:
        fixed(p,h);files[p.name]=h
    shutil.copytree(CACHE71/'igso_cache',W/'igso',dirs_exist_ok=True)
    return files
def small():
    ref=read(H/'SPLIT_AUDIT.json')
    rows=roster()
    check(ref['kept']==dict(train=52925,val_select=3821,test_dev=30),'U1 roster')
    with db(GEOM/'cd_deco_clean.sqlite') as dc:
        for r in rows['test_dev']:
            uid=dc.execute('SELECT uid FROM examples WHERE split=? AND id=?',(r['original'],r['id'])).fetchone()
            if uid:r['uid']=uid[0]
    for k,v in rows.items():
        check(len(v)==ref['kept'][k] and digest(v)==ref['digests'][k],'U1 digest '+k)
    keys=['pocket','parent','identity','inchi14','scaffold']
    stats={i+'__'+j:{k:len({q[k] for q in rows[i]}&{q[k] for q in rows[j]}) for k in keys}
           for i,j in itertools.combinations(('train','val_select','test_dev'),2)}
    check(stats==ref['overlap'] and not any(any(d.values()) for d in stats.values()),'CD leakage')
    return dict(kept=ref['kept'],digests=ref['digests'],overlap=stats,official_access=False,
                validation_digest=digest(rows['val_select'][:128]))
def registry():
    entries=[];seen=set()
    for source,table,n,part in [('pepbench','train',4157,'train'),('pepbench','valid',114,'valid'),('LNR','test',93,LN)]:
        lines=(D/source/(table+'.txt')).read_text().splitlines()
        check(len(lines)==n,'source count')
        for line in lines:
            k,r,l,_=line.split()
            check(k not in seen and re.fullmatch('[0-9a-zA-Z_]+',k),'duplicate/malformed roster key')
            seen.add(k)
            entries.append([part,[k,source,str(D/source/'pdbs'/(k+'.pdb')),r,l,None,None]])
    for k,(r,l) in EXTRA.items():
        check(k not in seen,'NCAA part of test')
        entries.append([NC,[k,'LNR',str(D/'LNR/pdbs'/(k+'.pdb')),r,l,None,None]])
    files,inventory=unpack()
    check(len(files)==100,'CPSea archive')
    p2=read(P2/'.work/roster.json')[-10:]
    for i,p in enumerate(files,1):
        k=f'CP{i:02d}'
        if i<=10:check(p2[i-1][0]==k and Path(p2[i-1][2]).name==p.name,'P2 archive order')
        entries.append(['CPSea',[k,'CPSea',str(p),'R','L',None,None]])
    return entries

def identity(job):
    i,(part,entry)=job
    k,src,path,r,l,_,_=entry
    text=Path(path).read_text()
    atoms=records(text)
    ls=[a for a in atoms if a[21]==l and res(a) in AA.keys()|CAP]
    prot=[a for a in atoms if a[21] in r and res(a) in AA]
    g=residue_map(ls)
    keys=letters(g)
    check(len(keys) and ls and prot,'incomplete deny key '+k)
    near=cKDTree(coord(ls)).query(coord(prot))[0]<=10.
    residues={group(a) for a,v in zip(prot,near) if v}
    pocket=[a for a in prot if group(a) in residues]
    check(bool(pocket),'empty receptor key '+k)
    atom_names=[(res(a),name(a),a[76:78].strip()) for a in pocket]
    xyz=coord(pocket)
    precise=digest(sorted([list(tag)+p for tag,p in zip(atom_names,xyz.tolist())]))
    # Additional distance fingerprint is invariant to rigid motion and PDB record order.
    dd=np.sort(np.rint(pdist(xyz)*100).astype('<i4'))
    shape=digest([sorted(atom_names),hashlib.sha256(dd.tobytes()).hexdigest()])
    seq=[v[:3] for v in keys]
    parent=[{'M3L':'LYS','HYP':'PRO','SEP':'SER'}.get(v,v) for v in seq]
    pdb=k[-4:].lower() if src!='CPSea' else None
    entry[5]=len(keys)
    fwd=all({'N','CA','C','O'}<=set(g[v]) for v in keys)
    bad=sorted({res(a) for a in atoms if a[21]==l and a.startswith('ATOM  ') and res(a) not in AA.keys()|CAP})
    return dict(i=i,id=k,part=part,entry=entry,pdb=pdb,af_id=Path(path).name.split('_')[0] if not pdb else None,
             sha256=sha(Path(path)),pocket=precise,shape=shape,sequence=digest(seq),parent_sequence=digest(parent),
             aa=len(keys),complete=fwd,nonstandard=bad,n_pocket=len(pocket))

class Reject(Exception):pass
def require(ok,reason):
    if not ok:raise Reject(reason)
def build(row):
    k,i=row['id'],row['i']
    stage='RDKit'
    try:
        require(row['complete'],'incomplete_backbone')
        require(not row['nonstandard'],'unmapped_residue')
        meta,ls,m,pr,ix=sample(row['entry'])
        require(meta['sha256']==row['sha256'] and meta['N_prot']==row['n_pocket'] and
                digest(meta['sequence'])==row['sequence'],'source_mismatch')
        require(not meta['missing_heavy'],'missing_heavy')
        require(all(m.GetAtomWithIdx(v[0]).GetChiralTag() for v in ix['ca']),'CA_tag')
        require(all(np.linalg.norm(coord(ls)[a]-coord(ls)[b])<1.7 for a,b in ix['CN']),'backbone_break')
        if row['part']=='train':require(not meta['closed'],'cyclic_train')
        if row['part']=='CPSea':require(meta['closed'],'not_cyclic')
        stage='feature_range'
        for mol in (m,pr):
            require(not cleave.bounds([get_atom_features(a) for a in mol.GetAtoms()],'atom')['invalid'],'atom_range')
            require(not cleave.bounds([get_bond_features(b) for b in mol.GetBonds()],'edge')['invalid'],'bond_range')
        stage='protein_graph'
        g=get_global_protein_graph(pr,pdb=meta['file'],distance_cutoff=15.)
        stage='Bplus'
        cuts,rules=select(m,ls,ix)
        with patch.object(cleave,'select_b',lambda *args:cuts):
            x,detail,_=cleave.strategy(m,ls,ix,g,meta,'B',i)
        require(not detail['amide_cut'] and not detail['backbone_CN_cut'] and not detail['tag_loss'],'amide_or_tag_loss')
        require(not any(t['invalid'] for t in detail['bounds'].values()),'graph_range')
        require(not (row['part']=='train' and (x.ix['closure'] or x.ix['ring_cuts'])),'cyclic_train')
        x.key=k
        x.ix['angle13']=[[j.GetIdx(),v] for a,b in x.ix['all_cuts'] for u,v in [(a,b),(b,a)]
                         for j in m.GetAtomWithIdx(u).GetNeighbors() if j.GetIdx()!=v]
        stage='roundtrip'
        native=check_frame(x,i)
        err=max(native['native_roundtrip_A'],detail['roundtrip']['max_A'])
        require(err<1e-4 and native['CA_flips']==0,'roundtrip')
        require(torch.isfinite(x.graph.ref_pos).all(),'invalid_coordinates')
        stage='write'
        save=graph_path(row)
        tmp=save.with_suffix('.part')
        torch.save(x,tmp);tmp.replace(save)
        return dict(aa=x.aa,n=x.N,p=x.P,frag=detail['n_frag'],roundtrip=err,ca=len(ix['ca']),
                    rings=len(x.ix['ring_cuts']),sha256=sha(save))
    except (Boundary,FloatingPointError,OSError,MemoryError,ImportError,NameError,TypeError):raise
    except Reject as e:return dict(drop=str(e))
    except (Stop,RuntimeError,ValueError,AssertionError,IndexError,KeyError) as e:
        if stage=='write':raise
        detail=str(e)[:180]
        if 'roundtrip' in detail:stage='roundtrip'
        if re.search(r'\bnan\b|\binf\b|nonfinite',detail,re.I):raise FloatingPointError(detail)
        return dict(drop=stage,why=detail)

def graph_path(r):return W/'audit_graphs'/(r['id']+'.pt')
def values(rows):return {key:{r[key] for r in rows if r[key]} for key in KEYS}
def overlap(a,b):return {k:len(a[k]&b[k]) for k in KEYS}
def blockers(a,pool):return [k for k in KEYS if a[k] and a[k] in pool[k]]
def subset(rows,ext):
    rng=random.Random(RUN)
    counts={k:Counter(r[k] for r in rows if r[k]) for k in KEYS}
    free=[r for r in rows if not blockers(r,ext) and all(counts[k][r[k]]==1 for k in KEYS)]
    rng.shuffle(free)
    selected=[];strata=[]
    for a,b in BINS:
        pick=[r for r in free if a<=r['aa']<=b]
        selected+=pick[:8]
        strata.append(dict(aa=[a,b],candidates=len(pick),n=min(8,len(pick))))
    if len(selected)<24:selected+=[r for r in free if r not in selected][:24-len(selected)]
    check(len(selected)==24,'insufficient isolated validation candidates')
    return selected,[r for r in rows if r not in selected],strata
def length_ok(r):
    n=r['aa']
    return ((5<=n<=14 or r['id']=='CP07') if r['part']=='CPSea' else 4<=n<=12)
def parallel(pool,fn,items,stage):
    result=[]
    for i,v in enumerate(pool.imap(fn,items,chunksize=4),1):
        result.append(v)
        if i%400==0 or i==len(items):status(stage,n=i,total=len(items))
    return result
def main():
    s.PHASE='audit'
    check(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    ntest=test_boundary()
    torch.set_num_threads(1)
    RDLogger.DisableLog('rdApp.warning')
    base=sources()
    sm=small()
    entries=registry()
    (W/'audit_graphs').mkdir(exist_ok=True)
    for sub in ['train','val','blind']:(W/sub).mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(12) as pool:
        raw=parallel(pool,identity,list(enumerate(entries)),'IDENTITIES')
        write(W/'raw.json',raw)
        denysets={g:values([r for r in raw if r['part']==g]) for g in ['valid',LN,NC,'CPSea']}
        denyall=values([r for r in raw if r['part']!='train'])
        selected=[];removed=Counter()
        for r in raw:
            if r['part']=='train':
                r['conflict']=blockers(r,denyall)
                removed.update(r['conflict'])
            if not length_ok(r):r['drop']='length'
            elif r.get('conflict'):r['drop']='leakage'
            else:selected.append(r)
        built=parallel(pool,build,selected,'BPLUS_GRAPHS')
        for r,b in zip(selected,built,strict=True):
            if 'drop' in b:r.update(b)
            else:r['graph']=b
    write(W/'audit_details.json',raw)
    ok={g:[r for r in raw if r['part']==g and 'graph' in r] for g in ['train','valid',LN,NC,'CPSea']}
    val,hold,strata=subset(ok['valid'],values([r for r in raw if r['part'] not in ('train','valid')]))
    pool=ok['CPSea']
    cp=[r for r in pool if r['id']!='CP07'][:20]
    history=pool[:20]
    check([r['id'] for r in history[:10]]==[f'CP{i:02d}' for i in range(1,11)] and
          len(cp)==len(history)==20 and all(5<=r['aa']<=14 for r in cp) and
          len(ok[NC])==3 and len(hold)>0 and len(ok[LN])>0 and len(ok['train'])>=16,'panel size')
    groups={'train':ok['train'],VAL:val,PEP:hold,LN:ok[LN],NC:ok[NC],CP:cp,HIST:history}
    trainkeys=values(ok['train'])
    intersections={g:overlap(trainkeys,v) for g,v in denysets.items()}
    val_intersections={g:overlap(values(val),values(rows)) for g,rows in list(groups.items())[2:]}
    check(not any(any(v.values()) for v in [*intersections.values(),*val_intersections.values()]),'nonzero split overlap')
    check(all(not r['graph']['rings'] for r in ok['train']),'train cycles')
    summary={}
    for part,group0 in ok.items():
        allrows=[r for r in raw if r['part']==part]
        dropped=Counter(r['drop'] for r in allrows if 'drop' in r)
        summary[part]=dict(raw=len(allrows),admitted=len(group0),drops=dict(dropped),
            raw_roster_sha=digest([[r['id'],r['sha256']] for r in allrows]))
        check(len(allrows)==sum(dropped.values())+len(group0),'partition')
    split={g:[r['id'] for r in rows] for g,rows in groups.items()}
    blind=set(itertools.chain.from_iterable(split[g] for g in [PEP,LN,NC,CP,HIST]))
    manifest={}
    for r in raw:
        k=r['id']
        if not (k in blind or r in val or r['part']=='train' and 'graph' in r):continue
        sub='blind' if k in blind else 'val' if r in val else 'train'
        fname=sub+'/'+k+'.pt'
        graph_path(r).replace(W/fname)
        manifest[k]=dict(r['graph'],path=fname,source=r['sha256'])
    check(len(manifest)==len(blind)+24+len(ok['train']),'cache layout')
    write(W/'graphs.json',manifest)
    lists={k:v for k,v in split.items() if k!='train'}
    write(W/'sets.json',split)
    write(W/'blind/sources.json',{r['id']:r['entry'] for r in raw if r['id'] in blind})
    audit=dict(passed=True,hook_denials=ntest,device='CPU',official_access=False,source_hashes=base,
        raw_inputs_only_before_lock='identity, eligibility, split, graph construction; no model or blind outcomes',
        sm=sm,pep=summary,train_key_hits_all_lengths=dict(removed),train_intersection_raw=intersections,
        validation_intersection=val_intersections,heldout_shared_keys={a+'__'+b:overlap(values(groups[a]),values(groups[b]))
                for a,b in itertools.combinations([PEP,LN,NC,CP],2)},
        pocket='10 A whole residues, sorted heavy atom residue/name/element/coordinates; also pair distances at 0.01 A',
        sequence='exact ordered P0 3-letter codes, plus parent equivalents for M3L, HYP and SEP',
        CPSea_id='AF models have accessions, no four-character PDB IDs. Pocket and sequence checked for all 100.',
        CP07='15 aa diagnostic only, omitted from primary 20',cp_intersection=len(set(split[CP])&set(split[HIST])),
        seed=RUN,validation_strata=strata,groups=lists,group_counts={k:len(v) for k,v in split.items()},
        train_id_digest=digest(split['train']),graph_digest=sha(W/'graphs.json'),set_digest=sha(W/'sets.json'),
        max_roundtrip_A=max(r['roundtrip'] for r in manifest.values()),train_cyclic=0,
        training_length_counts=dict(Counter(str(r['aa']) for r in ok['train'])),
        eval_cases=[split[g][0] for g in [PEP,LN,CP]],case_rule='First eligible in published list/archive order')
    check(not torch.cuda.is_initialized() and audit['cp_intersection']==19,'CPU/pre-registration')
    write('SPLIT_AUDIT.json',audit)
    status('AUDIT_PASS',counts=audit['group_counts'])
if __name__=='__main__':guard(main)
