"""No native ligand, model, reference evaluation, or outcome tables in this process."""
from safety import *
from physics import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import subprocess as sp,time,re,math,importlib.metadata
from posebusters import PoseBusters
from posebusters.modules.identity import check_identity
from posebusters.modules.distance_geometry import check_geometry
from posebusters.modules.intermolecular_distance import check_intermolecular_distance
from posebusters.tools.loading import safe_load_mol
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
check(not os.environ['CUDA_VISIBLE_DEVICES'] and importlib.metadata.version('posebusters')=='0.6.5','CPU PB')
from flat import flat
GATE=read(BL/'plan.json')
IDS=read(BL/'ids.json')
CONFIG=PoseBusters(config='redock').config
GEOM_PARAMS,=[m['parameters'] for m in CONFIG['modules'] if m['function']=='distance_geometry']
PROTEIN_PARAMS,=[m['parameters'] for m in CONFIG['modules'] if m.get('rename_suffix')=='_protein' and m['function']=='intermolecular_distance']

def folder(k,s,a):
    check(k in IDS and s in range(40) and a in ('base','repel'),'blind path')
    return BL/'rank'/a/k/str(s)
def rank(E,p):return -E*p**4 if E<0 else -E-1000.*(1.-p**4)

def commands(cmd):
    res=sp.run([BIN/cmd[0],*cmd[1:]],text=True,capture_output=True,timeout=240)
    if res.returncode:raise RuntimeError(str(cmd)+' '+res.stderr+res.stdout[-300:])
    return res.stdout

def energy(text):
    value=float(re.search(r'Estimated Free Energy of Binding\s*:\s*([-+.\d]+)',text)[1])
    check(math.isfinite(value),'energy')
    return value

def heavy(path):
    lines=[l for l in path.read_text().splitlines() if l.startswith(('HETATM','ATOM')) and l.split()[-1] not in ('HD','HS','H')]
    keys=[(int(l[6:11]),l.split()[-1]) for l in lines]
    xyz=np.array([[float(l[i:i+8]) for i in (30,38,46)] for l in lines])
    check(len(set(keys))==len(keys) and np.isfinite(xyz).all(),'PDBQT')
    return keys,xyz

@lru_cache(4)
def receptor(k):
    path=protein(k)
    fixed(path,GATE['receptors'][k]['protein_sha256'])
    fixed(rec(k),GATE['receptors'][k]['pdbqt'])
    mol=safe_load_mol(path,**CONFIG['loading']['mol_cond'])
    het=read(BL/'het'/(k+'.json'))
    check(digest(het)==GATE['receptors'][k]['het_sha256'] and mol is not None,'cofactors')
    return mol,het

def flags(k,sdf,top):
    check(top.GetNumConformers()==0,'template coordinates')
    m=Chem.MolFromMolBlock(sdf.read_text(),sanitize=False,removeHs=False)
    stereo=check_identity(Chem.Mol(m),top,'w')['results'].get('stereo_tetrahedral',False)
    geo=check_geometry(Chem.Mol(m),**GEOM_PARAMS)['results']
    prot,het=receptor(k)
    ok=check_intermolecular_distance(m,prot,**PROTEIN_PARAMS)['results']['no_clashes']
    f=[int(bool(x)) for x in (stereo,geo['bond_lengths_within_bounds'],geo['bond_angles_within_bounds'],geo['no_internal_clash'],ok)]
    f+=pb7_extra(m.GetConformer().GetPositions(),[a.GetAtomicNum() for a in m.GetAtoms()],het,GATE['intermolecular_distance'])
    return f+flat(m)
def record(k,s,a,path,E,top):
    f=flags(k,path,top)
    p5,p7,p10=sum(f[:5])/5.,sum(f[:7])/7.,sum(f)/10.
    return dict(id=k,seed=s,source=a,sha=sha(path),energy=E,p5=p5,p7=p7,p10=p10,flags=f,score5=rank(E,p5),score10=rank(E,p10),
                old5=-E*p5**4,old7=-E*p7**4,score=rank(E,p7))

def work(job):
    k,s,a=job
    root=pred(k,s,a)
    h=read(root/'pred.json')['sha']
    sdf=root/'pred.sdf'
    fixed(sdf,h)
    d=folder(k,s,a)
    d.mkdir(parents=True,exist_ok=True)
    dst=d/'blind.json'
    legacy=BL/'legacy'/k/f'{s}.pdbqt' if s<20 and a=='base' else None
    if dst.exists() and legacy and sha(d/'pred.pdbqt')!=sha(legacy):
        check(not (SEAL/(k+'.json')).exists(),'sealed immutable')
        if not (d/'first_attempt.json').exists():write(d/'first_attempt.json',read(dst))
        dst.rename(d/'superseded.json')
    if dst.exists():
        doc=read(dst)
        check(doc['raw']['sha']==h,'stale')
        fixed(d/'min.sdf',doc['min']['sha'])
        return
    fixed(loc(k,s)/'lig.bin',read(loc(k,s)/'meta.json')['lig'])
    ref=Chem.Mol((loc(k,s)/'lig.bin').read_bytes())
    ref.RemoveAllConformers()
    m=Chem.MolFromMolBlock(sdf.read_text(),sanitize=False,removeHs=False)
    check(m.GetNumAtoms()==m.GetNumHeavyAtoms(),'heavy input')
    q=d/'pred.pdbqt'
    if legacy:
        fixed(legacy,LEGACY[f'{k}/{s}']['pdbqt'])
        shutil.copyfile(legacy,q)
    else:commands(['obabel',sdf,'-O',q,'-h'])
    tags,xyz=heavy(q)
    src=m.GetConformer().GetPositions()
    dist=np.linalg.norm(src[:,None]-xyz[None],axis=2)
    perm=dist.argmin(1)
    err=float(dist.min(1).max())
    check(len(perm)==len(xyz)==len(set(perm)) and err<1.e-3 and ((dist<1.e-3).sum(1)==1).all(),'bijection '+str(job))
    tool=['vina','--receptor',rec(k),'--ligand',q,'--scoring','vinardo','--cpu','1','--seed','1']
    raw=record(k,s,a,sdf,energy(commands(tool+['--score_only','--autobox'])),ref)
    out=d/'min.pdbqt'
    write(d/'perm.json',dict(perm=perm.tolist(),tags=tags,sdf=h,pdbqt=sha(q),max_error=err))
    even=False
    try:commands(tool+['--local_only','--autobox','--out',out])
    except RuntimeError as exc:
        if 'outside the grid box' not in str(exc):raise
        even=True
        commands(tool+['--local_only','--autobox','--force_even_voxels','--out',out])
    newtags,coords=heavy(out)
    check(tags==newtags,'changed min atom order')
    mini=Chem.Mol(m)
    mini.GetConformer().SetPositions(coords[perm])
    orig=Chem.MolToInchiKey(m)
    recovery=None
    if orig and orig!=Chem.MolToInchiKey(mini):
        # Identity-only recovery. Neither energy improvement nor evaluation decides reuse.
        from rigid_tree import reroot,restore_precision
        alt=d/'reroot.pdbqt'
        rounded=Chem.Mol(m)
        rounded.GetConformer().SetPositions(xyz[perm])
        if Chem.MolToInchiKey(rounded)!=orig:
            method='restore original SDF precision for local input'
            restore_precision(src,perm,q,alt)
        else:
            method='stereocentre root'
            check(reroot(m,perm,q,alt),'InChIKey (cannot re-root) '+str(job))
        recovery=dict(method=method,failed_sha=sha(out),failed_key=Chem.MolToInchiKey(mini),original_input=sha(q))
        out.replace(d/'rejected_min.pdbqt')
        tags,xyz=heavy(alt)
        dist=np.linalg.norm(src[:,None]-xyz[None],axis=2)
        perm=dist.argmin(1)
        err=float(dist.min(1).max())
        check(len(perm)==len(xyz)==len(set(perm)) and err<.001 and ((dist<.001).sum(1)==1).all(),'reroot mapping')
        tool=[alt if i==q else i for i in tool]
        q=alt
        recovery['local_input_energy']=energy(commands(tool+['--score_only','--autobox']))
        if method=='stereocentre root':check(recovery['local_input_energy']==raw['energy'],'reroot score drift')
        write(d/'perm.json',dict(perm=perm.tolist(),tags=tags,sdf=h,pdbqt=sha(q),max_error=err,recovery=recovery))
        commands(tool+['--local_only','--autobox','--out',out])
        newtags,coords=heavy(out)
        check(tags==newtags,'reroot ordering')
        mini=Chem.Mol(m)
        mini.GetConformer().SetPositions(coords[perm])
    check(orig and orig==Chem.MolToInchiKey(mini),'InChIKey '+str(job))
    with Chem.SDWriter(str(d/'min.sdf')) as w:w.write(mini)
    back=Chem.MolFromMolBlock((d/'min.sdf').read_text(),sanitize=False,removeHs=False)
    check(np.max(np.abs(back.GetConformer().GetPositions()-coords[perm]))<1.e-5,'writeback')
    if recovery:check(Chem.MolToInchiKey(back)==orig,'recovered serialized identity')
    mini_E=energy(commands([out if i==q else i for i in tool]+['--score_only','--autobox']))
    relaxed=record(k,s,a,d/'min.sdf',mini_E,ref)
    write(dst,dict(raw=raw,min=relaxed,even_voxels=even,identity_recovery=recovery,orig_key=orig,min_key=Chem.MolToInchiKey(mini),error=err,perm_sha=sha(d/'perm.json')))

def select(rows):
    def top(a,n,key):
        return max([rows[a,s] for s in range(n)],key=lambda x:x[key])
    picks={'Arm0':top('base',20,'old5'),'Base_N20_PB5_monotone':top('base',20,'score5'),
        'Arm1a':top('base',20,'score'),'Arm1b':top('base',20,'score10'),
        'Base_N40_PB7':top('base',40,'score'),'Base_N40_PB10':top('base',40,'score10')}
    guards={}
    for n,arm in [(20,'Arm2'),(40,'Arm3')]:
        for k,label in [(7,arm+'_PB7'),(10,arm)]:
            key='score' if k==7 else 'score10'
            a,b=[max(rows[src,s][f'p{k}'] for s in range(n)) for src in ('base','repel')]
            guards[label]=dict(max_base=a,max_repel=b,rollback=b<a)
            picks[label+'_pure']=top('repel',n,key)
            picks[label]=top('base' if b<a else 'repel',n,key)
    return dict(picks=picks,guards=guards)
def seal(k):
    records={(a,s):read(folder(k,s,a)/'blind.json') for a in ['base','repel'] for s in range(40)}
    receipt=dict(id=k,candidates_sha256=digest(list(records.values())),choices={mode:select({key:r[mode] for key,r in records.items()}) for mode in ['raw','min']})
    p=SEAL/(k+'.json')
    if p.exists():check(read(p)==receipt,'seal mismatch')
    else:write(p,receipt)
    status('SEALED',id=k)
def main():
    global LEGACY
    isolate()
    LEGACY=read(BL/'legacy.json')
    for name,h in [('vina','5ed67f8fc65ab0a89c75e1954f8ca5b0fd4e9c61a8d5109855ffb25e844a2b40'),('obabel','cd49953a4a1d6820078b484121270ec2c33b6d5e674a4b98fb45cb6666d3a0e7')]:fixed(BIN/name,h)
    for k in IDS:
        if (SEAL/(k+'.json')).exists():continue
        for s in range(20):
            p=folder(k,s,'base')
            if (p/'blind.json').is_file() and sha(p/'pred.pdbqt')!=LEGACY[f'{k}/{s}']['pdbqt']:
                (p/'blind.json').rename(p/'first_attempt.json')
    waiting={(k,s,a) for k in IDS for s in range(40) for a in ('base','repel')}
    counts=Counter()
    active={}
    failed=[]
    with ProcessPoolExecutor(20) as pool:
        while waiting or active:
            for j in sorted(waiting):
                if len(active)>=160:break
                if (pred(*j)/'pred.json').is_file():
                    waiting.remove(j)
                    active[pool.submit(work,j)]=j
            for fut in list(active):
                if not fut.done():continue
                k,s,a=active.pop(fut)
                try:fut.result()
                except Exception as exc:
                    failed.append(dict(id=k,seed=s,source=a,why=str(exc)[-1800:]))
                    write(BL/'blocked.json',failed)
                    status('UNSEALED_FAILURE',id=k,seed=s,arm=a)
                    continue
                counts[k]+=1
                if counts[k]==80:seal(k)
            if waiting or active:time.sleep(1)
    check(not failed,'unsealed candidate errors: see blind/blocked.json')
    check(len(counts)==307 and set(counts.values())=={80},'coverage')
    write(BL/'ranking_complete.json',{k:sha(SEAL/(k+'.json')) for k in IDS})
if __name__=='__main__':main()
