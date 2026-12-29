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
GATE=read(TMP/'audit.json')
CONFIG=PoseBusters(config='redock').config
GEOM_PARAMS,=[m['parameters'] for m in CONFIG['modules'] if m['function']=='distance_geometry']
PROTEIN_PARAMS,=[m['parameters'] for m in CONFIG['modules'] if m.get('rename_suffix')=='_protein' and m['function']=='intermolecular_distance']

def folder(k,s,a):
    check(k in IDS and s in range(40) and a in ('base','repel'),'blind path')
    return TMP/'blind'/a/k/str(s)
def rank(E,p):return -E*p**4 if E<0 else -E-1000.*(1.-p**4)

def commands(cmd):
    res=sp.run([BIN/cmd[0],*cmd[1:]],text=True,capture_output=True,timeout=240)
    if res.returncode:raise RuntimeError(str(cmd)+' '+res.stderr[-700:]+res.stdout[-300:])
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
    path=TMP/'rec'/k/'protein.pdb'
    meta=read(path.parent/'rec.json')
    fixed(path,meta['blind_pdb'])
    fixed(path.parent/'rec.pdbqt',meta['blind_pdbqt'])
    mol=safe_load_mol(path,**CONFIG['loading']['mol_cond'])
    het=read(TMP/'het'/(k+'.json'))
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
    return f
def record(k,s,a,path,E,top):
    f=flags(k,path,top)
    p5,p7=sum(f[:5])/5.,sum(f)/7.
    return dict(id=k,seed=s,source=a,sha=sha(path),energy=E,p5=p5,p7=p7,flags=f,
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
    if dst.exists():
        doc=read(dst)
        check(doc['raw']['sha']==h,'stale')
        fixed(d/'min.sdf',doc['min']['sha'])
        return
    ref=Chem.Mol((loc(k,s)/'lig.bin').read_bytes())
    ref.RemoveAllConformers()
    m=Chem.MolFromMolBlock(sdf.read_text(),sanitize=False,removeHs=False)
    check(m.GetNumAtoms()==m.GetNumHeavyAtoms(),'heavy input')
    q=d/'pred.pdbqt'
    commands(['obabel',sdf,'-O',q,'-h'])
    tags,xyz=heavy(q)
    src=m.GetConformer().GetPositions()
    dist=np.linalg.norm(src[:,None]-xyz[None],axis=2)
    perm=dist.argmin(1)
    err=float(dist.min(1).max())
    check(len(perm)==len(xyz)==len(set(perm)) and err<1.e-3 and ((dist<1.e-3).sum(1)==1).all(),'bijection '+str(job))
    tool=['vina','--receptor',TMP/'rec'/k/'rec.pdbqt','--ligand',q,'--scoring','vinardo','--cpu','1','--seed','1']
    raw=record(k,s,a,sdf,energy(commands(tool+['--score_only','--autobox'])),ref)
    out=d/'min.pdbqt'
    write(d/'perm.json',dict(perm=perm.tolist(),tags=tags,sdf=h,pdbqt=sha(q),max_error=err))
    commands(tool+['--local_only','--autobox','--out',out])
    newtags,coords=heavy(out)
    check(tags==newtags,'changed min atom order')
    mini=Chem.Mol(m)
    mini.GetConformer().SetPositions(coords[perm])
    orig=Chem.MolToInchiKey(m)
    check(orig and orig==Chem.MolToInchiKey(mini),'InChIKey '+str(job))
    with Chem.SDWriter(str(d/'min.sdf')) as w:w.write(mini)
    back=Chem.MolFromMolBlock((d/'min.sdf').read_text(),sanitize=False,removeHs=False)
    check(np.max(np.abs(back.GetConformer().GetPositions()-coords[perm]))<1.e-5,'writeback')
    mini_E=energy(commands([out if i==q else i for i in tool]+['--score_only','--autobox']))
    relaxed=record(k,s,a,d/'min.sdf',mini_E,ref)
    write(dst,dict(raw=raw,min=relaxed,orig_key=orig,min_key=Chem.MolToInchiKey(mini),error=err,perm_sha=sha(d/'perm.json')))

def prepare_rec(k):
    src=protein(k)
    h=GATE['receptors'][k]
    fixed(src,h['protein_sha256'])
    fixed(rec(k),h['pdbqt'])
    out=TMP/'rec'/k
    changes=Counter()
    def clean(path,suffix):
        lines=[]
        for line in path.read_text().splitlines(keepends=True):
            if line.startswith(('ATOM','HETATM')):
                if line[17:20].strip()==k.split('_')[1]:
                    check((line.split()[-1] in ('H','HS','HD') if suffix=='pdbqt' else line[76:78].strip()=='H'),'target in input')
                    changes['orphan_h_'+suffix]+=1
                    continue
                if suffix=='pdbqt' and line.split()[-1] in ('Xe','Mo','B'):
                    changes[line.split()[-1]]+=1
                    continue
            lines.append(line)
        return ''.join(lines)
    write(out/'protein.pdb',clean(src,'pdb'))
    write(out/'rec.pdbqt',clean(rec(k),'pdbqt'))
    write(out/'rec.json',dict(blind_pdb=sha(out/'protein.pdb'),blind_pdbqt=sha(out/'rec.pdbqt'),removed=changes))

def seal(k):
    # Freeze both complete pools and all choices before allowing redock for this ID.
    dst=TMP/'sealed'/(k+'.json')
    if dst.exists():return
    records={(a,s):read(folder(k,s,a)/'blind.json') for a in ('base','repel') for s in range(40)}
    choices={}
    for mode in ['raw','min']:
        def pool(a,n):return [records[a,s][mode] for s in range(n)]
        def best(xs,rule='score'):return max(xs,key=lambda r:r[rule])
        def choose(n):
            b,f=pool('base',n),pool('repel',n)
            bmax,fmax=[max(r['p7'] for r in xs) for xs in (b,f)]
            use=bmax>fmax
            return best(b if use else f),dict(fallback=use,max_base=bmax,max_repel=fmax)
        a20,p20=choose(20)
        a40,p40=choose(40)
        b20=pool('base',20)
        chosen=dict(Arm0=best(b20,'old5'),PB7_only=best(b20,'old7'),Arm1=best(b20),Arm2_pure=best(pool('repel',20)),
                    Arm2=a20,Base_N40=best(pool('base',40)),Arm3_pure=best(pool('repel',40)),Arm3=a40)
        choices[mode]=dict(picks=chosen,guard20=p20,guard40=p40)
    write(dst,dict(id=k,choices=choices,inputs=digest(list(records.values()))))
    status('SEALED',id=k)
def main():
    for name,h in PLAN['binaries'].items():fixed(BIN/name,h)
    check(boundary_tests()==6 and rank(1.,0.)<rank(1.,1.) and rank(0.,0.)<rank(0.,1.),'boundary and rank')
    for k in IDS:prepare_rec(k)
    tasks=[(k,s,a) for a in ('base','repel') for k in IDS for s in range(40)]
    done=Counter()
    last=time.monotonic()
    active={}
    with ProcessPoolExecutor(32) as pool:
        while tasks or active:
            keep=[]
            for j in tasks:
                if (pred(*j)/'pred.json').exists():active[pool.submit(work,j)]=j
                else:keep.append(j)
            tasks=keep
            for job in list(active):
                if job.done():
                    job.result()
                    k,s,a=active.pop(job)
                    done[k]+=1
                    if done[k]==80:seal(k)
                    last=time.monotonic()
                    if sum(done.values())%100==0:status('BLIND',n=sum(done.values()))
            check(time.monotonic()-last<1200,'no generation progress')
            if tasks or active:time.sleep(2)
    check(len(done)==30 and set(done.values())=={80},'blind coverage')
    write(TMP/'blind_done.json',{k:sha(TMP/'sealed'/(k+'.json')) for k in IDS})
if __name__=='__main__':main()
