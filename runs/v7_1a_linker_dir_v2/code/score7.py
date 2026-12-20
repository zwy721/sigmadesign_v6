"""Dev-only scoring. Reuse exact archived inputs. No use of reference ligands."""
from base7 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import backend7 as be
from lock4 import VINA
from score4 import normalize_stereo,stereo_key,conformer,protein_xyz,recheck
from rdkit import Chem
import torch,numpy as np

def worker(folder):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1')
    with (folder/'cpu.log').open('a') as f:
        p=subprocess.run([str(VINA/'python'),'-B',str(R/'code/vina7.py'),str(folder)],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        log=(folder/'cpu.log').read_text()
        if 'FloatingPointError' in log:raise FloatingPointError(log[-1000:])
        raise RuntimeError(log[-1000:])

def check_pose(raw,mol,pk,row,sol):
    if raw['status']!='OK':return dict(status='NA',reason=raw.get('reason','unavailable'))
    x=np.asarray(raw['optimized'],dtype=np.float32)
    require(x.shape==(mol.GetNumAtoms(),3) and np.isfinite(x).all(),'nonfinite optimized pose')
    orig=normalize_stereo(mol)
    opt=normalize_stereo(conformer(orig,x))
    same=stereo_key(orig)==stereo_key(opt)
    def gates(m,pos):
        world,_=protein_xyz(pk)
        g=be.soft(torch.from_numpy(pos),torch.from_numpy(world),be.radii(be.elements(m)),be.radii(pk['element']))
        return dict(recheck(pos,m,pk,row,sol),**g)
    after=gates(opt,x)
    return dict(status='OK',Score=raw['before'][0],Min=raw['after'][0],Score_terms=raw['before'],Min_terms=raw['after'],
        unchanged_stereo=same,optimized_valid=bool(same and after['pass_geometry']),optimized_check=after,
        raw_check=gates(orig,orig.GetConformer().GetPositions().astype('f4')),mapping=raw['index_to_pdbqt_serial'],xyz_opt=x.tolist())

def score(rows):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and len(rows)==270,'CPU gate')
    torch.set_num_threads(1)
    sol=be.solver()
    from protein4 import Pockets
    pockets=Pockets(final=True)
    target=[r['pocket'] for r in historical(A,'TEST_REFERENCES.json')]
    cfg=historical(OLD,'SCORING.json')['settings']
    require(cfg['version']=='1.2.5' and cfg['steps']==200 and cfg['seed']==642014,'Vina settings')
    pins=historical(OLD,'SCORE_INPUTS.json')
    past={(r['slot'],kind):f['sha256'] for r in lines(locked(OLD,'STAGE1.jsonl')) if r['arm']==BACK for kind,f in r['files'].items()}
    known={}
    with gzip.open(locked(OLD,'SCORE_DETAILS.jsonl.gz'),'rt') as f:
        for a in map(json.loads,f):
            if a['arm']!=BACK or a['status']!='OK':continue
            known[a['pocket'],past[a['slot'],a['kind']]]=dict(status='OK',before=a['Score_terms'],after=a['Min_terms'],
                optimized=a['xyz_opt'],index_to_pdbqt_serial=a['mapping'])
    worker_sha=sha(locked(E,'code/vina_worker4.py'))
    queue=[];tasks=[];molecules={};lookup={};boxes={}
    pks={h:pockets.get(h) for h in target}
    for i,h in enumerate(target):
        pk=pks[h]
        old=DEV/'scoring'/f'protein_{i:02}'
        folder=BIG/'vina'/f'protein_{i:02}'
        folder.mkdir(parents=True,exist_ok=True)
        require(sha(old/'score_plan.json')==pins[h]['score_plan.json'],'box digest')
        plan=read(old/'score_plan.json')
        p,mask=protein_xyz(pk)
        p=p[mask]
        require(plan['protein']['input_sha']==h and ((p.max(0)+p.min(0))*.5).tolist()==plan['center'] and
            np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist()==plan['size'],'Vina box')
        receptor=old/'receptor.pdbqt'
        require(sha(receptor)==sha(OLD/'tmp/work/score1'/folder.name/'receptor.pdbqt'),'receptor drift')
        shutil.copyfile(receptor,folder/'receptor.pdbqt')
        boxes[h]=dict(center=plan['center'],size=plan['size'],receptor_sha=sha(receptor),worker_sha=worker_sha)
        items=[]
        for row in rows:
            if row['pocket']!=h:continue
            for kind in ('bare','full'):
                key=(row['arm'],row['slot'],kind)
                if kind not in row['files']:
                    tasks.append((key,row,None,None,None))
                    continue
                info=row['files'][kind]
                path=BIG/info['path']
                require(sha(path)==info['sha256'],'ligand drift')
                mol=Chem.Mol(path.read_bytes())
                require(mol.GetNumConformers()==1 and len(Chem.GetMolFrags(mol))==1,'ligand format')
                tag='lig_'+info['sha256']
                dest=folder/(tag+'.json')
                ident=(h,info['sha256'])
                tasks.append((key,row,mol,ident,dest))
                if ident in lookup:continue
                lookup[ident]=key
                if ident in known:continue
                m=normalize_stereo(mol)
                m.SetProp('_Name',tag)
                source=folder/(tag+'.sdf')
                with Chem.SDWriter(str(source)) as out:out.write(m)
                items.append(dict(tag=tag,heavy=m.GetNumHeavyAtoms(),sha=sha(source)))
        control=dict(boxes[h],items=items)
        if (folder/'plan.json').exists():require(read(folder/'plan.json')==control,'scoring resume drift')
        write(folder/'plan.json',control)
        if any(not (folder/(k['tag']+'.json')).is_file() for k in items):queue.append(folder)
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures=[pool.submit(worker,d) for d in queue]
        for j,f in enumerate(as_completed(futures),1):
            f.result()
            state(3,f'Vina 口袋评分 {j}/{len(queue)}')
    unique=set()
    records=[]
    for key,row,mol,ident,dest in tasks:
        arm,slot,kind=key
        out=dict(arm=arm,slot=slot,kind=kind,pocket=row['pocket'])
        if mol is None:out.update(status='NA',reason='no connected sanitized molecule')
        else:
            if ident in known:raw=known[ident];origin='v6-6a exact'
            else:
                raw=read(dest)
                require(raw['receptor']==boxes[ident[0]]['receptor_sha'] and raw['sha']==sha(dest.with_suffix('.sdf')),'Vina cache drift')
                origin='v7-1a'
            out.update(check_pose(raw,mol,pks[row['pocket']],row,sol))
            out.update(origin=origin,duplicate_of=list(lookup[ident]) if ident in unique else None)
            unique.add(ident)
        records.append(out)
    require(len(records)==540 and not torch.cuda.is_initialized(),'Vina completeness')
    data=''.join(json.dumps(v,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n' for v in records)
    path=R/'SCORE_DETAILS.jsonl.gz'
    path.with_suffix('.tmp').write_bytes(gzip.compress(data.encode(),mtime=0))
    path.with_suffix('.tmp').replace(path)
    write('SCORING.json',dict(settings={k:cfg[k] for k in ['version','meeko','cpu','seed','steps','box']},spacing=.375,
        coverage='All available sanitized bare and full molecules, with explicit NA for every absent output. No global docking.',
        unique=len(unique),reused_from_v66a=len(unique.intersection(known)),receptors=boxes,
        counts=collections.Counter(x['kind']+'_'+x['status'] for x in records),sha256=sha(path)))

if __name__=='__main__':
    if (R/'STOP.json').exists() or done(3):raise SystemExit('sealed')
    try:
        require(done(2) and read('PAIRED_GPU_DONE.json')['sha']==sha(R/'TASKS.jsonl'),'paired GPU phase required')
        if not (R/'SCORING.json').exists():score(lines(R/'TASKS.jsonl'))
        require(sha(R/'SCORE_DETAILS.jsonl.gz')==read('SCORING.json')['sha256'],'scoring digest')
        state(3,'Vina 评分与优化后几何、立体复查完成')
    except (RedLine,FloatingPointError) as e:
        stop(3,e)
        raise
    except Exception as e:
        incident(3,e)
        raise
