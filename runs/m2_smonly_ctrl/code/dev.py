"""Locked development evaluation. Per-slot flock and atomically published results."""
from safety import *
import subprocess,time,fcntl,copy
from supervise import cards
D=TMP/'dev'
POLISH=V6/'runs/m25_surgical_polish'
def plan():
    lock=read('DECISION_LOCK.json')
    fixed(R/'VAL_CURVES.jsonl',lock['curves'])
    fixed(TMP/'best_smonly_ctrl.pt',lock['sha256'])
    rows=roster()['test_dev']
    from pathlib import Path
    S=Path(os.environ['S'])
    fixed(S/'TASKS.jsonl','a6fcc23e317c3b93c7eade042317b27201e89cc7f6f5c3841d3a6981cc4ee3ef')
    fixed(Z/'TASKS.jsonl','9e62c54990cf3a85182c049858246cbc7897731a7f63c8d54518c7d10fce47ad')
    def entries(d):
        return [json.loads(line) for line in (d/'TASKS.jsonl').read_text().splitlines()]
    original={r['slot']:r for r in entries(S) if r['arm']=='D0'}
    jobs=[]
    for x in entries(Z):
        key=x['slot']
        v=original[key]
        check(x['base']['bag']==v['bag'] and (x['seed'],x['pocket'])==(v['seed'],v['pocket']),'pairing drift')
        jobs.append(dict(slot=key,pocket=v['pocket'],seed=v['seed'],bag=v['bag']))
    check(len(jobs)==len(original)==90 and len(set(x['slot'] for x in jobs))==90 and
          {(x['pocket'],x['seed']) for x in jobs}==set(itertools.product([x['pocket'] for x in rows],[14317,28109,46703])),'panel leak')
    options={'Ctrl':[str(TMP/'best_smonly_ctrl.pt'),lock['sha256'],lock['threshold']]}
    if lock['winner']['step']!=14000:
        v=json.loads((R/'VAL_CURVES.jsonl').read_text().splitlines()[-1])
        options['Ctrl14k']=[str(TMP/v['path']),v['sha256'],v['sm']['threshold']]
    # M2.5's test_dev archive lacks panel B. Extract only U1-schema storages
    # for matched inference on all dev arms. No other heads are instantiated.
    import torch,io,pickle,zipfile
    from preflight import Meta
    path=POLISH/'.work/best_m25_unified.pt'
    m=read(POLISH/'DECISION_LOCK.json')
    u=read(H/'DECISION_LOCK.json')
    os.environ['PROJECT_M25']='1'
    fixed(path,'d0d4b74c18d4e72a443ed847b9a1d2f4555c6ba5633a8f8c26b1f1aa64f01d03')
    check(m['sha256']==sha(path) and m['winner']['sm']==dict(threshold=.79,bag='B_native'),'M25')
    fixed(CKPT,read('CONFIG.json')['sha256'])
    template=torch.load(CKPT,weights_only=False,map_location='cpu')
    with zipfile.ZipFile(path) as z:
        root=z.namelist()[0].split('/')[0]+'/'
        doc=Meta(io.BytesIO(z.read(root+'data.pkl'))).load()
        for key,dst in template['model'].items():
            check(not key.startswith('pep'),'schema')
            idx,off,dims,stride=doc['model'][key]
            check(tuple(dst.shape)==dims and dst.stride()==stride,'shape')
            data=bytearray(z.read(root+'data/'+idx))
            if len(data):
                src=torch.frombuffer(data,dtype=dst.dtype).as_strided(dims,stride,off)
                dst.copy_(src)
                check(torch.equal(src,dst),'SM storage copy')
    dest=D/'m25_sm.pt'
    if not dest.exists():
        torch.save(template,D/'m25.part')
        (D/'m25.part').replace(dest)
    check(all(torch.equal(x,template['model'][k]) for k,x in torch.load(dest,weights_only=False,map_location='cpu')['model'].items()),'projection drift')
    del os.environ['PROJECT_M25']
    options['M25']=[str(dest),sha(dest),.79]
    options['U1']=[str(CKPT),sha(CKPT),u['best']['joint']['threshold']]
    cfg=dict(models=options,jobs=jobs,lock=sha(R/'DECISION_LOCK.json'),M25_source=m['sha256'])
    if (D/'plan.json').exists():check(read(D/'plan.json')==cfg,'plan drift')
    write(D/'plan.json',cfg)
    return cfg
def official_class(Sampler):
    """Mirror the pre-existing no_ring_sites rule in backend4 and v7-final.
    Empty token sets never enter the decoration network. All nonempty sets
    take the original U1 path. Selection and rollback remain in Sampler.
    """
    from sampler import contact,store_mol,record
    from geometry import sites,stereo,geom
    from rdkit import Chem
    class Official(Sampler):
        def decorate(self,s,q,pose,pk,folder):
            normal=super().decorate
            if pose is None or not q['connected'] or not q['valid']:
                return normal(s,q,pose,pk,folder)
            xy=pose['core_A'].numpy()
            sel=pose['output']
            mol=self.z.assess.compose(s,sel,pose['core_A']).GetMol()
            if Chem.SanitizeMol(mol,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:
                return normal(s,q,pose,pk,folder)
            links=[s.atoms[e].tolist() for e in sel]
            occ={a for pair in links for a in pair}
            if sites(mol,occ):
                return normal(s,q,pose,pk,folder)
            check(not mol.GetRingInfo().NumRings() and sel==self.z.assess.signature(json.loads(q['output'])),
                  'empty-site identity')
            bare,_=stereo(mol,xy)
            path=folder/'bare.rdmol'
            prior=sha(path) if path.exists() else None
            if prior is None:
                f=store_mol(bare,pk,path)
            else:
                from geometry import to_world
                binary=to_world(bare,pk['frame']).ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble))
                check(path.read_bytes()==binary,'empty-site checkpoint drift')
                f=dict(path=str(path.relative_to(TMP)),sha256=prior)
            ct=geom(mol,xy,s.pk.xyz.numpy(),len(xy),links)
            valid=int(Chem.MolFromSmiles(Chem.MolToSmiles(bare)) is not None and len(Chem.GetMolFrags(bare))==1)
            passed=int(valid and q['success'] and not (ct['protein'] or ct['intra']))
            fail=[k for k in ('short','long','bad_direction','n_targets_bad','hard_overlaps','nonbond_clashes',
                              'pocket_clashes','escaped','excess') if q.get(k)]
            if not valid:fail.append('invalid_final')
            if ct['protein']:fail.append('absolute_protein_clash')
            if ct['intra']:fail.append('absolute_intra_clash')
            out=dict(success=passed,strict=0,valid_bare=1,bare_success=int(q['success']),valid_final=valid,
                connected=q['connected'],physical=q['physical'],failure=fail,added=0,links=links,
                status='success' if passed else ('fail_assembly' if not q['success'] else 'fail_final'),
                bare_contacts=ct,final_contacts=ct,deco=dict(valid=valid,attached=0,fallbacks=0,actions=[],
                reason='no_ring_sites',chiral_nonzero=0,occupied_edits=0))
            g=contact(s,pose)
            rows={}
            for d in ('D0','D2'):
                record(folder/(d+'_actions.json'),[])
                files=dict(bare=f)
                geos=dict(bare=g)
                if valid:
                    files['full']=f
                    geos['full']=g
                rows[d]=dict(output=copy.deepcopy(out),geometry=geos,files=files)
            return rows
    return Official


def worker():
    import torch
    dev=torch.device('cuda:0')
    prop=torch.cuda.get_device_properties(dev)
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    check(torch.cuda.device_count()==1 and 'GPU-'+str(prop.uuid).removeprefix('GPU-')==uid and uid in
          [c['uuid'] for c in read('DEVICES.json')['cards']],'CUDA identity')
    budget=min(int(os.environ['CAP'])*2**20,torch.cuda.mem_get_info()[0]-10*2**30)
    check(budget>0,'headroom')
    torch.cuda.set_per_process_memory_fraction(budget/prop.total_memory)
    from stream import precision,Source,seed_everything
    precision(False)
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(False)
    check(torch.arange(5.,device=dev).square().sum().item()==30,'smoke')
    from unified_model import UnifiedModel
    from sampler import Sampler
    import evaluate
    def check_worker():
        check(torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==uid,'dev worker UUID')
    evaluate.verify_ownership=check_worker
    evaluate.status=lambda *a,**kw:None  # supervisor owns the shared status journal
    cfg=read(D/'plan.json')
    fixed(R/'DECISION_LOCK.json',cfg['lock'])
    seed_everything(20261221)
    src=Source(test=True)
    evaluate.OUT=D/'outputs'
    with torch.no_grad():
        for key,(path,h,threshold) in cfg['models'].items():
            fixed(Path(path),h)
            net=UnifiedModel.load(path,dev)
            engine=official_class(Sampler)(src,net,threshold)
            for p in 'ABC':
                for j in cfg['jobs']:
                    f=D/f"{key}_{p}_{j['slot']}.json"
                    if f.exists():continue
                    with f.with_suffix('.lock').open('a') as lock:
                        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        if f.exists():continue
                        while torch.cuda.mem_get_info()[0]<10*2**30:
                            torch.cuda.empty_cache()
                            time.sleep(5)
                        seed_everything(j['seed'])
                        if p=='A':out=evaluate.benchmark_a(net,src,[j],key)
                        else:
                            inp=j if p=='B' else {k:v for k,v in j.items() if k!='bag'}
                            out=[r for r in evaluate.benchmark_bc(engine,[inp],key,p) if r['gate']=='D2']
                        write(f,out)
            del net,engine
            torch.cuda.empty_cache()

def launch():
    D.mkdir(exist_ok=True)
    cfg=plan()
    def rows():
        for k in cfg['models']:
            for p in 'ABC':
                for j in cfg['jobs']:yield D/f"{k}_{p}_{j['slot']}.json"
    for attempt in range(4):
        if all(f.is_file() for f in rows()):break
        procs=[]
        for c in cards():
            check(c['uuid'] in {i['uuid'] for i in read('DEVICES.json')['cards']},'mapping')
            n=max(0,min(5,(c['free_MiB']-11264)//11776)-attempt)
            for i in range(n):
                name=f"dev{c['index']}_{i}"
                cap=min(14336,(c['free_MiB']-11264)//n-1536)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=c['uuid'],CAP=str(cap),OUT=str(TMP/('engine_'+name)))
                with (TMP/'logs'/name).open('a') as f:
                    procs.append(subprocess.Popen([sys.executable,'-Bu','code/dev.py','worker'],stdout=f,stderr=f,env=env))
        check(procs,'no headroom')
        status('DEV',count=len(procs))
        rc=[p.wait() for p in procs]
        if any(rc):
            write('RECOVERY.json',read('RECOVERY.json')+[dict(kind='dev_worker',codes=rc,attempt=attempt)])
            check(not any(any(x in f.read_text() for x in ('nonfinite','NaN/Inf','forbidden input','checksum mismatch','protected write')) for f in (TMP/'logs').glob('dev*')),'scientific stop')
    results=[v for f in rows() for v in read(f)]
    check(len(results)==450*len(cfg['models']),'coverage')
    for x in results:
        for f in ([x['file']] if 'file' in x else x['files'].values()):fixed(TMP/f['path'],f['sha256'])
    write(D/'rows.json',results)
    write('DEV_GENERATION_LOCK.json',dict(plan=sha(D/'plan.json'),rows=sha(D/'rows.json'),count=len(results),released=True))
    status('DEV_RELEASED')
if __name__=='__main__':
    check((R/'DECISION_LOCK.json').is_file(),'development gate')
    worker() if len(sys.argv)>1 else launch()
