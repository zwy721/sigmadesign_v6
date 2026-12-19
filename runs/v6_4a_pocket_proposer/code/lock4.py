"""Lock the exact source chain and isolate runtime config from any evaluation inputs."""
from base4 import *
import ast
VM=Path(os.environ['BASE'])/'scripts'
OLD=D/'runs/v6_1a_geom_and_e2e/code'
SC=Path(os.environ['SIGMADESIGN_ROOT'])
ST=SC/'upstream/SigmaDock/src/sigmadock'
VT=V/'experiments/2026-12/14/independent_system_audit'
SRC=F/'official'
VINA=Path(sys.executable).parent.parent.parent/'vina_work/bin'
MAIN='M2_OPEN_BASE';SUFFIX='M2_OPEN_W1_SPARSE'
def file_set():
    files=[SRC/k for k in ('CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','checks/calibration.json')]
    files+=[F/'code'/(k+'.py') for k in ('common_io','probe','pathway','move','tree_decode','tree_dp','dual','rescore','review_io','exact')]
    files+=[VM/(k+'.py') for k in ('assess','core','trajectory','device','native')]
    files+=[*sorted((F/'patch/sigmadesign5').rglob('*.py')),VT/'shared.py',VT/'design.json',
           V/'experiments/2026-12/13/edge_score_calibration/scripts/logit_d.py',PRE/'BARE_REFS.json',
           SC/'sigmadesign/joint/pocket_frame.py',SC/'sigmadesign/joint/native.py',
           D/'runs/v6_2c_deco_v15/code/model_v15.py',PK/'code/eval_pk.py',PK/'code/decorate_pk.py',
           D/'runs/v6_2b_geom_cache/code/reader.py',LINK/'code/linker.py',LINK/'code/inputs.py']
    files+=[D/'sigmadesign6'/(k+'.py') for k in ('common','network','chemistry','physical','bare_bank')]
    files+=[OLD/(k+'.py') for k in ('runtime_v6a','assembly','decorate','placement','panels')]
    for directory in ['chem','diff','net']:
        files+=sorted((ST/directory).rglob('*.py'))
    files.append(ST/'oracle.py')
    return files
def source_lock():
    db=read(SRC/'FROZEN.json');check=read(SRC/'SAMPLER_LOCK.json')
    paths=file_set()
    table={}
    for p in paths:
        h=sha(p)
        if p.parent==SRC or p.parent==SRC/'checks':
            assert db[str(p.relative_to(SRC))]==h,p
        if F in p.parents and str(p.relative_to(F)) in check:
            assert check[str(p.relative_to(F))]==h,p
        for base in (PK,LINK,D/'runs/v6_2b_geom_cache',D/'runs/v6_2c_deco_v15'):
            if base in p.parents:
                old={n.removeprefix('./'):x for x,n in (v.split('  ',1) for v in (base/'ARTIFACTS.sha256').read_text().splitlines())}
                assert old[str(p.relative_to(base))]==h,p
        table[pathkey(p)]=h
    return table
def scoped_protocol():
    p=read(SRC/'PROTOCOL.json')
    assert not p['training'] and p['sources'][SUFFIX]==MAIN
    return {k:p[k] for k in ('scale','calibration','caps','arms','grids','repulsion','sources','trigger','training')}
def prepare(path):
    # No historical manifest, observations, labels, reference graphs or precomputed poses.
    path.mkdir(parents=True,exist_ok=True)
    (path/'checks').mkdir(exist_ok=True)
    for name in ('CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','checks/calibration.json'):
        shutil.copyfile(SRC/name,path/name)
    write(path/'PROTOCOL.json',scoped_protocol())
    write(path/'INPUT_MANIFEST.csv','id\n')
    return sha(path/'PROTOCOL.json')
def snapshot():
    summary={}
    for root in [V,D/'sigmadesign6',*[d for d in sorted((D/'runs').iterdir()) if d!=R]]:
        h=hashlib.sha256();n=0;latest=0
        for path,ds,fs in os.walk(root):
            ds.sort()
            for f in sorted(fs):
                p=Path(path)/f
                st=p.lstat()
                h.update(str((str(p.relative_to(root)),st.st_mode,st.st_size,st.st_mtime_ns,st.st_ino)).encode())
                n+=1;latest=max(latest,st.st_mtime_ns)
        summary['$V5' if root==V else pathkey(root)]=dict(files=n,metadata_sha=h.hexdigest(),mtime_max=latest)
    summary['root_files']={p.name:sha(p) for p in D.iterdir() if p.is_file()}
    return summary
def run():
    assert not (R/'BACKEND_LOCK.json').exists()
    lock=source_lock()
    protocol=prepare(R/'tmp/isolated')
    p=scoped_protocol()
    controls={k:p['grids'][k] for k in [MAIN,SUFFIX]}
    steps={k:dict(start=v['start'],terminal=v['terminal'],refresh=v['refresh'],updates=v['terminal']-v['start']) for k,v in controls.items()}
    doc=dict(hashes=lock,assets=read('INPUT_LOCK.json'),frozen='Hybrid, native zero thresholds. M2_W1_TRIG, OLD18_TREE_OPEN + T15_ORIGNOISE + W1',
        steps=steps,scale=p['scale'],trigger=p['trigger'],scoped_protocol_sha=protocol,tree='tree_decode.forest_open + tree_dp.solve',
        calibration_sha=sha(SRC/'checks/calibration.json'),prior='move.start → diffuser.sample_ref, no reference source',
        selected='probe.init_task / simulate / refresh, rescore.choose',model='eval_pk.split_head on native core.pose and connector_features, FP32',
        deco='Deco_ArmA (model_v15.DecorationDecoder and encode), clear tag 10, occupied atom mask, directions_v2 + gated placement',
        inputs=['canonical keys','protein graph and element','independent seed'], excluded=['reference frame fits','actual edges','prior archive','target labels','witness'])
    write('BACKEND_LOCK.json',doc)
    write('PROTECTED_START.json',snapshot())
    cfg=read('CONFIG.json')
    tools={k:sha(VINA/k) for k in ['vina','mk_prepare_receptor.py','mk_prepare_ligand.py'] if (VINA/k).is_file()}
    cfg.update(backend_sha=sha(R/'BACKEND_LOCK.json'),witness_sha=sha(R/'code/witness4.py'),
        gate=dict(absolute_A=[1.10,2.00],target_error_A=.35,direction_min_cos=.35,direction_min_rank=2,
            protein_A=1.5,nonbond_A=1.6,angle_added_deg=85,radial='0.85 * Rg + 1 A, each fragment nearest <=5 A',
            description='v5 joint success and complete molecule validity, all nonbonded pairs (incl hop2) and protein distances. Check all hop2 angles, 85 degree threshold for new attachments. Report all-angle sensitivity separately.'),
        scoring=dict(engine='vina' if len(tools)==3 else None,detected=tools,gnina=False,smina=False,
           receptor='target pocket PDB, Meeko --read_pdb rigid Gasteiger, retain complete residues only, no geometry fitting',
           protonation='RDKit AddHs(addCoords=True) at existing formal charges, Meeko Gasteiger and ligand index map',
           scoring='vina',center='protein heavy-atom bounding-box midpoint',size='span + 12 A, per axis, minimum 24 A',spacing=.375,
           optimization='one local optimize(max_steps=200), no global search',seed=642014,cpu_per_job=1,
           targets='all gate-passing tasks, their assembled cores, and matched native reference, no pose alignment or backfill'))
    write('CONFIG.json',cfg)
    print('source paths',len(lock),'steps',steps,'scoring',list(tools),flush=True)
if __name__=='__main__':execute('0-backend-lock',run)
