"""Only forward projected, hash-verified inputs. No native ligand coordinates."""
from safety import *
from physics import *
from flat import CONF,test
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor
def copy(src,dst,h):
    fixed(src,h)
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    fixed(dst,h)
def cd():
    cfg=read(manifest(M,'CONFIG.json'))
    lock=read(manifest(M,'GENERATION_LOCK_CD100.json'))
    fixed(M/'CONFIG.json',lock['config'])
    check(cfg['sha256']==W_SHA and cfg['threshold']==.79 and len(cfg['seeds'])==10,'configuration')
    for h,v in cfg['protein_npz'].items():copy(OLD/'protein'/(h+'.npz'),CD/'protein'/(h+'.npz'),v)
    jobs=[]
    for r in lock['slots']:
        if 'A3' not in r['arm']:continue
        p=r['arm'][0]
        i=r['slot']
        src=OLD/p/f'{i:04}'
        fixed(src/'A3.json',r['decision_sha'])
        d=read(src/'A3.json')
        h=cfg['pockets'][i//10]['pocket']
        check((h,cfg['seeds'][i%10],i)==(d['pocket'],d['seed'],d['slot']),'CD pair')
        base=d['audit']['base']['D2']
        if p=='C':
            fixed(src/'proposal.json',r['proposal_sha'])
            check(read(src/'proposal.json')['bag']==d['initial_bag'],'C proposal')
        home=CD/'main'/p/str(i)
        files={}
        for ext in ('pt','json'):
            f=src/'common'/('M2_OPEN_BASE.'+ext)
            files[ext]=sha(f)
            copy(f,home/f.name,files[ext])
        q=read(home/'M2_OPEN_BASE.json')['row']
        check(q['init']==base['initial'] and q['complete']==1 and q['steps']==17,'main')
        check(q['terminal']==base['terminal'] if base['selected']=='M2_OPEN_BASE' else
              q['terminal']==read(src/'common/M2_OPEN_W1_UNCOND.json')['row']['init'],'terminal')
        jobs.append(dict(panel=p,arm=p+'_B1_M33',slot=i,id=i//10,seed=d['seed'],pocket=h,bag=d['initial_bag'],
                         initial=q['init'],terminal=q['terminal'],files=files))
    check(len(jobs)==len(set((j['panel'],j['slot']) for j in jobs))==2000,'CD coverage')
    write(CD/'jobs.json',jobs)
    return sha(CD/'jobs.json')
def pb():
    plan=read(manifest(M,'PB_PROTOCOL.json'))
    panel=read(manifest(M,'PB_PANEL.json'))
    fixed(M/'PB_PANEL.json',plan['panel_sha'])
    comp=read(manifest(M,'PB_VINARDO_COMPAT.json'))['affected']
    for n,h in plan['binaries'].items():fixed(BIN/n,h)
    fixed(P/'inputs.json',read(manifest(M,'PB_INPUTS.json'))['sha256'])
    fixed(P/'predictions.json',read(manifest(M,'GENERATION_LOCK_PB308.json'))['sha256'])
    fixed(P/'receptors.json',read(manifest(M,'PB_SCORE_AUDIT.json'))['pdbqt_sha'])
    receptors=read(P/'receptors.json')
    inputs=read(P/'inputs.json')
    assets=inputs['assets']
    preds=read(P/'predictions.json')['B1']
    ids=[r['id'] for r in panel]
    check(len(set(ids))==307 and sum(not x['overlap'] for x in panel)==291 and len(comp)==4,'PB panel')
    write(BL/'ids.json',ids)
    write(BL/'jobs.json',inputs['jobs'])
    write(BL/'predictions.json',preds)
    def case(r):
        k=r['id']
        copy(PB/k/(k+'_protein.pdb'),protein(k),r['source_sha'][1])
        het=extract(protein(k),k)
        write(BL/'het'/(k+'.json'),het)
        old=P/'pdbqt'/k/'receptor.pdbqt'
        fixed(old,receptors[k])
        if k in comp:
            fixed(old,comp[k]['before'])
            src=P/'parser'/(k+'_supported.pdbqt')
            copy(src,rec(k),comp[k]['after'])
            check([l for l in old.read_text().splitlines() if not (l.startswith(('ATOM','HETATM')) and l.split()[-1] in ('Xe','Mo','B'))]==src.read_text().splitlines(),'compatibility')
        else:copy(old,rec(k),receptors[k])
        minimum=[]
        for s in range(20):
            key=f'{k}/{s}'
            a=assets[key]
            for g in (['G1','L0','G2'] if not s else ['G1']):
                home=P/g/'inputs'/k/str(s)
                md=read(home/'meta.json')
                check(md['input_sha']==r['source_sha'] and md['graph']==a[g] and md['initial_rmsd']>.1,'input metadata')
                minimum.append(md['initial_rmsd'])
                if s or g!='G1':
                    dst=g2(k) if g=='G2' else loc(k,s)
                    copy(home/'graph.pt',dst/'graph.pt',a[g])
                    write(dst/'meta.json',dict(graph=a[g],lig=a['lig']))
            copy(P/'G1/inputs'/k/str(s)/'lig.bin',loc(k,s)/'lig.bin',a['lig'])
            src=P/'generated/B1'/k/str(s)
            dst=pred(k,s,'base')
            copy(src/'pred.sdf',dst/'pred.sdf',preds[key]['sha'])
            write(dst/'pred.json',preds[key])
        return k,dict(protein_sha256=r['source_sha'][1],pdbqt=sha(rec(k)),het_sha256=digest(het),minimum_archive_rmsd=min(minimum))
    with ThreadPoolExecutor(10) as pool:recs=dict(pool.map(case,panel))
    return recs
if __name__=='__main__':
    fixed(M/'ARTIFACTS.sha256','ffce35ec85c0d0a89356ca7e941c9532f2769cc851b3b9c43fc7cfba0b7901b2')
    fixed(START,W_SHA)
    assets_fn=assets
    assets_fn()
    for root,n in [(C,'routing'),(C,'mechanisms'),(D,'physics'),(D,'edm'),(M,'network')]:
        src=manifest(root,'code/'+n+'.py')
        fixed(R/'code'/src.name,sha(src))
    check(version('posebusters')=='0.6.5','PoseBusters')
    cfg={x['rename_suffix'][1:]:x['parameters'] for x in CONF['modules'] if x['function']=='intermolecular_distance' and x['rename_suffix'][1:] in NAMES}
    info=dict(META,intermolecular_distance=cfg,coordination=metal_test(cfg),flat=test())
    status('STAGING')
    info['cd_jobs']=cd()
    status('CD_READY')
    info['receptors']=pb()
    info['initial_archive_min_A']=min(c['minimum_archive_rmsd'] for c in info['receptors'].values())
    write(BL/'plan.json',info)
    status('STAGED',minimum=info['initial_archive_min_A'])
