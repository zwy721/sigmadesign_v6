"""Journal scoring after structure lock. Selection uses pre-score geometry only."""
import safety as safe
from blind_data import *
from score_pep import plan,dispatch,VINA,E
from generate_m2 import contacts
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,sys
from rdkit.Chem import inchi
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

def verify(task):
    check(read(W/(task+'.done'))['checkpoint']==read(LOCK)['sha256'],'missing shard '+task)

def generation():
    d=locked()
    for task in ['shard0','shard1','shard2']:verify(task)
    for name in ['sm_A','sm_C','cross_SM']:
        parts=[read(W/f'{name}_{j}.json') for j in range(3)]
        check(len(set(map(len,parts)))==1,'incomplete shard '+name)
        full=[row for triplet in zip(*parts,strict=True) for row in triplet]
        check(len(full)==len({(r['pocket'],r['seed'],r.get('mode')) for r in full}),'duplicate '+name)
        pin(W/(name+'.json'),full)
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU generation seal')
    sm=list(dict.fromkeys(j['pocket'] for j in jobs()))
    p=panels()
    peptides=[];angles={};manifest={}
    for group,keys in dict(LNR=p['LNR'],SM=sm[:10]).items():
        for k,seed in itertools.product(keys,SM_SEEDS if group=='SM' else PEP_SEEDS):
            path=W/'bench'/k/f'generated_{seed}.json'
            manifest[str(path.relative_to(W))]=sha(path)
            for r in read(path):
                tag=f"{k}_{seed}_{r['pipe']}_{r['mode']}"
                f=r['file']
                fixed(W/f['path'],f['sha256'])
                manifest[f['path']]=f['sha256']
                angles[tag]=r.pop('rama_angles')
                peptides.append(dict(group=group,tag=tag,**r))
    check(len(peptides)==len(angles)==31*12,'generated peptide coverage')
    # Seal reference-free choices before reading native structures, energies or hits.
    bykey={}
    for mode in ('NN','A3Pep'):
        choices=bykey['II_'+mode]={}
        for k in p['LNR']:
            options=[r for r in peptides if r['id']==k and r['pipe']=='II' and r['mode']==mode]
            check(len(options)==3 and not any('Score' in r or 'coverage' in r or 'aar' in r for r in options),'blind selection coverage')
            chosen=min(options,key=lambda r:(-r['blind_pass'],-r['geom'],r['max_risk'],r['E85'],r['cut'],r['seed']))
            choices[k]=chosen['seed']
    pin('BEST3_LOCK.json',dict(picks=bykey,checkpoint=d['sha256'],inputs=digest(manifest)))
    compare={}
    for k in p['LNR']:
        case=pep_case(k)
        for r in [z for z in peptides if z['id']==k]:
            pocket_scores(case,r)
            check(r['coverage'] is not None,'no native contacts')
            r['success']=int(r['geom'] and r['coverage']>=.5)
            r['strict']=int(r['success'] and not r['soft'])
            r['best3']=r['pipe']=='II' and bykey['II_'+r['mode']][k]==r['seed']
            branch=r['pipe']+'_'+r['mode']
            compare[branch]=compare.get(branch,0)+r['success']
    win=d['cross']
    check(win=='II_NN','fixed display')
    for r in peptides:
        if r['group']=='SM':
            r['success']=r['blind_pass']
            r['strict']=int(r['success'] and not r['soft'])
    for f in ['sm_A.json','sm_C.json','cross_SM.json','dock_0.json','dock_1.json','dock_2.json']:
        manifest[f]=sha(W/f)
    small=[]
    for group in ['sm_A','sm_C','cross_SM']:
        src=read(W/(group+'.json'))
        check(len(src)=={'sm_A':90,'sm_C':180,'cross_SM':30}[group],'SM coverage')
        for r in src:
            if group=='sm_A':
                rr=dict(panel='A',pocket=r['pocket'],seed=r['seed'],slot=r['slot'],RMSD=r['RMSD'],hit=r['hit'],
                         success=1,file=r['file'],**r['geometry'])
            else:
                ok=r['output']['success']
                rr=dict(panel='C' if group=='sm_C' else 'cross',pocket=r['pocket'],seed=r['seed'],slot=r.get('slot'),
                        mode=r.get('mode','A3'),success=ok,strict=r['output']['strict'],state=r['output']['status'])
                if ok:rr.update(file=r['files']['full'],**r['geometry']['full'])
            if rr['success']:
                ref=rr['file'];fixed(W/ref['path'],ref['sha256'])
                manifest[ref['path']]=ref['sha256']
                rr['soft75']=int(rr['pairs75']>0)
            small.append(rr)
    pin(W/'angles.json',angles)
    pin(W/'generation_lock.json',dict(checkpoint=d['sha256'],files=manifest,winner=win,comparison=compare))
    pin('GENERATION_LOCK.json',dict(checkpoint=d['sha256'],sha256=sha(W/'generation_lock.json'),molecules=len(peptides),
        small_slots=len(small),criterion='fixed II_NN before blind',
        winner=win,comparison=compare))
    return small,peptides,win

def pocket_scores(case,r):
    m=molecule(r['file'])
    xyz=m.GetConformer().GetPositions()
    found=contacts(xyz,case.xyz,case.labels)
    native=contacts(case.ref,case.xyz,case.labels)
    r.update(contact_count=len(found),native_contacts=len(native),
             coverage=len(native&found)/len(native) if native else None,
             receptor_fraction=len(found)/len(set(case.labels)))

def prepare(small,peptides,win):
    boxes,proteins=score.pockets()
    hist=read(sealed(H,'SCORING.json'))
    check(boxes==hist['boxes'],'SM box or receptor drift')
    write(W/'boxes.json',boxes)
    src=Source(test=True)
    known={x['inchi14'] for x in roster()['train']}
    d=read(W/'chains.json')
    sets=read(W/'sets.json')
    bank={d[k]['seq'] for k in sets['pool']}
    training={d[k]['seq'] for k in sets['train']}
    folders={};sm_meta={}
    score_root=W/'scoring'
    score_root.mkdir(exist_ok=True)
    for r in small:
        if r['panel']=='cross' or not r['success']:continue
        h=r['pocket'];box=boxes[h]
        m=score.molecule(r['file'])
        token=r['token']=score.key(h,m)
        if r['panel']=='C':
            r.update(score.chemical(m))
            r['heavy']=m.GetNumHeavyAtoms()
            cp=Chem.Mol(m)
            Chem.RemoveStereochemistry(cp)
            ik=inchi.MolToInchiKey(cp)[:14]
            r.update(ik=ik,novel=int(ik not in known) if len(ik)==14 else None)
        if token in folders:
            if r['panel']=='C':folders[token]=('dock',folders[token][1])
            continue
        folder=score_root/token
        path=DEV/'scoring'/f"protein_{box['index']:02}"/'receptor.pdbqt'
        fixed(path,box['sha'])
        if token in hist['items'] and hist['items'][token].get('Dock') is not None:
            old=hist['items'][token]
            check(old['pocket']==h,'SM Vina cache')
            sm_meta[token]={k:old[k] for k in ('Score','Min','Dock')}
            continue
        plan(folder,path,dict(mol=m),box['center'],box['size'])
        folders[token]=('dock' if r['panel']=='C' else 'score',folder)
    for k in dict.fromkeys(r['id'] for r in peptides):
        pp=[r for r in peptides if r['id']==k]
        sm=pp[0]['group']=='SM'
        group=cross_sm(src,k,boxes) if sm else pep_case(k)
        folder=W/'vina_pep'/k
        folder.mkdir(parents=True,exist_ok=True)
        reference=folder/'reference.pdb'
        if reference.exists():check(reference.read_text()==group.prot,'receptor change')
        else:write(reference,group.prot)
        ligands={} if sm else {'native':group.m}
        for r in pp:
            if sm and r['pipe']+'_'+r['mode']!=win:continue
            pocket_scores(group,r)
            r['novel']=int(r['seq'] not in bank)
            r['train_novel']=int(r['seq'] not in training)
            r['aar']=None if sm else float(np.mean([i==j for i,j in zip(r['seq'],group.seq,strict=True)]))
            r['native']=group.seq
            ligands[r['tag']]=molecule(r['file'])
        for r in small:
            if k!=r['pocket'] or r['panel']=='A' or not r['success']:continue
            pocket_scores(group,r)
            if r['panel']=='cross':
                r['tag']='small_'+str(r['seed'])
                ligands[r['tag']]=score.molecule(r['file'])
        if sm:
            b=group.box
            plan(folder,group.receptor,ligands,b['center'],b['size'])
        else:plan(folder,folder/'reference.pdb',ligands,group.xyz.mean(0))
        folders[k]=('pep',folder)
    return folders,sm_meta

def one(job):
    mode,f=job
    if mode!='dock':
        path=f/'result.json'
        if path.is_file() and len(read(path)['results'])==len(read(f/'score_plan.json')['items']):return read(path)
        return dispatch(f)
    if not (f/'dock/mol/result.json').exists():
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(R/'code')}
        for i in range(3):
            with (f/'vina.log').open('a') as log:
                try:
                    run=subprocess.run([str(VINA/'python'),'-B',str(R/'code/score_sm.py'),str(f)],cwd=f,
                           env=env,timeout=1200,stdout=log,stderr=subprocess.STDOUT)
                    if run.returncode==0:break
                except subprocess.TimeoutExpired:pass
            write(f/f'retry_{i}.json',dict(attempt=i+1))
        else:raise RuntimeError('Dock '+str(f)+' '+(f/'vina.log').read_text()[-800:])
    q=read(f/'score.json')
    return dict(Score=q.get('before',[None])[0],Min=q.get('after',[None])[0],
        Dock=read(f/'dock/mol/result.json').get('best') if (f/'dock/mol/result.json').exists() else None)

def energy(q):
    return dict(Score=q.get('before',[None])[0],Min=q.get('after',[None])[0])

def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    small,peps,win=generation()
    status('SEALED',winner=win,small=len(small),pep=len(peps))
    fixed(E/'code/vina_worker4.py','840080a70fb40bfe4b8493f4a19ec54b7f9973c2d6c2762ea378861b01351ec8')
    fixed(REF/'code/worker71.py','5a226d089b69b34bffe6b5826ca68f194295cd706e7ae2bd46b4e825ed1a54db')
    fixed(S/'code/dock6.py','a71fb01202279c5875f13ab57eff573d0fae50df6f4d9a6990b8a80ae743d2e4')
    env=dict(os.environ,PYTHONPATH=str(R/'code'))
    subprocess.run([str(VINA.parent.parent/'ecloudgen/bin/python'),'-B',str(R/'code/rama.py')],env=env,check=True)
    rama=read(W/'rama.json')
    scores={}
    folders,history=prepare(small,peps,win)
    n=min(24,len(os.sched_getaffinity(0)))
    status('VINA_CPU',workers=n,tasks=len(folders),reused=len(history))
    with ThreadPoolExecutor(n) as pool:
        future={pool.submit(one,job):token for token,job in sorted(folders.items(),key=lambda item:item[1][0])}
        for f in as_completed(future):
            scores[future[f]]=f.result()
            if len(scores)%10==0:status('SCORE_PROGRESS',done=len(scores),total=len(folders))
    scores.update(history)
    for r in small:
        if not r['success']:continue
        if r['panel']=='cross':r.update(energy(scores[r['pocket']]['results'][r['tag']]))
        elif r['panel']=='A' and r['token'] not in history and 'results' in scores[r['token']]:r.update(energy(scores[r['token']]['results']['mol']))
        else:r.update(scores[r['token']])
        if r['panel']=='C':r['DockPerHeavy']=r['Dock']/r['heavy'] if r.get('Dock') is not None else None
    current=[]
    for r in peps:
        if r['group']=='SM' and r['pipe']+'_'+r['mode']!=win:continue
        data=scores[r['id']]['results']
        r['rama_allowed']=rama[r['tag']]
        r['rama_total']=r['length']-2
        r.update(energy(data[r['tag']]))
        if 'native' in data:
            for key,v in energy(data['native']).items():
                r['Native'+key]=v
                if v is not None and r[key] is not None:
                    r['delta'+key]=r[key]-v
                    r['IMP'+key]=int(r[key]<v)
        current.append(r)
    write(W/'scored.json',dict(sm=small,pep=current))
    stats=dict(worker_limit=n,cpu_per_process=1,vina='1.2.5',meeko='0.7.1',seed=642014,steps=200,spacing=.375,dock_exhaustiveness=8,
        tasks=len(folders),reused=len(history),trials=len(peps),scored_peptide=len(current),
        generation_lock=sha(R/'GENERATION_LOCK.json'),peptide_score_missing=sum(r['Min'] is None for r in current),
        SM_missing=sum(r['success'] and r.get('Min') is None for r in small),rows=sha(W/'scored.json'),
        receptor_hashes={k:v['receptor'] for k,v in scores.items() if 'receptor' in v and folders[k][0]=='pep'})
    write('SCORING.json',stats);status('SCORED',**{k:v for k,v in stats.items() if k!='receptor_hashes'})
if __name__=='__main__':guard(main)
