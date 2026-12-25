"""Only inspect native contacts and affinities after the two reference-free picks are sealed."""
from panel26 import *
from scoring_m2 import pocket_scores,energy,one
from score_pep import plan,VINA,E
import subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed

def seal(d):
    for j in range(3):fixed(LOCK,read(W/f'shard{j}.done')['lock'])
    keys,long,sm=plan26()
    angles={};manifest={};rows=[];picks={}
    for arm in ['V3a','V3b','M25']:
        root=W/'bench'/arm
        for k in keys+long:
            p=root/(k+'.json')
            manifest[str(p.relative_to(W))]=sha(p)
        if arm=='M25':continue
        top=arm==d['winner']['arm']
        picks[arm]={}
        for k in keys+(sm if top else []):
            for seed in (PEP_SEEDS if k in keys else SM_SEEDS):
                p=root/(k+'_'+str(seed)+'.json')
                manifest[str(p.relative_to(W))]=sha(p)
                for r in read(p):
                    check(r['arm']==arm and r['seed']==seed and r['id']==k,'journal')
                    check(not any(k in r for k in ('Score','coverage','aar','native')),'unblind')
                    f=r['file']
                    fixed(W/f['path'],f['sha256'])
                    manifest[f['path']]=f['sha256']
                    tag=r['tag']=f"{arm}_{seed}_{r['mode']}_{k}"
                    angles[tag]=r.pop('rama_angles')
                    rows.append(r)
        for mode in (['NN','A3Pep'] if top else ['NN']):
            table=picks[arm]['II_'+mode]={}
            for k in keys:
                choices=[v for v in rows if v['arm']==arm and v['id']==k and v['mode']==mode]
                check(len(choices)==3,'three seeds')
                best=min(choices,key=lambda r:(-r['blind_pass'],-r['geom'],r['max_risk'],r['E85'],r['cut'],r['seed']))
                table[k]=best['seed']
                for q in choices:q['best3']=q is best
    check(len(rows)==len(angles)==219,'generation count')
    pin(W/'angles.json',angles)
    pin('GENERATION_LOCK.json',dict(decision=sha(LOCK),files=manifest,proposal_count=len(rows),picks=picks,
        rank=['-blind_pass','-geom','max_risk','E85','cut','seed']))
    return keys,sm,rows

def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'cpu only')
    d=lock26()
    keys,sm,rows=seal(d)
    ref=read(sealed(M25,'SCORING.json'))
    fixed(M25W/'scored.json',ref['rows'])
    archived=read(M25W/'scored.json')
    small=[r for r in archived['sm'] if r['panel']!='A' and r['mode']=='A3' and r['pocket'] in keys[:10]+sm]
    check(len(small)==60,'SM pairs')
    for r in small:
        if r['success']:
            f=r['file']
            src=M25W/f['path']
            fixed(src,f['sha256'])
            dst=W/'replayed_sm'/(f['sha256']+'.rdmol')
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():shutil.copyfile(src,dst)
            fixed(dst,f['sha256'])
            f['path']=str(dst.relative_to(W))
    fixed(E/'code/vina_worker4.py','840080a70fb40bfe4b8493f4a19ec54b7f9973c2d6c2762ea378861b01351ec8')
    env=dict(os.environ,PYTHONPATH=str(R/'code'))
    subprocess.run([str(VINA.parent.parent/'ecloudgen/bin/python'),'-B',str(R/'code/rama.py')],env=env,check=True)
    rama=read(W/'rama.json')
    src=Source(test=True)
    boxes,_=score.pockets()
    train=read(W/'sets.json');meta=read(W/'chains.json')
    bank={meta[k]['seq'] for k in train['pool']}
    training={meta[k]['seq'] for k in train['train']}
    folders={}
    for k in keys+sm:
        c=cross_sm(src,k,boxes) if k in sm else pep_case(k)
        folder=W/'vina_pep'/k
        folder.mkdir(exist_ok=True,parents=True)
        write(folder/'reference.pdb',c.prot)
        ligands={} if k in sm else dict(native=c.m)
        for r in rows:
            if r['id']!=k:continue
            pocket_scores(c,r)
            r.update(novel=int(r['seq'] not in bank),train_novel=int(r['seq'] not in training),native=c.seq,
                aar=float(np.mean([i==j for i,j in zip(r['seq'],c.seq,strict=True)])) if k in keys else None,
                rama_allowed=rama[r['tag']],rama_total=r['length']-2,soft=int(r['pairs75']>0))
            r['success']=r['blind_pass'] if k in sm else int(r['geom'] and r['coverage']>=.5)
            r['strict']=int(r['success'] and not r['soft'])
            ligands[r['tag']]=molecule(r['file'])
        if k in sm:plan(folder,c.receptor,ligands,c.box['center'],c.box['size'])
        else:plan(folder,folder/'reference.pdb',ligands,c.xyz.mean(0))
        old=read(M25W/'vina_pep'/k/'score_plan.json')
        new=read(folder/'score_plan.json')
        check(all(old[z]==new[z] for z in ['size','center']),'Vina box')
        folders[k]=folder
    n=min(24,len(os.sched_getaffinity(0)))
    stats=dict(vina='1.2.5',meeko='0.7.1',seed=642014,workers=n,cpu=1,steps=200,spacing=.375,slots=219,
        crystal=21,SM_reused=60,source=ref['rows'],generation_lock=sha(R/'GENERATION_LOCK.json'),receptors={})
    scores={}
    status('CPU',workers=n,pockets=len(folders))
    with ThreadPoolExecutor(n) as pool:
        pending={pool.submit(one,('pep',f)):k for k,f in folders.items()}
        for future in as_completed(pending):
            k=pending[future]
            v=future.result()
            check(v['receptor']==ref['receptor_hashes'][k],'receptor drift '+k)
            stats['receptors'][k]=v['receptor']
            scores[k]=v['results']
            status('SCORED',count=len(scores))
    for r in rows:
        values=scores[r['id']]
        r.update(energy(values[r['tag']]))
        if 'native' in values:
            for key,v in energy(values['native']).items():
                r['Native'+key]=v
                if v is not None and r[key] is not None:
                    r['delta'+key]=r[key]-v
                    r['IMP'+key]=int(r[key]<v)
    stats['missing']=sum(r['Score'] is None or r['Min'] is None for r in rows)
    write(W/'scored.json',dict(sm=small,pep=rows))
    write('SCORING.json',dict(stats,rows=sha(W/'scored.json')))
if __name__=='__main__':guard(run)
