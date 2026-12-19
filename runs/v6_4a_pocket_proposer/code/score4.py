"""Score only gate passers plus matched precursors and locked native controls. No replacement of original outcomes."""
from quality4 import *
from lock4 import VINA
from witness4 import Solver
from concurrent.futures import ThreadPoolExecutor,as_completed
import time

def recheck(x,m,pk,task,sol):
    # x is in world coordinates. For a generated molecule, fit *its own* rigid templates
    # to its current atom indices to restore the virtual directions after Vina.
    allp,real=protein_xyz(pk)
    o=task['output'] if task is not None else {}
    n=len(o.get('frag',x))
    c=geom(m,x,allp,n,o.get('links',()))
    cx=not (c['protein'] or c['intra'] or c['added_angles_lt85'])
    ok=Chem.SanitizeMol(Chem.Mol(m),catchErrors=True)==Chem.SanitizeFlags.SANITIZE_NONE and len(Chem.GetMolFrags(m))==1
    pairs=[np.linalg.norm(x[b.GetBeginAtomIdx()]-x[b.GetEndAtomIdx()]) for b in m.GetBonds()]
    assert np.isfinite(pairs).all()
    result=dict(contacts=c,connected_valid=bool(ok),angles_pass=not c['angles_lt85'],bond_span=[float(min(pairs)),float(max(pairs))])
    if task is None:
        result.update(pass_geometry=bool(cx and ok),virtual=None,reason='Native has no predicted virtual slot. Check contacts and connectivity only, report angle and bond span.')
        return result
    # Region and rigid-body consistency are checked independently of clash detection.
    p=allp[real];center=p.mean(0);limit=.85*float(np.sqrt(np.square(p-center).sum(1).mean()))+1.
    sel=o['suffix'] if o['adopt'] else o['raw']
    layout=sol.layouts.get(tuple(sol.keys[t] for t in task['bag']))
    frag=layout.atom_fragment.numpy()
    assert frag.tolist()==o['frag'] and len(frag)==n
    cols=layout.q.numpy();tips=layout.tips.numpy()
    centers=[];rots=[];rigid_error=0.;out_region=0
    for f,b in enumerate(layout.bodies):
        fit=x[:n][frag==f];u=cols[frag==f];center_f=fit.mean(0)
        U,S,Vt=np.linalg.svd((u-u.mean(0)).T@(fit-center_f))
        if np.linalg.det(U@Vt)<0:U[:,-1]*=-1
        rot=U@Vt;rots.append(rot);centers.append(center_f)
        gap=float(np.linalg.norm((u-u.mean(0))@rot+center_f-fit,axis=1).max())
        rigid_error=max(rigid_error,gap)
        near=np.linalg.norm(fit[:,None]-p[None,:],axis=-1).min()
        out_region+=int(np.linalg.norm(center_f-center)>limit or near>5.)
        assert np.isfinite([gap,near]).all()
    lengths=[];errors=[];directions=[]
    for e,k in json.loads(sel['output']).items():
        e=int(e);a,b=layout.site_atom[layout.pairs[e]].tolist();i,j=layout.options[e][int(k),:2].tolist()
        d=x[b]-x[a];length=float(np.linalg.norm(d));d=d/max(length,1e-6)
        lengths.append(length)
        dl=tips[i]-cols[a];dr=tips[j]-cols[b]
        errors.append(abs(length-.5*float(np.linalg.norm(dl)+np.linalg.norm(dr))))
        for pt,delta,direction in ((a,dl,d),(b,dr,-d)):
            f=frag[pt]
            if int(layout.bodies[f]['rank'])>=2:
                directions.append(float((delta@rots[f])@direction/max(np.linalg.norm(delta),1.e-6)))
    assert lengths and np.isfinite(lengths+errors+directions).all()
    good=ok and cx and not out_region and rigid_error<.002 and min(lengths)>=1.10 and max(lengths)<=2.0 and max(errors)<=.35 and min(directions,default=1.)>=.35
    result.update(pass_geometry=bool(good),out_region=out_region,rigid_error_A=rigid_error,cross_lengths=lengths,
            target_max_A=max(errors),min_direction_cos=min(directions,default=None))
    return result

def receptor(path,folder):
    # Standard amino-acid residues only. Reject incomplete side chains explicitly,
    # leave template assignment, terminal chemistry and Gasteiger charges to Meeko.
    counts=dict(ALA=5,ARG=11,ASN=8,ASP=8,CYS=6,GLN=9,GLU=9,GLY=4,HIS=10,ILE=8,LEU=8,
            LYS=9,MET=8,PHE=11,PRO=7,SER=6,THR=7,TRP=14,TYR=12,VAL=7)
    residues=defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.startswith(('ATOM  ','HETATM')):continue
        k=line[17:20].strip();a=line[12:16].strip()
        if k not in counts or line[16] not in (' ','A') or a.lstrip('0123456789').startswith(('H','D')):continue
        key=k,line[21:27]
        residues[key].setdefault(a,line[:16]+' '+line[17:])
    kept={k:v for k,v in residues.items() if {'N','CA','C','O'}<=set(v) and len(set(v)-{'OXT'})==counts[k[0]]}
    path0=folder/'protein.pdb'
    path0.write_text(''.join(line+'\n' for v in kept.values() for line in v.values())+'END\n')
    return dict(standard=len(residues),complete=len(kept),input_sha=sha(path),prepared_pdb_sha=sha(path0))
def process(folder):
    env=dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (folder/'worker.log').open('x') as f:
        subprocess.run([str(VINA/'python'),'-B',str(R/'code/vina_worker4.py'),str(folder)],cwd=folder,env=env,check=True,
                       stdout=f,stderr=subprocess.STDOUT)
    return read(folder/'result.json')
def skip(note,**extra):
    write('SCORING.json',dict(status='SKIPPED',reason=note,**extra))
    state('4-score','可选打分未执行，原因已记录')
def run():
    cfg=read('CONFIG.json')['scoring']
    assert (R/'logs/quality4.exit').read_text().strip()=='0'
    bin_names=('gnina','smina','vina','mk_prepare_receptor.py','mk_prepare_ligand.py')
    installed={k:bool(shutil.which(k) or (VINA/k).is_file()) for k in bin_names}
    if cfg['engine']!='vina' or not (VINA/'python').exists() or not all(installed[n] for n in bin_names[2:]):
        return skip('Locked Vina / Meeko preparation environment unavailable',installed=installed)
    assert all(sha(VINA/k)==v for k,v in cfg['detected'].items())
    state('4-score','用已安装的 Vina 固定盒子评估通过门控的分子、组装裸核和锁定参考')
    doc,plan,jobs,attempts,pockets,refs,detail,files,training,known=prepare()
    sol=Solver()
    base=BIG/'scoring';base.mkdir()
    selected=defaultdict(list)
    for v in jobs:
        if v['output']['success']:selected[v['pocket']].append(v)
    if not selected:return skip('No passing final molecule',installed=installed)
    visits=defaultdict(dict);results={};motions={};cfgs={}
    started=time.monotonic()
    for i,r in enumerate(plan):
        h=r['pocket']
        if h not in selected:continue
        folder=base/f'protein_{i:02}';folder.mkdir()
        allp,real=protein_xyz(pockets[h]);p=allp[real]
        size=np.maximum(np.float32(24),np.ptp(p,axis=0)+12.)
        center=(p.max(0)+p.min(0))*.5
        visits[h]['native']=(refs[h]['full'],None)
        for v in selected[h]:
            for key in ('bare','full'):
                visits[h][f'{v["slot"]}_{key}']=(getmol(v,key),v)
        f=files[h]
        if not f.exists():results[h]=dict(status='SKIPPED',reason='No target receptor PDB');continue
        assert sha(f)==h
        rc=receptor(f,folder)
        info=dict(center=center.tolist(),size=size.tolist(),protein=rc,items=[])
        for label,(m,task) in visits[h].items():
            mol=normalize_stereo(m);mol.SetProp('_Name',label)
            with Chem.SDWriter(str(folder/(label+'.sdf'))) as w:w.write(mol)
            info['items'].append(dict(tag=label,heavy=mol.GetNumHeavyAtoms()))
        write(folder/'score_plan.json',info)
        cfgs[h]=info
        if not rc['complete']:results[h]=dict(status='SKIPPED',reason='No complete standard residues');continue
        motions[h]=folder
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures={executor.submit(process,folder):h for h,folder in motions.items()}
        for future in as_completed(futures):
            h=futures[future];results[h]=future.result()
            state('4-score',f'受体打分记录已返回 {len(results)} / {len(selected)} 个口袋')
    rows=[];paired_deltas=defaultdict(list);versions={};attempted=0
    folder=R/'scoring';folder.mkdir()
    import io
    with gzip.open(folder/'original.sdf.gz','wt') as fo,gzip.open(folder/'optimized.sdf.gz','wt') as fu,Chem.SDWriter(fo) as wr,Chem.SDWriter(fu) as wo:
        for i,r in enumerate(plan):
            h=r['pocket']
            if h not in selected:continue
            x=results[h];versions.update({k:x[k] for k in ('rdkit','vina','meeko') if k in x})
            values={}
            for label,(m,task) in visits[h].items():
                attempted+=1
                key=label.split('_')[-1]
                q=x['results'][label] if x['status']=='OK' else dict(status='SKIPPED',reason=x['reason'])
                rec=dict(pocket=h,label=label,kind=key,method=task['method'] if task else 'native',
                         slot=task['slot'] if task else None,status=q['status'])
                title=f'P{i:02}_{label}'
                m=normalize_stereo(m);m.SetProp('_Name',title)
                wr.write(m)
                if q['status']!='OK':
                    rec['reason']=q['reason'];rows.append(rec);continue
                coords=np.asarray(q['optimized'],np.float32)
                assert coords.shape==(m.GetNumAtoms(),3) and np.isfinite(coords).all()
                o=normalize_stereo(conformer(m,coords));o.SetProp('_Name',title);wo.write(o)
                raw=recheck(m.GetConformer().GetPositions().astype('f4'),m,pockets[h],task,sol)
                check=recheck(coords,o,pockets[h],task,sol)
                same=stereo_key(m)==stereo_key(o)
                rec.update(name=title,before=q['before'],after=q['after'],atom_to_pdbqt=q['index_to_pdbqt_serial'],
                    unchanged_stereo=same,raw_check=raw,optimized_check=check,optimized_valid=bool(same and check['pass_geometry']))
                values[label]=rec;rows.append(rec)
            for task in selected[h]:
                j=task['slot']
                if f'{j}_bare' not in values or f'{j}_full' not in values:continue
                a,b=values[f'{j}_bare'],values[f'{j}_full']
                refs0=values.get('native')
                pair=dict(slot=j,pocket=h,added=task['output']['added'],post_valid=a['optimized_valid'] and b['optimized_valid'])
                for stage in ('before','after'):
                    pair[stage]=dict(bare=a[stage][0],full=b[stage][0],change=b[stage][0]-a[stage][0],
                        native=refs0[stage][0] if refs0 else None,vs_native=b[stage][0]-refs0[stage][0] if refs0 else None)
                paired_deltas[task['method']].append(pair)
    write(folder/'details.json',rows)
    write(folder/'pairs.json',paired_deltas)
    stats={}
    for method in doc['sampler']['groups']:
        pairs=paired_deltas[method]
        stats[method]=dict(eligible=sum(x['method']==method for vs in selected.values() for x in vs),n=len(pairs),
            after_pass_both=sum(p['post_valid'] for p in pairs),post_pass_full=sum(z.get('optimized_valid',False) for z in rows if z['kind']=='full' and z['method']==method),
            paired={s:{k:dist([p[s][k] for p in pairs]) for k in ('bare','full','change','native','vs_native')} for s in ('before','after')},
            added_only={s:dist([p[s]['change'] for p in pairs if p['added']]) for s in ('before','after')})
    n=sum(z['status']=='OK' for z in rows)
    write('SCORING.json',dict(status=('COMPLETED' if n==len(rows) else 'PARTIAL' if n else 'SKIPPED'),n=n,attempted=attempted,
        reason=None if n else 'No usable receptor-ligand preparations',skipped=Counter(z['reason'] for z in rows if z['status']!='OK'),
        settings=cfg,installed=installed,versions=versions,units='Vina kcal/mol, first total energy component. No CNN score. All reported changes are full minus bare.',
        controls='Complete standard residues, altloc A. Rigid macrocycles. Restore heavy atom indices via Meeko INDEX MAP. Vina 200 local steps. No global search or alignment.',
        regating='Frozen template cross-length, rank >=2 direction, region, complete contacts, added angles, RDKit and stereo. Generated body Kabsch errors <0.002 A. Native has no predicted link template. Never change initial success.',
        targets={h:dict(center=v['center'],size=v['size'],protein=v['protein']) for h,v in cfgs.items()},by_method=stats,seconds=time.monotonic()-started))
    state('4-score',f'Vina 成功返回 {n} / {attempted} 份成对优化前后读数，原始成功统计保持不变')
if __name__=='__main__':execute('4-score',run)
