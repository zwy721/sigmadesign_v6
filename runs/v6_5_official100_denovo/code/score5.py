"""Post-generation CPU stage. The only evaluation path that loads native molecules."""
from common5 import *
import numpy as np,torch
from collections import defaultdict
from gpu5 import load_proteins
from quality4 import describe,protein_xyz,normalize_stereo,sdf_check,stereo_key,conformer,tag
from score4 import recheck,receptor,VINA
from generate4 import logrow
from rdkit import Chem
from rdkit.Chem import Crippen,Lipinski,Descriptors
from witness_b import Solver
from witness4 import independent_check
from draw4 import proposal_seed
SCORE=EXT/'scoring'
def folder(i):return SCORE/f'P{i:03}'
def mol(row,k):
    v=row['files'][k]
    path=EXT/row['method']/v['path']
    assert path.is_relative_to(EXT/row['method']) and sha(path)==v['sha256']
    m=Chem.Mol(path.read_bytes())
    assert m.GetNumConformers()==1 and np.isfinite(m.GetConformer().GetPositions()).all()
    assert len(Chem.GetMolFrags(m))==1 and m.GetNumAtoms()==m.GetNumHeavyAtoms()
    return normalize_stereo(m)
def native(i,r,check):
    src=RAW/r['ligand']
    assert int(r['id'])==i==check['id'] and sha(src)==check['ligand_sha']
    m=Chem.MolFromMolFile(str(src),sanitize=True,removeHs=True,strictParsing=True)
    assert m is not None and len(Chem.GetMolFrags(m))==1 and m.GetNumHeavyAtoms()==m.GetNumAtoms()
    assert m.GetConformer().Is3D() and np.isfinite(m.GetConformer().GetPositions()).all()
    return normalize_stereo(m)
def validate(sol):
    done=read('GENERATION_DONE.json')
    assert done['training_steps']==0 and done['slots']==2000
    assert lock_inputs()==read('INPUT_LOCK.json')
    cfg=read('STAGE0_SEAL.json')
    for k,v in dict(config='CONFIG.json',slots='SLOTS.json',cache='protein/CACHE.json',exposure='EXPOSURE_OFFICIAL100.json',inputs='INPUT_LOCK.json').items():
        assert sha(R/v)==cfg[k]
    for k,h in cfg['code'].items():assert sha(R/'code'/k)==h
    ids=read('SLOTS.json')['pockets']
    summary={}
    allrows={}
    for arm in ARMS:
        folder0=R/arm
        frozen=read(folder0/'FROZEN_AFTER.json')
        assert frozen['before']==frozen['after']==oldread('BACKEND_SMOKE_TEST.json')['before']
        assert sha(folder0/'TASKS.jsonl')==frozen['jobs_sha']==done['arms'][arm]
        assert sha(folder0/'PROPOSALS.jsonl')==frozen['proposals_sha']
        rows=allrows[arm]=jsonl(folder0/'TASKS.jsonl')
        proposals=defaultdict(list)
        for p in jsonl(folder0/'PROPOSALS.jsonl'):proposals[p['slot']].append(p)
        assert len(rows)==1000 and set(proposals)==set(range(1000))
        for j,x in enumerate(rows):
            h=ids[j//10]['pocket']
            assert (x['slot'],x['id'],x['method'],x['seed'])==(j,j//10,arm,SEEDS[j%10])
            assert x['pocket']==x['backend_target']==h
            items=proposals[j]
            assert 1<=len(items)==x['attempts']<=8
            assert x['first_ok']==int(items[0]['status']=='feasible') and x['bag']==items[-1]['bag']
            assert x['accepted']==(items[-1]['status']=='feasible') and (x['accepted'] or len(items)==8)
            for k,p in enumerate(items):
                assert (p['id'],p['pocket'],p['seed'],p['attempt'])==(x['id'],h,x['seed'],k+1)
                assert p['proposal_seed']==proposal_seed(h,x['seed'],k)
                assert p['nodes']<=25000 and p['status'] in ('feasible','budget_exceeded','proven_infeasible')
                if p['status']=='feasible':
                    assert k==len(items)-1 and p['layout_total']<=250000 and 2<=len(p['bag'])<=10
                    assert independent_check(sol.bank,tuple(sol.keys[u] for u in p['bag']),p['witness'])
            y=x['output']
            assert y['backend']==x['accepted'] and y['strict']==int(y['success'] and y['added']>0)
            if y['backend']:assert y['layout_total']==x['layout_total']
            if y['success']:
                assert y['valid_final'] and y['bare_success'] and y['connected'] and y['physical']
                assert set(x['files'])=={'bare','full'}
            if 'final_contacts' in y:
                assert y['final_contacts']['new_intra']==y['final_contacts']['new_protein']==0
                assert y['deco']['occupied_edits']==y['deco']['chiral_nonzero']==0
        summary[arm]=dict(tasks=len(rows),proposals=sum(map(len,proposals.values())),verified=sum(r['accepted'] for r in rows),
                          first=sum(x['first_ok'] for x in rows),success=sum(x['output']['success'] for x in rows))
    paired=0
    for a,b in zip(*allrows.values(),strict=True):
        assert (a['pocket'],a['seed'])==(b['pocket'],b['seed'])
        if a['accepted'] and b['accepted']:
            assert a['output']['seeds']==b['output']['seeds']
            paired+=1
    write('TASK_AUDIT.json',dict(summary=summary,paired_streams=paired,denominators=[1000,100],W1='in protocol only',training_steps=0))
    return allrows

def chem(m,training,nat=None):
    d,fp=describe(m,training,nat)
    d.update(LogP=Crippen.MolLogP(m),HBD=Lipinski.NumHDonors(m),HBA=Lipinski.NumHAcceptors(m),SA_norm=(10.-d['SA'])/9.)
    v=sum((d['MW']>500,d['LogP']>5,d['HBD']>5,d['HBA']>10))
    assert 0<=d['SA_norm']<=1 and np.isfinite(d['LogP'])
    d.update(violations=v,Lipinski=int(v==0),Lipinski_le1=int(v<=1))
    return d,fp
def itemtag(arm,j,kind):return ('B' if arm=='4a-B' else 'R')+f'{j:04}_{kind}'
def prepare(data,pockets):
    table=panel()
    checks=read('OFFICIAL100_POCKETS_AUDIT.json')['records']
    exp=read('EXPOSURE_OFFICIAL100.json')['per_pocket']
    union=gzrows('train')+gzrows('geom_train_tokens')
    training=({x['inchi14'] for x in union},{x['scaffold'] for x in union})
    visits={};cfgs={}
    state('2-chem','核查原生配体、世界坐标结构和 CD+GEOM 新颖度，准备全量 Vina 打分')
    with (R/'MOLECULES.jsonl').open('x') as f,gzip.open(R/'GENERATED_WORLD.sdf.gz','xt') as fo,Chem.SDWriter(fo) as writer:
        for i,r in enumerate(table):
            h=checks[i]['pocket']
            pk=pockets[h]
            allp,real=protein_xyz(pk);p=allp[real]
            d=folder(i);d.mkdir()
            protein=RAW/r['pocket']
            assert sha(protein)==h
            rc=receptor(protein,d)
            control=dict(center=((p.max(0)+p.min(0))*.5).tolist(),size=np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist(),
                         protein=rc,items=[])
            def add(label,arm,kind,m,task,mw):
                m.SetProp('_Name',label)
                with Chem.SDWriter(str(d/(label+'.sdf'))) as w:w.write(m)
                control['items'].append(dict(tag=label,kind=kind,arm=arm,MW=mw,heavy=m.GetNumHeavyAtoms()))
                visits[i,label]=(m,task)
            ref=native(i,r,checks[i]);base=chem(ref,training)
            assert base[0]['inchi14']==exp[i]['inchi14']
            logrow(f,dict(id=i,method='native',kind='native',tag='native',slot=None,values=base[0]))
            add('native','native','native',ref,None,base[0]['MW'])
            for arm,rows in data.items():
                for task in rows[i*10:i*10+10]:
                    assert task['pocket']==h
                    j=task['slot']
                    for kind in ('bare','full'):
                        if kind not in task['files']:continue
                        m=mol(task,kind)
                        label=itemtag(arm,j,kind)
                        m.SetProp('_Name',label);writer.write(m)
                        if not task['output']['success']:continue
                        info,_=chem(m,training,base)
                        logrow(f,dict(id=i,method=arm,slot=j,seed=task['seed'],tag=label,kind=kind,values=info))
                        add(label,arm,kind,m,task,info['MW'])
            write(d/'score_plan.json',control)
            cfgs[i]=control
    write('VINA_INPUTS.json',dict(boxes={i:{k:v for k,v in c.items() if k!='items'} for i,c in cfgs.items()},
         n=len(visits),training_union=dict(records=len(union),inchi14=len(training[0]),murcko=len(training[1]))))
    return visits

def evaluate(visits,pockets,sol):
    completed=read(SCORE/'completed.json')
    assert completed['tasks_sha']==sha(SCORE/'dock_tasks.json') and completed['policy_sha']==sha(R/'DOCK_BUDGET.json')
    requested=set(map(tuple,read(SCORE/'dock_tasks.json')))
    assert len(requested)==completed['selected'] and all((i,'native') in requested for i in range(100))
    assert all(k in visits and not k[1].endswith('bare') for k in requested)
    rs=[read(folder(i)/'result.json') for i in range(100)]
    panel0=read('SLOTS.json')['pockets']
    counts=Counter()
    state('2-check','复查优化前后结构、几何、碰撞与立体信息')
    with gzip.open(R/'VINA_DETAILS.jsonl.gz','xt') as fd,gzip.open(R/'VINA_MIN_WORLD.sdf.gz','xt') as fo,Chem.SDWriter(fo) as writer:
        for (i,label),(m,task) in visits.items():
            h=panel0[i]['pocket']
            pk=pockets[h];d=folder(i);r=rs[i]
            q=r['results'][label] if r['status']=='OK' else dict(status='SKIPPED',reason=r['reason'])
            kind=label.split('_')[-1]
            row=dict(id=i,tag=label,kind=kind,method=task['method'] if task else 'native',slot=task['slot'] if task else None,
                seed=task['seed'] if task else None,added=task['output']['added'] if task else None,status=q['status'],score=None,min=None,dock=None)
            counts['attempted']+=1
            if q['status']=='OK':
                x=np.asarray(q['optimized'],np.float32)
                assert x.shape==(m.GetNumAtoms(),3) and np.isfinite(x).all()
                optimized=normalize_stereo(conformer(m,x));optimized.SetProp('_Name',f'P{i:03}_'+label)
                writer.write(optimized)
                raw=recheck(m.GetConformer().GetPositions().astype('f4'),m,pk,task,sol)
                check=recheck(x,optimized,pk,task,sol)
                same=stereo_key(m)==stereo_key(optimized)
                row.update(score=q['before'][0],min=q['after'][0],before_terms=q['before'],after_terms=q['after'],
                     atom_to_pdbqt=q['index_to_pdbqt_serial'],unchanged_stereo=same,raw_check=raw,optimized_check=check,
                     optimized_valid=bool(same and check['pass_geometry']))
                counts['local_valid_score']+=1
            else:row.update(reason=q['reason'])
            if (i,label) in requested:
                dc=read(d/(label+'.dock.json'))
                assert (dc['id'],dc['tag'])==(i,label)
                if dc['status']=='OK':
                    assert sha(d/(label+'.poses.pdbqt'))==dc['pose_sha'] and sha(d/(label+'.pdbqt'))==dc['input_sha']
                    row.update(dock=dc['dock'],dock_terms=dc['energies'][0],dock_pose_sha=dc['pose_sha'])
                    counts['global_valid_score']+=1
                else:row.update(dock_reason=dc['reason'])
                counts['global_requested']+=1
            else:row['dock_reason']='precursor: Score and Min only' if kind=='bare' else 'outside first-three Dock budget'
            logrow(fd,row)
    assert counts['global_requested']==len(requested)
    write('SCORE_DONE.json',dict(counts=counts,elapsed=completed['seconds'],details_sha=sha(R/'VINA_DETAILS.jsonl.gz'),
        molecules_sha=sha(R/'MOLECULES.jsonl'),budget_sha=sha(R/'DOCK_BUDGET.json')))
    state('2-complete','CPU 打分和优化后几何复核完成',counts=counts)
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    assert read('STATE.json')['stage']=='1-complete' and not (R/'ERROR.json').exists()
    assert not SCORE.exists()
    SCORE.mkdir()
    bind();sol=Solver()
    data=validate(sol)
    pockets=load_proteins()
    visits=prepare(data,pockets)
    state('2-vina','启动单线程 Vina 的 CPU 多进程打分、测速与预算判定',n=len(visits))
    env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    subprocess.run([str(VINA/'python'),'-B','-u',str(R/'code/vina5.py')],env=env,check=True)
    evaluate(visits,pockets,sol)
    assert not torch.cuda.is_initialized()
if __name__=='__main__':execute('2-score',run)
