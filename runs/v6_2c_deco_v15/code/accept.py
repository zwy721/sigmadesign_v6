"""Read-only evaluation of the primary checkpoint and paired 3D replay."""
from collections import defaultdict
import random
import pickle
import numpy as np
import torch
from rdkit import Chem
from sigmadesign.joint.pocket_frame import ProteinFrame
from sigmadesign6.common import table,rows,read,sha,write,T
from sigmadesign6.physical import conformer
from placement import place_decor
from protocol import C,G,OLD,R,KEYS,LABELS,update,probs,score


def physical(ds,prob):
    # This sealed v6-1 cache supplies RDKit bond tables and reference conformers only.
    # No original atom tags/features or truth coordinates enter inference.
    assert sha(T/'cache.pkl')==read(T/'SPLIT_AUDIT.json')['cache_sha256']
    with (T/'cache.pkl').open('rb') as f:
        parents,samples,splits=pickle.load(f)
    groups=defaultdict(list)
    assert set(splits['val_unseen_parents'])==set(ds.byid)
    for i in splits['val_unseen_parents']:
        groups[ds.byid[i]['parent']].append(i)
    rng=random.Random(62003)
    chosen=[rng.choice(groups[g]) for g in rng.sample(sorted(groups),200)]
    historic=[(int(x['id']),int(x['graph'])) for x in rows(T/'physical_200.csv')]
    assert [(i,ds.byid[i]['parent']) for i in chosen]==historic
    byid=dict(zip(ds.byid,np.split(prob,ds.panels[C].cuts),strict=True))
    cases=R/'cases'
    cases.mkdir(exist_ok=True)
    exports,paired,events=[],[],[]
    for i in chosen:
        r=ds.byid[i]
        g=r['parent']
        p=parents[g]
        s=dict(samples[i],tips=r['tips'])
        assert s['g']==g and s['psha']==r['pocket_sha256']
        assert np.array_equal(r['xyz'],s['xyz'][p['keep']])
        for field in ('atom','active','port_occupied','side'):
            assert np.array_equal(r[field],p[field])
        snap=ds.pockets.get(s['psha'])
        protein=snap['graph']['pos'].numpy().astype(float)
        row=dict(id=i,parent=g,seen_murcko=r['seen_murcko'])
        for mode in ('raw','gated'):
            vals,actions,mol,xyz=place_decor(p,s,protein,byid[i],mode=='gated')
            row.update({mode+'_'+k:v for k,v in vals.items()})
            for act in actions:
                if act['top']!=act['chosen'] or act['near_planar_ambiguous'] or act['trials'][0]['rejected_by']:
                    events.append(dict(id=i,mode=mode,**act))
        paired.append(row)
        if vals['valid'] and vals['attached'] and len(exports)<10:
            frame=ProteinFrame(**snap['frame'])
            meta=dict(id=i,parent=g,pocket_sha256=s['psha'],added=vals['attached'])
            for tag,m,coord in [('prediction',mol,xyz),('reference',Chem.Mol(p['truth']),s['xyz'])]:
                world=frame.world_points(torch.as_tensor(coord,dtype=torch.float64)).numpy()
                obj=conformer(m,world)
                obj.SetProp('_Name',f'{i}_{tag}')
                obj.SetProp('pair_id',str(i))
                obj.SetProp('pocket_sha256',s['psha'])
                dest=cases/f'{i}_{tag}.sdf'
                with Chem.SDWriter(str(dest)) as w:
                    w.write(obj)
                supplier=Chem.SDMolSupplier(str(dest),removeHs=False)
                check=supplier[0]
                assert len(supplier)==1 and check is not None and check.GetNumAtoms()==len(world)
                assert check.GetNumBonds()==obj.GetNumBonds()
                assert [a.GetAtomicNum() for a in obj.GetAtoms()]==[a.GetAtomicNum() for a in check.GetAtoms()]
                error=float(np.abs(check.GetConformer().GetPositions()-world).max())
                assert error<.001
                meta[tag]=dest.name
                meta[tag+'_max_abs_A']=error
            exports.append(meta)
    assert len(exports)==10 and len({r['parent'] for r in paired})==200
    table(cases/'index.csv',exports)
    table(R/'physical_200.csv',paired)
    write(R/'placement_events.json',events)
    out=dict(seed=62003,parents=200,matched_original_ids=True,pairs_exported=len(exports),sdf_readback=2*len(exports),
             unseen_murcko_parents=sum(1-r['seen_murcko'] for r in paired),
             fallback_ids=[r['id'] for r in paired if r['gated_fallbacks']])
    for mode in ('raw','gated'):
        out[mode]={k:sum(r[mode+'_'+k] for r in paired) for k in
            ('valid','attached','fallbacks','protein_clash','intra_clash','new_protein_clash','new_intra_clash','ambiguous_placements')}
        out[mode]['decorated']=sum(r[mode+'_attached']>0 for r in paired)
    return out


def delta(a,b):
    return {k:a[k]-b[k] for k in KEYS}


@torch.no_grad()
def accept(ds,enc,dec,steps,best,weight):
    update('测试 A 与 A-GEOM')
    ck=torch.load(weight,map_location='cpu',weights_only=True)
    assert ck['step']==best and ck['config_sha256']==sha(R/'CONFIG.json') and tuple(ck['labels'])==LABELS
    dec.load_state_dict(ck['decoder'],strict=True)
    dec.eval().requires_grad_(False)
    cond=ds.predict(enc,dec,C)
    p=probs(cond)
    A=ds.panels[C].scores(p,ds.panels[C].masks)
    assert abs(score(A['unseen'])-ck['score'])<1e-8
    ref=read(OLD/'DEEP_AUDIT.json')
    base={k:v['clear'] for k,v in {**{k:ref[k] for k in ('all','seen','unseen')},**ref['layers']}.items()}
    for k,v in base.items():
        assert v['sites']==A[k]['sites']
    geom=ds.panels[G].scores(probs(ds.predict(enc,dec,G)),('all','seen','unseen'))
    res=dict(steps=steps,best_step=best,score=ck['score'],checkpoint_sha256=sha(weight),A=A,A_GEOM=geom,
             v61a_clear=base,delta_vs_clear={k:delta(A[k],v) for k,v in base.items()},
             exclude_920={k:delta(A[new],A[k]) for k,new in [('all','no920'),('seen','seen_no920'),('unseen','unseen_no920')]})
    write(R/'TEST_A.json',res)
    groups=('all','seen','unseen')
    B={'normal':{k:A[k] for k in groups}}
    for mode in ('null','shuffle'):
        update('测试 B · '+mode)
        logits=ds.predict(enc,dec,C,mode)
        if mode=='null':
            uncond=logits
        B[mode]=ds.panels[C].scores(probs(logits),groups)
        B[mode+'_drop']={k:delta(A[k],B[mode][k]) for k in groups}
    B['shuffle_sha256']=sha(T/'shuffle.csv')
    cfg={}
    for scale in (1.,1.2,1.4,1.6):
        # s=1 is the conditioned prediction exactly, avoiding cancellation noise.
        z=cond if scale==1 else uncond+scale*(cond-uncond)
        if not torch.isfinite(z).all():
            raise FloatingPointError('CFG')
        m=ds.panels[C].scores(probs(z),groups)
        cfg[str(scale)]=dict(metrics=m,delta={k:delta(m[k],A[k]) for k in groups},
                              delta_score={k:score(m[k])-score(A[k]) for k in groups})
    res.update(B=B,CFG=cfg)
    write(R/'TEST_B.json',dict(B=B,CFG=cfg))
    update('测试 C · 200 例同父体同配对挂接')
    res['C']=physical(ds,p)
    write(R/'TEST_C.json',res['C'])
    write(R/'RESULTS.json',res)
    return res

