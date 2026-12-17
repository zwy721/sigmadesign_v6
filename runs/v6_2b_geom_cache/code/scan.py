"""Create reusable partitions and first-conformer poses. Never iterate the GEOM directory."""
from shared import *

def scan_one(job):
    i,offset,size=job
    r=dict(i=i)
    stage='decode'
    try:
        buf=os.pread(fd,size,offset)
        assert len(buf)==size
        m=Chem.Mol(buf)
        assert m is not None and m.GetNumConformers()==1
        m=Chem.RemoveHs(m)
        if any(a.GetAtomicNum()==1 for a in m.GetAtoms()):return r,'explicit_H'
        if any(a.GetAtomicNum() not in prior.ELEMENTS for a in m.GetAtoms()):return r,'element'
        if len(Chem.GetMolFrags(m))!=1:return r,'disconnected'
        if not 8<=m.GetNumHeavyAtoms()<=50:return r,'size'
        stage='identity'
        fp=prior.fingerprints(m);overlap=hits(fp,prior.deny)
        if overlap:return dict(r,hits=overlap),'excluded_identity'
        r['fp']=fp
        if split=='val' and fp[1] in train_ik:return r,'train_key'
        stage='read_observation'
        sdf=Q/'tmp'/('worker_'+str(os.getpid())+'.sdf')
        try:
            Chem.MolToMolFile(m,str(sdf))
            obs=rg.read_observation(prior.lib,sdf)
        finally:sdf.unlink(missing_ok=True)
        assert Chem.MolToSmiles(obs.molecule,isomericSmiles=False)==fp[0]
        xyz=m.GetConformer().GetPositions()[obs.source_sdf_ids]
        finite(xyz)
        assert np.max(np.abs(xyz-obs.xyz))<.00011
        stage='partition'
        p,status=partition(obs)
        if not p:return r,status
        r.update(p);r['xyz']=xyz
        if p['full'] and p['n']>=2 and p['all_single'] and p['tree']:
            stage='fit'
            r['fit']=max(fit_part(v,xyz,prior.bank)[-1] for v in p['parts'])
            if split=='train' and r['fit']<=.35:
                r['conditions']=[port_kind('SINGLE',0,environment(a)) for a in obs.molecule.GetAtoms()]
                for f,a,g,b,t in p['links']:
                    u,v=p['parts'][f][1][a],p['parts'][g][1][b]
                    assert int(obs.molecule.GetBondBetweenAtoms(u,v).GetStereo())==0
        return r,status
    except rg.LigandEncodingError as exc:
        return dict(i=i,detail=str(exc.diagnostics['reason'])),exc.diagnostics['failure_stage']
    except (FloatingPointError,MemoryError):raise
    except Exception as exc:
        return dict(i=i,detail=traceback.format_exc()),'error_'+stage+'_'+type(exc).__name__

def main():
    global fd,split,train_ik
    H.mkdir(parents=True,exist_ok=True)
    assert not (H/'geom_train.partitions').exists()
    src=read(Q/'SOURCE_AUDIT.json')
    prior.setup()
    stamp('CPU workers',JOBS,'destination',H)
    train_ik=set();train_sc=set()
    result={};t0=time.perf_counter()
    for split in ('train','val'):
        ix=Q/'tmp'/f'{split}.npy'
        assert sha(ix)==src[split]['offsets_sha256']
        index=np.load(ix).tolist()
        jobs=[(i,a,b) for i,(a,b) in enumerate(index)]
        if split=='val':random.Random(620230).shuffle(jobs)
        fd=os.open(G/(split+'_data.pickle'),os.O_RDONLY)
        tmp=H/('geom_'+split+'.partial')
        counts=Counter();overlap=Counter();seen=set();val_pool=[];err=[];total=0
        t=time.perf_counter()
        with mp.get_context('fork').Pool(JOBS) as pool,tmp.open('wb') as out:
            for j,(r,status) in enumerate(pool.imap(scan_one,jobs,chunksize=32),1):
                if 'detail' in r:err.append([r['i'],status,r['detail']])
                if status=='excluded_identity':overlap.update(r['hits'])
                if status=='retained':
                    fp=r['fp'];assert not hits(fp,prior.deny)
                    if split=='val':
                        assert fp[1] not in train_ik
                        if fp[1] in seen:status='val_duplicate_ik'
                        elif total>=4000:status='val_not_drawn'
                        if status=='retained':val_pool.append((r['i'],fp[1],fp[2]))
                        seen.add(fp[1])
                    if status=='retained':
                        if split=='train':
                            train_ik.add(fp[1]);train_sc.add(fp[2])
                        dump(out,r);total+=1
                counts[status]+=1
                if j%10000==0:stamp(split,j,dict(counts),round(j/(time.perf_counter()-t),1),'mol/s')
                if j==1000 and sum(v for k,v in counts.items() if k.startswith('error_'))>10:
                    raise RuntimeError(err[:2])
        os.close(fd)
        assert sum(counts.values())==len(index)
        if split=='val':assert total==4000==len(val_pool)
        put(split+'_exceptions.pkl',err)
        result[split]=dict(counts=counts,excluded_by_key=overlap,exceptions=len(err),seconds=time.perf_counter()-t)
        tmp.replace(H/('geom_'+split+'.partitions'))
        stamp(split,result[split])
        save('SCAN_AUDIT.json',result)
    result.update(workers=JOBS,seed=620230,train_inchi14=len(train_ik),train_murcko=len(train_sc),
        val_inchi14=len(set(a for i,a,s in val_pool)),val_murcko=len(set(s for i,a,s in val_pool)),
        overlap_inchi14=len(train_ik&set(a for i,a,s in val_pool)),overlap_murcko=len(train_sc&set(s for i,a,s in val_pool)),
        val_molecules_seen_murcko=sum(s in train_sc for i,a,s in val_pool),
        elapsed_s=time.perf_counter()-t0)
    save('SCAN_AUDIT.json',result)
    stamp('complete')
if __name__=='__main__':main()
