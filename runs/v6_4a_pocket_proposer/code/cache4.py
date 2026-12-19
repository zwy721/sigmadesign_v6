"""Versioned local FP32 shards. Recheck each source identity and shard after writing."""
from protein4 import *
from collections import defaultdict
import time,math
from scipy.spatial import cKDTree

def version():
    import sigmadesign5.connection_input as cin, sigmadesign5.net.model as model
    import sigmadock.diff.denoiser as den, sigmadock.chem.processing as prep
    return dict(weight=PINS[CKPT],time=1.0,normalize='protein farthest frame v1',frame='sha256(edge_frame,stable_sha)',
      torch=str(torch.__version__),fp32=True,tf32=False,amp=False,code={pathkey(p):sha(p) for p in (
        R/'code/protein4.py',R/'code/cache4.py',R/'code/gpu4.py',R/'code/base4.py',
        *(Path(m.__file__) for m in (cin,model,den,prep)))})
def make(g,hp):
    p=g.ref_pos;real=g.node_entity==4
    a=p[real]
    center=a.mean(0)
    ar=a-center
    s=torch.linalg.svdvals(ar)/math.sqrt(len(a))
    rad=ar.square().sum(-1).mean().sqrt()
    glob=torch.cat([torch.tensor([math.log(len(a))]),s,rad[None]])
    dist=torch.cdist(p,a,compute_mode='donot_use_mm_for_euclid_dist')
    den=torch.stack([(dist<cut).sum(-1)-real.long() for cut in (4,6,8)],dim=1).float()
    # [h128, pos3, x10, entity, residue, d, density3, global5]
    matrix=torch.cat([hp,p,g.x,g.node_entity.float()[:,None],g.residue_types.float()[:,None],
                      (p-center).norm(dim=1,keepdim=True),den,glob.expand(len(p),5)],dim=1)
    assert matrix.shape==(len(p),152) and matrix.dtype==torch.float32
    if not torch.isfinite(matrix).all():raise FloatingPointError('protein statistics')
    return matrix,int(real.sum()),float(rad)
def donor_map(index):
    # In log-count/log-Rg space order by exact squared distance, then fixed SHA.
    ids=sorted(index)
    vals=np.log(np.array([[index[h]['real'],index[h]['rg']] for h in ids]))
    tree=cKDTree(vals)
    out={}
    for i,h in enumerate(ids):
        def valid(k):
            return h!=k and index[h]['target']!=index[k]['target'] and index[h]['pdb']!=index[k]['pdb']
        k=min(16,len(ids))
        while True:
            d,j=tree.query(vals[i],k=k)
            best=next((m for m,l in enumerate(j) if valid(ids[l])),None)
            if best is not None:break
            if k==len(ids):raise Blocked('No eligible donor for '+h)
            k=min(len(ids),k*2)
        pool=[l for l in tree.query_ball_point(vals[i],d[best]+1e-12) if valid(ids[l])]
        out[h]=ids[min(pool,key=lambda l:(float(((vals[i]-vals[l])**2).sum()),digest(20261218,'donor',h,ids[l])))]
    return out
def cache(final=False):
    label='test_dev' if final else 'development'
    assert read('UNIT_TESTS.json')['protein']['passed']
    assert assets()==read('INPUT_LOCK.json')
    if final:
        assert sha(R/'FINAL_SELECTION.json')==(R/'FINAL_SELECTION.sha256').read_text().split()[0]
    source=Pockets(final)
    dev=gpu('cache-'+label);enc=encoder(dev);initial=finger(enc)
    assert initial==read('UNIT_TESTS.json')['protein']['frozen_before']
    ver=version();tag=digest(ver)
    dest=BIG/label
    if dest.exists() or dest.is_symlink():raise Blocked('cache exists '+str(dest))
    assert not BIG.is_symlink()
    dest.mkdir(parents=True)
    parts=['test_dev'] if final else ['train','val_select']
    summary=dict(version=ver,version_sha=tag,format='fp32 h128 pos3 x10 entity residue distance density3 global5',splits={})
    state('cache','开始缓存已允许的口袋',parts=parts)
    t0=time.perf_counter()
    for part in parts:
        registry={}
        for r in roster(part):registry.setdefault(r['pocket'],r)
        names=sorted(registry)
        info={};shards={}
        sizes=[];sq=np.zeros(152);tot=sq.copy();n=0
        for j in range(0,len(names),256):
            hs=names[j:j+256];block=[];pos=0
            filename=f'{part}_{j//256:05}.npy'
            for offset in range(0,len(hs),8):
                batch=[protein(OnlyGraph(source.get(h)),h) for h in hs[offset:offset+8]]
                feat=features(enc,batch)
                for row,hp in zip(batch,feat,strict=True):
                    h,g,frame=row
                    m,nr,rg=make(g,hp)
                    sizes.append(len(m))
                    data=m.numpy()
                    tot+=data.sum(axis=0,dtype='f8')
                    sq+=np.square(data,dtype='f8').sum(axis=0)
                    n+=len(data)
                    record=registry[h]
                    gh=graph_hash(row)
                    info[h]=dict(file=filename,start=pos,end=pos+len(m),real=nr,rg=rg,target=record['target'],pdb=record['pdb'],
                        graph=gh,key=digest(h,gh,tag))
                    pos+=len(m);block.append(data)
            q=dest/filename
            v=np.concatenate(block)
            np.save(q,v,allow_pickle=False)
            assert np.array_equal(np.load(q,allow_pickle=False),v)
            shards[filename]=sha(q)
            if j%2560==0 or j+256>=len(names):
                state('cache',f'{part} 已完成 {len(info)} / {len(names)} 个口袋',elapsed_s=time.perf_counter()-t0)
        desc=dict(shards=shards,index=info,version=tag)
        assert set(info)==set(registry)
        write(dest/(part+'.json'),desc)
        m=tot/n
        summary['splits'][part]=dict(unique=len(info),rows=n,percentiles=np.percentile(sizes,[0,50,90,95,99,100]).tolist(),
                index_sha=sha(dest/(part+'.json')),protein_members_sha=digest(names))
        if part=='train':
            std=np.sqrt(np.maximum(sq/n-m*m,0.))
            std[std<1e-5]=1.
            write('TRAIN_NORMALIZATION.json',dict(mean=m.tolist(),std=std.tolist(),n=n,unit='node',scope='train'))
        else:
            donors=donor_map(info);name=part+'_DONORS.json'
            write(name,donors);summary['splits'][part]['donor_sha']=sha(R/name)
    assert finger(enc)==initial and ver==version() and assets()==read('INPUT_LOCK.json')
    summary.update(frozen_sha=initial,elapsed_s=time.perf_counter()-t0,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    write('CACHE_'+label+'.json',summary)
    state('cache',label+' 已完成缓存与回读')
if __name__=='__main__':
    assert sys.argv[1:] in (['development'],['test_dev'])
    execute('cache',lambda:cache(sys.argv[1]=='test_dev'))
