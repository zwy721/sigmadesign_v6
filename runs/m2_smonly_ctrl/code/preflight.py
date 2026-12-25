from safety import *
import io,pickle,zipfile
# Storage descriptors only. Never instantiate any external model class.
class Meta(pickle.Unpickler):
    def persistent_load(self,p):
        return p[2]
    def find_class(self,module,name):
        if name.startswith('_rebuild_tensor'):
            return lambda key,offset,size,stride,*a:(key,offset,size,stride)
        if module.startswith('torch') and name.endswith('Storage'):return name
        return super().find_class(module,name)
def tensors(path,keys=None):
    with zipfile.ZipFile(path) as f:
        root=f.namelist()[0].split('/')[0]+'/'
        sd=Meta(io.BytesIO(f.read(root+'data.pkl'))).load()['model']
        return {k:(off,dims,stride,hashlib.sha256(f.read(root+'data/'+idx)).hexdigest())
                for k in (sd if keys is None else keys) for idx,off,dims,stride in [sd[k]]}
if __name__=='__main__':
    status('AUDIT')
    a=tensors(CKPT)
    check(all(not k.startswith('pep') for k in a) and a==tensors(STAGE,a),'stage 1 drift')
    print('matched',len(a),flush=True)
    info=audit()
    check(info==read(H/'SPLIT_AUDIT.json'),'U1 roster mismatch')
    c=read(M2/'CONFIG.json')
    s=c['stage2']
    arm=s['arms'][1]
    check([c['seed'],s['steps'],s['warmup'],s['sm_pose'],s['sm_auxiliary'],s['ema'],c['bondi'],arm['bb'],arm['heads'],arm['anchor']]==[642061,14000,500,6,8,.998,.98636325,3.5e-5,1.6e-4,5e-5],'config')
    cfg=dict(start=str(CKPT.relative_to(V6)),sha256=sha(CKPT),stage1_sm_only_byte_match=len(a),storage_digest=digest(a),reference_config=sha(M2/'CONFIG.json'),seed=c['seed'],optimizer='AdamW',weight_decay=.01,clip=1.,ema=.998,bb=arm['bb'],heads=arm['heads'],anchor=arm['anchor'],floor_fraction=.1,warmup=500,steps=14000,sm_pose=6,sm_auxiliary=8,rotate=s['rotate'],sm_weight=1.,reference_sm_weight=arm['sm'],aux={k:s['aux_loss'][k] for k in s['rotate']},detach=['bag'],bondi=c['bondi'],TF32='training only',workers=4,prefetch=4,pinned=True,AMP=False,split=sha(R/'SPLIT_AUDIT.json'),selection=dict(max_ratio=1.05,max_lost_hits=1,score='mean(pose_ratio,trajectory_ratio)',ties=['-hits','heads_ratio','-step'],fallback='min excess first',rollback=[1.15,2,2]),dev14k_if_different=True)
    write('CONFIG.json',cfg)
    if not (R/'RECOVERY.json').exists():write('RECOVERY.json',[])
    status('AUDITED')
