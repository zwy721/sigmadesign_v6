import subprocess
from sigmadesign6.common import *
from sigmadesign6.network import Dataset, FrozenEncoder, DecorationDecoder, encode, finite, torch, np
from sigmadesign6.chemistry import *
R=path('R')
tmp=R/'tmp'
def configure():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_default_dtype(torch.float32)
    torch.set_grad_enabled(False)
    assert not (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
    np.seterr(invalid='raise',over='raise',divide='raise')
def preflight(tag):
    configure()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    idx,name,uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=index,name,uuid','--format=csv,noheader'],text=True).strip().split(', ')
    assert idx=='0' and name=='NVIDIA A100-SXM4-80GB'
    assert uuid==os.environ['EXPECTED_GPU_UUID']
    prop=torch.cuda.get_device_properties(0)
    assert prop.name==name and 'GPU-'+str(prop.uuid)==uuid and torch.cuda.device_count()==1
    digest=sha(T/'best_decoration.pt')
    assert digest==read(T/'RESULTS.json')['checkpoint_sha256']
    assert sha(M/'code/templates_fixed.py')==sha(F/'patch/sigmadesign5/templates.py')
    assert sha(A/'VOCAB_LOCK.json')==read(A/'GATE0.json')['lock_sha256']
    d=dict(physical_index=0,name=name,uuid_matches_v61_and_runtime=True,visible='0',torch=torch.__version__,
         tf32_matmul=False,tf32_cudnn=False,dtype='float32',training_steps=0,checkpoint_sha256=digest,
         template_sha256=sha(M/'code/templates_fixed.py'),split_audit_sha256=sha(T/'SPLIT_AUDIT.json'),
         vocab_sha256=sha(A/'VOCAB_LOCK.json'),chemistry_sha256=sha(D/'sigmadesign6/chemistry.py'),started=now())
    print(d,uuid,flush=True)
    write(R/('DEVICE_'+tag+'.json'),d)
    return d

def load_models():
    encoder=FrozenEncoder(CKPT,path('SIGMADOCK_CACHE'),'cuda:0')
    model=DecorationDecoder(encoder.width).to('cuda:0')
    ck=torch.load(T/'best_decoration.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['decoder'],strict=True)
    for m in (encoder,model):
        m.eval().requires_grad_(False)
        for p in m.parameters():
            assert p.dtype==torch.float32
            finite(p,'parameters')
    return encoder,model

def tips_v2(p,s):
    xyz=s['xyz'][p['keep']]
    tips=np.zeros((len(p['atom']),3),dtype=np.float32)
    for i,o,n,nb in p['site']:
        if not n:continue
        k=p['labelidx'][i]
        tips[k:k+n]=directions_v2(xyz,i,nb,n)
    if not np.isfinite(tips).all():raise FloatingPointError('tips')
    return tips
