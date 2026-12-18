from closure_c1b import *
import lock_gpu,sys,time,traceback
def setup_gpu():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    assert lock_gpu.query()==lock_gpu.TARGET
    assert torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_properties(0)
    assert str(gpu.uuid).lower().removeprefix('gpu-')==lock_gpu.TARGET[4:]
    assert gpu.name==read(JOB/'DEVICE.json')['model']
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    assert not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    dev=torch.device('cuda:0')
    assert float(torch.arange(5,dtype=torch.float32,device=dev).square().sum())==30.
    torch.cuda.synchronize()
    rec=read(JOB/'DEVICE.json')
    rec.update(pytorch_uuid=str(gpu.uuid),visible_count=1,device=str(dev),torch=str(torch.__version__),
        cuda=str(torch.version.cuda),matmul_tf32=False,cudnn_tf32=False,dtype='float32',tensor_probe=True,pid=os.getpid())
    save(JOB/'DEVICE.json',rec)
    return dev

PRIOR_CACHE=BIG.parent/'v6_2c_linker_c1'
STAGE1=PRIOR_CACHE/'stage1_geom_best.pt'
PRETRAIN=PREVIOUS/'best_linker_c1.pt'
def prepare():
    assert __debug__ and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    assert JOB.name==BIG.name=='v6_2d_linker_c1b'
    assert sha(PREVIOUS/'ARTIFACTS.sha256')=='8c90e4d636bfb23bb0a1f369d4acc6644c74888f11c029c5bcb003bbd0b2abb8'
    for line in (PREVIOUS/'ARTIFACTS.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        assert sha(PREVIOUS/name)==h,name
    files=verify()
    cfg=read(PREVIOUS/'CONFIG.json')
    assert cfg['inputs']==files
    for path,digest in [(PRETRAIN,'142923a0f16ded409570e6f07aec83a2ce2134875d444923fa37c1bf49ee0e0e'),
                        (STAGE1,'a99827447cdb741da5bac8c1bc7a27db0f821ad2ffccd39af9ec7d7999568dd7')]:
        assert sha(path)==digest
        files[str(path)]=digest
    data=Data()
    assert cfg['validation_ids']=={k:[x[0] for x in v] for k,v in data.val.items()}
    assert panel(data)==cfg['sampler']['ids'] and cfg['sampler']['seed']==SIM_SEED
    for key,v in cfg['tau'].items():
        soft.validate(v)
        assert v['train_rows']==len(data.train[key])
    assert not torch.cuda.is_initialized()
    return files,data,cfg
def decoder(width,dev,path,stage,step):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['stage']==stage and ck['step']==step
    net=C1(width)
    net.load_state_dict(ck['decoder'],strict=True)
    assert all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in net.parameters())
    return net.to(dev).eval()
def encoder(dev):
    enc=FrozenEncoder(CKPT,Path(os.environ['SIGMADOCK_CACHE']),dev).eval().requires_grad_(False)
    assert all(p.dtype==torch.float32 and not p.requires_grad for p in enc.parameters())
    return enc
