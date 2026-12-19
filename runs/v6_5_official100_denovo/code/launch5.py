"""Stage 0 and Stage 1, one shot. No torch or CUDA in coordinator."""
from common5 import *
from lock4 import snapshot,VINA
import signal
EXPECTED={'3': '9077e7064dbd4593c87fc67739a05d178d70af2994242f13008bc4c294a4cafc', '4': '573f9a20b2d8c4b8a86df55704e41ba94f7c69ba4201559fab57d018b20fae9f'}
def devices(stage):
    query=['nvidia-smi','-i','3,4','--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu,driver_version','--format=csv,noheader,nounits']
    s=subprocess.run(query,text=True,capture_output=True)
    if s.returncode:raise Blocked('nvidia-smi unavailable '+s.stderr)
    cards={}
    for line in s.stdout.strip().splitlines():
        i,n,u,b,tot,used,util,drv=map(str.strip,line.split(','))
        cards[i]=dict(index=int(i),name=n,uuid=u,bus=b,total_MiB=int(tot),used_MiB=int(used),util_percent=int(util),driver=drv)
    doc=read('DEVICE.json') if (R/'DEVICE.json').exists() else dict(history=[])
    doc.update(devices=cards)
    doc['history'].append(dict(time=now(),stage=stage,devices=cards))
    write('DEVICE.json',doc)
    if set(cards)!=set(EXPECTED):raise Blocked('both GPUs required')
    for k,x in cards.items():
        if digest(x['uuid'],x['bus'])!=EXPECTED[k] or x['name']!='NVIDIA A100-SXM4-80GB' or x['total_MiB']!=81920:raise Blocked('device identity mismatch')
        if x['used_MiB']>=1024 or x['util_percent']>=10:raise Blocked('busy GPU '+k)
    state(stage,'主进程已核验 GPU 3 与 4 的型号、总显存、UUID、PCI、占用和利用率')
def run_group(names):
    jobs={}
    try:
        for name in names:
            sub=name!='audit'
            cpu=name=='audit'
            w=R/name if sub else R
            b=BIG/name if sub else BIG
            if sub:w.mkdir();b.mkdir()
            t=b/'tmp';t.mkdir()
            env=dict(os.environ,R=str(w),BIG=str(b),JOB=str(w),OUT=str(b/'engine'),
                CUDA_VISIBLE_DEVICES='' if cpu else '3' if name=='protein' else str(ARMS[name][0]))
            for k,d in dict(TMPDIR='',MPLCONFIGDIR='mpl',XDG_CACHE_HOME='xdg',TORCH_HOME='torch',
                NUMBA_CACHE_DIR='numba',SIGMADOCK_CACHE='igso_cache',CUDA_CACHE_PATH='cuda',TRITON_CACHE_DIR='triton',TORCH_EXTENSIONS_DIR='extensions').items():
                env[k]=str(t/d)
            code=R/'code'/('audit5.py' if cpu else 'gpu5.py' if name=='protein' else 'generate5.py')
            with (R/'logs'/f'{name}.log').open('x') as f:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(code)],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            jobs[name]=proc
            print(now(),name,proc.pid,flush=True)
        while jobs:
            for k,p in list(jobs.items()):
                if p.poll() is None:continue
                del jobs[k]
                if p.returncode!=0:
                    err=R/k/'ERROR.json' if k!='audit' else R/'ERROR.json'
                    if err.is_file():shutil.copy2(err,R/'logs'/f'{k}_error.json')
                    raise RuntimeError(f'{k} stopped ({p.returncode}), see logs/{k}.log')
            if jobs:time.sleep(.25)
    finally:
        for p in jobs.values():
            if p.poll() is None:p.terminate()
        for p in jobs.values():p.wait()
def run():
    assert R==ROOT and BIG==EXT and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    devices('preflight')
    if BIG.exists() and not BIG.is_symlink() and (R/'incident_01/ERROR.json').exists() and sorted(x.name for x in BIG.iterdir())==['tmp']:
        (BIG/'tmp').rename(BIG/'incident_01_tmp')
    elif BIG.exists() or BIG.is_symlink():raise Blocked('cache directory exists')
    else:BIG.mkdir()
    write('PROTECTED_START.json',snapshot())
    write('INPUT_LOCK.json',lock_inputs())
    cfg=config()
    version=json.loads(subprocess.check_output([str(VINA/'python'),'-B','-c',
        'import vina,rdkit,meeko,json;print(json.dumps({k.__name__:k.__version__ for k in (vina,rdkit,meeko)}))'],
        env=dict(os.environ,PYTHONPATH=''),text=True).strip().splitlines()[-1])
    assert version==cfg['scoring']['versions'] and version['vina']=='1.2.5' and version['meeko']=='0.7.1'
    write('CONFIG.json',cfg)
    state('0-audit','全部冻结权重、源码及清单锁验通过，开始 100 口袋复核')
    run_group(['audit'])
    assert read('OFFICIAL100_POCKETS_AUDIT.json')['n']==100 and read('EXPOSURE_OFFICIAL100.json')['test_n']==100
    devices('0-protein')
    run_group(['protein'])
    assert read('protein/UNIT_TESTS.json')['passed'] and read('protein/CACHE.json')['n']==100
    write('STAGE0_SEAL.json',dict(config=sha(R/'CONFIG.json'),slots=sha(R/'SLOTS.json'),cache=sha(R/'protein/CACHE.json'),
        exposure=sha(R/'EXPOSURE_OFFICIAL100.json'),inputs=sha(R/'INPUT_LOCK.json'),code={p.name:sha(p) for p in (R/'code').iterdir() if p.is_file()}))
    devices('1-generation')
    run_group(list(ARMS))
    doc=read('DEVICE.json')
    doc['runtime']={n:read(R/n/'RUNTIME.json') for n in ['protein',*ARMS]}
    write('DEVICE.json',doc)
    for k in ARMS:
        rows=jsonl(R/k/'TASKS.jsonl')
        assert [(r['slot'],r['id'],r['seed']) for r in rows]==[(i,i//10,SEEDS[i%10]) for i in range(1000)]
        assert read(R/k/'FROZEN_AFTER.json')['jobs_sha']==sha(R/k/'TASKS.jsonl')
    assert lock_inputs()==read('INPUT_LOCK.json')
    write('GENERATION_DONE.json',dict(slots=2000,training_steps=0,arms={k:sha(R/k/'TASKS.jsonl') for k in ARMS}))
    state('1-complete','两卡均已释放，2000 个任务的索引、种子和权重已核对')
if __name__=='__main__':execute('GPU-coordinator',run)
