"""Immutable 49-complex replay inputs. Only the observation archive enters the sampler."""
import os, json, time, shutil, hashlib, subprocess
from pathlib import Path
import numpy as np
import torch
from sigmadesign6.common import D,V,F,CKPT,DATA,read,write,rows,path,sha,now,table
import assembly, reader, linker
from panels import configure, SEEDS, UNLOCK
from sigmadesign6.bare_bank import BareBank

R,OLD,PRE,LINK,DECO,BIG,OUT,OFF=map(path,('R','OLD','PRE','LINK','DECO','BIG','OUT','OFF'))
MAIN,W1=assembly.BASELINE,assembly.SUFFIX
BANK=BIG.parent/'v6_2b_geom_cache'
ARM=DECO/'best_armA_cd_scratch.pt'
NEW=LINK/'best_linker_c1b.pt'
NAMES=['C0_v62b','C1b_v62b','C1b_edge_C0_dir_v62b','C0_v61a_reuse']
def progress(stage,**kw):
    d=dict(time=now(),stage=stage,**kw)
    print(d,flush=True)
    write(R/'STATE.json',d)

def lock():
    assert __debug__ and R==D/'runs/v6_2e_official_pk' and BIG.name==R.name
    assert not torch.cuda.is_initialized()
    pins={BANK/'bodies_bare_geom_union.pt':'86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05',
          NEW:'a76ee789530e4f3cfa327572efb805fba3bbf8cbbad9972be0332d51a20c5d9a',
          ARM:'3b7ad8db00970ab4381d51c733001050f9649731416090a138c11aa7f2b6a837',
          linker.C0:'1d41845891fe6456185a12d528e6c171a49586b2f9addf03dc6643a1a2dbf8dd',
          CKPT:'db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382',
          PRE/'BARE_REFS.json':'175ff4921e9f907f7bd5bf67e79488471fb4d0fa2bb4ef659ad83660636003a9',
          PRE/'tmp/control/layout.pt':'e58a6c64cbbf5649d3e2a12c24b3fc7eb449ac802fd7d89d89892f8c065c0178',
          PRE/'tmp/sampler_inputs.json':'b2dc6d92b51c9293bf3984ca5dc151731b87f6e64560112b6ee1d9d60898e3be',
          OLD/'tmp/local_files.sha256':'24821aeca1b023277d87c74c4b7b29378926f9da1d617b049541ac0d0415cd8d',
          OLD/'ASSEMBLY.json':'5bb5316486cc6160200aac6ebb422675ce18481728b8f4cccf8185f5e79489e4',
          PRE/'ASSEMBLY.json':'fe5e72ff100ea390bf55eeb86b4921df62853712caa715b050c7b0b2c673567b',
          F/'official/PROTOCOL.json':'0e7f9c237bd328350a9813f16aa87cc6aa54e00394295ea134fbfaea7d8abe76'}
    for p,v in pins.items():
        assert sha(p)==v,p
    cfg=read(LINK/'CONFIG.json')['inputs']
    assert all(cfg[str(p)]==pins[p] for p in (CKPT,linker.C0,BANK/'bodies_bare_geom_union.pt'))
    assert pins[CKPT]==read(D/'logs/assets.json')[str(CKPT)]
    for folder,files in [(OLD,['code/assembly.py','code/placement.py','code/decorate.py','E2E_TRAJECTORIES.json','TRUE_BARE_CONTROL.json']),
                       (PRE,['E2E_TRAJECTORIES.json','BANK_AUDIT.json']),(LINK,['code/linker.py','CONFIG.json']),
                       (D/'runs/v6_2b_geom_cache',['code/reader.py']), (D/'runs/v6_2c_deco_v15',['code/model_v15.py'])]:
        manifest={n.removeprefix('./'):h for h,n in (x.split('  ',1) for x in (folder/'ARTIFACTS.sha256').read_text().splitlines())}
        for n in files:
            assert sha(folder/n)==manifest[n],n
            pins[folder/n]=manifest[n]
    assert Path(reader.__file__)==D/'runs/v6_2b_geom_cache/code/reader.py'
    old=read(OLD/'ASSEMBLY.json')
    archive={n:h for h,n in (x.split('  ',1) for x in (OLD/'tmp/local_files.sha256').read_text().splitlines())}
    ids=read(PRE/'tmp/sampler_inputs.json')
    jobs=[(int(i),s) for i in ids for s in SEEDS]
    assert len(jobs)==147 and [int(i) for i,r in ids.items() if r['panel']=='unlocked']==UNLOCK
    assert jobs==[(v['id'],v['seed']) for v in old]
    assert len({r['parent'] for r in ids.values()})==48 and ids['9']['parent']==ids['44']['parent']
    for i,r in ids.items():
        assert sha(PRE/f'tmp/official/inputs/{i}.pt')==r['input_sha']==archive[f'tmp/official/inputs/{i}.pt']
    for v,q in zip(old,read(PRE/'ASSEMBLY.json'),strict=True):
        assert (v['id'],v['seed'],v['raw']['init'])==(q['id'],q['seed'],q['raw']['init'])
        if v['gated']['complete']:
            p=f"tmp/official/samples/{v['selected']}/{v['id']}_{v['seed']}.pt"
            assert sha(OLD/p)==archive[p],p
    write(R/'INPUT_LOCK.json',dict(verified={str(k.relative_to(D)) if D in k.parents else k.name:h for k,h in pins.items()},
          seeds=SEEDS,training=False,arms=NAMES,protocol='M2_OPEN_W1_TRIG',base=MAIN,suffix=W1,
          reuse_terminals='v6-1a local_files.sha256',sampler_inputs=49,source_time=now(),
          zero_threshold=True,code={p.name:sha(p) for p in sorted((R/'code').glob('*')) if p.is_file()}))
    return ids,jobs,old

def switch(z,bank):
    z.c.sample.cache_clear()
    z.c.m2=bank.layouts()
    z.c.refs=bank.refs
    z.select_bank(MAIN)
    assert z.c.layouts is z.c.m2

def load_cpu():
    configure()
    ids,jobs,old=lock()
    assembly.setup_archive()
    import probe as z
    assert Path(z.__file__)==F/'code/probe.py' and z.O==OUT
    z.activate(MAIN)
    z.setup('cpu',False)
    assert z.proto['seeds']==SEEDS and not z.proto['training']
    assert z.spec(MAIN)['start']==0 and z.spec(W1)['start']==8 and z.spec(MAIN)['terminal']==z.spec(W1)['terminal']==17
    assert (V/z.c.ck)==linker.C0 and z.c.paths()['checkpoint']==CKPT
    z.c.archive=PRE/'tmp/official'
    z.rows.clear()
    z.rows.update({int(i):v for i,v in ids.items()})
    bank=reader.load_bank(BANK,PRE)
    assert len(bank.bodies)==2183 and '920/C1CCCCCCCCC1' not in bank.bodies
    older=BareBank(**z.saved(PRE/'tmp/control/layout.pt'))
    switch(z,bank)
    for k,b in older.bodies.items():
        assert torch.equal(b['q'],bank.body(k)['q'])
    for i in z.rows:
        s=z.sample(i)
        assert s.n==int(z.rows[i]['N']) and all(k in bank.bodies for k in s.keys)
        assert torch.isfinite(s.l.q).all() and torch.isfinite(s.l.tips).all() and torch.isfinite(s.pk.xyz).all()
    assert not torch.cuda.is_initialized()
    return z,jobs,old,bank,older

def gpu():
    configure()
    d=read(R/'DEVICE.json')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='4' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    data=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=index,name,uuid,pci.bus_id,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    assert data[:4]==['4',d['name'],d['uuid'],d['bus']]
    assert int(data[4])<1024 and int(data[5])<10,('GPU already in use',data[4:])
    assert torch.cuda.device_count()==1
    dev=torch.device('cuda:0')
    prop=torch.cuda.get_device_properties(dev)
    assert prop.name==d['name'] and str(prop.uuid).lower().removeprefix('gpu-')==d['uuid'][4:].lower()
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    configure()
    assert not torch.is_autocast_enabled() and not torch.is_grad_enabled()
    assert (torch.arange(5,device=dev,dtype=torch.float32).square().sum()).item()==30.
    d.update(device=str(dev),runtime_checked=True,torch_uuid=str(prop.uuid),torch_version=str(torch.__version__),
             visible_count=1,pid=os.getpid(),time=now(),dtype='float32',matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
             cudnn_tf32=torch.backends.cudnn.allow_tf32,training_steps=0)
    write(R/'DEVICE.json',d)
    return dev

def priors(z,jobs,old):
    values={}; records=[]
    for (i,seed),r in zip(jobs,old,strict=True):
        if i in UNLOCK:
            t,u=z.start(i,seed)
        else:
            fp=F/'official/prior'/f'{i}_{seed}.pt'
            assert sha(fp)==z.proto['priors'][fp.name]
            h=z.saved(fp)
            assert (h['i'],h['seed'])==(i,seed)
            t,u=h['T'],h['R']
        assert u.dtype==t.dtype==torch.float32 and z.hash_t(t,u)==r['raw']['init']
        z.validate(z.sample(i),t,u)
        values[i,seed]=(t,u)
        records.append(dict(id=i,seed=seed,prior=z.hash_t(t,u),source='frozen v5 generator' if i in UNLOCK else 'v5 sealed tensors'))
    def prior(i,seed,write):
        assert not write
        return tuple(t.clone() for t in values[i,seed])
    z.prior=prior
    table(R/'PRIORS.csv',records)
    return {k:z.hash_t(*v) for k,v in values.items()}
