"""Zero-training bias controls on the original CD val panel only."""
from runtime_c1b import *
start=time.monotonic()
def progress(phase,**details):
    row=dict(phase=phase,stage=1,updated=now(),pid=os.getpid(),elapsed=time.monotonic()-start,detail=details)
    save(JOB/'STATE.json',row)
    save(JOB/'LIVE_PROGRESS.md','# C1b 第一阶段\n\n'+row['updated']+' '+phase+'\n\n'+json.dumps(details,ensure_ascii=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)

def main():
    progress('input_verification')
    files,data,cfg=prepare()
    out=setup_sampler(data)
    assert out.O==BIG/'calibration'
    old=read(PREVIOUS/'RESULTS_C1.json')
    arms={}
    for name,key in [('C0','C0'),('C1_raw','C1')]:
        arms[name]=audit_group(PRIOR_CACHE/'sampler_replay'/('samples_'+key),old['sampling'][key])
        arms[name].update(bias=0.,direction='native',source='verified C1 archive')
        assert arms[name]['counts']['success']==(26 if key=='C0' else 17)
        for k in FLAGS: assert arms[name]['counts'][k]==old['postflight']['trajectories'][key][k]
    progress('gpu_preflight',anchors={k:v['counts'] for k,v in arms.items()})
    dev=setup_gpu()
    enc=encoder(dev)
    c0=baseline(enc.width,dev)
    c1=decoder(enc.width,dev,PRETRAIN,2,16000).requires_grad_(False)
    assert all(p.dtype==torch.float32 and not p.requires_grad for m in (enc,c0,c1) for p in m.parameters())
    models={f'C1_bias_{b:.2f}':(c1,b,None) for b in (1.50,1.75,2.)}
    models['C1_edge_1.75_plus_C0_dir']=(c1,1.75,c0)
    arms.update(simulate(data,out,enc,models,progress))
    torch.cuda.synchronize()
    original=BIG/'sampler'/'samples_C1_bias_1.50'
    replay=out.O/'samples_C1_bias_1.50'
    n=0
    for arm in ((MAIN,W1) if original.exists() else ()):
        paths=sorted((original/arm).glob('*.json'))
        assert [p.name for p in paths]==sorted(p.name for p in (replay/arm).glob('*.json'))
        for path in paths:
            a,b=read(path)['row'],read(replay/arm/path.name)['row']
            assert all(a[k]==b[k] for k in ['init','terminal','output','success','physical','connected'])
            n+=1
    assert n==52 if original.exists() else n==0
    result=dict(first_arm_reproduced=n,inputs=files,sampler=cfg['sampler'],arms=arms,paired=compare_arms(arms),seed=SIM_SEED,
                scope='CD validation, 32 unique unseen parents, identical prior hashes, 17 MAIN and 9 conditional W1 updates',
                intervention='add bias to b[:,1]-b[:,0] at every refresh and terminal; direction replacement only in hybrid',
                elapsed_seconds=time.monotonic()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    save(JOB/'PHASE1_CALIBRATION_32.json',result)
    progress('phase1_complete',counts={k:v['counts'] for k,v in arms.items()})
if __name__=='__main__':
    try:main()
    except BaseException as e:
        progress('stopped',error=repr(e))
        traceback.print_exc()
        sys.exit(1)
