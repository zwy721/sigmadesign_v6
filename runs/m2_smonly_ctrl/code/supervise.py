import os,subprocess,sys,time
from safety import *
def cards():
    rows=subprocess.check_output(['nvidia-smi','-i','5,6,7','--query-gpu=index,name,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    cs=[dict(index=int(i),name=n,uuid=u,free_MiB=int(m)) for i,n,u,m in [x.split(', ') for x in rows.strip().splitlines()]]
    check(len(cs)==3 and all('A100' in x['name'] and '80GB' in x['name'] and x['index'] in [5,6,7] for x in cs),'hardware')
    return cs
def run():
    check(not (R/'DECISION_LOCK.json').exists(),'already locked')
    single=False
    micro=8
    for turn in range(8):
        cs=cards()
        best=max(cs,key=lambda x:x['free_MiB'])
        if best['free_MiB']<16384:
            time.sleep(30)
            continue
        single=single or min(x['free_MiB'] for x in cs)<30720
        ids=str(best['index']) if single else '5,6,7'
        write('DEVICES.json',dict(cards=cs,train=ids,reserve_GiB=11))
        num=1 if single else 3
        cmd=[sys.executable,'-Bu','-m','torch.distributed.run','--standalone','--nproc_per_node='+str(num),'code/fit.py']
        path=TMP/f'logs/train_{time.time_ns()}.log'
        print(ids,cmd,path,flush=True)
        with path.open('w') as f:
            rc=subprocess.call(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids,MICRO=str(micro)),stdout=f,stderr=subprocess.STDOUT)
        if not rc:return
        log=path.read_text()
        if any(k in log for k in ('NaN/Inf','non-finite','checksum mismatch','forbidden input','protected write')):raise Stop(log[-2000:])
        record=dict(log=path.name,ids=ids,micro=micro)
        if 'OutOfMemoryError' in log or 'out of memory' in log.lower():
            micro=max(micro//2,1)
            record.update(action='resume same stream from last atomic checkpoint',new_micro=micro)
        elif not single and any(k in log for k in ['DDP discrepancy','NCCL error','Reducer','Expected to have finished reduction']):
            if (R/'GATE0_CTRL.json').exists():write('GATE0_DDP.json',read('GATE0_CTRL.json'))
            single=True
            record.update(action='fallback single card')
        else:
            write('RECOVERY.json',read('RECOVERY.json')+[dict(record,action='inspect')])
            raise RuntimeError('inspect '+str(path))
        write('RECOVERY.json',read('RECOVERY.json')+[record])
    raise RuntimeError('retry limit')
if __name__=='__main__':run()
