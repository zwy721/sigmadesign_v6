"""Reclaim only a dead, same-account, matching M1 GPU lease under the process locks."""
import safety as s
from safety import *
from runtime import busy,cards

def recover():
    s.PHASE='train'
    test_boundary()
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'preflight visibility')
    if LOCK.exists():
        fixed(WEIGHT,read(LOCK)['sha256'])
    else:
        fixed(U1,SHA)
        check(read('GATE0_M1.json')['passed'],'restore requires gate')
        import torch
        obj=torch.load(W/'progress.pt',map_location='cpu',weights_only=False)
        fixed(R/'CONFIG.json',obj['config'])
        check(obj['stage']==2 and obj['ema'] and obj['opt']['state'],'incomplete restart')
    reclaimed=[]
    for path in LOCKS.glob('gpu_*.lock'):
        if path.is_symlink() or path.stat().st_uid!=os.getuid():continue
        stat=path.stat()
        info=read(path)
        if info.get('task')!=R.name:continue
        pid=info['pid']
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        else:raise Stop('active M1 worker')
        uid=info['uuid']
        check(any(r[2]==uid and int(r[0])==info['physical'] for r in cards()),'lease identity')
        check(not any(g==uid for g,_ in busy()),'GPU busy')
        check(path.stat().st_ino==stat.st_ino and read(path)==info,'lock replaced')
        write(W/f'lease_{pid}.json',info)
        path.unlink()
        reclaimed.append(dict(pid=pid,card=info['physical']))
    rec=dict(time=datetime.datetime.now().astimezone().isoformat(),reason='resume unfinished evaluation' if LOCK.exists() else 'session interrupted',released=reclaimed)
    if not LOCK.exists():rec.update(resume_after=obj['i'],checkpoint=sha(W/'progress.pt'),joint_step=obj['i']-3000)
    p=R/'RECOVERY.json'
    write(p,(read(p) if p.exists() else [])+[rec])
    print(rec)
if __name__=='__main__':guard(recover)
