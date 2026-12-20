"""Stage 0 to the end of the paired GPU phase. STOP is terminal."""
from base7 import *

def run():
    global stage
    if (R/'STOP.json').exists() or (R/'PAIRED_GPU_DONE.json').exists():raise SystemExit('Stopped or GPU phase complete')
    stage=next(i for i in range(4) if not done(i))
    BIG.mkdir(exist_ok=True)
    (BIG/'tmp').mkdir(exist_ok=True)
    require(not BIG.is_symlink() and not R.is_symlink(),'output path')
    if (R/'CONFIG.json').exists():require(read('CONFIG.json')==json.loads(json.dumps(settings())),'configuration drift')
    else:write('CONFIG.json',settings())
    from split7 import audit
    parts=audit()
    if done(0):
        require(sha(R/'UNIT_TESTS.json')==read('STAGE0_DONE.json')['tests_sha'] and sha(R/'SPLIT_AUDIT.json')==read('STAGE0_DONE.json')['split_sha'],'stage0 resume')
    with exclusive():
        os.environ['CUDA_VISIBLE_DEVICES']=UUID
        dev=cuda()
        state(stage,'GPU 3 UUID 与张量自检通过，加载冻结模型',pid=os.getpid())
        import backend7 as be
        import train7 as tr
        import trajectory7 as tg
        be.init(dev)
        data=tr.Data(parts)
        if not done(0):
            stage=0
            state(0,'执行 C0 一致性、刚体变换、梯度、符号与 A3 零回归门控')
            tr.gate(data)
        if not done(1):
            stage=1
            state(1,'开始纯带口袋 CD 方向专精训练')
            tr.train(data,1)
        if not done(2):
            stage=2
            train,proxy=tg.collect(data)
            tr.train(data,2,train,proxy)
        stage=3
        tg.paired()

if __name__=='__main__':
    stage=0
    try:run()
    except (RedLine,FloatingPointError,AssertionError) as exc:
        stop(stage,exc)
        raise
    except Exception as exc:
        if any(t in str(exc).lower() for t in ('non-finite','nan or inf','nonfinite')):
            stop(stage,exc)
        else:
            n=incident(stage,exc)
            if type(exc).__name__=='OutOfMemoryError' and stage in (1,2) and n<=3:
                f=R/f'MICROBATCH_{stage}.json'
                cap=read(f)['cap'] if f.exists() else 4
                if cap>=2:
                    write(f,dict(cap=cap//2,batch=16,previous=cap))
                    sys.exit(75)
                stop(stage,exc)
        raise
