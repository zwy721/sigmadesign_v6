from common6b import *
def launch():
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not list(R.glob('shard_*.jsonl'))
    start=idle()
    if not start:raise Blocked('no idle A100-80GB')
    state('0','CPU 核验封存资产、主轨和原子映射，尚未初始化 CUDA')
    script=[sys.executable,'-B','-u',str(R/'code/execute6b.py')]
    with (R/'logs/preflight.log').open('x') as log:
        subprocess.run(script+['preflight'],stdout=log,stderr=subprocess.STDOUT,check=True)
    free=idle()
    cards=[k for k in (3,4,5,7,6,0,1,2) if k in free and k in start and free[k]['uuid']==start[k]['uuid']][:2]
    plan=list(zip(cards,[(0,50),(50,100)] if len(cards)==2 else [(0,100)]))
    write('DEVICE.json',dict(available_before=start,devices={k:free[k] for k in cards},assignments=plan,DDP=False))
    if not cards:raise Blocked('no card remained idle')
    state('0',f'启动物理 GPU {cards}，先做六槽回归与符号、等变测试')
    procs=[];logs=[];opened=False
    try:
        for k,(a,b) in plan:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(k),OUT=str(BIG/f'engine_{a:02}'),SIGMADOCK_CACHE=str(R/f'tmp/igso_{a:02}'))
            f=(R/'logs'/f'gpu_{k}.log').open('x');logs.append(f)
            procs.append(subprocess.Popen(script+[str(k),str(a),str(b)],env=env,stdout=f,stderr=subprocess.STDOUT))
        prev=0
        while True:
            codes=[q.poll() for q in procs]
            if (R/'STOP.json').exists() or any(v not in (0,None) for v in codes):raise RuntimeError('worker stopped, see worker log and STOP.json')
            if not opened and (R/'UNIT_TESTS.json').exists():
                assert read('UNIT_TESTS.json')['passed'];opened=True
                state('1','硬门控全过，开始全量 A3_D0 与次要诊断 A3_D2')
            count=sum(read(p)['slots_done'] for p in R.glob('shard_*.json') if p.is_file())
            if count>=prev+50:state('1',f'完成 {count}/1000 个固定槽位');prev=count
            if all(v==0 for v in codes):break
            time.sleep(1)
        assert count==1000 and read('UNIT_TESTS.json')['passed']
    finally:
        for q in procs:
            if q.poll() is None:q.terminate()
        for q in procs:q.wait()
        for f in logs:f.close()
    assert checks()==read('INPUT_LOCK.json')['pinned']
    assert check_tasks()==read('INPUT_LOCK.json')['archive_sha']
    write('FROZEN_AFTER.json',dict(shards=[read(f'FROZEN_{a:02}.json') for k,(a,b) in plan],training_steps=0,
        jobs={p.name:sha(p) for p in R.glob('shard_*.jsonl')},runtime=[read(f'DEVICE_{k}.json') for k in cards],verified=True))
    state('1','已完成 1,000 槽，冻结权重与原始主轨 SHA256 复核通过，GPU 已释放')
if __name__=='__main__':stop('调度',launch)
