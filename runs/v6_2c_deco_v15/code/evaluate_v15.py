"""Evaluation only. Verify the selected weights and reproduce the exact validation mode under no_grad."""
import os
import traceback
import random
import time
import json
import torch
import numpy as np
import reader
import protocol
from protocol import (Data,Panel,C,G,R,OLD,BIG,SRC,SEED,STATE,LABELS,KEYS,score,update,probs,inputs)
from sigmadesign6.common import sha,read,rows,write,path,CKPT,T,now
from sigmadesign5.connection_input import FrozenEncoder
from model_v15 import DecorationDecoder,Pockets,clean,finite
from gates import frozen
from train_v15 import identity,gpu,BEST
from accept import physical,delta
from morning import report

class Validation(Data):
    def __init__(self):
        self.pockets=Pockets()
        self.val={}
        for s in (C,G):
            db=reader.connect(SRC,s)
            self.val[s]=[reader.get_example(db,'val',i) for i,*_ in reader.sample_index(db,'val')]
            db.close()
            for r in self.val[s]:
                clean(r)
                assert r['split']=='val' and (r['pocket_sha256'] is None)==(s==G)
        self.panels={s:Panel(self.val[s]) for s in self.val}
        self.byid={r['id']:r for r in self.val[C]}
        self.donors={int(r['id']):int(r['donor']) for r in rows(T/'shuffle.csv')}
        assert set(self.byid)==set(self.donors)==set(self.donors.values())
        assert all(self.byid[i]['parent']!=self.byid[j]['parent'] and self.byid[i]['pocket_sha256']!=self.byid[j]['pocket_sha256']
                   for i,j in self.donors.items())
        assert [self.panels[C].size(k) for k in ('all','seen','unseen')]==[(512,5600,63139),(266,2960,26673),(246,2640,36466)]
        assert self.panels[G].size('all')==(3992,3992,47267) and self.panels[G].size('unseen')[0]==788
        self.cache={s:[] for s in self.val}


@torch.no_grad()
def evaluate():
    identity()
    stage=read(R/'logs/training/STATE.json')
    assert stage['worker_released'] and stage['step']==40000 and len(stage['history'])==20
    STATE.update({k:v for k,v in stage.items() if k not in ('worker_released','finished','worker_exit','detail')})
    protocol.START=time.monotonic()-stage['elapsed_s']
    update('验收复跑 · 核对配置、权重与校验和',pid=os.getpid(),train_pid=stage['pid'],eval_started=now())
    assert read(R/'UNIT_TESTS.json')['passed']
    assert sha(R/'CONFIG.json')=='b981665ce5ad1232f997238d2db0f5e9cec22ce4cc1ac5faffd30ae1148b1928'
    cfg=read(R/'CONFIG.json')
    assert inputs()==cfg['inputs'] and all(sha(R/'code'/k)==v for k,v in cfg['code'].items())
    weight=BIG/BEST
    assert sha(weight)==sha(R/BEST)=='a11de5215ea689fd984f8dd2df8f13460a5851bb2a8bf70e7723a847a9d416bb'
    ck=torch.load(weight,map_location='cpu',weights_only=True)
    steps=STATE['step']
    vals=[read(R/f'val_{n:05d}.json') for n in range(2000,steps+1,2000)]
    best=max(vals,key=lambda v:score(v['cd']['unseen']))
    assert best==ck['metrics'] and best['step']==ck['step']==STATE['best_step']==34000
    assert score(best['cd']['unseen'])==ck['score']==STATE['best_score']
    assert ck['config_sha256']==sha(R/'CONFIG.json') and ck['encoder']==sha(CKPT) and tuple(ck['labels'])==LABELS
    ds=Validation()
    gpu()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    np.seterr(invalid='raise',over='raise',divide='raise')
    enc=FrozenEncoder(CKPT,path('SIGMADOCK_CACHE'),'cuda:0')
    frozen(enc)
    dec=DecorationDecoder(enc.width).to('cuda:0')
    dec.load_state_dict(ck['decoder'],strict=True)
    dec.eval()
    assert all(torch.equal(t.cpu(),ck['decoder'][k]) for k,t in dec.state_dict().items())
    update('测试 A · 同验证模式回放')
    # During selection the decoder had requires_grad=True but the forward ran in no_grad.
    cond=ds.predict(enc,dec,C)
    p=probs(cond)
    A=ds.panels[C].scores(p,ds.panels[C].masks)
    dec.requires_grad_(False)
    alternate=ds.predict(enc,dec,C)
    m2=ds.panels[C].scores(probs(alternate),('unseen','all'))
    dec.requires_grad_(True)
    repeat=ds.predict(enc,dec,C)
    check=dict(selection=ck['score'],validation_mode=score(A['unseen']),frozen_decoder_mode=score(m2['unseen']),
               delta=score(A['unseen'])-ck['score'],delta_frozen_decoder=score(m2['unseen'])-ck['score'],
               max_logits_delta=float((cond-alternate).abs().max()),repeat_max_delta=float((cond-repeat).abs().max()),
               frozen_decoder_delta_metrics={k:delta(m2[k],A[k]) for k in m2},
               eval_code_sha256=sha(R/'code/evaluate_v15.py'),training_steps_added=0)
    print('REPLAY',check,flush=True)
    write(R/'REPLAY_CHECK.json',check)
    ref=read(OLD/'DEEP_AUDIT.json')
    base={k:v['clear'] for k,v in {**{k:ref[k] for k in ('all','seen','unseen')},**ref['layers']}.items()}
    for k,v in base.items():
        assert v['sites']==A[k]['sites']
    update('测试 A-GEOM · 独立验证')
    geom_logits=ds.predict(enc,dec,G)
    geom=ds.panels[G].scores(probs(geom_logits),('all','seen','unseen'))
    res=dict(steps=steps,best_step=ck['step'],score=ck['score'],replay=check,checkpoint_sha256=sha(weight),A=A,A_GEOM=geom,
             v61a_clear=base,delta_vs_clear={k:delta(A[k],v) for k,v in base.items()},
             exclude_920={k:delta(A[new],A[k]) for k,new in [('all','no920'),('seen','seen_no920'),('unseen','unseen_no920')]})
    write(R/'TEST_A.json',res)
    groups=('all','seen','unseen')
    B={'normal':{k:A[k] for k in groups}}
    archive={'normal':cond.cpu(),'geom':geom_logits.cpu(),'weight_sha256':sha(weight)}
    for mode in ('null','shuffle'):
        update('测试 B · '+mode)
        logits=ds.predict(enc,dec,C,mode)
        archive[mode]=logits.cpu()
        if mode=='null':
            uncond=logits
        B[mode]=ds.panels[C].scores(probs(logits),groups)
        B[mode+'_drop']={k:delta(A[k],B[mode][k]) for k in groups}
    B['shuffle_sha256']=sha(T/'shuffle.csv')
    scales={}
    for scale in (1.,1.2,1.4,1.6):
        z=cond if scale==1 else uncond+scale*(cond-uncond)
        m=ds.panels[C].scores(probs(finite(z,'CFG')),groups)
        scales[str(scale)]=dict(metrics=m,delta={k:delta(m[k],A[k]) for k in groups},
                                delta_score={k:score(m[k])-score(A[k]) for k in groups})
    res.update(B=B,CFG=scales)
    write(R/'TEST_B.json',dict(B=B,CFG=scales))
    torch.save(archive,BIG/'replay_logits.pt')
    frozen(enc)
    assert all(t.grad is None for t in dec.parameters())
    assert all(torch.equal(t.cpu(),ck['decoder'][k]) for k,t in dec.state_dict().items())
    update('测试 C · 同一批 200 父体')
    res['C']=physical(ds,p)
    write(R/'TEST_C.json',res['C'])
    write(R/'RESULTS.json',res)
    report(res)
    with (R/'REPORT_V6_2C_DECO_ZH.md').open('a') as f:
        f.write(f"""
### 验收复算记录

首次验收在训练结束后触发额外设置的 1e-8 主分复算断言，进程已退出。保留全部 20 次验证记录和首次日志，重新加载第 34,000 步权重，仅执行验收。两次均在 eval 与 no_grad 下推理。正式表格沿用训练期验证时的参数标记。复算主分与选模记录之差为 {check['delta']:+.10g}，关闭解码器参数梯度标记后的差为 {check['delta_frozen_decoder']:+.10g}。相同输入特征再算一次的 logits 最大差为 {check['repeat_max_delta']:.6g}。详见 [复算核对](REPLAY_CHECK.json)。
""")
    update('验收完成，退出 GPU 进程')


if __name__=='__main__':
    try:
        evaluate()
    except BaseException as exc:
        traceback.print_exc()
        update('已熔断',detail=f"{STATE['stage']} · {type(exc).__name__} {exc}")
        raise SystemExit(1)

