from guard71 import *
def main():
    if (R/'DONE_1.json').exists():return
    if not (R/'DONE_split.json').exists():
        state('0','核验输入哈希与白名单，隔离开发集和验证集')
        check_inputs()
        split()
        mark('split','数据切分核验完成')
    else:check_inputs()
    state('1' if (R/'DONE_0.json').exists() else '0','申请物理 GPU 3 独占锁')
    with exclusive():
        dev=gpu()
        from learn71 import frozen,Store,tests,fit,DecoV2,W,LABELS
        enc,base=frozen(dev)
        data=Store()
        if not (R/'DONE_0.json').exists():
            state('0','物理卡与 FP32 自检通过，执行强制测试')
            write('CONFIG.json',dict(task=R.name,labels=LABELS,weights=W,probe_dim=18,clash_lambda=.5,steps=20000,batch=12,optimizer='AdamW',lr=.0003,cosine_end=1e-6,weight_decay=.0001,clip=1,drop=.05,augmented=dict(prob=.6,t=[.005,.06],atom_std=.04),base_noise=dict(prob=.5,t=[.005,.05]),seed=71012,device=read('DEVICE.json'),training='CD only, scratch',selection='max mean(AP,macro-F1) among nonempty predictions with raw soft rate per predicted non-H <= ArmA',validation_every=2000,bootstrap=2000,vina=dict(version='1.2.5',seed=642014,min_steps=200,exhaustiveness=8)))
            tests(enc,base,data,dev)
            mark('0','SE(3)、屏蔽、碰撞单调性和梯度测试全部通过')
        require(read('UNIT_TESTS.json')['passed'],'failed physical tests')
        fit(enc,base,data,dev)
if __name__=='__main__':run(main)
