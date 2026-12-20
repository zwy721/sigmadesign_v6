from guard72 import *
def main():
    require(os.environ['BLIND']=='1' and not (R/'DECISION_LOCK.json').exists(),'sealed or wrong phase')
    with exclusive():
        state('1' if (R/'DONE_0.json').exists() else '0','GPU 3 已加排他锁，CUDA 初始化前核验冻结资产和预登记')
        for k,v in [('INPUT_LOCK.json',assets72()),('CONFIG.json',config())]:
            if (R/k).exists():require(read(k)==v,'configuration drift')
            else:write(k,v)
        dev=gpu()
        state(read('STATE.json')['stage'],'GPU 3 运行时 UUID 与 FP32 通过，加载冻结网络和官方封存口袋')
        from official import panel
        panel(config(),dev)
if __name__=='__main__':protect('0',main)
