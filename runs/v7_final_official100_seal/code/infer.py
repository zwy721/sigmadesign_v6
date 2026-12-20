"""Production entry point. No training, proposal, trajectory or scoring entry points."""
from guard71 import *
def main():
    require(os.environ['BLIND']=='1' and not (R/'DECISION_LOCK.json').exists(),'phase')
    state('0','检查封存清单、权重与口袋库')
    pins=assets()
    cfg=dict(primary=PRIMARY,design=DESIGN,n=1000,weights_step=6000,training=0,tuning=0,proposals=0,diffusion=0,
        tests='first three distinct IDs with sites in each unique source, three transforms',rigid_seed=7101,
        panels=read(O/'CONFIG.json')['panels'],seeds=read(O/'CONFIG.json')['seeds'],
        vina=dict(version='1.2.5',meeko='0.7.1',seed=642014,steps=200,exhaustiveness=8,cpu=1,NA=24,
                  controls='first eligible shared full per distinct ID in slot order, 10 IDs, independent rerun'),
        bootstrap=dict(draws=2000,seed=642011,unit='pocket ID',quantile=[.025,.975]),
        comparison=['Active/ArmA_D0','Active/ArmA_D2','A3/ArmA_D0','Base'],
        cases='strictly fewer pairs75 and better Score/Min/Dock vs Active/ArmA_D0, distinct IDs. Prefer panel coverage then minimum energy gain and sum. Label any partial matches.',
        manifests={k.name:v for k,v in ROOTS.items()})
    if (R/'CONFIG.json').exists():require(cfg==read('CONFIG.json'),'config drift')
    else:write('CONFIG.json',cfg)
    old,active,cores=roster()
    select()
    with exclusive():
        from replay_seal import panel
        panel(cfg,pins,old,active,cores)
    write('DONE_1.json',dict(lock=sha(R/'DECISION_LOCK.json'),time=now()))
    state('1','结构决策已锁定，单卡作业结束')
if __name__=='__main__':protect('0',main)
