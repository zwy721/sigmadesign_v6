"""Build the single inference object, verify it on validation inputs, then seal."""
from support import *
from model_m2 import load_model,fingerprint
from pep_data import Library

def assemble():
    preflight()
    check(not LOCK.exists(),'immutable decision')
    ed=read(W/'editor_done.json')
    fixed(W/'editor_best.pt',ed['best'])
    fixed(MONITOR,ed['curves']);fixed(R/'CONFIG.json',ed['config'])
    v=[json.loads(x) for x in MONITOR.read_text().splitlines()]
    check([x['step'] for x in v]==list(range(500,6001,500)) and
          min(v,key=lambda x:x['balanced'])['step']==ed['step'],'editor selection')
    b=read('VAL_BAG.json')
    fixed(W/'recal.pt',b['recal_sha'])
    a=b['chosen']
    check(a is not None,'neither BagHead passes the registered validation constraints')
    check(a['nll']<=b['native']['nll']+.03 and a['first_ok']>=.9,'BagHead gate')
    dev,card=setup(5)
    seed_everything(SEED25)
    initial=load_model(dev)
    net=load_model(dev)
    cal=ed['chosen']
    net.order=cal['order'];net.temperature=cal['T']
    def weights(path):return torch.load(W/path,map_location='cpu',weights_only=False)['state']
    net.pep_editor_head.load_state_dict(weights('editor_best.pt'),strict=True)
    if a['tag']=='B_recal':net.bag_head.load_state_dict(weights('recal.pt'),strict=True)
    allowed=('pep_editor_head.',) if a['tag']=='B_native' else ('pep_editor_head.','bag_head.')
    ref=initial.state_dict()
    gate=read('GATE0_M25.json')
    before=fingerprint(initial)
    check(before==ed['frozen']==b['before']==b['after']==gate['pre']['frozen'],'frozen provenance')
    check(all(torch.equal(ref[k],t) for k,t in net.state_dict().items() if not k.startswith(allowed)),'non-target mutation')
    gate.update(after_editor=[read(W/f'device_editor_{j}.json') for j in range(3)],bag_device=b['device'],
                after_bag=b['after'],before=before,assembly_device=card)
    check(all(t['after']==before for t in gate['after_editor']),'distributed frozen hash')
    check(net.order in ('confidence','NC') and .5<=net.temperature<=2.5,'decoder')
    gate['assembled']=symmetry_gate(net,Library(),dev)
    check(fingerprint(net)==before,'assembly hash')
    gate.update(passed=True,max_frozen_difference=0.,hashes_match=True)
    write('GATE0_M25.json',gate)
    save(WEIGHT,dict(model=net.state_dict(),hp=net.hp,calibration=cal,base=HASH0,
        bag=a['tag'],editor_step=ed['step']))
    state=torch.load(WEIGHT,map_location='cpu',weights_only=False)['model']
    check(all(torch.equal(ref[k].cpu(),t) for k,t in state.items() if not k.startswith(allowed)),'disk mismatch')
    base,=[json.loads(x) for x in (M2ROOT/'VAL_CURVES.jsonl').read_text().splitlines() if json.loads(x).get('sha256')==HASH0]
    check(base['eligible'],'base gate')
    pin(LOCK,dict(sha256=sha(WEIGHT),init=HASH0,config=ed['config'],curves=sha(MONITOR),
        gate=sha(R/'GATE0_M25.json'),bag_file=sha(R/'VAL_BAG.json'),frozen_unchanged=True,
        winner=dict(sm=dict(threshold=base['sm']['threshold'],bag=a['tag']),pep=cal),
        step=ed['step'],options=ed['options'],before_calibration=ed['raw'],editor_sha=ed['best'],
        cross='II_NN',Best3='independent for II_NN and II_A3Pep. Blind geometry, risk, E85, cut, seed'))
    status('LOCK',file=sha(WEIGHT),bag=a['tag'],step=ed['step'],T=net.temperature,order=net.order)
if __name__=='__main__':guard(assemble)
