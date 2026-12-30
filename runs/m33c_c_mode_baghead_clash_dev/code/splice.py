"""Export only the requested single B-1 + M2.5 BagHead model, never an optimizer."""
from networks import *

def export():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    torch.set_grad_enabled(False)
    precision(False)
    meta=read('GATE0.json')['models']['3']
    n,info=model(3,torch.device('cpu'))
    check(info==meta,'GPU / CPU tensor equality')
    parent=tensors(START)
    out=TMP/'C3_B1_M25BagHead.pt'
    if not out.exists():
        tmp=out.with_suffix('.part')
        torch.save(dict(model=n.state_dict(),hp=parent['hp'],parents=[W_SHA,M_SHA]),tmp)
        tmp.replace(out)
    state=torch.load(out,map_location='cpu',weights_only=False)
    st=state['model']
    test=b1.attach(b1.UnifiedModel(state['hp'],st['editor_head.chem'],st['editor_head.degree']))
    test.load_state_dict(st,strict=True)
    test.eval().requires_grad_(False)
    expected=n.state_dict()
    check(all(identical(t,expected[k]) for k,t in test.state_dict().items()),'serialized model parity')
    write(TMP/'C3.json',dict(file=out.name,sha256=sha(out),strict_reload=True,**info))
    print(out.name,sha(out),info['backbone_parameters'],info['parameters'])

if __name__=='__main__':export()
