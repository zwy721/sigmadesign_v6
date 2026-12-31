"""The original attach function is applied before strict loading of the one B-1 asset."""
from safety import *
def b1net(device):
    import torch
    from b1 import attach,UnifiedModel
    fixed(MODEL,MODEL_SHA)
    doc=torch.load(MODEL,map_location='cpu',weights_only=False)
    sd=doc['model']
    net=attach(UnifiedModel(doc['hp'],sd['editor_head.chem'],sd['editor_head.degree']))
    net.load_state_dict(sd,strict=True)
    check('denoiser.model.b1_anchor.weight' in sd and all(torch.equal(t,sd[k]) for k,t in net.state_dict().items()),'strict B-1')
    def anchors(bb,args):
        g=args[0]
        if getattr(g,'is_anchor',None) is not None:check(not g.is_anchor.any(),'unwanted anchor')
        g.is_anchor=torch.zeros_like(g.node_entity)
    net.backbone.register_forward_pre_hook(anchors)
    net.denoiser.diffuser._so3_diffuser.set_device(device)
    return net.eval().requires_grad_(False).to(device)
