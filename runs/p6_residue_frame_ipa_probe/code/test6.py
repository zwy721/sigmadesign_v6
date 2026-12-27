"""No blind labels. Exercise reconstruction, degeneracy gradients, topology and scoring."""
from score6 import *
from data6 import template
from model6 import oxygen,terms,gsframe
from scipy.spatial.transform import Rotation

def main():
    safe.PHASE='train'
    fixed(W/'graphs.json',read('SPLIT_AUDIT.json')['graph_digest'])
    graphs=read(W/'graphs.json')
    keys=read(PW/'sets.json')['train']
    for k in keys[:4]:
        f=W/'inputs'/(k+'.pt');fixed(f,graphs[k]['sha256'])
        x=torch.load(f,weights_only=False)
        verify_input(x)
        a=x.graph.ref_pos[x.P:x.P+x.N].double().clone()
        a+=torch.arange(x.aa).repeat_interleave(torch.tensor([len(template(v)) for v in x.seq]))[:,None]*2.
        i=x.geom[0]
        a[i[1]]=2*a[i[0]+2]-a[i[0]+1]
        a.requires_grad_()
        for cyc in (False,True):
            edges=torch.tensor(x.peptide+([(x.aa-1,0)] if cyc else []))
            geo=i,edges,cyc
            y=oxygen(a,geo)
            q=torch.tensor(Rotation.random(random_state=143).as_matrix())
            assert torch.allclose(y@q+5,oxygen(a@q+5,geo),atol=1.e-8)
            assert torch.allclose((y[x.N:]-y[i+2]).norm(dim=-1),a.new_full((x.aa,),1.231))
            loss=terms(a,geo).sum()+y.square().mean()
            grad,=torch.autograd.grad(loss,a)
            assert torch.isfinite(grad).all()
        heavy,_=rebuild(x,y.detach().numpy())
        coords,g=bundle(heavy)
        z=dict(nb=coords[bbidx(g)],rb=coords[:10],iface=[0,1],rec=coords,gr=g)
        pair=cdist(coords,coords)
        z.update(ct=contacts(pair,g,g),ctbb=contacts(pair,g,g,bb=True))
        result=metrics(z,coords,g)
        assert abs(result['DockQ']-1)<1e-10 and result['f_nat_bb']==1
    print('four synthetic cases passed')
if __name__=='__main__':main()
