"""Read-only CPU inspection of the failed input, no model construction or execution."""
from base31 import *
check(not os.environ['CUDA_VISIBLE_DEVICES'] and not read('GATE0.json')['passed'],'not stopped')
src=Pool()
large=[r for r in src.full if 7<=r['k']<=10]
np.random.default_rng(642061).shuffle(large)
r=sorted([r for r in large if r['k']==10 and r.get('P')],key=lambda r:-r['P'])[0]
ex=src.example(r,None)
g=ex.graph
i,j=g.edge_index
dist=((g.ref_pos[i]-g.ref_pos[j])/2.7).norm(dim=-1)
co=(dist<=1e-5)&g.mask[i]&g.mask[j]
counts={str(k):int(((g.edge_entity==k)&co).sum()) for k in g.edge_entity.unique().tolist()}
write('GEOMETRY_AUDIT.json',dict(input_sha=r['sha'],nfrag=ex.nfrag,small_vector_limit=1.e-5,
    existing_directed_edges_under_limit=counts,method='static inspection, no model or trajectory',attribution='unresolved'))
print(counts)
