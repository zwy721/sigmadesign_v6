set -euo pipefail
source "$(dirname "$0")/env72.sh"
export OUT=$R/diagnostics/engine TMPDIR=$R/diagnostics XDG_CACHE_HOME=$R/diagnostics MPLCONFIGDIR=$R/diagnostics/mpl TORCH_HOME=$R/diagnostics/torch
mkdir -p "$TMPDIR"
"$PY" -B -u - <<'PY'
from engine72 import *
require(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'cpu only')
z,dual=runtime()
print('Schedule',z.spec(MAIN)['refresh'],z.spec(W)['start'])
f=force6.mount(dual)
obs,place=prep_deco()
print('Deco',obs,place)
source=Source({'train':table('train')[:1],'val_select':[]})
sampler=Sampler.__new__(Sampler)
sampler.sol=source.sol;sampler.src=source;sampler.z=z
z.c.layouts=z.c.m2=source.sol.layouts;z.c.refs=source.sol.bank.refs
r=source.rs['train'][0];h=r['pocket']
assert r['inchi14'] not in {a['inchi14'] for b in ['test_dev','val_select'] for a in table(b)}
x=source.example(r);keys=x['keys']
pk=source.pocket(h)
bag=[source.ids[k] for k in keys]
s=sampler.sample(h,bag,pk,z.O)
print('train input',s.n,len(s.p),s.l.total)
print('CPU only',not torch.cuda.is_initialized())
PY
