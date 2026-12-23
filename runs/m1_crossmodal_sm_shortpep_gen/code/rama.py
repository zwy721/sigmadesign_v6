"""Use the installed residue-specific mmtbx Ramachandran tables."""
import safety as safe
from safety import *
from mmtbx.rotamer.ramachandran_eval import RamachandranEval
from mmtbx.validation.ramalyze import ramalyze,res_types
check(LOCK.is_file() and not os.environ['CUDA_VISIBLE_DEVICES'],'locked CPU')
safe.PHASE='blind'
evaluator=RamachandranEval()
def count(rows):
    return sum(int(ramalyze.evalScore(res_types.index(k),evaluator.evaluate(k,[phi,psi]))>0)
               for k,phi,psi in rows)
write(W/'rama.json',{k:count(v) for k,v in read(W/'angles.json').items()})
