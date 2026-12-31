"""Use exactly worker.main with the last 60 PB jobs reserved for primary lease."""
import worker
from safety import BL,check
orig=worker.read
def partial(p):
    x=orig(p)
    if p==BL/'ids.json':
        check(len(x)==307,'identifiers')
        return x[:-60]
    return x
worker.read=partial
worker.main()
