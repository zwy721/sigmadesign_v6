"""Read-only interface to the locally built trusted v6-2b caches."""
from pathlib import Path
import sqlite3,zlib,pickle
from functools import lru_cache

def connect(root,name):
    p=(Path(root)/(name+'.sqlite')).resolve()
    db=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('PRAGMA query_only=ON')
    return db

def get_example(db,split,i):
    """Use the original GEOM row number or original CrossDocked pair ID."""
    row=db.execute('SELECT payload,weight,seen_murcko FROM samples WHERE split=? AND id=?',(split,i)).fetchone()
    if row is None:raise KeyError((split,i))
    result=pickle.loads(zlib.decompress(row[0]))
    return dict(result,weight=row[1],seen_murcko=row[2])

def sample_index(db,split):
    return db.execute('SELECT id,parent,n,weight,seen_murcko FROM samples WHERE split=? ORDER BY id',(split,)).fetchall()

def load_bank(root,reference_dir):
    from sigmadesign6.bare_bank import BareBank
    import torch,json
    bodies=torch.load(Path(root)/'bodies_bare_geom_union.pt',map_location='cpu',weights_only=True)
    refs=json.loads((Path(reference_dir)/'BARE_REFS.json').read_text())
    bad='920/C1CCCCCCCCC1'
    # The 2184-key storage archive is lossless. Expose only 2183 active keys.
    assert bad in bodies
    return BareBank({k:b for k,b in bodies.items() if k!=bad},{k:v for k,v in refs.items() if k!=bad})

class Alternatives:
    """Recover every containing pattern, including supersets of each witness."""
    def __init__(self,bank):
        self.bank=bank
    @lru_cache(maxsize=2184)
    def inverted(self,key):
        b=self.bank.body(key)
        lut=[set() for _ in b['tip']]
        for pid,pat in enumerate(b['patterns']):
            for d in pat:lut[d].add(pid)
        return lut
    def patterns(self,record,f,state):
        lut=self.inverted(record['keys'][f])
        ids=sorted(set.intersection(*(lut[int(d)] for d in state[:-2])))
        assert state[-2] in ids
        return ids
    def local_atoms(self,record,f,state):
        from bisect import bisect_right
        b=self.bank.body(record['keys'][f])
        return [int(b['site'][bisect_right(b['offsets'],int(d))-1]) for d in state[:-2]]
