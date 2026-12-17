"""Independent counts per unique CrossDocked train parent, cross-checked against sealed pair counts."""
import os, gzip, json
from collections import Counter
from sigmadesign6.common import rows,T,L,read
from sigmadesign6.chemistry import strip,LABELS,smi
from sigmadesign.joint.release_graphs import publication_scripts
from schema import save
def main():
    publication_scripts()
    from slot_codec import decode
    parents={int(x['graph']):x['canonical'] for x in rows(T/'parents.csv') if x['split']=='train'}
    count=Counter(int(x['graph']) for x in rows(T/'pairs.csv') if x['split']=='train')
    assert len(parents)==7600 and set(parents)==set(count)
    seen=set();per=Counter();pairs=Counter()
    with gzip.open(L/'library/molecules.jsonl.gz') as stream:
        for line in stream:
            d=json.loads(line);g=d['graph_id']
            if g not in parents:continue
            m=decode(d)
            assert smi(m)==parents[g] and g not in seen
            seen.add(g)
            pp={p['source_anchor'] for s in d['slots'] for p in s['ports']}
            mods=[o['source_atoms'] for s in d['slots'] for o in s['modifications']]
            _,edits,_,_=strip(m,mods,pp)
            for _,_,ls in edits:
                for atom,t in ls:
                    per[LABELS[t]]+=1;pairs[LABELS[t]]+=count[g]
    assert seen==set(count)
    assert [pairs[x] for x in LABELS[1:]]==read(T/'SPLIT_AUDIT.json')['train']['labels'][1:]
    print(len(seen),per,pairs)
    save('tmp/crossdocked.json',dict(train_parents=len(seen),train_pairs=sum(count.values()),per_parent=per,per_pair=pairs))
if __name__=='__main__':main()
