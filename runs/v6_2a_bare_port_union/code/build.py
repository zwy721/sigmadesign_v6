from sigmadesign6.common import *
from sigmadesign6.bare_bank import BareBank,tally
from sigmadesign6.chemistry import LABELS
from sigmadesign5 import templates as t
from collections import Counter
import torch, time, resource
import banklib

R=path('R')
def main():
    tick=time.perf_counter()
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    torch.set_num_threads(1)
    os.chdir(V)
    lock=read(A/'VOCAB_LOCK.json')
    assert list(LABELS)==lock['id_to_label'] and read(A/'GATE0.json')['lock_sha256']==sha(A/'VOCAB_LOCK.json')
    assert sha(Path(t.__file__))==sha(M/'code/templates_fixed.py')
    assert sha(F/'bodies_clean.pt')==read(F/'checks/bank.json')['pinned']
    clean=banklib.pt(F/'bodies_clean.pt')
    original=banklib.bank()
    release={int(r['row']):r for r in rows(A/'release_rows.csv')}
    assert len(release)==12236
    bank,d=BareBank.build(original,clean,release,set(lock['exceptions']))
    stats=d['stats']
    table(R/'bank_by_core.csv',stats)
    table(R/'donors.csv',d['rows'])
    table(R/'m2_rejections.csv',d['rejected'],['row','key','order','rmsd','reason','port','shift','d0','d1'])
    top=sorted(stats,key=lambda r:(-r['growth'],-r['directions'],r['key']))[:15]
    table(R/'growth_top15.csv',top)
    cache=R/'bodies_bare_union.pt'
    torch.save(bank.bodies,cache)
    if cache.stat().st_size>20_000_000:
        ignore=R/'.gitignore'
        if '/'+cache.name not in ignore.read_text().splitlines():
            with ignore.open('a') as fh:fh.write('/'+cache.name+'\n')
    write(R/'BARE_REFS.json',bank.refs)
    assert len(clean)==3578
    dropped=Counter(v['reason'] for v in d['rejected'])
    assert d['counts']['orders']==d['counts']['passed']+sum(dropped.values())
    # "New" is checked conservatively: an inherited short contact is
    # recognized only if every field of its entire original body is identical.
    inherited=[]; introduced=[]
    for contact in d['clashes']:
        key=contact['key']
        before=clean.get(key)
        after=bank.body(key)
        same=before is not None and set(before)==set(after) and all(
            torch.equal(x,after[k]) if torch.is_tensor(x) else x==after[k] for k,x in before.items())
        dest=inherited if same and contact in d['old_clashes'] else introduced
        dest.append(contact)
    no_states=[s['key'] for s in stats if not s['accepted']]
    print('contact audit',len(inherited),'unchanged,',len(introduced),'new',flush=True)
    doc=dict(stage='CPU',chemistry_gate=not introduced, new_clashes=introduced,inherited_unchanged=inherited,without_accepted_states=no_states,static_gate=False,original=tally(clean),union=tally(bank.bodies),
        representative_direct=sum(v['direct'] for v in stats),donors=d['counts'],m2_filtered=sum(dropped.values()),rejections=dropped,
        merge_radius_A=t.MERGE_ANGSTROM,exact_duplicates=sum(v['redundant_states'] for v in stats),
        invalid_graphs=0,nonfinite=0,lost_anchors=0,old_clashes=d['old_clashes'],union_clashes=d['clashes'],
        top_15=top,max_build=max(stats,key=lambda r:r['build_s']),max_patterns=max(stats,key=lambda r:r['patterns']),
        max_directions=max(stats,key=lambda r:r['directions']),cpu_build_s=time.perf_counter()-tick,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cache_bytes=cache.stat().st_size,
        rebuild='bash runs/v6_2a_bare_port_union/build.sh',
        files={p.name:sha(p) for p in [cache,R/'BARE_REFS.json']},
        inputs={p.name:sha(p) for p in [F/'bodies_clean.pt',A/'release_rows.csv',A/'VOCAB_LOCK.json',M/'code/templates_fixed.py',D/'sigmadesign6/bare_bank.py']})
    write(R/'BANK_AUDIT.json',doc)
    print(doc['original'],doc['union'],dropped,len(d['old_clashes']),len(d['clashes']),flush=True)
    assert doc['chemistry_gate'],introduced[:5]
    again=BareBank.load(R)
    assert list(again.bodies)==list(bank.bodies)
if __name__=='__main__':main()
