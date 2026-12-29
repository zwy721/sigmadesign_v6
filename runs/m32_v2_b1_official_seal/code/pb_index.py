"""CPU inventory only. Read historical input metadata, never model outputs."""
from safety import *
from collections import Counter,defaultdict
ROOTS[M28]='6cfaaa9920df5e25262c21c317c28ea4589907626f6d508ee6946ab1f6f083f2'
DATA=Path('/data2/zhouwanyao/geom_crossdocked_20261022/raw/posebusters_8278563')
ORIG_SHA='db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382'
def main():
    check(not PANEL and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    a=read(checked(M28,'task1a/PROTOCOL.json'))
    seq=DATA/'posebusters_pdb_ccd_ids.txt'
    ids=set(seq.read_text().split())
    bad='7XPO_UPG'
    check(len(ids)==308 and bad in ids and read(PB_ROOT/'.work/inputs'/bad/'0/failed.json')['stage']=='input','excluded complex')
    ids.remove(bad)
    train=CACHE71/'sets.json'
    fixed(train,'aff161d6a2e6d2eee593f8e0b038af7dc4c6668fd13418db3f151876a089698c')
    u={v['inchi14'] for v in read(train)['train']}
    pb=M29/'.work/pb.json'
    fixed(pb,read(checked(M29,'DATA_INVENTORY.json'))['PB428']['blacklist_sha256'])
    keys=defaultdict(set)
    for r in read(pb):keys[r['id']].add(r['inchi14'])
    overlap=u.intersection(*[set.union(*keys.values())])
    check(len(overlap)==read(checked(M29,'SPLIT_AUDIT.json'))['original_U1_overlap']['PB428']['inchi14']==23,'historical exposure')
    roster=[]
    for k in sorted(ids):
        d=PB_ROOT/'.work/inputs'/k/'0'
        x=read(d/'meta.json')
        check(bool(keys[k]),'PB key missing')
        n=x['fragments']
        roster.append(dict(id=k,k=n,band=['1-3','4-6','7+'][int(n>=4)+int(n>=7)],overlap=bool(overlap&keys[k]),
            source_sha=x['input_sha'],seed0_graph=x['graph'],seed0_meta=sha(d/'meta.json')))
    counts=Counter(v['band'] for v in roster)
    check(counts=={'1-3':116,'4-6':139,'7+':52} and set(a['ids'])<=ids,'PB308 composition')
    archive={}
    for group,d in [('m26',PB_ROOT/'.work'),('m27_G1',M27/'.work/G1')]:
        q=d/'40/SigmaDock_orig'
        archive[group]=sum((q/k/str(s)/'pred.json').is_file() for k in ids for s in range(20))
    check(max(archive.values())<6140,'full baseline available')
    pin('PB_PANEL.json',roster)
    pin('PB_PROTOCOL.json',dict(protocol=a['protocol'],binaries=a['binaries'],reference_protocol=sha(M28/'task1a/PROTOCOL.json'),
        N=20,seeds=list(range(20)),size=len(roster),source_sha=sha(seq),strata=counts,
        excluded={bad:'Missing C-alpha at TYR A 226 in upstream pocket'},panel_sha=sha(R/'PB_PANEL.json'),
        overlap_keys_PB428=len(overlap),overlap_keys_digest=digest(sorted(overlap)),strict_n=sum(not r['overlap'] for r in roster),
        archived_candidates=archive,baseline='independent G1 SigmaDock_orig rerun',orig_sha=ORIG_SHA))
    status('PB_PROTOCOL',counts=counts,strict=read('PB_PROTOCOL.json')['strict_n'],archive=archive)
if __name__=='__main__':main()
