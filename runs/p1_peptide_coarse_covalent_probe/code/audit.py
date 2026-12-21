"""CPU preflight. Rebuild both graphs for the exact frozen P0 rows and compare B, including all cut indices."""
from safety import *
from coarse import build,vocabulary
import multiprocessing as mp
from samples import unpack
import torch,shutil,statistics

def dist(v):return [min(v),statistics.median(v),max(v)]
def entries(d):
    fixed(T,d['inventory']['CPSea']['sha256'])
    files,archive=unpack()
    check(archive==d['inventory']['CPSea'],'archive drift')
    out=[]
    for row in d['rows']:
        name=row['file']
        p=W/'cpsea_samples'/name if row['source']=='CPSea' else D/row['source']/'pdbs'/name
        fixed(p,row['sha256'])
        out.append([row['id'],row['source'],str(p),*row['chains'],row['aa'],None])
    return out

def main():
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    digest=verify()
    cfg,d,cv,ov=[read(O/k) for k in SOURCES]
    roster=entries(d)
    check([e[0] for e in roster]==cfg['ids'] and len(roster)==30 and [p['id'] for p in ov['paired']]==TRAIN,'roster')
    write(W/'roster.json',roster)
    with mp.get_context('fork').Pool(6) as pool:
        for k in pool.imap_unordered(build,[(i,e,d['rows'][i],cv['rows'][i]) for i,e in enumerate(roster)]):
            status('AUDIT',id=k)
    caps=dict(B=[],C=[]);full={};rows=[]
    for i,key in enumerate(cfg['ids']):
        ex,row,c=torch.load(W/f'pair{i}.pt',weights_only=False,map_location='cpu')
        for s in 'BC':caps[s]+=c[s]
        full[key]=ex;rows.append(row)
    stats={}
    for s in 'BC':
        v=[r[s] for r in rows]
        total=sum(r['n_frag'] for r in v)
        stats[s]=dict(n_frag=dist([r['n_frag'] for r in v]),total=total,single_C=sum(r['single_C'] for r in v),
             single_fraction=sum(r['single_C'] for r in v)/total,graph_edges=dist([r['graph_edges'] for r in v]),
             avg_edges=statistics.mean(r['graph_edges'] for r in v),amide_cut=sum(r['amide_cut'] for r in v),
             amides=sum(r['amide_count'] for r in v),opened=sum(bool(r['ring_cuts']) for r in v),
             ring_cuts=sum(len(r['ring_cuts']) for r in v),closure=sum(len(r['closure']) for r in v),
             CA_count=sum(r['CA_count'] for r in v),vocab=vocabulary(caps[s]))
    v=[r['C']['native'] for r in rows]
    a=stats['C']
    a.update(max_roundtrip_A=max(q['native_roundtrip_A'] for q in v),max_ring_err_A=max(q['native_max_ring_err_A'] or 0 for q in v),
        flips=sum(q['CA_flips'] for q in v),omega_max_deg=max(q['native_omega_max_deg'] for q in v),
        protected_ring_CA_CB=sum(len(r['rules']['protected_ring_CA_CB']) for r in rows),
        phi_psi=sum(r['rules']['phi_psi'] for r in rows))
    check([a[k] for k in ('amide_cut','amides','opened','closure','flips','CA_count')]==[0,338,12,12,0,293],'chemistry')
    check(a['max_roundtrip_A']<1e-4 and a['max_ring_err_A']<1e-4,'roundtrip')
    check(stats['B']['total']==1170 and stats['B']['single_C']==548,'P0 singleton count')
    check(stats['B']['vocab']['isomeric']['all']['hits']==1154,'P0 vocabulary')
    torch.save(full,W/'graphs.pt')
    shutil.copytree(K/'v7_1b_deco_v2_probe/igso_cache',W/'igso',dirs_exist_ok=True)
    write('CLEAVAGE_C_AUDIT.json',dict(cpu_pass=True,p0_B_exact=True,summary=stats,rows=rows))
    conf=dict(p0_sha=digest,u1_sha=HASHES[U1],bank_sha=HASHES[BANK],static_sha=HASHES[STATIC],
        graph_sha=sha(W/'graphs.pt'),seed=SEED,ids=cfg['ids'],train=TRAIN,arms=ARMS,stress=cfg['stress'],cases=cfg['cases'],
        grid=cfg['grids']['cubic17'],seeds={k:[cfg['seeds'][k]+off for off in [0,100000,200000]] for k in TRAIN},
        precision='deterministic FP32',tf32=False,amp=False,A3=False,steps=1200,ema=.99,batch=2,
        optimizer='AdamW',lr=5e-5,cosine_steps=[801,1200],min_lr=5e-6,wd=.01,clip=1.,
        loss=dict(translation=2.,rotation=.5,bondi=cfg['bondi_weight'],cutoff=.25,bondi_scale=.90,
                 cov_components=['bond','angle13','omega','chiral'],coefficients=[1.,1.,1.,1.],
                 ring_weight=2.,angle13='one observation per center, neighbor and incident cut',
                 omega='sin(omega)^2',volume='scalar triple product of unit N,C,CB directions'),
        monitors=dict(interval=200,noise=[.12,.48],pair_seed=SEED+5000),
        acceptance=dict(rmsd_A=2.,omega_deg=5.,ring_A=[.15,.20],flips=0))
    write('CONFIG.json',conf)
    status('CPU_PASS',B=stats['B']['n_frag'],C=a['n_frag'],single_C=a['single_C'],ring_cuts=a['ring_cuts'])
if __name__=='__main__':main()
