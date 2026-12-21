"""Freeze the input panel, comparison seeds and training protocol before CUDA."""
from safety import *
import numpy as np,torch,shutil
from collections import Counter
from rdkit import Chem,rdBase
def dist(values):
    return dict(min=min(values),median=float(np.median(values)),max=max(values))
def vocabulary(groups):
    bodies=torch.load(BANK,weights_only=True,map_location='cpu')
    a=np.load(STATIC,allow_pickle=False)
    check(a['feat'].shape==(2183,270) and len(bodies)==2184,'vocabulary shape')
    del bodies['920/C1CCCCCCCCC1']
    mols=[Chem.MolFromSmiles(k.split('/',1)[1]) for k in bodies]
    check(Counter(m.GetNumHeavyAtoms() for m in mols)==Counter(a['heavy'].tolist()),'heavy counts')
    vocab=[set(Chem.MolToSmiles(m,iso) for m in mols) for iso in [False,True]]
    def stat(frag,iso):
        counts=Counter(f[iso] for f in frag)
        miss=Counter({k:n for k,n in counts.items() if k not in vocab[iso]})
        hits=counts.total()-miss.total()
        return dict(n=counts.total(),hits=hits,coverage=hits/counts.total() if counts else None,
            unique=len(counts),unique_hits=len(counts)-len(miss),missing_types=len(miss),top20=miss.most_common(20))
    return dict(entries=len(mols),excluded='920/C1CCCCCCCCC1',distinct_keys=[len(v) for v in vocab],
        sources={group:{k:{mode:stat([x for x in v if f(x)],i) for i,mode in enumerate(['nonisomeric','isomeric'])}
        for k,f in [('all',lambda x:True),('side',lambda x:x[2])]} for group,v in groups.items()})
def main():
    info=read(W/'selection.json')
    rows=[]; audit=[]; graphs={}; groups={'combined':[]}
    invalid=[]
    for i,entry in enumerate(info['entries']):
        row,d,obj,caps=torch.load(W/f'pair{i:02d}.pt',map_location='cpu',weights_only=False)
        k=row['id']
        check(k==entry[0] and row['sha256']==sha(Path(entry[2])),'fingerprint')
        check(row['ligand']['sanitize'] and row['pocket']['sanitize'],'PDB')
        for scope,b in [('raw',row['bounds']),('A',d['A']['bounds']),('B',d['B']['bounds'])]:
            for kind,col in b.items():
                if col['invalid']:invalid.append([k,scope,kind,col['invalid']])
        rows.append(row);audit.append(d);graphs[k]=obj
        groups['combined']+=caps
        groups.setdefault(row['source'],[]).extend(caps)
    dims=read(H/'CONFIG.json')['hp']['equiformer_config']
    summary={k:sum(r[k] for r in rows) for k in ('aa','L','D','amides','backbone_CN','ncaa_label','closed')}
    summary['raw_sanitized']=sum(r['ligand']['raw_sanitize'] for r in rows)
    summary['types']=Counter(s for r in rows for s in r['closure_type'])
    data=dict(passed=not invalid,inventory=info['inventory'],summary=summary,
        dims={k:dims[k] for k in ['atom_feature_dims','edge_feature_dims']},invalid=invalid,rows=rows)
    write('DATA_AUDIT.json',data)
    check(not invalid,str(invalid[:2]))
    agg={}
    for src in groups:
        part=[d for d in audit if src=='combined' or d['source']==src]
        agg[src]={k:dist([r[k] for r in part]) for k in ('aa','N_lig','N_prot')}
        for s in 'AB':
            v=[d[s] for d in part]
            agg[src][s]={k:dist([r[k] for r in v]) for k in ('n_frag','graph_edges','graph_nodes')}
            agg[src][s].update(one_piece=sum(r['n_frag']==1 for r in v),ring_open=sum(bool(r['ring_cuts']) for r in v),
                    amide_cut=sum(r['amide_cut'] for r in v),backbone_CN_cut=sum(r['backbone_CN_cut'] for r in v))
    va=vocabulary(groups)
    check(all(len(r['B']['closure'])==len(row['closure_pairs']) for r,row in zip(audit,rows)),'closure rank')
    write('CLEAVAGE_AUDIT.json',dict(passed=True,aggregate=agg,vocabulary=va,rows=audit))
    torch.save(graphs,W/'graphs.pt')
    ids=list(graphs)
    train=[ids[0],ids[5],ids[11],'3ask','3v7d','5gr9','CP01','CP02']
    grid6=[ids[0],ids[11],'3ask','3v7d','CP01','CP02']
    stress=[ids[11],'CP07']
    check(all(graphs[k]['B'].aa==15 for k in stress),'stress length')
    igso=K/'v7_1b_deco_v2_probe/igso_cache'
    shutil.copytree(igso,W/'igso',dirs_exist_ok=True)
    grid=read(S/'tmp/work/engine/PROTOCOL.json')['grids']['M2_OPEN_BASE']
    cfg=dict(seed=SEED,ids=ids,rdkit=rdBase.rdkitVersion,stress=stress,seeds={k:SEED+i for i,k in enumerate(ids)},
        grid6=grid6,train=train,cases=[ids[11],'3ask','CP02'],batch=2,steps=600,lr=5e-5,weight_decay=.01,
        optimizer='AdamW',clip=1.,ema=.99,precision='deterministic FP32',A3=False,empty_protein=False,
        pocket='10 A any heavy atom, entire protein residues; CA edges cutoff 15 A',
        fragment_A='SigmaDataset.fragment_and_annotate canonical; ignore_conjugated_torsion=False',
        fragment_B='rotatable phi/psi, native side-chain torsions, non-conjugated single bonds on cycles >=8, protect amides and small rings',
        grids=dict(cubic17={k:grid[k] for k in ['time','noise']},linear40=dict(
            time=np.linspace(1,grid['time'][-1],41).astype('float32').tolist(),
            noise=(.1*np.linspace(1,0,40)**2).astype('float32').tolist())),
        ema_sha256=HASHES[CKPT],u1_sha256=HASHES[U1],bank_sha256=HASHES[BANK],static_sha256=HASHES[STATIC],
        graph_sha256=sha(W/'graphs.pt'),audits={k:sha(R/k) for k in ['DATA_AUDIT.json','CLEAVAGE_AUDIT.json']},
        bondi_weight=read(H/'UNIT_TESTS.json')['calibration']['weight'],bondi_threshold=.90,bondi_t_max=.25,
        native_loss='U1 score matching translation 2, rotation 0.5, fragment scaling 1',ring_loss=False)
    write('CONFIG.json',cfg)
    status('CPU_PASS',summary=summary,stats=agg['combined'])
if __name__=='__main__':main()
