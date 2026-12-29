"""CPU-side source and historical control verification, separate from inference."""
from safety import *
from physics import *
from importlib.metadata import version
from posebusters import PoseBusters
def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    fixed(START,W_SHA)
    fixed(M29/'code/b1.py','4663a134873eba1b9b13b1b06f3996b3571c4f649a1dd2be0278035d860f8f4a')
    fixed(Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/diff/sampling.py','04147a6e5236f408f1e74fe5e7bb6e76e148c3f83ead1652e9d428ca2a9e3afb')
    for name,h in PLAN['binaries'].items():fixed(BIN/name,h)
    check(version('posebusters')==PLAN['pb']=='0.6.5','PB')
    check(len(list((BIN.parent/'conda-meta').glob('vina-1.2.6-*.json')))==1,'vina package')
    pb=PoseBusters(config='redock')
    config={mod['rename_suffix'][1:]:mod['parameters'] for mod in pb.config['modules']
            if mod['function']=='intermolecular_distance' and mod['rename_suffix'][1:] in NAMES}
    for name,typ in zip(NAMES,['vdw','covalent']):
        c=config[name]
        check(c['radius_type']==typ and c['radius_scale']==1 and c['clash_cutoff']==.75,'PB cofactor settings')
    gate=dict(canaries=boundary_tests(),model_sha256=W_SHA,protocol_sha256=PH,zero_train=True,reselection=False,
        deterministic=True,tf32=False,autocast=False,precision='FP32',posebusters=version('posebusters'),
        intermolecular_distance=config,coordination_tests=metal_test(config),gains=GAIN,binaries=PLAN['binaries'],
        plan=PLAN['protocol'],ids=IDS,receptors={},training_steps=0)
    fixed(M29/'PB30_B1.csv','6ef65c1f836c43bcca8d5e00a74f1ce72d5b39280169725df9c2f7ccd0a7d827')
    with (M29/'PB30_B1.csv').open() as f:base=[v for v in csv.DictReader(f) if v['model']=='B1']
    check([q['pocket'] for q in base]==IDS and sum(int(v['joint']) for v in base)==19,'historical B1')
    priors={}
    for k in IDS:
        d=g2(k)
        meta=read(d/'meta.json')
        check(meta['input_sha']==read(graph_dir(k,0)/'meta.json')['input_sha'],'m32 seed-zero source lock')
        h=meta['input_sha'][1]
        fixed(protein(k),h)
        het=extract(protein(k),k)
        write(TMP/'het'/(k+'.json'),het)
        rh=sha(rec(k))
        for root in [M27,M28]:fixed(root/'.work/pdbqt'/k/'receptor.pdbqt',rh)
        gate['receptors'][k]=dict(protein_sha256=h,pdbqt=rh,het_sha256=digest(het),het_org=len(het[NAMES[0]]),
            het_inorg=len(het[NAMES[1]]),target_heavy_atoms=0,target_named_hydrogens=sum(line.startswith(('HETATM','ATOM  ')) and line[17:20].strip()==k.split('_')[1] for line in protein(k).read_text().splitlines()),fragments=meta['fragments'],g2_graph=meta['graph'])
        for s in range(20):
            x=graph_dir(k,s)
            hist=read(x/'meta.json')
            inp=loc(k,s)
            md=read(inp/'meta.json')
            old=M28/'.work/G2/inputs'/k/str(s)
            check(md==read(old/'meta.json') and hist['input_sha']==md['input_sha']==meta['input_sha'] and
                  md['initial_rmsd']>.1 and md['graph']==(hist['graph'] if s else meta['graph']),'matched inputs')
            fixed(x/'graph.pt',hist['graph'])
            fixed(old/'lig.bin',sha(inp/'lig.bin'))
            fixed(x/'lig.bin',sha(inp/'lig.bin'))
            b=pred(k,s,'base')
            doc=read(b/'pred.json')
            fixed(b/'pred.sdf',doc['sha'])
            prev=read(M28/'.work/G2/40/M2.5_M2.6_Unified'/k/str(s)/'pred.json')
            check(doc['prior_sha']==prev['prior_sha'] and (doc['model'],doc['id'],doc['sample'],doc['grid'],doc['group'])==('B1',k,s,40,'G2'),'prior')
            check(read(rec(k).parent/f'B1{s}.json')['sha']==doc['sha'],'historical Vinardo join')
            priors[k+'/'+str(s)]=dict(prior=doc['prior_sha'],sdf=doc['sha'],graph=hist['graph'],lig=sha(inp/'lig.bin'))
    check(len(priors)==600,'coverage')
    gate.update(m28_m29_priors=600,baseline_joint_ledger=19,source_digest=digest(priors),source_sha_match='m27 G2, m28 G2, m29 and m32 source (m26 seed 0)')
    write(TMP/'priors.json',priors)
    assets()
    write(TMP/'audit.json',gate)
    status('INPUTS_VERIFIED',cases=len(IDS),priors=600,metal=gate['coordination_tests'])
if __name__=='__main__':main()
