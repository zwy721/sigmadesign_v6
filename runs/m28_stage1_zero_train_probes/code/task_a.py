"""Matched PB308 control. m27 functions are loaded only after hashes and boundary installation."""
from cards28 import *
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from collections import Counter
import math,statistics
MW=M27/'.work'
for n,h in {'run':'3175ea5acdb2c932cae578e7597e79003296573ab5f505d8ce53005d79c0ba8f',
 'select_ids':'7e9316af5937070f9cf0451848a73c058593da55793a178f5a2fff573ea6f818',
 'energy':'8a39a819463bb776235e605f2faa17de521d761d36484c5ec90153c30dcdd321',
 'tables':'63ef1a2f0162c0d245a0c3ddc7c47b61d99f20d091fa320232ac8e1d3a1a53c4'}.items():fixed(M27/'code'/(n+'.py'),h)
fixed(M27/'FINAL_CHECKS.json','5c8821fe7fb89b92eb98d98ed2f2383a50758bf9b0ebfa56a806f4b5cbeb8ed7')
audit=read(M27/'FINAL_CHECKS.json')
for n,h in audit['artifact_sha256'].items():fixed(M27/n,h)
from select_ids import b,MODELS,B,sub,sel,fr,band,bands,p308
orig,model,_,u1=MODELS
out=R/'task1a'
base=list(csv.DictReader((M27/'DIAG_PER_COMPLEX.csv').open()))
baseline=[r for r in base if r['experiment']=='B0-2' and r['pool']=='20' and 'Vinardo-PB5' in r['selection'].split('|')]
zero={(r['model'],r['id']):r for r in base if r['group']=='G2'}
check(audit['passed'] and sub==audit['selection']['sub'] and {r['id'] for r in baseline}==set(sub)
      and Counter(map(band,sub))==dict.fromkeys(bands,10),'30 IDs')
counts=[sum(k!='7XPO_UPG' and band(k)==h for k in p308 if k in fr) for h in bands]
check(counts==[116,139,52],'weights '+str(counts))
weights=b.weights()
def source(k,s):
    return MW/('G1' if s else 'G2')/'inputs'/k/str(s)
def raw(k,s):
    return source(k,s) if s else B/'.work/inputs'/k/'0'
def prep():
    assets()
    for i in (0,1,3):
        p,h=weights[i];fixed(p,h)
        check(h==audit['environment']['weights_sha256'][MODELS[i]],'weight')
    fixed(MW/'selection.json','f9274a8ed232f7d8042d18cd72e5d995580ed7f7936b0ad051ebde1d50404f5d')
    check(audit['protocol']['G2']==[10,0,0,0] and b.version('posebusters')=='0.6.5','protocol')
    from energy import BIN,run
    check(len(list((BIN.parent/'conda-meta').glob('vina-1.2.6-*.json')))==1,'Vina package')
    pins={}
    for k in sel:
        for s in range(20 if k in sub else 1):
            d=source(k,s);meta=read(d/'meta.json')
            l=raw(k,s)
            fixed(l/'graph.pt',read(l/'meta.json')['graph'])
            fixed(d/'graph.pt',meta['graph']);fixed(d/'ref.sdf',meta['reference'])
            check(meta['input_sha']==[sha(p) for p in b.paths(k)] and sha(d/'lig.bin')==sha(l/'lig.bin'),'data identity')
            dest=TMP/'G2/inputs'/k/str(s)
            dest.mkdir(exist_ok=True,parents=True)
            for f in ['lig.bin','meta.json','ref.sdf']:
                if not (dest/f).exists():shutil.copyfile(d/f,dest/f)
                fixed(dest/f,sha(d/f))
            pins[f'{k}/{s}']=[meta['graph'],sha(l/'graph.pt'),sha(d/'lig.bin'),*meta['input_sha']]
        if k in sub:
            p=MW/'pdbqt'/k/'receptor.pdbqt'
            dest=TMP/'pdbqt'/k
            dest.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,dest/p.name)
            fixed(dest/p.name,sha(p))
            pins[k]=sha(p)
    pin(TMP/'A_assets.json',pins)
    pin(out/'PROTOCOL.json',dict(m27=sha(M27/'FINAL_CHECKS.json'),ids=sub,groups=counts,sha=sha(TMP/'A_assets.json'),
        unified=W_SHA,protocol=audit['protocol'],vinardo=run(['vina','--version']).strip(),vina_package='1.2.6',
        binaries={n:sha(BIN/n) for n in ['vina','obabel']},pb='0.6.5',training=0,hook=boundary_tests()))
    print('CPU_VERIFIED',counts,flush=True)

def gpu(rank,mi,phase):
    precision(f'a_{phase}_{mi}_{rank}')
    import torch,run as engine
    pins=read(TMP/'A_assets.json')
    fixed(TMP/'A_assets.json',read(out/'PROTOCOL.json')['sha'])
    for p,h in (weights[0],weights[mi]):fixed(p,h)
    b.weights=lambda:[weights[0],weights[mi]]
    net,states=b.init('cuda')
    net.model.load_state_dict(states[1],strict=True)
    check(not net.training and all(not p.requires_grad and p.dtype==torch.float32 for p in net.parameters()),'frozen')
    # In clean G2 the receptor (including center) is independent of the conformer seed.
    # Preserve the exact G1 candidate fragment graph used for each of m27's 19 nonzero seeds.
    def graph(g,k,s):
        def load(d,h):
            fixed(d/'graph.pt',h)
            return torch.load(d/'graph.pt',weights_only=False,map_location='cpu')[0]
        x=load(source(k,0),pins[k+'/0'][0]);y=load(raw(k,s),pins[f'{k}/{s}'][1])
        a=int((x.node_entity>=4).sum());c=int((y.node_entity>=4).sum())
        ep=x.edge_index[0]<a;el=y.edge_index[0]>=c
        assert torch.equal(ep,x.edge_index[1]<a) and torch.equal(el,y.edge_index[1]>=c)
        for key in 'x ref_pos node_entity mask residue_types frag_counter frag_atom_idx frag_idx_map'.split():
            x[key]=torch.cat([x[key][:a],y[key][c:]])
        x.edge_index=torch.cat([x.edge_index[:,ep],y.edge_index[:,el]+a-c],dim=1)
        for key in ('edge_attr','edge_entity'):x[key]=torch.cat([x[key][ep],y[key][el]])
        for key in 'triangulation_indexes overconstrained_anchors overconstrained_dummies frag_sizes dummy_frag_sizes'.split():x[key]=y[key]
        assert s or len(x.frag_sizes)==fr[k]
        return x
    engine.graph=graph
    jobs=([[(k,0) for k in sel[j:j+8]] for j in range(0,48,8)] if phase=='zero' else
          [[(k,s) for s in range(1,20)] for k in sub])
    for keys in jobs[rank::4]:
        engine.batch_run(net,'G2',MODELS[mi],keys)
        for k,s in keys:
            p=b.path(k,s,MODELS[mi],40) if b.W==TMP/'G2' else TMP/'G2/40'/MODELS[mi]/k/str(s)
            r=read(p/'pred.json')
            fixed(p/'pred.sdf',r['sha'])
            if not s:check(r['prior_sha']==zero[MODELS[mi],k]['prior_sha256'],'seed0 prior')
    fixed(*weights[mi])

def assess(job):
    import energy,tables
    k,s,m=job
    b.W=TMP/'G2'
    b.rank_score((k,s,m,40))
    # Reuse score_only logic with model-specific paths and energy files.
    energy.score((k,s,'score'))
    d=b.path(k,s,m,40)
    r=b.pb(k,s,m,40)
    if s==0:
        ref=zero[m,k];prior=read(MW/'G2/40'/m/k/'0/pb.json')
        check(abs(float(ref['rmsd_A'])-r['rmsd'])<1e-5 and prior['checks']==r['checks'] and
            prior['sha']==ref['output_sha256'] and prior['prior_sha']==r['prior_sha'],'seed0 parity '+k)
    return k,s

def evaluate(mi,phase):
    import energy,inspect,tables
    m=MODELS[mi]
    # Adapters change file locations only.
    code=inspect.getsource(energy.score).replace("W/'G1'","W/'G2'").replace("MODELS[0]","label").replace("mode+str(s)","label+str(s)")
    exec(compile(code,'m27 energy.score','exec'),dict(vars(energy),label=m),vars(energy))
    todo={(k,s,m) for k in sub for s in ([0] if phase=='zero' else range(1,20))}
    with ProcessPoolExecutor(14) as pool:
        fs=[]
        while todo or fs:
            if (TMP/'a_abort').exists():raise RuntimeError('GPU failed')
            for j in sorted(todo):
                k,s,_=j
                if (TMP/'G2/40'/m/k/str(s)/'pred.json').exists():
                    fs.append(pool.submit(assess,j));todo.remove(j)
            for f in fs[:]:
                if f.done():f.result();fs.remove(f)
            if fs or todo:time.sleep(2)
    print('SCORED',m,phase)
def run_model(mi):
    t=time.monotonic()
    def run(i,offset):
        with acquire(i,'A') as env:
            ps=[subprocess.Popen([sys.executable,'-Bu',__file__,'gpu',str(j),str(mi),phase],env=env) for j in (offset,offset+2)]
            return [p.wait() for p in ps]
    for phase in ['zero','pool']:
        scoring=subprocess.Popen([sys.executable,'-Bu',__file__,'score',str(mi),phase])
        with ThreadPoolExecutor(2) as ex:
            jobs=[ex.submit(run,i,j) for j,i in enumerate((1,6))]
            codes=sum([x.result() for x in jobs],[])
        if any(codes):
            (TMP/'a_abort').touch()
            scoring.wait();raise RuntimeError(codes)
        check(scoring.wait()==0,'scoring or parity failed')
        print('PASS',mi,phase,flush=True)
    return time.monotonic()-t
def main():
    if len(sys.argv)>1:
        if sys.argv[1]=='gpu':gpu(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
        else:evaluate(int(sys.argv[2]),sys.argv[3])
        return
    prep()
    (TMP/'a_abort').unlink(missing_ok=True)
    for mi in (1,3):
        if mi==3 and read(TMP/'a_time_1.json')['seconds']>=480:break
        f=TMP/f'a_time_{mi}.json'
        if not f.exists():write(f,dict(seconds=run_model(mi)))
    print('A_GPU_AND_SCORING_DONE')
if __name__=='__main__':main()
