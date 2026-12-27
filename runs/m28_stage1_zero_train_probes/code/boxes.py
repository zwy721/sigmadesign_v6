from panels import *
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import subprocess,io,zlib
VINA=Path(sys.executable).parent.parent.parent/'vina_work/bin'
BASE=TMP/'receptors'
def pinned():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'cpu')
    fixed(REF/'code/worker71.py','5a226d089b69b34bffe6b5826ca68f194295cd706e7ae2bd46b4e825ed1a54db')
    fixed(S/'code/dock6.py','a71fb01202279c5875f13ab57eff573d0fae50df6f4d9a6990b8a80ae743d2e4')
    fixed(Path(os.environ['E'])/'code/vina_worker4.py','840080a70fb40bfe4b8493f4a19ec54b7f9973c2d6c2762ea378861b01351ec8')
    fixed(A/'code/score4.py','ca9c97a9dc65a54ae0d968c487da851d89171aeeb451928dd37235384653351e')
    fixed(A/'CONFIG.json','ac8ec79e1352b8d8605f449407a5812337c549aacfd1f1c3462d4a61ea271d0d')
    for n,h in read(A/'CONFIG.json')['scoring']['detected'].items():fixed(VINA/n,h)
    fixed(REF/'SCORING.json','0e277ea957c838549640d15b95aba6fd9419812a5a8045b6b02fd93b7bc7f531')
def main():
    pinned()
    import torch,numpy as np
    d1,d2=load_panels()
    pd={r['pocket']:r['pdb'] for r in d2}
    check(len(pd)==30 and all(q['source']=='val_select' for q in d2),'D2 membership')
    check(not any(any(v.values()) for v in read(B/'ASSETS.json')['subset_overlap'].values()),'exclusions')
    check(read(TRAIN_DB.parent/'manifest.json')['official_split']=='train','train receptor source')
    allowed={(r['pocket'],r['pdb']) for r in roster()['val_select']}
    check(set(pd.items())<=allowed,'not admitted')
    with db(TRAIN_DB) as c:
        rows=c.execute("select json_extract(record,'$.inputs.pocket_sha256'),json_extract(record,'$.inputs.pocket') from examples where ok=1 and json_extract(record,'$.inputs.pocket_sha256') in ("+','.join('?'*len(pd))+") order by id",tuple(pd))
        items={h:(path,pd[h]) for h,path in rows}
    check(set(items)==set(pd),'unverified paths')
    out=subprocess.check_output([sys.executable,'-IBS',str(R/'code/read_dev.py')],input=json.dumps(items).encode())
    raw=dict(map(json.loads,out.splitlines()))
    src=(A/'code/score4.py').read_text()
    exec(src[src.index('def receptor('):src.index('def process(')],globals())
    ref=read(REF/'SCORING.json')['boxes']
    conns=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    boxes={}
    for h in sorted(set(q['pocket'] for q in d1+d2)):
        folder=BASE/h;folder.mkdir(parents=True,exist_ok=True)
        for c in conns:
            row=c.execute('select payload from pockets where sha=?',(h,)).fetchone()
            if row:break
        check(hashlib.sha256(row[0]).hexdigest()==read(B/'ASSETS.json')['pocket_payload_sha256'][h],'pin')
        pk=torch.load(io.BytesIO(zlib.decompress(row[0])),weights_only=True,map_location='cpu')
        g,fr=pk['graph'],pk['frame']
        x=(g['pos'].double()@fr['axes'].double().T+fr['origin'].double()).float().numpy()
        p=x[((pk['element']>1)&g['mask']&(g['node_entity']==4)).numpy()]
        bx=boxes[h]=dict(center=((p.max(0)+p.min(0))*.5).tolist(),size=np.maximum(np.float32(24),np.ptp(p,axis=0)+12.).tolist())
        if h in ref:
            q=ref[h];root=CACHE/Path(os.environ['E']).name/'scoring'/f"protein_{q['index']:02}"
            prev=read(root/'score_plan.json')['protein']
            check(prev['input_sha']==h and all(bx[k]==q[k] for k in bx),'D1 box')
            for f,digest0 in [('protein.pdb',prev['prepared_pdb_sha']),('receptor.pdbqt',q['sha'])]:
                shutil.copyfile(root/f,folder/f);fixed(folder/f,digest0)
        else:
            f=folder/'raw.pdb';f.write_text(raw[h]);fixed(f,h)
            bx['preparation']=receptor(f,folder)
            check(bx['preparation']['complete']>0,'empty')
        bx['protein']=sha(folder/'protein.pdb')
    def prep(h):
        f=BASE/h
        if not (f/'receptor.pdbqt').exists():
            with (f/'prep.log').open('w') as log:
                run=subprocess.run([str(VINA/'python'),'-B',str(R/'code/vworker.py'),'receptor'],cwd=f,
                    env=dict(os.environ,PYTHONPATH=''),stdout=log,stderr=subprocess.STDOUT)
            if run.returncode:
                check("Expected 2 paddings" in (f/'prep.log').read_text(),'receptor prep '+h)
                sg={int(l[22:26]):np.array([float(l[j:j+8]) for j in (30,38,46)]) for l in (f/'protein.pdb').read_text().splitlines() if l[12:16].strip()=='SG' and l[21]=='A'}
                pairs=[(int(i),int(j),float(np.linalg.norm(sg[i]-sg[j]))) for i,j in itertools.combinations(sg,2) if 1.7<np.linalg.norm(sg[i]-sg[j])<2.25]
                ids=sorted(set(v for i,j,_ in pairs for v in (i,j)))
                check(len(ids)==2*len(pairs)>0,'ambiguous disulfide')
                write(f/'cyx.json',dict(template='A:'+','.join(map(str,ids))+'=CYX',pairs=pairs))
                with (f/'retry.log').open('w') as log:
                    subprocess.run(run.args,cwd=f,env=dict(os.environ,PYTHONPATH=''),stdout=log,stderr=subprocess.STDOUT,check=True)
        if (f/'cyx.json').exists():boxes[h]['cyx']=read(f/'cyx.json')
        check((f/'receptor.pdbqt').stat().st_size>1000,'PDBQT')
        boxes[h]['pdbqt']=sha(f/'receptor.pdbqt')
    with ThreadPoolExecutor(8) as ex:list(ex.map(prep,boxes))
    pin(B/'BOXES.json',boxes)
    print('BOXES_LOCKED',len(boxes))
if __name__=='__main__':main()
