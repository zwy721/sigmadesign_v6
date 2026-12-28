"""Post-lock independent CPU preparation. Retry only unambiguous disulfides as in m28."""
from post import *
import pickle,zlib,math

def main():
    locked()
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    for p,h in read('BLIND_CODE_LOCK.json').items():fixed(Path(p),h)
    import scoring29 as sc
    roster()
    def prepare(pair):
        i,r=pair
        f=TMP/'full'/r['cache']
        fixed(f,r['sha'])
        _,_,pdb=pickle.loads(zlib.decompress(f.read_bytes()))
        d=TMP/'growing/crystal'/str(i)
        d.mkdir(parents=True,exist_ok=True)
        if not (d/'protein.pdb').exists():write(d/'protein.pdb',pdb)
        h=r['pocket']
        fixed(d/'protein.pdb',h)
        root=TMP/'receptors'/h
        def attempt():sc.rec(dict(i=i,pocket=h))
        try:attempt()
        except subprocess.CalledProcessError:
            log=(root/'prep.log').read_text()
            check('Expected 2 paddings' in log and not (root/'receptor.pdbqt').exists(),'unknown Meeko failure')
            sg={(l[21],l[22:27].strip()):tuple(float(l[j:j+8]) for j in (30,38,46))
                for l in pdb.splitlines() if l[12:16].strip()=='SG' and l[17:20]=='CYS'}
            pairs=[(x,y,math.dist(sg[x],sg[y])) for x,y in itertools.combinations(sg,2) if 1.7<math.dist(sg[x],sg[y])<2.25]
            check(len(pairs)==1,'ambiguous SG pair')
            (c,a),(b,t),delta=pairs[0]
            check(c==b and f'({c}:{a}, {c}:{t})' in log,'wrong SG pair')
            write(root/'cyx.json',dict(template=f'{c}:{a},{t}=CYX',sg_A=delta))
            shutil.copyfile(root/'prep.log',root/'first_failure.log')
            attempt()
        check((root/'receptor.pdbqt').stat().st_size>1000,'empty receptor')
        return dict(i=i,pdb=r['pdb'],pocket=h,receptor=sha(root/'receptor.pdbqt'),
                    cyx=read(root/'cyx.json') if (root/'cyx.json').exists() else None)
    with futures.ThreadPoolExecutor(6) as pool:rows=list(pool.map(prepare,enumerate(read(TMP/'rows.json')['growth'])))
    check(len(rows)==30 and len({x['pocket'] for x in rows})==30,'panel')
    pin('CRYSTAL_RECEPTORS.json',dict(script=sha(R/'code/receptors29.py'),decision=sha(R/'DECISION_LOCK.json'),rows=rows))
    print('RECEPTORS',len(rows),sum(bool(x['cyx']) for x in rows))
if __name__=='__main__':main()
