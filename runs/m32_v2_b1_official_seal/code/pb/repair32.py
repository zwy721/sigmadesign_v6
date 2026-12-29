"""Symmetric scoring sensitivity, restricted to atom types rejected by the pinned parser."""
from score32 import *
import score32
def variants():
    out={}
    allowed={'7B2C_TP7':'Xe','7D6O_MTE':'Mo','7Q27_8KC':'B','7WY1_D0L':'Mo'}
    for row in read(W/'parser.json'):
        k=row['id']
        check(row['ok'] and {a[0] for a in row['dropped']}=={allowed[k]},'unsupported types')
        src=W/'pdbqt'/k/'receptor.pdbqt'
        fixed(src,row['original'])
        p=W/'parser'/(k+'_supported.pdbqt')
        fixed(p,row['filtered'])
        clean=[v for v in src.read_text().splitlines() if not (v.startswith(('ATOM','HETATM')) and v.split()[-1]==allowed[k])]
        check(clean==p.read_text().splitlines() and len(src.read_text().splitlines())-len(clean)==len(row['dropped']),'only unsupported atoms')
        out[k]=dict(before=row['original'],after=row['filtered'],omitted=row['dropped'],type=allowed[k])
    check(set(out)==set(allowed),'parser inventory')
    return out
def repair():
    score32.predictions,score32.assets=sealed()
    score32.receptors=read(W/'receptors.json')
    check(meta.version('posebusters')=='0.6.5','version')
    for f,h in PLAN['binaries'].items():fixed(BIN/f,h)
    compat=variants()
    failures={}
    for m,k,s in itertools.product(['B1','orig'],compat,range(20)):
        p=W/'errors'/f'{m}_{k}_{s}.json'
        if p.is_file():
            err=read(p)
            check(err['job']==[m,k,s] and 'Atom type '+compat[k]['type']+' is not a valid AutoDock type' in err['error'],'compatibility cause')
            failures[p.name]=sha(p)
    check(len(failures)==160,'per-seed evidence')
    pin('PB_VINARDO_COMPAT.json',dict(scope='Vinardo receptor only',PB='full PDB unchanged',affected=compat,
        unchanged=303,original_errors=len(failures),errors_sha=digest(failures),symmetric=True,parser=sha(W/'parser.json'),model_output_changes=0))
    score32.alternatives=compat
    # Do not run concurrently with the exact-protocol workers on these keys.
    todo=list(itertools.product(['B1','orig'],compat,range(20)))
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        rows=list(pool.map(score32.redock,todo))
    check(len(rows)==160,'compatibility panel')
    write(W/'compat_scored.json',dict(n=len(rows),rows=digest(rows)))
if __name__=='__main__':repair()
