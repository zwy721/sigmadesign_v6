"""Test parser compatibility independently of scores and rankings."""
from score32 import *
def test(k):
    rec=W/'pdbqt'/k/'receptor.pdbqt'
    fixed(rec,receptors[k])
    # One fixed, already generated input. Discard all numeric outputs.
    ligand=W/'generated'/'B1'/k/'0'/'pred.sdf'
    fixed(ligand,predictions['B1'][key(k,0)]['sha'])
    tmp=W/'parser'/f'{k}.pdbqt'
    run(['obabel',ligand,'-O',tmp,'-h'])
    def attempt(p):
        proc=sp.run([str(BIN/'vina'),'--receptor',str(p),'--ligand',str(tmp),'--scoring','vinardo','--cpu','1','--seed','1','--score_only','--autobox'],capture_output=True,text=True,timeout=120)
        if proc.returncode==0:return None
        return proc.stderr[-500:].strip()
    p=rec
    errors=[]
    dropped=[]
    buf=rec.read_text().splitlines(keepends=True)
    while True:
        err=attempt(p)
        if err is None:break
        errors.append(err)
        m=re.search('Atom type (\\S+) is not a valid AutoDock type',err)
        if not m:break
        lines=[v for v in buf if v.startswith(('ATOM','HETATM')) and v.split()[-1]==m[1]]
        if not lines:break
        dropped.extend([[m[1],v[17:20].strip(),v[21:26].strip()] for v in lines])
        buf=[v for v in buf if v not in lines]
        p=W/'parser'/(k+'_supported.pdbqt')
        write(p,''.join(buf))
    if errors:return dict(id=k,errors=errors,dropped=dropped,ok=err is None,original=sha(rec),filtered=sha(p))
if __name__=='__main__':
    predictions,_=sealed()
    receptors=read(W/'receptors.json')
    for f,h in PLAN['binaries'].items():fixed(BIN/f,h)
    (W/'parser').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:bad=[v for v in pool.map(test,IDS) if v]
    write(W/'parser.json',bad)
    print([(v['id'],v['ok'],v['dropped'][:3],v['errors'][-1][:95]) for v in bad])
