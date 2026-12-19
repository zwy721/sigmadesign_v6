"""CPU-only driver. Exact v6-5 Dock and Meeko ligand preparation, with archived receptors."""
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['MASTER'])/'code'))
import vina5 as v
assert not os.environ['CUDA_VISIBLE_DEVICES'] and v.versions['vina']=='1.2.5' and v.versions['meeko']=='0.7.1'
def do_local(i):
    d=v.folder(i)
    c=v.read(d/'score_plan.json')
    assert i!=24 and v.sha(d/'receptor.pdbqt')==c['receptor_sha']
    status=dict(**v.versions,status='OK',results={})
    x=v.Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
    x.set_receptor(str(d/'receptor.pdbqt'))
    x.compute_vina_maps(center=c['center'],box_size=c['size'],spacing=.375)
    for obj in c['items']:
        label=obj['tag']
        y=v.v4.ligand(d,x,obj)
        status['results'][label]=y
    v.dump(d/'result.json',status)
    return i
def run():
    plan=v.read(v.BASE/'plan.json')
    res=v.resources()
    workers=min(res['workers'],64)
    print('Vina',v.versions,'capacity',res,'workers',workers,flush=True)
    if plan['local']:v.parallel(do_local,plan['local'],min(32,workers),'local')
    pending=[]
    for i,k in plan['dock']:
        d=v.folder(i)
        if not (d/(k+'.pdbqt')).exists():
            assert v.read(d/'result.json')['results'][k]['status']!='OK'
            v.dump(d/(k+'.dock.json'),dict(status='SKIPPED',reason='missing PDBQT'))
            continue
        pending.append((i,k))
    if pending:v.parallel(v.dock,pending,workers,'dock')
    v.dump(v.BASE/'done.json',dict(workers=workers,resources=res,versions=v.versions,plan_sha=v.sha(v.BASE/'plan.json')))
if __name__=='__main__':run()
