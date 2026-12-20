"""CPU only. Reuse the sealed Meeko + Vina implementations with per-result checkpoints."""
from pathlib import Path
import os,sys,json,hashlib,traceback
assert os.environ['CUDA_VISIBLE_DEVICES']==''
R=Path(os.environ['R'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((R/'DONE_1.json').read_text())['lock']==sha(R/'DECISION_LOCK.json')
for name,digest in json.loads((R/"DECISION_LOCK.json").read_text())["pins"].items():assert sha(R/name)==digest
sys.path.insert(0,str(Path(os.environ['MASTER'])/'code'))
import vina5 as v
assert v.versions['vina']=='1.2.5' and v.versions['meeko']=='0.7.1'
def local(i):
    d=v.folder(i)
    c=v.read(d/'score_plan.json')
    assert i!=24 and v.sha(d/'receptor.pdbqt')==c['receptor_sha']
    todo=[x for x in c['items'] if not (d/(x['tag']+'.local.json')).exists()]
    if not todo:return i
    x=v.Vina(sf_name='vina',cpu=1,seed=642014,verbosity=0)
    x.set_receptor(str(d/'receptor.pdbqt'))
    x.compute_vina_maps(center=c['center'],box_size=c['size'],spacing=.375)
    for obj in todo:
        tag=obj['tag']
        assert sha(d/(tag+'.sdf'))==obj['sha']
        y=v.v4.ligand(d,x,obj)
        v.dump(d/(tag+'.local.json'),y)
    return i
def main():
    plan=v.read(v.BASE/'plan.json')
    cap=v.resources()
    workers=min(cap['workers'],60)
    print(cap,workers,v.versions,flush=True)
    if plan['local']:v.parallel(local,plan['local'],min(24,workers),'local')
    pending=[]
    for i,tag in plan['dock']:
        d=v.folder(i)
        if (d/(tag+'.dock.json')).exists():continue
        if not (d/(tag+'.pdbqt')).exists():
            assert v.read(d/(tag+'.local.json'))['status']!='OK'
            v.dump(d/(tag+'.dock.json'),dict(status='SKIPPED',reason='missing ligand PDBQT'))
        else:pending.append((i,tag))
    if pending:v.parallel(v.dock,pending,workers,'dock')
    v.dump(v.BASE/'done.json',dict(workers=workers,resources=cap,versions=v.versions,plan_sha=sha(v.BASE/'plan.json')))
if __name__=='__main__':
    try:main()
    except (FloatingPointError,AssertionError) as e:
        v.dump(R/'STOP.json',dict(phase='2',error=str(e),trace=traceback.format_exc()))
        raise
