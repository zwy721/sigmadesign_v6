from runtime_s1a import *
def run(stage,rank,n):
    e,pools,rs=gpu(stage,rank,n)
    checks={}
    for j,r in enumerate(rs.values()):
        deco=r.panel=='C2' and r.slot in pools['B']
        editor=r.key in pools['A'] or (r.panel=='C2' and r.slot in pools['CD'])
        if not (deco or editor):continue
        owner()
        d=TMP/'heads'/str(rank)/r.key
        if not (d/'done.json').exists():
            s,v,x,pk,q=original(e,r,d)
            item={}
            if deco:
                (row,),pr=mech.decorate(e,s,q,v,pk,d/'picked',False)
                check(pr is not None and pr.dtype==np.float32,'deco')
                check(row['files']['full']['sha256']==r.world_sha256,'gamma=1 world '+r.key)
                for name in ('DI_actions.json','DI.rdmol','bare.rdmol'):
                    check((d/'picked'/name).read_bytes()==(Path(r.picked)/name).read_bytes(),'gamma=1 bytes '+r.key+' '+name)
                item.update(deco=array(d/'probs.npy',pr),actions=sha(d/'picked/DI_actions.json'),world=r.world_sha256)
            if editor:
                p=e.risk(x)[1]
                check(p.dtype==np.float32 and p.shape==(len(r.bag),2183),'editor')
                item['editor']=array(d/'editor.npy',p)
            write(d/'done.json',item)
        checks[r.key]=read(d/'done.json')
        if len(checks)%25==0:status('REPLAY',rank=rank,slots=len(checks))
    complete(e,stage,rank,records=checks)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
