from policy import *
import math
from collections import defaultdict
TESTS=read(B/'SCORING_PROTOCOL.json')['tests']
BOX=read(B/'BOXES.json')
CHEM='Score Min Dock LE heavy QED SA SA_norm novel scaffold_novel'.split()
OUT='success strict PB22 e2e_PB22 strict_PB22 k added clash_pairs E_total'.split()+CHEM
def num(x):
    if x in ('',None):return None
    y=float(x)
    check(math.isfinite(y),'number')
    return int(y) if y.is_integer() else y
def historical():
    # PB and Vina values are read here after internal choices; never in the proposal module.
    chem={}
    for f in records(F):chem.setdefault(f['panel']+'_'+f['slot'],f)
    out={}
    for r in data():
        a=r.a
        x={k:num(a[k]) for k in ['success','strict','PB22','k','added','clash_pairs','E_total',*TESTS]}
        x.update(e2e_PB22=int(a['joint']),strict_PB22=x['strict']*x['PB22'],world_sha256=a['world_sha256'],terminal=a['terminal'])
        x.update({k:num(chem[r.key].get(k)) for k in CHEM})
        for k in ['Score','Min','Dock','QED','SA_norm']:check(x[k]==num(a[k]),'baseline join '+k)
        out[r.key]=x
    return out
def delete_values():
    out={}
    for x in records(DEL):
        if x['arm']!='Del-Gentle' or x['selector']!='Rule-Top1' or x['tier'] not in ('1','2'):continue
        k=x['panel']+'_'+x['slot']
        if x['triggered']=='0':continue
        y={name:num(x.get('raw_'+name)) for name in OUT+TESTS}
        y.update(world_sha256=x['raw_world_sha256'],terminal=x['terminal'])
        p=S0/'.work/jobs'/k/x['frag_idx']/'8/done.json'
        prior=read(p)
        check(prior['terminal']==y['terminal'] and prior['files'].get('full',{}).get('sha256','')==y['world_sha256'],'S0 reuse')
        y['added']=prior['output']['added']
        out[k]=y
    return out
def extpath(r,rec):
    f=rec['files'].get('full')
    if f:return TMP/'energy'/digest([r.pocket,f['sha256']])
@lru_cache(None)
def external(h,w):
    root=TMP/'energy'/digest([h,w])
    pb=read(root/'pb.json')
    sc=read(root/'result.json')
    check(pb['source']==w and pb['receptor']==BOX[h]['protein'],'join')
    for name,val in sc['hashes'].items():fixed(root/name,val)
    fixed(root/'raw.sdf',pb['sdf'])
    fixed(root/'mol.sdf',pb['ligand'])
    fixed(root/'receptor.pdbqt',BOX[h]['pdbqt'])
    check(all(read(root/'score_plan.json')[k]==BOX[h][k] for k in ['center','size']),'box')
    check(list(pb['tests'])==TESTS and pb['passed']==int(all(v==1 for v in pb['tests'].values())),'PB')
    check(sc['score_status']=='OK' and sc['dock_status']=='OK','Vina coverage')
    return dict(**{k:pb[k] for k in CHEM[4:]},**{k:sc[k] for k in CHEM[:3]},LE=sc['Score']/pb['heavy'],PB22=pb['passed'],**pb['tests'])
class Results:
    def __init__(self):
        self.pools,self.rs=execution()
        self.baseline=historical()
        self.old={(self.rs[k].pocket,v['world_sha256']):v for k,v in self.baseline.items() if v['world_sha256']}
        self.delval=delete_values()
    @lru_cache(None)
    def raw(self,k,arm,j):
        if arm=='Stop':return self.baseline[k]
        if arm=='A2':return self.delval.get(k,self.baseline[k])
        r=self.rs[k]
        y=load(k,arm,j)
        q=y['output']
        f=y['files'].get('full')
        w=f['sha256'] if f else ''
        if f:
            fixed(TMP/f['path'],w)
            prev=self.old.get((r.pocket,w))
            stats=external(r.pocket,w) if prev is None else {m:prev.get(m) for m in CHEM+['PB22']+TESTS}
        else:
            check(not q['success'],'world')
            stats=dict(PB22=0)
        return dict(terminal=y['terminal'],world_sha256=w,k=len(y['bag']),success=q['success'],added=q['added'],strict=q['strict'],
             clash_pairs=y['risk']['clash_pairs'],E_total=y['risk']['E_total'],e2e_PB22=q['success']*stats['PB22'],
             strict_PB22=q['strict']*stats['PB22'],**stats)
def choose_mechanism():
    # Only post hoc aggregate summaries are used; selection across three mechanics, never probe ranking.
    result=Results()
    choices={}
    for arm in ('D1','D2','D3'):
        pairs=[]
        for i in result.pools['CD']:
            k=f'C2_{i}'
            if not plan(k)['D']['candidates']:continue
            if not load(k,arm,0)['accept']:continue
            x=result.raw(k,arm,0)
            if load(k,arm,0)['accept']:pairs.append((x,result.baseline[k]))
        n=len(pairs)
        m=sum(x['e2e_PB22'] for x,_ in pairs)
        delta=sum(x['Score']-a['Score'] for x,a in pairs)/n if n else None
        choices[arm]=dict(n=n,passed=m,retention=m/n if n else None,delta_score=delta,product=-(m/n)*delta if n else None)
    winner=max(choices,key=lambda k:(choices[k]['n']>0,choices[k]['product'] or 0,choices[k]['passed']))
    write(TMP/'winner.json',dict(arm=winner,aggregate=choices))
    status('POST_HOC_MECHANISM',arm=winner,scores=choices)
if __name__=='__main__':choose_mechanism()
