from scoring72 import *
import xml.etree.ElementTree as ET
from html import escape
from collections import OrderedDict
from numpy.random import default_rng

ARMS=OrderedDict(Base_A3=(None,False),V7_Edit_Cons=('Cons',False),V7_Edit_Active=('Active',False),
                 Cons_RescueOnly=('Cons',True),Active_RescueOnly=('Active',True))
ENERGY=['Score','Min','Dock']
OTHER=['soft75','E85','QED','SA','novel_mol','novel_scaffold']
def fmt(a):return 'NA' if a is None else f'{a:.3f}'
def percent(a):return 'NA' if a is None else f'{a:.1%}'
def mean(v):
    x=[u for u in v if u is not None]
    return float(np.mean(x)) if x else None
def assignment(rows,scores,policy,only):
    out=[]
    for x in rows:
        ok=bool(x['base']['output']['success'])
        trigger=bool(policy and x['trigger'][policy] and not(only and ok))
        edit=bool(trigger and x['accepted'])
        k='edit' if edit else 'base'
        r=x[k];g=r['geometry'].get('full',{})
        s=scores[str(x['slot'])+'_'+k]
        passed=bool(r['output']['success'])
        require(not ok or passed,'accepted failure')
        require((not edit) or (r['main_steps']==11 and r['suffix_steps']==9 and passed and len(r['bag'])==len(x['base']['bag']) and sum(i!=j for i,j in zip(r['bag'],x['base']['bag']))==1),'invalid substitution')
        out.append(dict(pocket=x['pocket'],seed=x['seed'],slot=x['slot'],passed=int(passed),triggered=int(trigger),adopted=int(edit),
                        rescued=int(edit and not ok),protected=int(trigger and ok and not edit),degraded=int(ok and not passed),
                        soft75=int(g['pairs75']>0) if g else None,E85=g.get('E85'),**{f:s.get(f) for f in ENERGY+OTHER[2:]}))
    return out
def pass3(rows):
    by=defaultdict(list)
    for v in rows:by[v['pocket']].append(v['passed'])
    require(len(by)==30 and all(len(x)==3 for x in by.values()),'cluster size')
    return [dict(pocket=k,Pass3=max(v)) for k,v in by.items()]
def summary(rows):
    passed=[r for r in rows if r['passed']]
    cnt={k:sum(r[k] for r in rows) for k in ['passed','triggered','adopted','rescued','protected','degraded']}
    return dict(cnt,rate=cnt['passed']/90,Pass3=mean(r['Pass3'] for r in pass3(rows)),
        **{k:mean(r[k] for r in passed) for k in OTHER+ENERGY},score_n={k:sum(r[k] is not None for r in passed) for k in ENERGY})
def paired(arms):
    base=arms['Base_A3'];pockets=sorted({x['pocket'] for x in base})
    draws=default_rng(642011).integers(0,30,(2000,30))
    weights=np.array([np.bincount(row,minlength=30) for row in draws])
    data=[]
    def compare(group,field,pairs):
        values=[(x['pocket'],float(x[field]),float(y[field])) for x,y in pairs if x[field] is not None and y[field] is not None]
        val=np.zeros(30);n=np.zeros(30)
        for h,a,b in values:
            j=pockets.index(h);n[j]+=1;val[j]+=b-a
        div=weights@n;use=div>0
        boot=(weights@val)[use]/div[use]
        lo,hi=np.quantile(boot,[.025,.975]).tolist() if len(boot) else (None,None)
        data.append(dict(arm=name,subset=group,metric=field,n_pairs=len(values),pockets=int((n>0).sum()),
            base=mean(a for h,a,b in values),after=mean(b for h,a,b in values),delta=mean(b-a for h,a,b in values),
            lo=lo,hi=hi,usable_draws=len(boot)))
    for name,group in arms.items():
        if name=='Base_A3':continue
        both=list(zip(base,group,strict=True))
        require(all((x['pocket'],x['seed'])==(y['pocket'],y['seed']) for x,y in both),'unpaired')
        for field in ['passed','triggered','adopted','rescued','protected','degraded']:compare('all',field,both)
        compare('all','Pass3',zip(pass3(base),pass3(group),strict=True))
        for field in OTHER+ENERGY:
            for subset,cond in [('scorable',lambda a,b:True),('both_pass',lambda a,b:a['passed'] and b['passed']),
                ('adopted',lambda a,b:b['adopted']),('adopted_both_pass',lambda a,b:b['adopted'] and a['passed'] and b['passed'])]:
                compare(subset,field,[(x,y) for x,y in both if cond(x,y)])
    with (R/'PAIRED_CI.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    return data
def extract(x,arm,scores,folder):
    row=x[arm];m=mol(row);tag=str(x['slot'])+'_'+arm
    m.SetProp('_Name',tag)
    path=folder/(arm+'.sdf')
    with Chem.SDWriter(str(path)) as w:w.write(m)
    back,=list(Chem.SDMolSupplier(str(path),removeHs=False,sanitize=True,strictParsing=True))
    require(back is not None and back.GetNumAtoms()==m.GetNumAtoms(),'SDF parsing')
    Chem.RemoveStereochemistry(back)
    Chem.AssignStereochemistryFrom3D(back,replaceExistingTags=True)
    Chem.AssignStereochemistry(back,force=True,cleanIt=True)
    err=float(np.linalg.norm(m.GetConformer().GetPositions()-back.GetConformer().GetPositions(),axis=1).max())
    require(err<.0001 and Chem.MolToSmiles(back)==Chem.MolToSmiles(m),'world coordinates or stereo')
    return dict(file=str(path.relative_to(R)),max_error_A=err,sha256=sha(path),geometry=row['geometry']['full'],passed=bool(row['output']['success']),
                smiles=Chem.MolToSmiles(m),**{k:scores[tag][k] for k in ENERGY})
def cases(rows,scores):
    keys=[r['key'] for r in table('vocabulary')]
    can=[x for x in rows if x['accepted'] and 'full' in x['base']['files'] and 'full' in x['edit']['files']]
    def order(x):
        return (x['base']['output']['success'],x['edit']['geometry']['full']['E85']-x['base']['geometry']['full']['E85'],-x['p_bad'],x['slot'])
    picks=[];seen=set()
    for x in sorted(can,key=order):
        if x['pocket'] not in seen:picks.append(x);seen.add(x['pocket'])
    picks=(picks+[x for x in sorted(can,key=order) if x not in picks])[:3]
    items=[]
    for x in picks:
        folder=R/'cases'/f"slot_{x['slot']:03d}"
        folder.mkdir(exist_ok=True,parents=True)
        items.append(dict(slot=x['slot'],seed=x['seed'],pocket=x['pocket'],fragment_zero_based=x['i'],old=keys[x['old']],new=keys[x['candidate']],
          reason=x['reason'],trigger=x['trigger'],decision=x['decision'],p_bad=x['p_bad'],p_bad_new=x['p_bad_new'],
          base=extract(x,'base',scores,folder),edit=extract(x,'edit',scores,folder)))
    write('CASE_INDEX.json',dict(coordinates='world, angstrom',order='rescues first, then E85 decrease. Prefer distinct pockets. No energy ranking.',
        requested=3,available=len(can),exported=len(items),shortfall=3-len(items),cases=items))
    return items
def lineplot(history,chosen):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 365" width="1000" height="365" font-family="DejaVu Sans, sans-serif"><rect width="100%" height="100%" fill="#f7f9fc"/>']
    colors=['#147569','#364fb7','#b85020','#9a4376','#65798e']
    def text(x,y,t,sz=12,c='#193850'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}">{escape(t)}</text>')
    def line(x,y,x2,y2,c):
        parts.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}"/>')
    for i,title in enumerate(['Critic · 512 validation complexes','Editor · corrupted sites']):
        left=55+i*494;right=left+420
        text(left,28,title,17)
        series=[('Macro-F1','macro_f1'),('AUROC','auroc'),('Clash R','recall_clash'),('Chem R','recall_chem'),('FPR','fpr')] if i==0 else [('Top 1','1'),('Top 5','5'),('Top 10','10'),('No pocket','ablation'),('Random','rand')]
        for t in np.linspace(0,1,5):
            y=285-220*t
            text(left-40,y+4,f'{t:.2f}',11)
            line(left,y,right,y,'#cedbe7')
        def xx(s):return left+420*(s-2000)/14000
        line(xx(chosen),55,xx(chosen),285,'#df9f0c')
        for r in history:text(xx(r['step'])-8,305,str(r['step']//1000)+'k',11)
        for j,(label,k) in enumerate(series):
            col=colors[j]
            text(left+85*j,338,label,12,col)
            points=[]
            for r in history:
                v=r[k] if not i else r['without_pocket']['5'] if k=='ablation' else r['random_degree']['5'] if k=='rand' else r['top'][k]
                points.append((xx(r['step']),285-220*v))
            loc=' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
            parts.append(f'<polyline points="{loc}" fill="none" stroke="{col}" stroke-width="2.3"/>')
            for x,y in points:parts.append(f'<circle cx="{x}" cy="{y}" r="2.8" fill="{col}"/>')
    write('VALIDATION.svg',''.join(parts)+'</svg>')
def forest(data):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 950 670" width="950" height="670" font-family="DejaVu Sans, sans-serif"><rect width="100%" height="100%" fill="#f7f9fc"/>']
    def txt(x,y,v,size=13,color='#193850'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{escape(v)}</text>')
    txt(30,35,'Paired changes  /  edited minus Base_A3',19)
    txt(30,59,'30 pockets  ·  2,000 cluster resamples  ·  line = 95% CI  ·  each metric has its own scale')
    for i,(field,sub) in enumerate([('passed','all'),('Pass3','all'),('soft75','both_pass'),*[(f,k) for k in ['scorable','adopted'] for f in ENERGY]]):
        y=100+62*i
        txt(30,y+8,field+' / '+sub,13)
        a,b=[next(x for x in data if x['arm']=='V7_Edit_'+name and x['subset']==sub and x['metric']==field) for name in ['Cons','Active']]
        limit=max([.001]+[abs(r[k]) for r in (a,b) for k in ('lo','hi','delta') if r[k]!=None])
        parts.append(f'<path d="M480 {y-12} v39" stroke="#8799ad"/><path d="M305 {y+7} h350" stroke="#e0e8f0"/>')
        def pos(x):return 480+170*x/limit
        for n,(r,col,name) in enumerate(zip([a,b],['#157466','#5249b0'],['Cons','Active'])):
            z=y+20*n;txt(235,z+4,name,12,col)
            if r['delta'] is not None:
                parts.append(f'<path d="M{pos(r["lo"])} {z} H{pos(r["hi"])}" stroke="{col}" stroke-width="3"/><circle cx="{pos(r["delta"])}" cy="{z}" r="4.5" fill="{col}"/>')
                txt(675,z+4,f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  n={r['n_pairs']}",12,col)
            else:txt(675,z+4,'NA  n=0',12,col)
    write('PAIRED_EFFECTS.svg',''.join(parts)+'</svg>')
def main():
    if (R/'DONE_3.json').exists():return
    require((R/'DONE_2.json').exists(),'scoring required')
    state('3','按口袋配对重采样，导出世界坐标与中文报告')
    rows=decisions();s=read('SCORING.json')
    require(s['decision_sha']==sha(R/'TASKS.jsonl') and len(rows)==90,'unsealed results')
    arms={k:assignment(rows,s['items'],*a) for k,a in ARMS.items()}
    summary0={k:summary(v) for k,v in arms.items()}
    require(summary0['Base_A3']['passed']==76 and all(not q['degraded'] for q in summary0.values()),'regression')
    write('SUMMARY.json',summary0)
    write('LEDGERS.jsonl',''.join(json.dumps(dict(arm=k,**v),separators=(',',':'))+'\n' for k,a in arms.items() for v in a))
    data=paired(arms)
    items=cases(rows,s['items'])
    history=[json.loads(line) for line in (R/'VAL_METRICS.jsonl').read_text().splitlines()]
    cal=read('CALIBRATED_THRESHOLDS.json')
    require([v['step'] for v in history]==list(range(2000,16001,2000)),'validation history')
    lineplot(history,cal['step']);forest(data)
    for n in ('VALIDATION.svg','PAIRED_EFFECTS.svg'):ET.parse(R/n)
    from report72 import report
    report(rows,history,cal,summary0,data,items)
    require(read('FROZEN_AFTER.json')['assets']==check_inputs(),'frozen input mismatch')
    mark('3','全部统计、案例核验和报告已写入，等待归档推送')
if __name__=='__main__':run(main)
