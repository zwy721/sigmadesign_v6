"""Self-contained SVG for registered main effects and paired ID-level differences."""
from common6b import *
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET
INK='#10273c';MUTED='#4c647a';TEAL='#006b68';ORANGE='#a54a13';NAVY='#2a527e'
def chart(groups,ci):
    p=[]
    emit=p.append
    emit('<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="1010" viewBox="0 0 1220 1010" role="img" aria-labelledby="title desc">')
    emit('<title id="title">A3_D0 减 Base 的配对差与口袋分布</title><desc id="desc">上部为三层点估计与 95% 置信区间。下部依官方 ID 顺序展示共同通过槽的口袋平均变化。</desc>')
    emit('<rect width="1220" height="1010" fill="#fff"/><g font-family="Inter, Segoe UI, PingFang SC, Microsoft YaHei, sans-serif">')
    def label(x,y,v,size=16,fill=INK,weight=400,align='start'):
        emit(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{align}">{escape(str(v))}</text>')
    def line(x,y,u,v,c,w=1):
        emit(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}"/>')
    def dot(x,y,c,r=4):
        emit(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')
    label(38,40,'SIGMADESIGN     /     V6–6B     •     CROSSDOCKED 100',15,TEAL,700)
    label(38,85,'A3_D0 相对 Base 的配对变化',33,INK,700)
    label(38,118,'按官方 ID 整组重抽 2,000 次，横线为 95% 区间。通过率按固定分母，其余指标按两组共同通过槽。',18,MUTED)
    panels=['all','missing23','strict']
    names=['全部 100','原缺库 23','训练双未见 37']
    ink=[TEAL,NAVY,ORANGE]
    items=[('success','完整通过率','百分点',100),('strict','严格通过率','百分点',100),('full.clash75','完整分子软碰撞率','百分点',100),
           ('score','Vina Score','kcal/mol',1),('min','Vina Min','kcal/mol',1),('dock','Vina Dock','kcal/mol',1)]
    for i,(k,title,units,scale) in enumerate(items):
        x=38+397*(i%3);y=150+241*(i//3)
        emit(f'<rect x="{x}" y="{y}" width="357" height="221" rx="10" fill="#f2f6fa"/>')
        label(x+16,y+31,title,19,INK,650)
        label(x+338,y+31,units,14,MUTED,400,'end')
        rows=[]
        for pn in panels:
            z=ci[pn,D0+' - Base','own' if i<2 else 'matched',k,'mean']
            rows.append([scale*float(z[key]) for key in ('delta','low','high')])
        lim=max(abs(v) for q in rows for v in q)*1.10
        cx=x+225
        def xp(v):return cx+v*102/lim
        line(cx,y+47,cx,y+181,'#96aabc',1.4)
        for j,(v,l,h) in enumerate(rows):
            yy=y+68+j*49
            label(x+15,yy-3,names[j],14,MUTED)
            label(x+15,yy+15,format(v,'+.2f' if scale!=1 else '+.3f'),16,ink[j],650)
            line(xp(l),yy,xp(h),yy,ink[j],3)
            for val in l,h:line(xp(val),yy-5,xp(val),yy+5,ink[j],1.5)
            dot(xp(v),yy,ink[j],5)
        line(xp(-lim),y+184,xp(lim),y+184,'#b7cad7')
        for n in (-lim,0,lim):label(xp(n),y+205,format(n,'.2f') if n else '0',13,MUTED,400,'middle')
    label(38,674,'每个口袋的原位 Score 变化',23,INK,680)
    label(38,705,'每点为同一 ID 下共同可评分槽的均差，负值表示原位评分降低。缺失值不作零处理。',16,MUTED)
    scores={(q['method'],q['slot']):q['score'] for q in lines(R/'VINA_DETAILS.jsonl.gz') if q['kind']=='full' and q['method'] in ('Base',D0)}
    pairs=[]
    for i in range(100):
        ds=[]
        for slot in range(10*i,10*i+10):
            a=scores.get(('Base',slot));b=scores.get((D0,slot))
            if a is not None and b is not None:ds.append(b-a)
        pairs.append((sum(ds)/len(ds) if ds else None,len(ds)))
    bound=max(1,math.ceil(max(abs(v) for v,n in pairs if n)))
    xf=lambda j:102+10.66*j
    yf=lambda q:834-99*q/bound
    for v in [bound,0,-bound]:
        yy=yf(v);line(85,yy,1175,yy,'#9eb1c3' if v==0 else '#d3dfeb')
        label(68,yy+5,v,14,MUTED,500,'end')
    for i,(v,n) in enumerate(pairs):
        x=xf(i)
        if v is not None:
            c=TEAL if v<0 else ORANGE if v>0 else MUTED
            emit(f'<g><title>ID {i}, n={n}, Δ={v:+.4f} kcal/mol</title>')
            line(x,834,x,yf(v),c,1.8);dot(x,yf(v),c,3.8);emit('</g>')
        else:label(x,854,'×',15,MUTED,500,'middle')
        if not i%10 or i==99:label(x,956,i,14,MUTED,400,'middle')
    label(38,956,'ID',14,MUTED)
    label(38,986,'单位为 kcal/mol。负值代表计算打分降低，不能推断实测亲和力。',15,MUTED)
    emit('</g></svg>')
    svg='\n'.join(p)+'\n'
    ET.fromstring(svg)
    write('PAIRED_EFFECTS.svg',svg)
