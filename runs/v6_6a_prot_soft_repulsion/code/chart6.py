"""Aligned cluster-bootstrap panels for the four comparisons with Base."""
from common6 import *
from html import escape
import math

def chart(doc):
    canvas=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 405" width="1280" height="405" role="img" aria-labelledby="title">','<title id="title">与 Base 相比的完整分子通过率、软碰撞率、原位及局部优化打分差，95% 口袋整组区间</title>',
        '<rect width="1280" height="405" rx="13" fill="#f7f9fb"/>',
        '<g font-family="Noto Sans CJK SC,Microsoft YaHei,Arial,sans-serif">']
    def label(x,y,s,n,anchor='start',color='#163346',weight='400'):
        canvas.append(f'<text x="{x:.1f}" y="{y}" font-size="{n}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(s)}</text>')
    def rule(x1,y1,x2,y2,col='#d0dbe3',w=1,dash=''):
        dots=f' stroke-dasharray="{dash}"' if dash else ''
        canvas.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1}" y2="{y2}" stroke="{col}" stroke-width="{w}"{dots}/>')
    label(18,33,'完整分子相对 Base 的变化',23,weight='bold')
    label(1255,32,'95% 配对区间  ·  30 个口袋  ·  2,000 次重采样',15,'end','#506779')
    for i,a in enumerate(ARMS[1:]):
        y=131+58*i
        if a==doc['selection']['winner']:canvas.append(f'<rect x="10" y="{y-24}" width="1258" height="49" rx="7" fill="#e0f1ef"/>')
        label(24,y+6,f'A{i+1}',20,weight='bold')
    for j,(key,title,benefit,unit) in enumerate([('success','通过率',1,100),('full_clash75','0.75 软碰撞率',-1,100),('full_Score_mean','Vina Score',-1,1),('full_Min_mean','Vina Min',-1,1)]):
        vals=[doc['metrics'][a][key] for a in ARMS[1:]]
        left=88+295*j;right=left+244
        low=min(0,*[r['diff_low']*unit for r in vals]);high=max(0,*[r['diff_high']*unit for r in vals])
        tick=10**math.floor(math.log10(max(high-low,1e-3)))
        if (high-low)/tick<2:tick/=4
        elif (high-low)/tick<4:tick/=2
        lo=tick*math.floor(low/tick);hi=tick*math.ceil(high/tick)
        if hi==lo:hi=lo+tick
        def at(t):return left+(right-left)*(t-lo)/(hi-lo)
        center=(left+right)/2
        label(center,70,title,18,'middle',weight='bold')
        label(center,92,('百分点' if unit==100 else 'kcal/mol')+('  ·  越高越好' if benefit>0 else '  ·  越低越好'),14,'middle','#425f72')
        rule(at(0),105,at(0),333,'#506779',1.5,'4 4')
        rule(left,333,right,333,'#aabac8')
        for t in sorted({lo,hi,0}):
            rule(at(t),333,at(t),338,'#62788f')
            label(at(t),355,f'{t:g}',14,'middle')
        for i,r in enumerate(vals):
            y=137+58*i
            x,l,h=[at(r[k]*unit) for k in ('difference','diff_low','diff_high')]
            color='#166556' if benefit*r['difference']>=0 else '#a44927'
            rule(l,y,h,y,color,3)
            for t in [l,h]:rule(t,y-5,t,y+5,color,2)
            canvas.append(f'<circle cx="{x:.2f}" cy="{y}" r="5.5" fill="{color}"/>')
            label(x,y-10,format(r['difference']*unit,'+.1f' if unit==100 else '+.3f'),14,'middle',color,'bold')
    label(22,388,'阴影标记按预定规则选出的方案。通过率分母固定为 90，软碰撞与 Vina 按各自通过集计算。虚线为零差。',16,color='#425f72')
    canvas.append('</g></svg>')
    write('PAIRED_EFFECTS.svg','\n'.join(canvas)+'\n')
