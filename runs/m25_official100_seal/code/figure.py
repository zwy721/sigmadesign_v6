"""Scale each endpoint once across the three strata. No hand-edited result values."""
from safety import read,write
import math,html
LABELS=['v6-5','v6-6b','v7-2b','v7-final','U1 B_NN','U1 B_A3','U1 C_NN','U1 C_A3','M2.5 B_NN','M2.5 B_A3','M2.5 C_NN','M2.5 C_A3']
GROUPS={'all':'全部 100','missing23':'原缺库 23','strict':'严格双未见 37'}
COLS=[('success','完整通过 ↑'),('strict','严格通过 ↑'),('clash75','软碰撞 ↓'),
      ('score','Score ↓'),('min','Min ↓'),('dock','Dock ↓')]
def draw(s):
    W,H=1490,1770
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
       '<title id="title">M2.5 与 U1 及四级官方基线</title>',
       '<desc id="desc">三组面板逐行显示十二个方法的六项指标。横线表示按口袋重采样得到的 95% 置信区间。</desc>',
       '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>']
    ink='#182c40'
    sub='#536a7d'
    def text(x,y,value,size=16,color=ink,anchor='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{html.escape(str(value))}</text>')
    def line(x1,y1,x2,y2,c,w=1):
        svg.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{c}"/>')
    rect(0,0,W,H,'#f7f9fb')
    text(40,57,'M2.5  官方盲测  /  100 个口袋，每个口袋 10 个种子',31,ink,weight=700)
    text(40,94,'圆点为估计值，线段为口袋聚类 Bootstrap 95% CI。每列在三组面板中使用同一刻度。',17,sub)
    for i,(name,color) in enumerate([('历史基线',sub),('B  固定 R1 袋','#006d74'),('C  自提袋','#9d4a1b')]):
        text(985+155*i,53,name,17,color,weight=650)
    text(1448,94,'通过率与软碰撞用百分比表示，能量单位为 kcal/mol。',15,sub,'end')
    scales=[]
    for j,(k,label) in enumerate(COLS):
        if j<3:scales.append((0.,1.))
        else:
            vals=[x for panel in s['panels'].values() for a in s['arms'] for x in panel['arms'][a]['metrics'][k]['mean'] if x!=None]
            scales.append((math.floor(min(vals)*2)/2,math.ceil(max(vals)*2)/2))
    for r,key in enumerate(GROUPS):
        top=123+520*r
        rect(28,top,1434,501,'white')
        text(46,top+33,GROUPS[key],19,ink,weight=700)
        for j,(k,label) in enumerate(COLS):
            left=196+j*209
            lo,hi=scales[j]
            text(left,top+31,label,17,ink,weight=650)
            for x,p in [(left,lo),(left+121,hi)]:
                text(x,top+52,str(int(p*100))+'%' if j<3 else f'{p:g}',12,sub,'end' if p==hi else 'start')
                line(x,top+58,x,top+479,'#e3ebf1')
        for i,arm in enumerate(s['arms']):
            y=top+79+i*35
            color=[sub,'#006d74','#9d4a1b'][0 if i<4 else 1 if (i-4)%4<2 else 2]
            if i in (4,6,8,10):line(44,y-18,1446,y-18,'#dfe7ee')
            text(47,y+6,LABELS[i],17,color,weight=650 if i in [3,5,7,9,11] else 500)
            for j,(k,label) in enumerate(COLS):
                left=196+j*209
                lo,hi=scales[j]
                def X(z):return left+121*(z-lo)/max(1.e-10,hi-lo)
                q,low,high=s['panels'][key]['arms'][arm]['metrics'][k]['mean']
                if q is None:
                    text(left+185,y+5,'NA',14,sub,'end')
                    continue
                line(X(low),y,X(high),y,color,2.5)
                svg.append(f'<circle cx="{X(q):.2f}" cy="{y}" r="4.7" fill="{color}"/>')
                text(left+186,y+6,f'{q:.1%}' if j<3 else f'{q:.2f}',16,color,'end',550)
    text(40,1709,'B 固定 R1 袋，C 从口袋自提袋。NN 全程无手写外力，A3 仅在后缀引入软排斥。严格通过要求至少一次成功修饰。',16,ink)
    text(40,1741,'软碰撞及能量按各自通过集汇总。受体缺失的 ID 24 不参与 Vina。共同通过槽的配对差值见 PAIRED_CI.csv。',16,sub)
    write('PROGRESSION_M25.svg','\n'.join(svg+['</svg>','']))
if __name__=='__main__':draw(read('SUMMARY.json'))
