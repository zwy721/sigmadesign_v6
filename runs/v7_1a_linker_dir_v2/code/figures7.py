"""Standalone SVG plots for the Chinese report."""
from base7 import *
from html import escape
import math
NAVY='#15364b'
GREY='#516979'
BLUE='#2963a3'
TEAL='#007d70'
AMBER='#b24c1e'
class SVG:
    def __init__(self,title,h):
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{h}" viewBox="0 0 1120 {h}" role="img"><title>{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="#f7fafb" rx="12"/><g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
        self.label(30,40,title,23,bold=True)
    def label(self,x,y,s,size=14,color=NAVY,anchor='start',bold=False):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" fill="{color}">{escape(str(s))}</text>')
    def line(self,x,y,u,v,col='#d9e3e7',w=1):
        self.parts.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{col}" stroke-width="{w}"/>')
    def dot(self,x,y,col):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{col}"/>')
    def finish(self):
        return '\n'.join(self.parts+['</g></svg>'])+'\n'

def learning(first,second):
    chart=SVG('方向头验证曲线',390)
    chart.label(30,69,'静态集在两阶段保持不变。第二阶段的第 0 步取第一阶段最佳权重。纵轴各自缩放，NLL 越低越好。',15,GREY)
    for i,(rows,subset,caption,col) in enumerate([(first,'static','专训 · 静态 NLL',BLUE),(second,'static','纠错 · 静态 NLL',TEAL),(second,'proxy','纠错 · 真实轨迹 NLL',AMBER)]):
        left=94+361*i
        right=left+264
        seq=[(x['step'],x[subset]['direction_NLL']) for x in rows]
        top=max(y for x,y in seq)
        bottom=min(y for x,y in seq)
        pad=max((top-bottom)*.15,.0001)
        top+=pad
        bottom-=pad
        scale=lambda y:310-(y-bottom)/(top-bottom)*176
        chart.label(left,109,caption,17,col,bold=True)
        for j in range(5):
            value=bottom+(top-bottom)*j/4
            y=scale(value)
            chart.label(left-9,y+5,f'{value:.4f}',13,GREY,'end')
            chart.line(left,y,right,y)
        points=[]
        for j,(step,value) in enumerate(seq):
            x=left+264*j/(len(seq)-1)
            y=scale(value)
            if points:chart.line(*points[-1],x,y,col,2.7)
            chart.dot(x,y,col)
            if j in (0,len(seq)//2,len(seq)-1):chart.label(x,335,step,13,GREY,'middle')
            points.append((x,y))
        chart.label(left+132,363,'优化步数',14,GREY,'middle')
    return chart.finish()

def compare(ci):
    chart=SVG('相对 Base_A3 的配对变化',416)
    chart.label(30,70,'点为组间差，横线为按 30 个口袋整组重采样的 95% 区间。通过率和失败率以 90 槽为分母，Min 仅用双方通过且可评分的槽。',14,GREY)
    for i,name in enumerate(['Stage 1','Final']):chart.label(28,192+104*i,name,16,[BLUE,TEAL][i],bold=True)
    for j,(k,title,unit,mul) in enumerate([('success','完整通过率','百分点 ↑',100),('fail_bad_direction','方向失败率','百分点 ↓',100),
            ('fail_n_targets_bad','目标键长失败率','百分点 ↓',100),('full_Min','Vina Min','kcal/mol ↓',1)]):
        left=140+j*246
        right=left+190
        mid=(left+right)/2
        chart.label(mid,108,title,16,anchor='middle',bold=True)
        chart.label(mid,131,unit,13,GREY,'middle')
        rows=[next(x for x in ci if x['metric']==k and x['arm']==a and x['reference']==ARMS[0]) for a in ARMS[1:]]
        lim=max([.01]+[abs(x[s])*mul for x in rows for s in ['matched_low','matched_high','matched_difference'] if x[s] is not None])*1.05
        xx=lambda t:mid+t*mul*95/lim
        chart.line(mid,145,mid,334,'#78919e',1.5)
        chart.line(left,334,right,334)
        for i,v in enumerate([-lim,0,lim]):chart.label(left+95*i,356,f'{v:.2f}',13,GREY,'middle')
        for i,r in enumerate(rows):
            col=[BLUE,TEAL][i]
            y=188+104*i
            if r['matched_difference'] is None:
                chart.label(mid,y,'无配对值',13,GREY,'middle')
                continue
            l,h,v=[xx(r[s]) for s in ['matched_low','matched_high','matched_difference']]
            chart.line(l,y,h,y,col,3)
            for a in (l,h):chart.line(a,y-6,a,y+6,col,2)
            chart.dot(v,y,col)
            chart.label(mid,y-18,f"{r['matched_difference']*mul:+.3f}",14,col,'middle',True)
    chart.label(30,391,'差值为新模型减基线。竖线对应零差，箭头表示改善方向。两个失败标签允许重叠。',14,GREY)
    return chart.finish()
