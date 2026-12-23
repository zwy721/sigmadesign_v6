"""Lightweight view of the selection curves and paired held-out comparisons."""
from safety import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def draw(stats,ci,dec):
    colors=['#2864B2','#00857B','#D16433']
    ink='#172C45';muted='#53647A';base='#F4F7FB'
    plt.rcParams.update({'svg.hashsalt':'P5','svg.fonttype':'none','font.family':'DejaVu Sans',
       'font.size':10,'text.color':ink,'axes.labelcolor':muted,'axes.titlecolor':ink,'axes.titleweight':'bold',
       'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,
       'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(left=.105,right=.965,bottom=.13,top=.824,hspace=.68,wspace=.31)
    fig.text(.04,.944,'P5     /     Peptide-only transfer',fontsize=22,weight='bold')
    names=['A    Native','B    + sequence','C    + protein context']
    for i,(color,n) in enumerate(zip(colors,names)):
        fig.text(.044+.213*i,.89,n,color=color,weight='bold',fontsize=11)
    fig.text(.965,.89,'Selected on 24 validation complexes',ha='right',color=muted)
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E4EAF2')
    a,b,c,d=axs.flat
    for ax,key,title in [(a,'median','01     Validation median RMSD  /  Å'),(b,'hit2','02     Validation hits below 2 Å')]:
        ax.set_title(title,loc='left',pad=15)
        for color,arm in zip(colors,ARMS):
            rows=read(work(arm)/'curves.json')
            ax.plot(np.arange(9)*2,[r[key] for r in rows],marker='o',ms=3.5,lw=2,color=color)
            best=dec['arms'][arm]['selected']
            ax.scatter([best['step']/1000],[best[key]],facecolor='white',edgecolor=color,lw=2,s=72,zorder=5)
        ax.set_xticks(np.arange(9)*2)
        ax.set_xlabel('Updates (thousands)',labelpad=6)
        ax.set_xlim(-.5,16.5)
        if key=='hit2':
            ax.set_ylim(0,max(.12,ax.get_ylim()[1]+.035))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    c.set_title('03     LNR median RMSD by length  /  Å',loc='left',pad=15)
    tags=['LNR_4_6','LNR_7_9','LNR_10_12','LNR_test']
    for i,(color,arm) in enumerate(zip(colors,ARMS)):
        x=np.arange(4)+(i-1)*.25
        vals=[stats[tag][arm]['median'] for tag in tags]
        bars=c.bar(x,vals,width=.225,color=color)
        c.bar_label(bars,fmt='%.2f',padding=3,size=8)
    c.set_xticks(np.arange(4),['4–6 aa','7–9 aa','10–12 aa','All LNR'])
    c.set_ylim(0,c.get_ylim()[1]*1.12)
    d.set_title('04     Change in LNR median RMSD  /  Å',loc='left',pad=15)
    d.axvline(0,lw=1,color=muted,ls='--')
    for i,(u,v) in enumerate([(ARMS[1],ARMS[0]),(ARMS[2],ARMS[1])]):
        for j,tag in enumerate(tags):
            row=next(x for x in ci if x['model']==u and x['reference']==v and x['panel']==tag and x['metric']=='median')
            y=3-j+.11-.22*i
            d.plot([row['low'],row['high']],[y,y],lw=2,color=colors[i+1])
            d.scatter([row['delta']],[y],color=colors[i+1],s=25)
    d.set_ylim(-.42,3.42);d.margins(x=.1)
    d.set_yticks([3,2,1,0],['4–6 aa','7–9 aa','10–12 aa','All LNR'])
    d.set_xlabel('B − A  (teal)      /      C − B  (orange)     ·     95% paired CI',labelpad=6)
    fig.text(.043,.036,'Open circles mark selected EMA checkpoints.   LNR uses 48 complexes × 3 seeds.   Intervals resample whole complexes 2,000 times.',color=muted)
    fig.savefig(R/'CURVES_P5.svg',metadata={'Date':None},facecolor='white')
    svg=R/'CURVES_P5.svg'
    svg.write_text('\n'.join(v.rstrip() for v in svg.read_text().splitlines()).rstrip()+'\n')
    fig.savefig(W/'preview.png',dpi=103)
    plt.close(fig)
