"""Short validation, preservation gate, blind localization and timing."""
from safety import R
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def draw(doc,curves,ci,timer,lock):
    ink='#172e47';gray='#526d84';blue='#3469c9';green='#037767';rust='#b44318'
    plt.rcParams.update({'svg.hashsalt':'P4','svg.fonttype':'none','font.family':'DejaVu Sans',
       'font.size':10,'text.color':ink,'axes.labelcolor':gray,'axes.titlecolor':ink,'axes.titleweight':'bold',
       'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,
       'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
    fig,axs=plt.subplots(2,2,figsize=(13.1,8.3))
    fig.subplots_adjust(left=.106,right=.947,bottom=.128,top=.814,hspace=.72,wspace=.38)
    step=lock['selected']['step']
    label='Diagnostic fallback' if lock['diagnostic_only'] else 'Locked EMA'
    fig.text(.048,.933,'P4    /    Short peptide transfer',fontsize=22,fontweight='bold')
    fig.text(.05,.89,f'{label} at {step:,} updates     •     38 short validation complexes     •     21 held-out LNR complexes     •     3 seeds per complex',color=gray,fontsize=11)
    xx=np.array([v['step']/1000 for v in curves])
    for ax in axs[0]:
        ax.axvline(step/1000,alpha=.5,color=green,ls=':')
        ax.grid(axis='y',lw=.75,color='#dce4ef')
        ax.set_xticks(xx,[f'{int(x)}k' if x else '0' for x in xx])
        ax.set_xlim(-.18,6.18)
    ax=axs[0,0]
    ax.set_title('A    Small molecule validation / step 0',loc='left',pad=14)
    for key,c,name in [('pose',blue,'Pose loss'),('trajectory',green,'Mean RMSD')]:
        ax.plot(xx,[r['sm_ratios'][key] for r in curves],color=c,marker='o',lw=2,label=name)
    ax.axhline(1.05,lw=1.5,color=rust,ls='--',label='1.05 limit')
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
    ax=axs[0,1]
    ax.set_title('B    4–6 aa validation · median RMSD (Å)',loc='left',pad=14)
    yy=np.asarray([v['pep']['median'] for v in curves])
    ax.plot(xx,yy,color=ink,lw=1.5)
    for ok,c,name in [(True,green,'Eligible'),(False,rust,'Excluded')]:
        mask=np.asarray([v['step']>0 and v['eligible']==ok for v in curves])
        ax.scatter(xx[mask],yy[mask],color=c,edgecolor='white',s=68,label=name,zorder=4)
    ax.scatter([step/1000],[lock['selected']['pep']['median']],s=172,fc='none',ec=green,lw=1.5,label=label,zorder=5)
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
    ax=axs[1,0]
    ax.set_title('C    LNR 4–6 aa · share of squared world error',loc='left',pad=14)
    arms=['SigmaDock','U1','P3_EMA','P4_EMA']
    s=doc['summary']['LNR_4_6']
    offset=np.zeros(4)
    for key,col,txt in [('translation',blue,'Centroid'),('rotation','#769eb4','Orientation'),('folding',green,'Folding')]:
        width=np.array([s[a][key+'_fraction'] for a in arms])
        ax.barh(range(4),width,left=offset,height=.56,color=col,label=txt)
        offset+=width
    ax.set_yticks(range(4),['SigmaDock','U1','P3','P4'])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.invert_yaxis();ax.set_xlim(0,1)
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
    ax=axs[1,1]
    ax.set_title('D    Training · milliseconds per optimizer update',loc='left',pad=14)
    x=np.arange(6)
    for series,c,shift in [('P3',gray,-.19),('P4',green,.19)]:
        bars=timer[series]['windows_s']
        ax.bar(x+shift,bars,width=.36,color=c,label=series+'    '+str(round(timer[series]['update_ms']))+' ms')
    ax.set_xticks(x,[f'{i+1}k' for i in x])
    ax.grid(axis='y',lw=.75,color='#dce4ef');ax.set_axisbelow(True)
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
    fig.text(.05,.026,'C    Equal weight per slot before normalization.          D    Each window spans 1,000 updates and excludes validation.',color=gray,fontsize=9.4)
    p=R/'CURVES_P4.svg'
    fig.savefig(p,metadata={'Date':None});fig.savefig(R/'.work/preview.png',dpi=106)
    plt.close(fig)
    p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines()).strip()+'\n')
