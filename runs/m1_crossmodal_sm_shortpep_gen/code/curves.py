"""Render directly from final selection rows without smoothing."""
from safety import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
def plot():
    data=[json.loads(v) for v in MONITOR.read_text().splitlines()]
    check(len(data)==7,'curve count')
    chosen=read(LOCK)['winner']['step']/1000
    x=np.asarray([r['step']/1000 for r in data])
    plt.rcParams.update({'svg.hashsalt':'M1','svg.fonttype':'none','font.family':'DejaVu Sans','font.size':9,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#c7d0d8',
                         'axes.labelcolor':'#435262','ytick.color':'#526170','xtick.color':'#526170'})
    fig,axes=plt.subplots(2,2,figsize=(11,6.9))
    fig.subplots_adjust(left=.08,right=.96,bottom=.10,top=.83,wspace=.19,hspace=.46)
    fig.text(.08,.935,'M1    /    Cross-modal validation',fontsize=18,color='#142D43',weight='bold')
    fig.text(.08,.885,'U1 initialization   ·   3k frozen-backbone updates   ·   10k joint updates   ·   38 short peptides',
             color='#465968',fontsize=10)
    for ax,title in zip(axes.flat,['Small-molecule ratios to U1','Peptide median RMSD (Å)','Masked residue cross-entropy','Cα inversion (%)']):
        ax.set_title(title,loc='left',pad=10,weight='bold',fontsize=11,color='#142D43')
        ax.axvspan(0,3,color='#f0f4f8')
        ax.axvline(chosen,color='#19856f',ls=':',lw=1.5)
        ax.grid(axis='y',color='#d5dfe5',linewidth=.5)
        ax.set_xticks(x)
        ax.set_xlim(-.22,13.22)
        ax.tick_params(length=0,pad=6)
    a=axes.flat[0]
    a.axhline(1.05,color='#bf4646',linestyle='--',lw=1.)
    for k,c in zip(['pose','trajectory','heads'],['#163e67','#be6a19','#6b57b5']):
        a.plot(x,[r['ratios'][k] for r in data],color=c,label=k,marker='o',ms=3.7)
    a.legend(loc='best',frameon=False,ncol=3,fontsize=8)
    for j,k in enumerate(['median','inv_ce','flip'],1):
        a=axes.flat[j];y=[r['pep'][k]*(100 if k=='flip' else 1.) for r in data]
        if k=='flip':a.axhline(1.,color='#bf4646',linestyle='--',lw=1)
        a.plot(x,y,marker='o',ms=4,color='#163e67')
        a.scatter([chosen],[y[x.tolist().index(chosen)]],zorder=5,c='#19856f',s=43)
        a.margins(y=.18)
    fig.text(.08,.022,'Total optimizer updates (×1,000)         Green marker  /  selected EMA         Red dashed line  /  eligibility limit',
             color='#465968')
    path=R/'CURVES_M1.svg'
    fig.savefig(path,metadata={'Date':None})
    plt.close(fig)
    write(path,'\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
