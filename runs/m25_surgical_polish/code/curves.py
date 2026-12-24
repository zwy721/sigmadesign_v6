"""No smoothing. Positions reflect every scheduled editor validation."""
from safety import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
def plot(curves,dec,b):
    plt.rcParams.update({'svg.hashsalt':'M25','svg.fonttype':'none','font.family':'DejaVu Sans',
      'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#c7d0d8'})
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    fig.subplots_adjust(left=.08,right=.96,bottom=.105,top=.78,wspace=.21,hspace=.49)
    fig.text(.08,.923,'M2.5   /   Frozen backbone validation',fontsize=19,color='#142d43',weight='bold')
    fig.text(.08,.871,f"Selected EMA at step {dec['step']:,}    ·    Calibrated T = {dec['winner']['pep']['T']:.3f}    ·    Bag = {b['chosen']['tag']}")
    steps=[r['step'] for r in curves]
    for ax,k,title in zip(axes.flat,['nll','greedy','sampled','auroc'],['Rollout NLL (nats / residue)','Greedy AAR','Sampled AAR','Mutation AUROC']):
        ax.grid(axis='y',alpha=.2)
        ax.axvline(dec['step'],color='#64748b',ls='--',lw=1)
        ax.set_title(title,loc='left',weight='bold')
        for key,label,c in [('pepbench','PepBench · 8','#1d5485'),('ProtFrag','ProtFrag · 30','#be621c')]:
            ax.plot(steps,[v[key][k] for v in curves],lw=1.7,color=c,marker='o',ms=4,label=label)
        if k=='nll':ax.plot(steps,[v['balanced'] for v in curves],color='#00876a',marker='s',ms=4,label='Equal-domain NLL')
        if 'AAR' in title:ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_xticks([500,1000,2000,3000,4000,5000,6000])
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.94),ncol=3,frameon=False)
    fig.text(.08,.035,'Editor updates     /     Dashed line marks the selected EMA.     All curves before calibration, N-to-C.')
    path=R/'CURVES_M25.svg'
    fig.savefig(path,metadata={'Date':None})
    plt.close(fig)
    write(path,'\n'.join(v.rstrip() for v in path.read_text().splitlines())+'\n')
