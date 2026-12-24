"""Render directly from final selection rows without smoothing."""
from safety import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
def plot():
    data=[json.loads(v) for v in MONITOR.read_text().splitlines()]
    check(len(data)==23,'curve count')
    winner=read(LOCK)['winner']
    plt.rcParams.update({'svg.hashsalt':'M2','svg.fonttype':'none','font.family':'DejaVu Sans',
             'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#c7d0d8'})
    fig,axes=plt.subplots(3,2,figsize=(11,9))
    fig.subplots_adjust(left=.08,right=.96,bottom=.09,top=.83,wspace=.19,hspace=.5)
    fig.text(.08,.94,'M2    /    Cross-modal validation',fontsize=18,color='#142D43',weight='bold')
    fig.text(.08,.90,'4k DDP warm start   ·   14k updates per arm   ·   38 short peptides   ·   32 small-molecule trajectories')
    metrics=[('sm','hits','SM hits below 2 Å',data[0]['sm']['hits']-1),('ratios','trajectory','SM mean RMSD / U1',1.05),
             ('ratios','pose','SM pose loss / U1',1.05),('ratios','heads','SM mean head ratio',1.05),
             ('pep','median','Peptide median RMSD (Å)',None),('pep','inv_ce','Autoregressive rollout CE',None)]
    for ax,(group,key,title,threshold) in zip(axes.flat,metrics):
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xticks(range(0,15,2))
        ax.grid(axis='y',alpha=.25)
        if threshold is not None:ax.axhline(threshold,ls='--',color='#b84b4b',lw=1)
        for arm,c in zip(dict.fromkeys(x['arm'] for x in data[2:]),['#163e67','#be6a19','#6b57b5']):
            sub=[data[1]]+[v for v in data[2:] if v['arm']==arm]
            ax.plot(range(0,15,2),[r[group][key] for r in sub],marker='o',ms=3.6,label=arm,color=c)
        ax.scatter(winner['joint_step']/1000,winner[group][key],zorder=4,c='#008766',s=48)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.07,.89),ncol=3,frameon=False)
    fig.text(.08,.025,'Joint updates (×1,000)        Green dot = selected EMA        Red dashed line = eligibility limit')
    path=R/'CURVES_M2.svg'
    fig.savefig(path,metadata={'Date':None})
    plt.close(fig)
    write(path,'\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
