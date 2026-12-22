"""Validation and held-out contrasts are deliberately separated."""
from safety import R
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from p3core import PEP,LN,CP,SM

def draw(curves,stats,ci,lock):
    ink='#152f46';mute='#556c81';teal='#017e73';blue='#2962ad';amber='#b04b20'
    labels=[('PepBench',PEP),('LNR',LN),('CPSea',CP),('Small molecule',SM)]
    plt.rcParams.update({'svg.hashsalt':'P3','svg.fonttype':'none','font.family':'DejaVu Sans',
       'font.size':9.5,'text.color':ink,'axes.labelcolor':mute,'axes.titlecolor':ink,'axes.titleweight':'bold',
       'xtick.color':mute,'ytick.color':mute,'axes.spines.top':False,'axes.spines.right':False,
       'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
    fig,axs=plt.subplots(2,2,figsize=(12.6,8.45))
    fig.subplots_adjust(left=.13,right=.96,bottom=.12,top=.82,hspace=.66,wspace=.39)
    fig.text(.048,.936,'P3    /    Cross-modal pose transfer',fontsize=21,fontweight='bold')
    step=lock['selected']['step']
    label='Diagnostic fallback' if lock['diagnostic_only'] else 'Selected EMA'
    fig.text(.05,.895,f'{label} at step {step:,}     •     4 peptide + 4 small-molecule examples per update     •     17 reverse steps, no A3',color=mute,fontsize=10.8)
    xx=np.array([r['step']/1000 for r in curves])
    for ax in axs[0]:
        ax.grid(axis='y',color='#e0e8ee',lw=.9)
        ax.axvline(step/1000,color=teal,alpha=.5,ls=':')
        ax.set_xticks(xx,[f'{int(x)}k' if x else '0' for x in xx])
        ax.set_xlim(-.13,6.13)
    left,right=axs[0]
    left.set_title('A   Small-molecule validation / step 0',loc='left',pad=14)
    for k,c,t in [('pose',blue,'Pose loss'),('trajectory',teal,'Mean RMSD')]:
        left.plot(xx,[r['sm_ratios'][k] for r in curves],marker='o',color=c,lw=2,label=t)
    left.axhline(1.05,color=amber,ls='--',lw=1.25,label='1.05 limit')
    left.axhline(1,color=ink,alpha=.35,lw=.9)
    left.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
    right.set_title('B   Peptide validation · median RMSD (Å)',loc='left',pad=14)
    yy=np.array([r['pep']['median'] for r in curves])
    right.plot(xx,yy,color=ink,lw=1.8)
    for name,col,qual in [('Eligible',teal,True),('Ineligible',amber,False)]:
        mask=np.array([r['eligible']==qual and r['step']>0 for r in curves])
        right.scatter(xx[mask],yy[mask],color=col,s=53,edgecolors='white',label=name,zorder=5)
    right.scatter([0],[yy[0]],s=44,facecolors='white',edgecolors=ink,lw=1.5,zorder=6)
    right.scatter([step/1000],[lock['selected']['pep']['median']],s=164,facecolors='none',edgecolors=teal,lw=1.5,zorder=6,label=label)
    right.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
    for ax,metric,title,factor in [(axs[1,0],'median','C   Paired Δ median RMSD (Å)',1),
                                  (axs[1,1],'hit2','D   Paired Δ hit rate < 2 Å (pp)',100)]:
        ax.set_title(title,loc='left',pad=14)
        ax.axvline(0,color=ink,alpha=.6,lw=1,ls='--')
        for j,(txt,g) in enumerate(labels):
            ax.axhspan(j-.44,j+.44,color='#f3f7fa',zorder=-1)
            for ofs,ref,col in [(-.135,'U1',teal),(.135,'SigmaDock',blue)]:
                r,=[v for v in ci if v['metric']==metric and v['panel']==g and v['reference']==ref]
                l,h,m=[factor*r[k] for k in ['low','high','estimate']]
                ax.plot([l,h],[j+ofs]*2,lw=2,color=col,solid_capstyle='round')
                ax.scatter([m],[j+ofs],s=47,c=col,zorder=4,edgecolors='white',lw=1)
        ax.set_yticks(range(4),[f"{t}  ({stats[g]['U1']['n']})" for t,g in labels],fontsize=9)
        ax.set_ylim(3.6,-.6)
        ax.margins(x=.075)
        ax.grid(axis='x',color='#e0e8ee',lw=.75)
        ax.set_xlabel('Lower favors P3' if metric=='median' else 'Higher favors P3',labelpad=9)
    fig.text(.056,.039,'●  P3 − U1',color=teal,fontweight='bold')
    fig.text(.16,.039,'●  P3 − SigmaDock',color=blue,fontweight='bold')
    fig.text(.34,.039,'95% cluster bootstrap intervals    /    2,000 draws    /    3 seeds per complex    /    primary CPSea cohort',color=mute)
    fig.savefig(R/'CURVES_P3.svg',metadata={'Date':None})
    fig.savefig(R/'.work/preview.png',dpi=112)
    plt.close(fig)
    svg=R/'CURVES_P3.svg'
    svg.write_text('\n'.join(x.rstrip() for x in svg.read_text().splitlines()).strip()+'\n')
