"""Reproducible vector chart of the one training trajectory and paired endpoints."""
from safety import R,W
import numpy as np
def plot(o):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    ink='#193449'; muted='#4E6475'; teal='#007C76'; orange='#C04F26'; blue='#355FA9'
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,
          'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlesize':12,'axes.spines.top':False,
          'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#D2DBDF',
          'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0,
          'svg.fonttype':'none','svg.hashsalt':'p0'})
    fig=plt.figure(figsize=(12.8,8.0),facecolor='white')
    fig.text(.062,.939,'P0   /   Peptide rigid-body probe',fontsize=21,weight='bold')
    fig.text(.063,.902,'8 training complexes     •     3 linear, 3 with modified residues, 2 macrocycles     •     One seed per pose     •     No external force',color=muted)
    def panel(box,title):
        ax=fig.add_axes(box)
        ax.set_title(title,loc='left',pad=14)
        ax.grid(axis='y',lw=.65,color='#E3EBEF')
        ax.set_axisbelow(True)
        return ax
    a=panel([.065,.575,.89,.234],'01   Training loss   /   native score matching + low-noise overlap')
    data=np.array(o['training'])
    steps=data[:,0]
    train=data[:,3]
    a.plot(steps,train,lw=.75,color='#B4C6D0',label='Microbatch of 2')
    a.plot(steps[24:],np.convolve(train,np.ones(25)/25,'valid'),lw=2.2,color=teal,label='Trailing 25-step mean')
    a.set_xticks(np.arange(0,601,100));a.set_xlabel('Optimizer step')
    a.set_xlim(0,600)
    if min(train)>0 and max(train)/min(train)>25:
        a.set_yscale('log')
        a.set_ylabel('Log scale')
    else:a.set_ylim(bottom=0)
    a.legend(ncol=2,frameon=False,loc='lower right',bbox_to_anchor=(1.01,1.03))
    b=panel([.065,.138,.38,.268],'02   Fixed-noise loss   /   same 8 complexes')
    h=o['monitor']
    x=[v['step'] for v in h];y=[v['objective'] for v in h]
    b.plot(x,y,'-o',lw=2.2,color=blue,ms=4.5)
    b.scatter(x[-1],y[-1],s=58,color=teal,zorder=5,edgecolors='white')
    b.set_xticks(x)
    b.set_xlabel('Optimizer step')
    b.set_ylim(0,max(y)*1.17)
    for j in [0,-1]:
        b.annotate(f'{y[j]:.2f}',(x[j],y[j]),xytext=(0,9),textcoords='offset points',ha='center',weight='bold',color=ink)
    c=panel([.536,.138,.419,.268],'03   Unaligned heavy-atom RMSD (Å)')
    v=o['paired']
    i=np.arange(len(v))
    pre=np.array([row['before']['rmsd_A'] for row in v])
    post=np.array([row['after']['rmsd_A'] for row in v])
    c.vlines(i,pre,post,color='#A8BAC6',lw=2)
    c.scatter(i,pre,s=44,color=orange,label='U1 step 0',zorder=4)
    c.scatter(i,post,s=54,color=teal,marker='D',label='EMA step 600',zorder=4,edgecolors='white')
    c.set_xticks(i,[row['id'].split('pdb')[-1] for row in v],fontsize=9)
    c.set_ylim(0,max(*pre,*post)*1.27)
    c.yaxis.set_major_locator(MaxNLocator(6))
    c.set_xlabel('Training complex')
    c.legend(ncol=2,frameon=False,loc='upper right')
    fig.text(.065,.04,'Fixed-noise loss uses t = 0.12 and 0.48. The last point uses EMA weights. Paired RMSDs use the 17-step cubic grid. These are in-sample results.',color=muted,fontsize=9.4)
    fig.savefig(R/'CURVES_OVERFIT.svg',metadata={'Date':None,'Title':'P0 peptide feasibility probe'})
    fig.savefig(W/'curves_preview.png',dpi=96)
    plt.close(fig)
