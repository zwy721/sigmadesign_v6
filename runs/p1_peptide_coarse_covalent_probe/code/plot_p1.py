"""Comparing component losses on the same fixed-noise probes. Do not smooth sparse measurements."""
from safety import *
def plot(doc):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D
    ink='#193346';gray='#4B6575';red='#B4492D';green='#007A72';blue='#3256A0'
    colors={'B_Cov':blue,'C_NoCov':red,'C_Cov':green}
    mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':gray,
        'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlesize':12,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C5D3DC',
        'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,
        'svg.fonttype':'none','svg.hashsalt':'peptide_p1'})
    fig=plt.figure(figsize=(13.8,8.5),facecolor='white')
    fig.text(.063,.934,'P1   /   Fixed-noise peptide losses',weight='bold',fontsize=21)
    fig.text(.064,.892,'8 training complexes       •       4 fixed pairs       •       1,200 optimizer steps per arm       •       FP32',color=gray)
    fig.legend(handles=[Line2D([0],[0],color=colors[k],label=k,lw=2.6,ls='--' if k=='C_NoCov' else '-') for k in ARMS],
               loc='upper right',bbox_to_anchor=(.977,.956),ncol=3,frameon=False)
    items=[('native','01   Native SE(3) score'),('bondi','02   Bondi overlap'),('bond','03   Cut bond length'),
           ('angle13','04   Cross-cut 1–3 distance'),('omega','05   Amide plane'),('chiral','06   Cα signed volume')]
    for j,(key,title) in enumerate(items):
        a=fig.add_axes([.065+(j%3)*.32,.562-(j//3)*.378,.262,.235])
        a.set_axisbelow(True)
        a.grid(axis='y',lw=.63,color='#DFE7EA')
        a.set_title(title,loc='left',pad=13)
        for arm in ARMS:
            h=doc['arms'][arm]['monitor']
            xs=[r['step'] for r in h];ys=[r[key] for r in h]
            a.plot(xs,ys,color=colors[arm],lw=2.0,ls='--' if arm=='C_NoCov' else '-')
            for x,y,r in zip(xs,ys,h):
                a.scatter(x,y,color=colors[arm],edgecolors='white',linewidth=.55,
                          marker='D' if r['weights']=='EMA' else 'o',s=40 if r['weights']=='EMA' else 27,zorder=4)
        a.set_xticks(range(0,1201,200))
        a.tick_params(axis='both',labelsize=9)
        a.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        a.set_xlim(-40,1240)
        a.margins(y=.12)
        a.set_ylim(bottom=max(0.,a.get_ylim()[0]))
        if j>=3:a.set_xlabel('Optimizer step',fontsize=9,labelpad=7)
    fig.text(.064,.080,'Diamonds mark EMA evaluation at steps 600 and 1,200. Circles use online weights. The dashed arm omits the four covalent losses during training.',color=ink,fontsize=10)
    fig.text(.064,.044,'Unweighted components, averaged over the full microbatch. Only t = 0.12 contributes to geometry terms. The second example uses t = 0.48.',color=gray,fontsize=9.5)
    svg=R/'CURVES_P1.svg'
    fig.savefig(svg,metadata={'Date':None,'Title':'P1 fixed-noise monitor, three matched training arms'})
    fig.savefig(W/'preview.png',dpi=92)
    plt.close(fig)
    svg.write_text('\n'.join(t.rstrip() for t in svg.read_text().splitlines())+'\n')
