"""Raw measurements only. Do not interpolate missing P1 seed panels."""
from stats_p2 import ALL,ARMS,BASE,R,W

def plot(doc):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    ink='#162E45';grey='#4E6576';light='#D9E3EB'
    colors=dict(zip(ALL,('#7985A0','#B3749E','#305CAE','#008276','#CF552B')))
    mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,
        'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlesize':12,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':light,'xtick.color':grey,
        'ytick.color':grey,'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'none','svg.hashsalt':'p2'})
    fig=plt.figure(figsize=(14,11.5),facecolor='white')
    fig.text(.055,.949,'P2    /    Peptide replay and fixed-noise losses',fontsize=21,weight='bold')
    fig.text(.056,.916,'8 training complexes     •     3 replay seeds     •     17 reverse steps     •     No external forces',fontsize=11,color=grey)
    def style(k):
        return dict(color=colors[k],lw=1.5 if k in BASE else 2.3,ls='--' if k in BASE else '-',zorder=5 if k=='Bplus_Inter' else 3)
    fig.legend(handles=[Line2D([0],[0],label=k,**style(k)) for k in ALL],ncol=5,frameon=False,
               loc='upper left',bbox_to_anchor=(.048,.902),fontsize=11,columnspacing=2.7)
    fig.text(.056,.835,'Full trajectory replay',weight='bold',fontsize=14)
    fig.text(.056,.569,'Fixed-noise probe',weight='bold',fontsize=14)
    fig.text(.25,.57,'Circles use online weights. Diamonds use EMA weights at 600 and 1,200 steps.',color=grey)
    specs=[('median_of_medians_A','Median across 8 complexes (Å)'),('flips','Cα inversions out of 234'),
           ('ring_max_A','CP02 worst cut error (Å)'),('native','Native SE(3) score'),('bondi','Bondi overlap'),('bond','Cut bond length'),
           ('angle13','Cross-cut 1–3 distance'),('omega','Amide plane'),('chiral','Cα signed volume')]
    for i,(key,title) in enumerate(specs):
        ax=fig.add_axes([.06+.323*(i%3),[.645,.358,.119][i//3],.265,[.13,.147,.147][i//3]])
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=light,lw=.7)
        ax.set_title(title,loc='left',pad=11)
        ax.tick_params(labelsize=9)
        for arm in ALL:
            v=doc['arms'][arm]
            if i<3:
                ts=[1200] if arm in BASE else [0,600,1200]
                vals=[v['steps'][str(t)]['per_complex']['CP02'][key] if i==2 else v['steps'][str(t)]['overall'][key] for t in ts]
            else:
                ts=[r['step'] for r in v['monitor']]
                vals=[r[key] for r in v['monitor']]
            ax.plot(ts,vals,**style(arm))
            for step,value in zip(ts,vals):
                marker='s' if i<3 and arm in BASE else 'D' if step in (600,1200) else 'o'
                ax.scatter(step,value,s=46 if marker!='o' else 28,marker=marker,edgecolors='white',
                           lw=.6,color=colors[arm],zorder=9 if arm not in BASE else 7)
        if i==0 or i==2:ax.axhline(2 if i==0 else .20,color=grey,ls=':',lw=1.2,label='Threshold')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=i==1))
        ax.set_xticks(range(0,1201,600 if i<3 else 200))
        ax.set_xlim(-44,1244)
        ax.margins(y=.17)
        ax.set_ylim(bottom=max(-1.5 if i==1 else 0,ax.get_ylim()[0]))
        if i>=6:ax.set_xlabel('Optimizer step',labelpad=6)
    fig.text(.056,.045,'Top row shows the median of three-seed medians, the inversion count and the maximum over all CP02 ring cuts and seeds.',fontsize=10)
    fig.text(.056,.022,'P1 squares show the only complete three-seed endpoint. Dotted lines mark 2.0 Å and 0.20 Å. Lower panels show unweighted components.',color=grey)
    svg=R/'CURVES_P2.svg'
    fig.savefig(svg,metadata={'Date':None,'Title':'P2 | Peptide trajectory replay and training'})
    fig.savefig(W/'preview.png',dpi=92)
    plt.close(fig)
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
