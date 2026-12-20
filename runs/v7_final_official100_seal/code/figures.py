"""Self-contained vector figures, using the unrounded estimates."""
from paired import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
INK='#112f45';SLATE='#506679';BG='#f1f5f7';TEAL='#037769';GRID='#dce5eb'
COL=[INK,'#5374c9','#cb6e24',TEAL]
NAMES=['v6-5','v6-6b','v7-2b','v7-final']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':SLATE,'svg.fonttype':'path','svg.hashsalt':'official-v7-seal','text.color':INK})
def box(f,x,y,w,h,color='white'):
    f.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.016',fc=color,ec='none',transform=f.transFigure,zorder=-2))
def base(title,sub,no):
    f=plt.figure(figsize=(16.5,10.4),facecolor=BG)
    f.text(.036,.948,'SIGMADESIGN   /   OFFICIAL CROSSDOCKED 100',fontsize=13,color=TEAL,weight='bold')
    f.text(.962,.948,'SINGLE PASS     •     FIG. '+no,ha='right',fontsize=11,color=SLATE,weight='bold')
    f.text(.035,.891,title,fontsize=26,weight='bold')
    f.text(.036,.852,sub,fontsize=13,color=SLATE)
    return f
def export(f,n):
    f.savefig(R/(n+'.svg'),metadata={'Date':None})
    f.savefig(BIG/(n+'.png'),dpi=85)
    plt.close(f)
def progression(summary):
    f=base('From the original proposal to the final decoration','100 pockets   ×   10 fixed seeds     /     Physical and docking outcomes are shown on separate scales.','01')
    for i,txt in enumerate(['R1 baseline','A3 refinement','Active editor','DecoV2 + D2']):
        x=.036+i*.239
        box(f,x,.765,.21,.052,COL[i])
        f.text(x+.013,.784,NAMES[i],weight='bold',color='white',fontsize=13)
        f.text(x+.198,.784,txt,color='white',fontsize=11,ha='right')
        if i<3:f.text(x+.2245,.784,'→',ha='center',fontsize=14,color=SLATE)
    metrics=[('success','Full pass','all slots'),('strict','Strict pass','pass with additions'),('clash75','Protein clash','0.75 × Bondi'),('score','Vina Score','input pose'),('min','Vina Min','200 steps'),('dock','Vina Dock','exhaustiveness 8')]
    d=summary['all']['arms']
    for j,(k,title,tag) in enumerate(metrics):
        x=.025+(j%3)*.322;y=.409-(j//3)*.338
        box(f,x,y,.306,.312)
        f.text(x+.016,y+.267,title,weight='bold',fontsize=16)
        f.text(x+.289,y+.268,tag,ha='right',color=SLATE,fontsize=10)
        factor=100 if j<3 else 1
        v=np.array([d[a]['metrics'][k]['mean'] for a in FOUR])*factor
        ax=f.add_axes([x+.021,y+.066,.264,.164],facecolor='none')
        ax.set_xticks(list(range(4)),NAMES);ax.set_yticks([]);ax.tick_params(length=0,labelsize=11,pad=8)
        span=max(v[:,2])-min(v[:,1])
        ax.set_xlim(-.45,3.45);ax.set_ylim(min(v[:,1])-.06*span,max(v[:,2])+.27*span)
        ax.plot(range(4),v[:,0],lw=2.4,color='#97abbb',zorder=1)
        for i,(m,l,h) in enumerate(v):
            ax.vlines(i,l,h,color=COL[i],lw=2)
            ax.hlines([l,h],i-.07,i+.07,color=COL[i],lw=1.6)
            ax.scatter(i,m,color=COL[i],edgecolors='white',s=100,zorder=3)
            ax.text(i,h+.07*span,f'{m:.2f}%' if j<3 else f'{m:.3f}',ha='center',va='bottom',color=COL[i],size=12,weight='bold')
        improve=(v[-1,0]-v[0,0])*(1 if j<2 else -1)
        delta=v[-1,0]-v[0,0]
        msg=(f'{delta:+.2f} pp' if j<3 else f'{delta:+.3f} kcal/mol')
        f.text(x+.016,y+.013,'Final − original',fontsize=10,color=SLATE)
        f.text(x+.29,y+.013,msg,fontsize=11,color=TEAL if improve>0 else INK,ha='right',weight='bold')
    f.text(.036,.026,'Whiskers show 95% pocket bootstrap intervals. Clash uses passing molecules. Energies use scorable passes only. Lower clash and lower energies are favorable.',color=SLATE,fontsize=11)
    export(f,'PROGRESSION')
def paired_fig(cirows):
    f=base('What changes when the final pipeline is used?','Difference = v7-final minus each reference.   Dots show paired estimates.   Whiskers show 95% intervals from 2,000 resamples of whole pocket IDs.','02')
    panels=['all','missing23','strict']
    for i,label in enumerate(['All 100','Missing 23','Double-unseen 37']):
        x=.045+.15*i
        f.add_artist(Line2D([x,x+.02],[.798,.798],lw=2.6,color=[TEAL,COL[2],COL[1]][i],transform=f.transFigure))
        f.text(x+.027,.793,label,fontsize=12,weight='bold')
    f.text(.962,.793,'pp = percentage points     /     Numbers at right show All 100',ha='right',fontsize=11,color=SLATE)
    metrics=[('strict','Strict pass','pp ↑'),('clash75','Protein clash','pp ↓'),('QED','QED','index ↑'),('score','Vina Score','kcal/mol ↓'),('min','Vina Min','kcal/mol ↓'),('dock','Vina Dock','kcal/mol ↓')]
    labs=['v7-2b','ArmA + D2','v6-6b','v6-5']
    for j,(k,title,unit) in enumerate(metrics):
        x=.025+(j%3)*.322;y=.428-(j//3)*.353
        box(f,x,y,.306,.333)
        f.text(x+.016,y+.29,title,fontsize=16,weight='bold')
        f.text(x+.29,y+.291,unit,fontsize=11,color=SLATE,ha='right')
        ax=f.add_axes([x+.086,y+.045,.159,.225],facecolor='none')
        ax.set_ylim(-.56,3.56)
        ax.axvline(0,ls='--',color='#8596a8',lw=1.4)
        ax.set_yticks([]);ax.tick_params(length=0,labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='x',color=GRID,lw=.8)
        for l in [.5,1.5,2.5]:ax.axhline(l,color=BG,lw=1)
        for l,(comp,a,b) in enumerate(PAIRS[:4]):
            for ix,p in enumerate(panels):
                r=cirows[p,comp,'endpoints' if k=='strict' else 'own_pass',k,'mean']
                d,lo,hi=[float(r[t])*(100 if j<2 else 1) for t in ('delta','delta_lo','delta_hi')]
                loc=3-l+.184*(1-ix)
                col=[TEAL,COL[2],COL[1]][ix]
                ax.plot([lo,hi],[loc,loc],lw=2.3 if not ix else 1.7,color=col)
                ax.scatter(d,loc,s=41 if not ix else 21,c=col,zorder=4,edgecolors='white',linewidths=.55)
                if not ix:
                    yy=y+.045+.225*(3-l+.56)/4.12
                    f.text(x+.011,yy,labs[l],va='center',fontsize=10,color=SLATE)
                    f.text(x+.297,yy,f'{d:+.2f}' if j<2 else f'{d:+.3f}',fontsize=11,ha='right',va='center',weight='bold',color=TEAL)
        ax.margins(x=.08)
    f.text(.036,.021,'ArmA + D2 uses the same edited cores and the same gate. Strict rates use all slots. Other rows use each method’s own pass set, excluding unavailable values.',color=SLATE,fontsize=11)
    export(f,'PAIRED')
def plots():
    sealed()
    summary=read('SUMMARY.json')['panels']
    with (R/'PAIRED_CI.csv').open() as stream:
        cis={(v['panel'],v['contrast'],v['scope'],v['metric'],v['estimate']):v for v in csv.DictReader(stream)}
    progression(summary);paired_fig(cis)
if __name__=='__main__':protect('4',plots)
