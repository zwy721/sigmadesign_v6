"""Evidence exports, generated from locked scores and decisions only."""
from safety import R, TMP, CACHE71, check, read, write, sha, fixed
from statistics_u1 import U, C, V7, rows, molecule
import os,json,math
import numpy as np
from rdkit import Chem
from pathlib import Path

def extract_logs():
    history=[]
    for line in (R/'logs/train.log').read_text().splitlines():
        if not line.startswith('{"stage"'):continue
        try:v=json.loads(line)
        except ValueError:continue
        if 'losses' in v or v['stage'] in ('ROLLBACK','RETRY','TRAINED','VALIDATE','ENGINEERING_REVIEW'):
            history.append(v)
    check(any(v['stage']=='TRAINED' for v in history),'missing training log')
    write('TRAIN_CURVES.jsonl',''.join(json.dumps(x,allow_nan=False)+'\n' for x in history))
    return [v for v in history if 'losses' in v]

def plot(samples,val,best,dest):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.right':False,
        'axes.spines.top':False,'axes.labelcolor':'#415669','axes.edgecolor':'#bac7ce','text.color':'#142e41',
        'xtick.color':'#506677','ytick.color':'#506677','svg.fonttype':'none','svg.hashsalt':'U1'})
    fig,ax=plt.subplots(2,2,figsize=(14,9.35))
    fig.subplots_adjust(left=.075,right=.969,top=.797,bottom=.155,hspace=.70,wspace=.215)
    fig.text(.074,.929,'U1   /   Small-molecule joint fine-tuning',fontsize=21,fontweight='bold')
    fig.text(.075,.88,'4,000 frozen steps   +   12,000 joint steps     •     FP32     •     effective batch 16     •     EMA 0.999',
             fontsize=11,color='#486273')
    palette=dict(pose='#152c57',trajectory='#bc4c38',linker='#157bc2',editor='#b16a1a',deco='#16856b',bag='#8947a5')
    vx=[x['step']/1000 for x in val]
    sx=[x['step']/1000 for x in samples]
    for axis,title in zip(ax.flat,['Training loss by task','Validation loss relative to step 0',
                                  'Docking retention on validation','Optimizer learning rates']):
        axis.set_title(title,pad=15,loc='left',weight='bold',fontsize=13)
        axis.axvspan(0,4,color='#edf3f7',zorder=-6)
        axis.axvline(4,color='#8d9ead',linestyle='--',linewidth=.95)
        axis.axvline(best/1000,color='#243942',linestyle=':',linewidth=1.35)
        axis.grid(axis='y',color='#dce3e7',zorder=-5)
        axis.set_xlim(0,16.15)
        axis.set_xticks(range(0,17,2))
        axis.set_xlabel('Optimizer step (thousands)')
    for k in ('pose','linker','editor','deco','bag'):
        y=[x['losses'].get(k,np.nan) for x in samples]
        a=ax[0,0]
        a.plot(sx,y,color=palette[k],lw=.6,alpha=.18)
        sm=[np.mean([v for v in y[max(0,i-9):i+1] if math.isfinite(v)]) if math.isfinite(y[i]) else np.nan
            for i in range(len(y))]
        a.plot(sx,sm,color=palette[k],lw=1.5,label=k.title())
        if k!='pose':
            ax[0,1].plot(vx,[x[k]/val[0][k] for x in val],'-o',ms=4.8,color=palette[k],label=k.title())
    ax[0,0].set_yscale('log')
    ax[0,0].set_ylabel('Loss, log scale')
    ax[0,1].set_ylabel('Loss ratio')
    a=ax[1,0]
    for k,label in [('pose','1-step score'),('trajectory','17-step RMSD')]:
        a.plot(vx,[x['ratios'][k] for x in val],'-o',ms=5,color=palette[k],label=label)
    a.axhline(1.05,ls='--',color='#697884',lw=1.3,label='Selection limit')
    a.axhline(1.15,ls='-.',color='#ac5b44',lw=1.25,label='Rollback watch')
    a.set_ylabel('Ratio to step 0')
    a=ax[1,1]
    for i,k in enumerate(('Backbone','Heads')):
        a.plot(sx,[x['lr'][i]*1e6 for x in samples],color=['#1953a0','#16856b'][i],label=k,lw=2)
    a.set_ylabel('Learning rate  ×  10⁶')
    for axis in ax.flat:
        axis.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=5,frameon=False,fontsize=8.7,handlelength=1.45,columnspacing=1.12)
    fig.text(.075,.017,f'Frozen warm-up shaded     •     Selected EMA step (dotted) {best:,}     •     Training averaged over 10 records     •     Fixed val_select',
             color='#496779',fontsize=9.3)
    fig.savefig(dest,format='svg',metadata={'Date':None})
    plt.close(fig)

def cases(groups):
    # Deterministic, success-stratified illustrations. No Vina-based cherry picking.
    chosen=[]
    used=set()
    for target in (C,U,'A_U1'):
        def priority(i):
            return (-int(groups[target][i].get('strict',0)),-int(groups[target][i].get('success',0)),
                    -sum(int(groups[x][i].get('success',0)) for x in (C,U,V7)),i)
        for i in sorted(groups[target],key=priority):
            anchor=groups[target][i]
            h=anchor['pocket']
            if h in used:continue
            used.add(h)
            folder=R/'cases'/f'slot_{i:03}'
            folder.mkdir(exist_ok=True,parents=True)
            info=dict(slot=i,seed=anchor['seed'],pocket=h,coordinates='world, angstrom',selection=target,files=[])
            for tag in ('A_SigmaDock','A_U1','B_U1_NN_D2',U,C,V7):
                x=groups[tag][i]
                if not x.get('file') or not x.get('success',True):continue
                m=molecule(x['file'],CACHE71 if tag==V7 else TMP)
                m.SetProp('_Name',tag)
                for key in ('pocket','seed','slot','RMSD','Score','Min','Dock','E85','E90','soft75','strict'):
                    if x.get(key)!=None:m.SetProp(key,str(x[key]))
                p=folder/(tag+'.sdf')
                with Chem.SDWriter(str(p)) as out:out.write(m)
                reread=Chem.MolFromMolFile(str(p),removeHs=False,sanitize=False)
                err=float(np.abs(m.GetConformer().GetPositions()-reread.GetConformer().GetPositions()).max())
                check(err<1.e-4,'SDF coordinates')
                info['files'].append(dict(file=str(p.relative_to(R)),sha256=sha(p),max_error_A=err))
            write(folder/'index.json',info)
            chosen.append(info)
            break
    check(len(chosen)==3,'cases')
    write('cases/index.json',chosen)
    return chosen

def collect():
    # Keep compact resumable trace metadata in git. Keep all learned tensors local.
    events=[]
    for p in sorted((TMP/'evaluation').glob('[BC]/*/*/*.json')):
        doc=read(p)
        if p.name=='proposal.json':
            events.append(dict(panel='C',slot=int(p.parent.name),proposal=doc))
        else:
            a=dict(doc['audit'])
            for k in ('base','edit'):
                if a.get(k) is None:continue
                a[k]={gate:{i:row[i] for i in ('terminal','initial','main_steps','suffix_steps','selected','selection','bag')
                            if i in row} for gate,row in a[k].items()}
            events.append(dict(panel=p.parents[2].name,model=p.parents[1].name,slot=doc['slot'],mode=p.stem,audit=a))
    check(len(events)==90+3*2*90,'generation log count')
    write('INFERENCE.jsonl',''.join(json.dumps(x,allow_nan=False)+'\n' for x in events))
    if (TMP/'pose_audit.json').exists():write('POSE_AUDIT.json',read(TMP/'pose_audit.json'))

