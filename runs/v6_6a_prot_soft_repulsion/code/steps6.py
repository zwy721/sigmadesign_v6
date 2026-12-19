"""Export the exact active k-range of the additional channel, including zero-contact steps."""
from common6 import *
import io

def verify_traces():
    cfg=read('CONFIG.json')
    jobs=get_tasks()
    emitter=io.StringIO()
    names='k t dt noise alpha pairs_active rep_max factor dT_bound_A dR_bound_rad prot_alpha prot_c prot_active prot_degenerate prot_atom_cap prot_max prot_dummy prot_dummy_force native_rms local_error_A reverse native_frame'.split()
    writer=csv.DictWriter(emitter,fieldnames=['arm','slot','seed','phase','reused']+names,lineterminator='\n')
    writer.writeheader()
    agg=defaultdict(Counter)
    for j in lines(R/'STAGE1.jsonl'):
        a=j['arm'];slot=j['slot'];o=j['output'];n=0
        c,main,ref=cfg['arms'][a]
        for tag in ['raw','suffix']:
            ph=o[tag]
            if not ph:continue
            reused=a=='Base' or (tag=='raw' and a!=ARMS[-1])
            folder=srcdir(jobs[slot//4]) if reused else BIG/a/str(slot)
            src=read(folder/(ph['arm']+'.json'))
            assert src['row']==ph
            if ph['complete']:assert len(src['steps'])==(17 if tag=='raw' else 9)
            for step in src['steps']:
                k=step['k']
                assert step['dT_bound_A']<=.2 and step['dR_bound_rad']<=.12
                assert step['alpha']==(cfg['alpha']['L'] if tag=='suffix' else 0.)
                assert step['reverse']==j['streams']['reverse'][k] and step['native_frame']==j['streams']['native_frame'][k]
                target=ref if tag=='suffix' else (main if k>=5 else 0.)
                assert step.get('prot_alpha',0.)==target
                if target:
                    assert step['prot_dummy_force']==0 and step['prot_c']==c and step['prot_max']<=cfg['atom_cap']
                    agg[a]['active_channel_steps']+=1
                    agg[a]['contact_steps']+=int(step['prot_active']>0)
                    agg[a]['protein_steps_scaled']+=int(step['factor']<1)
                n+=1
                agg[a]['steps']+=1
                agg[a]['scaled']+=int(step['factor']<1)
                agg[a]['degenerate']+=step.get('prot_degenerate',0)
                writer.writerow(dict(arm=a,slot=slot,seed=j['seed'],phase=tag,reused=int(reused),**{k:step.get(k,0) for k in names}))
        assert j['force']['steps']==n
    (R/'FORCE_STEPS.csv.gz').write_bytes(gzip.compress(emitter.getvalue().encode(),mtime=0))
    write('FORCE_CHECK.json',dict(arms=agg,passed=True,sha=sha(R/'FORCE_STEPS.csv.gz')))
if __name__=='__main__':stop('独立力场检查',verify_traces)
