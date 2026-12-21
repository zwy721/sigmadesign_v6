"""Verify the common initialization and edited rollouts against the sealed panel."""
from safety import R,TMP,read,write,check,fixed,sha
from pathlib import Path
from collections import Counter
import os,json

def verify():
    for name,digest in read('GENERATION_LOCK.json').items():fixed(R/name,digest)
    folder=TMP/'evaluation'
    h=Path(os.environ['S'])/'TASKS.jsonl'
    fixed(h,'a6fcc23e317c3b93c7eade042317b27201e89cc7f6f5c3841d3a6981cc4ee3ef')
    old={x['slot']:x for x in map(json.loads,h.read_text().splitlines()) if x['arm']=='D0'}
    check(len(old)==90,'D0 roster')
    stats={'A':dict(matched_frozen=0)}
    branches={k:dict(slots=0,proposed=0,matched_prior=0,matched_bag=0,distinct_D0_D2=0,
                     neural_steps=0,A3_steps=0,edit_regressions=0,accepted_rewinds=0,main_complete=0)
              for k in ['B/U1','B/Frozen','C/U1']}
    stats.update(branches)
    records=[]
    for i,x in old.items():
        base=read(folder/'A/SigmaDock'/str(i)/'result.json')
        frozen=read(folder/'A/Frozen'/str(i)/'result.json')
        for y in [base,frozen,read(folder/'A/U1'/str(i)/'result.json')]:
            check(y['pocket']==x['pocket'] and y['seed']==x['seed'],'incorrect A key')
            fixed(TMP/y['file']['path'],y['file']['sha256'])
        check(frozen['file']['sha256']==base['file']['sha256'] and frozen['RMSD']==base['RMSD'],'frozen output')
        stats['A']['matched_frozen']+=1
        for tag,out in branches.items():
            p=folder/tag/str(i)
            out['slots']+=1
            main=p/'common/M2_OPEN_BASE.json'
            if not main.exists():
                check(tag.startswith('C/') and not read(p/'proposal.json')['bag'],'missing main trajectory')
                continue
            out['proposed']+=1
            row=read(main)['row']
            out['main_complete']+=row['complete']
            rec=dict(arm=tag,slot=i,pocket=x['pocket'],seed=x['seed'],prior=row.get('init'))
            if tag.startswith('B/'):
                rec['R1_prior']=x['output']['raw']['init']
                check(row['init']==rec['R1_prior'],'prior mismatch')
                out['matched_prior']+=1
            for mode in ('NN','A3'):
                item=read(p/(mode+'.json'))
                check((item['seed'],item['pocket'])==(x['seed'],x['pocket']),'pair mismatch')
                before=item['audit']['base']['D0']
                if tag.startswith('B/'):
                    check(before['bag']==x['bag'],'R1 bag mismatch')
                    out['matched_bag']+=int(mode=='NN')
                else:
                    check(before['bag']==read(p/'proposal.json')['bag'],'independent bag mismatch')
                d0,d2=[item['results'][k] for k in ('D0','D2')]
                out['distinct_D0_D2']+=int(d0['files'].get('full',{}).get('sha256')!=d2['files'].get('full',{}).get('sha256'))
                if d2['before_pass'] and not d2['output']['success']:out['edit_regressions']+=1
                if d2['edited']:
                    check((d2['main_steps'],d2['suffix_steps'])==(11,9),'rewind length')
                    out['accepted_rewinds']+=1
            for path in sorted(p.glob('*/M2_OPEN*.json')):
                if '.motion_guard.' in path.name:continue
                doc=read(path)
                manual=path.stem=='M2_OPEN_W1_UNCOND' and path.parent.name!='edit_NN'
                for v in doc['steps']:
                    if not manual:
                        check(v['alpha']==0 and v['pairs_active']==0 and v.get('prot_alpha',0)==0 and
                              v.get('prot_active',0)==0,'external force in pure trajectory')
                        out['neural_steps']+=1
                    else:
                        check(v['prot_c']==.90 and v['prot_dummy_force']==0 and v['prot_alpha']>0,'suffix force')
                        out['A3_steps']+=1
            records.append(rec)
    check(all(x['edit_regressions']==0 for x in branches.values()),'post-edit regression')
    stats['prior_records']=records
    stats['source_D0_sha256']=sha(h)
    write('PANEL_TESTS.json',stats)
    return stats
if __name__=='__main__':
    x=verify()
    for k,v in x.items():
        if isinstance(v,dict):print(k,v)
