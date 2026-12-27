from task_a import *
import tables,inspect
from collections import defaultdict
def main():
    for n,h in audit['artifact_sha256'].items():fixed(M27/n,h)
    reference=list(csv.DictReader((M27/'DIAG_SUMMARY.csv').open()))
    prev=[r for r in reference if r['experiment']=='B0-2' and r['selection']=='Vinardo-PB5' and r['pool']=='20']
    check([int(r['joint_n']) for r in prev]==[19,8,8,3],'G1 baseline')
    fn=inspect.getsource(tables.data).replace("W/'stats'","MW/'stats'").replace("g=='G1' and m==O","g=='G2'").replace("f'score{s}.json'","f'{m}{s}.json'")
    ns=dict(vars(tables),MW=MW)
    exec(fn,ns)
    rows=[];summ=[];pairs=[];parity=[]
    mi=[1]+([3] if read(TMP/'a_time_1.json')['seconds']<480 else [])
    for i in mi:
        m=MODELS[i];check((TMP/f'a_time_{i}.json').exists(),'not done')
        picks=defaultdict(list)
        for k in sub:
            a=[ns['data']('G2',m,k,s) for s in range(20)]
            check(len({x['prior_sha256'] for x in a})==20,'priors')
            prev=zero[m,k]
            pb1=read(MW/'G2/40'/m/k/'0/pb.json')
            pb2=read(TMP/'G2/40'/m/k/'0/pb.json')
            x=a[0]
            delta=abs(float(prev['rmsd_A'])-x['rmsd_A'])
            check(delta<1.e-5 and pb1['checks']==pb2['checks'] and x['prior_sha256']==prev['prior_sha256'],'seed 0')
            parity.append(dict(model=m,id=k,abs_RMSD_delta=delta,PB_differences=0,sha_equal=int(prev['output_sha256']==x['output_sha256'])))
            choices={'Random-1':a[0],'Contact':max(a,key=lambda x:x['contact']),'Vinardo':min(a,key=lambda x:x['vinardo']),'Vinardo-PB5':max(a,key=lambda x:x['mixed']),'Oracle-RMSD':min(a,key=lambda x:x['rmsd_A']),'Oracle-Joint':min(a,key=lambda x:(-x['joint'],x['rmsd_A']))}
            for method,x in choices.items():
                old,=[r for r in base if r['id']==k and r['experiment']=='B0-2' and r['pool']=='20' and method in r['selection'].split('|')]
                outcome=['both_fail','new_only','orig_only','both_pass'][int(old['joint'])*2+x['joint']]
                picks[method].append(dict(x,orig_joint=int(old['joint']),outcome=outcome))
                pairs.append(dict(model=m,id=k,bin=band(k),selection=method,orig_seed=old['seed'],orig_joint=old['joint'],new_seed=x['seed'],new_joint=x['joint'],outcome=outcome))
            rows.extend(dict(x,pool=20,selection='|'.join(j for j,v in choices.items() if v is x)) for x in a)
        for method,a in picks.items():
            stats=list(tables.agg(a,'B0-2','G2',m,20,method))
            for t in stats:
                part=[r for r in a if t['bin']=='all' or t['bin']==r['bin']]
                for name in ('both_pass','orig_only','new_only','both_fail'):t[name]=sum(r['outcome']==name for r in part)
                t['orig_joint_pct']=round(100*sum(x['orig_joint'] for x in part)/len(part),5)
                if t['bin']=='all':
                    for key in ('joint','orig_joint'):
                        t[key+'_weighted_pct']=round(10*sum(sum(x[key] for x in part if x['bin']==h)*n for h,n in zip(bands,counts))/307,5)
                    print(method,t['joint_n'],t['joint_weighted_pct'],t['orig_joint_weighted_pct'])
            summ.extend(stats)
    for key,values in [('SUMMARY',summ),('PER_COMPLEX',rows),('PAIRED',pairs),('SEED0',parity)]:
        tables.write('task1a/PB308_M25_10A_'+key+'.csv',values)
    write(out/'CHECKS.json',dict(passed=True,candidates=len(rows),seeds=list(range(20)),cases=sub,
        seconds=read(TMP/'a_time_1.json')['seconds'],max_delta=max(x['abs_RMSD_delta'] for x in parity),
        exact_sha=sum(x['sha_equal'] for x in parity),PB_disagreements=0,optional_U1=3 in mi))
if __name__=='__main__':main()
