"""Post-lock CPU audit only. Never used by models, rotamer placement or selection."""
import score6 as m
from score6 import *
import data6

def main():
    sel=check_selection()
    safe.PHASE='score'
    a=read('SPLIT_AUDIT.json')
    fixed(PW/'blind/records.json',a['blind_digest'])
    m.records=read(PW/'blind/records.json')
    fixed(PW/'blind/meta.json',read(PW/'replay/lock.json')['inputs'])
    m.graphs=read(PW/'blind/meta.json')
    fixed(W/'blind_inputs.json',read(W/'replay/context.json')['inputs'])
    inputs=read(W/'blind_inputs.json')
    train=read(W/'graphs.json')
    fixed(W/'graphs.json',a['graph_digest'])
    err=[q['err'] for q in train.values()]
    details={}
    for k,o in inputs.items():
        check(set(o['seq'])<=AA.keys(),'unknown sequence')
        z=ref(k)
        fixed(W/'blind'/(k+'.pt'),o['sha'])
        x=torch.load(W/'blind'/(k+'.pt'),weights_only=False)
        verify_input(x)
        check(digest(x.seq)==m.records[k]['sequence'],'blind key')
        target=data6.fit(x.seq,torch.tensor(z['nb'][:,:3]))
        err.append(target.err)
        v=signed(z['nat'],z['old'].ix['ca'])
        check(len(v)==sum(t!='GLY' for t in x.seq),'chiral centers')
        details[k]=dict(fit_A=target.err,D_geometry=int((v<0).sum()),links=o['links'],
                       has_OXT='OXT' in z['gl'][-1],bb_contacts=len(z['ctbb']),**z['check'])
    result=dict(selection=sha(LOCK),n=len(err),maximum=max(err),median=float(np.median(err)),
        above_005=sum(i>=.05 for i in err),blind=len(details),template_delta=0.,dummy=0,
        D_geometry=sum(v['D_geometry'] for v in details.values()),details=details)
    write('POSTLOCK_AUDIT.json',result)
    print({k:v for k,v in result.items() if k!='details'})
    print('D geometry',[(k,v['D_geometry']) for k,v in details.items() if v['D_geometry']])
    print('OXT',sum(v['has_OXT'] for v in details.values()))
    print('no bb contacts',[k for k,v in details.items() if not v['bb_contacts']])
if __name__=='__main__':main()
