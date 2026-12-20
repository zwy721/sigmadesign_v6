"""Final, independent checks on disk before deleting transient ligand and worker data."""
from guard71 import *
def run():
    import torch,numpy as np
    from rdkit import Chem
    lock=sealed()
    require(assets()==read('UNIT_TESTS.json')['assets']==read('FROZEN_AFTER.json')['assets'],'frozen assets')
    old,active,cores=roster()
    pk=torch.load(EXT/'proteins.pt',map_location='cpu',weights_only=True)
    p=checked(B2,'TERMINALS.json');term=read(p)
    n=n_edit=n_a3=n_pred=0
    for k,(r,b,j) in cores.items():
        fr=pk[r['pocket']]['frame']
        file=(ARCH if b else EDIT)/r['files']['bare']['path']
        require(sha(file)==r['files']['bare']['sha256'],'bare digest')
        xyz=Chem.Mol(file.read_bytes()).GetConformer().GetPositions()
        local=((xyz-fr['origin'].double().numpy())@np.linalg.inv(fr['axes'].double().numpy().T)).astype('f4')
        if b:
            require(term[j]['slot']==j and term[j]['core']==hashlib.sha256(local.tobytes()).hexdigest(),'A3 independent local pose '+k)
            n_a3+=1
        else:
            edit=torch.load(EDIT/'edit'/str(j)/(r['selected']+'.pt'),map_location='cpu',weights_only=False)
            require(np.array_equal(local,edit['core_A'].numpy()),'edit independent local pose')
            n_edit+=1
        folder=BIG/'out'/k
        if (folder/'prediction.pt').is_file():n_pred+=1
        for a,x in lock['records'][k].items():
            f=BIG/x['full']['path']
            require(sha(f)==x['full']['sha256'] and x==read(folder/(a+'.json')),'decision file')
            m=Chem.Mol(f.read_bytes())
            require(np.array_equal(xyz,m.GetConformer().GetPositions()[:len(xyz)]),'preserve core')
            n+=1
    require((n_a3,n_edit,n_pred,n)==(835,167,1000,3877),'coverage counts')
    details={}
    for h,(i,t,k,a) in read('PLAN.json')['jobs'].items():
        d=BIG/'scoring'/f'P{i:03}'
        f=d/(t+'.dock.json')
        v=read(f)
        require(v['input_sha']==sha(d/(t+'.pdbqt')) and sha(d/(t+'.poses.pdbqt'))==v['pose_sha'],'dock provenance')
        details[t]=dict(dock=v['dock'],key=h,local_sha=sha(d/(t+'.local.json')),dock_sha=sha(f))
    require(digest(details)==read('SCORING.json')['raw_worker_sha'],'score provenance')
    info=json.loads(subprocess.check_output([sys.executable,'-B',str(R/'code/verify.py')],text=True))
    require(info['passed'],'ledger check')
    write('FINAL_AUDIT.json',dict(info,local_A3_sha=n_a3,local_edited_exact=n_edit,terminals_sha=sha(p),predictions=n_pred,
         distinct_structure_decisions=n,all_core_xyz_preserved=True,original_dock_inputs=len(details),source_hashes_match=True,
         inference_log=sha(R/'logs/gpu.log'),controls_log=sha(R/'logs/eval_cpu.log'),dock_log=sha(R/'logs/plan_cpu.log')))
    state('5','已核验 8,000 条逐槽记录、3,877 份挂接决策、724 个 Dock 输入与 264 个独立区间','COMPLETE',
          decision=sha(R/'DECISION_LOCK.json'),report=sha(R/'REPORT_V7_FINAL_OFFICIAL100_ZH.md'))
if __name__=='__main__':protect('5',run)
