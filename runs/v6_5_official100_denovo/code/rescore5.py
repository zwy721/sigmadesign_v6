"""Resume CPU scoring after an archived Meeko receptor preparation error."""
from score5 import *
def continuation():
    assert R==ROOT and not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES']
    prev=read('incident_03/INCIDENT.json')
    assert prev['accepted_scores']==0
    for k,h in prev['files'].items():assert sha(R/k)==h
    dig=read('incident_03/WORKSPACE_SHA.json')
    for name,h in dig.items():assert sha(SCORE/name)==h
    assert not list(SCORE.rglob('result.json')) and not list(SCORE.rglob('*.opt.pdbqt'))
    subprocess.run(['sha256sum','--quiet','-c',str(R/'STAGE2_CODE.sha256')],cwd=D,check=True)
    bind();sol=Solver()
    data=validate(sol)
    pk=load_proteins()
    checks=read('OFFICIAL100_POCKETS_AUDIT.json')['records']
    table=panel()
    visits={}
    for i,r in enumerate(table):
        info=read(folder(i)/'score_plan.json')
        for item in info['items']:
            label=item['tag']
            if item['kind']=='native':
                m=native(i,r,checks[i]);task=None
            else:
                task=data[item['arm']][int(label[1:5])]
                assert i==task['id'] and task['output']['success']
                m=mol(task,item['kind'])
            m.SetProp('_Name',label)
            visits[i,label]=m,task
    assert len(visits)==prev['prepared_inputs']==3406
    # 32 receptor commands had started in parallel. Preserve partial outputs. No scores existed.
    incident=EXT/'incident_03';incident.mkdir()
    for key in dig:
        p=SCORE/key
        if p.name in ('mk_receptor.log','receptor.pdbqt') and p.parent.name!='P024':
            (incident/key).parent.mkdir(exist_ok=True)
            p.rename(incident/key)
    state('2-resume','保持原受体命令，ID 24 评分缺失，其他任务按原协议继续。所有输入和生成记录摘要复核通过')
    env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    subprocess.run([str(VINA/'python'),'-B','-u',str(R/'code/vina_na5.py')],env=env,check=True)
    missing=[i for i in range(100) if read(folder(i)/'result.json')['status']!='OK']
    write('RECEPTOR_NA.json',dict(ids=missing,policy='Receptor preparation failure = NA across all methods, native and all modes. Same CLI, no overrides. Generation and chemistry denominators unchanged.',log_sha={i:sha(folder(i)/'mk_receptor.log') if (folder(i)/'mk_receptor.log').exists() else None for i in missing}))
    assert 24 in missing
    evaluate(visits,pk,sol)
    assert not torch.cuda.is_initialized()
if __name__=='__main__':execute('2-rescore',continuation)
