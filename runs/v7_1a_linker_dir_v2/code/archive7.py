"""Build an explicit release manifest. Local caches, logs and transient files stay local."""
from base7 import *
import io,tarfile

def seal_sources(root):
    # Preserve the original files byte-for-byte, including their whitespace.
    files=sorted(f for f in (root/'code').rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    if not files:return
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode='w') as out:
        for f in files:
            require(not f.is_symlink(),'archived symlink')
            item=tarfile.TarInfo(str(f.relative_to(root)))
            item.size=f.stat().st_size
            with f.open('rb') as stream:out.addfile(item,stream)
    path=root/'code.tar.gz'
    blob=gzip.compress(data.getvalue(),mtime=0)
    if not path.exists():path.write_bytes(blob)
    with tarfile.open(path,'r:gz') as verify:
        require(verify.getnames()==[str(f.relative_to(root)) for f in files],'incident roster')
        for f in files:require(verify.extractfile(str(f.relative_to(root))).read()==f.read_bytes(),'incident bytes')
def archive():
    require(done(3) and not (R/'STOP.json').exists(),'incomplete run')
    required=['CONFIG.json','SPLIT_AUDIT.json','UNIT_TESTS.json','STAGE1_VAL.jsonl','STAGE2_DAGGER_AUDIT.json','STAGE2_VAL.jsonl',
        'TASKS.jsonl','SCORING.json','PAIRED_CI.csv','FROZEN_AFTER.json','REPORT_V7_1A_LINKER_DIR_ZH.md','LEARNING.svg','PAIRED_EFFECTS.svg',
        'best_dir_v2.pt','SCORE_DETAILS.jsonl.gz','STATE.json','LIVE_PROGRESS.md']+[f'STAGE{n}_DONE.json' for n in range(4)]
    require(all((R/k).stat().st_size>0 for k in required),'delivery list')
    require(sha(R/'best_dir_v2.pt')==read('STAGE2_DONE.json')['best_sha'],'release hash')
    for k,n in [('SPLIT_AUDIT.json','split_sha'),('UNIT_TESTS.json','tests_sha')]:
        require(read(k)['passed'] and sha(R/k)==read('STAGE0_DONE.json')[n],'stage0 digest')
    require(sha(R/'TASKS.jsonl')==read('PAIRED_GPU_DONE.json')['sha'] and len(lines(R/'TASKS.jsonl'))==270,'tasks')
    report=read('FROZEN_AFTER.json')
    require(report['before']==report['after'] and report['grads_none'],'frozen after')
    for root in R.glob('incident_*'):seal_sources(root)
    files=[]
    for path in sorted(R.rglob('*')):
        rel=path.relative_to(R)
        if rel.parts[0]=='tmp' or '__pycache__' in rel.parts:continue
        if rel.parts[0].startswith('incident_') and len(rel.parts)>1 and rel.parts[1]=='code':continue
        if not path.is_file() or path.name=='ARTIFACTS.sha256' or path.suffix in ['.log','.tmp','.partial','.pyc']:continue
        require(not path.is_symlink() and path.stat().st_size<50*2**20,'release candidate '+str(rel))
        require(path.name in ['.gitignore','best_dir_v2.pt'] or path.suffix in ['.md','.json','.jsonl','.gz','.csv','.svg','.py','.sh','.sha256','.txt'],'unexpected file '+str(rel))
        files.append(f'{sha(path)}  {rel}\n')
    write('ARTIFACTS.sha256',''.join(files))
    print('manifest files',len(files),'sha256',sha(R/'ARTIFACTS.sha256'))

if __name__=='__main__':archive()
