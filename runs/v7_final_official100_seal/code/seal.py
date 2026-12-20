"""Publish only the verified small files. No effect on other runs."""
from pathlib import Path
import hashlib,json,subprocess,sys
root=Path(__file__).resolve().parents[1]
assert root.name=='v7_final_official100_seal'
assert json.loads((root/'FINAL_AUDIT.json').read_text())['passed']
assert not (root/'.work').exists() and not (root/'STOP.json').exists()
def file_digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
items=[]
for f in sorted(root.rglob('*')):
    rel=f.relative_to(root)
    if rel.parts[0]=='logs' or f.is_dir() or f.name=='ARTIFACTS.sha256':continue
    assert not f.is_symlink() and f.stat().st_size<10_000_000
    assert f.suffix in ('.json','.md','.py','.sh','.sdf','.svg','.csv')
    items.append(file_digest(f)+'  '+str(rel)+'\n')
manifest=root/'ARTIFACTS.sha256'
if manifest.exists():assert ''.join(items)==manifest.read_text()
else:manifest.write_text(''.join(items))
subprocess.run(['sha256sum','--quiet','-c',manifest.name],cwd=root,check=True)
subprocess.run([sys.executable,'-B',str(root/'code/verify.py')],cwd=root,check=True)
