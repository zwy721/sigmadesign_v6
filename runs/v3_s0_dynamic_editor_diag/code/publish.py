"""Fast-forward only. Assemble the single new subtree without checking out other run trees."""
from safety import *
import subprocess
gitdir=TMP/'publish.git'
target=R.name
def git(*args,blob=None):
    return subprocess.check_output(['git','--git-dir='+str(gitdir),*args],input=blob,env=dict(os.environ,GIT_NO_LAZY_FETCH='1')).strip(b'\n')
def make(entries):
    packed=b''.join(b'%s %s %s\t%s\0'%(mode,kind,oid,name.encode()) for name,(mode,kind,oid) in entries.items())
    return git('mktree','--missing','-z',blob=packed)
def tree(commit):
    raw=git('ls-tree','-z',commit)
    return {x.split(b'\t',1)[1].decode():tuple(x.split(b'\t',1)[0].split()) for x in raw.split(b'\0') if x}
def add(paths):
    entries={}
    for p in paths:
        check(not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(R) and '.work' not in p.parts,'publish scope')
        entries[p.name]=(b'100644',b'blob',git('hash-object','-w','--stdin',blob=p.read_bytes()))
    return entries
def prepare():
    subprocess.run(['sha256sum','-c','ARTIFACTS.sha256'],check=True)
    fs=[R/s.split('  ')[1] for s in read_manifest()]+[R/'ARTIFACTS.sha256']
    check(all(f.parent in (R,R/'code') for f in fs),'publish list')
    check(read('FINAL_CHECKS.json')['passed'],'audit')
    new=add(f for f in fs if f.parent==R)
    new['code']=(b'040000',b'tree',make(add(f for f in fs if f.parent==R/'code')))
    ref=git('rev-parse','origin/main').decode()
    root=tree(ref)
    runs=tree(ref+':runs')
    check(target not in runs,'existing directory')
    runs[target]=(b'040000',b'tree',make(new))
    root['runs']=(b'040000',b'tree',make(runs))
    commit=git('commit-tree',make(root).decode(),'-p',ref,'-m','V3 Stage 0: audit development-only Delete and open-port diagnostics').decode()
    check(tree(commit)==root and tree(commit+':runs')==runs and tree(commit+':runs/'+target)==new,'unchanged sibling trees')
    git('update-ref','refs/heads/diag',commit)
    write(TMP/'commit.json',dict(commit=commit,parent=ref,manifest=sha(R/'ARTIFACTS.sha256')))
    print(commit)
def read_manifest():
    return (R/'ARTIFACTS.sha256').read_text().splitlines()
def push():
    record=read(TMP/'commit.json')
    fixed(R/'ARTIFACTS.sha256',record['manifest'])
    commit=record['commit']
    def remote():return git('ls-remote','origin','refs/heads/main').decode().split()[0]
    if remote()!=commit:
        check(remote()==record['parent'],'main advanced')
        git('push','origin',commit+':refs/heads/main')
    check(remote()==commit,'remote mismatch')
    print('main verified',commit)
if __name__=='__main__':
    {'prepare':prepare,'push':push}[sys.argv[1]]()
