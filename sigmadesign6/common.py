import csv, json, hashlib, os, datetime
from pathlib import Path
def path(k): return Path(os.environ[k])
D,V,J,L,M,F,DATA,SPLIT,CKPT=map(path, ('V6','V5','SIGMADESIGN_ROOT','SIGMADESIGN_LIBRARY','MIRROR','FINAL','CROSSDOCKED_ROOT','CROSSDOCKED_SPLIT','SIGMADOCK_CHECKPOINT'))
A=D/'runs/v6_0_audit'
T=D/'runs/v6_1_decoration'
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))
def table(p,records,fields=None):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(records[0]))
        w.writeheader()
        w.writerows(records)
