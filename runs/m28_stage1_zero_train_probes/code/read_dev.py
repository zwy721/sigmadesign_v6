"""Tiny read-only receptor reader. Only exact locked development files are openable."""
import sys,os,hashlib,json
from pathlib import Path
def fetch():
    items=json.loads(sys.stdin.buffer.read())
    root=Path('/home/zhouwanyao/denovo/Voxbind-main/voxbind/dataset/data/crossdocked_pocket10')
    assert len(items)==30
    current=None
    def hook(event,args):
        if event in ('os.listdir','os.scandir','sqlite3.connect'):raise PermissionError
        if event=='open':
            name,mode,flags=args
            if not current or name!=current or mode!='r' or flags&(os.O_CREAT|os.O_WRONLY|os.O_RDWR):raise PermissionError
    sys.addaudithook(hook)
    for h,(name,pdb) in items.items():
        p=Path(name)
        assert not p.is_absolute() and len(p.parts)==2 and '..' not in p.parts and 'official' not in name.lower()
        assert p.name.split('_')[0].lower()==pdb and p.name.endswith('_pocket10.pdb')
        f=root/p
        assert f.resolve()==f
        current=str(f)
        b=f.read_bytes()
        current=None
        assert hashlib.sha256(b).hexdigest()==h
        print(json.dumps([h,b.decode('ascii')]))
if __name__=='__main__':fetch()
