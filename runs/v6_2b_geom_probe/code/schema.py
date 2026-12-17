"""Index pickle protocol 4 without calling any pickle constructors."""
import os,time,hashlib,random,sys,pickletools,json,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P,G=map(lambda k:Path(os.environ[k]),['P','G'])
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
SEED=62002
N=5000

def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def save(file,data):
    file=P/file
    file.with_name(file.name+'.tmp').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    file.with_name(file.name+'.tmp').replace(file)

def scan(name):
    assert name in ['train','val']
    f=G/(name+'_data.pickle')
    # Strict grammar. Retain only offsets and lengths, never decode the conformer list.
    t=time.perf_counter()
    counts=collections.Counter()
    firsts=[];seen=set()
    with f.open('rb') as h:
        ops=((q.name,v,pos) for q,v,pos in pickletools.genops(h) if q.name not in ('FRAME','MEMOIZE'))
        def take(*names):
            op,v,pos=next(ops)
            if op not in names:raise ValueError((name,pos,op,names))
            return op,v,pos
        assert take('PROTO')[1]==4
        take('EMPTY_LIST')
        while True:
            outer,_,_=take('MARK','STOP','SHORT_BINUNICODE','BINUNICODE')
            if outer=='STOP':break
            assert outer=='MARK'
            while True:
                op,label,pos=take('SHORT_BINUNICODE','BINUNICODE','APPENDS')
                if op=='APPENDS':break
                seen.add(label)
                take('EMPTY_LIST')
                n=0
                while True:
                    op,v,p=take('MARK','SHORT_BINUNICODE','BINGET','TUPLE2')
                    if op=='TUPLE2':break
                    multiple=op=='MARK'
                    if multiple:op,v,p=take('SHORT_BINUNICODE','BINGET')
                    while op!='APPENDS':
                        if op=='SHORT_BINUNICODE':
                            assert not firsts and n==0 and v=='rdkit.Chem.rdchem'
                            assert take('SHORT_BINUNICODE')[1]=='Mol'
                            take('STACK_GLOBAL')
                        else:assert op=='BINGET' and v==5,(p,op,v)
                        code,raw,offset=take('BINBYTES','SHORT_BINBYTES')
                        if n==0:firsts.append((offset+(5 if code=='BINBYTES' else 2),len(raw)))
                        take('TUPLE1');take('REDUCE');n+=1
                        if not multiple:
                            take('APPEND');break
                        op,v,p=take('BINGET','APPENDS')
                assert n>0
                counts[n]+=1
        assert h.tell()==f.stat().st_size
    assert sum(counts.values())==len(firsts)
    return dict(protocol=4,structure='list[tuple[str (SMILES), list[rdkit.Chem.rdchem.Mol]]]',
        molecules=len(firsts),unique_source_strings=len(seen),conformer_entries=sum(k*v for k,v in counts.items()),
        conformer_count_histogram=dict(sorted(counts.items())),seconds=time.perf_counter()-t),firsts

if __name__=='__main__':
    t=time.perf_counter()
    files={k:G/(k+'_data.pickle') for k in ('train','val','test')}
    assert set(files.values())==set(G.glob('*.pickle'))
    stat0={k:p.stat() for k,p in files.items()}
    with ThreadPoolExecutor(3) as ex:
        h={k:ex.submit(sha,p) for k,p in files.items()}
        schema={};offsets={}
        for k in ('val','train'):
            schema[k],offsets[k]=scan(k)
            print(k,schema[k])
        metadata={k:dict(filename=f.name,bytes=stat0[k].st_size,sha256=h[k].result(),
                  access='bytes for SHA256 only' if k=='test' else 'SHA256 and opcode schema scan') for k,f in files.items()}
    assert all(f.stat().st_mtime_ns==stat0[k].st_mtime_ns and f.stat().st_size==stat0[k].st_size for k,f in files.items())
    ids=sorted(random.Random(SEED).sample(range(len(offsets['train'])),N))
    save('tmp/selected.json',[[i,*offsets['train'][i]] for i in ids])
    (P/'train_indices.txt').write_text(''.join(str(i)+'\n' for i in ids))
    save('SOURCE_SCHEMA.json',dict(source_directory=G.name,files=metadata,schemas=schema,
         sampling=dict(seed=SEED,n=N,algorithm='sorted(random.Random(seed).sample(range(train_rows), n)), zero-based',
                       index_sha256=sha(P/'train_indices.txt'),conformer_index=0,hydrogen='Chem.RemoveHs',python=sys.version.split()[0]),
         test_deserialized=False,scan_and_sha_s=time.perf_counter()-t))
