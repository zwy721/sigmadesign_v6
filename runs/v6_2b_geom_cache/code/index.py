"""Read only the train and val files. No discovery or test path access."""
from schema import scan,G,P,sha
from pathlib import Path
import os,time,concurrent.futures,json,numpy as np
Q=Path(os.environ['Q'])
doc=json.loads((P/'SOURCE_SCHEMA.json').read_text())
info={'test_sha256_from_probe_only':doc['files']['test']['sha256']}
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    tasks={s:pool.submit(sha,G/(s+'_data.pickle')) for s in ('train','val')}
    for name,n in [('train',243480),('val',30434)]:
        data,offsets=scan(name)
        assert len(offsets)==n==data['molecules']
        assert tasks[name].result()==doc['files'][name]['sha256']
        np.save(Q/'tmp'/f'{name}.npy',np.asarray(offsets,dtype='i8'))
        info[name]=dict(molecules=n,sha256=tasks[name].result(),offsets_sha256=sha(Q/'tmp'/f'{name}.npy'))
        print(name,n,'verified')
(Q/'SOURCE_AUDIT.json').write_text(json.dumps(info,indent=2)+'\n')
