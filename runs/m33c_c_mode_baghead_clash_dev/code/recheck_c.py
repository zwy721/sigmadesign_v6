"""Independent 22-test repeat on both slot-220 predictions, with concurrent RDKit embedding."""
from inputs_c import *
from posebusters import PoseBusters
from importlib.metadata import version
import pandas as pd
from rdkit import Chem
import time,faulthandler
def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and version('posebusters')=='0.6.5','CPU')
    tests=read(B/'SCORING_PROTOCOL.json')['tests']
    r,=[x for x in panels() if x['slot']==220]
    rec=M29/'.work/receptors'/r['pocket']/'protein.pdb'
    fixed(rec,read(B/'BOXES.json')[r['pocket']]['protein'])
    pb=PoseBusters(config='dock')
    for m in pb.config['modules']:
        if m['function']=='energy_ratio':m['parameters']['num_threads']=24
    pb._initialize_modules()
    faulthandler.dump_traceback_later(90,repeat=True)
    for a in [0,4]:
        doc=read(folder(r,a)/'summary.json')
        f=doc['row']['files']['full']
        fixed(TMP/f['path'],doc['world_sha256'])
        p=TMP/'recheck'/str(a)
        p.mkdir(parents=True,exist_ok=True)
        with Chem.SDWriter(str(p/'raw.sdf')) as w:w.write(Chem.Mol((TMP/f['path']).read_bytes()))
        t=time.monotonic()
        frame=pb.bust(p/'raw.sdf',None,rec,full_report=True)
        check(len(frame)==1 and list(frame.columns[:22])==tests,'schema')
        values={k:None if pd.isna(frame.iloc[0][k]) else int(bool(frame.iloc[0][k])) for k in tests}
        write(p/'tests.json',dict(tests=values,sdf=sha(p/'raw.sdf')))
        print('RECHECK',a,round(time.monotonic()-t,1),values,flush=True)
    faulthandler.cancel_dump_traceback_later()
if __name__=='__main__':run()
