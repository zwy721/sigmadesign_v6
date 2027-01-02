"""Supplementary m33c-style multithreaded confirmation. Never replaces the locked primary observations."""
from metrics import *
setup()
from rdkit import Chem
import evaluate_c as ev
import pandas as pd
def run():
    ev.pinned_score()
    for mod in ev.PB.config['modules']:
        if mod['function']=='energy_ratio':mod['parameters']['num_threads']=24
    ev.PB._initialize_modules()
    res=Results()
    for k,a,j in [('D2_67','A1',1),('C2_192','C2',0),('D2_57','A1',2)]:
        if (TMP/'recheck'/k/'tests.json').exists():continue
        x=load(k,a,j)
        ref=x['files']['full']
        fixed(TMP/ref['path'],ref['sha256'])
        raw=Chem.Mol((TMP/ref['path']).read_bytes())
        d=TMP/'recheck'/k
        d.mkdir(exist_ok=True,parents=True)
        with Chem.SDWriter(str(d/'raw.sdf')) as w:w.write(raw)
        h=res.rs[k].pocket
        receptor=M29/'.work/receptors'/h/'protein.pdb'
        fixed(receptor,BOX[h]['protein'])
        df=ev.PB.bust(d/'raw.sdf',None,receptor,full_report=True)
        check(list(df.columns[:22])==TESTS and len(df)==1,'tests')
        tests={t:None if pd.isna(df[t].iloc[0]) else int(bool(df[t].iloc[0])) for t in TESTS}
        write(d/'tests.json',dict(tests=tests,source=ref['sha256'],sdf=sha(d/'raw.sdf'),receptor=sha(receptor)))
        status('RECHECK',slot=k,energy=tests['internal_energy'],pass22=all(v==1 for v in tests.values()))
if __name__=='__main__':run()
