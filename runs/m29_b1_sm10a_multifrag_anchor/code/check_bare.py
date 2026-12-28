"""Recheck the actual de-substituted training species against the excluded parent keys."""
from safety import *
from dataset import Source,molecule
from rdkit import Chem,RDLogger
from collections import Counter
RDLogger.DisableLog('rdApp.*')
def run():
    src=Source()
    data=read(TMP/'rows.json')
    deny={k:{x['inchi14'] for x in rows} for k,rows in original_roster().items() if k!='train'}
    deny.update({k:{x['inchi14'] for x in data[k]} for k in ['growth','val_full']})
    deny.update(PB428={r['inchi14'] for r in read(TMP/'pb.json')},seal=set(read(A/'tmp/deny.json')['inchi14']))
    results={}
    known={}
    for r in src.rows['train']:
        x=src.record(r)
        key=(tuple(x['keys']),tuple(tuple(e[:4]) for e in x['edges']))
        if key not in known:
            m=molecule(src.sol.bank,x['keys'],x['edges'],x['xyz'])
            known[key]=Chem.MolToInchiKey(m)[:14]
        results[r['id']]=known[key]
    check(all(len(v)==14 for v in results.values()),'missing bare keys')
    write(TMP/'bare_keys.json',results)
    hits={k:len(set(results.values())&v) for k,v in deny.items()}
    print(len(results),len(known),hits,flush=True)
    check(not any(hits.values()),'bare overlap')
    write(TMP/'actual_bare_overlap.json',hits)
    pin('BARE_AUDIT.json',dict(passed=True,train_n=len(results),unique_connectivity=len(set(results.values())),overlap=hits,keys_sha=sha(TMP/'bare_keys.json'),method='RDKit InChIKey14 of U1 reconstructed training core, queried against held-out full ligand identities'))
if __name__=='__main__':run()
