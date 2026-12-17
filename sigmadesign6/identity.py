from .common import *
from rdkit import Chem
import torch
from .chemistry import smi
import gzip

OFF=V/'experiments/2026-12/16/c0_unseen_official_promotion/run_160847'
def official():
    from sigmadesign.joint.release_graphs import _read_source
    manifest=OFF/'test_manifest.csv'
    assert sha(manifest)==read(OFF/'TEST_LOCK.json')['files']['test_manifest.csv']
    split=torch.load(SPLIT,map_location='cpu',weights_only=True)
    assert sha(SPLIT)=='7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b'
    test=rows(manifest)
    assert len(test)==len(split['test'])==100 and len(split['train'])==100000
    for i,(r,pair) in enumerate(zip(test,split['test'])):
        assert i==int(r['id']) and (r['pocket'],r['ligand'])==tuple(pair[:2])
        _,mol=_read_source(DATA/r['ligand'])
        r['observed']=smi(mol)
        r['constitution']=Chem.MolToSmiles(mol,isomericSmiles=False)
    return split,test

def deny(test):
    return {r[k] for r in test for k in ('canonical','observed')}

def parents(test):
    blocked=deny(test)
    excluded=set()
    allrows={}
    for line in gzip.open(L/'library/parents.jsonl.gz'):
        r=json.loads(line)
        allrows[r['graph_id']]=r
        if blocked.intersection([r['canonical'],*r['source_aliases']]):
            excluded.add(r['graph_id'])
    assert len(allrows)==8765
    return allrows,excluded
