"""CPU-only preflight; run once before acquiring any device."""
import multiprocessing as mp,shutil,os
from safety import *
from cleave import one,dims
import torch,numpy as np
from collections import Counter
from rdkit import Chem,rdBase
from samples import select

def work(pair):
    i,item=pair
    path=W/f'pair{i:02d}.pt'
    obj=one(pair)
    torch.save(obj,path)
    return i

def prepare():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU stage only')
    for f,h in HASHES.items(): fixed(f,h)
    inv,entries=select()
    write(W/'selection.json',dict(inventory=inv,entries=entries))
    with mp.get_context('fork').Pool(12) as pool:
        for _ in pool.imap_unordered(work,sorted(enumerate(entries),key=lambda t:-(t[1][5] or 14))):pass
    status('ALL_GRAPHS')
if __name__=='__main__': prepare()
