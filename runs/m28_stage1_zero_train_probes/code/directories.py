"""Disconnected completed main poses have no molecule file. Always allocate their ledger directory."""
from probes import *
if __name__=='__main__':
    for group in load_panels():
        for r in group:
            for i in range(len(ARMS)):
                result(r,i).parent.mkdir(parents=True,exist_ok=True)
