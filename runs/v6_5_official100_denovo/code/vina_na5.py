"""Apply the authorized missing-receptor policy. Leave Meeko commands and scores unchanged."""
import vina5 as v
from pathlib import Path
import json
original=v.local
def local_or_na(i):
    d=v.folder(i)
    if i==24:
        assert 'Expected 2 paddings for (A:29, A:45)' in (d/'mk_receptor.log').read_text()
        assert not (d/'receptor.pdbqt').exists()
    else:
        try:return original(i)
        except RuntimeError as err:
            # Only the archived worker's explicit CLI-rejection branch can be missing.
            if not str(err).startswith('unknown receptor prep failure '):raise
            text=(d/'mk_receptor.log').read_text().lower()
            if 'nan ' in text or 'infinite' in text or 'nonfinite' in text or 'out of memory' in text:raise
            if not ('polymer.py' in text and 'paddings for' in text):raise
            assert not (d/'receptor.pdbqt').exists()
    v.dump(d/'result.json',dict(status='SKIPPED',reason='Meeko receptor CLI failed: asymmetric residue padding, no template override',results={},**v.versions))
    return i,'SKIPPED'
if __name__=='__main__':
    v.local=local_or_na
    v.run()
