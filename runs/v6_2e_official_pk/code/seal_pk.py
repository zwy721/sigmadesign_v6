"""Seal lightweight results after worker termination, excluding tmp and external storage."""
import hashlib
import json
from pathlib import Path
from verify_public import check_archive

ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    info=json.loads((ROOT/'INPUT_LOCK.json').read_text())
    assert all(sha(ROOT/'code'/path)==digest for path,digest in info['code'].items())
    assert (ROOT/'logs/EXIT_CODE').read_text().strip()=='0'
    device=json.loads((ROOT/'DEVICE.json').read_text())
    assert str(device['pid']) not in (ROOT/'tmp/after.csv').read_text().splitlines()
    assert (ROOT/'REPORT_V6_2E_PK_ZH.md').stat().st_size>5000
    state=dict(json.loads((ROOT/'STATE.json').read_text()),stage='completed',worker_released=True,
               worker_exit=0,training_steps=0,paired_trajectories=147)
    (ROOT/'STATE.json').write_text(json.dumps(state,indent=2)+'\n')
    dest=ROOT/'ARTIFACTS.sha256'
    files=[p for p in sorted(ROOT.rglob('*')) if 'tmp' not in p.relative_to(ROOT).parts and p.is_file() and p!=dest]
    for p in files:
        assert not p.is_symlink() and p.suffix not in ['.pt','.npz','.pkl','.sqlite']
        assert p.stat().st_size<20000000
    dest.write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in files))
    check_archive()
if __name__=='__main__':
    main()
