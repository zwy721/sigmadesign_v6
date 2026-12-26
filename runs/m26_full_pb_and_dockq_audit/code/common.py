import os, sys, hashlib, json, csv, math, time
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache

assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and __debug__
R = Path(__file__).resolve().parents[1]
D = R.parent
W = R / ".work"
S = D / "m2_smonly_ctrl"
M = D / "m25_surgical_polish"
N = D / "m26_pepeditor_v3_mpnn_esm2"
P = D / "p5_peptide_only_3gpu_showdown"
C = Path("/data2/zhouwanyao/cache/sigmadesign_v6/v6_5_official100_denovo/scoring")
available = sorted(os.sched_getaffinity(0))[:32]
os.sched_setaffinity(0, available)


def hook(event, args):
    if event not in ("open", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.symlink", "os.link"):
        return
    for name in args[: 2 if event in ("os.rename", "os.symlink", "os.link") else 1]:
        if not isinstance(name, (str, bytes)):
            continue
        p = Path(os.path.abspath(os.fsdecode(name)))
        if event != "open" or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            if str(p) not in ("/dev/null", "/dev/urandom") and str(p).startswith(("/home/", "/data")):
                assert p.is_relative_to(R), p
        if str(p).startswith("/data") or p.is_relative_to(D):
            assert p.suffix not in (".pdbqt", ".sdf", ".mol2") or p.is_relative_to(W), p
            if "official100" in str(p) or p.is_relative_to(C):
                if p.suffix == ".pdb":
                    assert p.is_relative_to(C) and p.name == "protein.pdb"
            if p.suffix in (".pt", ".pth", ".ckpt"):
                assert p.parent == P / ".work/blind", p


sys.addaudithook(hook)
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def fixed(p, h):
    assert p.is_file() and sha(p) == h, (p, h)
    return p


@lru_cache(None)
def hashes(root):
    return {
        str(Path(k)): v
        for v, k in (
            line.split(None, 1)
            for line in (root / "ARTIFACTS.sha256").read_text().splitlines()
            if line.strip()
        )
    }


def pin(root, f):
    return fixed(root / f, hashes(root)[f])


def dump(p, data):
    tmp = p.with_suffix(".tmp" + str(os.getpid()))
    tmp.write_text(
        data
        if isinstance(data, str)
        else json.dumps(data, ensure_ascii=False, allow_nan=False, default=lambda a: a.item(), indent=1)
        + "\n"
    )
    tmp.replace(p)


def table(p, rows):
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    dump(p, buf.getvalue())


def stats(a):
    v = np.array([x for x in a if x is not None])
    return (float(np.mean(v)), float(np.median(v))) if len(v) else (None, None)
