"""Post-process sealed world coordinates. No neural network or pose optimization."""

from common import *
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from rdkit import Chem

AA = (
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL M3L HYP SEP".split()
)
BB = ["N", "CA", "C", "O"]
P0 = P / ".work"
audit = read(pin(P, "SPLIT_AUDIT.json"))
panels = audit["panels"]
records = read(fixed(P0 / "blind/records.json", audit["blind_digest"]))
d5 = pin(P, "DECISION_LOCK.json")
winner = read(d5)["winner"]
lock5 = read(P0 / "replay/lock.json")
assert lock5["decision"] == sha(d5)
graphs = read(fixed(P0 / "blind/meta.json", lock5["inputs"]))


def parse(text):
    # Identical altloc, model, atom filtering and deduplication as P0.
    atoms = {}
    for l in text.splitlines():
        if l.startswith("ENDMDL"):
            break
        if not l.startswith(("ATOM  ", "HETATM")) or l[16] not in " A":
            continue
        atom = l[12:16].strip()
        if (l[76:78].strip() or atom.strip("0123456789")[0]) in ("H", "D"):
            continue
        atoms.setdefault((l[17:27], atom), l)
    return list(atoms.values())


def coords(lines):
    return np.array([[float(l[k : k + 8]) for k in (30, 38, 46)] for l in lines])


def rms(x, y):
    assert x.shape == y.shape and len(x)
    return float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))


def fit(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    u, _, v = np.linalg.svd(x.T @ y)
    a = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    return rms(x @ a, y)


def groups(lines):
    d = defaultdict(dict)
    for i, l in enumerate(lines):
        d[l[17:27]][l[12:16].strip()] = i
    return list(d.values())


def contacts(distance, rec, lig, cut=5.0, bb=False):
    def labels(groups, n):
        out = np.full(n, -1)
        for i, g in enumerate(groups):
            for name, j in g.items():
                if not bb or name in BB:
                    out[j] = i
        return out

    a, b = np.nonzero(distance < cut)
    i, j = labels(rec, len(distance))[a], labels(lig, distance.shape[1])[b]
    return {(int(v), int(w)) for v, w in zip(i, j) if min(v, w) >= 0}


def bbidx(groups):
    return np.array([[g[a] for a in BB] for g in groups], dtype=int)


@lru_cache(80)
def ref(k):
    src = records[k]
    _, dataset, path, pr, li, *_ = src["entry"]
    assert dataset in ("LNR", "CPSea") and k in panels["LNR_test"] + panels["CPSea_short"]
    atoms = parse(fixed(Path(path), src["sha256"]).read_text())
    pp = [l for l in atoms if l[21] in pr and l[17:20].strip() in AA]
    ll = [l for l in atoms if l[21] == li and l[17:20].strip() in AA + ["NME", "ACE", "NH2"]]
    whole = cdist(coords(pp), coords(ll))
    keep = {l[17:27] for l, t in zip(pp, whole.min(1)) if t <= 10}
    prot = [l for l in pp if l[17:27] in keep]
    rec = coords(prot)
    nat = coords(ll)
    gr = groups(prot)
    gl = [g for g in groups(ll) if ll[next(iter(g.values()))][17:20].strip() in AA]
    x = torch.load(fixed(P0 / "blind" / (k + ".pt"), graphs[k]), map_location="cpu", weights_only=False)
    assert (
        x.aa == len(gl)
        and x.key == k
        and len(rec) == x.P
        and len(nat) == x.N
        and np.max(abs(nat - x.xyz)) < 1e-4
    )
    world = (x.graph.ref_pos[: x.P].double() @ x.axes.double().T + x.origin.double()).numpy()
    err = rms(rec, world)
    assert err < 1e-4 and abs(rec - world).max() < 1e-4, (k, err)
    native = cdist(rec, nat)
    iface = contacts(native, gr, gl, 10)
    ids = sorted({i for i, j in iface})
    ii = sorted({j for i, j in iface})
    fixedbb = rec[[gr[i][a] for i in ids for a in BB if a in gr[i]]]
    nb = nat[bbidx(gl)]
    ct = contacts(native, gr, gl)
    ctbb = contacts(native, gr, gl, bb=True)
    assert len(ct) > 0 and len(ii) > 0 and len(fixedbb)
    return dict(
        rec=rec,
        nat=nat,
        gl=gl,
        gr=gr,
        nb=nb,
        iface=ii,
        rb=fixedbb,
        ct=ct,
        ctbb=ctbb,
        check=dict(
            receptor_rmsd=err,
            max_abs=float(abs(rec - world).max()),
            N_rec=len(rec),
            N_lig=len(nat),
            graph=graphs[k],
            pdb=src["sha256"],
            L=len(gl),
            rec_interface=len(ids),
            pep_interface=len(ii),
            missing_rec_bb=len(ids) * 4 - len(fixedbb),
            n_contacts=len(ct),
            n_contacts_bb=len(ctbb),
        ),
    )


def metrics(z, y, gl):
    nb = z["nb"]
    pb = y[bbidx(gl)]
    ca = rms(pb[:, 1], nb[:, 1])
    rev = rms(pb[::-1, 1], nb[:, 1])
    lr = rms(pb.reshape(-1, 3), nb.reshape(-1, 3))

    def interface(b):
        return np.concatenate([z["rb"], b[z["iface"]].reshape(-1, 3)])

    ir = fit(interface(pb), interface(nb))
    dist = cdist(z["rec"], y)

    def recall(native, bb=False):
        pairs = contacts(dist, z["gr"], gl, bb=bb)
        return len(native & pairs) / len(native) if native else None

    fn = recall(z["ct"])
    dq = (fn + 1 / (1 + (ir / 1.5) ** 2) + 1 / (1 + (lr / 8.5) ** 2)) / 3
    return dict(
        CA_RMSD=ca,
        CA_L_RMSD=fit(pb[:, 1], nb[:, 1]),
        BB_LRMSD=lr,
        iRMSD=ir,
        f_nat=fn,
        f_nat_bb=recall(z["ctbb"], True),
        DockQ=dq,
        reverse_CA=rev,
        rev_polarity=int(ca - rev > 1 and rev < 4.0),
        CA_lt2=int(ca < 2),
        CA_lt4=int(ca < 4),
        acceptable=int(dq >= 0.23),
        medium=int(dq >= 0.49),
        high=int(dq >= 0.80),
    )


def verify_other(z, y):
    # Recompute contacts residue by residue and fit via SciPy's proper rotations.
    pairs = []
    found = []
    for i, g in enumerate(z["gr"]):
        rec = z["rec"][list(g.values())]
        for j, h in enumerate(z["gl"]):
            indices = list(h.values())
            d = cdist(rec, z["nat"][indices]).min()
            if d < 10:
                pairs.append((i, j))
            if d < 5:
                found.append(cdist(rec, y[indices]).min() < 5)
    recbb = z["rec"][
        [g[a] for i, g in enumerate(z["gr"]) if i in {p[0] for p in pairs} for a in BB if a in g]
    ]
    ind = bbidx(z["gl"])

    def abc(v):
        m = np.vstack([recbb, v[ind[sorted({p[1] for p in pairs})]].reshape(-1, 3)])
        return m - m.mean(0)

    a, b = abc(y), abc(z["nat"])
    rot = Rotation.align_vectors(a, b)[0]
    i = rms(rot.apply(b), a)
    l = np.sqrt(np.mean(np.linalg.norm((y - z["nat"])[ind], axis=2) ** 2))
    return (np.mean(found) + 2.25 / (2.25 + i * i) + 72.25 / (72.25 + l * l)) / 3


def generated(m, seq):
    t = Chem.MolFromSequence(seq)

    def tags(m):
        return [
            (
                a.GetSymbol(),
                a.GetPDBResidueInfo().GetResidueNumber(),
                a.GetPDBResidueInfo().GetResidueName(),
                a.GetPDBResidueInfo().GetName(),
            )
            for a in m.GetAtoms()
        ]

    assert m.GetNumAtoms() == t.GetNumAtoms() == m.GetNumHeavyAtoms() and tags(m) == tags(t)
    assert np.array_equal(Chem.GetAdjacencyMatrix(t, useBO=True), Chem.GetAdjacencyMatrix(m, useBO=True))
    ids = [{} for _ in seq]
    for i, (_, r, _, a) in enumerate(tags(m)):
        ids[r - 1][a.strip()] = i
    y = m.GetConformer().GetPositions()
    p = y[bbidx(ids)]
    pairs = {
        "N_CA": (p[:, 0], p[:, 1]),
        "CA_C": (p[:, 1], p[:, 2]),
        "C_O": (p[:, 2], p[:, 3]),
        "C_N": (p[:-1, 2], p[1:, 0]),
    }
    # Independent plausibility screen. Never reject samples from the denominator.
    ranges = {"N_CA": (1.30, 1.65), "CA_C": (1.35, 1.70), "C_O": (1.10, 1.35), "C_N": (1.15, 1.55)}
    checks = {}
    errors = []
    for a, (left, right) in pairs.items():
        ds = np.linalg.norm(right - left, axis=-1)
        lo, hi = ranges[a]
        checks[a + "_min"] = float(ds.min())
        checks[a + "_max"] = float(ds.max())
        for i, d in enumerate(ds):
            if not lo <= d <= hi:
                errors.append(f"{a}@{i+1}={d:.5f}")
    assert 1.15 <= checks["C_N_min"] <= checks["C_N_max"] <= 1.55
    return y, ids, dict(**checks, anomalies="|".join(errors), bond_outlier=int(bool(errors)))


def dockq_probe():
    home = Path.home()
    dirs = set(
        [
            Path("/opt/miniforge3"),
            *Path("/opt/miniforge3/envs").glob("*"),
            home / "anaconda3",
            *(home / "anaconda3/envs").glob("*"),
            *(home / ".conda/envs").glob("*"),
        ]
    )
    env = home / ".conda/environments.txt"
    if env.exists():
        dirs.update(map(Path, env.read_text().splitlines()))
    packages = {}
    for p in sorted(dirs):
        if p.is_dir():
            packages[str(p)] = [
                str(g)
                for mask in (
                    "lib/python*/site-packages/[Dd]ock[Qq]*",
                    "bin/[Dd]ock[Qq]*",
                    "conda-meta/dockq*",
                )
                for g in p.glob(mask)
            ]
    return packages


def run():
    started = time.time()
    qc = {}
    qc["conda_scan"] = dockq_probe()
    qc["official_installed"] = any(qc["conda_scan"].values())
    print("conda", qc["conda_scan"])
    cache = W / "pep"
    cache.mkdir(exist_ok=True)
    data = []
    val = read(pin(N, "DECISION_LOCK.json"))
    assert val["frozen_unchanged"] and val["init"] == read(pin(M, "GENERATION_LOCK.json"))["checkpoint"]
    assert read(pin(N, "VALIDATION.json"))["test_dev_max_delta"] == 0.0
    frozen = read(pin(N, "FROZEN_TENSORS.json"))
    qc["m26_frozen"] = {k: len(v) for k, v in frozen.items()}
    qc["m26_init"] = val["init"]
    assert len(panels["LNR_test"]) == 48 and len(panels["CPSea_short"]) == 19
    refq = {}
    for k in panels["LNR_test"] + panels["CPSea_short"]:
        z = ref(k)
        refq[k] = z["check"]
        assert abs(metrics(z, z["nat"], z["gl"])["DockQ"] - 1.0) < 1.0e-9
    qc["reference"] = refq
    print("receptors", len(refq), max(x["receptor_rmsd"] for x in refq.values()))

    def append(z, d, y, gl):
        f = cache / ("_".join(str(d[k]) for k in ["model", "mode", "id", "seed"]) + ".json")
        if not f.exists():
            dump(f, dict(**d, **metrics(z, y, gl)))
        item = read(f)
        assert all(item[k] == v for k, v in d.items()), f
        data.append(item)

    done = read(P0 / "complete.json")
    assert done["decision"] == sha(d5)
    files = {}
    for i in (1, 2, 3):
        p = P0 / f"arm{i}/done.json"
        doc = read(p)
        fixed(p, done["arms"][doc["arm"]])
        files.update(doc["files"])
    eva = read(pin(P, "EVAL_P5.json"))
    prev = {(r[0], r[1], r[2]): r[4] for r in eva["rows"]}
    mlock = read(pin(M, "GENERATION_LOCK.json"))
    mfile = read(fixed(M / ".work/generation_lock.json", mlock["sha256"]))["files"]
    nlock = read(pin(N, "GENERATION_LOCK.json"))
    nfile = nlock["files"]
    picks = {"M25": read(pin(M, "BEST3_LOCK.json"))["picks"], **nlock["picks"]}

    def source(model, f):
        pins, root = (mfile, M) if model == "M25" else (nfile, N)
        return fixed(root / ".work" / f, pins[f])

    s25 = [
        x
        for x in map(json.loads, pin(M, "SLOTS_M25.jsonl").read_text().splitlines())
        if x["panel"] in ("2A", "3")
    ]
    s26 = [
        x
        for x in map(json.loads, pin(N, "SLOTS_M26.jsonl").read_text().splitlines())
        if x["panel"] == "3"
    ]
    docking = {(x["id"], x["seed"]): x for x in s25 if x["panel"] == "2A"}
    locked = {(x["id"], x["seed"]): x for i in range(3) for x in read(source("M25", f"dock_{i}.json"))}
    checks = []
    seeds = [642031, 742031, 842031]
    qc["P5_winner"] = winner
    for a in [winner, winner + "_32", "P4_EMA", "P3_EMA", "U1", "M25"]:
        keys = panels["LNR_test"] if a != "M25" else panels["LNR_4_6"] + panels["CPSea_short"]
        for k in keys:
            z = ref(k)
            for sd in (seeds[:1] if a.endswith("_32") else seeds):
                if a == "M25":
                    f = M / ".work/bench" / k / f"dock_{sd}.json"
                    old = docking[k, sd]["rmsd"]
                    assert read(f)["row"] == locked[k, sd]
                else:
                    name = f"{a}_{k}_{sd}.json"
                    f = fixed(P0 / "replay" / name, files[name])
                    old = prev[a, k, sd]
                row = read(f)
                assert (row["row"]["id"], row["row"]["seed"]) == (k, sd)
                y = np.array(row["world"])
                error = max(abs(rms(y, z["nat"]) - v) for v in [old, row["row"]["rmsd"]])
                assert error < 1e-6, (a, k, sd, error)
                d = dict(
                    task="native",
                    model=a,
                    mode="32" if a.endswith("_32") else "17",
                    id=k,
                    seed=sd,
                    L=len(z["gl"]),
                    src="LNR" if k in panels["LNR_test"] else "CPSea",
                    all_heavy_rmsd=rms(y, z["nat"]),
                    rmsd_error=error,
                    sha256=sha(f),
                )
                append(z, d, y, z["gl"])
                if k in panels["LNR_test"][:5] and a == winner and sd == seeds[0]:
                    other = verify_other(z, y)
                    err = abs(data[-1]["DockQ"] - other)
                    assert err < 1.0e-8
                    checks.append(dict(id=k, seed=sd, DockQ=other, difference=err))
        print(a, len(data))
    qc["independent_scipy"] = checks
    assert len(checks) == 5 and len(data) == 744
    for x in s25 + s26:
        if x["panel"] != "3" or x["pipe"] != "II":
            continue
        k, sd, mode, a = x["id"], x["seed"], x["mode"], x.get("arm", "M25")
        assert k in panels["LNR_4_6"]
        z = ref(k)
        name = f"bench/{k}/generated_{sd}.json" if a == "M25" else f"bench/{a}/{k}_{sd}.json"
        (row,) = [v for v in read(source(a, name)) if v["mode"] == mode and v["pipe"] == "II"]
        f = source(a, row["file"]["path"])
        assert (
            row["seq"] == x["seq"]
            and len(row["seq"]) == len(z["gl"])
            and sha(f) == row["file"]["sha256"]
        )
        y, ids, bonds = generated(Chem.Mol(f.read_bytes()), row["seq"])
        picked = picks[a]["II_" + mode][k] == sd
        assert bool(x["best3"]) == picked
        d = dict(
            task="denovo",
            model=a,
            mode="II_" + mode,
            id=k,
            seed=sd,
            L=len(ids),
            src="LNR",
            success=int(x["success"]),
            best3=int(picked),
            sha256=sha(f),
            **bonds,
        )
        append(z, d, y, ids)
    assert len(data) == 1059 and len({(r["id"], r["model"], r["mode"], r["seed"]) for r in data}) == 1059
    assert sum(d.get("best3", 0) for d in data) == 105
    qc.update(
        rows=len(data),
        generated=315,
        max_rmsd_delta=max(d.get("rmsd_error", 0.0) for d in data),
        stretched=sum(d.get("bond_outlier", 0) for d in data),
        verified_connectivity=315,
        elapsed=time.time() - started,
    )
    print("verified", qc["rows"], qc["stretched"], qc["max_rmsd_delta"])
    table(R / "PEP_DOCKQ_SLOTS.csv", data)
    dump(W / "pep_metrics.json", data)
    dump(R / "PEP_PREFLIGHT.json", qc)


if __name__ == "__main__":
    run()
