from common import *
from rdkit import Chem, rdBase
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer
from posebusters import PoseBusters
import multiprocessing as mp, importlib.metadata as meta, pandas as pd

PB = PoseBusters(config="dock")
assert meta.version("posebusters") == "0.6.5"
checks = []
inter = []
for mod in PB.config["modules"]:
    if mod["function"] == "energy_ratio":
        mod["parameters"]["num_threads"] = 1
    for k in mod["chosen_binary_test_output"]:
        name = mod["rename_outputs"][k].lower().replace(" ", "_")
        checks.append(name)
        if mod["function"] in ("intermolecular_distance", "volume_overlap"):
            inter.append(name)
PB._initialize_modules()
cfg = read(pin(S, "SEAL_CONFIG.json"))


def protein(i):
    return C / f"P{i:03d}/protein.pdb"


def collect():
    boxes = read(pin(D / "v6_6b_official100_prot_repulsion", "VINA_INPUTS.json"))["boxes"]
    hashes0 = {}
    for i in range(100):
        h = boxes[str(i)]["protein"]["prepared_pdb_sha"]
        fixed(protein(i), h)
        hashes0[i] = h
    armrows = {(r["arm"], int(r["slot"])): r for r in csv.DictReader(pin(S, "SLOTS.csv").open())}
    out = {}
    slots = []

    def add(a, s, h, p):
        i = s // 10
        r = armrows[a, s]
        assert (
            int(r["id"]) == i
            and int(r["seed"]) == cfg["seeds"][s % 10]
            and int(float(r["success"])) == 1
            and (not r["world_sha256"] or r["world_sha256"] == h)
        )
        fixed(p, h)
        key = f"{i:03d}_{h}"
        out.setdefault(key, (i, str(p), h))
        slots.append(dict(arm=a, slot=s, id=i, key=key))

    for root in (D / "m25_official100_seal", S, D / "u1_official100_seal"):
        base = root / (".work/seal" if root == S else ".work")
        lock = read(pin(root, "GENERATION_LOCK.json"))
        assert len(lock["slots"]) == 4000
        for row in lock["slots"]:
            a, s = row["arm"], row["slot"]
            panel, model, mode, _ = a.split("_")
            assert row["D2"]["success"] == int(armrows[a, s]["success"])
            if not row["D2"]["success"]:
                continue
            v = read(fixed(base / panel / f"{s:04d}" / (mode + ".json"), row["decision_sha"]))[
                "results"
            ]["D2"]
            f = v["files"]["full"]
            path = base / f["path"]
            assert f["sha256"] == row["D2"]["world_sha256"] and v["output"]["success"] == 1
            assert path.resolve().is_relative_to(base) and path.suffix == ".rdmol"
            add(a, s, f["sha256"], path)
    old = read(pin(S, "V7_REPLAY.json"))["verified"]
    assert len(old) == 871
    for s, h in old.items():
        add("v7-final", int(s), h, S / ".work/seal/pb_v7" / (h + ".rdmol"))
    assert (
        len(set((r["arm"], r["slot"]) for r in slots))
        == len(slots)
        == sum(int(float(r["success"])) for r in armrows.values())
    )
    print("Verified", len(slots), "slots", len(out), "unique")
    dump(W / "inputs.json", dict(jobs=out, slots=slots, proteins=hashes0))
    return out, slots


def bust(job, hyd=False):
    i, p, h = job
    m = Chem.Mol(fixed(Path(p), h).read_bytes())
    assert m.GetNumAtoms() == m.GetNumHeavyAtoms() and m.GetNumConformers() == 1
    if hyd:
        m = Chem.AddHs(m, addCoords=True)
    sdf = W / f"temp_{os.getpid()}.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        w.write(m)
    df = PB.bust(sdf, None, protein(i), full_report=True)
    assert len(df) == 1 and list(df.columns[: len(checks)]) == checks, df.columns
    r = df.iloc[0]

    def norm(x):
        if pd.isna(x):
            return None
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        return float(x) if isinstance(x, (float, int, np.number)) and np.isfinite(x) else str(x)

    return {k: norm(v) for k, v in r.items()}


def preflight():
    jobs, slots = collect()
    samples = []
    for j, i in enumerate([0, 3, 24, 1, 17, 39, 51, 67, 82, 99]):
        a = ["B_M25_NN_D2", "C_M25_A3_D2", "v7-final", "C_Ctrl_NN_D2", "B_U1_A3_D2"][j % 5]
        r = next(r for r in slots if r["id"] == i and r["arm"] == a)
        hv, hh = [bust(jobs[r["key"]], t) for t in (False, True)]
        samples.append(dict(**r, heavy=hv, addHs=hh, different=[k for k in checks if hv[k] != hh[k]]))
        print(i, r["key"], samples[-1]["different"])
    cols = {k for r in samples for k in r["heavy"]}
    booleans = sorted(k for k in cols if any(type(r["heavy"].get(k)) == bool for r in samples))
    doc = dict(
        posebusters=meta.version("posebusters"),
        rdkit=rdBase.rdkitVersion,
        mode="dock",
        num_threads=1,
        checks=checks,
        count=len(checks),
        inter=inter,
        intra=[k for k in checks if k not in inter and k != "mol_cond_loaded"],
        bool_columns=booleans,
        numeric_columns=sorted(cols - set(booleans)),
        missing={
            arm: Counter(k for r in samples for k in cols if r[arm].get(k) == None)
            for arm in ["heavy", "addHs"]
        },
        changed=Counter(k for r in samples for k in r["different"]),
        examples=samples,
        receptor_count=100,
        inputs_sha=sha(W / "inputs.json"),
        passed=all(type(r["heavy"][k]) == bool for r in samples for k in checks),
    )
    dump(R / "PREFLIGHT_PB.json", doc)
    assert doc["passed"], doc["missing"]


if __name__ == "__main__" and sys.argv[1] == "preflight":
    preflight()


@lru_cache(8)
def pocket(i):
    h = cfg["pockets"][i]["pocket"]
    f = fixed(S / ".work/seal/protein" / (h + ".npz"), cfg["protein_npz"][h])
    with np.load(f, allow_pickle=False) as z:
        return z["origin"], z["axes"].astype(float), z["g_pos"]


def core(job):
    from posebusters.modules.distance_geometry import check_geometry
    from posebusters.modules.sanity import check_chemistry_using_rdkit

    i, p, h = job
    raw = Chem.Mol(Path(p).read_bytes())
    m = Chem.Mol(raw)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(m)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    Chem.AssignStereochemistry(m, force=True, cleanIt=True)
    san = check_chemistry_using_rdkit(m)["results"]
    geom = check_geometry(
        Chem.Mol(m),
        threshold_bad_bond_length=0.25,
        threshold_bad_angle=0.25,
        threshold_clash=0.30,
        bound_matrix_params=dict(
            set15bounds=True, scaleVDW=True, doTriangleSmoothing=True, useMacrocycle14config=False
        ),
        ignore_hydrogens=True,
        sanitize=True,
    )["results"]
    origin, axes, prot = pocket(i)
    xyz = ((m.GetConformer().GetPositions() - origin) @ np.linalg.inv(axes.T)).astype("f4")
    pairs = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    mask = np.triu(Chem.GetAdjacencyMatrix(m) == 0, 1)
    parts = dict(
        bad_bonds=int(geom["number_short_outlier_bonds"] + geom["number_long_outlier_bonds"]),
        bad_angles=int(geom["number_outlier_angles"]),
        pb_clashes=int(geom["number_clashes"]),
        hard_intra=int(((pairs < 1.6) & mask).sum()),
        hard_protein=int((np.linalg.norm(xyz[:, None] - prot[None, :], axis=2) < 1.5).sum()),
        valence_ok=int(san["passes_valence_checks"]),
        sanitize_ok=int(san["passes_rdkit_sanity_checks"]),
        stereo_ok=int(Chem.MolToSmiles(raw) == Chem.MolToSmiles(m)),
    )
    sa = float(sascorer.calculateScore(m))
    return dict(
        core=parts,
        heavy=m.GetNumHeavyAtoms(),
        SA=sa,
        SA_norm=(10 - sa) / 9,
        QED=float(QED.qed(m)),
        smiles=Chem.MolToSmiles(m, isomericSmiles=False),
    )


def calculate(item):
    key, job = item
    f = W / "pb" / (key + ".json")
    if not f.exists():
        out = bust(job)
        dump(
            f,
            dict(
                key=key,
                results={k: out[k] for k in checks},
                energy=out["energy_ratio"],
                extra={k: v for k, v in out.items() if isinstance(v, bool) and k not in checks},
                **core(job),
            ),
        )
    result = read(f)
    assert result["key"] == key
    return [k for k, v in result["results"].items() if not isinstance(v, bool)]


def full():
    q = read(R / "PREFLIGHT_PB.json")
    assert q["passed"] and q["checks"] == checks
    inputs = read(fixed(W / "inputs.json", q["inputs_sha"]))
    for i, h in inputs["proteins"].items():
        fixed(protein(int(i)), h)
    (W / "pb").mkdir(exist_ok=True)
    jobs = inputs["jobs"]
    sascorer.readFragmentScores()
    todo = sorted(jobs.items(), key=lambda t: -Path(t[1][1]).stat().st_size)
    n = max(1, len(available) - 3)
    start = time.time()
    print("workers", n, "cores", len(available), "jobs", len(jobs))
    failures = Counter()
    with mp.get_context("fork").Pool(n, maxtasksperchild=120) as pp:
        for j, r in enumerate(pp.imap_unordered(calculate, todo), 1):
            failures.update(r)
            if j % 100 == 0 or j == len(jobs):
                print(j, round(time.time() - start), failures)
    dump(
        W / "pb_complete.json",
        dict(n=j, workers=n, missing=failures, seconds=time.time() - start, inputs_sha=q["inputs_sha"]),
    )


if __name__ == "__main__" and sys.argv[1] == "full":
    full()
