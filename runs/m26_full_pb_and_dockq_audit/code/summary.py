from common import *
import itertools
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from functools import lru_cache

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


@lru_cache(None)
def fp(s):
    return fpgen.GetFingerprint(Chem.MolFromSmiles(s))


def describe_pep():
    data = read(W / "pep_metrics.json")
    tests = read(R / "PEP_PREFLIGHT.json")
    out = []
    native = [r for r in data if r["task"] == "native"]
    gen = [r for r in data if r["task"] == "denovo"]

    def agg(rows, task, arm, condition, scope):
        assert rows
        x = dict(
            task=task,
            model=arm,
            panel=condition,
            subset=scope,
            n=len(rows),
            cases=len(set(v["id"] for v in rows)),
        )
        for k in [
            "CA_RMSD",
            "CA_L_RMSD",
            "BB_LRMSD",
            "iRMSD",
            "f_nat",
            "f_nat_bb",
            "DockQ",
            "all_heavy_rmsd",
        ]:
            v = [r.get(k) for r in rows if r.get(k) != None]
            x[k + "_mean"], x[k + "_median"] = stats(v)
            if k == "f_nat_bb":
                x[k + "_n"] = len(v)
        for k in ["CA_lt2", "CA_lt4", "acceptable", "medium", "high", "rev_polarity", "bond_outlier"]:
            if k in rows[0]:
                x[k + "_n"] = sum(r[k] for r in rows)
                x[k + "_rate"] = x[k + "_n"] / len(rows)
        out.append(x)

    win = read(pin(P, "DECISION_LOCK.json"))["winner"]
    for name, lo, hi, n in [
        ("4-6", 4, 6, 21),
        ("7-9", 7, 9, 12),
        ("10-12", 10, 12, 15),
        ("All48", 4, 12, 48),
    ]:
        for arm in ["U1", "P3_EMA", "P4_EMA", win, win + "_32"] + (["M25"] if name == "4-6" else []):
            rows = [v for v in native if v["model"] == arm and v["src"] == "LNR" and lo <= v["L"] <= hi]
            assert len(rows) == n * (1 if arm.endswith("_32") else 3)
            agg(rows, "native", arm, name, "all")
            if arm == win:
                agg([r for r in rows if r["seed"] == 642031], "native", arm, name, "seed642031")
    cp = [v for v in native if v["src"] == "CPSea"]
    assert len(cp) == 57
    agg(cp, "native", "M25", "CPSea_short", "all")
    for a in ("M25", "V3a", "V3b"):
        for mode in ["II_NN", "II_A3Pep"][: 1 if a == "V3b" else 2]:
            for best in (False, True):
                subset = [
                    v for v in gen if v["model"] == a and v["mode"] == mode and (not best or v["best3"])
                ]
                assert len(subset) == (21 if best else 63) and len({v["id"] for v in subset}) == 21
                k = ("Best3_" + mode.replace("_", "")) if best else mode
                agg(subset, "denovo", a, k, "all")
                agg([v for v in subset if v["success"]], "denovo", a, k, "success")
    table(R / "PEP_DOCKQ_SUMMARY.csv", out)
    table(R / "PEP_BOND_FLAGS.csv", [x for x in gen if x["anomalies"]])
    ginfo = {
        key: [min(x[key + "_min"] for x in gen), max(x[key + "_max"] for x in gen)]
        for key in ["N_CA", "CA_C", "C_O", "C_N"]
    }
    return dict(
        summary=out,
        quality=tests,
        ranges=ginfo,
        flags=sum(v["bond_outlier"] for v in gen),
        flags_passed=sum(v["bond_outlier"] * v["success"] for v in gen),
        winner=win,
    )


def panels():
    c = read(pin(S, "SEAL_CONFIG.json"))["panels"]
    s = {
        "All100": c["all"],
        "missing23": c["missing23"],
        "strict37": c["strict"],
        "excl24": [i for i in range(100) if i != 24],
    }
    assert list(map(len, s.values())) == [100, 23, 37, 99]
    return s


def alternate_energy(job):
    from pb import bust
    i, _, digest = job
    dest = W / f"addHs_{i}_{digest}.json"
    if not dest.exists():
        dump(dest,bust(job,hyd=True))
    return read(dest)


def diagnose_energy_keys(jobs, unavailable):
    """Compare the inputs to PB's deterministic reference ensemble, without replacing any PB result."""
    from posebusters import PoseBusters
    from posebusters.tools.loading import safe_supply_mols
    from posebusters.modules.energy_ratio import add_hydrogens_with_uff_positions, get_inchi
    loading = PoseBusters(config="dock").config["loading"]["mol_pred"]
    log = (W / "full.log").read_text()
    tmp = W / "energy_input.sdf"
    def key_for(m):
        with Chem.SDWriter(str(tmp)) as writer:
            writer.write(m)
        mol, = safe_supply_mols(tmp, **loading)
        Chem.SanitizeMol(mol)
        modified, _, _ = add_hydrogens_with_uff_positions(mol)
        return get_inchi(modified, inchi_strict=False)

    result = []
    for key in unavailable:
        _, path, digest = jobs[key]
        m = Chem.Mol(fixed(Path(path), digest).read_bytes())
        heavy = key_for(m)
        hydrogenated = key_for(Chem.AddHs(m, addCoords=True))
        result.append(dict(key=key, same_ensemble_key=heavy == hydrogenated,
                           logged_embed_failure=f"{heavy}: Failed to generate conformations." in log,
                           inchi_digest=hashlib.sha256(heavy.encode()).hexdigest()))
    changed = [r for r in result if not r["same_ensemble_key"]]
    if changed:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(min(2,len(available))) as pool:
            for row, out in zip(changed,pool.map(alternate_energy,[jobs[r["key"]] for r in changed])):
                row["addHs"] = out
    return result


def inventory():
    doc = read(R / "PREFLIGHT_PB.json")
    assert doc["passed"] and len(doc["examples"]) == 10
    # Full report has string-valued element labels, and fields entirely NA if no cofactors.
    all_cols = set().union(*(r["heavy"].keys() for r in doc["examples"]))
    doc["extra_bool"] = sorted(set(doc["bool_columns"]) - set(doc["checks"]))
    aux = all_cols - set(doc["bool_columns"])
    doc["element_columns"] = sorted(k for k in aux if "_element_" in k)
    doc["na_only_clash_flags"] = sorted(k for k in aux if k.startswith("most_extreme_clash_"))
    doc["numeric_columns"] = sorted(aux - set(doc["element_columns"]) - set(doc["na_only_clash_flags"]))
    doc["literal_all_bool"] = [
        all(r["heavy"].get(c) is True for c in doc["bool_columns"]) for r in doc["examples"]
    ]
    doc["null_binary"] = sum(doc["missing"]["heavy"].get(c, 0) for c in doc["checks"])
    doc["missing_reason"] = (
        "No reference ligand, empty cofactor/water subsets or no matching ring/bond group. See module-wise outputs."
    )
    dump(R / "PREFLIGHT_PB.json", doc)
    inputs = read(fixed(W / "inputs.json", doc["inputs_sha"]))
    assert len(inputs["proteins"]) == 100
    for i, h in inputs["proteins"].items():
        fixed(C / f"P{int(i):03}/protein.pdb", h)
    complete = read(W / "pb_complete.json")
    assert complete["inputs_sha"] == doc["inputs_sha"]
    assert complete["n"] == len(inputs["jobs"]) == 8040
    raw = {key: read(W / "pb" / (key + ".json")) for key in inputs["jobs"]}
    for x in doc["examples"]:
        q = raw[x["key"]]
        assert q["results"] == {k: x["heavy"][k] for k in doc["checks"]}
        assert abs(q["energy"] - x["heavy"]["energy_ratio"]) < 1.0e-6
    refs = {(r["arm"], int(r["slot"])): r for r in csv.DictReader(pin(S, "SLOTS.csv").open())}
    records = defaultdict(dict)
    errors = Counter()
    use = []
    for d in inputs["slots"]:
        a, s, k = d["arm"], d["slot"], d["key"]
        src = refs[a, s]
        q = raw[k]
        assert int(float(src["success"])) == 1 and q["key"] == k and d["id"] == s // 10
        t = q["core"]
        assert len(t) == 8
        for m, val in t.items():
            if val != int(float(src[m])):
                errors[m] += 1
        core = int(
            all(t[m] for m in ["stereo_ok", "valence_ok", "sanitize_ok"])
            and not any(
                t[m] for m in ["bad_angles", "bad_bonds", "hard_protein", "hard_intra", "pb_clashes"]
            )
        )
        assert core == int(float(src["PB_joint"])), (a, s, core, src["PB_joint"])
        b = q["results"]
        assert list(b) == doc["checks"]

        def ok(keys):
            return int(all(b[c] is True for c in keys))

        j = dict(
            **d,
            seed=int(src["seed"]),
            core8=core,
            full=ok(doc["checks"]),
            intra=ok(doc["intra"]),
            inter=ok(doc["inter"]),
            loaded=ok(["mol_pred_loaded", "mol_cond_loaded"]),
            energy_ratio=q["energy"],
            heavy=q["heavy"],
            SA=q["SA"],
            SA_norm=q["SA_norm"],
            QED=q["QED"],
            smiles=q["smiles"],
            **b,
            **t,
        )
        assert j["loaded"] == 1 and j["full"] == j["intra"] * j["inter"]
        assert s not in records[a]
        records[a][s] = j
        use.append(j)
    assert not errors, errors
    assert len(records) == 13 and len(use) == 10574
    table(R / "PB_SLOTS.csv", [{k: v for k, v in r.items() if k != "smiles"} for r in use])
    archive = read(pin(S, "SUMMARY.json"))["panels"]
    for arm, root in [("M25", D / "m25_official100_seal"), ("Ctrl", S)]:
        hist = read(pin(root, "GEOMETRY.json"))["panels"]
        for panel, byarm in hist.items():
            for a, detail in byarm.items():
                geom = detail["geometry"]
                ids = set(archive[panel]["ids"])
                rows = [v for v in records[a].values() if v["id"] in ids]
                assert (
                    len(rows) == detail["passed"]
                    and sum(v["core8"] for v in rows) == geom["geometry_joint_pass"]
                )
                for m in raw[rows[0]["key"]]["core"]:
                    vals = [raw[r["key"]]["core"][m] for r in rows]
                    assert geom[m] == sum(bool(y) for y in vals)
                    if m + "_events" in geom:
                        assert geom[m + "_events"] == sum(vals)
    # Audit all actual boolean-valued columns separately, including inverse-polarity auxiliary fields.
    assert all(q["extra"]["mol_true_loaded"] is False for q in raw.values())
    complete["energy_unavailable"] = sum(q["energy"] is None for q in raw.values())
    complete["energy_diagnostics"] = diagnose_energy_keys(
        inputs["jobs"], [k for k, q in raw.items() if q["energy"] is None]
    )
    complete["uff_warning_lines"] = (
        (W / "full.log").read_text().count("UFFTYPER: Unrecognized atom type")
    )
    return doc, records, complete, inputs["proteins"]


def mean(r, k):
    return float(np.mean([v[k] for v in r]))


def pb_summary():
    doc, records, complete, proteins = inventory()
    summaries = []
    checks = []
    ci = []
    armorder = ["v7-final"] + [
        f"{p}_{a}_{m}_D2" for p in ("B", "C") for m in ("NN", "A3") for a in ("U1", "Ctrl", "M25")
    ]
    for panel, ids in panels().items():
        n = len(ids)
        draws = np.random.default_rng(642011).integers(0, n, (2000, n))
        curves = {}
        for arm in armorder:
            groups = [
                [records[arm][s] for s in range(i * 10, i * 10 + 10) if s in records[arm]] for i in ids
            ]
            passed = [r for g in groups for r in g]
            N = len(passed)
            counts = np.array([len(g) for g in groups])
            good = np.array([sum(t["full"] for t in g) for g in groups])
            nb = counts[draws].sum(1)
            gs = good[draws].sum(1)
            assert min(nb) > 0
            x = dict(
                panel=panel,
                arm=arm,
                n=10 * n,
                passed=N,
                full_n=int(good.sum()),
                pass_rate=N / (10 * n),
                full_passed=good.sum() / N,
                full_all=good.sum() / (10 * n),
                intra=mean(passed, "intra"),
                inter=mean(passed, "inter"),
                core8=mean(passed, "core8"),
                core8_n=sum(t["core8"] for t in passed),
            )
            for metric in ("full_passed", "full_all"):
                b = gs / (nb if metric == "full_passed" else 10 * n)
                curves[arm, metric] = (x[metric], b)
                x[metric + "_lo"], x[metric + "_hi"] = np.quantile(b, [0.025, 0.975])
            for col in ("heavy", "QED", "SA", "SA_norm"):
                x[col + "_mean"], x[col + "_median"] = stats([v[col] for v in passed])
            div = [
                float(
                    np.mean(
                        [
                            1 - DataStructs.TanimotoSimilarity(fp(a["smiles"]), fp(b["smiles"]))
                            for a, b in itertools.combinations(g, 2)
                        ]
                    )
                )
                for g in groups
                if len(g) >= 2
            ]
            x["diversity"] = float(np.mean(div))
            x["diversity_pockets"] = len(div)
            energy = [r["energy_ratio"] for r in passed if isinstance(r["energy_ratio"], (int, float))]
            x["energy_n"] = len(energy)
            x["indeterminate_only"] = sum(
                not r["full"] and all(r[k] is not False for k in doc["checks"]) for r in passed
            )
            x["full_passed_upper_if_missing_pass"] = (x["full_n"] + x["indeterminate_only"]) / N
            x["energy_median"], x["energy_p90"] = np.quantile(energy, [0.5, 0.9])
            summaries.append(x)
            for name in doc["checks"]:
                ok = sum(r[name] is True for r in passed)
                na = sum(r[name] is None for r in passed)
                checks.append(
                    dict(
                        panel=panel,
                        arm=arm,
                        check=name,
                        passed_generation=N,
                        passed=ok,
                        failed=N - ok - na,
                        missing=na,
                        pass_rate=ok / N,
                        only_failure=sum(
                            r[name] is False and sum(r[t] is not True for t in doc["checks"]) == 1
                            for r in passed
                        ),
                    )
                )
        for a in armorder:
            if "_M25_" not in a:
                continue
            for z in ("U1", "Ctrl", "v7-final"):
                b = a.replace("_M25_", f"_{z}_") if z != "v7-final" else z
                for k in ("full_passed", "full_all"):
                    l, dl = curves[a, k]
                    r, dr = curves[b, k]
                    lo, hi = np.quantile(dl - dr, [0.025, 0.975])
                    ci.append(
                        dict(
                            panel=panel,
                            arm=a,
                            reference=b,
                            metric=k,
                            estimate=l,
                            baseline=r,
                            delta=l - r,
                            lo=lo,
                            hi=hi,
                            significant=int(lo > 0 or hi < 0),
                            draws=2000,
                            seed=642011,
                        )
                    )
    table(R / "PB_ARM_SUMMARY.csv", summaries)
    table(R / "PB_PER_CHECK.csv", checks)
    table(R / "PB_PAIRED_CI.csv", ci)
    return dict(
        summary=summaries,
        checks=checks,
        ci=ci,
        config_checks=doc["checks"],
        preflight=doc,
        workers=complete,
        protein_pdb_sha256=proteins,
        panels=panels(),
        generation_passed=10574,
        unique=8040,
        core_mismatches=0,
    )


if __name__ == "__main__":
    describe_pep()
