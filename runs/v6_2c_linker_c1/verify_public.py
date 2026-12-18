"""Validate the public C1 archive with the Python standard library."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHT = "142923a0f16ded409570e6f07aec83a2ce2134875d444923fa37c1bf49ee0e0e"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(ok, where):
    if not ok:
        raise ValueError("Verification failed for " + str(where))


def verify_files():
    checked = {}
    for line in (ROOT / "ARTIFACTS.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        check(name not in checked and path.resolve().is_relative_to(ROOT), name)
        check(path.is_file() and not path.is_symlink(), name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
        checked[name] = digest
    for name, info in read("PUBLICATION.json")["changed"].items():
        check(checked[name] == info["published_sha256"], name)
    check(checked["best_linker_c1.pt"] == WEIGHT, "checkpoint")
    return len(checked)


def verify_validation(results, cfg, post):
    history = read("VALIDATION.json")
    check(history == results["validation"], "validation history")
    check(len(history) == post["validation_rounds"] == 18, "rounds")
    for key, data in read("DIAGNOSTICS.json").items():
        check(results[key] == data, key)
    check(post["training_steps"] == {"1": 24000, "2": 20000}, "training steps")
    check([s["best_step"] for s in results["stages"]] == [21000, 16000], "best steps")
    check(results["stages"][1]["sha256"] == WEIGHT, "selected weights")
    for key, n in (("c", 5197), ("g", 1000)):
        ids = cfg["validation_ids"][key]
        check(len(ids) == len(set(ids)) == n, key)
    for stage in (1, 2):
        spec = cfg["stages"][stage - 1]
        actual = results["stages"][stage - 1]
        check(spec["steps"] == actual["steps"] == post["training_steps"][str(stage)], stage)
        rows = [v for v in history if v["stage"] == stage]
        steps = range(spec["interval"], spec["steps"] + 1, spec["interval"])
        check([v["step"] for v in rows] == list(steps), stage)
        for v in rows:
            for source in (("g",) if stage == 1 else ("g", "c")):
                for t in ("0.05", "0.30"):
                    groups = v["metrics"][source][t]
                    n = groups["all"]["count"]
                    unseen = groups["unseen"]["count"]
                    check((n, unseen) == ((5197, 2383) if source == "c" else (1000, 379)), source)
                    check(n == groups["seen"]["count"] + unseen, "scaffolds")
                    check(n == sum(groups[k]["count"] for k in ("2-3", "4-6", "7+")), "fragments")
            m = v["metrics"][spec["selection"]]["0.05"]["unseen"]
            score = (m["pr_auc"] + m["tree"] + m["top1"]) / 3
            check(math.isclose(score, v["score"], rel_tol=1e-10), "selection score")
        best = max(rows, key=lambda v: v["score"])
        check((best["step"], best["score"]) == (actual["best_step"], actual["best_score"]), stage)
    for t in ("0.05", "0.30"):
        check(best["metrics"]["c"][t] == results["comparison"][t]["C1"]
              == results["ablation"][t]["normal"], t)
        check(len(results["thresholds"][t]["points"]) == 13, "threshold scan")


def verify_pairs(results, cfg, post):
    panel = cfg["sampler"]["ids"]
    check(len(panel) == len(set(panel)) == 32, "panel")
    check(set(panel) <= set(cfg["validation_ids"]["c"]), "CD validation panel")
    check(results["sampling_recovery"]["original_C0_reproduced"] == 32, "recovery")
    samples = results["sampling"]
    keys = ("connected", "physical", "success", "topology")
    for model in ("C0", "C1"):
        rows = samples[model]["rows"]
        check([r["id"] for r in rows] == panel, model)
        check({r["stratum"] for r in rows} == {"2-3", "4-6", "7+"}, "strata")
        for r in rows:
            check(r["steps"] == 17 and r["W1_steps"] in (0, 9) and r["seed"] == 14317, r["id"])
            check(r["topology"] == (r["ref_smiles_sha256"] == r["output_smiles_sha256"]), r["id"])
            check(all(r[k] in (0, 1) for k in keys), r["id"])
        stats = post["trajectories"][model]
        check(sum(r["W1_steps"] == 9 for r in rows) == stats["W1"], model)
        check(sum(r["adopted"] for r in rows) == stats["adopted"], model)
        for key in keys:
            count = sum(r[key] for r in rows)
            check(count / len(rows) == samples[model]["rates"][key], key)
            check(count == post["paired"][key][model], key)
    pairs = list(zip(samples["C0"]["rows"], samples["C1"]["rows"]))
    for a, b in pairs:
        check(all(a[k] == b[k] for k in ("id", "n", "seed", "prior", "ref_smiles_sha256")), a["id"])
    for key in keys:
        check(sum(a[key] > b[key] for a, b in pairs) == post["paired"][key]["C0_only"], key)
        check(sum(a[key] < b[key] for a, b in pairs) == post["paired"][key]["C1_only"], key)


def main():
    count = verify_files()
    check((ROOT / "EXIT_CODE").read_text().strip() == "0", "exit code")
    check(read("STATE.json")["phase"] == "complete", "state")
    tests = read("UNIT_TESTS.json")
    check(tests["passed"] and tests["frozen_gradients"] == 0, "gates")
    cfg, results, post = read("CONFIG.json"), read("RESULTS_C1.json"), read("POSTFLIGHT.json")
    check(post["passed"] and post == results["postflight"], "postflight")
    verify_validation(results, cfg, post)
    verify_pairs(results, cfg, post)
    print(f"OK: {count} file hashes, 18 validation rounds, 32 paired 3D samples.")


if __name__ == "__main__":
    main()
