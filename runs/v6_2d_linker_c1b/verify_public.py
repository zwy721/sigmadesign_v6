"""Validate the public C1b archive with the Python standard library."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHT = "a76ee789530e4f3cfa327572efb805fba3bbf8cbbad9972be0332d51a20c5d9a"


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
    check(checked["best_linker_c1b.pt"] == WEIGHT, "checkpoint")
    return len(checked)


def verify_metrics(r, cfg, post):
    stage = r["stage2"]
    check(stage == read("STAGE2.json") == read("STATE.json")["detail"]["stage2"], "stage")
    check(stage["sha256"] == post["checkpoint_sha256"] == WEIGHT, "best weight")
    check(stage["steps"] == post["steps"] == 20000, "training steps")
    check((7 * stage["steps"] - stage["cd_drops"]) / (8 * stage["steps"])
          == stage["observed_pocket_fraction"], "pocket fraction")
    history = read("VALIDATION.json")
    check(history == r["validation"] and len(history) == post["validation_rounds"] == 10, "history")
    check([x["step"] for x in history] == list(range(2000, 20001, 2000)), "milestones")
    for x in history:
        for src, n, unseen in (("c", 5197, 2383), ("g", 1000, 379)):
            check(len(set(cfg["validation_ids"][src])) == n, src)
            for t in ("0.05", "0.30"):
                m = x["metrics"][src][t]
                check(m["all"]["count"] == n and m["unseen"]["count"] == unseen, t)
                check(m["seen"]["count"] + unseen == n, "scaffolds")
                check(sum(m[k]["count"] for k in ("2-3", "4-6", "7+")) == n, "fragments")
        m = x["metrics"]["c"]["0.05"]["unseen"]
        check(abs((m["pr_auc"] + m["tree"] + m["top1"]) / 3 - x["score"]) < 1e-12, x["step"])
    best = max(history, key=lambda x: x["score"])
    check(best["step"] == post["best_step"] == stage["best_step"] == 16000, "best step")
    check(best["score"] == stage["best_score"], "best score")
    check(all(v == r[k] for k, v in read("DIAGNOSTICS.json").items()), "diagnostics")
    check(r["replay_audit"] == read("REPLAY_AUDIT.json"), "replay")
    check(r["acceleration"] == read("acceleration/STATUS.json"), "handoff")
    diffs = []
    for t in ("0.05", "0.30"):
        comparison = r["comparison"][t]
        check(set(comparison) == {"C0", "C1", "C1b"}, t)
        check(comparison["C1b"] == r["ablation"][t]["normal"], "C1b ablation")
        check(comparison["C1"] == r["reference_ablation"][t]["normal"], "C1 ablation")
        for scope, record in best["metrics"]["c"][t].items():
            current = comparison["C1b"][scope]
            for key, value in record.items():
                if current[key] != value:
                    check(key in {"pr_auc", "AP", "score", "rms_A", "mean_tip_A"}, key)
                    diff = abs(current[key] - value)
                    diffs.append(dict(t=t, scope=scope, field=key, selection=value,
                                      replay=current[key], absolute=diff))
        scan = r["thresholds"][t]
        check([p["threshold"] for p in scan["points"]] == [k / 4 for k in range(-8, 5)], "grid")
        peak = max(scan["points"], key=lambda p: (p["balance"], -abs(p["threshold"])))
        check(scan["peak"] == peak, "peak")
    check(r["calibrated_bias"] == -r["thresholds"]["0.05"]["peak"]["threshold"] == 2, "bias")
    check(diffs == r["replay_audit"]["differences"], "recorded metric differences")
    warnings = [d for d in diffs if d["absolute"] > 1e-6]
    check(warnings == post["replay_warning"] and len(warnings) == 6, "replay warnings")
    check(max(d["absolute"] for d in diffs) == post["selection_replay_max_delta"], "replay maximum")
    ci = r["pocket_bootstrap"]
    check(ci == read("POCKET_CI.json")["ci"] and ci["n_bootstrap"] == 1000, "bootstrap")
    for mode in ("null", "shuffled"):
        for model, field in (("C1", "reference_ablation"), ("C1b", "ablation")):
            m = r[field]["0.05"]
            gain = m["normal"]["all"]["score"] - m[mode]["all"]["score"]
            check(math.isclose(gain, ci[mode][model]["point"], abs_tol=1e-12), (model, mode))


def verify_panel(r, cfg, post):
    phase = read("PHASE1_CALIBRATION_32.json")
    check(phase["sampler"] == r["sampler"] == cfg["sampler"], "sampler")
    panel = r["sampler"]["ids"]
    check(len(panel) == len(set(panel)) == 32 and set(panel) <= set(cfg["validation_ids"]["c"]), "panel")
    arms = r["sampling"]
    check(len(phase["arms"]) == 6 and len(arms) == 8, "arms")
    check(all(arms[k] == v for k, v in phase["arms"].items()), "calibration")
    check(all(r["paired"][k] == v for k, v in phase["paired"].items()), "calibration contrasts")
    check(len({x["parent"] for x in arms["C0"]["rows"]}) == 32, "distinct parents")
    totals = [0, 0]
    for name, arm in arms.items():
        rows = arm["rows"]
        check([x["id"] for x in rows] == panel, name)
        for a, b in zip(rows, arms["C0"]["rows"]):
            check(all(a[k] == b[k] for k in ("parent", "n", "seed", "prior", "ref_smiles_sha256")), a["id"])
            check(a["seed"] == 14317 and a["steps"] == 17 and a["W1_steps"] == 9 * a["W1"], "steps")
            check(a["topology"] == (a["ref_smiles_sha256"] == a["output_smiles_sha256"]), "graph")
            check(a["success_topology"] == a["success"] * a["topology"], "success and topology")
            totals[0] += 1
            totals[1] += a["W1"]
        for key, value in arm["counts"].items():
            check(sum(x[key] for x in rows) == value and value / 32 == arm["rates"][key], (name, key))
        trace = post["verified_trajectory_counts"][name]
        check(trace["main"] == 32 and trace["w1"] == arm["counts"]["W1"], "trajectories")
    for name, contrasts in r["paired"].items():
        first, second = name.split(" minus ")
        if first == "C1b calibrated":
            first, second = "C1b_bias_+2.00", "C1b_raw"
        pairs = list(zip(arms[first]["rows"], arms[second]["rows"]))
        for key, delta in contrasts.items():
            gained = [x["id"] for x, y in pairs if x[key] > y[key]]
            lost = [x["id"] for x, y in pairs if x[key] < y[key]]
            check(delta == dict(gained_ids=gained, lost_ids=lost, gain=len(gained) - len(lost)), (name, key))
    check(totals == [256, 152], "main and W1 counts")
    return totals


def main():
    count = verify_files()
    for name in ("EXIT_CODE", "PHASE1_EXIT_CODE"):
        check((ROOT / name).read_text().strip() == "0", name)
    check(read("STATE.json")["phase"] == "complete", "completion")
    tests = read("UNIT_TESTS.json")
    check(tests["passed"] and tests["frozen_gradients"] == 0, "preflight")
    cfg = read("CONFIG.json")
    r = read("RESULTS_C1B.json")
    post = read("POSTFLIGHT.json")
    check(post["passed"] and r["postflight"] == post, "postflight")
    verify_metrics(r, cfg, post)
    runs, w1 = verify_panel(r, cfg, post)
    print(f"OK: {count} file hashes, 10 validation rounds, {runs} main rows, {w1} W1 refinements.")
    print(f"Preserved {len(post['replay_warning'])} documented tip-error differences above 1e-6 A.")


if __name__ == "__main__":
    main()
