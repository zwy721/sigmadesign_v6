"""Check archived v6-2d results using only the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def check_stream(arm, result, state):
    digest = hashlib.sha256()
    dropped = 0
    with (ROOT / f"train_{arm}.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            require(i == row["step"] and len(set(row["ids"])) == 12, (arm, i))
            require(len(row["drop"]) == len(row["t"]) == 12, (arm, i))
            require(all(math.isfinite(row[k]) for k in ("loss", "nll", "grad", "lr")), (arm, i))
            dropped += sum(row["drop"])
            digest.update(bytes.fromhex(row["pose_sha256"]))
            yield tuple(row[k] for k in ("ids", "drop", "t", "pose_sha256"))
    require(i == result["trained_steps"] == state["step"], arm)
    require(dropped == state["dropped"] and digest.hexdigest() == state["stream_sha256"], arm)


def main():
    manifest = (ROOT / "ARTIFACTS.sha256").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        expected, name = line.split("  ", 1)
        require(sha(name) == expected, name)
    for name, item in load("PUBLICATION.json")["changed"].items():
        require(sha(name) == item["published_sha256"], name)
    res, state, unit = load("RESULTS.json"), load("STATE.json"), load("UNIT_TESTS.json")
    require(unit == res["initial_check"] and unit["passed"], "preflight")
    require(unit["all_cd_metrics_equal"] and unit["step0_score_diff"] == 0, "initialization")
    require(state["worker_exit"] == 0 and state["worker_released"], "completion")
    require(res["CD"] == load("TEST_A.json")["CD"] and res["C"] == load("TEST_C.json"), "A/C")
    for k, v in load("TEST_B.json").items():
        require(res[k] == v, k)
    sources = [check_stream(a, res["arms"][a], state["arms"][a]) for a in "AB"]
    for i in range(res["paired_steps"]):
        require(next(sources[0]) == next(sources[1]), ("pair", i + 1))
    require(next(sources[1], None) is None, "extra B steps")
    for _ in sources[0]:
        pass
    ids = []
    for a, meta in res["arms"].items():
        require(sha(meta["file"]) == meta["sha256"], meta["file"])
        scores = {}
        for step in range(meta["every"], meta["trained_steps"] + 1, meta["every"]):
            v = load(f"val_{a}_{step:05d}.json")
            m = v["cd"]["unseen"]
            scores[step] = (m["pr_auc"] + m["macro_f1"]) / 2
            require(scores[step] == v["score"], (a, step))
        best = max(scores, key=scores.get)
        require(best == meta["best_step"] and scores[best] == meta["best_score"], a)
        for group, metrics in load(f"val_{a}_{best:05d}.json")["cd"].items():
            require(metrics == res["CD"][a][group], (a, group))
        panel = rows(f"physical_200_{a}.csv")
        require(len(panel) == len({r["parent"] for r in panel}) == 200, a)
        ids.append([(r["id"], r["parent"]) for r in panel])
        for mode in ("raw", "gated"):
            for key in ("valid", "protein_clash", "intra_clash", "fallbacks", "attached"):
                count = sum(int(r[mode + "_" + key]) for r in panel)
                require(count == res["C"][a][mode][key], (a, mode, key))
    require(ids[0] == ids[1], "paired 3D cases")
    require(max("AB", key=lambda a: res["arms"][a]["best_score"]) == res["winner"], "winner")
    cases = rows("cases/index.csv")
    require(len(cases) == len({r["id"] for r in cases}) == 10, "SDF count")
    for row in cases:
        require((row["id"], row["parent"]) in ids[0], row["id"])
        for key in ("prediction", "reference"):
            sdf = (ROOT / "cases" / row[key]).read_text(encoding="utf-8")
            require(sdf.count("$$$$") == 1 and row["pocket_sha256"] in sdf, row[key])
            require(float(row[key + "_max_abs_A"]) < .001, row[key])
    print(f'OK: {len(manifest)} files, {res["paired_steps"]} paired steps, 200 parents, 20 SDFs.')


if __name__ == "__main__":
    main()
