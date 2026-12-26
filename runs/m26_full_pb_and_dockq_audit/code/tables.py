from summary import *
import ast


def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def pct(x):
    return f(100 * x, 1)


def label(k):
    return (
        k.replace("_D2", "")
        .replace("M25", "M2.5")
        .replace("B_GlobalSeqAttn_32", "P5-B 32步")
        .replace("B_GlobalSeqAttn", "P5-B")
        .replace("_", " ")
    )


def dual(r, k, n=3):
    return f(r[k + "_mean"], n) + " / " + f(r[k + "_median"], n)


def interval(r):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*(r[k] * 100 for k in ("delta", "lo", "hi"))) + (
        " †" if r["significant"] else ""
    )


def report(pb, pep):
    lines = []
    p = lines.append

    def para(text):
        lines.extend([text, ""])

    def tab(keys, rows):
        cols = keys.split()
        p("| " + " | ".join(cols) + " |")
        p("|:---|" + "---:|" * (len(cols) - 1))
        for row in rows:
            assert len(row) == len(cols), (row, cols)
            p("| " + " | ".join(map(str, row)) + " |")
        p("")

    pq = pb["preflight"]
    ps = pb["summary"]
    oc = [r for r in ps if r["panel"] == "All100"]
    index = {r["arm"]: r for r in oc}
    a = index["C_M25_A3_D2"]
    b = index["B_M25_A3_D2"]
    ce = [r for r in pb["ci"] if r["panel"] == "All100"]

    def ci(k, b):
        return next(
            r for r in ce if r["arm"] == "C_M25_A3_D2" and r["reference"] == b and r["metric"] == k
        )

    pars = pep["summary"]

    def q(model, panel, scope="all"):
        return next(
            r for r in pars if r["model"] == model and r["panel"] == panel and r["subset"] == scope
        )

    para("# M2.6 公开标准复核 · 小分子 PoseBusters 与多肽 DockQ")
    para(
        "**小分子。** 在 100 个口袋上，M2.5 自提袋 A3 有 **%d / %d** 个生成通过分子同时通过官方全部检查，条件通过率 **%s%%**，端到端通过率 **%s%%**。固定袋 A3 两个比例为 %s%% 和 %s%%。自提袋 A3 在历史 Core-8 中为 %s%%，两套标准不能混用。"
        % (
            a["full_n"],
            a["passed"],
            pct(a["full_passed"]),
            pct(a["full_all"]),
            pct(b["full_passed"]),
            pct(b["full_all"]),
            pct(a["core8"]),
        )
    )
    causes = sorted(
        [r for r in pb["checks"] if r["panel"] == "All100" and r["arm"] == a["arm"] and r["failed"]],
        key=lambda r: -r["failed"],
    )
    para(
        "自提袋 A3 的主要失败项依次为 "
        + "、".join(f"{r['check']}（{r['failed']} 个）" for r in causes[:3])
        + "。同一分子可有多项失败。下面给出 M2.5 自提袋 A3 减参照的百分点差和 95% 区间，† 表示区间不含零。"
    )
    tab(
        "参照 生成通过分母 全槽分母",
        (
            [label(z), interval(ci("full_passed", z)), interval(ci("full_all", z))]
            for z in ["C_U1_A3_D2", "C_Ctrl_A3_D2", "v7-final"]
        ),
    )

    para("自提袋 A3 对 v7-final 的条件通过率优势有统计支持，端到端差异的区间则跨零。对 U1 和 Ctrl，两种分母下的差异都未达到区间排除零的标准。各模型的生成通过集不同，因此比较全流程表现时优先看全槽结果。")

    def trio(metric, n):
        return "、".join(f(q(pep["winner"], size)[metric], n) for size in ["4-6", "7-9", "10-12"])

    para(
        f"**原生序列对接。** P5 胜出臂在 4–6、7–9、10–12 aa 三档的 Cα-RMSD 中位数依次为 {trio('CA_RMSD_median',2)} Å，DockQ 均值为 {trio('DockQ_mean',3)}。短肽到中肽的定位误差上升最明显，内部折叠误差中位数随长度增加，分别为 {trio('CA_L_RMSD_median',2)} Å。"
    )

    def dock_pair(model):
        return " / ".join(f(q(model, mode)["DockQ_mean"]) for mode in ["II_NN", "Best3_IINN"])

    para(
        f"**从头生成。** II_NN 全部 63 槽与锁定 Best3 的 21 槽，平均 DockQ 依次为 M2.5 {dock_pair('M25')}、V3a {dock_pair('V3a')}、V3b {dock_pair('V3b')}。三选一按既有无参考规则执行，未必选中最像原生结构的样本。生成序列与原生序列可以不同，得分衡量按位置配对的结构相似性，不能据此断定实验亲和力。"
    )
    para("## Slide 3 · Official CrossDocked 100")
    para(
        "M2.6 复用 M2.5 冻结路径的结果。M2.6 档案中冻结张量差值为 0，模型未在本轮重新执行。B 固定 R1 袋，C 由空白口袋自提袋，NN 无外力，A3 允许物理后缀。所有小分子均为生成时 D2 原始世界坐标，v7-final 使用 SHA256 完整匹配的 871 个重放文件。"
    )
    para(
        "100 份 protein.pdb 已按 VINA_INPUTS 逐一核验，包括 ID 24。对 13,000 个预定槽中的 10,574 个成功槽，按口袋和原始二进制 SHA256 去重为 8,040 个任务。Passed 分母仅含生成通过分子，All 分母包含生成失败槽。分面板均按各自口袋数 × 10 计。百分比按槽加权。"
    )

    def pbrow(r):
        return [
            label(r["arm"]),
            r["n"],
            r["passed"],
            r["full_n"],
            *[pct(r[k]) for k in ["full_passed", "full_all", "intra", "inter", "core8"]],
            f(r["energy_median"], 2),
            f(r["energy_p90"], 2),
        ]

    def pbtab(panel):
        tab(
            "方法 槽数 生成通过 PB通过 Passed% All% Intra% Inter% Core8% 能量比中位 P90",
            (pbrow(r) for r in ps if r["panel"] == panel),
        )

    pbtab("All100")
    para(
        "Intra、Inter、Core8 和能量比分布均基于生成通过集。Core8 独立重算键长、键角、内部碰撞、蛋白与配体内部硬碰撞、价态、消毒及立体一致性。所有通过槽与归档逐项匹配，并与 M2.5 和 Ctrl 的 GEOMETRY 面板汇总逐项核对。"
    )
    para("### 药化和多样性")
    para(
        "前三类指标及 SA_norm 均列均值 / 中位数。SA_norm = (10 − SA) / 9。重原子数、QED 与原始 SA 从原始分子重新计算。对每个有至少两个通过分子的口袋，计算全部分子对的 1 − Tanimoto 均值，再按口袋等权平均。Morgan 半径 2、2,048 位、无手性。"
    )
    tab(
        "方法 #Atoms QED SA SA_norm Diversity 有效口袋",
        (
            [
                label(r["arm"]),
                dual(r, "heavy", 2),
                dual(r, "QED"),
                dual(r, "SA"),
                dual(r, "SA_norm"),
                f(r["diversity"]),
                r["diversity_pockets"],
            ]
            for r in oc
        ),
    )
    para("### 逐项失败个数")
    para(
        "列顺序与总表一致。B、C 两类中分别用 U、S、M 表示 U1、Ctrl、M2.5，用 N、A 表示 NN、A3。所有分面板的失败数、缺失数、单独失败数与通过率见 [PB_PER_CHECK.csv](PB_PER_CHECK.csv)。"
    )
    order = ["v7-final"] + [
        p + "_" + a + "_" + m + "_D2" for p in "BC" for m in ["NN", "A3"] for a in ["U1", "Ctrl", "M25"]
    ]
    short = ["v7"] + [p + x + y for p in "BC" for y in "NA" for x in "USM"]
    checkmap = {(r["arm"], r["check"]): r for r in pb["checks"] if r["panel"] == "All100"}
    tab(
        "项目 " + " ".join(short),
        ([k] + [checkmap[t, k]["failed"] for t in order] for k in pb["config_checks"]),
    )
    para("上表失败数只含明确返回 False 的项。下表单列缺失值，缺失也计入未通过。能量比的中位数与 P90 只用有数值的样本。")
    tab("项目 " + " ".join(short), ([k] + [checkmap[t,k]["missing"] for t in order]
        for k in pb["config_checks"] if any(checkmap[t,k]["missing"] for t in order)))
    para("### 口径与加氢自检")
    para(
        f"PoseBusters {pq['posebusters']}，RDKit {pq['rdkit']}。重原子 SDF 未经松弛，使用 dock 配置、mol_true=None、full_report=True。仅限制能量构象计算为单线程。实际返回 {len(pq['bool_columns'])} 个布尔列，其中官方配置选定 {pq['count']} 项，含两个加载项、分子内检查、蛋白距离和体积、辅因子及水检查。按官方选定项取逻辑与。另有 {len(pq['extra_bool'])} 个辅助布尔字段，其中 mol_true_loaded 固定为假，most_extreme_clash_protein 为真表示碰撞。若将所有布尔字段机械相与，所有臂都会得到 0%。"
    )
    para(
        "额外布尔字段为 "
        + "、".join("⬩" + s for s in pq["extra_bool"])
        + "。不存在对应水、辅因子或环系等情况会产生空的数值诊断。预检 10 例的正式布尔项均无缺失。全量正式项缺失记录为 "
        + ("、".join(f"{k} {v} 个" for k,v in pb["workers"]["missing"].items()) or "0")
        + "，任何缺失均不计通过。"
    )
    para(
        "内部能量项阈值为能量比 ≤100，官方对隐含氢执行补氢及氢位置优化。预先用 Chem.AddHs(addCoords=True) 产生的氢坐标会改变能量比，预检中 ID 0 和 82 从通过变为失败，其余正式判定均相同。下表披露两种输入的能量比。正式结果均使用重原子 SDF。"
    )
    para(
        f"能量检查使用默认 50 个构象。全量日志有 {pb['workers']['uff_warning_lines']} 行 UFF 原子类型警告，行数不能当作分子数。8,040 个去重任务中，能量比缺失 {pb['workers']['energy_unavailable']} 个。未修改原子类型或剔除样本。"
    )
    diag = pb["workers"]["energy_diagnostics"]
    failed = sum(v["logged_embed_failure"] for v in diag)
    same = sum(v["same_ensemble_key"] and v["logged_embed_failure"] for v in diag)
    para(f"其中 {failed} 个可追溯到能量检查未能生成 50 个分子构象。对其中 {same} 个，重原子和预加氢输入得到相同的 InChI，因此在相同版本、构象数和随机种子下使用同一构象集生成过程。")
    diff = [r for r in diag if not r['same_ensemble_key']]
    missing_slots = sum(r['passed']-r['energy_n'] for r in oc)
    para(f"对另 {len(diff)} 个 InChI 有差异的分子补跑了预加氢检查，仍有 {sum(r['addHs']['energy_ratio'] is None for r in diff)} 个能量比缺失。以上补查不替换重原子主结果。映射回全部臂共 {missing_slots} 个槽缺少能量比。作为敏感性分析，即使将缺失项全部视为通过，自提袋 M2.5 A3 最多额外通过 {a['indeterminate_only']} 个，条件通过率上界为 {pct(a['full_passed_upper_if_missing_pass'])}%。")
    para("以下是正式计算前抽取的 10 个分子的两种输入对照。")
    tab(
        "ID 方法 槽 重原子 预加氢 发生变化",
        (
            [
                r["id"],
                label(r["arm"]),
                r["slot"],
                f(r["heavy"]["energy_ratio"]),
                f(r["addHs"]["energy_ratio"]),
                ",".join(r["different"]) or "—",
            ]
            for r in pq["examples"]
        ),
    )
    para("### 配对差值")
    para(
        "整口袋配对有放回抽样 2,000 次，随机种子 642011。每次保留 10 颗种子和全部模型，分别重算各臂的两个比例，再取 M2.5 减参照。Passed 使用各自通过集。百分位区间未作多重检验校正。跨零不能证明等效。"
    )
    tab(
        "M2.5 参照 条件通过率差 端到端差",
        (
            [
                label(r["arm"]),
                label(r["reference"]),
                interval(r),
                interval(
                    next(
                        z
                        for z in ce
                        if z["arm"] == r["arm"]
                        and z["reference"] == r["reference"]
                        and z["metric"] == "full_all"
                    )
                ),
            ]
            for r in ce
            if r["metric"] == "full_passed"
        ),
    )
    for group, name in [
        ("missing23", "原缺库 23"),
        ("strict37", "严格双未见 37"),
        ("excl24", "去除 ID 24 的 99 口袋敏感性分析"),
    ]:
        para("<details><summary>" + name + "</summary>")
        pbtab(group)
        para("</details>")
    para("## Slide 4 · 原生序列对接")
    para(
        "每个结构量均列均值 / 中位数。距离用 Å，接触回收与 DockQ 取 0–1。后五项为百分比，DockQ 各档按累计阈值计。P5-B 表示 B_GlobalSeqAttn。常规 17 步每例 3 颗种子，32 步每例仅有 642031。表内 LNR 以外的 CPSea 是独立环肽诊断。M2.5 没有 7–12 aa 原生对接归档，M2.6 共享其冻结位姿路径。"
    )

    def mrow(r):
        return [
            r["n"],
            *[
                dual(r, k, 2 if "RMSD" in k else 3)
                for k in ["CA_RMSD", "CA_L_RMSD", "BB_LRMSD", "iRMSD", "f_nat", "DockQ"]
            ],
            *[pct(r[k + "_rate"]) for k in ("CA_lt2", "CA_lt4", "acceptable", "medium", "high")],
            r["rev_polarity_n"],
        ]

    hdr = "槽 CA CA内部 BB-LRMSD iRMSD f_nat DockQ <2Å <4Å ≥0.23 ≥0.49 ≥0.80 反向数"
    tab(
        "分层 模型 " + hdr,
        (
            [r["panel"], label(r["model"])] + mrow(r)
            for r in pars
            if r["task"] == "native" and r["subset"] == "all"
        ),
    )
    para("### P5-B 同种子比较")
    tab(
        "分层 样本数 CA_17 CA_32 DockQ_17 DockQ_32",
        (
            [
                r["panel"],
                r["n"],
                dual(r, "CA_RMSD"),
                dual(a, "CA_RMSD"),
                dual(r, "DockQ"),
                dual(a, "DockQ"),
            ]
            for r in pars
            if r["subset"] == "seed642031"
            for a in [q(pep["winner"] + "_32", r["panel"])]
        ),
    )
    para("## Slide 6 · 空白口袋从头生成")
    para(
        "LNR 21 个 4–6 aa 口袋。每臂 63 槽，Best3 每例只取锁定种子。按 N→C 原序号一一配对。反向数仅诊断反序后 Cα-RMSD 改善超过 1 Å 且低于 4 Å 的轨迹，不改变正向分数。"
    )
    for sub, n in [("all", "所有轨迹"), ("success", "仅生成成功轨迹")]:
        para("### " + n)
        tab(
            "模型 路线 " + hdr + " f_nat_bb 有效BB数",
            (
                [label(r["model"]), r["panel"]] + mrow(r) + [dual(r, "f_nat_bb"), r["f_nat_bb_n"]]
                for r in pars
                if r["task"] == "denovo" and r["subset"] == sub
            ),
        )
    para("### 坐标、拓扑与质量核对")
    qual = pep["quality"]
    para(
        f"67 个受体均按原始 10 Å 整残基口袋与封存图逐原子匹配，最大受体重原子 RMSD 为 {max(z['receptor_rmsd'] for z in qual['reference'].values()):.3g} Å。744 条原生序列轨迹的全重原子 RMSD 与归档最大差为 {qual['max_rmsd_delta']:.3g} Å。315 个生成文件的元素、原子数、残基号、原子名和带键级邻接矩阵均与相应序列的 RDKit 模板一致。未发现错位。"
    )
    para(
        "相邻 C–N 键全部满足 1.15–1.55 Å。残基内另设长度筛查，阈值由本次审计指定，独立于旧 success。未移除异常样本。"
    )
    tab(
        "键 诊断区间Å 最短Å 最长Å",
        (
            [k, interval0, f(pep["ranges"][k][0], 5), f(pep["ranges"][k][1], 5)]
            for k, interval0 in [
                ("C_N", "1.15–1.55"),
                ("N_CA", "1.30–1.65"),
                ("CA_C", "1.35–1.70"),
                ("C_O", "1.10–1.35"),
            ]
        ),
    )
    para(
        f"**{pep['flags']}/315 个生成槽存在残基内部键长异常，其中 {pep['flags_passed']} 个在旧门控下成功。** 最短 N–Cα 仅 {pep['ranges']['N_CA'][0]:.3f} Å，最长 {pep['ranges']['N_CA'][1]:.3f} Å。审计通过表示数据与指标可复核，不能据此认定全部原始结构的键长合理。详见 [逐槽异常](PEP_BOND_FLAGS.csv)。"
    )
    tab(
        "模型 路线 全槽异常数 旧门控成功数 其中异常数",
        (
            [
                label(r["model"]),
                r["panel"],
                r["bond_outlier_n"],
                q(r["model"], r["panel"], "success")["n"],
                q(r["model"], r["panel"], "success")["bond_outlier_n"],
            ]
            for r in pars
            if r["task"] == "denovo" and r["subset"] == "all" and r["panel"].startswith("II_")
        ),
    )
    para(
        "原生序列对接使用封存 world。P5 逐文件核对重放哈希。M2.5 的旧锁覆盖分片指标，未单独列出每条 world 文件的哈希。本次逐条核对分片记录及全重原子 RMSD，并在逐槽表补记文件 SHA256。生成肽使用封存 .rdmol，逐文件核验哈希。"
    )
    para("### 定义和局限")
    para(
        "Cα 为固定受体世界坐标 RMSD，CA内部只对多肽 Cα 做 Kabsch。BB-LRMSD 采用固定受体下的 N、CA、C、O。iRMSD 对原生任意重原子距离小于 10 Å 的两侧残基骨架一起做无反射 Kabsch。f_nat 统计原生距离小于 5 Å 的残基对在预测中仍小于 5 Å 的比例。f_nat_bb 仅用两侧骨架，原生骨架接触为零时记 NA。LNR 短肽的 1elr 与 4j86 在此口径没有分母。"
    )
    para(
        "DockQ = (f_nat + 1/(1+(iRMSD/1.5)²) + 1/(1+(BB-LRMSD/8.5)²))/3。生成肽按位置对应、不按序列重新比对，结果是此固定映射下的结构诊断。可见 conda 环境未安装官方 DockQ 包。用另一套逐残基距离计算和 SciPy 旋转配准复核 5 个原生序列样本，最大差 "
        + f"{max(v['difference'] for v in qual['independent_scipy']):.3g}"
        + "。未执行官方包交叉验证。"
    )
    para("### 可复核数据")
    para(
        "逐槽数据见 [PB_SLOTS.csv](PB_SLOTS.csv) 与 [PEP_DOCKQ_SLOTS.csv](PEP_DOCKQ_SLOTS.csv)，后者以 best3 列标记已选轨迹。所有分面板统计和检验见 [汇总 JSON](SUMMARY_PB_DOCKQ.json)、[配对区间](PB_PAIRED_CI.csv) 和 [校验账本](FINAL_CHECKS.json)。"
    )
    para(
        "在保有只读归档的服务器上可用 `bash code/cpu.sh preflight` 复核输入。等待 `.work/preflight.done` 后执行 `bash code/cpu.sh full` 和 `bash code/cpu.sh peptide`，两者均完成后执行 `bash code/cpu.sh tables`。各阶段在独立 tmux 会话中运行，日志及逐项缓存位于 `.work/`。主表复用缓存时需保持输入与软件版本一致。"
    )
    dump(R / "REPORT_FULL_PB_DOCKQ_ZH.md", "\n".join(lines))


def verify(pb, pep):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not (R / "STOP.json").exists()
    gpu = read(pin(N, "GATE0_M26.json"))
    assert (
        gpu["passed"]
        and gpu["base"] == read(pin(D / "m25_official100_seal", "GENERATION_LOCK.json"))["checkpoint"]
    )
    assert gpu["tensors"] == sha(pin(N, "FROZEN_TENSORS.json"))
    assert all(
        x["frozen_diff"] == 0 and x["frozen"] == read(pin(N, "VALIDATION.json"))["immutable"]
        for k in ("before", "after")
        for x in gpu[k].values()
    )
    assert len(pb["summary"]) == 52 and len(pb["checks"]) == 52 * 22 and len(pb["ci"]) == 96
    assert len(pep["summary"]) == 46 and pep["quality"]["verified_connectivity"] == 315
    assert not pep["quality"]["official_installed"]
    groups = defaultdict(list)
    for row in csv.DictReader((R / "PB_SLOTS.csv").open()):
        flags = [row[c] == "True" for c in pb["config_checks"]]
        assert int(row["full"]) == int(all(flags))
        groups[row["arm"]].append(row)
    raw = read(pin(S, "SUMMARY.json"))["panels"]
    ctrl = defaultdict(lambda: np.zeros((100, 2), dtype=int))
    for a, rows in groups.items():
        for row in rows:
            ctrl[a][int(row["id"])] += [1, int(row["full"])]
    archive_delta = 0.0
    for t in pb["summary"]:
        panel = t["panel"]
        ids = pb["panels"][panel]
        a = t["arm"]
        v = ctrl[a][ids]
        assert t["full_n"] == v[:, 1].sum() and t["passed"] == v[:, 0].sum() and t["n"] == 10 * len(ids)
        if panel == "excl24":
            continue
        g = raw[{"All100": "all", "missing23": "missing23", "strict37": "strict"}[panel]]["arms"][a]
        assert g["passed"] == t["passed"]
        for new, old in [
            ("core8", "PB_joint"),
            ("SA_mean", "SA"),
            ("QED_mean", "QED"),
            ("diversity", "within_macro"),
            ("heavy_mean", "heavy"),
        ]:
            err = abs(t[new] - g["metrics"][old]["mean"][0])
            archive_delta = max(err, archive_delta)
    assert archive_delta < 1.0e-9, archive_delta
    md = 0.0
    for k, ids in pb["panels"].items():
        n = len(ids)
        indices = np.random.default_rng(642011).integers(n, size=(2000, n))
        w = np.array([np.bincount(r, minlength=n) for r in indices])
        for row in pb["ci"]:
            if row["panel"] != k:
                continue

            def boot(name):
                u, v = (w @ ctrl[name][ids]).T
                return v / (u if row["metric"] == "full_passed" else n * 10)

            result = boot(row["arm"]) - boot(row["reference"])
            lo, hi = np.quantile(result, [0.025, 0.975])
            md = max(md, abs(lo - row["lo"]), abs(hi - row["hi"]))
    assert md < 1.0e-10
    q = pep["quality"]
    assert q["max_rmsd_delta"] < 1e-6 and max(v["receptor_rmsd"] for v in q["reference"].values()) < 1e-4
    assert len(q["reference"]) == 67 and sum(v["missing_rec_bb"] for v in q["reference"].values()) == 0
    slots = list(csv.DictReader((R / "PEP_DOCKQ_SLOTS.csv").open()))
    assert len(slots) == 1059
    for s in slots:
        raw = (
            float(s["f_nat"])
            + 2.25 / (2.25 + float(s["iRMSD"]) ** 2)
            + 72.25 / (72.25 + float(s["BB_LRMSD"]) ** 2)
        ) / 3
        assert (
            0 <= raw <= 1
            and abs(raw - float(s["DockQ"])) < 1e-12
            and float(s["CA_L_RMSD"]) <= float(s["CA_RMSD"]) + 1e-8
        )
        if s["task"] == "denovo":
            assert 1.15 <= float(s["C_N_min"]) <= float(s["C_N_max"]) <= 1.55
    assert (
        sum(x["best3"] == "1" for x in slots) == 105 and sum(x["task"] == "native" for x in slots) == 744
    )
    assert (
        len(q["independent_scipy"]) == 5 and max(x["difference"] for x in q["independent_scipy"]) < 0.005
    )
    bad = []
    for s in slots:
        if s["task"] != "denovo":
            continue
        flagged = any(
            float(s[k + "_min"]) < lo or float(s[k + "_max"]) > hi
            for k, lo, hi in [("N_CA", 1.30, 1.65), ("CA_C", 1.35, 1.70), ("C_O", 1.10, 1.35)]
        )
        assert flagged == bool(s["anomalies"]) == bool(int(s["bond_outlier"]))
        if flagged:
            bad.append(s)
    assert len(bad) == pep["flags"] and sum(int(s["success"]) for s in bad) == pep["flags_passed"]
    summary = dict(
        PB=pb,
        peptide=pep,
        units=dict(rates="fractions", distances="angstrom", ci="difference of fractions"),
        raw_geometry=True,
        training=0,
        inference=0,
        gpu=False,
        old_ledger_max_delta=archive_delta,
        boot_max_delta=md,
    )
    dump(R / "SUMMARY_PB_DOCKQ.json", summary)
    report(pb, pep)
    for p in (R / "code").glob("*.py"):
        ast.parse(p.read_text())
    checks = dict(
        passed=True,
        meaning="Audit integrity and coverage. Molecular abnormalities are retained and reported.",
        cuda_visible_devices="",
        cpus=len(available),
        pb_workers=pb["workers"]["workers"],
        training=0,
        model_inference=0,
        receptor_PDB_verified=100,
        ID24=True,
        PB_config_checks=22,
        PB_slots=13000,
        PB_passed=10574,
        PB_unique=8040,
        PB_missing=pb["workers"]["missing"],
        core8_differences=0,
        old_ledger_max_delta=archive_delta,
        paired_CI_verified=len(pb["ci"]),
        boot_max_delta=md,
        reference_cases=67,
        world_rmsd_max_error=q["max_rmsd_delta"],
        native_rows=744,
        generated_rows=315,
        template_mismatches=0,
        C_N_violations=0,
        all_residue_lengths_in_screen=not bool(pep["flags"]),
        bond_outlier_slots=pep["flags"],
        bond_outliers_in_passed=pep["flags_passed"],
        DockQ_package_installed=q["official_installed"],
        DockQ_official_crosscheck=False,
        scipy_crosscheck_n=5,
        best3_rows=105,
        frozen_archive_delta=0,
        model_paths_replayed=False,
        sha256_inputs={
            p.name: sha(p / "ARTIFACTS.sha256")
            for p in (
                S,
                P,
                M,
                N,
                D / "m25_official100_seal",
                D / "u1_official100_seal",
                D / "v6_6b_official100_prot_repulsion",
            )
        },
    )
    dump(R / "FINAL_CHECKS.json", checks)
    files = sorted(
        [x for x in R.iterdir() if x.is_file() and x.name != "ARTIFACTS.sha256"]
        + list((R / "code").glob("*"))
    )
    assert all(
        x.stat().st_size < 10_000_000
        and x.is_file()
        and x.suffix not in (".pt", ".rdmol", ".pyc")
        and not x.is_symlink()
        for x in files
    )
    dump(R / "ARTIFACTS.sha256", "".join(f"{sha(x)}  {x.relative_to(R)}\n" for x in files))
    print("Audit complete", checks)


if __name__ == "__main__":
    assert (W / "full.done").exists() and (W / "peptide.done").exists()
    verify(pb_summary(), describe_pep())
