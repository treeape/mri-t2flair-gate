"""Summarize frozen P4 metrics and apply the three prespecified primary tests."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.eval.p4_delivery import frozen_settings
from src.eval.validation import CONTROLS


def describe(table, groups, columns):
    long = table.melt(id_vars=groups, value_vars=columns, var_name="metric")
    return (
        long.groupby(groups + ["metric"], sort=False)["value"]
        .agg(cases="count", mean="mean", std="std", median="median")
        .reset_index()
    )


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1))
    )
    return adjusted


def bootstrap_mean(values, stats):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(stats["bootstrap_seed"])
    resample = rng.integers(len(values), size=(stats["bootstrap_reps"], len(values)))
    tail = (1 - stats["confidence_level"]) / 2
    return tuple(np.quantile(values[resample].mean(axis=1), [tail, 1 - tail]))


def paired_test(difference, alternative, stats):
    values = np.asarray(difference, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Primary contrast requires valid paired observations")
    ranked = values.round(12)
    if np.any(ranked):
        result = wilcoxon(
            ranked, alternative=alternative, zero_method="wilcox", method="auto"
        )
        statistic, p_value = float(result.statistic), float(result.pvalue)
    else:
        statistic, p_value = 0.0, 1.0
    lo, hi = bootstrap_mean(values, stats)
    return {
        "cases": len(values),
        "mean_difference": float(values.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "wilcoxon_W": statistic,
        "p_raw": p_value,
        "alternative": alternative,
        "nonzero_pairs": int(np.count_nonzero(ranked)),
    }


def decision(primary, secondary):
    return {0: "不支持", 1: "部分支持", 2: "支持"}[int(primary) + int(secondary)]


def write_primary(out, cfg, cases, metrics, uncertainty):
    spec, stats = cfg["primary_endpoints"], cfg["statistics"]
    fh = metrics.pivot(
        index="case_id", columns="method", values=spec["H1"]["metric"]
    ).loc[list(cases)]
    edge = metrics.pivot(index="case_id", columns="method", values="Sh_edge").loc[
        list(cases)
    ]
    target = uncertainty[uncertainty["target"] == "abs_error_gt_0.10"]
    auc = target.pivot(index="case_id", columns="signal", values="AUROC").loc[
        list(cases)
    ]
    auc = auc[[spec["H3"]["uncertainty_signal"], "|grad mu|"]].dropna()
    if len(auc) != len(cases):
        print(f"H3 uses {len(auc)} cases with both AUROCs defined", flush=True)
    pairs = {
        "H1": fh["S_w1"] - fh["C"],
        "H2": fh["G-b"] - fh["Global"],
        "H3": auc["b"] - auc["|grad mu|"],
    }
    results = pd.DataFrame(
        {
            name: paired_test(pairs[name], spec[name]["wilcoxon_alternative"], stats)
            for name in stats["holm_family"]
        }
    ).T.infer_objects()
    results["p_holm"] = holm(results["p_raw"])
    means = edge.mean()
    h1_sharper = abs(means["S_w1"] - 1) < abs(means["C"] - 1)
    relative_reduction = (
        1 - fh["G-b"].mean() / fh["S_w1"].mean() if fh["S_w1"].mean() else np.nan
    )
    h2_reduction = (
        relative_reduction >= spec["H2"]["minimum_relative_FH_reduction_vs_S_w1"]
    )
    auc_mean = auc.mean()
    auc_lo, auc_hi = bootstrap_mean(auc["b"], stats)
    h3_absolute = (
        auc_mean["b"] >= spec["H3"]["mean_AUROC_min"]
        and auc_lo > spec["H3"]["AUROC_CI_lower_strictly_above"]
    )
    h3_superiority = (
        results.at["H3", "p_holm"] < stats["alpha"]
        and auc_mean["b"] > auc_mean["|grad mu|"]
    )
    checks = {
        "H1": (results.at["H1", "p_holm"] < stats["alpha"], h1_sharper),
        "H2": (results.at["H2", "p_holm"] < stats["alpha"], h2_reduction),
        "H3": (h3_superiority, h3_absolute),
    }
    results["primary_comparison_passed"] = [
        bool(checks[name][0]) for name in results.index
    ]
    results["complementary_requirement_passed"] = [
        bool(checks[name][1]) for name in results.index
    ]
    results["decision"] = [decision(*checks[name]) for name in results.index]
    results.to_csv(out / "primary_endpoints.csv", index_label="hypothesis")
    pd.DataFrame(pairs).reindex(list(cases)).to_csv(
        out / "primary_differences_per_case.csv", index_label="case_id"
    )

    contrast = {
        "H1": "S_w1 − C（mm³）",
        "H2": "G-b − Global（mm³）",
        "H3": "AUROC(b) − AUROC(梯度)",
    }
    lines = [
        "# P4 主要终点判定",
        "",
        f"固定测试集 {len(cases)} 例，配置来自 `g3-freeze`。以病例为单位报告配对差均值和 95% 百分位 bootstrap CI。"
        "每个区间重采样 10,000 次，seed=0。三个预定方向的配对 Wilcoxon 检验做 Holm 校正。"
        "零差在秩检验中排除，差值取 12 位小数后排名以消除浮点舍入对并列秩的影响。",
        "",
        "| 假设 | 配对差 | 有效病例 | 配对差均值（95% CI） | W | 原始 p | Holm p | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in results.iterrows():
        lines.append(
            f"| {name} | {contrast[name]} | {int(row.cases)} | {row.mean_difference:.5g} "
            f"[{row.ci_low:.5g}, {row.ci_high:.5g}] | {row.wilcoxon_W:.5g} | {row.p_raw:.5g} "
            f"| {row.p_holm:.5g} | **{row.decision}** |"
        )
    fh_mean = fh.mean()
    h2_diff = pairs["H2"]
    h2_ci_note = (
        "配对 Wilcoxon 检验基于差值的秩。均值差的 95% CI 跨 0，平均收益的估计仍有不确定性。"
        if checks["H2"][0] and results.at["H2", "ci_low"] <= 0 <= results.at["H2", "ci_high"]
        else ""
    )
    lines += [
        "",
        f"- **H1** 的平均 FH 为 S_w1 {fh_mean['S_w1']:,.2f} mm³、C {fh_mean['C']:,.2f} mm³。"
        f"平均 Sh_edge 分别为 {means['S_w1']:.5f} 和 {means['C']:.5f}，距 1 分别为 "
        f"{abs(means['S_w1'] - 1):.5f} 和 {abs(means['C'] - 1):.5f}。",
        f"- **H2** 在验证集冻结参数上比较。测试集 G-b 和 Global 的平均 FH 分别为 {fh_mean['G-b']:,.2f} "
        f"和 {fh_mean['Global']:,.2f} mm³。G-b 相对 S_w1 的平均 FH 降幅为 {relative_reduction:.2%}，"
        f"以病例等权均值计算，预定门槛为 30%。G-b 的 FH 在 {(h2_diff < 0).sum()} 例较低、"
        f"{(h2_diff == 0).sum()} 例相同、{(h2_diff > 0).sum()} 例较高。{h2_ci_note}",
        f"- **H3** 的 b 平均 AUROC 为 {auc_mean['b']:.5f}，95% CI [{auc_lo:.5f}, {auc_hi:.5f}]。"
        f"|∇μ| 平均 AUROC 为 {auc_mean['|grad mu|']:.5f}。b 的平均 AUROC 门槛为 0.80，CI 下限须严格大于 0.70。",
        "",
        "方向性比较与补充条件均通过时判为支持，仅一项通过时判为部分支持，均未通过时判为不支持。"
        "H3 的绝对表现同时要求 AUROC 均值和 CI 下限达到门槛。",
        "",
        "[检验数值](primary_endpoints.csv) · [逐例配对差](primary_differences_per_case.csv) · [逐例指标](metrics_per_case.csv) · [逐例不确定性](uncertainty_per_case.csv)",
    ]
    (out / "primary_endpoints.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def write_test_report(out, cfg, metrics, summary, primary, seg_path):
    evidence = json.loads((out / "verified_delivery.json").read_bytes())
    methods = (
        "C",
        "S_w1",
        "S_w3",
        "S_w0.3",
        "G-b",
        "G-mc",
        "G-dis",
        "Global",
        "G-rand",
        "DNI",
    )
    fields = ("MAE", "SSIM", "Sh_edge", "FH_vol", "LMF")
    image = metrics.groupby("method")[list(fields)].mean()
    c, s = image.loc["C", "Sh_edge"], image.loc["S_w1", "Sh_edge"]
    r_test = (image.Sh_edge - c) / (s - c)
    lines = [
        "# P4 正式测试报告",
        "",
        f"{cfg['frozen_on']} · 共同约定 v1.0 · G4 待双方交叉复核",
        "",
        f"A 的 ZIP 包包含 73 个冻结测试病例、9 套导出预测，共 {evidence['prediction_count']} 个 NPZ 和 "
        f"{evidence['array_count']} 个数组。B 核验了 SHA-256、导出时间、运行元数据、权重登记值及全套数组的病例对应、"
        "形状、格式和脑外零值。本地测试输入逐例与登记的 `proc_v1` 一致。标签 `g3-freeze` 指向 "
        f"`{evidence['g3_freeze_commit'][:7]}`。 [交付校验](verified_delivery.json) · [冻结配置](../../configs/eval_frozen.yaml)",
        "",
        f"测试使用冻结的 t_h={cfg['t_h']:.11f}、δ={cfg['delta']:.2f}，最小连通区 {cfg['v_min']} mm³，τ 和 α 沿用验证工作点。"
        f"每种方法 {metrics.case_id.nunique()} 例，图像表覆盖 {metrics.method.nunique()} 种方法和 {len(metrics):,} 行。"
        "四个额外 DNI 网格点保留作描述性对照。 [图像逐例指标](metrics_per_case.csv) · [完整汇总表](summary.csv)",
        "",
        "| 方法 | 脑内 MAE | 脑内 SSIM | Sh_edge | FH 均值（mm³） | LMF |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        mae, ssim, edge, fh, lmf = image.loc[method, list(fields)]
        lines.append(
            f"| {method} | {mae:.5f} | {ssim:.5f} | {edge:.5f} | {fh:,.2f} | {lmf:.5f} |"
        )
    lines += [
        "",
        f"冻结参数在测试集上的描述性锐度保留率为 G-b **{r_test['G-b']:.5f}**、Global **{r_test['Global']:.5f}**、"
        f"DNI **{r_test['DNI']:.5f}**，以测试集 C 和 S_w1 的平均 Sh_edge 为参照。"
        " [锐度与 FH 图](figures/sharpness_fh.png) · [病灶体积三分位汇总](stratified_summary.csv) · [分层图](figures/lesion_volume_strata.png)",
        "",
        "## 主要终点与不确定性",
        "",
    ]
    for name, row in primary.iterrows():
        lines.append(
            f"- **{name} {row.decision}**，配对 Wilcoxon Holm 校正 p = {row.p_holm:.5g}。"
        )
    lines += [
        "",
        "[配对差、95% CI 与判定依据](primary_endpoints.md) · [H2 配对差森林图](figures/h2_forest.png) · "
        "[逐例不确定性](uncertainty_per_case.csv) · [不确定性汇总](uncertainty_summary.csv)",
    ]
    if seg_path:
        lines += [
            "",
            "## 下游分割",
            "",
            "| 图像来源 | 平均 Dice | HD95 中位数（mm） |",
            "|---|---:|---:|",
        ]
        seg_summary = summary.set_index(["method", "metric"])
        for method in ("Real", *methods):
            dice = seg_summary.loc[(method, "Dice"), "mean"]
            hd95 = seg_summary.loc[(method, "HD95_mm"), "median"]
            lines.append(f"| {method} | {dice:.5f} | {hd95:.3f} |")
        lines += [
            "",
            f"[逐例 Dice 与 HD95]({seg_path.name}) · [HD95 无限值统计](segmentation_infinite_counts.csv)",
        ]
        if (out / "segmentation_run.json").exists():
            lines[
                -1
            ] += " · [分割运行记录](segmentation_run.json) · [单例 CPU/GPU 对照](segmentation_device_crosscheck.csv)"
    lines += [
        "",
        "## 病例复核",
        "",
        "[代表病例和规则选出的失败病例](failure_cases.md) · [G4 独立复算交接](../../handoff/20261206_B_to_A_P4.md)",
    ]
    (out / "test_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/test"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument(
        "--segmentation",
        type=Path,
        help="Complete 73-case segmentation table to include in the summary",
    )
    args = parser.parse_args()
    cfg, cases, runs, _ = frozen_settings(args.config, args.split)
    metrics = pd.read_csv(args.out / "metrics_per_case.csv")
    uncertainty = pd.read_csv(args.out / "uncertainty_per_case.csv")
    methods = (*runs, *CONTROLS, "G-rand")
    expected = {(case, method) for case in cases for method in methods}
    if (
        len(metrics) != len(expected)
        or set(zip(metrics.case_id, metrics.method)) != expected
    ):
        raise ValueError(
            "Full test metrics must cover each frozen case and method exactly once"
        )
    columns = list(metrics.columns[4:])
    summary = describe(metrics, ["method"], columns)
    if args.segmentation:
        seg = pd.read_csv(args.segmentation)
        seg_methods = {"Real", *(m for m in methods if not m.startswith("DNI-"))}
        expected = {(case, method) for case in cases for method in seg_methods}
        if len(seg) != len(expected) or set(zip(seg.case_id, seg.method)) != expected:
            raise ValueError("Segmentation table is incomplete")
        seg_summary = describe(seg, ["method"], ["Dice", "HD95_mm"])
        summary = pd.concat([summary, seg_summary], ignore_index=True)
        inf_count = (
            seg.assign(infinite=np.isposinf(seg.HD95_mm))
            .groupby("method")
            .infinite.sum()
        )
        inf_count.rename("HD95_infinite").to_csv(
            args.out / "segmentation_infinite_counts.csv"
        )
    summary.to_csv(args.out / "summary.csv", index=False)
    describe(metrics, ["lesion_volume_stratum", "method"], columns).to_csv(
        args.out / "stratified_summary.csv", index=False
    )
    describe(uncertainty, ["target", "signal"], ["AUROC", "AUPRC", "AUSE"]).to_csv(
        args.out / "uncertainty_summary.csv", index=False
    )
    primary = write_primary(args.out, cfg, cases, metrics, uncertainty)
    write_test_report(args.out, cfg, metrics, summary, primary, args.segmentation)


if __name__ == "__main__":
    main()
