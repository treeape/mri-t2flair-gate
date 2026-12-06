"""Produce P4 figures and select failure examples using the frozen test results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.eval.hallucination import fh_components, regions
from src.eval.p4_delivery import frozen_settings, staged_manifest
from src.eval.p4_stats import bootstrap_mean
from src.eval.pilot import load_prediction_case
from src.eval.validation_metrics import fh_candidates, predictions


def save(fig, out, name):
    fig.savefig(out / name, dpi=160)
    plt.close(fig)


def summary_plots(metrics, cfg, out):
    results = metrics.groupby("method")[["Sh_edge", "FH_vol"]].mean()
    fig, ax = plt.subplots(figsize=(8.4, 5.0), layout="constrained")
    dni = results.loc[["C", "DNI-0.2", "DNI-0.4", "DNI-0.6", "DNI-0.8", "S_w1"]]
    ax.plot(
        dni.Sh_edge,
        dni.FH_vol,
        "o--",
        label="Delivered DNI grid",
        color="#6b7280",
        markersize=4,
    )
    offsets = dict(
        zip(
            (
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
            ),
            (
                (6, 4),
                (6, 4),
                (-5, 10),
                (-45, 6),
                (8, 14),
                (5, -15),
                (-45, 5),
                (8, -10),
                (6, 3),
                (-42, 10),
            ),
        )
    )
    for method, offset in offsets.items():
        x, y = results.loc[method]
        ax.scatter(
            x, y, color="#9a3412" if method == "G-b" else "#185677", s=29, zorder=3
        )
        ax.annotate(
            method, (x, y), xytext=offset, textcoords="offset points", fontsize=8
        )
    ax.set(
        xlabel="Mean lesion-edge sharpness ratio",
        ylabel="Mean false-high-signal volume (mm³)",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    save(fig, out, "sharpness_fh.png")

    strata = ("small", "middle", "large")
    h2 = metrics.pivot(
        index=["case_id", "lesion_volume_stratum"], columns="method", values="FH_vol"
    )
    differences = h2["G-b"] - h2["Global"]
    groups = [
        ("Overall", differences),
        *[(name.title(), differences.xs(name, level=1)) for name in strata],
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.5), layout="constrained")
    for y, (name, values) in enumerate(groups):
        lo, hi = bootstrap_mean(values, cfg["statistics"])
        ax.hlines(y, lo, hi, color="#185677", lw=2)
        ax.scatter(values.mean(), y, color="#9a3412", zorder=3)
    ax.set_yticks(
        range(len(groups)), [f"{name} (n={len(values)})" for name, values in groups]
    )
    ax.invert_yaxis()
    ax.axvline(0, ls="--", color="#6b7280", lw=1)
    ax.set_xlabel("Mean paired difference, G-b − Global (mm³)")
    ax.grid(axis="x", alpha=0.18)
    save(fig, out, "h2_forest.png")

    values = metrics.groupby(["lesion_volume_stratum", "method"])[
        ["FH_vol", "LMF"]
    ].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    for column, ylabel, ax in zip(
        ("FH_vol", "LMF"), ("Mean FH volume (mm³)", "Mean lesion miss fraction"), axes
    ):
        for method in ("C", "S_w1", "Global", "G-b"):
            ax.plot(
                strata,
                values.xs(method, level="method").loc[list(strata), column],
                "o-",
                label=method,
            )
        ax.set(xlabel="Validation-defined lesion volume group", ylabel=ylabel)
        ax.grid(alpha=0.18)
    axes[0].legend(frameon=False)
    save(fig, out, "lesion_volume_strata.png")


def select_examples(metrics, failures):
    core = (
        metrics[metrics.method == "G-b"]
        .set_index("case_id")
        .join(failures.set_index("case_id"))
    )
    fields = {
        "F1": "FH_vol",
        "F2": "LMF",
        "F3": "F3_confident_error_mm3",
        "F4": "F4_FH_near_CSF_proxy_mm3",
    }
    rows = []
    for rule, field in fields.items():
        ordered = (
            core[field]
            .dropna()
            .sort_index()
            .sort_values(ascending=False, kind="stable")
        )
        for rank, (case, value) in enumerate(
            ordered.head(3 if rule in ("F1", "F2") else 1).items(), 1
        ):
            rows.append(
                dict(rule=rule, rank=rank, case_id=case, criterion=field, value=value)
            )
    fh = metrics.pivot(index="case_id", columns="method", values="FH_vol")
    eligible = fh[fh["Global"] > 0]
    reduction = (eligible["Global"] - eligible["G-b"]) / eligible["Global"]
    middle = (reduction - reduction.median()).abs().sort_index().idxmin()
    rows.append(
        dict(
            rule="Representative",
            rank=1,
            case_id=middle,
            criterion="relative_FH_reduction_vs_Global",
            value=reduction[middle],
        )
    )
    return core, pd.DataFrame(rows)


def example_plot(out, row, cfg, data, volumes, box, fused, fh, marker):
    brain = data["brain"] > 0
    lesion = data["label"] > 0
    real = data["flair"].astype(np.float32)
    if row.rule == "Representative":
        z = int(lesion.sum(axis=(1, 2)).argmax())
        support = lesion[z]
    else:
        z = (
            int(marker.sum(axis=(1, 2)).argmax())
            if marker.any()
            else int(lesion.sum(axis=(1, 2)).argmax())
        )
        support = marker[z]
    excess = np.abs(fused["G-b"] - real)
    views = (
        ("T2w", data["t2"], 1),
        ("Real FLAIR", real, 1),
        ("C", volumes["C"], 1),
        ("S_w1", volumes["S_w1"], 1),
        ("Global", fused["Global"], 1),
        ("G-b", fused["G-b"], 1),
        ("b", volumes["b"], np.percentile(volumes["b"][brain], 95)),
        ("Absolute G-b error", excess, 0.40),
    )
    profile = row.rule == "Representative" and support.any()
    fig = plt.figure(figsize=(11, 8 if profile else 5.8), layout="constrained")
    grid = fig.add_gridspec(
        3 if profile else 2, 4, height_ratios=[1, 1, 0.76] if profile else [1, 1]
    )
    line_y = int(np.argmax(support.sum(axis=0))) if profile else 0
    for i, (name, image, vmax) in enumerate(views):
        ax = fig.add_subplot(grid[i // 4, i % 4])
        ax.imshow(image[z].T, cmap="gray", vmin=0, vmax=vmax, origin="lower")
        if name == "G-b" and not profile:
            ax.imshow(
                np.ma.masked_where(~marker[z].T, marker[z].T),
                cmap="autumn",
                alpha=0.56,
                origin="lower",
                vmin=0,
                vmax=1,
            )
        if name in {"Real FLAIR", "G-b"} and lesion[z].any() and (~lesion[z]).any():
            ax.contour(lesion[z].T, levels=[0.5], colors=["#78c5f5"], linewidths=0.6)
        if i == 5 and profile:
            ax.axhline(line_y, color="#ffab62", lw=0.7)
            xx, yy = np.nonzero(support)
            inset = ax.inset_axes([0.62, 0.03, 0.35, 0.35])
            inset.imshow(image[z].T, cmap="gray", vmin=0, vmax=1, origin="lower")
            inset.set(
                xlim=(xx.min() - 6, xx.max() + 6),
                ylim=(yy.min() - 6, yy.max() + 6),
                xticks=[],
                yticks=[],
            )
            inset.axhline(line_y, color="#ffab62", lw=0.7)
        ax.set_title(name)
        ax.axis("off")
    if profile:
        ax = fig.add_subplot(grid[2, :])
        xx = np.arange(real.shape[1]) + box[1].start
        for name, a in (
            ("Real FLAIR", real),
            ("C", volumes["C"]),
            ("S_w1", volumes["S_w1"]),
            ("Global", fused["Global"]),
            ("G-b", fused["G-b"]),
        ):
            ax.plot(xx, a[z, :, line_y], label=name)
        ax.fill_between(
            xx,
            0,
            1,
            where=lesion[z, :, line_y],
            alpha=0.14,
            transform=ax.get_xaxis_transform(),
        )
        ax.axhline(cfg["t_h"], ls=":", color="#6b7280", lw=0.8)
        ax.set(xlabel="x on the 1-mm grid", ylabel="Intensity")
        ax.legend(frameon=False, ncols=5, fontsize=8)
    fig.suptitle(
        f"{row.rule} | {row.case_id} | axial z={z + box[0].start} | G-b FH {int(fh.sum())} mm³"
    )
    save(fig, out, f"{row.rule}_{row.rank}.png")


def examples(metrics, scores, runs, cfg, args, records, out):
    core, selected = select_examples(metrics, scores)
    selected.to_csv(args.out / "selected_cases.csv", index=False)
    lines = [
        "# P4 代表病例与失败案例",
        "",
        "按预定规则排名，同值按病例 ID 排序。蓝色轮廓为病灶标签，失败病例的橙色叠加标出对应失败区域。",
        "",
    ]
    for case, rows in selected.groupby("case_id", sort=False):
        endpoints = {name: runs[name] for name in ("C", "S_w1")}
        data, volumes, box = load_prediction_case(
            args.proc, args.delivery / "preds", case, endpoints, "test", records
        )
        real, brain, lesion = (
            data["flair"].astype(np.float32),
            data["brain"] > 0,
            data["label"] > 0,
        )
        fused = dict(
            (name, image)
            for name, image in predictions(
                args.delivery / "preds", endpoints, case, box, volumes, brain, cfg
            )
            if name in {"G-b", "Global"}
        )
        gate = fused["G-b"]
        masks = regions(brain, lesion)
        flags = fh_candidates(real, gate, masks["out"], cfg["t_h"], cfg["delta"])
        _, count, fh = fh_components(flags, cfg["v_min"])
        stat = core.loc[case]
        if int(fh.sum()) != stat.FH_vol:
            raise ValueError(
                f"{case}: failure overlay differs from the recorded frozen evaluation"
            )
        t2 = data["t2"].astype(np.float32)
        csf = (
            brain
            & (t2 > np.percentile(t2[brain], 90))
            & (real < np.percentile(real[brain], 20))
        )
        near = (
            ndi.distance_transform_edt(~csf) <= 5
            if csf.any() and "F4" in set(rows.rule)
            else np.zeros_like(brain)
        )
        for row in rows.itertuples():
            if row.rule == "F1":
                marker = fh
                text = f"G-b 在 Ω_out 产生 {int(stat.FH_vol):,} mm³ 的假高信号，共 {count} 个保留连通区。图中叠加为同时满足强度、误差及体积判据的区域。"
            elif row.rule == "F2":
                bright = lesion & (real > cfg["t_h"])
                marker = bright & (gate <= cfg["t_h"])
                text = f"真实高信号病灶有 {int(bright.sum()):,} 个体素，其中 {int(marker.sum()):,} 个在 G-b 上降到阈值或以下，LMF 为 {stat.LMF:.2%}。叠加标出降到阈值或以下的病灶区域。"
            elif row.rule == "F3":
                marker = (
                    brain
                    & (volumes["b"] <= stat.F3_low_b_cutoff)
                    & (np.abs(gate - real) > 0.20)
                )
                text = f"b 的病例内第 20 百分位为 {stat.F3_low_b_cutoff:.5f}。该低 b 区仍有 {int(marker.sum()):,} 个体素的 G-b 绝对误差大于 0.20，表明低 b 区也存在较大合成误差。"
            elif row.rule == "F4":
                marker = fh & near
                text = f"G-b 有 {int(marker.sum()):,} mm³ 假高信号位于近似 CSF 掩膜外扩 5 mm 的范围内。掩膜由该病例的 T2 和 FLAIR 百分位定义，用于描述空间聚集。"
            else:
                marker = fh
                text = f"在 Global 的 FH 大于零的病例中，本例相对 FH 降幅 {row.value:.2%} 最接近队列中位数。强度剖面穿过病灶，阴影标出该线上的标签范围。"
            example_plot(out, row, cfg, data, volumes, box, fused, fh, marker)
            lines.append(
                f"- **{row.rule} {row.rank} · {case}** {text} [病例图](figures/{row.rule}_{row.rank}.png)"
            )
    (args.out / "failure_cases.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--out", type=Path, default=Path("results/test"))
    args = parser.parse_args()
    cfg, cases, runs, config_hash = frozen_settings(args.config, args.split)
    manifest, _ = staged_manifest(args.delivery, cfg, cases, runs, config_hash)
    out = args.out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(
        args.out / "metrics_per_case.csv", float_precision="round_trip"
    )
    scores = pd.read_csv(
        args.out / "failure_scores_per_case.csv", float_precision="round_trip"
    )
    summary_plots(metrics, cfg, out)
    records = {
        "runs": {run: {"cases": values} for run, values in manifest["runs"].items()}
    }
    examples(metrics, scores, runs, cfg, args, records, out)


if __name__ == "__main__":
    main()
