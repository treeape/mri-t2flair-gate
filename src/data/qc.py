"""Generate tri-planar proc_v1 views and cohort-level data quality figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODES = ("flair", "t2", "t1")


def montage(proc, case, destination):
    with np.load(proc / f"{case}.npz") as archive:
        fig, axes = plt.subplots(3, 4, figsize=(9, 7), layout="constrained")
        labels = archive["label"]
        for j, key in enumerate((*MODES, "label")):
            v = archive["flair" if key == "label" else key]
            for i, (ax, plane, direction) in enumerate(
                zip(
                    axes[:, j],
                    (0, 1, 2),
                    ("Axial   L to R", "Sagittal   P to A", "Coronal   L to R"),
                )
            ):

                def section(a):
                    s = np.take(a, a.shape[plane] // 2, axis=plane)
                    return s.T if plane == 0 else s

                ax.imshow(section(v), cmap="gray", origin="lower", vmin=0, vmax=1)
                if key == "label":
                    seg = section(labels)
                    ax.imshow(
                        np.ma.masked_equal(seg, 0),
                        cmap="autumn",
                        alpha=0.65,
                        origin="lower",
                        vmin=1,
                        vmax=3,
                        interpolation="nearest",
                    )
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(key.upper() if key != "label" else "FLAIR + label")
                if j == 0:
                    ax.set_ylabel(direction)
        fig.suptitle(f"{case}   |   RAS midplanes")
        fig.savefig(destination, dpi=105)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proc", type=Path, default=Path("proc"))
    p.add_argument("--out", type=Path, default=Path("results/qc"))
    p.add_argument("--split", type=Path, default=Path("data/split.json"))
    p.add_argument("--norm", type=Path, default=Path("data/norm_params.csv"))
    p.add_argument("--first-five", action="store_true")
    args = p.parse_args()
    split = json.loads(args.split.read_text("utf-8"))
    ids = sorted(split["train"] + split["val"] + split["test"])
    cases = (
        split["pilot_val"][:3] + split["pilot_train"][:2]
        if args.first_five
        else np.random.default_rng(0).choice(ids, 5, replace=False).tolist()
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        montage(args.proc, case, args.out / f"{case}.png")
    if args.first_five:
        return
    df = pd.read_csv(args.norm).set_index("case_id").loc[ids]
    report = [
        "# proc_v1 数据质控",
        "",
        f"共 {len(ids)} 例。数组轴顺序为 z、x、y，层数为 155，体素边长为 1 mm。",
        "",
        "## 三平面中层",
        "",
        "固定随机种子 0，从排序后的全体病例中抽取 5 例。右列为 FLAIR 上的分割标签。",
        "",
    ]
    for case in cases:
        report.append(f"![{case} 三平面]({case}.png)")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    hist_cases = np.random.default_rng(0).choice(ids, 20, replace=False)
    for case in hist_cases:
        with np.load(args.proc / f"{case}.npz") as a:
            brain = a["brain"].astype(bool)
            for ax, key in zip(axes, MODES):
                counts, edges = np.histogram(
                    a[key][brain].astype(np.float32), range=(0, 1), bins=50
                )
                ax.stairs(counts / counts.sum(), edges, alpha=0.34, lw=0.9)
                ax.set(xlabel="Normalized intensity", title=key.upper())
    axes[0].set_ylabel("Fraction of brain voxels")
    fig.savefig(args.out / "histograms.png", dpi=135)
    plt.close(fig)
    report.extend(
        [
            "",
            "## 归一化检查",
            "",
            "20 例脑内直方图按病例分别归一化，每条曲线的总频率为 1。",
            "",
            "![各模态直方图](histograms.png)",
            "",
            "下图按原始强度展示各模态的上下界。离群定义为低于 Q1−1.5×IQR 或高于 Q3+1.5×IQR。"
            "每个标记病例均列在附表中，单纯的强度尺度差异保留在队列内。",
            "",
        ]
    )
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), layout="constrained")
    outliers = []
    for j, key in enumerate(MODES):
        for i, stat in enumerate(("lo", "hi")):
            name = f"{key}_{stat}"
            values = df[name]
            q1, q3 = values.quantile([0.25, 0.75])
            flag = (values < q1 - 1.5 * (q3 - q1)) | (values > q3 + 1.5 * (q3 - q1))
            axes[i, j].scatter(
                range(len(values)), values, s=4, c=np.where(flag, "#b73620", "#446784")
            )
            axes[i, j].set(
                title=name, xlabel="Sorted subject index", ylabel="Raw intensity"
            )
            outliers.extend(
                (case, name, getattr(df.loc[case], name)) for case in df.index[flag]
            )
    pd.DataFrame(outliers, columns=["case_id", "parameter", "value"]).to_csv(
        args.out / "norm_outliers.csv", index=False
    )
    fig.savefig(args.out / "normalization.png", dpi=135)
    plt.close(fig)
    report.extend(
        [
            "![归一化界值与离群点](normalization.png)",
            "",
            f"离群标记 {len(outliers)} 项，涉及 {len(set(x[0] for x in outliers))} 例。[离群病例表](norm_outliers.csv)",
            "",
            "## 各集合病灶体积",
            "",
            "| 集合 | 病例数 | 中位数（mL） | Q1–Q3（mL） |",
            "|---|---:|---:|---:|",
        ]
    )
    fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
    groups = {k: df.loc[split[k], "n_lesion"] / 1000 for k in ("train", "val", "test")}
    ax.boxplot(groups.values(), tick_labels=list(groups))
    ax.set_ylabel("Lesion volume (mL)")
    fig.savefig(args.out / "lesions.png", dpi=135)
    plt.close(fig)
    for group, v in groups.items():
        q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
        report.append(f"| {group} | {len(v)} | {med:.2f} | {q1:.2f}–{q3:.2f} |")
    meta = [
        json.loads((args.proc / "meta" / f"{case}.json").read_text("utf-8"))
        for case in ids
    ]
    outside = [m for m in meta if m["n_lesion_outside_brain"]]
    report.extend(
        [
            "",
            "![病灶体积分布](lesions.png)",
            "",
            f"脑掩膜外仍有标签的病例数为 {len(outside)}；合计 {sum(m['n_lesion_outside_brain'] for m in outside)} 个体素。"
            "标签来自原始分割，脑掩膜按三模态正值并集填孔生成，两者独立保存。",
        ]
    )
    if outside:
        pd.DataFrame(
            [
                (m["case_id"], m["n_lesion_outside_brain"], m["n_lesion"])
                for m in outside
            ],
            columns=["case_id", "lesion_outside_brain", "total_lesion"],
        ).to_csv(args.out / "outside_mask.csv", index=False)
        report.append("[掩膜外标签明细](outside_mask.csv)")
    report.extend(["", "[质量复核观察](review.md) · [三例伪预测的合理性检查](identity/summary.md)"])
    (args.out / "qc_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
