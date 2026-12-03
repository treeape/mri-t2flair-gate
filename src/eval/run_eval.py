"""P1 evaluation of unfrozen validation predictions. Run from the repo root."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import yaml

from src.data.dataset import VOLUME_SHAPE, read_case, split_cases
from src.eval.hallucination import ball
from src.eval.metrics import evaluate
from src.fusion.fuse import fuse


def crop(mask, pad=4):
    box = ndi.find_objects(mask.view(np.uint8), max_label=1)[0]
    if box is None:
        raise ValueError("Empty foreground")
    return tuple(
        slice(max(0, s.start - pad), min(n, s.stop + pad))
        for s, n in zip(box, mask.shape)
    )


def pooled_threshold(proc, cases, percentile):
    # Nonnegative normalized float16 encodings preserve numerical order.
    # Exact histogram gives NumPy's linear pooled percentile without retaining all voxels.
    counts = np.zeros(0x3C01, dtype=np.int64)
    for case in cases:
        arrays = read_case(proc, case, ("flair", "brain", "label"))
        region = crop((arrays["brain"] > 0) | (arrays["label"] > 0))
        brain = arrays["brain"][region].astype(bool)
        lesions = arrays["label"][region] > 0
        outside = ndi.binary_erosion(brain, structure=ball(2)) & ~ndi.binary_dilation(
            lesions, structure=ball(3)
        )
        values = arrays["flair"][region][outside]
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError(f"{case}: values outside proc_v1 range")
        counts += np.bincount(np.abs(values).view(np.uint16), minlength=len(counts))
    total = int(counts.sum())
    if total == 0:
        raise ValueError("No eligible validation voxels")
    rank = (total - 1) * percentile / 100
    cum = counts.cumsum()
    indices = np.searchsorted(cum, [np.floor(rank), np.ceil(rank)], side="right")
    lo, hi = indices.astype(np.uint16).view(np.float16).astype(float)
    return float(lo + (rank % 1) * (hi - lo)), total


def plot_identity(case, arrays, full_fh, out):
    # Show the mid-axial plane in every case; never choose slices from test predictions.
    z = VOLUME_SHAPE[0] // 2
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.25), layout="constrained")
    for ax, image, title in zip(
        axes,
        (arrays["t2"], arrays["flair"], arrays["flair"]),
        ("T2 / identity", "Real FLAIR", "FLAIR + FH"),
    ):
        ax.imshow(image[z].T, cmap="gray", origin="lower", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    axes[-1].imshow(
        np.ma.masked_equal(full_fh[z].T, 0),
        cmap="autumn",
        alpha=0.8,
        interpolation="nearest",
        origin="lower",
        vmin=1,
        vmax=2,
    )
    fig.suptitle(f"{case}  |  z = {z}")
    fig.savefig(out / f"{case}_FH.png", dpi=135)
    plt.close(fig)


def write_identity_summary(table, output):
    first = table.iloc[0]
    lines = [
        "# 三例 identity 接口核验",
        "",
        f"A 的导出器在 B 的 CPU 上读取真实 proc_v1。逐例确认 x 与 T2 逐体素一致，用同一输出充当两端，"
        f"以 Global α=0.5 融合后仍逐体素一致。用 {first.threshold_n_cases} 例验证集真实 FLAIR "
        f"的 {first.threshold_n_voxels:,} 个 Ω_out 体素得到 P99 = {first.threshold:.8f}。",
        "",
        "| 病例 | 假高信号体积 (mm³) | FH 位于近似 CSF 周围的比例 | Ω_out 的对应比例 | 预测大小 (MB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in table.itertuples():
        lines.append(
            f"| [{row.case_id}]({row.case_id}_FH.png) | {row.FH_vol:,} | "
            f"{row.FH_near_CSF_fraction:.1%} | {row.Omega_out_near_CSF_fraction:.1%} | "
            f"{row.prediction_bytes/1e6:.2f} |"
        )
    max_mb = table.prediction_bytes.max() / 1e6
    # Main: 3 identity arrays, 10 arrays/subject in pilot, 10 across formal C/S/DNI.
    main_gb = (3 + 10 * 10 + 2 * 73 * 10) * max_mb / 1000
    extra_gb = (2 * 73 * 4) * max_mb / 1000
    lines.extend(
        [
            "",
            "近似 CSF 区为该病例脑内 T2>P90 且 FLAIR<P20，向外扩 5 mm。"
            "本项用于描述空间聚集，脑室位置另见固定轴位 z=77 的三张叠加图。",
            "",
            "## 云盘用量估算",
            "",
            f"以三例中最大的单数组压缩文件 {max_mb:.2f} MB 为基准。"
            f"预实验按 10 例×10 个数组，正式验证和测试按 146 例×10 个数组，加上 3 例 identity，"
            f"估计预测共 {main_gb:.2f} GB。若另做 T2+T1 变体，按每例再加 4 个数组，另增约 {extra_gb:.2f} GB。"
            "正式模型输出的可压缩性与 T2 不同，收到首批正式预测后用实际文件大小更新预算。数据包另计，权重按任务书估算约 1 GB。",
        ]
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pred_root", type=Path, required=True)
    p.add_argument("--run_id", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--split", choices=("pilot_val", "val"), required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out_csv", type=Path, required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text("utf-8"))
    proc = Path(cfg["proc_root"])
    split = Path(cfg["split_json"])
    if cfg["threshold_split"] != "val" or cfg["contract_version"] != "v1.0":
        p.error("P1 threshold must use the validation cohort under contract v1.0")
    collect = split_cases(split, args.split)
    dummy = args.run_id == "DUMMY_identity"
    if dummy:
        if args.split != "pilot_val" or args.key != "x":
            p.error("DUMMY_identity requires pilot_val and key x")
        collect = collect[:3]
    run = args.pred_root / args.run_id
    meta = json.loads((run / "run_meta.json").read_text("utf-8"))
    if (
        meta["run_id"] != args.run_id
        or meta["contract_version"] != "v1.0"
        or args.split not in meta["splits_exported"]
    ):
        raise ValueError("Incompatible run_meta.json")
    directory = run / args.split
    if {p.stem for p in directory.glob("*.npz")} != set(collect):
        raise ValueError("Case set differs from the expected validation export")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    val = split_cases(split, "val")
    threshold, n_vox = pooled_threshold(proc, val, cfg["threshold_percentile"])
    rows = []
    for case in collect:
        arrays = read_case(proc, case, ("flair", "label", "brain", "t2"))
        path = directory / f"{case}.npz"
        with np.load(path, allow_pickle=False) as archive:
            pred = archive[args.key]
        brain = arrays["brain"].astype(bool)
        if (
            pred.shape != VOLUME_SHAPE
            or pred.dtype != np.float16
            or np.any(pred[~brain] != 0)
        ):
            raise ValueError(
                f"{case}: prediction geometry, type or brain mask mismatch"
            )
        if dummy:
            if not np.array_equal(pred, arrays["t2"]):
                raise ValueError(f"{case}: identity prediction differs from T2")
            blended = fuse("Global", pred, pred, brain, alpha=0.5)
            if not np.array_equal(blended, pred):
                raise ValueError(f"{case}: identity fusion mismatch")
            pred = blended
        box = crop(brain | (arrays["label"] > 0))
        metrics, fh = evaluate(
            arrays["flair"][box],
            pred[box],
            brain[box],
            arrays["label"][box],
            threshold=threshold,
            delta=cfg["delta"],
            v_min=cfg["v_min"],
        )
        if dummy:
            full_fh = np.zeros(brain.shape, bool)
            full_fh[box] = fh
            plot_identity(case, arrays, full_fh, args.out_csv.parent)
            # The project's CSF proxy, reported only as a spatial sanity check.
            # Distance is measured on proc_v1's isotropic 1-mm grid.
            t2 = arrays["t2"][box]
            flair = arrays["flair"][box]
            inside = brain[box]
            proxy = (
                inside
                & (t2 > np.percentile(t2[inside], 90))
                & (flair < np.percentile(flair[inside], 20))
            )
            near_csf = ndi.distance_transform_edt(~proxy) <= 5 if proxy.any() else proxy
            omega = ndi.binary_erosion(
                inside, structure=ball(2)
            ) & ~ndi.binary_dilation(arrays["label"][box] > 0, structure=ball(3))
            metrics["FH_near_CSF_fraction"] = (
                near_csf[fh].mean() if fh.any() else np.nan
            )
            metrics["Omega_out_near_CSF_fraction"] = (
                near_csf[omega].mean() if omega.any() else np.nan
            )
        rows.append(
            dict(
                case_id=case,
                run_id=args.run_id,
                split=args.split,
                threshold=threshold,
                threshold_n_cases=len(val),
                threshold_n_voxels=n_vox,
                prediction_bytes=path.stat().st_size,
                **metrics,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(args.out_csv, index=False)
    if dummy:
        write_identity_summary(table, args.out_csv.parent / "summary.md")
        (args.out_csv.parent / "run_meta.json").write_bytes((run / "run_meta.json").read_bytes())
    print(
        f"{len(rows)} cases; validation P99={threshold:.8f}, n={n_vox}; {args.out_csv}"
    )


if __name__ == "__main__":
    main()
