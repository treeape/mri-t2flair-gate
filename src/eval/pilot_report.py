"""Recompute interpolated working points and render P2 results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import brentq

from src.eval.hallucination import fh_components, regions
from src.eval.pilot import (
    DELTA,
    MIN_SIZE,
    TARGET,
    blend_at,
    edge_stencil,
    gradient_on_edge,
    load_case,
)


def crossing(table):
    parameters = table.parameter.to_numpy()
    r = table.R.to_numpy()
    matches = []
    for i in range(len(r) - 1):
        if r[i] == TARGET:
            matches.append(parameters[i])
        elif (r[i] - TARGET) * (r[i + 1] - TARGET) < 0:
            matches.append(
                parameters[i]
                + (parameters[i + 1] - parameters[i])
                * (TARGET - r[i])
                / (r[i + 1] - r[i])
            )
    if r[-1] == TARGET:
        matches.append(parameters[-1])
    return (matches[0] if matches else np.nan), len(matches)


def plot_curves(curves, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharex=True)
    for ax, (cohort, subset) in zip(axes, curves.groupby("threshold", sort=False)):
        for name, rows in subset.groupby("method", sort=False):
            ax.plot(rows.R, rows.FH_vol, ".-", lw=1.2, markersize=3, label=name)
        ax.axvline(TARGET, lw=0.8, ls="--", color="#606060")
        ax.set(title=f"Threshold from {cohort}", xlabel="Sharpness retention R")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Mean FH volume (mm³)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "sharpness_fh.png", dpi=160)
    plt.close(fig)


def plot_mae(base, out):
    mae = base[base.threshold == "pilot_val"].pivot(
        index="case_id", columns="method", values="MAE"
    )
    fig, ax = plt.subplots(figsize=(4.5, 4.2), layout="constrained")
    for _, row in mae.iterrows():
        ax.plot(
            [0, 1],
            [row.L1, row.C],
            "o-",
            lw=1,
            markersize=3,
            color="#8797a3",
            alpha=0.7,
        )
    ax.plot(
        [0, 1], [mae.L1.mean(), mae.C.mean()], "D-", color="#087f73", label="Case mean"
    )
    ax.set(
        xlim=(-0.3, 1.3),
        xticks=[0, 1],
        xticklabels=["L1", "C mean"],
        ylabel="Brain-masked MAE",
    )
    ax.legend(frameon=False)
    fig.savefig(out / "mae_pairs.png", dpi=150)
    plt.close(fig)


def plot_slices(panels, destination, title, cols=4, fh=None):
    nrows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(
        nrows, cols, figsize=(9.2, 2.65 * nrows), layout="constrained"
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, view) in zip(axes.flat, panels):
        ax.imshow(view.T, cmap="gray", origin="lower", vmin=0, vmax=1)
        ax.set_title(name, fontsize=10)
    if fh is not None:
        axes.flat[len(panels) - 1].imshow(
            np.ma.masked_equal(fh.T, 0),
            cmap="autumn",
            origin="lower",
            interpolation="nearest",
            alpha=0.8,
            vmin=1,
            vmax=2,
        )
    fig.suptitle(title, fontsize=11)
    fig.savefig(destination, dpi=145)
    plt.close(fig)


def candidate(x, pred, mask, threshold):
    return mask & (pred > threshold) & (x <= threshold) & ((pred - x) >= DELTA)


def review_cases(case, data, volumes, masks, threshold, blends, rank, output, z_offset):
    x, t2 = data["flair"].astype(np.float32), data["t2"]
    brain, lesion = data["brain"] > 0, data["label"] > 0
    sharp = volumes["S_w1"]
    vol, _, fh = fh_components(candidate(x, sharp, masks["out"], threshold), MIN_SIZE)
    z = int(np.argmax(fh.sum(axis=(1, 2)) if vol else lesion.sum(axis=(1, 2))))
    proxy = (
        brain & (t2 > np.percentile(t2[brain], 90)) & (x < np.percentile(x[brain], 20))
    )
    near = (
        np.mean(ndi.distance_transform_edt(~proxy)[fh] <= 5)
        if vol and proxy.any()
        else np.nan
    )
    labels, n = ndi.label(fh, structure=np.ones((3, 3, 3), bool))
    largest = np.bincount(labels.ravel())[1:].max() if n else 0
    panels = [
        ("T2w", t2[z]),
        ("Real FLAIR", x[z]),
        ("S_w1", sharp[z]),
        ("Real + FH", x[z]),
    ]
    plot_slices(
        panels,
        output / f"{case}_FH.png",
        f"{case} | axial z={z+z_offset} | FH={vol} mm³",
        fh=fh[z],
    )
    if rank < 3:
        z_lesion = int(np.argmax(lesion.sum(axis=(1, 2))))
        images = [
            ("T2w", t2),
            ("Real FLAIR", x),
            ("L1", volumes["L1"]),
            ("C", volumes["C"]),
            ("S_w1", sharp),
            ("S_w3", volumes["S_w3"]),
        ]
        images += [(name, blends[name]) for name in ("G-b", "Global") if name in blends]
        plot_slices(
            [(name, img[z_lesion]) for name, img in images],
            output / f"{case}_comparison.png",
            f"{case} | maximum label area, axial z={z_lesion+z_offset}",
        )
    return dict(
        case_id=case,
        FH_vol=vol,
        largest_FH_mm3=int(largest),
        near_CSF_fraction=near,
        z=z + z_offset,
    )


def match_cases(cases, proc, pred, thresholds, parameters, output):
    rows, review = [], []
    for i, case in enumerate(cases):
        data, volumes, box = load_case(proc, pred, case)
        x = data["flair"].astype(np.float32)
        brain = data["brain"] > 0
        masks = regions(brain, data["label"] > 0)
        stencil = edge_stencil(masks["edge"])
        actual = gradient_on_edge(x, stencil)
        blends = {}
        for method, param in parameters.items():
            if not np.isfinite(param) or method == "DNI":
                continue
            y = blend_at(method, param, volumes, brain)
            if method in ("G-b", "Global"):
                blends[method] = y
            sharpness = gradient_on_edge(y, stencil) / actual
            for name, threshold in thresholds.items():
                vol = fh_components(candidate(x, y, masks["out"], threshold), MIN_SIZE)[
                    0
                ]
                rows.append(
                    dict(
                        case_id=case,
                        method=method,
                        parameter=param,
                        threshold=name,
                        Sh_edge=sharpness,
                        FH_vol=vol,
                    )
                )
        if i < 5:
            review.append(
                review_cases(
                    case,
                    data,
                    volumes,
                    masks,
                    thresholds["pilot_val"],
                    blends,
                    i,
                    output,
                    box[0].start,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(review)


def refine_parameters(cases, proc, pred, curves, crossings, target_sharpness):
    """Use the first scanned crossing and compute edge gradients at the exact target."""
    features = []
    for case in cases:
        data, volumes, _ = load_case(proc, pred, case)
        x = data["flair"].astype(np.float32)
        edge = regions(data["brain"] > 0, data["label"] > 0)["edge"]
        stencil = edge_stencil(edge)
        points = [v for lo, hi in zip(stencil[::3], stencil[1::3]) for v in (lo, hi)]
        mu, sharp = volumes["C"], volumes["S_w1"]
        m = np.stack([mu[i] for i in points])
        difference = np.stack([sharp[i] for i in points]) - m
        scores = {
            "G-b": np.stack([volumes["b"][i] for i in points]),
            "G-mc": np.sqrt(np.stack([volumes["mc_var"][i] for i in points])),
            "G-dis": np.abs(difference),
        }
        features.append(
            (
                m,
                difference,
                scores,
                np.stack(stencil[2::3]),
                gradient_on_edge(x, stencil),
            )
        )
    parameters = {}
    for method, (initial, _) in crossings.items():
        if method == "DNI" or not np.isfinite(initial):
            continue

        def objective(p):
            values = []
            for m, difference, scores, steps, real in features:
                gate = p if method == "Global" else np.exp(-scores[method] / p)
                blend = m + gate * difference
                grad = (blend[1::2] - blend[::2]) / steps
                values.append(np.sqrt((grad * grad).sum(axis=0)).mean() / real)
            return float(np.mean(values)) - target_sharpness

        grid = curves.loc[
            (curves.threshold == "pilot_val") & (curves.method == method), "parameter"
        ].to_numpy()
        k = np.searchsorted(grid, initial)
        lo, hi = grid[max(0, k - 1)], grid[min(k, len(grid) - 1)]
        parameters[method] = brentq(objective, lo, hi, xtol=1e-7)
    return parameters


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--proc", type=Path, default=Path("proc"))
    p.add_argument("--results", type=Path, default=Path("results/pilot/p2/b_eval"))
    args = p.parse_args()
    out = args.results
    stage = json.loads((out / "thresholds.json").read_bytes())
    base, scan = [pd.read_csv(out / f"{n}.csv") for n in ("per_case", "fusion_scan")]
    pilot = base[base.threshold == "pilot_val"].groupby("method").Sh_edge.mean()
    start, scale = pilot.C, pilot.S_w1 - pilot.C
    if abs(scale) < 1e-9:
        raise ValueError("C and S_w1 have identical sharpness; R is undefined")
    if not scale > 0:
        print("S_w1 is less sharp than C. R is relative to these observed endpoints.")
    dni = []
    for method, param in zip(
        ("C", "DNI-0.2", "DNI-0.4", "DNI-0.6", "DNI-0.8", "S_w1"), np.linspace(0, 1, 6)
    ):
        dni.append(
            base.loc[
                base.method == method, ["case_id", "threshold", "Sh_edge", "FH_vol"]
            ].assign(method="DNI", parameter=param)
        )
    curves = (
        pd.concat([scan, *dni])
        .groupby(["threshold", "method", "parameter"], as_index=False)[
            ["Sh_edge", "FH_vol"]
        ]
        .mean()
    )
    curves["R"] = (curves.Sh_edge - start) / scale
    curves.to_csv(out / "fusion_curves.csv", index=False)
    crossings = {
        name: crossing(table.sort_values("parameter"))
        for name, table in curves[curves.threshold == "pilot_val"].groupby("method")
    }
    pd.DataFrame(
        [(m, p, n) for m, (p, n) in crossings.items()],
        columns=["method", "parameter", "crossing_count"],
    ).to_csv(out / "crossings.csv", index=False)
    parameters = refine_parameters(
        stage["cases"],
        args.proc,
        args.input / "preds",
        curves,
        crossings,
        start + TARGET * scale,
    )
    matched, review = match_cases(
        stage["cases"],
        args.proc,
        args.input / "preds",
        stage["thresholds"],
        parameters,
        out,
    )
    matched["R"] = (matched.Sh_edge - start) / scale
    matched.to_csv(out / "matched_per_case.csv", index=False)
    (
        matched.groupby(["threshold", "method", "parameter"], as_index=False)[
            ["Sh_edge", "R", "FH_vol"]
        ]
        .mean()
        .to_csv(out / "matched.csv", index=False)
    )
    review.to_csv(out / "review.csv", index=False)
    plot_curves(curves, out)
    plot_mae(base, out)


if __name__ == "__main__":
    main()
