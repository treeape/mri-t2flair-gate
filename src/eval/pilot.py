"""Evaluate the P2 handoff and scan fusion on the ten pilot validation cases."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.dataset import VOLUME_SHAPE, read_case, split_cases
from src.eval.hallucination import fh_components, regions
from src.eval.metrics import evaluate, gradient
from src.eval.run_eval import crop, pooled_threshold
from src.fusion.fuse import fuse


RUNS = {
    "L1": "L1_t2_s42",
    "C": "C_t2_s42",
    "S_w1": "S_t2_w1_s42",
    "S_w3": "S_t2_w3_s42",
    **{f"DNI-{a:.1f}": f"DNI_t2_w1_a{a:.1f}" for a in (0.2, 0.4, 0.6, 0.8)},
}
TAU = np.geomspace(1e-6, 100, 30)
GRIDS = {
    **dict.fromkeys(("G-b", "G-mc", "G-dis"), TAU),
    "Global": np.linspace(0, 1, 51),
}
DELTA, MIN_SIZE, TARGET = 0.10, 10, 0.70


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_case(proc, pred, case, manifest=None, *, runs=None, split="pilot_val"):
    if split not in {"pilot_val", "val"}:
        raise ValueError("This loader is limited to validation predictions")
    if runs is None:
        runs = RUNS
    return load_prediction_case(proc, pred, case, runs, split, manifest)


def load_prediction_case(proc, pred, case, runs, split, manifest):
    data = read_case(proc, case, ("flair", "brain", "label", "t2"))
    brain = data["brain"] > 0
    box = crop(brain | (data["label"] > 0))
    volumes = {}
    for method, run in runs.items():
        record = manifest["runs"][run]["cases"][case] if manifest is not None else None
        volumes.update(read_prediction(pred / run / split / f"{case}.npz", method, brain, box, record))
    return ({k: np.ascontiguousarray(v[box]) for k, v in data.items()}, volumes, box)


def read_prediction(path, method, brain, box, record):
    if record is not None and (path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]):
        raise ValueError(f"{path}: inconsistent with handoff checksum")
    keys = ("mu", "b", "mc_var") if method == "C" else ("x",)
    volumes = {}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(keys):
            raise ValueError(f"{path}: unexpected keys")
        for key in keys:
            array = archive[key]
            if (
                array.shape != VOLUME_SHAPE
                or array.dtype != np.float16
                or not np.isfinite(array).all()
                or np.any(array[~brain] != 0)
            ):
                raise ValueError(f"{path}: invalid {key} geometry, type, intensity or mask")
            if (key == "b" and np.any(array[brain] <= 0)) or (
                key == "mc_var" and (array.min() < 0 or array.max() == 0)
            ):
                raise ValueError(f"{path}: invalid uncertainty values")
            volumes[method if key in ("x", "mu") else key] = np.ascontiguousarray(array[box], dtype=np.float32)
    return volumes


def ause_curve(error, score, retained):
    """Retained mean error at each count, averaging tied ranks."""
    order = np.argsort(score, kind="stable")
    scores, errors = score[order], error[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]) + 1, len(scores)]
    prefix = np.r_[0.0, np.cumsum(errors, dtype=np.float64)[ends - 1]]
    return np.interp(retained, np.r_[0, ends], prefix) / retained


def uncertainty(x, sharp, mu, b, variance, brain, fh):
    error = np.abs(sharp[brain] - x[brain])
    signals = {
        "b": b[brain],
        "sqrt(mc_var)": np.sqrt(variance[brain]),
        "|S-mu|": np.abs(sharp[brain] - mu[brain]),
        "|grad mu|": gradient(mu)[brain],
    }
    labels = {"abs_error_gt_0.10": error > 0.10, "S_w1_FH": fh[brain]}
    fraction = np.linspace(1, 0.01, 100)
    retained = np.maximum(1, (fraction * len(error)).astype(np.int64))
    oracle = ause_curve(error, error, retained)
    results = []
    for signal, score in signals.items():
        ause = float(
            np.trapz(
                (ause_curve(error, score, retained) - oracle) / error.mean(),
                x=1 - fraction,
            )
        )
        for target, truth in labels.items():
            positive = int(truth.sum())
            auc = roc_auc_score(truth, score) if 0 < positive < len(truth) else np.nan
            ap = average_precision_score(truth, score) if positive else np.nan
            results.append(
                dict(
                    signal=signal,
                    target=target,
                    positive=positive,
                    n=len(truth),
                    AUROC=auc,
                    AUPRC=ap,
                    AUSE=ause if target == "abs_error_gt_0.10" else np.nan,
                )
            )
    return results


def blend_at(method, p, volumes, brain):
    return fuse(
        method,
        volumes["C"],
        volumes["S_w1"],
        brain,
        alpha=p if method == "Global" else None,
        tau=p if method != "Global" else None,
        b=volumes["b"],
        mc_var=volumes["mc_var"],
    )


def edge_stencil(edge):
    coords = np.nonzero(edge)
    indices = []
    for axis, size in enumerate(edge.shape):
        lo, hi = list(coords), list(coords)
        lo[axis] = np.maximum(coords[axis] - 1, 0)
        hi[axis] = np.minimum(coords[axis] + 1, size - 1)
        indices.extend((tuple(lo), tuple(hi), (hi[axis] - lo[axis]).astype(np.float32)))
    return indices


def gradient_on_edge(values, stencil):
    terms = [
        ((values[hi] - values[lo]) / step) ** 2
        for lo, hi, step in zip(stencil[::3], stencil[1::3], stencil[2::3])
    ]
    return np.sqrt(sum(terms)).mean()


def scan_case(case, x, volumes, masks, thresholds):
    mu, sharp = volumes["C"], volumes["S_w1"]
    stencil = edge_stencil(masks["edge"])
    real_sharpness = gradient_on_edge(x, stencil)
    possible = masks["out"] & (np.maximum(mu, sharp) >= min(thresholds.values()) - 1e-6)
    possible &= np.maximum(mu, sharp) - x >= DELTA - 1e-6
    if possible.any():
        box = crop(possible, pad=0)
        support = possible[box]
        real = x[box][support]
        a, d = mu[box][support], (sharp[box] - mu[box])[support]
        candidates = np.zeros(support.shape, dtype=bool)
    rows = []
    for method, grid in GRIDS.items():
        if method != "Global":
            signal = {
                "G-b": volumes["b"],
                "G-mc": np.sqrt(volumes["mc_var"]),
                "G-dis": np.abs(sharp - mu),
            }[method]
        for param in grid:
            if method == "Global":
                edge_values = None
            else:
                edge_values = signal

            def at(index):
                gate = (
                    param
                    if edge_values is None
                    else np.exp(-edge_values[index] / param)
                )
                return mu[index] + gate * (sharp[index] - mu[index])

            terms = [
                ((at(hi) - at(lo)) / step) ** 2
                for lo, hi, step in zip(stencil[::3], stencil[1::3], stencil[2::3])
            ]
            sharpness = float(np.sqrt(sum(terms)).mean() / real_sharpness)
            fh = dict.fromkeys(thresholds, 0)
            if possible.any():
                gate = (
                    param
                    if edge_values is None
                    else np.exp(-signal[box][support] / param)
                )
                pred = a + gate * d
                for name, threshold in thresholds.items():
                    candidates[support] = (
                        (pred > threshold)
                        & (real <= threshold)
                        & (pred - real >= DELTA)
                    )
                    fh[name] = fh_components(candidates, MIN_SIZE)[0]
            rows.extend(
                dict(
                    case_id=case,
                    method=method,
                    parameter=param,
                    threshold=name,
                    Sh_edge=sharpness,
                    FH_vol=vol,
                )
                for name, vol in fh.items()
            )
    return rows


def evaluate_case(job):
    case, proc, pred, thresholds, manifest = job
    data, volumes, _ = load_case(proc, pred, case, manifest)
    x, brain, label = data["flair"].astype(np.float32), data["brain"] > 0, data["label"]
    masks = regions(brain, label > 0)
    base, uncertain = [], []
    for method in RUNS:
        metrics, fh = evaluate(
            x, volumes[method], brain, label, threshold=thresholds["pilot_val"]
        )
        base.append(dict(case_id=case, method=method, threshold="pilot_val", **metrics))
        if method == "S_w1":
            uncertain = [
                dict(case_id=case, **r)
                for r in uncertainty(
                    x,
                    volumes[method],
                    volumes["C"],
                    volumes["b"],
                    volumes["mc_var"],
                    brain,
                    fh,
                )
            ]
        t = thresholds["val"]
        candidate = (
            masks["out"]
            & (volumes[method] > t)
            & (x <= t)
            & ((volumes[method] - x) >= DELTA)
        )
        base.append(
            dict(
                case_id=case,
                method=method,
                threshold="val",
                Sh_edge=metrics["Sh_edge"],
                FH_vol=fh_components(candidate, MIN_SIZE)[0],
                MAE=metrics["MAE"],
            )
        )
    return base, uncertain, scan_case(case, x, volumes, masks, thresholds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--out", type=Path, default=Path("results/pilot/p2/b_eval"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    pred = args.input / "preds"
    cases = split_cases(args.split, "pilot_val")
    manifest = json.loads((args.input / "report/verification.json").read_bytes())
    if (
        list(cases) != manifest["case_ids"]
        or len(cases) != 10
        or digest(args.split) != manifest["split_sha256"]
        or set(manifest["runs"]) != set(RUNS.values())
    ):
        raise ValueError("P2 results do not match the fixed pilot split")
    for method, run in RUNS.items():
        run_dir = pred / run
        meta = json.loads((run_dir / "run_meta.json").read_bytes())
        if (
            meta != manifest["runs"][run]["metadata"]
            or meta["run_id"] != run
            or meta["contract_version"] != "v1.0"
            or meta["seed"] != 42
            or meta["splits_exported"] != ["pilot_val"]
            or {p.stem for p in (run_dir / "pilot_val").glob("*.npz")} != set(cases)
        ):
            raise ValueError(f"{method}: invalid split or metadata")
    args.out.mkdir(parents=True, exist_ok=True)
    thresholds, counts = {}, {}
    for cohort in ("pilot_val", "val"):
        thresholds[cohort], counts[cohort] = pooled_threshold(
            args.proc, split_cases(args.split, cohort), 99
        )
        print(cohort, thresholds[cohort], counts[cohort], flush=True)
    (args.out / "thresholds.json").write_text(
        json.dumps(
            dict(
                thresholds=thresholds,
                voxel_counts=counts,
                delta=DELTA,
                v_min=MIN_SIZE,
                cases=cases,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    metrics, uncertain, scan = [], [], []
    jobs = [(case, args.proc, pred, thresholds, manifest) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (m, u, s) in enumerate(pool.map(evaluate_case, jobs), 1):
            metrics.extend(m)
            uncertain.extend(u)
            scan.extend(s)
            print(f"{i}/{len(cases)} cases verified and evaluated", flush=True)
    for name, rows in [
        ("per_case", metrics),
        ("uncertainty", uncertain),
        ("fusion_scan", scan),
    ]:
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
