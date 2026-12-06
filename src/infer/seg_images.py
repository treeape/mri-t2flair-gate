"""Build the image sources used by the fixed FLAIR segmenter."""

import numpy as np

from src.fusion.fuse import fuse


DIRECT = {
    "C": ("C_t2_s42", "mu"),
    "S_w1": ("S_t2_w1_s42", "x"),
    "S_w3": ("S_t2_w3_s42", "x"),
    "S_w0.3": ("S_t2_w0.3_s42", "x"),
}


def load_prediction(pred, run, case, key, cohort="val"):
    with np.load(pred / run / cohort / f"{case}.npz", allow_pickle=False) as archive:
        return archive[key]


def images_for_case(data, pred, case, methods, parameters, extent, cohort="val"):
    brain = data["brain"][extent] > 0
    for method in methods:
        if method == "Real":
            image = data["flair"][extent]
        elif method in DIRECT:
            run, key = DIRECT[method]
            image = load_prediction(pred, run, case, key, cohort)[extent]
        elif method == "DNI":
            image = load_prediction(
                pred, parameters["DNI"]["run_id"], case, "x", cohort
            )[extent]
        else:
            c_dir = pred / DIRECT["C"][0] / cohort
            with np.load(c_dir / f"{case}.npz", allow_pickle=False) as c:
                mu = c["mu"][extent][brain]
                sharp = load_prediction(pred, DIRECT["S_w1"][0], case, "x", cohort)[
                    extent
                ][brain]
                p = parameters[method]
                image = np.zeros(brain.shape, dtype=np.float32)
                image[brain] = fuse(
                    method,
                    mu,
                    sharp,
                    np.ones(mu.shape, dtype=bool),
                    tau=p.get("tau"),
                    alpha=p.get("alpha"),
                    b=c["b"][extent][brain] if method in {"G-b", "G-rand"} else None,
                    mc_var=c["mc_var"][extent][brain] if method == "G-mc" else None,
                    seed=p.get("seed", 0),
                )
        yield method, image
