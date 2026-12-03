"""Subject-level fidelity and sharpness. SSIM uses brain-only local moments."""

import numpy as np
from scipy import ndimage as ndi
from src.eval.hallucination import regions, lesion_endpoints


def ratio(n, d):
    return float(n / d) if d != 0 else np.nan


def masked_ssim(x, pred, brain):
    # Uniform 7^3 windows, population moments, unit data range. Average over
    # brain centers only; renormalize truncated windows at the mask boundary.
    def smooth(a):
        return ndi.uniform_filter(a.astype(np.float64), size=7, mode="constant")

    weights = smooth(brain)[brain]

    def moment(a):
        return smooth(np.where(brain, a, 0))[brain] / weights

    m1, m2 = moment(x), moment(pred)
    v1 = np.maximum(moment(x * x) - m1 * m1, 0)
    v2 = np.maximum(moment(pred * pred) - m2 * m2, 0)
    cov = moment(x * pred) - m1 * m2
    return float(
        np.mean(
            ((2 * m1 * m2 + 0.01**2) * (2 * cov + 0.03**2))
            / ((m1 * m1 + m2 * m2 + 0.01**2) * (v1 + v2 + 0.03**2))
        )
    )


def gradient(volume):
    return np.sqrt(sum(g * g for g in np.gradient(volume)))


def evaluate(real, prediction, brain, label, *, threshold, delta=0.10, v_min=10):
    x, pred = np.asarray(real, np.float32), np.asarray(prediction, np.float32)
    brain, lesion = np.asarray(brain, bool), np.asarray(label) > 0
    if x.ndim != 3 or not (x.shape == pred.shape == brain.shape == lesion.shape):
        raise ValueError("All inputs must have matching 3D geometry")
    if not brain.any() or not np.isfinite(x).all() or not np.isfinite(pred).all():
        raise ValueError("Invalid intensity values or empty brain")
    masks = regions(brain, lesion)
    err = np.abs(x - pred)
    mae = np.mean(err[brain], dtype=np.float64)
    mse = np.mean((err[brain]) ** 2, dtype=np.float64)
    cr_err = np.nan
    if lesion.any() and masks["out"].any():
        cr = ratio(x[lesion].mean(), x[masks["out"]].mean())
        cr_pred = ratio(pred[lesion].mean(), pred[masks["out"]].mean())
        cr_err = ratio(abs(cr_pred - cr), cr)
    gx, gp = gradient(x), gradient(pred)

    def sharpness(region):
        return ratio(gp[region].mean(), gx[region].mean()) if region.any() else np.nan

    results = dict(
        MAE=mae,
        PSNR=-10 * np.log10(mse) if mse else np.inf,
        SSIM=masked_ssim(x, pred, brain),
        MAE_lesion=np.mean(err[lesion], dtype=np.float64) if lesion.any() else np.nan,
        CR_err=cr_err,
        Sh_edge=sharpness(masks["edge"]),
        Sh_brain=sharpness(masks["inner"]),
    )
    endpoints, fh = lesion_endpoints(x, pred, lesion, masks, threshold, delta, v_min)
    return {**results, **endpoints}, fh
