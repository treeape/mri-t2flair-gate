"""Subject-level fidelity and sharpness. SSIM uses brain-only local moments."""

import numpy as np
from scipy import ndimage as ndi
from src.eval.hallucination import lesion_components, regions, lesion_endpoints


def ratio(n, d):
    return float(n / d) if d != 0 else np.nan


class MaskedSSIM:
    """Uniform 7³ windows with brain-only moments and unit intensity range."""

    def __init__(self, real, brain):
        self.real, self.brain = real, brain
        self.weights = self.smooth(brain)[brain]
        self.mean = self.moment(real)
        self.variance = np.maximum(self.moment(real * real) - self.mean * self.mean, 0)

    @staticmethod
    def smooth(values):
        return ndi.uniform_filter(values.astype(np.float64, copy=False), size=7, mode="constant")

    def moment(self, values):
        return self.smooth(np.where(self.brain, values, 0))[self.brain] / self.weights

    def score(self, pred):
        m1, m2 = self.mean, self.moment(pred)
        v1, v2 = self.variance, np.maximum(self.moment(pred * pred) - m2 * m2, 0)
        cov = self.moment(self.real * pred) - m1 * m2
        return float(np.mean(
            ((2 * m1 * m2 + 0.01**2) * (2 * cov + 0.03**2))
            / ((m1 * m1 + m2 * m2 + 0.01**2) * (v1 + v2 + 0.03**2))
        ))


def masked_ssim(x, pred, brain):
    return MaskedSSIM(x, brain).score(pred)


def gradient(volume):
    return np.sqrt(sum(g * g for g in np.gradient(volume)))


class MetricReference:
    """Reuse the same real image, anatomy and local moments for many predictions."""

    def __init__(self, real, brain, label):
        self.real = np.asarray(real, np.float32)
        self.brain, self.lesion = np.asarray(brain, bool), np.asarray(label) > 0
        if self.real.ndim != 3 or not (self.real.shape == self.brain.shape == self.lesion.shape):
            raise ValueError("All inputs must have matching 3D geometry")
        if not self.brain.any() or not np.isfinite(self.real).all():
            raise ValueError("Invalid intensity values or empty brain")
        self.masks = regions(self.brain, self.lesion)
        self.components = lesion_components(self.lesion)
        self.ssim = MaskedSSIM(self.real, self.brain)
        gx = gradient(self.real)
        self.sharpness = {
            key: gx[mask].mean() for key, mask in self.masks.items()
            if key in {"edge", "inner"} and mask.any()
        }
        self.has_lesion = self.lesion.any()
        self.cr = ratio(self.real[self.lesion].mean(), self.real[self.masks["out"]].mean()) if (
            self.has_lesion and self.masks["out"].any()
        ) else None

    def evaluate(self, prediction, *, threshold, delta=0.10, v_min=10):
        pred = np.asarray(prediction, np.float32)
        if pred.shape != self.real.shape:
            raise ValueError("All inputs must have matching 3D geometry")
        if not np.isfinite(pred).all():
            raise ValueError("Invalid prediction intensities")
        err = np.abs(self.real - pred)
        brain_err = err[self.brain]
        mae = np.mean(brain_err, dtype=np.float64)
        mse = np.mean(brain_err ** 2, dtype=np.float64)
        cr_err = np.nan
        if self.cr is not None:
            cr_pred = ratio(pred[self.lesion].mean(), pred[self.masks["out"]].mean())
            cr_err = ratio(abs(cr_pred - self.cr), self.cr)
        gp = gradient(pred)

        def sharpness(key):
            return ratio(gp[self.masks[key]].mean(), self.sharpness[key]) if key in self.sharpness else np.nan

        results = dict(
            MAE=mae,
            PSNR=-10 * np.log10(mse) if mse else np.inf,
            SSIM=self.ssim.score(pred),
            MAE_lesion=np.mean(err[self.lesion], dtype=np.float64) if self.has_lesion else np.nan,
            CR_err=cr_err,
            Sh_edge=sharpness("edge"),
            Sh_brain=sharpness("inner"),
        )
        endpoints, fh = lesion_endpoints(
            self.real, pred, self.lesion, self.masks, threshold, delta, v_min, components=self.components
        )
        return {**results, **endpoints}, fh


def evaluate(real, prediction, brain, label, *, threshold, delta=0.10, v_min=10):
    return MetricReference(real, brain, label).evaluate(prediction, threshold=threshold, delta=delta, v_min=v_min)
