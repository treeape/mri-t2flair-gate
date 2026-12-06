"""3D masks and connected-component endpoints on 1 mm isotropic voxels."""

import numpy as np
from scipy import ndimage as ndi

CONNECTED = np.ones((3, 3, 3), dtype=bool)


def ball(radius):
    z, x, y = np.ogrid[-radius : radius + 1, -radius : radius + 1, -radius : radius + 1]
    return z * z + x * x + y * y <= radius * radius


def regions(brain, lesion):
    inner = ndi.binary_erosion(brain, structure=ball(2))
    near = ndi.binary_dilation(lesion, structure=ball(3))
    edge = ndi.binary_dilation(lesion, structure=ball(2)) & ~ndi.binary_erosion(
        lesion, structure=ball(2)
    )
    return {
        "inner": inner,
        "out": inner & ~near,
        "rim": (brain & ~inner) & ~near,
        "edge": edge & brain,
    }


def fh_components(candidate, minimum):
    labels, n = ndi.label(candidate, structure=CONNECTED)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= minimum
    keep[0] = False
    return int(sizes[keep].sum()), int(keep.sum()), keep[labels]


def lesion_components(lesion):
    labels, n = ndi.label(lesion, structure=CONNECTED)
    return labels, np.bincount(labels.ravel(), minlength=n + 1)


def lesion_endpoints(x, pred, lesion, masks, threshold, delta, v_min, *, components=None):
    extra = (pred > threshold) & (x <= threshold) & ((pred - x) >= delta)
    volume, count, fh = fh_components(extra & masks["out"], v_min)
    rim, _, _ = fh_components(extra & masks["rim"], v_min)
    bright = lesion & (x > threshold)
    missed = np.mean(pred[bright] <= threshold) if bright.any() else np.nan
    labels, sizes = lesion_components(lesion) if components is None else components
    hits = np.bincount(labels[pred > threshold].ravel(), minlength=len(sizes))
    eligible = sizes >= 10
    eligible[0] = False
    lcm = np.mean(hits[eligible] < 0.5 * sizes[eligible]) if eligible.any() else np.nan
    return dict(FH_vol=volume, FH_count=count, FH_vol_rim=rim, LMF=missed, LCM=lcm), fh
