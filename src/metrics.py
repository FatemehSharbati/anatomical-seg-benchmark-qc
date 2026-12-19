"""Overlap and surface metrics for segmentation benchmarking."""
import numpy as np
from scipy.spatial.distance import cdist


def _check_same_shape(pred, target, fn_name):
    """Fail loudly instead of silently broadcasting mismatched masks."""
    if pred.shape != target.shape:
        raise ValueError(
            f"{fn_name}: pred and target shapes differ: {pred.shape} vs {target.shape}"
        )


def dice_score(pred, target):
    """Dice coefficient for two binary masks. Empty/empty -> 1.0."""
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    _check_same_shape(pred, target, "dice_score")
    inter = np.logical_and(pred, target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)


def _surface_voxels(mask):
    """Voxels of a binary mask that touch the background (6-connectivity).

    The outside of the volume counts as background, so voxels on the
    volume boundary are surface too. Without that, a mask filling the
    whole volume has no surface at all and hausdorff95 crashes inside
    cdist instead of returning 0 for two identical full masks.
    """
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1, constant_values=False)
    touches_background = (
        ~padded[:-2, 1:-1, 1:-1] | ~padded[2:, 1:-1, 1:-1]
        | ~padded[1:-1, :-2, 1:-1] | ~padded[1:-1, 2:, 1:-1]
        | ~padded[1:-1, 1:-1, :-2] | ~padded[1:-1, 1:-1, 2:]
    )
    return np.argwhere(mask & touches_background).astype(float)


def hausdorff95(pred, target, spacing=(1.0, 1.0, 1.0)):
    """95th-percentile Hausdorff distance in mm. NaN if either mask is empty.

    spacing is one value per volume axis, in axis order (z, y, x).
    """
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    _check_same_shape(pred, target, "hausdorff95")
    if pred.ndim != 3:
        raise ValueError(f"hausdorff95: expected 3D masks, got {pred.ndim}D")
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,):
        raise ValueError(f"hausdorff95: spacing must have 3 values, got {spacing.shape}")
    if np.any(spacing <= 0):
        raise ValueError(f"hausdorff95: spacing must be positive, got {spacing}")
    if not pred.any() or not target.any():
        return float("nan")
    s_pred = _surface_voxels(pred) * spacing
    s_target = _surface_voxels(target) * spacing
    # subsample for speed on large surfaces
    rng = np.random.default_rng(0)
    if len(s_pred) > 2000:
        s_pred = s_pred[rng.choice(len(s_pred), 2000, replace=False)]
    if len(s_target) > 2000:
        s_target = s_target[rng.choice(len(s_target), 2000, replace=False)]
    d1 = cdist(s_pred, s_target).min(axis=1)
    d2 = cdist(s_target, s_pred).min(axis=1)
    return float(max(np.percentile(d1, 95), np.percentile(d2, 95)))


def volume_similarity(pred, target):
    """1 - |V_pred - V_target| / (V_pred + V_target). Empty/empty -> 1.0."""
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    _check_same_shape(pred, target, "volume_similarity")
    vp = float(pred.sum())
    vt = float(target.sum())
    if vp + vt == 0:
        return 1.0
    return float(1.0 - abs(vp - vt) / (vp + vt))


def score_labels(pred_labels, target_labels, spacing=(1.0, 1.0, 1.0)):
    """Score every non-zero label id present in either volume.

    Returns {label_id: {"dice": ..., "hd95": ..., "vol_sim": ...}}.
    """
    pred_labels = np.asarray(pred_labels)
    target_labels = np.asarray(target_labels)
    _check_same_shape(pred_labels, target_labels, "score_labels")
    ids = sorted(set(np.unique(pred_labels).tolist()) | set(np.unique(target_labels).tolist()))
    ids = [i for i in ids if i != 0]
    out = {}
    for i in ids:
        p = pred_labels == i
        t = target_labels == i
        out[int(i)] = {
            "dice": dice_score(p, t),
            "hd95": hausdorff95(p, t, spacing),
            "vol_sim": volume_similarity(p, t),
        }
    return out
