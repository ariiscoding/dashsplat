"""Select explicitly supported or labelled inferred training-view seed pixels.

This NumPy-only helper does not infer depth, create geometry, access photographs,
or claim that a semantic mask establishes staticity. Callers supply fixed
training-only priors; heldout images must never enter candidate selection.
"""

import numbers

import numpy as np


def select_seed_pixels(pred, target, alpha, allow, depth, component, road, sky,
                       *, max_count, rng, near, fallback_depth=0):
    """Return (rows, columns, depths, origin kinds) for a bounded seed proposal.

    Kind 2 uses positive composite raycast depth (component 0 or 1). Kind 3
    borrows the caller's explicit depth prior only for missing-depth, non-road,
    non-sky pixels. The latter is estimated geometry, not measured support.
    Uncovered road with no composite depth is never seeded. A zero fallback
    disables inferred candidates. RGB and alpha are floats in [0,1], masks are
    bool, and component is an integer array containing -1 (miss), 0, or 1.

    Residual and alpha thresholds are fixed. Candidate selection is independent
    of holdout scores and deterministic for the supplied NumPy Generator state.
    """
    pred, target, alpha, depth, component = map(np.asarray, (pred, target, alpha, depth, component))
    allow, road, sky = map(np.asarray, (allow, road, sky))
    if pred.ndim != 3 or pred.shape[-1] != 3 or min(pred.shape[:2]) == 0 or target.shape != pred.shape:
        raise ValueError("seed RGB arrays must share a nonempty HxWx3 pixel grid")
    shape = pred.shape[:2]
    if any(a.shape != shape for a in (alpha, allow, depth, component, road, sky)):
        raise ValueError("all seed priors must share the RGB pixel grid")
    if any(a.dtype != np.bool_ for a in (allow, road, sky)):
        raise ValueError("allow, road and sky must be boolean masks")
    for a in (pred, target, alpha):
        if a.dtype.kind != "f" or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
            raise ValueError("seed RGB and alpha must be finite floats in [0,1]")
    if depth.dtype.kind not in "if" or not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError("seed depth must be finite and nonnegative, with zero for missing")
    if component.dtype.kind not in "iu" or not np.isin(component, [-1, 0, 1]).all():
        raise ValueError("seed component must contain integer -1, 0 or 1")
    if (not isinstance(max_count, numbers.Integral) or isinstance(max_count, (bool, np.bool_))
            or max_count < 0):
        raise ValueError("max_count must be a nonnegative integer")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("seed selection requires an explicit NumPy Generator")
    if (not isinstance(near, numbers.Real) or isinstance(near, (bool, np.bool_))
            or not np.isfinite(near) or near <= 0):
        raise ValueError("near must be finite and positive")
    if (not isinstance(fallback_depth, numbers.Real) or isinstance(fallback_depth, (bool, np.bool_))
            or not np.isfinite(fallback_depth) or fallback_depth < 0
            or (fallback_depth != 0 and fallback_depth <= near)):
        raise ValueError("fallback depth must be zero or finite and beyond near")

    residual = np.abs(pred.astype(np.float64) - target).mean(axis=-1)
    candidates = allow & ~sky & (alpha < .2) & (residual > .08)
    supported = (depth > near) & (component >= 0)
    inferred = (depth == 0) & ~road & (fallback_depth > near)
    flat = np.flatnonzero(candidates & (supported | inferred))
    if len(flat) > max_count:
        flat = np.sort(rng.choice(flat, size=int(max_count), replace=False))
    y, x = np.unravel_index(flat, shape)
    selected_supported = supported[y, x]
    z = np.where(selected_supported, depth[y, x], fallback_depth).astype(np.float64)
    kind = np.where(selected_supported, 2, 3).astype(np.uint8)
    return y, x, z, kind
