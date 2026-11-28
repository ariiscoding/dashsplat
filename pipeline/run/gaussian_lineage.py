"""NumPy lineage for Gaussian row replacement; no model, renderer or file I/O.

Optimizer source indices identify surviving rows. Parent indices additionally
identify split/clone ancestors. Origins record initialization provenance, not
evidence that a trained point still lies on a measured surface.
"""

import numpy as np


def _means(value, name):
    value = np.asarray(value)
    if value.ndim != 2 or value.shape[1] != 3 or value.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric N by 3 array")
    value = value.astype(np.float64, copy=True)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


def _integers(value, count, name, minimum=-1, maximum=None):
    value = np.asarray(value)
    if value.shape != (count,) or value.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array of length {count}")
    if (np.any(value < minimum) or np.any(value > np.iinfo(np.int64).max)
            or (maximum is not None and np.any(value >= maximum))):
        raise ValueError(f"{name} contains an out-of-bounds value")
    return value.astype(np.int64, copy=True)


class Ledger:
    """Track stable IDs and root provenance through densify, seed and prune.

    Optional replacement metadata has one row per *new model* row and applies
    only to parentless seeds. Elsewhere, use -1 sentinels or the inherited value.
    A new parentless seed requires an explicit nonnegative ``new_kind``.
    Unknown source view/pixel metadata is -1. ``event`` describes point birth;
    descendants are labeled "densified", without guessing split versus clone.
    """

    def __init__(self, initial_means, initial_kind):
        positions = _means(initial_means, "initial_means")
        n = len(positions)
        kinds = _integers(initial_kind, n, "initial_kind", minimum=0)
        ids = np.arange(n, dtype=np.int64)
        self._rows = dict(
            unique_id=ids.copy(), root_origin=ids.copy(), root_position=positions,
            origin_kind=kinds, source_view=np.full(n, -1, np.int64),
            source_pixel=np.full((n, 2), -1., np.float64),
            birth_step=np.zeros(n, np.int64), parent_id=np.full(n, -1, np.int64),
            generation=np.zeros(n, np.int64), event=np.full(n, "initial", dtype="U9"))
        self._next_id = n
        self._step = 0

    def __len__(self):
        return len(self._rows["unique_id"])

    def asdict(self):
        """Independent, non-object arrays suitable for np.savez/allow_pickle=False."""
        return {key: value.copy() for key, value in self._rows.items()}

    def replace(self, source_index, parent_index, new_means, step,
                new_kind=None, new_view=None, new_pixel=None):
        """Atomically replace the ledger using indices into the old model.

        Survivors preserve their unique ID and birth metadata. New descendants
        inherit their parent's root; parentless seeds establish a new root at
        their creation position. A duplicated survivor must instead be encoded
        as source=-1, parent=its old row, so unique IDs cannot silently collide.
        """
        positions = _means(new_means, "new_means")
        n, old_n = len(positions), len(self)
        source = _integers(source_index, n, "source_index", maximum=old_n)
        parent = _integers(parent_index, n, "parent_index", maximum=old_n)
        if (isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer))
                or step < self._step or step > np.iinfo(np.int64).max):
            raise ValueError("step must be a nondecreasing nonnegative integer")
        surviving = source >= 0
        if np.any(parent[surviving] != source[surviving]):
            raise ValueError("surviving source and parent indices must agree")
        if len(np.unique(source[surviving])) != int(surviving.sum()):
            raise ValueError("duplicate survivor IDs; encode clones as new descendants")
        known = parent >= 0
        fresh = ~known
        if np.any(fresh) and new_kind is None:
            raise ValueError("parentless seeds require explicit new_kind")

        rows = {key: np.empty((n, *value.shape[1:]), dtype=value.dtype)
                for key, value in self._rows.items()}
        for key, value in self._rows.items():
            rows[key][known] = value[parent[known]]
        rows["source_view"][fresh] = -1
        rows["source_pixel"][fresh] = -1
        for supplied, key, name in ((new_kind, "origin_kind", "new_kind"),
                                    (new_view, "source_view", "new_view")):
            if supplied is None:
                continue
            values = _integers(supplied, n, name)
            if key == "origin_kind" and np.any(values[fresh] < 0):
                raise ValueError("parentless seeds require nonnegative new_kind")
            if np.any(known & (values != -1) & (values != rows[key])):
                raise ValueError(f"{name} must not overwrite inherited origin metadata")
            rows[key][fresh] = values[fresh]
        if new_pixel is not None:
            pixels = np.asarray(new_pixel)
            if (pixels.shape != (n, 2) or pixels.dtype.kind not in "fiu"
                    or not np.isfinite(pixels).all()
                    or not np.all(np.all(pixels >= 0, axis=1) | np.all(pixels == -1, axis=1))):
                raise ValueError("new_pixel must be finite N by 2 pixels or paired -1 sentinels")
            unknown = np.all(pixels == -1, axis=1)
            if np.any(known & ~unknown & np.any(pixels != rows["source_pixel"], axis=1)):
                raise ValueError("new_pixel must not overwrite inherited origin metadata")
            rows["source_pixel"][fresh] = pixels[fresh]

        created = ~surviving
        count = int(created.sum())
        rows["unique_id"][created] = np.arange(self._next_id, self._next_id + count)
        rows["birth_step"][created] = step
        child = created & known
        rows["parent_id"][child] = self._rows["unique_id"][parent[child]]
        rows["generation"][child] += 1
        rows["event"][child] = "densified"
        rows["root_origin"][fresh] = rows["unique_id"][fresh]
        rows["root_position"][fresh] = positions[fresh]
        rows["parent_id"][fresh] = -1
        rows["generation"][fresh] = 0
        rows["event"][fresh] = "seeded"
        self._rows = rows
        self._next_id += count
        self._step = int(step)

    def diagnostics(self, current_means):
        """JSON-finite displacement summaries grouped by initialization kind.

        Distances are measured from each row's root creation position in model
        units, never implicitly metres. Per-root data remains in ``asdict``.
        """
        positions = _means(current_means, "current_means")
        if len(positions) != len(self):
            raise ValueError("current_means length must match the ledger")
        distance = np.linalg.norm(positions - self._rows["root_position"], axis=1)
        if not np.isfinite(distance).all():
            raise ValueError("root displacement must be finite")
        groups = {}
        for kind in np.unique(self._rows["origin_kind"]):
            values = distance[self._rows["origin_kind"] == kind]
            groups[str(int(kind))] = dict(count=len(values), mean=float(values.mean()),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(values.max()))
        return dict(points=len(self), units="model_units", by_origin_kind=groups)
