"""Configured near-field road-height diagnostic: two-view photometric plane sweep.
Select road behind the tyres, compare band-pass intensities across height hypotheses.
"""

from solve import *
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache


def mask_footprints(mask, uv):
    """Require all four bilinear source taps; uv uses integer pixel centres."""
    shape = uv.shape[:-1]
    xy = np.asarray(uv).reshape(-1, 2)
    finite = np.isfinite(xy).all(1)
    ij = np.floor(np.where(finite[:, None], xy, 0)).astype(np.int64)
    x, y = ij.T
    good = finite & (x >= 0) & (y >= 0) & (x + 1 < mask.shape[1]) & (y + 1 < mask.shape[0])
    ii = np.flatnonzero(good)
    good[ii] &= ((mask[y[ii], x[ii]] > 0) & (mask[y[ii], x[ii]+1] > 0)
                 & (mask[y[ii]+1, x[ii]] > 0) & (mask[y[ii]+1, x[ii]+1] > 0))
    return good.reshape(shape)


def measure(s):
    policy = s.config.data["ground"]
    if policy is None:
        raise ValueError("ground phase is disabled until a vehicle-specific ROI is configured")
    c = CAMS.index(policy["camera"])
    mask_path = OUT / "masks" / f"{CAMS[c]}.png"
    mask = cv.imread(str(mask_path), cv.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != tuple(s.sizes[c, ::-1]):
        raise ValueError("ground requires the configured native body mask")
    if not s.config.legacy and digest(mask_path) != s.config.data["cameras"][CAMS[c]]["mask"]["sha256"]:
        raise ValueError("ground mask differs from the configured source mask")
    ix = np.flatnonzero(s.valid)
    cams, cent = s.poses()
    ego = (
        Rot.from_euler("z", s.base[:, 2:3]).as_matrix() @ Rot.from_rotvec(s.dtfr[:, :3]).as_matrix()
    )
    t = np.pad(s.base[:, :2], ((0, 0), (0, 1))) + s.dtfr[:, 3:]
    x, y = np.meshgrid(np.linspace(*policy["x_range_m"]), np.linspace(*policy["y_range_m"]))
    z = np.linspace(*policy["z_range_m"])
    G = np.stack(np.broadcast_arrays(x[None], y[None], z[:, None, None]), -1).reshape((-1, 3))
    p = s.cam[c]

    @lru_cache(maxsize=12)
    def image(k):
        a = cv.imread(str(DATA / "frames" / CAMS[c] / f"{s.fr[k]['ns'][c]:06d}.jpg"), 0).astype("f")
        g = cv.GaussianBlur(a, (0, 0), 4)
        base = cv.GaussianBlur(a, (0, 0), 0.8)
        return np.clip(
            (base - g) / np.sqrt(np.maximum(3.0, cv.GaussianBlur((base - g) ** 2, (0, 0), 7))),
            -3,
            3,
        )

    def sample(k, X):
        U = X - cent[6 * k + c]
        D = U @ cams[6 * k + c]
        rho = np.linalg.norm(D[:, :2], axis=1)
        th = np.arctan2(rho, D[:, 2])
        t2 = th**2
        uv = D[:, :2] * (th * (1 + t2 * (p[4] + t2 * p[5])) / rho)[:, None] * p[:2] + p[2:4]
        row = (uv[:, 1] / s.sizes[c, 1] - 0.5) * p[15]
        yaw = row * s.base[k, 5]
        co = np.cos(yaw)
        si = np.sin(yaw)
        origin = s.base[k, :2] + s.dtfr[k, 3:5] + (s.dt[k, c] + p[14]) * s.base[k, 3:5]
        a = X[:, :2] - origin - row[:, None] * s.base[k, 3:5]
        U[:, :2] = (
            np.column_stack((co * a[:, 0] + si * a[:, 1], -si * a[:, 0] + co * a[:, 1]))
            + origin
            - cent[6 * k + c, :2]
        )
        D = U @ cams[6 * k + c]
        rho = np.linalg.norm(D[:, :2], axis=1)
        th = np.arctan2(rho, D[:, 2])
        t2 = th**2
        uv = D[:, :2] * (th * (1 + t2 * (p[4] + t2 * p[5])) / rho)[:, None] * p[:2] + p[2:4]
        uv = (uv - 0.5).astype("f").reshape((len(z), -1, 2))
        support = np.ones(uv.shape[:-1], bool) if s.config.legacy else mask_footprints(mask, uv)
        return cv.remap(image(k), uv, None, cv.INTER_LINEAR), support

    def pair(ij):
        a, b = ij
        X = G @ ego[a].T + t[a]
        (u, su), (v, sv) = sample(a, X), sample(b, X)
        # Every height uses the same supported road samples; masks cannot make
        # one height win simply by discarding different pixels.
        common = np.all(su & sv, axis=0)
        count = int(common.sum())
        if count < policy["min_valid_samples"]:
            return [a, b, 0., -1., 0., count]
        u, v = u[:, common], v[:, common]
        n = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
        j = int(n.argmax())
        return [a, b, float(z[j]), float(n[j]), float(n[j] - np.percentile(n, 25)), count]

    pairs = [
        (a, b)
        for a, b in zip(ix[:-1], ix[1:])
        if s.fr[a]["seg"] == s.fr[b]["seg"] and np.linalg.norm(t[a] - t[b]) < policy["max_pair_distance_m"]
    ]
    results = np.array(list(ThreadPoolExecutor(3).map(pair, pairs))).reshape(-1, 6)
    ok = ((results[:, 3] > policy["min_score"]) & (results[:, 4] > policy["min_prominence"])
          & (abs(results[:, 2]) < policy["max_abs_height_m"]) & (results[:, 5] >= policy["min_valid_samples"]))
    vals = results[ok, 2]
    res = dict(
        config_sha256=s.config.sha256,
        height=float(np.median(vals)) if len(vals) else None,
        quantiles=np.percentile(vals, [16, 84]).tolist() if len(vals) else None,
        accepted=int(ok.sum()),
        total=len(ok),
        pairs=results.tolist(),
        mask_full_bilinear_support=not s.config.legacy,
        min_valid_samples=policy["min_valid_samples"],
    )
    json.dump(res, open(s.w / "ground.json", "w"))
    if not len(vals):
        raise ValueError("no supported ground pair passed; height and alignment remain unavailable")
    print(
        s.split,
        "road height",
        res["height"],
        res["quantiles"],
        res["accepted"],
        res["total"],
        flush=True,
    )


if __name__ == "__main__":
    for sp in ["all", "A", "B"]:
        measure(Scene(sp).load())
