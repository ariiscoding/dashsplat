"""Select clock-matched keyframes, apply configured body masks, and match RootSIFT."""

import os, sys, json, itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from calibration_config import CAMERA_NAMES, bind_frames, bind_workspace, digest, load_calibration_config

cv.setNumThreads(1)
RS = Path(os.getenv("RS", ".")).resolve()
DATA = RS / "data/drive"
W = RS / "work/calib"
OUT = RS / "calib"
CONFIG = load_calibration_config()
CAMS = list(CAMERA_NAMES)


# World-valid polygons in the 600x389 temporal median contact sheets. At the back
# both boundaries are car/camera housing, not the limits of a rectangular sensor.
def _legacy_masks():
    meta = json.loads((DATA / "meta.json").read_text())
    (OUT / "masks").mkdir(exist_ok=True, parents=True)
    for cam in CAMS:
        w, h = meta["sizes"][cam]
        m = np.full((h, w), 255, np.uint8)
        poly = lambda ps, color: cv.fillPoly(
            m, [np.rint(np.array(ps) * [w / 600, h / 389]).astype(np.int32)], color
        )
        if cam == "back":
            m[:] = 0
            poly(
                [
                    (4, 177),
                    (12, 146),
                    (28, 119),
                    (50, 91),
                    (80, 63),
                    (115, 40),
                    (154, 21),
                    (204, 7),
                    (234, 3),
                    (360, 3),
                    (400, 10),
                    (443, 27),
                    (486, 50),
                    (524, 78),
                    (551, 106),
                    (574, 138),
                    (590, 177),
                    (595, 208),
                    (595, 245),
                    (578, 270),
                    (546, 288),
                    (512, 301),
                    (460, 312),
                    (404, 322),
                    (347, 326),
                    (285, 328),
                    (230, 324),
                    (175, 316),
                    (125, 305),
                    (76, 293),
                    (43, 281),
                    (20, 267),
                    (5, 247),
                ],
                255,
            )
        elif cam == "left_repeater":
            poly(
                [
                    (0, 0),
                    (151, 0),
                    (136, 8),
                    (46, 7),
                    (8, 44),
                    (19, 84),
                    (37, 150),
                    (39, 240),
                    (52, 316),
                    (68, 389),
                    (0, 389),
                ],
                0,
            )
        elif cam == "right_repeater":
            poly(
                [
                    (600, 0),
                    (447, 0),
                    (460, 17),
                    (479, 24),
                    (545, 14),
                    (569, 12),
                    (594, 39),
                    (594, 70),
                    (569, 148),
                    (568, 237),
                    (549, 389),
                    (600, 389),
                ],
                0,
            )
        elif cam == "left_pillar":
            poly([(600, 328), (595, 351), (580, 373), (556, 389), (600, 389)], 0)
        elif cam == "right_pillar":
            poly([(0, 325), (8, 350), (21, 370), (44, 389), (0, 389)], 0)
        elif cam == "front":
            poly(
                [(0, 380), (115, 384), (260, 387), (440, 385), (600, 378), (600, 389), (0, 389)], 0
            )
        m[:3] = 0
        m[-3:] = 0
        m[:, :3] = 0
        m[:, -3:] = 0
        cv.imwrite(str(OUT / "masks" / f"{cam}.png"), m)


def masks():
    bind_workspace(CONFIG, W, DATA, create=True)
    if CONFIG.legacy:
        return _legacy_masks()
    meta = json.loads((DATA / "meta.json").read_text())
    (OUT / "masks").mkdir(exist_ok=True, parents=True)
    for cam in CAMS:
        spec = CONFIG.data["cameras"][cam]
        if list(meta["sizes"][cam]) != spec["native_size"]:
            raise ValueError(f"{cam}: configured dimensions differ from ingested native images")
        source = Path(spec["mask"]["path"])
        if digest(source) != spec["mask"]["sha256"]:
            raise ValueError(f"{cam}: mask hash mismatch")
        mask = cv.imread(str(source), cv.IMREAD_UNCHANGED)
        width, height = spec["native_size"]
        if mask is None or mask.dtype != np.uint8 or mask.shape != (height, width):
            raise ValueError(f"{cam}: mask must be native-size uint8 grayscale")
        if not np.isin(mask, [0, 255]).all() or not mask.any():
            raise ValueError(f"{cam}: mask must be nonempty binary 0/255")
        target = OUT / "masks" / f"{cam}.png"
        if target.exists() and digest(target) != spec["mask"]["sha256"]:
            raise ValueError(f"{cam}: output mask belongs to a different run")
        target.write_bytes(source.read_bytes())


def select():
    bind_workspace(CONFIG, W, DATA)
    tl = np.load(DATA / "timeline.npz")
    rows = [json.loads((DATA / "cams" / f"{c}.json").read_text()) for c in CAMS]
    ts = [np.array([r["t"] for r in rr]) for rr in rows]
    frames = []
    selection = CONFIG.data["selection"]
    seen = [set() for _ in CAMS]
    for s, window in enumerate(selection["windows"]):
        a, b, spacing = (window[k] for k in ("start_s", "end_s", "spacing_m"))
        last = None
        for i in np.flatnonzero((tl["t"] >= a) & (tl["t"] < b) & (tl["speed"] > selection["min_speed_mps"])):
            xy = np.array([tl["x"][i], tl["y"][i]])
            t = tl["t"][i]
            if last is not None and np.linalg.norm(xy - last) < spacing:
                continue
            inds = [np.argmin(abs(tt - t)) for tt in ts]
            offsets = [float(tt[j] - t) for tt, j in zip(ts, inds)]
            if max(abs(x) for x in offsets) > selection["max_clock_delta_s"]:
                continue
            ns = [r[j]["n"] for r, j in zip(rows, inds)]
            native_ids = [dict(clip=r[j]["clip"], pts=r[j]["pts"]) for r, j in zip(rows, inds)]
            # A native exposure cannot occur in two keyframes, split halves or roles.
            if any((native["clip"], native["pts"]) in seen[c] for c, native in enumerate(native_ids)):
                continue
            frames.append(
                dict(
                    t=float(t),
                    seg=s,
                    role=window["role"],
                    xy=xy.tolist(),
                    yaw=float(tl["yaw"][i]),
                    ns=ns,
                    native_ids=native_ids,
                    dt=offsets,
                )
            )
            for c, native in enumerate(native_ids):
                seen[c].add((native["clip"], native["pts"]))
            last = xy
    if not frames or not any(f["role"] == "train" for f in frames):
        raise ValueError("no synchronized moving training keyframes meet the configured selection")
    W.mkdir(exist_ok=True, parents=True)
    dest = W / "frames.json"
    if dest.exists() and json.loads(dest.read_text()) != frames:
        raise ValueError("ordered keyframe identities changed; use a fresh calibration workspace")
    bind_frames(CONFIG, W, frames, create=True)
    dest.write_text(json.dumps(frames))
    return frames


def extract(item):
    k, c, n = item
    dest = W / "features" / f"{k:03d}_{c}.npz"
    if dest.exists():
        return
    im = cv.imread(str(DATA / "frames" / CAMS[c] / f"{n:06d}.jpg"), 0)
    mask = cv.imread(str(OUT / "masks" / f"{CAMS[c]}.png"), 0)
    if im is None or mask is None:
        raise ValueError("missing selected native image or configured mask")
    scale = CONFIG.data["cameras"][CAMS[c]]["feature_scale"]
    native_height, native_width = im.shape
    if not CONFIG.legacy and [native_width, native_height] != CONFIG.data["cameras"][CAMS[c]]["native_size"]:
        raise ValueError("selected JPEG dimensions differ from the configured native camera")
    if scale != 1:
        if CONFIG.legacy:
            im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        else:
            dsize = (max(1, round(native_width * scale)), max(1, round(native_height * scale)))
            im = cv.resize(im, dsize, interpolation=cv.INTER_AREA)
    mask = cv.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv.INTER_NEAREST)
    sift = cv.SIFT_create(
        nfeatures=3000, contrastThreshold=0.016, edgeThreshold=12, enable_precise_upscale=True
    )
    kp, ds = sift.detectAndCompute(im, mask)
    # Exact rounded resize dimensions, then native COLMAP half-pixel centres.
    resize = scale if CONFIG.legacy else np.array([im.shape[1] / native_width, im.shape[0] / native_height])
    if ds is None:
        np.savez(dest, p=np.empty((0, 2), np.float32), d=np.empty((0, 128), np.uint8))
        return
    p = (np.array([k.pt for k in kp]) + 0.5) / resize
    uniq = np.sort(np.unique(np.round(p * 2).astype(int), return_index=True, axis=0)[1])
    ds = ds[uniq]
    ds = np.rint(255 * np.sqrt(ds / (ds.sum(1, keepdims=True) + 1e-9))).astype(np.uint8)
    np.savez(dest, p=p[uniq].astype("f"), d=ds)


def pairs(fr):
    # Orientations of the eight candidate adjacent/forward-facing lens pairs.
    adjacent = [(0, 2), (0, 3), (2, 4), (3, 5), (1, 4), (1, 5), (1, 2), (1, 3), (2, 3), (4, 5)]
    out = set()
    for k, f in enumerate(fr):
        for step in [1, 2, 3, 5, 8]:
            j = k + step
            if j >= len(fr) or fr[j]["seg"] != f["seg"]:
                continue
            for c in range(6):
                out.add((k * 6 + c, j * 6 + c))
        for l, r in adjacent:
            for step in [-10, -5, -2, 0, 2, 5, 10]:
                j = k + step
                if not 0 <= j < len(fr) or fr[j]["seg"] != f["seg"]:
                    continue
                out.add(tuple(sorted((k * 6 + l, j * 6 + r))))
    return sorted(out)


def match(fr, split=False):
    bind_workspace(CONFIG, W, DATA)
    bind_frames(CONFIG, W, fr)
    # Process one target at a time so each FLANN index is built only once.
    allpairs = pairs(fr)
    dest = W / ("matches-split" if split else "matches")
    if split:
        needed = set()
        for parity in (0, 1):
            ix = [k for k in range(parity, len(fr), 2) if CONFIG.role(fr[k]) == "train"]
            ff = [fr[k] for k in ix]
            needed.update((ix[i // 6] * 6 + i % 6, ix[j // 6] * 6 + j % 6) for i, j in pairs(ff))
        allpairs = sorted(needed.difference(allpairs))
    groups = {}
    for i, j in allpairs:
        groups.setdefault(j, []).append(i)
    F = []
    for k in range(len(fr)):
        for c in range(6):
            f = np.load(W / "features" / f"{k:03d}_{c}.npz")
            F.append((f["p"], f["d"].astype("f")))

    def group(item):
        j, ii = item
        fp = dest / f"{j:05d}.npz"
        if fp.exists():
            return
        if len(F[j][1]) < 2:
            np.savez(fp)
            return
        idx = cv.flann_Index(F[j][1], dict(algorithm=1, trees=3))
        dic = {}
        for i in ii:
            if len(F[i][1]) == 0:
                continue
            matches, dist = idx.knnSearch(F[i][1], 2, params={"checks": 30})
            ids = np.flatnonzero(dist[:, 0] < (0.75 if i % 6 == j % 6 else 0.77) ** 2 * dist[:, 1])
            v = matches[ids, 0]
            if len(ids) < 9:
                continue
            # Local epipolar test on raw coordinates is intentionally permissive for fisheye; true geometry is tested after unprojection.
            _, mask = cv.findFundamentalMat(
                F[i][0][ids], F[j][0][v], cv.USAC_MAGSAC, 3.5, 0.997, 600
            )
            if mask is not None and mask.sum() >= 9:
                good = mask.ravel().astype(bool)
                dic[str(i)] = np.column_stack((ids[good], v[good])).astype(np.int32)
        np.savez(fp, **dic)

    dest.mkdir(exist_ok=True)
    list(ThreadPoolExecutor(14).map(group, groups.items()))


if __name__ == "__main__":
    bind_workspace(CONFIG, W, DATA, create=True)
    if "--splits-only" in sys.argv:
        match(json.load(open(W / "frames.json")), True)
        sys.exit(0)
    masks()
    fr = select()
    print("keyframes per window", np.bincount([r["seg"] for r in fr]), flush=True)
    (W / "features").mkdir(exist_ok=True)
    list(
        ThreadPoolExecutor(12).map(
            extract, [(k, c, n) for k, f in enumerate(fr) for c, n in enumerate(f["ns"])]
        )
    )
    print("features complete", flush=True)
    match(fr)
    match(fr, True)
    print("matching complete", flush=True)
