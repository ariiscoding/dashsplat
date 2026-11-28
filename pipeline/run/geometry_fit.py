"""Bounded experimental 3DGS on fixed cameras and real static training pixels.

Every optimized or newly seeded point is estimated geometry. Holdouts are
evaluated only before/final, never optimized or used to select a checkpoint.
No vehicle rig, generated teacher image, telemetry, or metric scale is assumed.
"""
import argparse
import json
import math
import numbers
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

try:
    from .fixed_camera_fit import prepare, private_path, source_checkout, sha256, save_json, aggregate_metrics, full_static_loss
    from .fitting_contract import _asset, camera_intrinsics, image_metrics
    from .gaussian_lineage import Ledger
    from .gaussian_priors import select_seed_pixels
except ImportError:
    from fixed_camera_fit import prepare, private_path, source_checkout, sha256, save_json, aggregate_metrics, full_static_loss
    from fitting_contract import _asset, camera_intrinsics, image_metrics
    from gaussian_lineage import Ledger
    from gaussian_priors import select_seed_pixels

MAX_POINTS = 150_000
MAX_STEPS = 3000
DEFAULT_INFERRED_DEPTH_FALLBACK = "median_measured_nonroad"


def inferred_depth_fallback(manifest):
    """Resolve the optional policy without accepting truthy or misspelled values."""
    policy = manifest.get("inferred_depth_fallback", DEFAULT_INFERRED_DEPTH_FALLBACK)
    if not isinstance(policy, str) or policy not in (DEFAULT_INFERRED_DEPTH_FALLBACK, "disabled"):
        raise ValueError("inferred_depth_fallback must be 'median_measured_nonroad' or 'disabled'")
    return policy


def seed_depth_plan(manifest, train, priors, near):
    """CPU-only policy and effective depths shared by validation and training.

    Disabled inference leaves supported composite-depth candidates untouched.
    The legacy fallback needs at least 100 allowed measured nonroad/nonsky pixels
    beyond the renderer near plane. No holdout data participates.
    """
    policy = inferred_depth_fallback(manifest)
    fallback = [0.] * len(train)
    if policy == DEFAULT_INFERRED_DEPTH_FALLBACK:
        for i, view in enumerate(train):
            measured = ((priors["component"][i] == 0) & view["allow"] & ~priors["road"][i]
                        & ~priors["sky"][i] & (priors["depth"][i] > near))
            if measured.sum() >= 100:
                fallback[i] = float(np.median(priors["depth"][i][measured]))
    rule = ("composite observed-surface depth only; inferred nonroad depths disabled"
            if policy == "disabled" else
            "composite observed-surface depth first; offsupport nonroad/non-sky only may use fixed median initial measured in-view depth; no arbitrary road depth")
    return dict(inferred_depth_fallback=policy,
                inferred_nonroad_depth_enabled=policy != "disabled",
                seed_depth_rule=rule, fallback_depths_model_units=fallback)


def _scale_ceilings(value):
    names = {"split_sigma_ceiling_model_units", "max_sigma_ceiling_model_units"}
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError("scale_bounds must contain exactly split_sigma_ceiling_model_units and max_sigma_ceiling_model_units")
    result = {}
    for key, number in value.items():
        if (isinstance(number, (bool, np.bool_)) or not isinstance(number, numbers.Real)
                or not math.isfinite(number) or number <= 0):
            raise ValueError("scale_bounds ceilings must be positive finite numbers in model units")
        result[key] = float(number)
    if result["split_sigma_ceiling_model_units"] >= result["max_sigma_ceiling_model_units"]:
        raise ValueError("split sigma ceiling must be smaller than maximum sigma ceiling")
    return result


def resolve_scale_bounds(spacing, extent, seed_scales, ceilings=None):
    """Resolve optional sigma ceilings without changing the legacy defaults.

    Explicit ceilings constrain every Gaussian axis, not a radius in pixels.
    They never increase a default or silently shrink an oversized initialization.
    """
    for name, number in (("spacing", spacing), ("extent", extent)):
        if (isinstance(number, (bool, np.bool_)) or not isinstance(number, numbers.Real)
                or not math.isfinite(number) or number <= 0):
            raise ValueError(f"{name} must be finite and positive")
    scales = np.asarray(seed_scales)
    if (scales.ndim != 2 or scales.shape[1] != 3 or len(scales) == 0
            or scales.dtype.kind not in "fiu" or not np.isfinite(scales).all()
            or np.any(scales <= 0)):
        raise ValueError("seed scales must be a finite positive N by 3 array")
    default_split = max(.01 * extent, spacing)
    default_max = max(.1 * extent, float(np.quantile(scales.max(1), .99)) * 2)
    minimum = spacing * .01
    split, maximum = default_split, default_max
    declared = None if ceilings is None else _scale_ceilings(ceilings)
    if declared is not None:
        split = min(split, declared["split_sigma_ceiling_model_units"])
        maximum = min(maximum, declared["max_sigma_ceiling_model_units"])
        if not minimum < split < maximum:
            raise ValueError("explicit scale bounds require minimum sigma < effective split sigma < effective maximum sigma")
        # Seeds are normalized to float32 by the bundle loader. A decimal
        # ceiling must tolerate that representation, but not a larger footprint.
        tolerance = 4 * np.finfo(np.float32).eps * maximum
        if float(scales.max()) > maximum + tolerance:
            raise ValueError("initial seed sigma exceeds the effective maximum scale bound")
    return dict(minimum_scale_model_units=float(minimum),
                default_split_scale_model_units=float(default_split),
                default_max_scale_model_units=float(default_max),
                split_scale_model_units=float(split), max_scale_model_units=float(maximum),
                scale_bound_ceilings=declared)


def preflight_scale_bounds(seeds, train, ceilings=None):
    """Compute the existing scale statistics from training geometry on CPU."""
    from scipy.spatial import cKDTree

    spacing = float(np.median(cKDTree(seeds["means"]).query(seeds["means"], k=2, workers=2)[0][:, 1]))
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("seed nearest-neighbor spacing must be positive")
    depth_pool = []
    for view in train:
        K = camera_intrinsics(view["K"], view["pixel_center"])
        T = view["world_from_camera"]
        h, w = view["allow"].shape
        p = (seeds["means"] - T[:3, 3]) @ T[:3, :3]
        good = p[:, 2] > 0
        uv = p[:, :2] / np.maximum(p[:, 2:], np.finfo(float).tiny)
        uv = uv * [K[0, 0], K[1, 1]] + K[:2, 2]
        good &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        depth_pool.append(p[good, 2])
    positive = np.concatenate(depth_pool)
    if not len(positive):
        raise ValueError("initial seeds are invisible to all training cameras")
    depth_reference = float(np.median(positive))
    centers = np.asarray([v["world_from_camera"][:3, 3] for v in train])
    extent = max(float(np.linalg.norm(centers - centers.mean(0), axis=1).max()), depth_reference * .05)
    return dict(resolve_scale_bounds(spacing, extent, seeds["scales"], ceilings),
                spacing_model_units=spacing, depth_reference_model_units=depth_reference,
                near_model_units=depth_reference * .005, extent_model_units=extent)


def load_bundle(path):
    path = private_path(path)
    manifest, seeds, views = prepare(path, max_splats=MAX_POINTS)
    inferred_depth_fallback(manifest)
    train = [v for v in views if v["split"] == "train"]
    root = path.parent
    origin_path = _asset(root, manifest.get("seed_origins"), "seed origins")
    prior_path = _asset(root, manifest.get("training_priors"), "training priors")
    with np.load(origin_path, allow_pickle=False) as data:
        kinds = np.array(data["kind"], copy=True)
    if kinds.shape != (len(seeds["means"]),) or kinds.dtype.kind not in "iu" or not np.isin(kinds, [0, 1]).all():
        raise ValueError("initial kinds must mark measured-surroundings or estimated-plane seed origins")
    with np.load(prior_path, allow_pickle=False) as data:
        priors = {key: np.array(data[key], copy=True) for key in ("view_ids", "depth", "component", "road", "sky")}
    if priors["view_ids"].tolist() != [v["id"] for v in train]:
        raise ValueError("depth priors must match training views exactly; no heldout priors")
    shape = (len(train), *train[0]["allow"].shape)
    if any(v["allow"].shape != shape[1:] for v in views):
        raise ValueError("this bounded pilot requires one image grid for train and holdout views")
    if any(priors[key].shape != shape for key in ("depth", "component", "road", "sky")):
        raise ValueError("depth, component and semantic priors must match each training pixel grid")
    if (priors["depth"].dtype.kind != "f" or not np.isfinite(priors["depth"]).all()
            or np.any(priors["depth"] < 0) or priors["component"].dtype.kind not in "iu"
            or not np.isin(priors["component"], [-1, 0, 1]).all()
            or priors["road"].dtype != np.bool_ or priors["sky"].dtype != np.bool_):
        raise ValueError("invalid depth or semantic priors")
    if np.any((priors["depth"] > 0) != (priors["component"] >= 0)):
        raise ValueError("positive depth and known component support must agree")
    scale_plan = None
    if "scale_bounds" in manifest:
        ceilings = _scale_ceilings(manifest["scale_bounds"])
        scale_plan = preflight_scale_bounds(seeds, train, ceilings)
    # Never trust a caller-supplied value under this derived metadata key.
    manifest = dict(manifest, prior_path=prior_path, origin_path=origin_path,
                    _resolved_scale_bounds=scale_plan)
    return manifest, seeds, kinds, views, train, priors


def unproject_pixels(y, x, depth, K_half, world_from_camera):
    """Integer image indices to world; K uses half-integer renderer samples."""
    xyz = np.column_stack(((x + .5 - K_half[0, 2]) / K_half[0, 0] * depth,
                           (y + .5 - K_half[1, 2]) / K_half[1, 1] * depth, depth))
    return xyz @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def run(path, source, output, *, steps=100, allow_mps=False):
    if not allow_mps:
        raise ValueError("geometry fitting requires explicit GPU release and --allow-mps")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_STEPS:
        raise ValueError("steps must be between 1 and 3000")
    manifest, seeds, kinds, views, train, priors = load_bundle(path)
    scale_plan = manifest["_resolved_scale_bounds"]
    if scale_plan is None:
        scale_plan = preflight_scale_bounds(seeds, train)
    depth_plan = seed_depth_plan(manifest, train, priors, scale_plan["near_model_units"])
    fallback = depth_plan["fallback_depths_model_units"]
    source = source_checkout(source)
    out = private_path(output)
    if out.exists():
        raise FileExistsError("use a fresh private output directory")
    out.mkdir(parents=True, mode=0o700)
    out.chmod(0o700)
    sys.path.insert(0, str(source / "src"))
    import torch
    import metalsplat
    from scipy.spatial.transform import Rotation
    from metalsplat import Camera, GaussianModel, render, save_ply
    from metalsplat.optim import SparseAdam
    from metalsplat.training import GaussianTrainingState
    from metalsplat.densify import densify_and_prune, prune_low_opacity
    if Path(metalsplat.__file__).resolve().parent != source / "src/metalsplat":
        raise ValueError("another MetalSplat version was imported")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    torch.manual_seed(17)
    rng = np.random.default_rng(17)

    def gpu(value):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device="mps")

    spacing = scale_plan["spacing_model_units"]
    depth_reference = scale_plan["depth_reference_model_units"]
    near = scale_plan["near_model_units"]
    split_scale = scale_plan["split_scale_model_units"]
    max_scale = scale_plan["max_scale_model_units"]
    min_scale = scale_plan["minimum_scale_model_units"]
    cameras, Ks = {}, {}
    for view in views:
        K = camera_intrinsics(view["K"], view["pixel_center"])
        T = view["world_from_camera"]
        R, C = T[:3, :3].T, T[:3, 3]
        h, w = view["allow"].shape
        cameras[view["id"]] = Camera(gpu(R), gpu(-R @ C), K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h)
        Ks[view["id"]] = K
    centers = np.asarray([v["world_from_camera"][:3, 3] for v in train])

    model = GaussianModel(**{key: gpu(value) for key, value in seeds.items()}, sh_degree=0)
    def optimizer(m):
        return SparseAdam([{"params": [m.means], "lr": spacing * .02},
                           {"params": [m.raw_scales], "lr": .005},
                           {"params": [m.raw_quats], "lr": .001},
                           {"params": [m.raw_colors], "lr": .0025},
                           {"params": [m.raw_opacities], "lr": .05}])
    state = GaussianTrainingState(model, optimizer, filter_3d=None)
    ledger = Ledger(seeds["means"], kinds)
    background = gpu([22/255, 26/255, 30/255])
    settings = dict(steps=steps, maximum_points=MAX_POINTS, deterministic_seed=17, sh_degree=0,
                    loss="L1 over every allowed static RGB pixel, including holes", antialias=False,
                    eps2d=.18, **scale_plan, growth_stop_step=2000, seed_interval=20,
                    seed_max_per_call=750, densify_interval=100, densify_first=100,
                    no_generated_teacher_pixels=True, cameras_fixed=True, holdout_checkpoint_selection=False,
                    **depth_plan,
                    origins={0:"measured initialization",1:"estimated plane initialization",2:"composite-depth seed",3:"inferred nonroad-depth seed"},
                    geometry_status="all optimized or new geometry is estimated, not measured-unchanged")
    save_json(out / "plan.json", settings)
    save_json(out / "inputs.json", dict(manifest_sha256=sha256(path), seeds_sha256=sha256(manifest["seeds"]),
              priors_sha256=sha256(manifest["prior_path"]), origins_sha256=sha256(manifest["origin_path"]),
              adapter_sha256=sha256(__file__), geometry_source_ids=manifest["geometry_source_ids"]))

    def draw(view):
        return render(state.model, cameras[view["id"]], near=near, eps2d=.18, antialias=False,
                      background=background, return_aux=True, abs_grad_accum=state.grad_accum)

    reference_id = manifest.get("reference_view_id", train[0]["id"])
    reference = next(v for v in train if v["id"] == reference_id)
    differences = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    novel_offset = float(np.median(differences[differences > 0])) if np.any(differences > 0) else depth_reference * .02
    novel = []
    for name, direction in (("novel-right", [1,0,0]), ("novel-up", [0,-1,0])):
        T = reference["world_from_camera"].copy()
        T[:3, 3] += T[:3, :3] @ np.asarray(direction) * novel_offset
        view = dict(reference, id=name, split="novel", world_from_camera=T)
        old = cameras[reference_id]
        cameras[name] = Camera(gpu(T[:3, :3].T), gpu(-T[:3, :3].T @ T[:3, 3]),
                               old.fx, old.fy, old.cx, old.cy, old.img_width, old.img_height)
        novel.append(view)
    save_json(out / "novel-views.json", dict(reference_view_id=reference_id, offset_model_units=novel_offset,
              method="one median training camera step in camera-right/up directions; no real target image"))

    def evaluate(label):
        folder = out / label
        folder.mkdir(mode=0o700)
        rows, depths, alphas = [], [], []
        with torch.no_grad():
            for i, view in enumerate(views + novel):
                aux = draw(view)
                rgb = aux.image.cpu().numpy()
                alpha = (1 - aux.final_T).cpu().numpy()
                weighted = aux.depth.cpu().numpy()
                z = np.divide(weighted, alpha, out=np.zeros_like(weighted), where=alpha > 1e-5)
                if not np.isfinite(rgb).all() or not np.isfinite(z).all():
                    raise RuntimeError("nonfinite evaluation render")
                Image.fromarray(np.uint8(np.rint(np.clip(rgb, 0, 1) * 255))).save(folder / f"view-{i:03d}.png")
                if view["split"] != "novel":
                    rows.append(dict(id=view["id"], source_id=view["source_id"], split=view["split"],
                                     **image_metrics(rgb, view["target"], view["allow"], alpha)))
                depths.append(z);alphas.append(alpha)
        np.savez_compressed(folder / "depth-private.npz", depth=depths, alpha=alphas)
        return rows, np.asarray(depths), np.asarray(alphas)

    save_ply(state.model, out / "before.ply")
    before, before_z, before_alpha = evaluate("before")
    save_json(out / "before-metrics.json", dict(views=before, aggregate=aggregate_metrics(before)))
    history, events = [], []
    threshold = None
    seed_call = 0
    started = time.monotonic()

    def replace(new_model, source_index, parent_index, step, **metadata):
        if new_model is state.model:
            return
        ledger.replace(source_index.cpu().numpy(), parent_index.cpu().numpy(),
                       new_model.means.detach().cpu().numpy(), step, **metadata)
        state.replace_model(new_model, source_index, parent_index)
        n = state.model.num_points
        if n != len(ledger) or state.grad_accum.numel() != n or state.grad_count.numel() != n or not 0 < n <= MAX_POINTS:
            raise RuntimeError("model/training-state/lineage count mismatch or cap exceeded")

    for step in range(1, steps + 1):
        state.optimizer.param_groups[0]["lr"] = spacing * .02 * .01 ** (step / MAX_STEPS)
        view = train[(step - 1) % len(train)]
        state.optimizer.zero_grad()
        aux = draw(view)
        loss = full_static_loss(torch, aux.image, gpu(view["target"]), gpu(view["allow"]))
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("nonfinite full-static training loss")
        loss.backward()
        for parameter in state.model.parameters():
            if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all().item()):
                raise RuntimeError("missing or nonfinite geometry/appearance gradient")
        visible = aux.valid > .5
        state.optimizer.step(visible)
        state.record_visibility(visible)
        with torch.no_grad():
            state.model.raw_scales.clamp_(math.log(min_scale), math.log(max_scale))
            state.model.raw_opacities.clamp_(-15, 15)
            for parameter in state.model.parameters():
                if not bool(torch.isfinite(parameter).all().item()):
                    raise RuntimeError("nonfinite optimized parameter")
        if 100 <= step <= 2000 and step % 100 == 0:
            model, stats = densify_and_prune(state.model,state.grad_accum,state.grad_count,
                scene_scale=split_scale,grad_percentile=.9,grad_threshold=threshold,
                max_points=MAX_POINTS-30_000,prune_opacity_thresh=.005,max_world_size=max_scale*1.01)
            if threshold is None and stats.grad_threshold is not None and math.isfinite(stats.grad_threshold) and stats.grad_threshold>0:
                threshold=stats.grad_threshold
            replace(model,stats.source_index,stats.parent_index,step)
            state.reset_accumulators()
            events.append(dict(step=step,event="densify",before=stats.n_before,after=stats.n_after,
                               split=stats.n_split,cloned=stats.n_cloned,pruned=stats.n_pruned))
        elif step % 100 == 0:
            model, count, index = prune_low_opacity(state.model,prune_opacity_thresh=.005)
            replace(model,index,index,step)
            events.append(dict(step=step,event="prune",count=count))
        if step <= 2000 and step % 20 == 0:
            # Independent cycling avoids seeding only one view when interval is
            # divisible by training-view count.
            j = seed_call % len(train);seed_call += 1;seed_view = train[j]
            with torch.no_grad():
                seeded_aux = draw(seed_view)
                y,x,z,kind = select_seed_pixels(seeded_aux.image.cpu().numpy(), seed_view["target"],
                    (1-seeded_aux.final_T).cpu().numpy(), seed_view["allow"], priors["depth"][j],
                    priors["component"][j], priors["road"][j], priors["sky"][j],
                    max_count=min(750,MAX_POINTS-state.model.num_points),rng=rng,near=near,fallback_depth=fallback[j])
                if not depth_plan["inferred_nonroad_depth_enabled"] and np.any(kind == 3):
                    raise RuntimeError("inferred nonroad seed proposed while depth fallback is disabled")
                k = len(y)
                if k:
                    xyz = unproject_pixels(y,x,z,Ks[seed_view["id"]],seed_view["world_from_camera"])
                    sigma = np.clip(z / min(Ks[seed_view["id"]][0,0],Ks[seed_view["id"]][1,1])*1.2,min_scale,max_scale)
                    scales = np.column_stack((sigma,sigma,np.maximum(sigma*.2,min_scale)))
                    q = Rotation.from_matrix(seed_view["world_from_camera"][:3,:3]).as_quat()[[3,0,1,2]]
                    added = GaussianModel(gpu(xyz),scales=gpu(scales),quats=gpu(np.tile(q,(k,1))),
                        colors=gpu(seed_view["target"][y,x]),opacities=gpu(np.full(k,.1)),sh_degree=0)
                    old_n = state.model.num_points;new_model = state.model.cat(added)
                    index = torch.cat([torch.arange(old_n,device="mps"),torch.full((k,),-1,device="mps",dtype=torch.int64)])
                    new_kind=np.full(old_n+k,-1,np.int64);new_kind[old_n:]=kind
                    new_view=np.full(old_n+k,-1,np.int64);new_view[old_n:]=j
                    pixel=np.full((old_n+k,2),-1.,np.float64);pixel[old_n:]=np.column_stack([x,y])
                    replace(new_model,index,index,step,new_kind=new_kind,new_view=new_view,new_pixel=pixel)
                    events.append(dict(step=step,event="seed",count=k,composite_depth=int((kind==2).sum()),
                                       inferred_nonroad=int((kind==3).sum()),training_view=j))
        if step == 1 or step % 50 == 0 or step == steps:
            torch.mps.synchronize()
            allocated=int(torch.mps.current_allocated_memory())
            if allocated > 4*1024**3:
                raise RuntimeError("bounded pilot exceeded 4GiB live MPS allocations")
            row=dict(step=step,full_static_loss=float(loss.detach().item()),points=state.model.num_points,
                     allocated_bytes=allocated,elapsed_seconds=time.monotonic()-started)
            history.append(row);print(json.dumps(row),flush=True)
    torch.mps.synchronize()
    training_seconds=time.monotonic()-started
    after,after_z,after_alpha=evaluate("after")
    depth_change=[]
    for i,view in enumerate(views):
        common=view["allow"]&(before_alpha[i]>=.5)&(after_alpha[i]>=.5)&(before_z[i]>near)
        delta=abs(after_z[i][common]-before_z[i][common])/before_z[i][common]
        depth_change.append(dict(id=view["id"],common_pixels=int(common.sum()),
            relative_depth_change_median=float(np.median(delta)) if len(delta) else None,
            relative_depth_change_p90=float(np.quantile(delta,.9)) if len(delta) else None))
    physical={key:getattr(state.model,key).detach().cpu().numpy() for key in seeds}
    if not all(np.isfinite(value).all() for value in physical.values()):
        raise RuntimeError("nonfinite final geometry")
    np.savez_compressed(out/"fitted-private.npz",**physical)
    np.savez_compressed(out/"lineage-private.npz",**ledger.asdict())
    save_ply(state.model,out/"after.ply")
    report=dict(status="experimental estimated 3DGS; not accepted by training loss",steps=steps,
        initial_points=len(seeds["means"]),final_points=state.model.num_points,training_seconds=training_seconds,
        aggregate_before=aggregate_metrics(before),aggregate_after=aggregate_metrics(after),
        before=before,after=after,history=history,events=events,
        displacement=ledger.diagnostics(physical["means"]),depth_change=depth_change,
        geometry_optimized=True,cameras_optimized=False,heldouts_used_for_training_or_selection=False,
        all_static_pixels_scored=True,
        inferred_nonroad_seed_count=sum(event.get("inferred_nonroad", 0) for event in events),
        settings=settings)
    save_json(out/"report.json",report)
    return report


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--steps",type=int,default=100)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--allow-mps",action="store_true")
    args=parser.parse_args()
    if args.validate_only:
        manifest,seeds,kinds,views,train,priors=load_bundle(args.manifest)
        scale_plan = manifest["_resolved_scale_bounds"]
        if scale_plan is None:
            scale_plan = preflight_scale_bounds(seeds, train)
        depth_plan = seed_depth_plan(manifest, train, priors, scale_plan["near_model_units"])
        print(json.dumps(dict(valid=True,initial_points=len(kinds),measured_origins=int((kinds==0).sum()),
            plane_origins=int((kinds==1).sum()),train_views=len(train),holdout_views=len(views)-len(train),
            **depth_plan)))
        return
    if not args.source or not args.output or not args.allow_mps:
        parser.error("training needs --source, --output, and --allow-mps")
    result=run(args.manifest,args.source,args.output,steps=args.steps,allow_mps=True)
    print(json.dumps(dict(completed=True,steps=result["steps"],points=result["final_points"])))


if __name__=="__main__":
    main()
