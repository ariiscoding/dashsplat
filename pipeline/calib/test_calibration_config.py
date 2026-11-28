"""Synthetic inputs only: no footage, real calibration or solver execution."""

import copy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_config import (CAMERA_NAMES, FORMAT, bind_frames, bind_workspace,
                                digest, load_calibration_config, validate_config)


def synthetic_config(root):
    """Deliberately generic virtual cameras; not any vehicle's calibration."""
    mask = root / "synthetic-mask.png"
    cv.imwrite(str(mask), np.full((101, 103), 255, np.uint8))
    cameras = {name: dict(native_size=[103, 101], mask=dict(path=str(mask), sha256=digest(mask)),
        feature_scale=.72, yaw_deg=10*i, pitch_deg=-2, position_m=[.1*i, 0., 1.],
        focal_px=[60., 61.], principal_point_px=[51.5, 50.5], distortion=[0.,0.,0.,0.],
        time_offset_s=0., readout_s=0., prior_sigma=[1.]*16) for i, name in enumerate(CAMERA_NAMES)}
    return dict(format=FORMAT, vehicle=dict(model="synthetic", year=2000, hardware="synthetic"),
        provenance="Pure synthetic test, no vehicle measurements", cameras=cameras,
        selection=dict(windows=[dict(start_s=0., end_s=3., spacing_m=.5, role="train"),
            dict(start_s=4., end_s=7., spacing_m=.5, role="visual_scale")],
            min_speed_mps=.1, max_clock_delta_s=.02),
        trajectory_prior=dict(sigma=[.1]*6, motion_forward=[.01,.02], motion_lateral=[.01,.01]),
        ground=None, alignment=dict(rear_overhang_bound_m=None, wheelbase_m=None,
                                    bound_provenance="Disabled synthetic constraint"))


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = synthetic_config(self.root)
        self.path = self.root / "config.json"
        self.path.write_text(json.dumps(self.data))

    def tearDown(self):
        self.temp.cleanup()

    def test_no_implicit_vehicle_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                load_calibration_config()
            legacy = load_calibration_config(profile="legacy-model3")
            self.assertTrue(legacy.legacy)
            with self.assertRaises(ValueError):
                load_calibration_config(path=self.path, profile="legacy-model3")

    def test_explicit_config_has_no_legacy_focal_or_mount_injection(self):
        config = load_calibration_config(path=self.path, profile="")
        self.assertFalse(config.legacy)
        self.assertEqual(config.data, self.data)
        changed = copy.deepcopy(self.data)
        changed["cameras"]["front"]["focal_px"] = [70.,71.]
        self.assertEqual(validate_config(changed)["cameras"]["front"]["focal_px"], [70.,71.])

    def test_invalid_or_incompatible_numeric_inputs_fail_closed(self):
        for key, value in [("prior_sigma", [0.]*16), ("focal_px", [float('nan'),60.]),
                           ("distortion", [0.,0.,1.,0.]), ("distortion", [0.,.01,0.,0.]),
                           ("time_offset_s", .01), ("native_size", [103.5,101])]:
            with self.subTest(key=key, value=value):
                d = copy.deepcopy(self.data); d["cameras"]["front"][key] = value
                with self.assertRaises(ValueError): validate_config(d)

    def test_roles_are_configured_not_segment_five(self):
        config = load_calibration_config(path=self.path, profile="")
        self.assertEqual(config.role(dict(seg=1, role="visual_scale")), "visual_scale")
        with self.assertRaises(ValueError): config.role(dict(seg=0, role="visual_scale"))
        d = copy.deepcopy(self.data); d["selection"]["windows"][1]["start_s"] = 2.
        with self.assertRaises(ValueError): validate_config(d)
        d = copy.deepcopy(self.data); d["selection"]["windows"].append(
            dict(start_s=8.,end_s=9.,spacing_m=1.,role="visual_scale"))
        with self.assertRaises(ValueError): validate_config(d)

    def test_cache_rejects_config_clock_and_native_identity_changes(self):
        data = self.root / "data"; (data/"cams").mkdir(parents=True)
        for name in ["meta.json", "timeline.npz"] + [f"cams/{c}.json" for c in CAMERA_NAMES]:
            (data/name).write_bytes(b"synthetic metadata")
        config = load_calibration_config(path=self.path, profile="")
        work = self.root/"work"; bind_workspace(config, work, data, create=True)
        bind_workspace(config, work, data)
        (data/"timeline.npz").write_bytes(b"changed synthetic clock")
        with self.assertRaises(ValueError): bind_workspace(config, work, data)
        (data/"timeline.npz").write_bytes(b"synthetic metadata")
        changed = copy.deepcopy(self.data); changed["cameras"]["back"]["focal_px"] = [70.,71.]
        other = self.root/"other-config.json"; other.write_text(json.dumps(changed))
        other_config = load_calibration_config(path=other, profile="")
        with self.assertRaises(ValueError): bind_workspace(other_config, work, data)
        frame = dict(seg=0,role="train",ns=list(range(6)),
                     native_ids=[dict(clip="synthetic",pts=0.) for _ in range(6)])
        bind_frames(config, work, [frame], create=True)
        altered = copy.deepcopy(frame); altered["ns"][0] = 99
        with self.assertRaises(ValueError): bind_frames(config, work, [altered])
        # Different decoded row numbers cannot disguise the same native exposure.
        with self.assertRaises(ValueError): bind_frames(config, work, [frame, altered])


class PipelineWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        data = synthetic_config(self.root)
        data["selection"]["windows"][0]["end_s"] = 4.
        self.path = self.root/"config.json"; self.path.write_text(json.dumps(data))
        self.env = patch.dict(os.environ, {"RS":str(self.root), "CALIB_CONFIG":str(self.path), "CALIB_PROFILE":""})
        self.env.start()
        for name in ("features", "solve", "ground", "align", "scale", "deliver"):
            sys.modules.pop(name, None)
        self.features = importlib.import_module("features")
        drive = self.root/"data/drive"; (drive/"cams").mkdir(parents=True)
        (drive/"meta.json").write_text(json.dumps({"sizes":{c:[103,101] for c in CAMERA_NAMES}}))
        times = np.arange(7, dtype=float)
        np.savez(drive/"timeline.npz",t=times,x=times,y=times*0,yaw=times*0,speed=times*0+1)
        for c in CAMERA_NAMES:
            rows = [dict(n=i,clip="synthetic",pts=float(i),t=float(i)) for i in range(7)]
            (drive/"cams"/f"{c}.json").write_text(json.dumps(rows))
        self.features.masks(); self.frames = self.features.select()
        fd=self.root/"work/calib/features"; fd.mkdir()
        for k in range(len(self.frames)):
            for c in range(6):
                np.savez(fd/f"{k:03d}_{c}.npz", p=np.array([[51.5,50.5],[60.,55.],[40.,42.]],np.float32),
                         d=np.zeros((3,128),np.uint8))

    def tearDown(self):
        self.env.stop(); self.temp.cleanup()
        for name in ("features", "solve", "ground", "align", "scale", "deliver"):
            sys.modules.pop(name, None)

    def test_scene_uses_explicit_priors_and_disjoint_roles(self):
        solve=importlib.import_module("solve")
        s=solve.Scene(); a=solve.Scene("A"); b=solve.Scene("B"); scale=solve.Scene("scale")
        np.testing.assert_array_equal(s.prior[:,:2],np.tile([60.,61.],(6,1)))
        np.testing.assert_array_equal(s.sig,np.ones((6,16)))
        self.assertFalse(np.any(a.valid & b.valid));self.assertFalse(np.any(s.valid & scale.valid))
        self.assertEqual(s.valid.sum(),4);self.assertEqual(scale.valid.sum(),3)
        with self.assertRaises(ValueError):scale.run()
        nodes=np.arange(3);origin,rays=s.rays(nodes);world=origin+5*rays
        uv,depth=s.project(nodes,world)
        np.testing.assert_allclose(uv,s.pixels[nodes],atol=1e-8);self.assertTrue((depth>0).all())
        s.obs=np.concatenate([np.arange(3)+3100*c for c in range(6)])
        self.assertTrue(s.lens_audit()["all_camera_domains_passed"])
        s.cam[0,0]=s.prior[0,0]*.48
        self.assertFalse(s.lens_audit()["all_camera_domains_passed"])

    def test_ground_full_bilinear_mask_and_disabled_roi(self):
        ground=importlib.import_module("ground");solve=importlib.import_module("solve")
        mask=np.ones((5,5),np.uint8);mask[2,2]=0
        uv=np.array([[.1,.1],[1.1,1.1],[3.9,3.9],[4.,4.],[np.nan,0.]])
        np.testing.assert_array_equal(ground.mask_footprints(mask,uv),[True,False,True,False,False])
        with self.assertRaises(ValueError):ground.measure(solve.Scene())

    def test_quality_reports_disconnected_support_without_rejecting_temporal_phase(self):
        solve=importlib.import_module("solve");s=solve.Scene()
        s.obs=np.array([0,3100*6,3100*12]);s.pi=np.zeros(3,dtype=int)
        origin,rays=s.rays(s.obs[:1]);s.points=origin+5*rays
        report=s.source_quality()
        self.assertEqual(report["cameras"]["front"]["supported_frames"],3)
        self.assertEqual(report["cross_camera_points"],0)
        self.assertFalse(report["all_six_cameras_connected"])
        self.assertEqual(len(report["camera_components"]),6)
        self.assertFalse(report["rig_accepted"])

    def test_nonlegacy_resize_uses_exact_dsize_sampling(self):
        # RootSIFT construction is not the subject: check its source coordinate boundary.
        class Sift:
            def detectAndCompute(self, im, mask):
                self.image=im.copy()
                return [cv.KeyPoint(10.,11.,3.)], np.ones((1,128),np.float32)
        f=self.features; path=self.root/"data/drive/frames/front";path.mkdir(parents=True)
        image=np.tile(np.arange(103,dtype=np.uint8),(101,1));cv.imwrite(str(path/"000000.jpg"),image)
        dest=self.root/"work/calib/features/000_0.npz";dest.unlink()
        sift=Sift()
        with patch.object(cv,"SIFT_create",return_value=sift):f.extract((0,0,0))
        original=cv.imread(str(path/"000000.jpg"),0)
        expected=cv.resize(original,(74,73),interpolation=cv.INTER_AREA)
        np.testing.assert_array_equal(sift.image,expected)
        p=np.load(dest)["p"][0]
        np.testing.assert_allclose(p,np.array([10.5,11.5])/[74/103,73/101],rtol=1e-7)

    def test_delivery_selection_excludes_scale_and_empty_transfers_are_explicit(self):
        deliver=importlib.import_module("deliver");solve=importlib.import_module("solve")
        scene=solve.Scene()
        selected=deliver.training_debug_index(scene)
        self.assertTrue(scene.valid[selected]);self.assertEqual(scene.fr[selected]["role"],"train")
        with self.assertRaises(ValueError):deliver.training_debug_index(solve.Scene("scale"))
        scene.obs=np.array([],int)
        tar,src,uv=deliver.transfers(scene)
        self.assertEqual(len(tar),0);self.assertEqual(uv.shape,(0,2))
        self.assertIsNone(deliver.radial_angle_or_none(2.,0.,0.))
        self.assertIsNone(deliver.radial_angle_or_none(.5,-1.,0.))
        self.assertAlmostEqual(deliver.radial_angle_or_none(.5,0.,0.),np.rad2deg(.5))
        self.assertEqual(scene.transfer_audit["triangulated_candidates"],0)
        scene.obs=np.arange(3);scene.pi=np.zeros(3,dtype=int)
        tar,src,uv=deliver.transfers(scene)
        self.assertEqual(len(tar),0);self.assertEqual(uv.shape,(0,2))


if __name__ == "__main__":
    unittest.main()
