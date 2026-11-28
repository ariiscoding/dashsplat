"""Synthetic metadata/config wiring only; no real images, matching or BA."""

import copy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline/run"))
from verification_context import (CAMERA_NAMES, build_config, normalize_frames, write_context,
                                  require_disjoint_selection, verification_inputs)
from pipeline.calib.calibration_config import load_calibration_config, validate_config


class BoundContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-rig-context-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.data = self.source / "data/drive"
        (self.data / "cams").mkdir(parents=True)
        self.home = self.root / "install"
        self.masks = self.home / "calib/masks"
        self.masks.mkdir(parents=True)
        (self.home / "pipeline").mkdir()
        (self.home / "pipeline/calib").symlink_to(REPO / "pipeline/calib")
        (self.data / "meta.json").write_text(json.dumps(dict(sizes={n:[103,101] for n in CAMERA_NAMES})))
        t = np.arange(8, dtype=float)
        np.savez(self.data / "timeline.npz", t=t, x=t, y=t*0, yaw=t*0, speed=t*0+1)
        self.spec = {}
        for ci,n in enumerate(CAMERA_NAMES):
            cv2.imwrite(str(self.masks/(n+".png")), np.full((101,103),255,np.uint8))
            rows=[dict(n=i,t=float(i)+ci*.001,clip="synthetic",pts=float(i)+ci*.001) for i in range(8)]
            (self.data/"cams"/(n+".json")).write_text(json.dumps(rows))
            T=np.eye(4);T[:3,3]=[ci*.1,0.,1.]
            self.spec[n]=dict(model="OPENCV_FISHEYE",width=103,height=101,
                params=[60.,61.,51.5,50.5,0.,0.,0.,0.],T_ego_cam=T.tolist(),
                time_offset_s=0.,rs_readout_s=0.,mask="masks/"+n+".png")
        self.frames=[dict(t=float(i),xy=[float(i),0.],yaw=0.,seg=5,
                         ns=[i]*6,dt=[ci*.001 for ci in range(6)])for i in [1,2,3]]

    def context(self,frames=None):
        root=Path(tempfile.mkdtemp(dir=self.root))
        request=write_context(root,self.source,self.masks,self.spec,
                              self.frames if frames is None else frames,"fixed_rig_verification")
        return root,json.loads(request.read_text())

    def test_fixed_config_comes_only_from_supplied_rig_and_exact_native_rows(self):
        root,request=self.context()
        config=load_calibration_config(root/"calibration-config.json",profile="")
        self.assertFalse(config.legacy)
        self.assertEqual(config.data["purpose"],"fixed_rig_verification")
        self.assertIsNone(config.data["ground"])
        self.assertEqual([f["seg"]for f in request["frames"]],[0]*3)
        self.assertEqual([f["role"]for f in request["frames"]],["visual_scale"]*3)
        for name in CAMERA_NAMES:
            np.testing.assert_equal(config.data["cameras"][name]["focal_px"],self.spec[name]["params"][:2])
            np.testing.assert_equal(config.data["cameras"][name]["position_m"],np.array(self.spec[name]["T_ego_cam"])[:3,3])
        self.assertEqual(request["frames"][0]["native_ids"][3]["pts"],1.003)
        self.assertFalse(request["calibration_accepted"])

    def test_wrong_native_id_clock_or_duplicate_rejected_before_pixel_access(self):
        for kind in ["clock","native","duplicate"]:
            f=copy.deepcopy(self.frames)
            if kind=="clock":f[0]["dt"][0]=.01
            if kind=="native":f[0]["native_ids"]=[dict(clip="wrong",pts=0)]*6
            if kind=="duplicate":f[1]["ns"][0]=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                self.context(f)

    def test_context_never_reuses_an_old_cache(self):
        root,request=self.context()
        (root/"work").mkdir();(root/"work/old.txt").write_text("synthetic")
        with self.assertRaises(ValueError):
            write_context(root,self.source,self.masks,self.spec,self.frames,"fixed_rig_verification")
        self.assertEqual((root/"work/old.txt").read_text(),"synthetic")

    def test_native_identity_cannot_leak_across_panels_or_training(self):
        _,request=self.context();panel=request["frames"]
        require_disjoint_selection([panel],[])
        for panels,training in [([panel,panel],[]),([panel],[panel[0]])]:
            with self.assertRaisesRegex(ValueError,"reused"):
                require_disjoint_selection(panels,training)

    def test_baseline_and_refit_masks_bind_stage_cache_inputs(self):
        baseline=self.root/"baseline.json";baseline.write_text('{"synthetic":1}')
        a=verification_inputs(baseline);baseline.write_text('{"synthetic":2}')
        self.assertNotEqual(a["baseline_sha256"],verification_inputs(baseline)["baseline_sha256"])
        root,_=self.context();cp=root/"calibration-config.json";d=json.loads(cp.read_text())
        d["purpose"]="self_calibration";d["selection"]["windows"][0]["role"]="train"
        cp.write_text(json.dumps(d))
        bound=verification_inputs(baseline,cp)
        self.assertEqual(len(bound["refit_mask_sha256"]),6)
        (self.masks/"front.png").write_bytes(b"changed synthetic mask")
        with self.assertRaisesRegex(ValueError,"mask bytes"):
            verification_inputs(baseline,cp)

    def test_refit_never_derives_camera_priors_from_fixed_checker_placeholders(self):
        frames,windows=normalize_frames(self.frames,self.data,"self_calibration")
        with self.assertRaisesRegex(ValueError,"explicit CALIB_CONFIG"):
            build_config(self.spec,self.data,self.masks,windows,"self_calibration")

    def test_incompatible_distortion_or_transform_is_not_silently_converted(self):
        for kind in ["k3","rotation"]:
            old=copy.deepcopy(self.spec)
            if kind=="k3":self.spec["front"]["params"][6]=.01
            else:self.spec["back"]["T_ego_cam"][0][0]=2.
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.context()
            self.spec=old

    def test_generated_purpose_cannot_relax_self_calibration_role_requirements(self):
        root,_=self.context();d=json.loads((root/"calibration-config.json").read_text())
        d["purpose"]="self_calibration"
        with self.assertRaisesRegex(ValueError,"training window"):validate_config(d)
        d["purpose"]="fixed_rig_verification";d["selection"]["windows"][0]["role"]="train"
        with self.assertRaises(ValueError):validate_config(d)

    def test_refit_setup_errors_abort_and_only_explicit_quality_rejection_is_retained(self):
        modules=("calibration","raw","stages")
        saved={n:sys.modules.pop(n) for n in modules if n in sys.modules}
        try:
            with patch.dict(os.environ,dict(RS=str(self.root),RS_INSTALL=str(self.home),RUN_RIG="refit")):
                calibration=importlib.import_module("calibration")
                values={str(self.home/"calib/rig.json"):dict(cameras=self.spec),
                        "data/drive/meta.json":dict(cams=list(CAMERA_NAMES),sizes={n:[103,101] for n in CAMERA_NAMES}),
                        str(calibration.BASELINE):dict(rig_sha256="synthetic"),
                        "inventory.json":dict(moving=[[0.,130.]])}
                train=[dict(t=float(i),seg=i//2,yaw=(i%2)*.3) for i in range(4)]
                with patch.object(calibration,"read",side_effect=lambda p:copy.deepcopy(values[str(p)])), \
                     patch.object(calibration.shutil,"copytree"), patch.object(calibration,"binlink"), \
                     patch.object(calibration,"rig_hash",return_value="synthetic"), \
                     patch.object(calibration,"samples",return_value=([],train)), \
                     patch.object(calibration,"check",return_value=dict(warnings=[],counts={n:60 for n in CAMERA_NAMES})), \
                     patch.object(calibration,"gross",return_value=[]), patch.object(calibration,"write") as write:
                    with patch.object(calibration,"candidate",side_effect=ValueError("config native size mismatch")):
                        with self.assertRaisesRegex(ValueError,"config native size mismatch"):calibration.run()
                    write.assert_not_called()
                    with patch.object(calibration,"candidate",side_effect=calibration.RefitRejected("synthetic quality")):
                        calibration.run()
                    report=write.call_args_list[0].args[1]
                    self.assertEqual(report["selected"],"stored")
                    self.assertIn("synthetic quality",report["warnings"][-1])
        finally:
            for n in modules:sys.modules.pop(n,None)
            sys.modules.update(saved)

    def test_context_result_cannot_cross_requests_configs_or_purposes(self):
        modules=("calibration","raw","stages")
        saved={n:sys.modules.pop(n) for n in modules if n in sys.modules}
        try:
            with patch.dict(os.environ,dict(RS=str(self.root),RS_INSTALL=str(self.home))):
                calibration=importlib.import_module("calibration")
                request=dict(config_sha256="config",purpose="fixed_rig_verification")
                good=dict(format="dashsplat-bound-calibration-result-v1",request_sha256="request",
                          **request,calibration_accepted=False,rig_accepted=False)
                calibration.validate_context_result(good,request,"request")
                for key,value in [("format","wrong"),("request_sha256","other"),("config_sha256","other"),
                                  ("purpose","self_calibration"),("calibration_accepted",True),("rig_accepted",True)]:
                    with self.subTest(key=key),self.assertRaises(ValueError):
                        calibration.validate_context_result(dict(good,**{key:value}),request,"request")
        finally:
            for n in modules:sys.modules.pop(n,None)
            sys.modules.update(saved)

    def test_actual_prepare_and_scene_bind_generated_metadata_without_features_or_solver(self):
        root,request=self.context()
        modules=("features","solve","ground","align","deliver","scale","calibration","raw","stages")
        saved={n:sys.modules.pop(n)for n in modules if n in sys.modules}
        env=dict(RS=str(root),RS_INSTALL=str(self.home),CALIB_CONFIG=str(root/"calibration-config.json"),CALIB_PROFILE="")
        try:
            with patch.dict(os.environ,env):
                calibration=importlib.import_module("calibration");calibration.load_solver()
                def extractor(item):
                    k,c,n=item
                    np.savez(calibration.W/"features"/f"{k:03d}_{c}.npz",p=np.array([[50.,50.]],np.float32),d=np.zeros((1,128),np.uint8))
                with patch.object(calibration,"extract",side_effect=extractor),patch.object(calibration,"match")as match:
                    calibration.prepare(request["frames"])
                match.assert_called_once()
                scene=calibration.Scene("scale")
                self.assertEqual(scene.valid.sum(),3)
                self.assertEqual(scene.config.sha256,request["config_sha256"])
                self.assertTrue((calibration.W/"frame-binding.json").exists())
                with self.assertRaisesRegex(ValueError,"cannot fit camera calibration"):scene.run()
                with patch.object(sys.modules["solve"].subprocess,"run") as subprocess_run:
                    for mode in (0,1):
                        with self.assertRaisesRegex(ValueError,"camera-constant BA mode 2"):
                            scene.ba(1,1.,mode)
                    with self.assertRaisesRegex(ValueError,"camera-constant BA mode 2"):scene.timed()
                    subprocess_run.assert_not_called()
                with self.assertRaisesRegex(ValueError,"already prepared"):calibration.prepare(request["frames"])
                # JSON subprocess responses turn target tuples into lists;
                # paired refit comparison must preserve hashable identities.
                value=dict(target_rows={n:[[1,7]] for n in CAMERA_NAMES},
                           transfer={n:[.5] for n in CAMERA_NAMES},
                           interval_s=[1.,3.],distance_m=2.,telemetry_m=2.)
                response=dict(runs=[dict(start_spacing_m=s,value=copy.deepcopy(value)) for s in [.6,1.3]])
                matched=calibration.target_map()
                with patch.object(calibration,"run_context",return_value=response):
                    calibration.check(self.spec,[self.frames],matched)
                self.assertEqual(matched[0]["front"],{(1,7):.5})
                with patch.object(calibration,"run_context",return_value=dict(error="synthetic rejection")):
                    with self.assertRaisesRegex(calibration.RefitRejected,"synthetic rejection"):
                        calibration.candidate(self.spec,self.frames)
        finally:
            for n in modules:sys.modules.pop(n,None)
            sys.modules.update(saved)


if __name__=="__main__":unittest.main()
