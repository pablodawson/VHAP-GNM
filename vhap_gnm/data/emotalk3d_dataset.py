"""EmoTalk3D (ECCV 2024): 11 calibrated 512 px views over 180 degrees. NeRSemble's folder layout (written by
gnm_talk.emotalk3d), but every camera has its own intrinsics and there is no colour correction:

    <root_folder>/camera_params/<subject>/camera_params.json   {"intrinsics": {cam: K}, "world_2_cam": {cam: 4x4},
                                                                "height": H, "width": W}  (metres, OpenCV)
    <root_folder>/<subject>/<sequence>/{images,alpha_maps}/cam_<cam>_<timestep>.jpg
"""
import json

import torch

from vhap_gnm.data.nersemble_dataset import NeRSembleDataset
from vhap_gnm.util import camera


class EmoTalk3DDataset(NeRSembleDataset):
    def load_camera_params(self, camera_params_path=None):
        if camera_params_path is None:
            camera_params_path = self.cfg.root_folder / "camera_params" / self.cfg.subject / "camera_params.json"
        param = json.load(open(camera_params_path))
        H, W = param["height"], param["width"]
        self.camera_ids = list(param["world_2_cam"].keys())
        K = torch.tensor([param["intrinsics"][k] for k in self.camera_ids], dtype=torch.float32)  # (N, 3, 3)
        w2c = torch.tensor([param["world_2_cam"][k] for k in self.camera_ids], dtype=torch.float32)
        R, T = w2c[..., :3, :3], w2c[..., :3, 3]
        orientation = R.transpose(-1, -2)
        location = R.transpose(-1, -2) @ -T[..., None]
        if self.cfg.align_cameras_to_axes:
            orientation, location = camera.align_cameras_to_axes(orientation, location, target_convention="opengl")
        if self.cfg.camera_convention_conversion is not None:
            orientation, K = camera.convert_camera_convention(self.cfg.camera_convention_conversion, orientation, K,
                                                              H, W)
        if self.cfg.target_extrinsic_type == "w2c":
            extrinsic = torch.cat([orientation.transpose(-1, -2), orientation.transpose(-1, -2) @ -location], dim=-1)
        else:
            extrinsic = torch.cat([orientation, location], dim=-1)
        self.camera_params = {c: {"intrinsic": K[i], "extrinsic": extrinsic[i]} for i, c in enumerate(self.camera_ids)}

    def filter_division(self, division):
        assert division is None, "EmoTalk3D has no camera divisions"
