"""Tracking config for EmoTalk3D (gnm_talk.emotalk3d writes the data): NeRSemble's multi-view settings with per-camera
intrinsics and no colour correction."""
from dataclasses import dataclass
from typing import Optional

import tyro

from vhap_gnm.config.nersemble import NersembleDataConfig, NersembleTrackingConfig


@dataclass()
class EmoTalk3DDataConfig(NersembleDataConfig):
    _target: str = "vhap_gnm.data.emotalk3d_dataset.EmoTalk3DDataset"
    image_size_during_calibration: Optional[tuple[int, int]] = None
    use_color_correction: bool = False


@dataclass()
class EmoTalk3DTrackingConfig(NersembleTrackingConfig):
    data: EmoTalk3DDataConfig

    def get_occluded(self):
        pass


if __name__ == "__main__":
    print(tyro.to_yaml(tyro.cli(EmoTalk3DTrackingConfig)))
