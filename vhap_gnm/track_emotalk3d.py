import tyro

from vhap_gnm.config.emotalk3d import EmoTalk3DTrackingConfig
from vhap_gnm.model.tracker import GlobalTracker


if __name__ == "__main__":
    tyro.extras.set_accent_color("bright_yellow")
    cfg = tyro.cli(EmoTalk3DTrackingConfig)

    tracker = GlobalTracker(cfg)
    tracker.optimize()
