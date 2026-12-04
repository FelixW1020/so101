"""All settings for one training run, in one place.

Every run of the study differs in exactly two fields: `encoder` and `train_episodes`.
Everything else stays fixed so the comparison is fair.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    # --- What changes between runs ---
    encoder: str = "scratch"  # "scratch" | "imagenet" | "vjepa2" | "vjepa2_clip" | "dinov2"
    train_episodes: int = 50  # use episodes 0 .. N-1 for training
    # Blind baselines (the phase-0 gate of the robustness study):
    #   "state_only"  both images zeroed: only the joint state is used
    #   "now_only"    the current frame is passed twice: no future frame at all
    blind: str = "none"
    # What the future frame looks like in training (the robustness study's training arms):
    #   "clean" | "synthetic" (blur/low-res/JPEG/noise, half the time) | "predicted" (half the time)
    train_corrupt: str = "clean"
    clip_mode: str = "2"  # vjepa2_clip: "2" = [now, future], "4" = [now, now, future, future]

    # --- Data ---
    dataset_dir: Path = REPO / "data" / "block_to_bin"
    camera: str = "observation.images.front"
    # Episodes held out for validation: never trained on, by any run. Keep them after the
    # largest training set (record 55 demos: 0-49 for training, 50-54 for validation).
    val_episodes: list[int] = field(default_factory=lambda: [50, 51, 52, 53, 54])
    # Episodes only scored, never used to pick a checkpoint. Empty = report on val_episodes
    # (how the original 9 runs worked, which flatters them: the same demos picked and scored).
    test_episodes: list[int] = field(default_factory=list)
    fps: int = 30
    # The model sees "now" and "gap_s seconds later", and predicts every action in between.
    gap_s: float = 0.5
    image_size: int = 224

    # --- Training ---
    steps: int = 8000
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    encoder_lr_scale: float = 0.1  # pretrained encoders that are trained get a gentler learning rate
    num_workers: int = 8
    val_every: int = 500
    seed: int = 0

    # --- Output ---
    out_root: Path = REPO / "models" / "video_action"

    @property
    def horizon(self) -> int:
        """Number of action steps between the two frames (0.5 s at 30 fps = 15)."""
        return round(self.gap_s * self.fps)

    @property
    def run_name(self) -> str:
        name = f"idm_{self.encoder}_{self.train_episodes}ep"
        if self.blind != "none":
            name += f"_{self.blind}"
        if self.train_corrupt != "clean":
            name += f"_{self.train_corrupt}"
        if self.encoder == "vjepa2_clip" and self.clip_mode != "2":
            name += f"_clip{self.clip_mode}"
        if self.seed != 0 or self.test_episodes:  # runs from the robustness study
            name += f"_s{self.seed}"
        return name

    @property
    def out_dir(self) -> Path:
        return self.out_root / self.run_name

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Rebuild a run's config from its saved dict (older runs lack the newer fields)."""
        names = cls.__dataclass_fields__
        kw = {k: v for k, v in d.items() if k in names}
        for k in ("dataset_dir", "out_root"):
            if k in kw:
                kw[k] = Path(kw[k])
        return cls(**kw)
