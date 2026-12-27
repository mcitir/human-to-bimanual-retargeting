"""EgoDex loader. Poses are in the ARKit world frame (metres, y up)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

SIDES = ("left", "right")
JOINTS = ("Hand", "ThumbTip", "IndexFingerTip", "ThumbKnuckle", "IndexFingerKnuckle")


@dataclass
class Episode:
    name: str
    points: dict[str, np.ndarray]   # joint name -> (N, 3)
    confidence: np.ndarray | None   # (N,), minimum over the joints we use
    description: str

    @property
    def n_frames(self) -> int:
        return len(self.points["leftHand"])


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    used = [f"{side}{joint}" for side in SIDES for joint in JOINTS]
    with h5py.File(path, "r") as f:
        points = {k: np.asarray(f[f"transforms/{k}"][:, :3, 3], dtype=float)
                  for k in used + ["leftShoulder", "rightShoulder"]}
        # not every episode has confidences
        confidence = None
        if "confidences" in f and all(k in f["confidences"] for k in used):
            confidence = np.min([f[f"confidences/{k}"][:] for k in used], axis=0)
        which = str(f.attrs.get("which_llm_description", "1"))
        key = "llm_description2" if which == "2" else "llm_description"
        description = str(f.attrs.get(key, ""))
    return Episode(f"{path.parent.name}/{path.stem}", points, confidence, description)
