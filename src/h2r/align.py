"""Human hand motion -> gripper targets.

Robot frame: x right, y forward, z up, table at z = 0.
Gripper frame: x approach, y finger opening.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .egodex import SIDES, Episode

UP = np.array([0.0, 1.0, 0.0])


@dataclass
class GripperTargets:
    position: dict[str, np.ndarray]   # side -> (N, 3)
    rotation: dict[str, np.ndarray]   # side -> (N, 3, 3)
    opening: dict[str, np.ndarray]    # side -> (N,) thumb-index distance


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def world_to_robot_rotation(ep: Episode) -> np.ndarray:
    """Heading from the shoulder line. The head moves too much for this."""
    right = np.median(ep.points["rightShoulder"] - ep.points["leftShoulder"], axis=0)
    right = right - (right @ UP) * UP
    if np.linalg.norm(right) < 1e-3:
        raise ValueError(f"{ep.name}: cannot get heading from shoulders")
    right = _unit(right)
    forward = np.cross(UP, right)
    return np.stack([right, forward, UP])


def make_targets(ep: Episode, cfg: dict) -> GripperTargets:
    a = cfg["alignment"]
    R = world_to_robot_rotation(ep)
    p = {k: v @ R.T for k, v in ep.points.items()}

    pinch = {s: 0.5 * (p[f"{s}ThumbTip"] + p[f"{s}IndexFingerTip"]) for s in SIDES}
    both = np.concatenate([pinch["left"], pinch["right"]])

    # centre the motion between the arms, lowest point just above the table
    origin = np.array([*np.median(both[:, :2], axis=0), np.percentile(both[:, 2], 2)])
    offset = np.array([*a["workspace_center_xy"], a["table_clearance_m"]])

    position, rotation, opening = {}, {}, {}
    for s in SIDES:
        position[s] = (pinch[s] - origin) * a["scale"] + offset
        x = _unit(pinch[s] - p[f"{s}Hand"])
        # knuckles instead of fingertips, the tips are too close in a closed pinch
        y = p[f"{s}IndexFingerKnuckle"] - p[f"{s}ThumbKnuckle"]
        y = _unit(y - np.sum(y * x, axis=1, keepdims=True) * x)
        rot = np.stack([x, y, np.cross(x, y)], axis=-1)
        # The gripper is symmetric about x, so use whichever half turn has z up.
        # Decided per episode, otherwise the target can flip mid-motion.
        if np.median(rot[:, 2, 2]) < 0:
            rot[:, :, 1:] *= -1
        rotation[s] = rot
        opening[s] = np.linalg.norm(p[f"{s}ThumbTip"] - p[f"{s}IndexFingerTip"], axis=1)
    return GripperTargets(position, rotation, opening)
