"""ALOHA 2 model and baseline IK (joint position limits only)."""
from __future__ import annotations

from pathlib import Path

import mink
import mujoco
import numpy as np

from .align import GripperTargets
from .egodex import SIDES

ARM_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")


class Aloha:
    def __init__(self, cfg: dict, root: Path):
        xml = root / cfg["model_xml"]
        if not xml.exists():
            raise FileNotFoundError(f"{xml} not found, run python scripts/fetch_model.py")
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.home = self.model.key(cfg["home_keyframe"]).qpos.copy()
        self.arm_qpos = {s: np.array([self.model.joint(f"{s}/{j}").qposadr[0] for j in ARM_JOINTS])
                         for s in SIDES}
        self.finger_qpos = {s: np.array([self.model.joint(f"{s}/{f}_finger").qposadr[0]
                                         for f in SIDES]) for s in SIDES}
        self.finger_max = float(self.model.joint("left/left_finger").range[1])

    def track(self, targets: GripperTargets) -> np.ndarray:
        """Frame-by-frame IK, returns joint positions (N, nq)."""
        ik = self.cfg["ik"]
        config = mink.Configuration(self.model, q=self.home)
        tasks = {s: mink.FrameTask(f"{s}/gripper", "site",
                                   position_cost=ik["position_cost"],
                                   orientation_cost=ik["orientation_cost"],
                                   lm_damping=1.0) for s in SIDES}
        posture = mink.PostureTask(self.model, cost=ik["posture_cost"])
        posture.set_target(self.home)
        limits = [mink.ConfigurationLimit(self.model)]

        n = len(targets.position["left"])
        out = np.empty((n, self.model.nq))
        dt = 0.1  # solver step, not physical time
        for t in range(n):
            for s in SIDES:
                pose = mink.SE3.from_rotation_and_translation(
                    mink.SO3.from_matrix(targets.rotation[s][t]), targets.position[s][t])
                tasks[s].set_target(pose)
            steps = ik["iterations_first_frame"] if t == 0 else ik["iterations_per_frame"]
            for _ in range(steps):
                v = mink.solve_ik(config, [*tasks.values(), posture], dt, ik["solver"],
                                  damping=ik["damping"], limits=limits)
                config.integrate_inplace(v, dt)
            out[t] = config.q
            for s in SIDES:
                half = 0.5 * targets.opening[s][t]
                out[t, self.finger_qpos[s]] = np.clip(half, 0.0, self.finger_max)
        return out
