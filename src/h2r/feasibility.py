"""Per-frame feasibility checks for a joint trajectory."""
from __future__ import annotations

import mujoco
import numpy as np

from .align import GripperTargets
from .egodex import SIDES
from .robot import Aloha

REASONS = ("position", "orientation", "speed", "arm_collision", "table_collision")


def rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0))))


def _side(model: mujoco.MjModel, geom: int) -> str:
    """'left', 'right', or 'world' for table, frame and floor."""
    root = model.body(model.body_rootid[model.geom_bodyid[geom]]).name
    return root.split("/")[0] if "/" in root else "world"


def _closed_gripper(model: mujoco.MjModel, a: int, b: int) -> bool:
    """Fingers of the same gripper touching each other is not a collision."""
    names = {model.body(model.geom_bodyid[g]).name for g in (a, b)}
    return any(names == {f"{s}/left_finger_link", f"{s}/right_finger_link"} for s in SIDES)


def check(robot: Aloha, q: np.ndarray, targets: GripperTargets) -> dict[str, np.ndarray]:
    f, m = robot.cfg["feasibility"], robot.model
    data = mujoco.MjData(m)
    n = len(q)
    pos_err, ori_err = np.zeros((n, 2)), np.zeros((n, 2))
    arm_hit, table_hit = np.zeros(n, bool), np.zeros(n, bool)

    for t in range(n):
        data.qpos[:] = q[t]
        mujoco.mj_forward(m, data)
        for i, s in enumerate(SIDES):
            site = data.site(f"{s}/gripper")
            pos_err[t, i] = np.linalg.norm(site.xpos - targets.position[s][t])
            ori_err[t, i] = rotation_error_deg(site.xmat.reshape(3, 3), targets.rotation[s][t])
        for c in data.contact[: data.ncon]:
            if c.dist > -f["max_penetration_m"] or _closed_gripper(m, c.geom1, c.geom2):
                continue
            if "world" in {_side(m, c.geom1), _side(m, c.geom2)}:
                table_hit[t] = True
            else:
                arm_hit[t] = True

    # only logged, whether it matters depends on the object
    too_wide = np.any([targets.opening[s] > 2 * robot.finger_max for s in SIDES], axis=0)

    arm = np.concatenate([robot.arm_qpos[s] for s in SIDES])
    speed = np.zeros(n)
    speed[1:] = np.abs(np.diff(q[:, arm], axis=0)).max(axis=1) * robot.cfg["data"]["frame_rate_hz"]

    fail = {
        "position": (pos_err > f["max_position_error_m"]).any(axis=1),
        "orientation": (ori_err > f["max_orientation_error_deg"]).any(axis=1),
        "speed": speed > f["max_joint_speed_rad_s"],
        "arm_collision": arm_hit,
        "table_collision": table_hit,
    }
    return {"pos_err_m": pos_err, "ori_err_deg": ori_err, "speed_rad_s": speed,
            "wider_than_gripper": too_wide, **fail,
            "feasible": ~np.any([fail[r] for r in REASONS], axis=0)}


def summarize(result: dict[str, np.ndarray], valid: np.ndarray, cfg: dict) -> dict:
    """One table row per episode, using only the valid frames."""
    row = {"frames": len(valid), "frames_used": int(valid.sum())}
    if not valid.any():
        return {**row, "feasible_share": None, "passed": False}
    row["feasible_share"] = round(float(result["feasible"][valid].mean()), 4)
    for r in REASONS:
        row[f"fail_{r}"] = round(float(result[r][valid].mean()), 4)
    row["wider_than_gripper"] = round(float(result["wider_than_gripper"][valid].mean()), 4)
    row["pos_err_median_mm"] = round(float(np.median(result["pos_err_m"][valid]) * 1000), 2)
    row["pos_err_p95_mm"] = round(float(np.percentile(result["pos_err_m"][valid], 95) * 1000), 2)
    row["speed_p95_rad_s"] = round(float(np.percentile(result["speed_rad_s"][valid], 95)), 3)
    row["passed"] = row["feasible_share"] >= cfg["feasibility"]["min_feasible_share"]
    return row
