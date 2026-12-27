import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2r.align import GripperTargets, make_targets, world_to_robot_rotation  # noqa: E402
from h2r.egodex import load_episode  # noqa: E402
from h2r.feasibility import check, summarize  # noqa: E402
from h2r.robot import Aloha  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "aloha.yaml").read_text(encoding="utf-8"))


def write_episode(path, n=30, yaw=0.0, speed=0.0):
    """Person facing -z with both hands in front, turned by yaw."""
    base = {"Shoulder": (0.18, 1.40, 0.0), "Hand": (0.25, 1.05, -0.35),
            "ThumbKnuckle": (0.17, 1.02, -0.36), "IndexFingerKnuckle": (0.17, 1.06, -0.36),
            "ThumbTip": (0.12, 1.00, -0.37), "IndexFingerTip": (0.12, 1.04, -0.37)}
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    with h5py.File(path, "w") as f:
        for side, sign in (("left", -1), ("right", 1)):
            for joint, (x, y, z) in base.items():
                pts = np.tile([sign * x, y, z], (n, 1)).astype(float)
                if joint != "Shoulder":
                    pts[:, 2] -= speed * np.arange(n) / 30.0
                tf = np.tile(np.eye(4), (n, 1, 1))
                tf[:, :3, 3] = pts @ turn.T
                f[f"transforms/{side}{joint}"] = tf
        f.attrs["llm_description"] = "test"
    return path


@pytest.fixture(scope="module")
def robot():
    return Aloha(CFG, ROOT)


def test_axes(tmp_path):
    ep = load_episode(write_episode(tmp_path / "0.hdf5", speed=0.1))
    t = make_targets(ep, CFG)
    assert t.position["left"][0, 0] < 0 < t.position["right"][0, 0]
    assert t.position["left"][-1, 1] > t.position["left"][0, 1]
    assert np.linalg.det(world_to_robot_rotation(ep)) == pytest.approx(1)


def test_heading_invariance(tmp_path):
    a = make_targets(load_episode(write_episode(tmp_path / "0.hdf5")), CFG)
    b = make_targets(load_episode(write_episode(tmp_path / "1.hdf5", yaw=1.1)), CFG)
    for s in ("left", "right"):
        assert np.allclose(a.position[s], b.position[s], atol=1e-9)
        assert np.allclose(a.rotation[s], b.rotation[s], atol=1e-9)


def test_target_rotations_are_valid(tmp_path):
    t = make_targets(load_episode(write_episode(tmp_path / "0.hdf5")), CFG)
    for s in ("left", "right"):
        assert np.allclose(t.rotation[s].transpose(0, 2, 1) @ t.rotation[s], np.eye(3), atol=1e-9)
        assert np.allclose(np.linalg.det(t.rotation[s]), 1)


def test_ik_reachable_pose(robot):
    q = robot.home.copy()
    q[robot.arm_qpos["left"]] += [0.2, 0.1, -0.1, 0.1, 0.1, 0.2]
    data = mujoco.MjData(robot.model)
    data.qpos[:] = q
    mujoco.mj_forward(robot.model, data)
    pos = {s: np.tile(data.site(f"{s}/gripper").xpos, (3, 1)) for s in ("left", "right")}
    rot = {s: np.tile(data.site(f"{s}/gripper").xmat.reshape(3, 3), (3, 1, 1)) for s in ("left", "right")}
    t = GripperTargets(pos, rot, {s: np.zeros(3) for s in ("left", "right")})
    r = check(robot, robot.track(t), t)
    assert r["pos_err_m"].max() < 0.002 and r["ori_err_deg"].max() < 1
    assert r["feasible"].all()


def test_unreachable_and_too_fast(robot):
    home = np.tile(robot.home, (3, 1))
    data = mujoco.MjData(robot.model)
    data.qpos[:] = robot.home
    mujoco.mj_forward(robot.model, data)
    pos = {s: np.tile(data.site(f"{s}/gripper").xpos, (3, 1)) for s in ("left", "right")}
    rot = {s: np.tile(data.site(f"{s}/gripper").xmat.reshape(3, 3), (3, 1, 1)) for s in ("left", "right")}
    t = GripperTargets(pos, rot, {s: np.zeros(3) for s in ("left", "right")})
    fast = home.copy()
    fast[1, robot.arm_qpos["left"][0]] += 0.2  # 6 rad/s
    assert check(robot, fast, t)["speed"].tolist() == [False, True, True]
    pos["left"] = pos["left"] + [0, 5.0, 0]
    r = check(robot, robot.track(t), t)
    assert r["position"].all() and not r["feasible"].any()


def test_arm_collision(robot):
    p = np.tile([0.0, -0.019, 0.3], (2, 1))
    rot = {"left": np.tile(np.eye(3), (2, 1, 1)),
           "right": np.tile(np.diag([-1.0, -1.0, 1.0]), (2, 1, 1))}
    t = GripperTargets({"left": p, "right": p}, rot, {s: np.zeros(2) for s in ("left", "right")})
    assert check(robot, robot.track(t), t)["arm_collision"].any()


def test_low_confidence_frames_excluded(robot):
    ok = np.array([True, True, False, True])
    r = {k: np.zeros(4, bool) for k in ("position", "orientation", "speed", "arm_collision", "table_collision",
                                       "wider_than_gripper")}
    r.update(feasible=ok, pos_err_m=np.zeros((4, 2)), speed_rad_s=np.zeros(4))
    row = summarize(r, np.array([True, True, True, False]), CFG)
    assert (row["frames"], row["frames_used"]) == (4, 3)
    assert row["feasible_share"] == pytest.approx(2 / 3, abs=1e-4) and not row["passed"]
