# human-to-bimanual-retargeting

Maps recorded human hand motion to a simulated ALOHA 2 robot and checks where the robot can't follow: out of reach, wrist angle, joint speed, collisions between the arms or with the table.

Work in progress. The IK baseline and the checks are in place, results are not in yet.

## Setup

Python 3.13.

```
pip install -r requirements.txt
python scripts/fetch_model.py
python -m pytest
```

The hand data comes from the EgoDex test set (16 GB), see [DATA.md](DATA.md).

## Usage

```
python scripts/run_baseline.py --data data/test --limit 20
```

This picks 20 random episodes (fixed seed) and writes `results/baseline.csv`, one row per episode. Settings are in `configs/aloha.yaml`.

## How it works

- `egodex.py` loads wrist, thumb and index finger positions for both hands.
- `align.py` places the person in front of the robot, using the shoulder line for the heading, and turns each pinch into a gripper pose. One transform per episode.
- `robot.py` tracks the gripper poses with [mink](https://github.com/kevinzakka/mink). The IK setup is based on mink's `arm_aloha.py` example. The baseline only knows joint position limits.
- `feasibility.py` checks every frame and records why it failed.

## Limitations

- Kinematics only, no contact forces or object motion.
- ALOHA 2 has a fixed base and parallel grippers.
- EgoDex hand poses are headset estimates, so they carry some error themselves.

## TODO

- [ ] baseline numbers on EgoDex
- [ ] retargeting with speed and collision limits
- [ ] optimise where the person is placed relative to the robot
