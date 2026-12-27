"""Run the baseline IK on EgoDex episodes and write a feasibility table."""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2r.align import make_targets  # noqa: E402
from h2r.egodex import load_episode  # noqa: E402
from h2r.feasibility import check, summarize  # noqa: E402
from h2r.robot import Aloha  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True, type=Path, help="folder with one subfolder per task")
parser.add_argument("--task", help="only this task")
parser.add_argument("--limit", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--config", type=Path, default=ROOT / "configs" / "aloha.yaml")
parser.add_argument("--out", type=Path, default=ROOT / "results" / "baseline.csv")
args = parser.parse_args()

cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
files = sorted(args.data.glob(f"{args.task or '*'}/*.hdf5"))
if not files:
    sys.exit(f"no .hdf5 files in {args.data}")
random.Random(args.seed).shuffle(files)
files = files[: args.limit]
print(f"{len(files)} episodes, seed {args.seed}")

robot, rows = Aloha(cfg, ROOT), []
for i, path in enumerate(files, 1):
    start = time.perf_counter()
    try:
        ep = load_episode(path)
        targets = make_targets(ep, cfg)
    except (KeyError, ValueError, OSError) as e:
        rows.append({"episode": f"{path.parent.name}/{path.stem}", "error": str(e)})
        print(f"  {i}/{len(files)} {path.parent.name}/{path.stem}: skipped ({e})")
        continue
    result = check(robot, robot.track(targets), targets)
    has_conf = ep.confidence is not None
    valid = ep.confidence >= cfg["data"]["min_confidence"] if has_conf else np.ones(ep.n_frames, bool)
    row = {"episode": ep.name, "has_confidence": has_conf, **summarize(result, valid, cfg)}
    rows.append(row)
    print(f"  {i}/{len(files)} {ep.name}: feasible {row['feasible_share']} "
          f"({time.perf_counter() - start:.1f} s)")

args.out.parent.mkdir(parents=True, exist_ok=True)
fields = list(dict.fromkeys(k for r in rows for k in r))
with args.out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"{sum(bool(r.get('passed')) for r in rows)}/{len(rows)} episodes passed, saved to {args.out}")
