"""Download the ALOHA 2 model from MuJoCo Menagerie."""
import subprocess
from pathlib import Path

COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
TARGET = Path(__file__).resolve().parents[1] / "third_party" / "mujoco_menagerie"


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


if (TARGET / "aloha" / "scene.xml").exists():
    print(f"already there: {TARGET}")
else:
    TARGET.parent.mkdir(exist_ok=True)
    # sparse checkout, we only need the aloha folder
    git("clone", "--filter=blob:none", "--no-checkout",
        "https://github.com/google-deepmind/mujoco_menagerie", str(TARGET))
    git("-C", str(TARGET), "sparse-checkout", "set", "aloha")
    git("-C", str(TARGET), "checkout", COMMIT)
    print(f"saved to {TARGET}")
