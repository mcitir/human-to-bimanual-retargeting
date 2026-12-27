# Data

**Hand motion:** [EgoDex](https://github.com/apple/ml-egodex) test set, 16 GB, CC BY-NC-ND.

```
curl "https://ml-site.cdn-apple.com/datasets/egodex/test.zip" -o data/test.zip
```

The license doesn't allow commercial use or sharing modified data, so there are no dataset files, converted trajectories or videos in this repo.

**Robot model:** [ALOHA 2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha) from MuJoCo Menagerie, BSD 3-Clause. `scripts/fetch_model.py` downloads it at a fixed commit.
