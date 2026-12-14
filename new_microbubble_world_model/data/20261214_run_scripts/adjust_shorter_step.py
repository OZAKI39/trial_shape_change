"""D2 的补充估算：同一批运行，把"一步"按更短的时间窗重新取样本（不重跑仿真），看有团找不到的样本占几成。
窗口 5 张画面 = 现在的一步（0.102 秒，应当和数据集里的数相同）；2 张 = 0.0408 秒；1 张 = 0.0204 秒。
窗口里旋钮没有重新抽（还是原来那一步的），所以只是"时间短了以后团走不走得出画面"的估算。"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.datagen import camera, samples

batch = Path(sys.argv[1])
out = {}
for window in (5, 2, 1):
    total = lost_samples = clusters = lost_clusters = 0
    by_tone = {}
    for folder in sorted(batch.glob("runs/run_*")):
        record = json.loads((folder / "RUN.json").read_text())
        done = record["steps_done"]
        if done == 0:
            continue
        cfg = record["config"]
        objects, start = dict(np.load(folder / "objects.npz")), np.load(folder / "start.npz")
        knobs = np.load(folder / "knobs.npz")
        positions_m = np.load(folder / "trajectory.npz")["positions_m"].astype(float)
        frames = done * 5
        windows = frames // window
        owners = np.array([camera.owners(positions_m[k * window], record["view_centre_y_m"], cfg["camera"],
                                         camera.stored_outlines(objects, k * window)) for k in range(windows + 1)])
        bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
        made = samples.from_run(objects, owners, bubbles, record["view_centre_y_m"], cfg["camera"], windows, window,
                                cfg["samples"]["clumps_in"], cfg["samples"]["slots_out"])
        gone = made["lost"] & made["before_mask"]
        total += windows
        lost_samples += gone.any(axis=1).sum()
        clusters += made["before_mask"].sum()
        lost_clusters += gone.sum()
        tone = knobs["tone_Hz"][np.minimum(np.arange(windows) * window // 5, done - 1)] / 1e6
        for lo, hi in ((0.0, 1.5), (1.5, 2.8)):
            m = (tone > lo) & (tone <= hi)
            row = by_tone.setdefault(f"{lo}-{hi}", [0, 0])
            row[0] += int(m.sum())
            row[1] += int(gone.any(axis=1)[m].sum())
    out[f"{window * 0.0204:.4f} s"] = dict(samples=int(total), with_a_lost_cluster=int(lost_samples), share=round(lost_samples / total, 4),
                                           clusters=int(clusters), lost_clusters=int(lost_clusters),
                                           by_tone_MHz={k: dict(samples=v[0], lost=v[1], share=round(v[1] / max(v[0], 1), 4)) for k, v in by_tone.items()})
print(json.dumps(out, indent=1))
