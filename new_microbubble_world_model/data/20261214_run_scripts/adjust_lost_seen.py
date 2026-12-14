"""D2：一步以后还在画面里、却不属于任何认出来的团的那些团——画面上到底有没有它（分割这一步找不找得到）。
找得到而跟踪程序没有给它编号 = 跟踪程序连不上（走得太快，连不成 5 张画面的一条轨迹）。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import bubble_tracker
from worldmodel.datagen import camera

batch = Path(sys.argv[1])
seg = bubble_tracker.SegParams()
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seg.close, seg.close))
seen = unseen = 0
per_picture = []
for folder in sorted(batch.glob("runs/run_*")):
    record = json.loads((folder / "RUN.json").read_text())
    done = record["steps_done"]
    if done == 0:
        continue
    cfg = record["config"]
    cam = cfg["camera"]
    half_along = cam["shape_px"][1] * cam["um_per_px"] * 0.5e-6
    half_across = cam["shape_px"][0] * cam["um_per_px"] * 0.5e-6
    objects, start = dict(np.load(folder / "objects.npz")), np.load(folder / "start.npz")
    made = np.load(folder / "samples.npz")
    if not (made["lost"][:done] & made["before_mask"][:done]).any():
        continue
    path = np.load(folder / "trajectory.npz")
    positions_m = path["positions_m"].astype(float)
    pictures = camera.frames(positions_m[: done * 5 + 1], path["radii_m"], record["view_centre_y_m"], cam, record["seed"])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    for k in range(done):
        slots = np.flatnonzero(made["lost"][k] & made["before_mask"][k])
        if not len(slots):
            continue
        before = camera.owners(positions_m[k * 5], record["view_centre_y_m"], cam, camera.stored_outlines(objects, k * 5))
        end = positions_m[(k + 1) * 5]
        inside = (np.abs(end[:, 1] - record["view_centre_y_m"]) <= half_along) & (np.abs(end[:, 0]) <= half_across)
        labels = bubble_tracker.segment(pictures[(k + 1) * 5].astype(np.float32), np.full(pictures.shape[1:], cam["background_grey"], dtype=np.float32), seg, kernel)[0]
        blobs = camera.labelled(end, record["view_centre_y_m"], cam, labels)
        for slot in slots:
            mine = before == made["before_id"][k, slot]
            if not mine.any() or (bubbles[mine] * inside[mine]).sum() < 0.5 * bubbles[mine].sum():
                continue
            found = (bubbles[mine] * (blobs[mine] > 0)).sum() / bubbles[mine].sum()
            seen += found >= 0.5
            unseen += found < 0.5
            steps = np.linalg.norm(np.diff(positions_m[k * 5:(k + 1) * 5 + 1][:, mine, :2], axis=0), axis=2)
            per_picture.append(np.median(steps.max(axis=0)) * 1e6)
print("still in the view at the end, in no tracked cluster:", seen + unseen)
print("  the segmentation finds a dark blob on it in the end picture:", int(seen), " does not:", int(unseen))
print("  largest move between two pictures (um), quartiles:", np.round(np.percentile(per_picture, [25, 50, 75]), 1),
      " above the tracker's 15 px gate (%.1f um): %d of %d" % (15 * 1.740515958821037, int((np.array(per_picture) > 15 * 1.740515958821037).sum()), len(per_picture)))
