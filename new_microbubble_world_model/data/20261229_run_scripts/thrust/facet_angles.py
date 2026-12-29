"""沿管顶路线相邻三角面法向夹角的分布（README 第 70 节“顺带补报”；只读血管的场景文件，不算仿真）。

用法（在本工程根目录；只要 numpy）：python data/20261229_run_scripts/thrust/facet_angles.py RIG_JSON OUT_JSON
    RIG_JSON = configs/vessel_rig.json（scene_dir：centreline.csv、wall.npz、work_points.json；route：从哪个工作点到哪个工作点）

怎么数：沿中心线从路线的头一个工作点走到最后一个（同 vessel/force_account.py 的 route），每 STEP_MM 取一个点，从这个点竖直往上打到
管壁（Möller–Trumbore 算法），记下打中的是哪一块三角面——这就是团贴着管顶滑时依次压到的面。打中的面每换一块，算前后两块的法向夹几度
（法向取朝管腔里的那一侧，所以翻过来的面不会算成 180°）。报：路线多长、换了几次面、一块面沿路线平均多长、夹角的分位数和超过几个
界线的次数。管壁在仿真器里的做法（microbubble.geometry.MeshLumen）：粒子压在一块面的里面时，墙的法向就是这块面自己的法向，所以
团从一块面滑到下一块时，墙的方向一下子转这么多度。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

STEP_MM = 0.005
rig = json.loads(Path(sys.argv[1]).read_text())
r, scene_dir = rig["route"], Path(rig["scene_dir"])
rows = {int(row["node"]): row for row in csv.DictReader((scene_dir / "centreline.csv").open())}
nodes = [r["last_node"]]
while nodes[0] != r["first_node"]:
    nodes.insert(0, int(rows[nodes[0]]["parent"]))
line_mm = np.array([[float(rows[node][key]) for key in ("x_mm", "y_mm", "z_mm")] for node in nodes])
along_mm = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line_mm, axis=0), axis=1))])
points = json.loads((scene_dir / "work_points.json").read_text())["work_points"]
marks = [float(np.mean([along_mm[nodes.index(node)] for node in points[name]["nodes"]])) for name in r["work_points"]]
corners = np.load(scene_dir / "wall.npz")["corners_mm"].astype(float)
edge_1, edge_2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
normals = np.cross(edge_1, edge_2)
normals /= np.linalg.norm(normals, axis=1, keepdims=True)
up = np.array([0.0, 0.0, 1.0])
h = np.cross(up, edge_2)
det = (edge_1 * h).sum(axis=1)
facing = np.abs(det) > 1e-12
det = np.where(facing, det, 1.0)

hits, where = [], np.arange(marks[0], marks[-1], STEP_MM)
for s in where:
    start = np.array([np.interp(s, along_mm, line_mm[:, k]) for k in range(3)])
    offset = start - corners[:, 0]
    u = (offset * h).sum(axis=1) / det
    q = np.cross(offset, edge_1)
    v = (q @ up) / det
    travelled = (edge_2 * q).sum(axis=1) / det
    hit = facing & (u >= 0) & (v >= 0) & (u + v <= 1) & (travelled > 0)
    hits.append(int(np.flatnonzero(hit)[travelled[hit].argmin()]))
hits = np.array(hits)
inward = normals[hits] * np.where(normals[hits, 2] < 0, 1.0, -1.0)[:, None]      # 管顶的面：朝管腔里就是朝下
change = np.flatnonzero(hits[1:] != hits[:-1])
angle = np.degrees(np.arccos(np.clip((inward[change] * inward[change + 1]).sum(axis=1), -1.0, 1.0)))
made = dict(rig=sys.argv[1], scene_dir=str(scene_dir), work_points=r["work_points"], route_mm=float(marks[-1] - marks[0]), sample_step_mm=STEP_MM,
            samples=int(len(where)), facets_in_the_wall=int(len(corners)), facet_changes=int(len(change)),
            mean_length_on_one_facet_um=float(1e3 * (marks[-1] - marks[0]) / (len(change) + 1)),
            angle_deg=dict(median=float(np.median(angle)), mean=float(angle.mean()), p75=float(np.percentile(angle, 75)), p90=float(np.percentile(angle, 90)),
                           p99=float(np.percentile(angle, 99)), largest=float(angle.max())),
            changes_above_deg={str(limit): int((angle > limit).sum()) for limit in (2, 5, 10, 20)},
            largest_at_route_mm=float(where[change[angle.argmax()]] - marks[0]))
Path(sys.argv[2]).write_text(json.dumps(made, indent=1) + "\n")
np.savez_compressed(Path(sys.argv[2]).with_suffix(".npz"), route_mm=where[change] - marks[0], angle_deg=angle, facet_before=hits[change], facet_after=hits[change + 1])
print(json.dumps(made, indent=1))
