"""一段血管在仿真里的腔体，和闭环任务进血管时把它摆在哪（2026-12-28，“对第 68 节末尾五件待定事项的答复”第三部分；README 第 68.7、69 节）。

腔体（cavity）：管壁 = 场景文件夹里的三角面（wall.npz），每块面是硬接触（仿真器的 microbubble.geometry.MeshCavity：每个粒子只和形心离它
最近的 wall.planes 块面比）；这一段血管的切口开着，粒子走到切口就离场。切口从中心线（centreline.csv）取：前面或者后面没有点的那几个点。
“到了尽头”的面取在切口的点沿中心线往里 wall.end_inset_radii 个管半径处、垂直于中心线——三角面在切口处参差不齐（最远离切口的点
353 微米，README 第 69 节），往里一个半径处管壁是完整的；离这个点 wall.end_reach_radii 个管半径以内的粒子才算在这个切口处。
通道的高（仿真器的运行开关 wall_strength 用）取管腔直径 block.lumen_diameter_mm。这几个数写在 configs/vessel_rig.json。

摆在哪（placed）：闭环任务的起点是芯片上压好的团（data/…/FORK_STATES.json 的起点和它的存档），存档不动；把血管整个平移，让路线的
第一个点（start_point_mm，场景坐标）正好落在团心上——水平两个方向取相机看到的团心（起点的 along_um、across_um），高度取存档里粒子
按泡数加权的中心。平移量 scene_at_m（场景坐标的原点在这条运行的坐标里在哪，米）每条任务各算各的，写进任务自带的改动
run_changes.chip.vessel；路线上的点照旧写成相对起点的（planner/legs.py），所以和芯片上的连着走走同一段程序。
配置的 run_changes.chip.vessel = {rig: 血管的配置文件, start_point_mm: 团心一开始放在场景里的哪一点}。

离管顶多远（top_above_um）：从一点竖直往上到管壁的距离，闭环每次决策记一次（OFFER.json、HISTORY.json 的 lumen_top_above_um）。
"""

import csv
import json
import pickle
from pathlib import Path

import numpy as np
from microbubble.geometry import MeshCavity

from ..datagen import generate
from . import scene

HERE = Path(__file__).resolve().parents[2]


def cavity(vessel):
    """这条运行的血管腔体（MeshCavity；坐标 = 这条运行的坐标，米）。vessel：运行配置的 chip.vessel（rig、scene_at_m；见本文件开头）。"""
    rig = json.loads((HERE / vessel["rig"]).read_text())
    scene_dir, wall, at_m = HERE / rig["scene_dir"], rig["wall"], np.array(vessel["scene_at_m"])
    rows = {int(row["node"]): row for row in csv.DictReader((scene_dir / "centreline.csv").open())}
    place = lambda node: at_m + 1e-3 * np.array([float(rows[node][key]) for key in ("x_mm", "y_mm", "z_mm")])
    with_child = {int(row["parent"]) for row in rows.values()}
    ends = []
    for node, row in rows.items():
        before = int(row["parent"])
        if before in rows and node in with_child:                 # 前后都有点：不是切口
            continue
        inward = place(before if before in rows else next(other for other in rows if int(rows[other]["parent"]) == node)) - place(node)
        inward, radius_m = inward / np.linalg.norm(inward), 1e-3 * float(row["radius_mm"])
        ends.append(dict(point_m=place(node) + wall["end_inset_radii"] * radius_m * inward, inward=inward,
                         reach_m=wall["end_reach_radii"] * radius_m))
    corners_m = at_m + 1e-3 * np.load(scene_dir / "wall.npz")["corners_mm"].astype(float)
    return MeshCavity(corners_m, ends, 1e-3 * rig["block"]["lumen_diameter_mm"], wall["planes"])


def placed(vessel, start, run_folder):
    """vessel（配置的 run_changes.chip.vessel）加上这条任务的 scene_at_m。start：起点的状态（along_um、across_um）；run_folder：起点的
    存档所在的文件夹（它的 resume.pkl 里有粒子此刻的位置 now_m、还在场的粒子 here）。"""
    with open(Path(run_folder) / generate.CHECKPOINT, "rb") as handle:
        saved = pickle.load(handle)
    bubbles = np.bincount(np.load(Path(run_folder) / "start.npz")["member_group"], minlength=len(saved["now_m"]))
    height_m = np.average(saved["now_m"][saved["here"], 2], weights=bubbles[saved["here"]])
    centre_m = np.array([1e-6 * start["across_um"], 1e-6 * start["along_um"], height_m])   # 这条运行的坐标：x 横、y 沿、z 朝上
    return dict(vessel, scene_at_m=(centre_m - 1e-3 * np.array(vessel["start_point_mm"])).tolist())


def top_above_um(hollow, point_m):
    """从 point_m（这条运行的坐标，米）竖直往上到管壁有多远（微米）。hollow：cavity 给的腔体。"""
    return 1e3 * scene.first_hit_mm(1e3 * np.asarray(point_m), np.array([0.0, 0.0, 1.0]), 1e3 * hollow.lumen.corners_m)
