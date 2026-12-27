"""helmet 的声场设计研究：几种 16 片圆片的布置，在血管场景的三个工作点上各算三个指标。只算声场，不跑仿真。

用法（在本工程根目录，用仿真器的环境）：
    python -m worldmodel.vessel.helmet_design CONFIG_JSON SCENE_DIR OUT_DIR
CONFIG_JSON：configs/helmet_design.json（音调、圆片、四个布置、过关线）。SCENE_DIR：vessel/scene.py 写的场景文件夹。
OUT_DIR：写 HELMET_DESIGN.json（已有同名文件就覆盖）。

声场：均匀的水里单片圆片的公式，就是仿真器的 microbubble.acoustics.WaterDiscs（声压和它的斜率由同一个积分给出）。块体的折射、
反射和衰减都没有算。每片的强弱按“这一片单独开时，在阵列对准点处的声压幅值为 1”归一（unit_fields）。

三个指标（每个布置、每个工作点的两处、每个音调都算）：
    Q1 “管得住的程度”（steepest_slope）：在这一点做一个声压零点（16 片合起来的声压为 0）时，沿某个方向最多能做出多陡的声压坡度。
        16 片在这一点的声压记作 p（16 个复数），沿方向 d 的斜率记作 g（16 个复数）。驱动 a（16 个复数，长度 1）要满足 Σ aₙ pₙ = 0，
        求 |Σ aₙ gₙ| 的最大值：把 g 里和 p 同向的那一份去掉，剩下的长度就是它。再除以波数，成为不带单位的数。
        d 取三个：血管在这一点的切向、水平面内垂直于切向的方向、竖直方向。
        读法上要知道的一件事：三个方向的最大值各用各的驱动，不是同一组驱动同时做到的。一个音调的声压零点附近，声压的平方最多只在
        两个方向上是“谷”（声压是一个复数，等于零是两个条件，三维空间里零点连成一条线），沿这条线没有回复力。
    Q2 “够不够得着”（各片在这一点的声压幅值里最小的一个）：归一以后就是“在这一点的幅值 ÷ 在对准点的幅值”。
    Q3 “放不放得下”（room）：片与片的最小空隙；三条延长线（主路上游端往外、两条子支末端往外，沿末端那一小段的方向）离圆片最近多远；
        从每个工作点竖直往上、往下看，多大的圆锥里没有圆片。只算 16 片圆片本身（实心的矮圆柱），托架、水槽、块体都没有算。
基准（baseline）：现在的 helmet 在它自己的对准点上的 Q1，x、y、z 三个方向；水平两个里小的那个是“现在够用的水平”。

布置怎么摆（layout）：见配置的 layouts_use。整圈绕竖直轴转到哪个角度，取三条延长线离圆片最远的那个（best_azimuth）。
L3 的距离从小到大试，取头一个三个工作点、三个音调的 Q2 都过线的（reach_scan）；试过的每个距离的 Q2 都记下来。

另算一份“换工作点时把整个阵列挪过去”（moved）：每个工作点上都让阵列对准它（整体平移，不转），再算这一点的 Q1、Q2。
它不是第五个布置，只用来回答“放宽哪个前提能过”。

HELMET_DESIGN.json：config；baseline（每个音调的 Q1）；每种 z 的取法（场景的两个文件夹）下每个布置的
    discs、aim_mm、radius_mm、first_azimuth_deg                     片摆在哪
    source_pressure_at_aim                                          每个音调：每单位声源幅值在对准点出多大的声压（16 片的平均；
                                                                    和现在的 helmet 比，就知道同样的声压要多大的驱动）
    scores[工作点][centreline | cluster][音调]                      q1（along、across、vertical，已除以这个音调的基准）、q1_raw、q2
    worst[工作点]                                                   上面这些数在两处、三个音调里最小的；最弱的方向，最强 ÷ 最弱
    moved[工作点]                                                   阵列挪到这个工作点以后的同一套数
    room                                                            Q3 的各个距离和角度
    passes                                                          三条过关线各过没过
L3 另有 reach_scan（试过的每个距离 → 每个音调在三个工作点、两处里最小的 Q2，和最小的 Q1（三个方向里最小的，已除以基准））。
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from microbubble.acoustics import WaterDiscs

from ..datagen.helmet import load_discs

HERE = Path(__file__).resolve().parents[2]
SPOTS = (("centreline", "centreline_mm"), ("cluster", "cluster_mm"))   # 每个工作点的两处：名字、work_points.json 里的键
DIRECTIONS = ("along", "across", "vertical")                           # Q1 的三个方向，对应工作点的 tangent、across、vertical
TURN_PERIOD_DEG = dict(two_rings=45.0, one_ring=22.5)                  # 整圈转过这么多度就和自己重合


def away_from_aim(azimuth_deg, elevation_deg):
    """从对准点指向片的单位方向：方位角绕 z、从 x 轴起；仰角从水平面起。"""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def ring(tag, count, first_azimuth_deg, elevation_deg, radius_mm, aim_mm, diameter_mm):
    """一圈 count 片：圆心离对准点 radius_mm，同一个仰角，方位角等间隔；每片的轴线都对着对准点。键名同仿真器的声源清单（米）。"""
    discs = []
    for k in range(count):
        away = away_from_aim(first_azimuth_deg + k * 360.0 / count, elevation_deg)
        discs.append(dict(id=f"{tag}_{k + 1:02d}", center_local_m=((aim_mm + radius_mm * away) * 1e-3).tolist(),
                          normal_local=(-away).tolist(), active_diameter_m=diameter_mm * 1e-3))
    return discs


def layout(one, first_azimuth_deg, radius_mm, aim_mm, disc_cfg):
    """一个布置的 16 片（配置 layouts 里的一条）。file：照文件原样，对准点从文件的原点挪到 aim_mm。"""
    if one["kind"] == "file":
        return [dict(disc, center_local_m=(np.array(disc["center_local_m"]) + aim_mm * 1e-3).tolist())
                for disc in load_discs(HERE / one["discs_json"])]
    if one["kind"] == "one_ring":
        return ring("ring", 16, first_azimuth_deg, 0.0, radius_mm, aim_mm, disc_cfg["diameter_mm"])
    upper = ring("upper", 8, first_azimuth_deg, one["elevation_deg"], radius_mm, aim_mm, disc_cfg["diameter_mm"])
    lower = ring("lower", 8, first_azimuth_deg + 180.0, -one["elevation_deg"], radius_mm, aim_mm, disc_cfg["diameter_mm"])
    return upper + lower                                               # 上圈第 k 片和下圈第 k 片隔着对准点共线


def middle_of(points_mm):
    """能装下三个点的最小的球的球心：最长边对的角是钝角或直角时取最长边的中点，否则取过三个点的圆的圆心。"""
    a, b, c = points_mm
    sides = {(0, 1): np.sum((a - b) ** 2), (1, 2): np.sum((b - c) ** 2), (0, 2): np.sum((a - c) ** 2)}
    (i, j), longest = max(sides.items(), key=lambda item: item[1])
    if longest >= sum(sides.values()) - longest:
        return 0.5 * (points_mm[i] + points_mm[j])
    u, v = b - a, c - a
    normal = np.cross(u, v)
    return a + (np.cross(normal, u) * (v @ v) + np.cross(v, normal) * (u @ u)) / (2 * normal @ normal)


def unit_fields(discs, tone_Hz, points_mm, aim_mm):
    """每片在各点的声压和斜率，按“这一片单独开时对准点处的声压幅值为 1”归一。

    返回：声压（片 × 点，复数）、斜率（片 × 点 × 3，每米）、波数（每米）、归一前每单位声源幅值在对准点的声压幅值（片）。
    """
    source = WaterDiscs(discs, tone_Hz)
    pressure, slope = source.evaluate(np.vstack([aim_mm, points_mm]) * 1e-3, source.quadrature_order(tone_Hz))
    at_aim = np.abs(pressure[:, 0])
    return pressure[:, 1:] / at_aim[:, None], slope[:, 1:] / at_aim[:, None, None], source.k, at_aim


def steepest_slope(pressure, slope_along, wavenumber):
    """Q1：一个点上，在“16 片合起来的声压为 0”的驱动里（长度 1），沿一个方向最多能做出多陡的声压坡度，除以波数。

    pressure、slope_along：16 片各自在这一点的声压、沿这个方向的斜率（复数）。从 slope_along 里去掉和 pressure 同向的那一份，
    剩下的长度就是最大值（最优的驱动 = 剩下那一份的共轭，归一）。
    """
    rest = slope_along - pressure * (np.vdot(pressure, slope_along) / np.vdot(pressure, pressure))
    return float(np.linalg.norm(rest) / wavenumber)


def baseline(cfg):
    """现在的 helmet 在它自己的对准点（文件的原点）上的 Q1：每个音调 x、y、z 三个方向，和水平两个里小的那个。"""
    discs = load_discs(HERE / cfg["baseline_discs_json"])
    out = {}
    for tone in cfg["tones_Hz"]:
        pressure, slope, k, _ = unit_fields(discs, tone, np.zeros((1, 3)), np.zeros(3))
        q1 = {axis: steepest_slope(pressure[:, 0], slope[:, 0, number], k) for number, axis in enumerate("xyz")}
        out[str(tone)] = dict(q1, horizontal=min(q1["x"], q1["y"]))
    return out


def scores(discs, aim_mm, points, cfg, base):
    """一个布置在给定的几个工作点上的分数：scores[工作点][哪一处][音调] = q1（已除以基准）、q1_raw、q2。
    另返回每个音调每单位声源幅值在对准点的声压幅值（16 片的平均）。"""
    names = [(point, spot) for point in points for spot, _ in SPOTS]
    where = np.array([points[point][key] for point in points for _, key in SPOTS])
    out = {point: {spot: {} for spot, _ in SPOTS} for point in points}
    at_aim = {}
    for tone in cfg["tones_Hz"]:
        pressure, slope, k, source_pressure = unit_fields(discs, tone, where, aim_mm)
        at_aim[str(tone)] = float(source_pressure.mean())
        for number, (point, spot) in enumerate(names):
            raw = {name: steepest_slope(pressure[:, number], slope[:, number] @ np.array(points[point][key]), k)
                   for name, key in zip(DIRECTIONS, ("tangent", "across", "vertical"))}
            out[point][spot][str(tone)] = dict(q1={name: value / base[str(tone)]["horizontal"] for name, value in raw.items()},
                                               q1_raw=raw, q2=float(np.abs(pressure[:, number]).min()))
    return out, at_aim


def worst(point_scores):
    """一个工作点的分数在两处、三个音调里最小的：三个方向的 q1、q2；最弱的方向，最强的方向是它的几倍（最弱的是 0 时没有倍数，记空）。"""
    every = [one for spot in point_scores.values() for one in spot.values()]
    q1 = {name: min(one["q1"][name] for one in every) for name in DIRECTIONS}
    weakest = min(q1, key=q1.get)
    return dict(q1=q1, q2=min(one["q2"] for one in every), weakest=weakest,
                strongest_over_weakest=max(q1.values()) / q1[weakest] if q1[weakest] > 0 else None)


def distance_to_disc_mm(points_mm, disc, thickness_mm):
    """各点到一片圆片的最近距离（毫米；在圆片里面是 0）。圆片 = 实心的矮圆柱：从辐射面往背面长 thickness_mm。"""
    centre, normal = np.array(disc["center_local_m"]) * 1e3, np.array(disc["normal_local"])
    offset = points_mm - centre
    height = offset @ normal                                           # 正 = 在辐射面的前面
    radial = np.linalg.norm(offset - height[:, None] * normal, axis=1)
    beyond_faces = np.maximum(np.maximum(height, -thickness_mm - height), 0.0)
    beyond_rim = np.maximum(radial - 500.0 * disc["active_diameter_m"], 0.0)
    return np.hypot(beyond_faces, beyond_rim)


def disc_surface_mm(disc, thickness_mm, radial_count=21, around_count=120, side_count=9):
    """一片圆片表面上的一层点：前后两个圆面（一圈圈同心圆）和侧面。"""
    centre, normal = np.array(disc["center_local_m"]) * 1e3, np.array(disc["normal_local"])
    u = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    angle = np.arange(around_count) * 2 * np.pi / around_count
    circle = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
    radius_mm = 500.0 * disc["active_diameter_m"]
    faces = [centre - back * normal + r * circle for back in (0.0, thickness_mm) for r in np.linspace(0.0, radius_mm, radial_count)]
    side = [centre - back * normal + radius_mm * circle for back in np.linspace(0.0, thickness_mm, side_count)]
    return np.concatenate(faces + side)


def extension_lines(scene_dir, reach_mm, step_mm):
    """三条延长线上的点（名字 → 点）：主路上游端往外、两条子支末端往外，各沿末端那一小段中心线的方向走 reach_mm。"""
    rows = list(csv.DictReader((Path(scene_dir) / "centreline.csv").open()))
    where = {int(row["node"]): np.array([float(row[key]) for key in ("x_mm", "y_mm", "z_mm")]) for row in rows}
    main = [int(row["node"]) for row in rows if row["part"] == "main"]
    ends = {"inlet": (main[0], main[1])}                               # （末端的点，往里的下一个点）
    for part in sorted({row["part"] for row in rows} - {"main"}):
        last = [row for row in rows if row["part"] == part][-1]
        ends[part] = (int(last["node"]), int(last["parent"]))
    lines = {}
    for name, (end, inner) in ends.items():
        way = (where[end] - where[inner]) / np.linalg.norm(where[end] - where[inner])
        lines[name] = where[end] + np.arange(0.0, reach_mm, step_mm)[:, None] * way
    return lines


def line_room_mm(discs, lines, thickness_mm):
    """每条延长线离圆片最近多远（毫米）。"""
    return {name: float(min(distance_to_disc_mm(points, disc, thickness_mm).min() for disc in discs)) for name, points in lines.items()}


def best_azimuth(make, lines, cfg, period_deg):
    """整圈绕竖直轴转到哪个角度：按 azimuth_step_deg 试一遍，取三条延长线离圆片最远的那个。make(角度) → 16 片。"""
    thickness_mm = cfg["disc"]["thickness_mm"]
    tried = np.arange(0.0, period_deg, cfg["azimuth_step_deg"])
    room = [min(line_room_mm(make(azimuth), lines, thickness_mm).values()) for azimuth in tried]
    return float(tried[int(np.argmax(room))])


def room(discs, lines, points, cfg):
    """Q3 的各个数：片与片的最小空隙，三条延长线离圆片最近多远，每个工作点竖直往上、往下看没有圆片的圆锥的半角。"""
    thickness_mm = cfg["disc"]["thickness_mm"]
    surfaces = [disc_surface_mm(disc, thickness_mm) for disc in discs]
    gap = min(distance_to_disc_mm(surfaces[i], discs[j], thickness_mm).min()
              for i, j in itertools.permutations(range(len(discs)), 2))
    every = np.concatenate(surfaces)
    view = {}
    for side, sign in (("above", 1.0), ("below", -1.0)):
        view[side] = {}
        for name, point in points.items():
            offset = every - np.array(point["centreline_mm"])
            ahead = sign * offset[:, 2] > 0
            angle = np.degrees(np.arctan2(np.linalg.norm(offset[ahead, :2], axis=1), sign * offset[ahead, 2]))
            view[side][name] = float(angle.min()) if ahead.any() else 90.0
    return dict(disc_gap_mm=float(gap), extension_mm=line_room_mm(discs, lines, thickness_mm), view_half_angle_deg=view)


def passes(point_scores, space, cfg):
    """三条过关线各过没过。"""
    lines, need = cfg["pass"], cfg["room"]
    low = [worst(one) for one in point_scores.values()]
    view = space["view_half_angle_deg"]
    return dict(
        q1=all(min(one["q1"].values()) >= lines["q1_share_of_baseline"] for one in low),
        q2=all(one["q2"] >= lines["q2"] for one in low),
        q3=bool(space["disc_gap_mm"] > 0 and min(space["extension_mm"].values()) >= 0.5 * need["tube_outer_diameter_mm"]
                and max(min(view[side].values()) for side in view) >= need["view_half_angle_deg"]))


def study(cfg, scene_dir, base):
    """一种 z 的取法下四个布置的全部结果。"""
    points = json.loads((Path(scene_dir) / "work_points.json").read_text())["work_points"]
    centres = np.array([one["centreline_mm"] for one in points.values()])
    grid = np.arange(cfg["radius_grid_mm"][0], cfg["radius_grid_mm"][1] + 1e-9, cfg["radius_grid_mm"][2])
    lines = extension_lines(scene_dir, grid[-1] + 40.0, cfg["room"]["line_step_mm"])
    out = {}
    for name, one in cfg["layouts"].items():
        aim_mm = middle_of(centres) if one["aim"] == "middle" else np.array(points[one["aim"]]["centreline_mm"])

        def placed(radius_mm, aim_mm=aim_mm, one=one):
            """这个距离上的 16 片和整圈转到的角度（file 不转）。"""
            if one["kind"] == "file":
                return layout(one, None, None, aim_mm, cfg["disc"]), None
            azimuth = best_azimuth(lambda a: layout(one, a, radius_mm, aim_mm, cfg["disc"]), lines, cfg, TURN_PERIOD_DEG[one["kind"]])
            return layout(one, azimuth, radius_mm, aim_mm, cfg["disc"]), azimuth

        record = {}
        if one.get("radius_mm") == "reach":                            # 从近到远试，取头一个 Q2 都过线的距离
            record["reach_scan"] = []
            radius_mm = None
            for tried in grid:
                reached = scores(placed(tried)[0], aim_mm, points, cfg, base)[0]
                every = {str(tone): [spot[str(tone)] for point in reached.values() for spot in point.values()] for tone in cfg["tones_Hz"]}
                lowest = {tone: min(one["q2"] for one in some) for tone, some in every.items()}
                record["reach_scan"].append(dict(radius_mm=float(tried), q2=lowest,
                                                 q1={tone: min(min(one["q1"].values()) for one in some) for tone, some in every.items()}))
                if radius_mm is None and min(lowest.values()) >= cfg["pass"]["q2"]:
                    radius_mm = float(tried)
        else:
            radius_mm = one.get("radius_mm")
        discs, azimuth = placed(radius_mm)
        point_scores, at_aim = scores(discs, aim_mm, points, cfg, base)
        space = room(discs, lines, points, cfg)
        moved = {}
        for point, spot in points.items():                             # 换工作点时把整个阵列挪过去
            shift_mm = np.array(spot["centreline_mm"]) - aim_mm
            shifted = [dict(disc, center_local_m=(np.array(disc["center_local_m"]) + shift_mm * 1e-3).tolist()) for disc in discs]
            moved[point] = worst(scores(shifted, aim_mm + shift_mm, {point: spot}, cfg, base)[0][point])
        record.update(title=one["title"], kind=one["kind"], aim_mm=aim_mm.tolist(), radius_mm=radius_mm, first_azimuth_deg=azimuth,
                      discs=discs, source_pressure_at_aim=at_aim, scores=point_scores,
                      worst={point: worst(value) for point, value in point_scores.items()}, moved=moved, room=space,
                      passes=passes(point_scores, space, cfg))
        out[name] = record
    return out


def main(config_json, scene_dir, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    base = baseline(cfg)
    scene = json.loads((Path(scene_dir) / "SCENE.json").read_text())
    record = dict(description="helmet 的声场设计研究：四个布置在血管场景三个工作点上的 Q1、Q2、Q3（worldmodel/vessel/helmet_design.py）。",
                  config=cfg, scene=dict(folder=str(scene_dir), files={name: one["files"] for name, one in scene["orientations"].items()}),
                  baseline=base, orientations={name: study(cfg, Path(scene_dir) / name, base) for name in scene["orientations"]})
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "HELMET_DESIGN.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    for tone, one in base.items():
        print(f"baseline {float(tone) / 1e6:.2f} MHz  x {one['x']:.3f}  y {one['y']:.3f}  z {one['z']:.3g}")
    for orientation, layouts in record["orientations"].items():
        print(orientation)
        for name, one in layouts.items():
            print(f"  {name}  radius {one['radius_mm']}  azimuth {one['first_azimuth_deg']}  passes {one['passes']}")
            for point, low in one["worst"].items():
                print(f"    {point}  q1 " + "  ".join(f"{key} {value:.2f}" for key, value in low["q1"].items()) + f"   q2 {low['q2']:.2f}"
                      f"   moved: q1 min {min(one['moved'][point]['q1'].values()):.2f}  q2 {one['moved'][point]['q2']:.2f}")
            space = one["room"]
            print(f"    gap {space['disc_gap_mm']:.2f}  lines " + "  ".join(f"{key} {value:.2f}" for key, value in space["extension_mm"].items())
                  + "  view above " + " ".join(f"{value:.0f}" for value in space["view_half_angle_deg"]["above"].values())
                  + "  below " + " ".join(f"{value:.0f}" for value in space["view_half_angle_deg"]["below"].values()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
