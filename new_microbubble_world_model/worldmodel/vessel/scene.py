"""血管场景的定义（“血管环境”第一版）：从血管工程的模型里取出选定的一段，放进场景坐标，写成几份小文件。

血管的数据在另一个工程 new_human_vessel_flow 里，由 figures/vessel.py 的 read_vessel 读（只读，不往那边写任何东西）。
取哪一段、坐标怎么定、工作点在哪，都写在配置里（configs/vessel_scene.json；点号是 fitted_centerline.swc 里的编号）。

用法（在本工程根目录，用仿真器的环境）：
    python -m worldmodel.vessel.scene CONFIG_JSON VESSEL_DIR OUT_DIR
VESSEL_DIR：new_human_vessel_flow 工程的根目录。OUT_DIR：新建的输出文件夹。

场景坐标（毫米）：
    z      垂直于 plane 那几个点的最佳平面（最佳平面 = 到各点距离的平方和最小的平面）
    x      x_axis 的前一个点指向后一个点的方向，投到这个平面里
    y      z × x
    原点   origin 那个点
z 朝哪边为上有两种取法，两种都写（ORIENTATIONS）：branches_rise = 两条子支往上走，branches_descend = 两条子支往下走。
两者相差绕 x 轴转半圈（y、z 一起变号），所以长度、高度范围、坡度的大小都一样，只是正负号和“管腔顶在哪一侧”不同。

工作点（work_points）：每个工作点取两处。
    centreline_mm   在中心线上
    cluster_mm      团心处：假定团贴着管腔顶。从中心线上的点出发，在垂直于血管的截面里朝上走（方向 = 竖直方向去掉沿血管的分量），
                    碰到管壁的地方是管腔顶（lumen_top_mm）；团心在它下面半个团的直径处
另给三个方向（单位向量）：tangent = 血管在这里的切向，across = 水平面内垂直于切向的方向，vertical = 竖直方向。

管壁：从 read_vessel 给的三角形里截。整条中心线按 LINE_STEP_MM 加密，三角形的重心离哪个加密点最近，就算哪一小段中心线的；
只留属于选定这一段的管壁三角形。三个截断处（主路的上游端、两条子支的下游端）的边沿着三角形的边走，不是一刀切平的截面
（三角形的边长不超过 0.3 毫米）。

写出的文件：
    OUT_DIR/SCENE.json                       来源文件和它们的 SHA256、取的哪一段、两种取法各自的坐标变换（曲面坐标毫米 → 场景坐标毫米）、
                                             核对的数（check：stated = 方案里给的，computed = 这里重算的）、各个输出文件的 SHA256
    OUT_DIR/<取法>/centreline.csv            这一段的中心线：node、parent（文件里的编号）、part（main / branch_1 / branch_2）、
                                             x_mm、y_mm、z_mm、radius_mm、slope_deg（从上一个点到这个点的坡度，往上为正）
    OUT_DIR/<取法>/wall.npz                  管壁：corners_mm（三角形 × 3 个角 × 3）、normals（每个角上朝外的单位法向）
    OUT_DIR/<取法>/work_points.json          三个工作点
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..figures.vessel import LINE_STEP_MM, read_vessel

ORIENTATIONS = ("branches_rise", "branches_descend")
HALF_TURN_ABOUT_X = np.diag([1.0, -1.0, -1.0])     # branches_rise 的坐标 → branches_descend 的坐标
NEAR_MM = 5.0                                      # 数“这一段周围多远以内还有什么”时用的距离


def parent_rows(chains):
    """每个中心线点的上一个点（行号 → 行号），从 read_vessel 的 chains 里取。"""
    parent = {}
    for chain in chains:
        for before, here in zip(chain[:-1], chain[1:]):
            parent[int(here)] = int(before)
    return parent


def path(parent, first, last):
    """顺着血流从行 first 走到行 last 经过的一串行号（含两头）。"""
    rows = [last]
    while rows[-1] != first:
        rows.append(parent[rows[-1]])
    return rows[::-1]


def length_mm(points_mm):
    """一串点连成的折线的长度。"""
    return float(np.linalg.norm(np.diff(points_mm, axis=0), axis=1).sum())


def angle_deg(u, v):
    """两个方向的夹角（度）。"""
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))


def best_plane(points_mm):
    """最佳平面：返回单位法向，和各点到平面距离的均方根。"""
    centred = points_mm - points_mm.mean(axis=0)
    normal = np.linalg.svd(centred)[2][2]
    return normal, float(np.sqrt(np.mean((centred @ normal) ** 2)))


def plane_angle_deg(normal_1, normal_2):
    """两个平面的夹角（0–90 度）。"""
    return float(np.degrees(np.arccos(min(1.0, abs(normal_1 @ normal_2)))))


def circle_radius_mm(u, v, w):
    """过三个点的圆的半径。"""
    area = 0.5 * np.linalg.norm(np.cross(v - u, w - u))
    return float(np.linalg.norm(v - u) * np.linalg.norm(w - v) * np.linalg.norm(w - u) / (4 * area))


def segment(model, cfg):
    """选定的这一段：part 名 → 一串行号。main 从上游端到分叉点；每条子支从分叉点到它的末端（第一个行号是分叉点）。"""
    row_of = {int(number): row for row, number in enumerate(model["number"])}
    parent = parent_rows(model["chains"])
    parts = dict(main=path(parent, row_of[cfg["main"][0]], row_of[cfg["main"][1]]))
    for name, last in cfg["branches"].items():
        parts[name] = path(parent, parts["main"][-1], row_of[last])
    return parts, row_of, parent


def frame(line_mm, row_of, parent, parts, cfg):
    """branches_rise 取法的场景坐标：三根轴（三行 x、y、z，写在曲面坐标里）、原点，和 plane 那几个点离最佳平面的均方根。"""
    normal, rms = best_plane(line_mm[path(parent, row_of[cfg["plane"][0]], row_of[cfg["plane"][1]])])
    origin = line_mm[row_of[cfg["origin"]]]
    ends = [rows[-1] for name, rows in parts.items() if name != "main"]
    if np.mean((line_mm[ends] - origin) @ normal) < 0:               # 让两条子支的末端在上面
        normal = -normal
    x = line_mm[row_of[cfg["x_axis"][1]]] - line_mm[row_of[cfg["x_axis"][0]]]
    x = x - (x @ normal) * normal
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(normal, x), normal]), origin, rms


def segment_wall(model, parts, parent):
    """选定这一段的管壁：返回 model["corners"] 里哪些三角形属于它（布尔数组）。做法见本文件开头“管壁”。"""
    line_mm = model["line_mm"]
    where, link = [], []
    for here, before in parent.items():                                # 每一小段中心线：上一个点 → 这个点，记成这个点的行号
        count = int(np.ceil(np.linalg.norm(line_mm[here] - line_mm[before]) / LINE_STEP_MM)) + 1
        share = np.linspace(0.0, 1.0, count)[:, None]
        where.append(line_mm[before] * (1 - share) + line_mm[here] * share)
        link.append(np.full(count, here))
    where, link = np.concatenate(where), np.concatenate(link)
    kept = sorted({row for rows in parts.values() for row in rows[1:]})
    nearest = cKDTree(where).query(model["corners"].mean(axis=1))[1]
    return model["vessel"] & ~model["cap"] & np.isin(link[nearest], kept)


def first_hit_mm(start_mm, way, corners_mm):
    """从 start_mm 沿单位方向 way 走，最先碰到三角形时走过的距离（Möller–Trumbore 算法，全部三角形一起算）。"""
    edge_1, edge_2 = corners_mm[:, 1] - corners_mm[:, 0], corners_mm[:, 2] - corners_mm[:, 0]
    h = np.cross(way, edge_2)
    det = (edge_1 * h).sum(axis=1)
    facing = np.abs(det) > 1e-12                                       # 和 way 平行的三角形碰不到
    det = np.where(facing, det, 1.0)
    offset = start_mm - corners_mm[:, 0]
    u = (offset * h).sum(axis=1) / det
    q = np.cross(offset, edge_1)
    v = (q @ way) / det
    travelled = (edge_2 * q).sum(axis=1) / det
    hit = facing & (u >= 0) & (v >= 0) & (u + v <= 1) & (travelled > 0)
    return float(travelled[hit].min())


def work_points(line_mm, corners_mm, row_of, cfg):
    """三个工作点（line_mm、corners_mm 已在场景坐标里）。每个：中心线上的位置、管腔顶、团心处、三个方向、切向的坡度。"""
    vertical = np.array([0.0, 0.0, 1.0])
    cluster_radius_mm = 0.5e-3 * cfg["cluster_diameter_um"]
    points = {}
    for name, one in cfg["work_points"].items():
        centre = line_mm[[row_of[node] for node in one["nodes"]]].mean(axis=0)
        tangent = line_mm[row_of[one["tangent"][1]]] - line_mm[row_of[one["tangent"][0]]]
        tangent = tangent / np.linalg.norm(tangent)
        lift = vertical - (vertical @ tangent) * tangent              # 截面里朝上的方向
        lift = lift / np.linalg.norm(lift)
        to_top_mm = first_hit_mm(centre, lift, corners_mm)
        across = np.array([-tangent[1], tangent[0], 0.0]) / np.hypot(tangent[0], tangent[1])
        points[name] = dict(
            nodes=one["nodes"], centreline_mm=centre.tolist(), lumen_top_mm=(centre + to_top_mm * lift).tolist(),
            centre_to_lumen_top_mm=to_top_mm, cluster_mm=(centre + (to_top_mm - cluster_radius_mm) * lift).tolist(),
            tangent=tangent.tolist(), across=across.tolist(), vertical=vertical.tolist(),
            slope_deg=float(np.degrees(np.arcsin(tangent[2]))))
    return points


def slopes_deg(points_mm):
    """一串点每一小段的坡度（度，往上为正）。"""
    step = np.diff(points_mm, axis=0)
    return np.degrees(np.arcsin(step[:, 2] / np.linalg.norm(step, axis=1)))


def nearby(model, parts, parent):
    """这一段周围 NEAR_MM 以内，这一段以外还有哪些中心线点；它们是不是都只是这一段三个截断处往外接着走的同一根血管。

    返回：这些点的编号和各自到这一段最近的距离；all_continue = 它们是否全是“主路上游端再往上游”或“子支末端再往下游”的点；
    再远一点最近的是哪个点、多远。
    """
    line_mm, number = model["line_mm"], model["number"]
    inside = sorted({row for rows in parts.values() for row in rows})
    outside = [row for row in range(len(line_mm)) if row not in inside]
    distance = cKDTree(line_mm[inside]).query(line_mm[outside])[0]
    upstream = set(path(parent, min(row for row in range(len(line_mm)) if row not in parent), parts["main"][0]))
    ends = {rows[-1] for name, rows in parts.items() if name != "main"}

    def continues(row):
        """这个点是不是在某个截断处的外面、同一根血管上。"""
        if row in upstream:
            return True
        while row in parent:
            row = parent[row]
            if row in ends:
                return True
        return False

    near = [(int(number[row]), float(d)) for row, d in zip(outside, distance) if d < NEAR_MM]
    far = min(((float(d), int(number[row])) for row, d in zip(outside, distance) if d >= NEAR_MM))
    return dict(within_mm=NEAR_MM, nodes=[dict(node=node, distance_mm=d) for node, d in near],
                all_continue_the_three_cut_ends=all(continues(row) for row, d in zip(outside, distance) if d < NEAR_MM),
                nearest_beyond=dict(node=far[1], distance_mm=far[0]))


def measures(model, parts, parent, row_of, scene_mm, plane_rms_mm, cfg):
    """核对用的数（长度单位毫米，角度单位度）。scene_mm：整条中心线在 branches_rise 取法的场景坐标里。"""
    line_mm, main = model["line_mm"], parts["main"]
    branches = {name: rows for name, rows in parts.items() if name != "main"}
    fork = line_mm[main[-1]]
    straight = line_mm[path(parent, row_of[cfg["x_axis"][0]], row_of[cfg["x_axis"][1]])]
    chord = (straight[-1] - straight[0]) / np.linalg.norm(straight[-1] - straight[0])
    off_line = np.linalg.norm(np.cross(straight - straight[0], chord), axis=1).max()
    bends = {row: circle_radius_mm(*line_mm[[before, row, after]]) for before, row, after in zip(main[:-2], main[1:-1], main[2:])}
    tightest = min(bends, key=bends.get)
    everything = line_mm[sorted({row for rows in parts.values() for row in rows})]
    centred = everything - everything.mean(axis=0)
    along_axes = centred @ np.linalg.svd(centred)[2].T
    flat_normal = best_plane(line_mm[path(parent, row_of[cfg["plane"][0]], row_of[cfg["plane"][1]])])[0]
    first, second = ([rows[k] for rows in branches.values()] for k in (1, 2))    # 每条子支上离分叉最近的点、再往下一个点
    top = lambda way: way[:2]                                                    # 俯视：只留 x、y
    slopes = {name: slopes_deg(scene_mm[rows]) for name, rows in parts.items()}
    heights = scene_mm[sorted({row for rows in parts.values() for row in rows}), 2]
    return dict(
        main_mm=length_mm(line_mm[main]),
        **{f"{name}_mm": length_mm(line_mm[rows]) for name, rows in branches.items()},
        total_mm=sum(length_mm(line_mm[rows]) for rows in parts.values()),
        straight_mm=length_mm(straight), straight_off_line_mm=float(off_line),
        bend_radius_mm=bends[tightest], bend_node=int(model["number"][tightest]),
        bend_to_fork_mm=length_mm(line_mm[path(parent, tightest, main[-1])]),
        fork_angle_deg=angle_deg(line_mm[first[0]] - fork, line_mm[first[1]] - fork),
        fork_angle_to_second_points_deg=angle_deg(line_mm[second[0]] - fork, line_mm[second[1]] - fork),
        principal_box_mm=(along_axes.max(axis=0) - along_axes.min(axis=0)).tolist(),
        lumen_diameter_mm=float(2 * model["radius_mm"][sorted({row for rows in parts.values() for row in rows})].mean()),
        plane_rms_mm=plane_rms_mm,
        fork_plane_angle_deg=dict(
            fork_and_first_points=plane_angle_deg(flat_normal, best_plane(line_mm[[main[-1]] + first])[0]),
            fork_and_first_two_points=plane_angle_deg(flat_normal, best_plane(line_mm[[main[-1]] + first + second])[0]),
            fork_and_whole_branches=plane_angle_deg(flat_normal, best_plane(line_mm[sorted({row for rows in branches.values() for row in rows})])[0])),
        nearby=nearby(model, parts, parent),
        height_range_mm=float(heights.max() - heights.min()),
        height_low_high_mm_branches_rise=[float(heights.min()), float(heights.max())],
        slopes_deg_branches_rise={name: values.tolist() for name, values in slopes.items()},
        steepest_deg={name: float(np.abs(values).max()) for name, values in slopes.items()},
        top_view_branch_angle_deg=dict(
            first_points=angle_deg(top(scene_mm[first[0]] - scene_mm[main[-1]]), top(scene_mm[first[1]] - scene_mm[main[-1]])),
            second_points=angle_deg(top(scene_mm[second[0]] - scene_mm[main[-1]]), top(scene_mm[second[1]] - scene_mm[main[-1]])),
            branch_ends=angle_deg(top(scene_mm[branches["branch_1"][-1]] - scene_mm[main[-1]]), top(scene_mm[branches["branch_2"][-1]] - scene_mm[main[-1]]))),
    )


def sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def main(config_json, vessel_dir, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    out_dir = Path(out_dir)
    model = read_vessel(vessel_dir)
    parts, row_of, parent = segment(model, cfg)
    axes, origin, plane_rms_mm = frame(model["line_mm"], row_of, parent, parts, cfg)
    wall = segment_wall(model, parts, parent)
    part_of = {row: name for name, rows in parts.items() for row in (rows if name == "main" else rows[1:])}   # 分叉点算在主路里

    record = dict(
        description="“血管环境”第一版场景：BraVa BG001 右大脑中动脉模型里的一段（1:1），放在场景坐标里。单位毫米。",
        made_by="python -m worldmodel.vessel.scene", config=cfg,
        source={str(Path(vessel_dir).resolve() / "inputs" / "geometry" / name): digest for name, digest in model["files"].items()},
        source_use="中心线的点先乘 print_transform.json 的 transform_4x4、再减 geometry.json 的 origin_source_mm，就是曲面文件（source_surface.npz）的坐标；"
                   "下面的 surface_mm_to_scene_mm 再把曲面坐标（毫米）换成场景坐标。",
        nodes={name: [int(model["number"][row]) for row in rows] for name, rows in parts.items()},
        wall_triangles=int(wall.sum()), orientations={})
    for name in ORIENTATIONS:
        turn = axes if name == "branches_rise" else HALF_TURN_ABOUT_X @ axes
        scene_mm = (model["line_mm"] - origin) @ turn.T
        corners_mm = ((model["corners"][wall] - origin) @ turn.T).astype(np.float32)
        normals = (model["normals"][wall] @ turn.T).astype(np.float32)
        folder = out_dir / name
        folder.mkdir(parents=True)
        lines = ["node,parent,part,x_mm,y_mm,z_mm,radius_mm,slope_deg"]
        for row in sorted(part_of):
            step = scene_mm[row] - scene_mm[parent[row]]
            slope = "" if row == parts["main"][0] else f"{np.degrees(np.arcsin(step[2] / np.linalg.norm(step))):.3f}"   # 头一个点的上一个点不在这一段里
            lines.append(",".join([str(model["number"][row]), str(model["number"][parent[row]]), part_of[row],
                                   *(f"{value:.6f}" for value in scene_mm[row]), f"{model['radius_mm'][row]:.6f}", slope]))
        (folder / "centreline.csv").write_text("\n".join(lines) + "\n")
        np.savez_compressed(folder / "wall.npz", corners_mm=corners_mm, normals=normals / np.linalg.norm(normals, axis=2, keepdims=True))
        points = work_points(scene_mm, corners_mm.astype(float), row_of, cfg)
        (folder / "work_points.json").write_text(json.dumps(dict(
            description=f"三个工作点（场景坐标，毫米；取法 {name}）。来源和校验码见上一层的 SCENE.json。",
            cluster_diameter_um=cfg["cluster_diameter_um"], work_points=points), indent=1, ensure_ascii=False) + "\n")
        heights = scene_mm[sorted(part_of), 2]
        to_scene = np.eye(4)
        to_scene[:3, :3], to_scene[:3, 3] = turn, -turn @ origin
        record["orientations"][name] = dict(
            surface_mm_to_scene_mm=to_scene.tolist(), height_low_high_mm=[float(heights.min()), float(heights.max())],
            steepest_slope_deg={part: float(slopes_deg(scene_mm[rows])[np.abs(slopes_deg(scene_mm[rows])).argmax()]) for part, rows in parts.items()},
            work_points={point: dict(centreline_mm=one["centreline_mm"], cluster_mm=one["cluster_mm"], slope_deg=one["slope_deg"]) for point, one in points.items()},
            files={file: sha256(folder / file) for file in ("centreline.csv", "wall.npz", "work_points.json")})
        if name == "branches_rise":
            record["check"] = dict(stated=cfg["stated"], computed=measures(model, parts, parent, row_of, scene_mm, plane_rms_mm, cfg))
    (out_dir / "SCENE.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(record["check"]["computed"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
