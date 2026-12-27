"""血管模型的三维图和转圈动画（“血管环境”这一阶段读题用）。图上的字是英文（泡泡团写 cluster）。

血管的数据在另一个工程 new_human_vessel_flow 里。本模块只读它的五个文件，不往那边写任何东西：
    inputs/geometry/source_surface.npz      管腔的曲面（三角形，单位米；1 号面 = 管壁，2–5 号面 = 四个口的端面；法向朝外）
    inputs/geometry/geometry.json           四个口的名字、端面中心，曲面坐标的原点（origin_source_mm）
    inputs/geometry/fitted_centerline.swc   拟合过的中心线（毫米，解剖坐标；每行：编号 类型 x y z 半径 上一个点的编号）
    inputs/geometry/print_transform.json    解剖坐标到打印坐标的刚体变换（transform_4x4）
    inputs/geometry/boundary_design.json    每个口接在中心线的哪个点上（swc_node）
中心线的点先乘 transform_4x4、再减 origin_source_mm，就落进曲面的坐标（核对过：89 个点到曲面的最近距离 ÷ 自己的半径，中位数 1.00）。
曲面的坐标就是 0 号打印姿态的方向，z 朝上。

用法（在本工程根目录，用仿真器的环境：numpy、scipy、matplotlib、imageio_ffmpeg）：
    python -m worldmodel.figures.vessel whole  OUT_DIR VESSEL_DIR
    python -m worldmodel.figures.vessel detail OUT_DIR VESSEL_DIR
    python -m worldmodel.figures.vessel turn   OUT_DIR VESSEL_DIR
VESSEL_DIR：new_human_vessel_flow 工程的根目录。

whole  OUT_DIR/fig_vessel_whole（PNG + PDF；183 毫米宽，四格）：整个模型 = 血管那一段 + 四个口上人工接的管子
    a  斜着看的立体图；标出进口、三个出口、两个分叉
    b  从上往下看（横 = x，纵 = y）
    c  从侧面看（横 = y，纵 = z）
    d  从正面看（横 = x，纵 = z）
    c、d 是同一个比例，每一格有自己的比例尺。另写 OUT_DIR/VESSEL_FIGURES.json（读了哪几个文件和它们的 SHA256、各段中心线的长度、
    两个分叉的夹角、最弯的地方）
detail OUT_DIR/fig_vessel_detail（PNG + PDF；183 毫米宽，四格）：只看血管那一段
    a  血管那一段的立体图；每段旁边写沿中心线的长度，标出 b、c、d 三格各在哪里
    b  第一个分叉，正对着两根分支所在的平面看
    c  第二个分叉，同样的看法
    d  最弯的一处，正对着弯所在的平面看；画上相机一幅画面的大小（configs/generator.json 的 camera）和一个 CLUSTER_UM 微米的团，
       都是真实比例
turn   OUT_DIR/vessel_turn_whole.mp4（整个模型）和 OUT_DIR/vessel_turn_segment.mp4（血管那一段）：各绕穿过自己正中的 z 轴转一圈
       （1920 × 1080，TURN_SECONDS 秒，每秒 FRAMES_PER_SECOND 拍）。字跟着标的点走，写在点的上方；两行字要叠上时，后一行往上让

画法：所有的图都是正交投影（没有近大远小，所以比例尺在画面里处处一样）。曲面先撒成一层密点，点上带着光滑的法向；每个像素留下离
看的人最近的那个点，按法向打光。后面的管子被前面的管子压着的地方留一圈白边，远处的颜色淡一点，帮眼睛分前后。
“血管那一段”和“人工接的管子”是按中心线分的：离中心线不超过 NEAR_LINE 倍半径、又没有越过中心线末端的点算血管；
两者的分界画在过中心线末端、垂直于中心线的截面上。
"""

import hashlib
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle, Patch, Rectangle
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from . import style

HERE = Path(__file__).resolve().parents[2]
WALL = 1                                  # 曲面文件里管壁的面号
VESSEL_COLOUR = (0.80, 0.33, 0.24)        # 血管那一段
TUBE_COLOUR = (0.70, 0.70, 0.70)          # 四个口上人工接的管子（等截面，带弯）
CAP_COLOUR = (0.30, 0.30, 0.30)           # 四个口的端面
PORT_NAMES = dict(I1="Inlet", O1="Outlet 1", O2="Outlet 2", O3="Outlet 3")
NEAR_LINE = 1.8                           # 离中心线不超过这么多倍半径的点才可能是血管（分叉处管壁会鼓出去一些）
LINE_STEP_MM = 0.05                       # 分血管和接的管子时，中心线加密到这个间距
END_REACH_MM = 1.5                        # 最近的中心线点离末端不到这么远的曲面点，按末端的截面分里外
LONGEST_EDGE_MM = 0.3                     # 三角形的边长超过它就对半切（接的管子上有 25 毫米长的细长三角形）
POINTS_PER_PIXEL = 1.4                    # 撒点的间距 = 一个小像素 ÷ 它；小于 1 会漏出小洞
OVER = 2                                  # 每个像素先画成 OVER × OVER 个小像素再取平均，边缘才不带锯齿
LIGHT = np.array([-0.35, 0.55, 0.76]) / np.linalg.norm([-0.35, 0.55, 0.76])   # 灯的方向（画面的右、上、朝着看的人）
AMBIENT, DIFFUSE, SHINE, SHINE_POWER = 0.38, 0.62, 0.22, 40.0
FADE = 0.45                               # 最远处的颜色往白里淡这么多
GAP_MM = 1.3                              # 两根管子前后至少差这么多，后面那根才留白边（比管腔的直径略大）
GAP_SLOPE = 5.0                           # 前后差还要超过白边宽度的这么多倍：斜着朝向看的人的一根管子，自己不给自己留白边
CLUSTER_UM = 130.0                        # 闭环考试用的大团的等效直径（129–138 微米）
FRAMES_PER_SECOND = 30
TURN_SECONDS = 12
TURN_ELEVATION_DEG = 28.0
OBLIQUE = (30.0, 32.0)                    # 两张图里斜着看的方向：方位角、仰角（度）


def read_vessel(vessel_dir):
    """读曲面、四个口和中心线，都换成毫米、曲面的坐标。

    返回一个字典：corners、normals、side（摊开的三角形：三个角的位置、三个角的法向、三个角在血管还是接的管子上，见 vessel_side），
    cap、vessel（每个三角形是不是端面、是不是血管那一段），line_mm、radius_mm、number（中心线的点、半径、文件里的编号），
    chains（中心线的每一段，一串行号），forks（分叉点的行号，从进口往下游排），ports（口的名字 → 端面中心和它接在中心线上的行号），
    files（读了哪几个文件和它们的 SHA256），points、triangles（曲面文件里的点数和三角形数）。
    """
    folder = Path(vessel_dir) / "inputs" / "geometry"
    names = ("source_surface.npz", "geometry.json", "fitted_centerline.swc", "print_transform.json", "boundary_design.json")
    files = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}
    surface = np.load(folder / "source_surface.npz")
    geometry = json.loads((folder / "geometry.json").read_text())
    turn = np.array(json.loads((folder / "print_transform.json").read_text())["transform_4x4"])
    joined = json.loads((folder / "boundary_design.json").read_text())["ports"]

    rows = np.array([line.split()[:7] for line in (folder / "fitted_centerline.swc").read_text().splitlines()
                     if line.strip() and not line.startswith("#")], dtype=float)
    row_of = {int(number): k for k, number in enumerate(rows[:, 0])}
    parent = np.array([row_of.get(int(number), -1) for number in rows[:, 6]])
    line_mm = rows[:, 2:5] @ turn[:3, :3].T + turn[:3, 3] - np.array(geometry["origin_source_mm"])
    radius_mm = rows[:, 5]
    chains = chains_of(parent)
    children = np.bincount(parent[parent >= 0], minlength=len(parent))

    points_mm = surface["points_m"] * 1e3
    corners, normals, cap = split_long(*soup(points_mm, surface["triangles"], surface["facet_tags"]), LONGEST_EDGE_MM)
    side = vessel_side(corners.reshape(-1, 3), line_mm, radius_mm, chains, np.flatnonzero((parent < 0) | (children == 0))).reshape(-1, 3)
    side[cap] = -1.0
    ports = {name: dict(cap_mm=np.array(geometry["ports"][name]["center_m"]) * 1e3, row=row_of[joined[name]["swc_node"]]) for name in PORT_NAMES}
    return dict(corners=corners, normals=normals, side=side.astype(np.float32), cap=cap, vessel=side.mean(axis=1) > 0, line_mm=line_mm, radius_mm=radius_mm,
                number=rows[:, 0].astype(int), chains=chains, forks=[int(row) for row in np.flatnonzero(children > 1)], ports=ports, files=files,
                points=len(points_mm), triangles=len(surface["triangles"]))


def chains_of(parent):
    """把中心线拆成一段一段：从根或分叉点出发，走到下一个分叉点或末端。每段是一串行号（含两头）；先列从根出发的，再按分叉点的行号列。"""
    children = [np.flatnonzero(parent == k) for k in range(len(parent))]
    chains = []
    for start in range(len(parent)):
        if parent[start] >= 0 and len(children[start]) < 2:
            continue
        for child in children[start]:
            chain = [start, int(child)]
            while len(children[chain[-1]]) == 1:
                chain.append(int(children[chain[-1]][0]))
            chains.append(np.array(chain))
    return chains


def vessel_side(points_mm, line_mm, radius_mm, chains, ends):
    """每个点在血管那一段还是在人工接的管子上：返回 −1 到 1 的数，正 = 血管，负 = 接的管子。

    中心线先按 LINE_STEP_MM 加密。离最近的中心线点不超过 NEAR_LINE 倍那里的半径的点先记 +1，其余记 −1。
    最近的中心线点离某个末端（ends 里的行号）不到 END_REACH_MM 的点，再看它在末端截面的哪一侧（截面 = 过末端、垂直于中心线最后
    一小段的平面）：往里为正、往外为负，数值 = 到截面的距离 ÷ LONGEST_EDGE_MM，截到 ±1，和前面记的数取小的那个。
    这样在截面附近它随位置线性地变；撒点时在三角形里线性地混，零点正好落在截面上，分界是一条整齐的线，不跟着三角形的边走。
    """
    where, radius, mark, end_of = [], [], [], []
    for chain in chains:
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line_mm[chain], axis=0), axis=1))])
        at = np.linspace(0.0, along[-1], int(np.ceil(along[-1] / LINE_STEP_MM)) + 1)
        where.append(np.stack([np.interp(at, along, line_mm[chain, axis]) for axis in range(3)], axis=1))
        radius.append(np.interp(at, along, radius_mm[chain]))
        near = np.full(len(at), -1)
        for tip, inner, from_tip in ((0, 1, at), (-1, -2, along[-1] - at)):            # 这一段的两头：是末端的话，记下末端和往外的方向
            if chain[tip] in ends:
                near[from_tip < END_REACH_MM] = len(end_of)
                outward = line_mm[chain[tip]] - line_mm[chain[inner]]
                end_of.append((line_mm[chain[tip]], outward / np.linalg.norm(outward)))
        mark.append(near)
    where, radius, mark = np.concatenate(where), np.concatenate(radius), np.concatenate(mark)
    distance, nearest = cKDTree(where).query(points_mm)
    side = np.where(distance < NEAR_LINE * radius[nearest], 1.0, -1.0)
    for number, (end, outward) in enumerate(end_of):
        rows = np.flatnonzero(mark[nearest] == number)
        side[rows] = np.minimum(side[rows], np.clip(-(points_mm[rows] - end) @ outward / LONGEST_EDGE_MM, -1, 1))
    return side


def soup(points_mm, triangles, tags):
    """把曲面摊成一个个独立的三角形：三个角的位置、三个角的法向、是不是端面。

    管壁的法向在顶点上按面积取平均（只用管壁的三角形），画出来是光滑的；端面是平的，三个角都用它自己的法向。
    """
    corners = points_mm[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])      # 长度 = 面积的两倍，方向朝外
    wall = tags == WALL
    at_point = np.zeros_like(points_mm)
    for corner in range(3):
        np.add.at(at_point, triangles[wall, corner], face[wall])
    at_point /= np.maximum(np.linalg.norm(at_point, axis=1, keepdims=True), 1e-30)     # 只属于端面的点没有管壁法向，下面不用它
    normals = at_point[triangles]
    normals[~wall] = (face[~wall] / np.linalg.norm(face[~wall], axis=1, keepdims=True))[:, None, :]
    return corners.astype(np.float32), normals.astype(np.float32), ~wall


def split_long(corners, normals, cap, limit_mm):
    """把最长边超过 limit_mm 的三角形从最长边的中点对半切开，一直切到没有为止。中点的法向取两头的平均。"""
    while True:
        edges = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)         # 第 k 条边 = 第 k 个角到下一个角
        long = edges.max(axis=1) > limit_mm
        if not long.any():
            return corners, normals, cap
        rows = np.flatnonzero(long)
        a = edges[rows].argmax(axis=1)
        b, c = (a + 1) % 3, (a + 2) % 3
        halves = []
        for values in (corners, normals):
            middle = 0.5 * (values[rows, a] + values[rows, b])
            first = np.stack([values[rows, a], middle, values[rows, c]], axis=1)      # 两半都保持原来的绕向（法向不翻面）
            second = np.stack([middle, values[rows, b], values[rows, c]], axis=1)
            halves.append(np.concatenate([values[~long], first, second]))
        corners, normals = halves
        normals = normals / np.linalg.norm(normals, axis=2, keepdims=True)
        cap = np.concatenate([cap[~long], cap[rows], cap[rows]])


def scatter(model, spacing_mm, rows=None, most=1_500_000):
    """把 read_vessel 给的三角形撒成点，一批一批地给出（位置、法向、颜色），每批不超过 most 个点。rows：只撒这些三角形（布尔数组）。

    每个三角形把边分成 m 份（m = 最长边 ÷ spacing_mm，往上取整），取重心网格上的全部点，所以相邻两点的间距不超过 spacing_mm；
    点上的法向是三个角的法向按同样的比例混出来的（没有归一，画的时候再归一）。
    颜色：端面一种；管壁上把三个角的 side 也按同样的比例混，正的涂血管的颜色，负的涂接的管子的颜色。
    """
    pick = np.arange(len(model["corners"])) if rows is None else np.flatnonzero(rows)
    corners, normals, side, cap = (model[key][pick] for key in ("corners", "normals", "side", "cap"))
    edges = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2).max(axis=1)
    parts = np.maximum(1, np.ceil(edges / spacing_mm).astype(int))
    for m in np.unique(parts):
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        inside = i + j <= m
        weights = (np.stack([i[inside], j[inside], m - i[inside] - j[inside]], axis=1) / m).astype(np.float32)
        same = np.flatnonzero(parts == m)
        per_batch = max(1, most // len(weights))
        for start in range(0, len(same), per_batch):
            some = same[start:start + per_batch]
            colour = np.where(((side[some] @ weights.T).reshape(-1) > 0)[:, None], np.float32(VESSEL_COLOUR), np.float32(TUBE_COLOUR))
            colour[np.repeat(cap[some], len(weights))] = CAP_COLOUR
            yield (np.einsum("pc,tcd->tpd", weights, corners[some]).reshape(-1, 3), np.einsum("pc,tcd->tpd", weights, normals[some]).reshape(-1, 3), colour)


def look(azimuth_deg, elevation_deg):
    """z 朝上的相机：从方位角 azimuth_deg（绕 z，从 x 轴起）、仰角 elevation_deg 的方向看过来。返回三行：画面的右、上、朝着看的人。"""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.stack([right, np.cross(toward, right), toward])


def facing(right, toward):
    """正对着 toward 看、画面的右边尽量沿 right 的相机。返回三行：画面的右、上、朝着看的人。"""
    toward = toward / np.linalg.norm(toward)
    right = right - (right @ toward) * toward
    right = right / np.linalg.norm(right)
    return np.stack([right, np.cross(toward, right), toward])


def draw(batches, view, centre_mm, width_mm, wide_px, high_px, halo_mm, depth_mm=None):
    """正交投影画一张图，返回 (high_px, wide_px, 3) 的颜色，背景是白的。

    batches：scatter 给的一批批点。view：三行是画面的右、上、朝着看的人。画面中心对着 centre_mm，宽 width_mm（高按像素数的比例）。
    halo_mm：白边的宽度。depth_mm：（最远、最近）两个深度，远处照它淡；不给就用这张图里看得见的最远和最近。
    """
    scale = wide_px * OVER / width_mm                                                    # 每毫米多少个小像素
    wide, high = wide_px * OVER, high_px * OVER
    height_mm = high / scale
    view = view.astype(np.float32)
    depth = np.full(wide * high, -np.inf, dtype=np.float32)
    image = np.ones((wide * high, 3), dtype=np.float32)
    half = (LIGHT + [0.0, 0.0, 1.0]) / np.linalg.norm(LIGHT + [0.0, 0.0, 1.0])
    for where, normal, colour in batches:
        local = (where - centre_mm.astype(np.float32)) @ view.T                         # 右、上、深（越大越靠近看的人）
        column = np.floor((local[:, 0] + 0.5 * width_mm) * scale).astype(np.int64)
        row = np.floor((0.5 * height_mm - local[:, 1]) * scale).astype(np.int64)
        keep = np.flatnonzero((normal @ view[2] > 0) & (column >= 0) & (column < wide) & (row >= 0) & (row < high))   # 背对着看的人的那一面不画
        order = keep[np.argsort(local[keep, 2])]                                       # 远的先写、近的后写：同一个像素留下最近的
        pixel = row[order] * wide + column[order]
        nearest = np.full(wide * high, -1, dtype=np.int64)
        nearest[pixel] = order
        filled = np.flatnonzero(nearest >= 0)
        closer = filled[local[nearest[filled], 2] > depth[filled]]
        winner = nearest[closer]
        towards = normal[winner] @ view.T
        towards /= np.linalg.norm(towards, axis=1, keepdims=True)
        lit = AMBIENT + DIFFUSE * np.clip(towards @ LIGHT.astype(np.float32), 0, None)
        shine = SHINE * np.clip(towards @ half.astype(np.float32), 0, None) ** SHINE_POWER
        image[closer] = np.clip(colour[winner] * lit[:, None] + shine[:, None], 0, 1)
        depth[closer] = local[winner, 2]
    depth, image = depth.reshape(high, wide), image.reshape(high, wide, 3)
    seen = np.isfinite(depth)
    if seen.any():
        far, near = depth_mm if depth_mm is not None else (depth[seen].min(), depth[seen].max())
        fade = FADE * np.clip((near - depth[seen]) / max(near - far, 1e-6), 0, 1)
        image[seen] = image[seen] * (1 - fade[:, None]) + fade[:, None]
        reach = max(1, int(round(halo_mm * scale)))
        in_front = maximum_filter(depth, size=2 * reach + 1, mode="nearest")           # 周围 reach 个小像素里离看的人最近的深度
        image[seen & (in_front - np.where(seen, depth, 0) > max(GAP_MM, GAP_SLOPE * halo_mm))] = 1.0
    return image.reshape(high_px, OVER, wide_px, OVER, 3).mean(axis=(1, 3))


def panel(fig, box_in, model, view, centre_mm, width_mm, halo_mm, dpi=600):
    """在 fig 的 box_in（左、下、宽、高，英寸）处放一张正交投影图，返回坐标轴。轴上的坐标就是画面里的毫米（右、上），原点对着 centre_mm。"""
    width_in, height_in = fig.get_size_inches()
    wide_px, high_px = int(round(box_in[2] * dpi)), int(round(box_in[3] * dpi))
    height_mm = width_mm * high_px / wide_px
    middle = (model["corners"].mean(axis=1) - centre_mm) @ view[:2].T
    inside = (np.abs(middle[:, 0]) < 0.5 * width_mm + LONGEST_EDGE_MM) & (np.abs(middle[:, 1]) < 0.5 * height_mm + LONGEST_EDGE_MM)
    spacing_mm = width_mm / (wide_px * OVER * POINTS_PER_PIXEL)
    picture = draw(scatter(model, spacing_mm, rows=inside), view, centre_mm, width_mm, wide_px, high_px, halo_mm)
    ax = fig.add_axes([box_in[0] / width_in, box_in[1] / height_in, box_in[2] / width_in, box_in[3] / height_in])
    ax.imshow(picture, extent=(-0.5 * width_mm, 0.5 * width_mm, -0.5 * height_mm, 0.5 * height_mm), interpolation="none")
    ax.axis("off")
    return ax


def centred(view, points_mm, shift=(0.0, 0.0)):
    """画面中心该对着哪里：让 points_mm 在画面里左右、上下都居中，再把中心按 shift（右、上，毫米）挪一下。"""
    shown = points_mm @ view[:2].T
    return (0.5 * (shown.min(axis=0) + shown.max(axis=0)) + shift) @ view[:2]


def flat(view, centre_mm, where_mm):
    """把空间里的点换成画面里的毫米（右、上）。"""
    return (np.asarray(where_mm) - centre_mm) @ view[:2].T


def note(ax, text, at, shift, align=("center", "center")):
    """在 at 旁边 shift 处写一行字，用细线连到 at。字外面描一圈白边，压在管子上也看得清。"""
    at, shift = np.asarray(at, dtype=float), np.asarray(shift, dtype=float)
    words = ax.annotate(text, xy=at, xytext=at + shift, fontsize=7, ha=align[0], va=align[1],
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="black", shrinkA=1.5, shrinkB=0.5))
    words.set_path_effects([patheffects.withStroke(linewidth=1.6, foreground="white")])
    return words


def scale_bar(ax, left_bottom, length_mm, text):
    """一根比例尺：从 left_bottom 往右 length_mm，字写在上面。"""
    x, y = left_bottom
    ax.plot([x, x + length_mm], [y, y], color="black", lw=1.0, solid_capstyle="butt")
    ax.annotate(text, xy=(x + 0.5 * length_mm, y), xytext=(0, 1.5), textcoords="offset points", fontsize=7, ha="center", va="bottom")


def triad(ax, view, at, length):
    """在 at 处画 x、y、z 三根小箭头。几乎正对着或背对着看的人的那根缩成了一个点，不画。"""
    for axis, name in enumerate("xyz"):
        tip = view[:2, axis] * length
        if np.hypot(*tip) < 0.3 * length:
            continue
        ax.annotate("", xy=np.asarray(at) + tip, xytext=at, arrowprops=dict(arrowstyle="-|>", lw=0.5, color="black", shrinkA=0, shrinkB=0, mutation_scale=4))
        ax.text(*(np.asarray(at) + tip * (1 + 0.42 * length / np.hypot(*tip))), name, fontsize=7, fontstyle="italic", ha="center", va="center")


def head(ax, mark, title):
    """子图左上角的粗体字母和它后面的标题。"""
    ax.text(0.0, 1.015, mark, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
    ax.annotate(title, xy=(0.0, 1.015), xycoords="axes fraction", xytext=(9, 0), textcoords="offset points", fontsize=7, ha="left", va="bottom")


def lengths_mm(model):
    """每段中心线的长度（沿着点一段一段加起来）。"""
    return [float(np.linalg.norm(np.diff(model["line_mm"][chain], axis=0), axis=1).sum()) for chain in model["chains"]]


def tightest_bend(model):
    """整条中心线上最弯的一处：相邻三个点定一个圆，圆最小的地方。返回（中间那个点的行号、圆的半径、前后两个点的行号）。"""
    best = None
    for chain in model["chains"]:
        for before, here, after in zip(chain[:-2], chain[1:-1], chain[2:]):
            u, v, w = model["line_mm"][[before, here, after]]
            area = 0.5 * np.linalg.norm(np.cross(v - u, w - u))
            radius = np.linalg.norm(v - u) * np.linalg.norm(w - v) * np.linalg.norm(w - u) / (4 * area)
            if best is None or radius < best[1]:
                best = (int(here), float(radius), (int(before), int(after)))
    return best


def branch_angle_deg(model, fork):
    """一个分叉的两根分支之间的夹角：从分叉点到各自下一个中心线点的方向。"""
    ways = [model["line_mm"][chain[1]] - model["line_mm"][fork] for chain in model["chains"] if chain[0] == fork]
    cosine = ways[0] @ ways[1] / (np.linalg.norm(ways[0]) * np.linalg.norm(ways[1]))
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def whole(out_dir, vessel_dir):
    """整个模型的四格图，另写 VESSEL_FIGURES.json。"""
    style.use_arial()
    model = read_vessel(vessel_dir)
    low, high = model["corners"].reshape(-1, 3).min(axis=0), model["corners"].reshape(-1, 3).max(axis=0)
    centre, size = 0.5 * (low + high), high - low
    mm = 1 / 25.4
    pad = 9.0                                                        # b、c、d 里模型四周留的空（模型上的毫米）
    top_view = 0.55                                                  # b 的比例：纸上 0.55 毫米 = 模型上 1 毫米
    lower = (183 - 2 - 2 - 4) / (size[0] + size[1] + 2 * pad)        # c、d 的比例：两格并排正好占满一行
    row = (size[2] + pad) * lower                                    # c、d 的高（纸上的毫米）
    tall = 5 + 66 + 6 + row + 2
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, tall * mm))
    spots = {PORT_NAMES[name]: port["cap_mm"] for name, port in model["ports"].items()}
    spots.update({f"Fork {k + 1}": model["line_mm"][fork] for k, fork in enumerate(model["forks"])})

    def labels(ax, view, middle, places):
        for name, shift, align in places:
            note(ax, name, flat(view, middle, spots[name]), shift, align)

    # a：斜着看
    view = look(*OBLIQUE)
    wide_b = (size[0] + pad) * top_view
    middle = centred(view, model["corners"].reshape(-1, 3))
    ax = panel(fig, [2 * mm, (tall - 5 - 66) * mm, (183 - 2 - 2 - 5 - wide_b) * mm, 66 * mm], model, view, middle, 128.0, 0.45)
    head(ax, "a", "Whole model, oblique view")
    labels(ax, view, middle, (("Inlet", (4, 8), ("left", "bottom")), ("Outlet 1", (5, 0), ("left", "center")), ("Outlet 2", (3, 6), ("center", "bottom")),
                              ("Outlet 3", (-2, 6.5), ("center", "bottom")), ("Fork 1", (-6, -9), ("center", "top")), ("Fork 2", (-9, 8), ("center", "bottom"))))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    triad(ax, view, (x0 + 9, y0 + 4), 6.0)
    scale_bar(ax, (x0 + 24, y0 + 4), 20.0, "20 mm")
    ax.legend(handles=[Patch(color=VESSEL_COLOUR, label=f"Vessel segment ({sum(lengths_mm(model)):.0f} mm of centreline)"),
                       Patch(color=TUBE_COLOUR, label="Engineered port tubes")],
              loc="upper left", bbox_to_anchor=(0.0, 0.985), fontsize=7, handlelength=1.2, handleheight=0.8, borderaxespad=0.0, labelspacing=0.3)

    # b：从上往下看
    view = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    ax = panel(fig, [(183 - 2 - wide_b) * mm, (tall - 5 - (size[1] + pad) * top_view) * mm, wide_b * mm, (size[1] + pad) * top_view * mm], model, view, centre, size[0] + pad, 0.45)
    head(ax, "b", "Top view")
    labels(ax, view, centre, (("Inlet", (-6, 3), ("right", "center")), ("Outlet 1", (-9, -6), ("right", "center")), ("Outlet 2", (6, -9), ("left", "top")),
                              ("Outlet 3", (-9, -6), ("right", "center")), ("Fork 1", (-13, -9), ("right", "center")), ("Fork 2", (9, 7), ("left", "center"))))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    triad(ax, view, (x0 + 5, y0 + 4), 7.0)
    scale_bar(ax, (x0 + 22, y0 + 4), 20.0, "20 mm")

    # c、d：从侧面、从正面看，同一个比例
    left = 2.0
    for mark, title, view, across, inlet in (("c", "Side view", np.array([[0, 1.0, 0], [0, 0, 1], [1, 0, 0]]), 1, ((3, 6), ("left", "bottom"))),
                                             ("d", "Front view", np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), 0, ((-5, 2), ("right", "center")))):
        ax = panel(fig, [left * mm, 2 * mm, (size[across] + pad) * lower * mm, row * mm], model, view, centre, size[across] + pad, 0.15)
        left += (size[across] + pad) * lower + 4
        head(ax, mark, title)
        labels(ax, view, centre, (("Inlet", *inlet),))
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        triad(ax, view, (x0 + 3, y1 - 10), 5.0)
        scale_bar(ax, (x0 + 14, y1 - 10), 10.0, "10 mm")
    style.save(fig, out_dir, "fig_vessel_whole")
    plt.close(fig)

    here, radius, (before, after) = tightest_bend(model)
    record = dict(vessel_dir=str(vessel_dir), files_sha256=model["files"], surface=dict(points=model["points"], triangles=model["triangles"]),
                  frame="surface frame of new_human_vessel_flow (print pose 0, z up), mm", bounding_box_mm=[float(v) for v in size],
                  centreline_segments=[dict(from_node=int(model["number"][chain[0]]), to_node=int(model["number"][chain[-1]]), length_mm=length)
                                       for chain, length in zip(model["chains"], lengths_mm(model))],
                  forks=[dict(node=int(model["number"][fork]), branch_angle_deg=branch_angle_deg(model, fork)) for fork in model["forks"]],
                  tightest_bend=dict(node=int(model["number"][here]), radius_mm=radius, from_three_nodes=[int(model["number"][one]) for one in (before, here, after)]),
                  colours=dict(vessel=VESSEL_COLOUR, port_tube=TUBE_COLOUR, port_face=CAP_COLOUR), near_line=NEAR_LINE)
    Path(out_dir, "VESSEL_FIGURES.json").write_text(json.dumps(record, indent=1) + "\n")
    print("saved", Path(out_dir, "VESSEL_FIGURES.json"))


def detail(out_dir, vessel_dir):
    """血管那一段的四格图：立体图、两个分叉、最弯的一处（带相机画面和团的真实大小）。"""
    style.use_arial()
    model = read_vessel(vessel_dir)
    camera = json.loads((HERE / "configs" / "generator.json").read_text())["camera"]
    view_mm = [camera["shape_px"][1] * camera["um_per_px"] / 1e3, camera["shape_px"][0] * camera["um_per_px"] / 1e3]     # 相机画面的长、宽
    lines = model["line_mm"]
    mm = 1 / 25.4
    tall = 5 + 78 + 6 + 42 + 2
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, tall * mm))
    here, radius, (before, after) = tightest_bend(model)
    halves = []                                                      # 每段中心线正中间的位置
    for chain in model["chains"]:
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(lines[chain], axis=0), axis=1))])
        halves.append(np.array([np.interp(0.5 * along[-1], along, lines[chain, axis]) for axis in range(3)]))
    trunk, to_first, between, to_second, to_third = range(5)        # chains 的次序：主干、去 1 号出口、两个分叉之间、去 2 号出口、去 3 号出口
    ends = {name: lines[port["row"]] for name, port in model["ports"].items()}
    length = lengths_mm(model)

    # a：血管那一段，和整个模型的图同一个方向。画面中心往右挪 8 毫米，右边留出地方写字
    view = look(*OBLIQUE)
    middle = centred(view, model["corners"][model["vessel"]].reshape(-1, 3), shift=(8.0, 0.0))
    ax = panel(fig, [2 * mm, (tall - 5 - 78) * mm, 179 * mm, 78 * mm], model, view, middle, 104.0, 0.25)
    head(ax, "a", "Vessel segment, oblique view (lengths along the centreline)")
    for text, where, shift, align in (("From inlet", ends["I1"], (-2, 6.5), ("center", "bottom")),
                                      (f"{length[trunk]:.1f} mm", halves[trunk], (-5, 7), ("center", "bottom")),
                                      ("Fork 1 (b)", lines[model["forks"][0]], (-5, -7), ("center", "top")),
                                      (f"To outlet 1, {length[to_first]:.1f} mm", halves[to_first], (6.8, 1.2), ("left", "center")),
                                      (f"{length[between]:.1f} mm", halves[between], (-7, 6.5), ("center", "bottom")),
                                      ("Tightest bend (d)", lines[here], (-10.5, 4.2), ("right", "center")),
                                      ("Fork 2 (c)", lines[model["forks"][1]], (9.7, 5.3), ("left", "center")),
                                      (f"To outlet 3, {length[to_third]:.1f} mm", ends["O3"], (8.9, 1.3), ("left", "center")),
                                      (f"To outlet 2, {length[to_second]:.1f} mm", ends["O2"], (1.7, -5.4), ("left", "top"))):
        note(ax, text, flat(view, middle, where), shift, align)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    triad(ax, view, (x1 - 26, y0 + 3.5), 4.5)
    scale_bar(ax, (x1 - 14, y0 + 3), 10.0, "10 mm")

    # b、c：两个分叉。画面的右边 = 来的方向，正对着两根分支所在的平面
    words = ((("from inlet", (-0.3, 1.6), ("center", "bottom")), ("to outlet 1", (-2.0, -1.2), ("center", "top")), ("to fork 2", (-1.2, 1.6), ("center", "bottom"))),
             (("from fork 1", (-0.2, -1.7), ("center", "top")), ("to outlet 2", (-0.1, -1.6), ("center", "top")), ("to outlet 3", (-2.2, 0.3), ("center", "bottom"))))
    for k, fork in enumerate(model["forks"]):
        coming = next(chain for chain in model["chains"] if chain[-1] == fork)
        going = [chain for chain in model["chains"] if chain[0] == fork]
        normal = np.cross(lines[going[0][1]] - lines[fork], lines[going[1][1]] - lines[fork])
        view = facing(lines[fork] - lines[coming[-2]], normal * np.sign(normal[2]))
        ax = panel(fig, [(2 + k * 47) * mm, 2 * mm, 42 * mm, 42 * mm], model, view, lines[fork], 8.0, 0.08)
        head(ax, "bc"[k], f"Fork {k + 1}, branches {branch_angle_deg(model, fork):.0f}° apart")
        for (text, shift, align), where in zip(words[k], (lines[coming[-2]], lines[going[0][1]], lines[going[1][1]])):
            note(ax, text, flat(view, lines[fork], where), shift, align)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        scale_bar(ax, (x0 + 0.3, y0 + 0.3), 1.0, "1 mm")

    # d：最弯的一处。画面的右边 = 中心线在那里的走向，正对着弯所在的平面
    normal = np.cross(lines[here] - lines[before], lines[after] - lines[here])
    view = facing(lines[after] - lines[before], normal * np.sign(normal[2]))
    ax = panel(fig, [(2 + 2 * 47) * mm, 2 * mm, 85 * mm, 42 * mm], model, view, lines[here], 12.0, 0.08)
    head(ax, "d", f"Tightest bend, centreline radius {radius:.1f} mm")
    ax.add_patch(Rectangle((-0.5 * view_mm[0], -0.5 * view_mm[1]), view_mm[0], view_mm[1], facecolor="none", edgecolor="black", lw=0.8))
    ax.add_patch(Circle((0.0, 0.0), 0.5 * CLUSTER_UM / 1e3, facecolor="black", edgecolor="white", lw=0.4))
    note(ax, f"Camera view, {view_mm[0]:.2f} × {view_mm[1]:.2f} mm", (0.0, -0.5 * view_mm[1]), (0.0, -0.9), ("center", "top"))
    note(ax, f"Cluster, {CLUSTER_UM:.0f} µm", (0.0, 0.0), (0.0, 2.1), ("center", "bottom"))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    scale_bar(ax, (x0 + 0.3, y0 + 0.3), 1.0, "1 mm")
    style.save(fig, out_dir, "fig_vessel_detail")
    plt.close(fig)


def turn(out_dir, vessel_dir):
    """转圈动画两段：整个模型、血管那一段，各绕穿过自己正中的 z 轴转一圈。"""
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    model = read_vessel(vessel_dir)
    lines = model["line_mm"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi, wide_px, high_px = 200, 1920, 1080
    band_px = 150                                                    # 上面留给标题、下面留给图例和比例尺的高度（合计）
    tilt = np.radians(TURN_ELEVATION_DEG)
    frames = TURN_SECONDS * FRAMES_PER_SECOND
    caps = {PORT_NAMES[name]: port["cap_mm"] for name, port in model["ports"].items()}
    forks = {f"Fork {k + 1}": lines[fork] for k, fork in enumerate(model["forks"])}
    ends = {"From inlet": lines[model["ports"]["I1"]["row"]], "To outlet 1": lines[model["ports"]["O1"]["row"]]}   # 去 2、3 号出口的两头紧挨着第二个分叉，不另标
    for name, title, rows, bar_mm, marks in (("vessel_turn_whole", "Whole model", slice(None), 20.0, {**caps, **forks}),
                                             ("vessel_turn_segment", "Vessel segment", model["vessel"], 10.0, {**ends, **forks})):
        points = model["corners"][rows].reshape(-1, 3)
        centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
        away = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])                         # 离转轴多远
        up_most = (away * np.sin(tilt) + np.abs(points[:, 2] - centre[2]) * np.cos(tilt)).max()     # 转到哪个角度都不会超过的高度
        px_per_mm = min(0.94 * wide_px / (2 * away.max()), (high_px - band_px) / (2 * up_most))
        width_mm, height_mm = wide_px / px_per_mm, high_px / px_per_mm
        seen = np.linalg.norm(model["corners"].mean(axis=1) - centre, axis=1) < 0.5 * np.hypot(width_mm, height_mm) + LONGEST_EDGE_MM   # 更远的转到哪里都在画面外
        cloud = [np.concatenate(parts) for parts in zip(*scatter(model, width_mm / (wide_px * OVER * POINTS_PER_PIXEL), rows=seen))]
        reach = float(np.linalg.norm(points - centre, axis=1).max())

        fig = plt.figure(figsize=(wide_px / dpi, high_px / dpi))
        ax = fig.add_axes([0, 0, 1, 1])
        picture = ax.imshow(np.ones((high_px, wide_px, 3)), extent=(-0.5 * width_mm, 0.5 * width_mm, -0.5 * height_mm, 0.5 * height_mm), interpolation="none")
        ax.axis("off")
        fig.text(0.016, 0.945, title, fontsize=13, fontweight="bold", ha="left", va="center")
        fig.legend(handles=[Patch(color=VESSEL_COLOUR, label="Vessel segment"), Patch(color=TUBE_COLOUR, label="Engineered port tubes")],
                   loc="lower left", bbox_to_anchor=(0.012, 0.012), fontsize=10, ncol=2, handlelength=1.2, handleheight=0.8, columnspacing=1.5)
        right, low = 0.5 * width_mm - 30 / px_per_mm, -0.5 * height_mm + 34 / px_per_mm
        ax.plot([right - bar_mm, right], [low, low], color="black", lw=1.8, solid_capstyle="butt")
        ax.annotate(f"{bar_mm:.0f} mm", xy=(right - 0.5 * bar_mm, low), xytext=(0, 3), textcoords="offset points", fontsize=10, ha="center", va="bottom")
        words = {mark: ax.text(0, 0, mark, fontsize=10, ha="center", va="bottom", path_effects=[patheffects.withStroke(linewidth=2.4, foreground="white")]) for mark in marks}
        lift_mm, line_mm, room_mm = 12 / px_per_mm, 36 / px_per_mm, 170 / px_per_mm    # 字离点多高、一行字多高、两行字左右至少隔多远才算不叠

        path = out_dir / f"{name}.mp4"
        writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
        with writer.saving(fig, str(path), dpi=dpi):
            for frame in range(frames):
                view = look(OBLIQUE[0] + 360.0 * frame / frames, TURN_ELEVATION_DEG)
                picture.set_data(draw([cloud], view, centre, width_mm, wide_px, high_px, 3.5 / px_per_mm, depth_mm=(-reach, reach)))
                placed = []
                for mark, text in words.items():
                    at = flat(view, centre, marks[mark]) + (0.0, lift_mm)
                    while any(abs(at[0] - other[0]) < room_mm and abs(at[1] - other[1]) < line_mm for other in placed):
                        at = at + (0.0, line_mm)
                    placed.append(at)
                    text.set_position(at)
                writer.grab_frame()
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    dict(whole=whole, detail=detail, turn=turn)[sys.argv[1]](*sys.argv[2:])
