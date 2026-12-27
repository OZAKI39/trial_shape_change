"""血管场景和 helmet 声场设计研究的图。图上的字是英文（泡泡团写 cluster，音调写 frequency，不用工程里的简称）。

用法（在本工程根目录，用仿真器的环境）：
    python -m worldmodel.figures.helmet_design scene   OUT_DIR SCENE_DIR
    python -m worldmodel.figures.helmet_design layouts OUT_DIR SCENE_DIR DESIGN_DIR ORIENTATION
    python -m worldmodel.figures.helmet_design scores  OUT_DIR DESIGN_DIR ORIENTATION
SCENE_DIR：vessel/scene.py 写的场景文件夹。DESIGN_DIR：vessel/helmet_design.py 写 HELMET_DESIGN.json 的文件夹。
ORIENTATION：z 的哪一种取法（branches_rise 或 branches_descend）。

scene    OUT_DIR/fig_vessel_scene（183 毫米宽，两行，每行一种 z 的取法）：
    左   从上往下看这一段血管（横 = x，纵 = y），标出三个工作点
    中   从直段那一侧斜着看，白点 = 假定的团心（贴着管腔顶）
    右   中心线的高度沿血管怎么变（横、纵同一个比例，所以图上的坡度就是真实的坡度），每一段最陡的坡度写在旁边
layouts  每个布置一张 OUT_DIR/fig_layout_<名字>（183 毫米宽，四格，都是真实比例的正交投影）：
    a  斜着看：16 片圆片（辐射面和片身两种颜色）、每片的轴线、血管、三条延长线（以后接管子的方向）
    b  从上往下看        c  从侧面看（横 = x，纵 = z）
    d  血管那一段的近景（从上往下看）：三个工作点、对准点、经过这里的各片轴线
scores   OUT_DIR/fig_layout_scores（183 毫米宽）：上排 = 每个布置在三个工作点、三个方向上的 Q1（已除以基准），下排 = Q2；
         点 = 两处、三个音调里最小的，竖线 = 最小到最大，虚线 = 过关线
         OUT_DIR/fig_reach_vs_distance（183 毫米宽，两格）：两圈各 8 片的布置，片离对准点多远时最小的 Q2、最小的 Q1 各是多少

画法同 figures/vessel.py（撒点、按深度留最近的点、按法向打光）；圆片、轴线、延长线也撒成点一起比深度，前后遮挡才是对的。
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from . import style
from .vessel import OVER, POINTS_PER_PIXEL, VESSEL_COLOUR, draw, facing, flat, head, look, note, scale_bar, scatter, triad

FACE_COLOUR = (0.93, 0.66, 0.10)          # 圆片的辐射面
BODY_COLOUR = (0.52, 0.54, 0.58)          # 圆片的背面和侧面
AXIS_COLOUR = (0.25, 0.45, 0.75)          # 每片的轴线
TUBING_COLOUR = (0.10, 0.10, 0.10)        # 三条延长线
LINE_PIXELS = 2.2                         # 轴线、延长线画成细圆杆，半径是这么多个小像素
DASH_MM = (1.6, 1.2)                      # 延长线的虚线：一段实、一段空
PART_COLOURS = dict(main="#222222", branch_1="#0072B2", branch_2="#D55E00")
PART_NAMES = dict(main="Main path", branch_1="Daughter branch 1", branch_2="Daughter branch 2")
POINT_NAMES = dict(W1="Straight section", W2="Bend", W3="Fork")
DIRECTION_STYLE = dict(along=("#0072B2", "o", "Along the vessel"), across=("#E69F00", "s", "Across, horizontal"),
                       vertical=("#009E73", "^", "Vertical"))
ORIENTATION_NAMES = dict(branches_rise="Daughter branches rise", branches_descend="Daughter branches descend")
TOP_VIEW = facing(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))         # 横 = x，纵 = y
SIDE_VIEW_X = facing(np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]))     # 横 = x，纵 = z
MM = 1 / 25.4


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    matplotlib.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})


def read_scene(scene_dir, orientation):
    """一种取法的场景：管壁（scatter 能读的样子）、中心线（part 名 → 点）、三个工作点。"""
    folder = Path(scene_dir) / orientation
    wall = np.load(folder / "wall.npz")
    count = len(wall["corners_mm"])
    rows = list(csv.DictReader((folder / "centreline.csv").open()))
    where = {int(row["node"]): np.array([float(row[key]) for key in ("x_mm", "y_mm", "z_mm")]) for row in rows}
    lines = {}
    for part in PART_NAMES:
        some = [row for row in rows if row["part"] == part]
        first = [] if part == "main" else [where[int(some[0]["parent"])]]         # 子支从分叉点画起
        lines[part] = np.array(first + [where[int(row["node"])] for row in some])
    return dict(wall=dict(corners=wall["corners_mm"], normals=wall["normals"], side=np.ones((count, 3), dtype=np.float32), cap=np.zeros(count, dtype=bool)),
                lines=lines, points=json.loads((folder / "work_points.json").read_text())["work_points"])


def rod(start_mm, end_mm, radius_mm, spacing_mm, colour, dash_mm=None):
    """一根细圆杆表面的点、法向、颜色（画线用）。dash_mm =（实, 空）时画成虚线。"""
    way = end_mm - start_mm
    length = np.linalg.norm(way)
    way = way / length
    u = np.cross(way, [0.0, 0.0, 1.0] if abs(way[2]) < 0.9 else [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(way, u)
    along = np.arange(0.0, length, spacing_mm)
    if dash_mm is not None:
        along = along[along % sum(dash_mm) < dash_mm[0]]
    angle = np.arange(12) * 2 * np.pi / 12
    ring = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
    where = (start_mm + along[:, None, None] * way + radius_mm * ring[None]).reshape(-1, 3)
    normal = np.broadcast_to(ring, (len(along), 12, 3)).reshape(-1, 3)
    return where.astype(np.float32), normal.astype(np.float32), np.broadcast_to(np.float32(colour), where.shape).copy()


def disc_points(disc, thickness_mm, spacing_mm):
    """一片圆片表面的点、法向、颜色：辐射面一种颜色，背面和侧面另一种。"""
    centre, normal = np.array(disc["center_local_m"]) * 1e3, np.array(disc["normal_local"])
    radius_mm = 500.0 * disc["active_diameter_m"]
    u = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    grid = np.arange(-radius_mm, radius_mm + spacing_mm, spacing_mm)
    i, j = np.meshgrid(grid, grid, indexing="ij")
    inside = i ** 2 + j ** 2 <= radius_mm ** 2
    flat_part = i[inside][:, None] * u + j[inside][:, None] * v
    angle = np.arange(0.0, 2 * np.pi, spacing_mm / radius_mm)
    ring = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
    back = np.arange(0.0, thickness_mm + spacing_mm, spacing_mm)
    side = (centre - back[:, None, None] * normal + radius_mm * ring[None]).reshape(-1, 3)
    where = np.concatenate([centre + flat_part, centre - thickness_mm * normal + flat_part, side])
    normals = np.concatenate([np.broadcast_to(normal, flat_part.shape), np.broadcast_to(-normal, flat_part.shape),
                              np.broadcast_to(ring, (len(back), len(ring), 3)).reshape(-1, 3)])
    colour = np.concatenate([np.broadcast_to(np.float32(FACE_COLOUR), flat_part.shape),
                             np.broadcast_to(np.float32(BODY_COLOUR), (len(flat_part) + len(side), 3))])
    return where.astype(np.float32), normals.astype(np.float32), colour.astype(np.float32)


def picture(fig, box_in, batches_at, view, centre_mm, width_mm, halo_mm, depth_mm=None, dpi=600):
    """在 fig 的 box_in（左、下、宽、高，英寸）处放一张正交投影图，返回坐标轴（轴上的坐标 = 画面里的毫米，原点对着 centre_mm）。
    batches_at(点的间距) → 一批批（位置、法向、颜色）。depth_mm：（最远、最近）两个深度，远处照它淡（见 vessel.draw）。"""
    width_in, height_in = fig.get_size_inches()
    wide_px, high_px = int(round(box_in[2] * dpi)), int(round(box_in[3] * dpi))
    height_mm = width_mm * high_px / wide_px
    image = draw(batches_at(width_mm / (wide_px * OVER * POINTS_PER_PIXEL)), view, np.asarray(centre_mm, dtype=float), width_mm, wide_px, high_px, halo_mm, depth_mm)
    ax = fig.add_axes([box_in[0] / width_in, box_in[1] / height_in, box_in[2] / width_in, box_in[3] / height_in])
    ax.imshow(image, extent=(-0.5 * width_mm, 0.5 * width_mm, -0.5 * height_mm, 0.5 * height_mm), interpolation="none")
    ax.axis("off")
    return ax


def mark_points(ax, view, centre_mm, scene, names=None, size=3.2):
    """在三个工作点处画白心的小圆点；names =（工作点 → 字往哪边挪、怎么对齐）时再写上名字。"""
    for point, one in scene["points"].items():
        at = flat(view, centre_mm, one["centreline_mm"])
        ax.plot(*at, "o", ms=size, mfc="white", mec="black", mew=0.6, zorder=5)
        if names is not None:
            note(ax, POINT_NAMES[point], at, *names[point])


def scene(out_dir, scene_dir):
    """场景的图：两种 z 的取法各一行。"""
    use_style()
    tall = 134.0                                                                  # 整张图的高（纸上的毫米）
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, tall * MM))
    record = json.loads((Path(scene_dir) / "SCENE.json").read_text())
    steepest = record["check"]["computed"]["steepest_deg"]
    for number, orientation in enumerate(ORIENTATION_NAMES):
        one = read_scene(scene_dir, orientation)
        every = one["wall"]["corners"].reshape(-1, 3)
        middle = 0.5 * (every.min(axis=0) + every.max(axis=0))
        span = every[:, 2].max() - every[:, 2].min()
        up = 1.0 if orientation == "branches_rise" else -1.0                      # 子支往上还是往下；俯视图里血管从弯往画面的上方还是下方走
        base = (tall - 5 - 60 - number * 69) * MM                                 # 这一行的下边
        batches = lambda spacing, one=one: scatter(one["wall"], spacing)
        letters = "abc" if number == 0 else "def"

        ax = picture(fig, [2 * MM, base, 50 * MM, 60 * MM], batches, TOP_VIEW, middle, 17.0, 0.05, depth_mm=(-1.5 * span, 0.5 * span))
        head(ax, letters[0], f"{ORIENTATION_NAMES[orientation]}: top view")
        mark_points(ax, TOP_VIEW, middle, one, dict(W1=((0.0, 2.6), ("center", "bottom")), W2=((3.0, -1.5 * up), ("left", "top" if up > 0 else "bottom")),
                                                     W3=((-3.2, 0.0), ("right", "center"))))
        x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
        triad(ax, TOP_VIEW, (x0 + 1.6, y0 + 1.2), 1.8)
        scale_bar(ax, (x0 + 5.5, y0 + 1.0), 5.0, "5 mm")

        view = look(-58.0 * up, 20.0)                                             # 从直段那一侧斜着看过去
        ax = picture(fig, [55 * MM, base + 16 * MM, 68 * MM, 44 * MM], batches, view, middle, 19.0, 0.05)
        head(ax, letters[1], "Oblique view")
        for point in one["points"].values():
            ax.plot(*flat(view, middle, point["cluster_mm"]), "o", ms=2.6, mfc="white", mec="black", mew=0.5, zorder=5)
        x0, corner = ax.get_xlim()[0], ax.get_ylim()[1] - 3.6 if up > 0 else ax.get_ylim()[0] + 0.7   # 血管不经过的那个角：子支往上时在左上
        triad(ax, view, (x0 + 1.7, corner + 0.3), 1.8)
        scale_bar(ax, (x0 + 5.6, corner), 5.0, "5 mm")
        ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.6, mfc="white", mec="black", mew=0.5, label="Assumed cluster centre (cluster at the top of the lumen)")],
                  loc="upper left", bbox_to_anchor=(0.0, -0.03), borderaxespad=0.0, handletextpad=0.3)

        ax = fig.add_axes([136 * MM / style.PAGE_WIDTH_IN, (base + 26 * MM) / (tall * MM), 45 * MM / style.PAGE_WIDTH_IN, 30 * MM / (tall * MM)])
        ax.text(-0.21, 1.06, letters[2], transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.text(-0.12, 1.06, "Height of the centreline", transform=ax.transAxes, fontsize=7, ha="left", va="bottom")
        main_length = np.linalg.norm(np.diff(one["lines"]["main"], axis=0), axis=1).sum()
        for part, line in one["lines"].items():
            links = np.linalg.norm(np.diff(line, axis=0), axis=1)
            distance = (0.0 if part == "main" else main_length) + np.concatenate([[0.0], np.cumsum(links)])
            ax.plot(distance, line[:, 2], color=PART_COLOURS[part], lw=1.1, marker="o", ms=1.6, label=PART_NAMES[part])
            k = int(np.abs(np.diff(line[:, 2]) / links).argmax())                 # 最陡的那一小段
            halfway = (0.5 * (distance[k] + distance[k + 1]), 0.5 * (line[k, 2] + line[k + 1, 2]))
            at, shift, align = dict(main=(halfway, (0, -8 * up), "center"), branch_1=((distance[-1], line[-1, 2]), (4, 0), "left"),
                                    branch_2=(halfway, (-5, 3 * up), "right"))[part]
            ax.annotate(f"{steepest[part]:.0f}°", xy=at, xytext=shift, textcoords="offset points", fontsize=7, color=PART_COLOURS[part], ha=align, va="center")
        ax.axhline(0.0, color="#999999", lw=0.4, zorder=0)
        ax.set_aspect("equal")
        ax.set_xlim(-0.8, 29.0)
        ax.set_ylim(-6.4, 6.4)
        ax.set_yticks([-5, 0, 5])
        ax.set_xlabel("Distance along the vessel (mm)")
        ax.set_ylabel("Height z (mm)")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.52), borderaxespad=0.0, ncol=1, handlelength=1.6, labelspacing=0.25)
    style.save(fig, out_dir, "fig_vessel_scene")
    plt.close(fig)


def extension_ends(scene, reach_mm):
    """三条延长线各自的起点和终点：从末端沿末端那一小段中心线的方向往外走 reach_mm。"""
    ends = [(scene["lines"]["main"][0], scene["lines"]["main"][1])] + [(scene["lines"][part][-1], scene["lines"][part][-2]) for part in ("branch_1", "branch_2")]
    return [(end, end + reach_mm * (end - inner) / np.linalg.norm(end - inner)) for end, inner in ends]


def layouts(out_dir, scene_dir, design_dir, orientation):
    """每个布置一张真实比例的图。"""
    use_style()
    design = json.loads((Path(design_dir) / "HELMET_DESIGN.json").read_text())
    thickness_mm = design["config"]["disc"]["thickness_mm"]
    one = read_scene(scene_dir, orientation)
    every = one["wall"]["corners"].reshape(-1, 3)
    segment_middle = 0.5 * (every.min(axis=0) + every.max(axis=0))
    oblique = look(-62.0, 52.0)                                                    # 从斜上方看进圈里，血管不被近处的圆片挡住
    for layout in design["orientations"][orientation].values():
        discs, aim = layout["discs"], np.array(layout["aim_mm"])
        centres = np.array([disc["center_local_m"] for disc in discs]) * 1e3
        reach = np.linalg.norm(centres - aim, axis=1).max() + 7.0                   # 圆片的边离对准点最远多远
        wide = 2.25 * reach                                                        # a、b、c 画面的宽（毫米）
        bar = 10.0 if wide < 150 else 50.0

        def batches(spacing, close=False, discs=discs, aim=aim, reach=reach):
            """这个布置的全部东西：血管、圆片、轴线、延长线。close：近景只画血管和轴线。"""
            yield from scatter(one["wall"], spacing)
            thin = LINE_PIXELS * spacing * POINTS_PER_PIXEL
            for disc in discs:
                centre = np.array(disc["center_local_m"]) * 1e3
                if not close:
                    yield disc_points(disc, thickness_mm, 0.8 * spacing)           # 平的面上点排成方格，要比一个小像素的对角线密，才不漏洞
                yield rod(centre, aim, thin, spacing, AXIS_COLOUR)
            for start, end in extension_ends(one, 1.25 * reach):
                yield rod(start, end, thin, spacing, TUBING_COLOUR, DASH_MM if close else (2.5 * bar / 10, 1.5 * bar / 10))

        fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 106 * MM))
        depth = (-3.0 * reach, reach)                                              # 最远处只淡两成多，远处圆片的颜色还认得出
        ax = picture(fig, [2 * MM, 12 * MM, 88 * MM, 88 * MM], batches, oblique, aim, wide, 0.0025 * wide, depth)
        head(ax, "a", f"{layout['title']}: oblique view")
        mark_points(ax, oblique, aim, one, size=2.2)
        x1, y0, y1 = ax.get_xlim()[1], *ax.get_ylim()                              # 右边的两个角：三条延长线都不往这边走，圆片也到不了
        triad(ax, oblique, (x1 - 0.12 * wide, y1 - 0.13 * wide), 0.06 * wide)
        scale_bar(ax, (x1 - bar - 0.03 * wide, y0 + 0.035 * wide), bar, f"{bar:.0f} mm")
        fig.legend(handles=[Patch(color=FACE_COLOUR, label="Disc, radiating face"), Patch(color=BODY_COLOUR, label="Disc, body"),
                            Patch(color=VESSEL_COLOUR, label="Vessel segment"), Line2D([], [], color=AXIS_COLOUR, lw=1.0, label="Disc axis"),
                            Line2D([], [], color=TUBING_COLOUR, lw=1.0, ls=(0, (4, 2.5)), label="Line of future tubing"),
                            Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec="black", mew=0.6, label="Work point"),
                            Line2D([], [], marker="x", ls="", ms=4.0, mec="black", mew=0.9, label="Aim point")],
                   loc="lower left", bbox_to_anchor=(2 * MM / style.PAGE_WIDTH_IN, 0.5 / 106), ncol=7, columnspacing=1.1, handlelength=1.5, handletextpad=0.4, borderaxespad=0.0)

        for mark, title, view, bottom in (("b", "Top view", TOP_VIEW, 58), ("c", "Side view", SIDE_VIEW_X, 12)):
            ax = picture(fig, [93 * MM, bottom * MM, 42 * MM, 42 * MM], batches, view, aim, wide, 0.0025 * wide, depth)
            head(ax, mark, title)
            mark_points(ax, view, aim, one, size=1.8)
            x1, y0, y1 = ax.get_xlim()[1], *ax.get_ylim()
            triad(ax, view, (x1 - 0.17 * wide, y1 - 0.17 * wide), 0.09 * wide)
            scale_bar(ax, (x1 - bar - 0.04 * wide, y0 + 0.04 * wide), bar, f"{bar:.0f} mm")

        near = segment_middle + [1.6, 0.0, 0.0]                                    # d 的画面中心：往右让一点，给右边的字留地方
        ax = picture(fig, [138 * MM, 12 * MM, 44 * MM, 88 * MM], lambda spacing: batches(spacing, close=True), TOP_VIEW, near, 19.0, 0.05)
        head(ax, "d", "Vessel segment, top view")
        side = 1.0 if one["points"]["W3"]["centreline_mm"][1] > 0 else -1.0       # 血管从弯往上走还是往下走（画面里）
        mark_points(ax, TOP_VIEW, near, one, dict(W1=((-1.0, -2.6 * side), ("center", "top" if side > 0 else "bottom")),
                                                   W2=((2.0, -1.4 * side), ("left", "top" if side > 0 else "bottom")),
                                                   W3=((2.2, 0.0), ("left", "center"))))
        ax.plot(*flat(TOP_VIEW, near, aim), "x", ms=4.0, mec="black", mew=0.9, zorder=6)
        x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
        ax.add_patch(Rectangle((x0, y0), 11.6, 4.6, facecolor="white", edgecolor="none"))   # 坐标轴和比例尺垫一块白底，不和轴线搅在一起
        triad(ax, TOP_VIEW, (x0 + 1.6, y0 + 1.3), 1.8)
        scale_bar(ax, (x0 + 5.5, y0 + 1.1), 5.0, "5 mm")
        style.save(fig, out_dir, f"fig_layout_{layout['title'].lower().replace(',', '').replace(' ', '_')}")
        plt.close(fig)


def scores(out_dir, design_dir, orientation):
    """成绩图，和“片离对准点多远”的图。"""
    use_style()
    design = json.loads((Path(design_dir) / "HELMET_DESIGN.json").read_text())
    lines, found = design["config"]["pass"], design["orientations"][orientation]
    fig, axes = plt.subplots(2, len(found), figsize=(style.PAGE_WIDTH_IN, 98 * MM), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.86, bottom=0.115, wspace=0.08, hspace=0.16)
    for column, layout in enumerate(found.values()):
        upper, lower = axes[0, column], axes[1, column]
        for number, (point, spots) in enumerate(layout["scores"].items()):
            every = [one for spot in spots.values() for one in spot.values()]
            for k, (direction, (colour, marker, label)) in enumerate(DIRECTION_STYLE.items()):
                values = [one["q1"][direction] for one in every]
                at = number + 0.24 * (k - 1)
                upper.plot([at, at], [min(values), max(values)], color=colour, lw=1.0, solid_capstyle="butt")
                upper.plot(at, min(values), marker=marker, ms=3.6, color=colour, mec="white", mew=0.4, ls="", clip_on=False, zorder=4,
                           label=label if number == 0 else None)
            reach = [one["q2"] for one in every]
            lower.plot([number, number], [min(reach), max(reach)], color="#444444", lw=1.0, solid_capstyle="butt")
            lower.plot(number, min(reach), marker="D", ms=3.4, color="#444444", mec="white", mew=0.4, ls="")
        upper.axhline(lines["q1_share_of_baseline"], color="black", lw=0.6, ls=(0, (4, 3)))
        lower.axhline(lines["q2"], color="black", lw=0.6, ls=(0, (4, 3)))
        upper.set_title(layout["title"], fontsize=7, pad=3)
        lower.set_xticks(range(len(POINT_NAMES)))
        lower.set_xticklabels(["Straight\nsection", "Bend", "Fork"])
        lower.set_xlim(-0.6, len(POINT_NAMES) - 0.4)
    axes[0, 0].set_ylim(0.0, 1.2)
    axes[1, 0].set_ylim(0.0, 1.1)
    axes[0, 0].set_ylabel("Steepest pressure slope at a\npressure zero (present helmet = 1)")
    axes[1, 0].set_ylabel("Pressure of the weakest disc\n(at its aim point = 1)")
    for letter, ax in zip("ab", axes[:, 0]):
        fig.text(0.004, ax.get_position().y1 + 0.012, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
    handles = axes[0, 0].get_legend_handles_labels()[0] + [Line2D([], [], color="black", lw=0.6, ls=(0, (4, 3)), label="Pass line")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=4, columnspacing=1.6, handletextpad=0.4)
    style.save(fig, out_dir, "fig_layout_scores")
    plt.close(fig)

    scan = next(layout for layout in found.values() if "reach_scan" in layout)
    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, 62 * MM))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.84, bottom=0.19, wspace=0.28)
    distance = [row["radius_mm"] for row in scan["reach_scan"]]
    shades = ("#9ECAE1", "#4292C6", "#084594")                                    # 音调从低到高，颜色从浅到深
    for ax, key, label, line in ((axes[0], "q2", "Pressure of the weakest disc\n(at its aim point = 1)", lines["q2"]),
                                 (axes[1], "q1", "Steepest pressure slope, weakest\ndirection (present helmet = 1)", lines["q1_share_of_baseline"])):
        for tone, shade in zip(design["config"]["tones_Hz"], shades):
            ax.plot(distance, [row[key][str(tone)] for row in scan["reach_scan"]], color=shade, lw=1.2, label=f"{tone / 1e6:g} MHz")
        ax.axhline(line, color="black", lw=0.6, ls=(0, (4, 3)))
        ax.axvline(scan["radius_mm"], color="#888888", lw=0.6)
        ax.set_xlim(distance[0], distance[-1])
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Distance from each disc to the aim point (mm)")
        ax.set_ylabel(label)
    axes[0].annotate(f"{scan['radius_mm']:.0f} mm", xy=(scan["radius_mm"], 0.06), xytext=(4, 0), textcoords="offset points", fontsize=7, va="center")
    for letter, ax in zip("ab", axes):
        ax.text(-0.17, 1.04, letter, transform=ax.transAxes, fontsize=8, fontweight="bold")
    handles = axes[0].get_legend_handles_labels()[0] + [Line2D([], [], color="black", lw=0.6, ls=(0, (4, 3)), label="Pass line"),
                                                        Line2D([], [], color="#888888", lw=0.6, label="Distance chosen")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=5, columnspacing=1.6, handletextpad=0.4)
    style.save(fig, out_dir, "fig_reach_vs_distance")
    plt.close(fig)


if __name__ == "__main__":
    dict(scene=scene, layouts=layouts, scores=scores)[sys.argv[1]](*sys.argv[2:])
