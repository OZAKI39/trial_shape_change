"""把粒子位置画成相机画面，再用设备上那个跟踪程序找出泡泡团。

画面（和仿真器工程里以前"换成相机看到的样子"用的画法相同）：
    从上往下看，每个粒子是一个实心圆（半径 = 它的接触半径），重叠处不会更黑；
    每个像素被圆盖住的份额先算细 supersample 倍再平均 → 按相机实测的模糊抹开 → 变成灰度
    背景灰度 ×（1 −（1 − 泡泡团相对背景的灰度）× 盖住的份额）→ 加噪声（帧与帧之间相关）→ 取整到 0–255。
画面长边（列）沿竖通道 y，短边（行）横跨通道 x；画面中心在 (x = 0, y = view_centre_y_m)，一条运行里不动。
画面跟着团走的运行（配置的 camera.follows，2026-12-28 起，generate.py 的 in_parts）不改这里的程序：交给这里的位置先减去画面
挪开的量，样本里的位置再加回来（samples.device_units）。
粒子可以走出画面，走出去的不画。离了场的粒子（走到有壁那一段的尽头，从此不再算；它之后的位置存的是空值 NaN）也不画，
也不属于任何一个泡泡团。

跟踪：实验工程的 bubble_tracker.py（segment + Tracker + finalize，参数用它的默认值），背景是已知的均匀灰度。
跟踪程序给的轮廓还用来回答"每个粒子在这张画面里属于哪个泡泡团"（owners），取样本时靠它判断谁由谁变来。
另外在每个泡泡团上量两个跟踪程序没有的数：
    腰 waist   沿长轴看，中间一半里最窄处的宽 ÷ 全长上最宽处的宽（evidence/20261202_pretrain_workflow/SHAPE_OPTIONS 的量法）
    弯 bend    给像素拟合中心线 v = c0 + c1 u + c2 u²，弯 = c2 ×（半个长度）²（docs/assets/task_definition/MEASURE 的量法）
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

import bubble_tracker

OBJECT_KEYS = ("cx", "cy", "area", "eq_diam", "major", "minor", "angle", "circularity", "solidity", "vx", "vy")
FRAMES_TO_CONFIRM = bubble_tracker.TrackParams().min_len  # 跟踪程序连续看到一个团这么多张画面才认它，少于这么多张的当作闪烁丢掉


def cover(positions_m, radii_m, view_centre_y_m, camera):
    """每个像素被粒子盖住的份额（0–1），形状 = 画面。"""
    rows, cols = camera["shape_px"]
    fine_per_px = camera["supersample"]
    scale = fine_per_px / (camera["um_per_px"] * 1e-6)  # 细格 / 米
    fine = np.zeros((rows * fine_per_px, cols * fine_per_px), dtype=bool)
    centre_row = positions_m[:, 0] * scale + fine.shape[0] / 2
    centre_col = (positions_m[:, 1] - view_centre_y_m) * scale + fine.shape[1] / 2
    radius = radii_m * scale
    # 位置是空值的粒子（离了场的）下面几项比较都是假，不画
    seen = (centre_row > -radius) & (centre_row < fine.shape[0] + radius) & (centre_col > -radius) & (centre_col < fine.shape[1] + radius)
    for row, col, size in zip(centre_row[seen], centre_col[seen], radius[seen]):
        r0, r1 = max(int(row - size), 0), min(int(row + size) + 2, fine.shape[0])
        c0, c1 = max(int(col - size), 0), min(int(col + size) + 2, fine.shape[1])
        yy, xx = np.ogrid[r0:r1, c0:c1]
        fine[r0:r1, c0:c1] |= (yy + 0.5 - row) ** 2 + (xx + 0.5 - col) ** 2 <= size**2
    return fine.reshape(rows, fine_per_px, cols, fine_per_px).mean(axis=(1, 3))


def clean_picture(positions_m, radii_m, view_centre_y_m, camera):
    """粒子在这些位置（粒子 × 3）时不加噪声的画面（行 × 列，灰度，浮点数，没有取整）。"""
    blurred = gaussian_filter(cover(positions_m, radii_m, view_centre_y_m, camera), camera["blur_sigma_px"])
    return camera["background_grey"] * (1.0 - (1.0 - camera["swarm_over_background"]) * blurred)


class Pictures:
    """一条运行的画面，可以分几次接着画（造样本时走到设计步之前要先看一眼此刻的画面，见 generate.py）。
    噪声帧与帧之间相关，所以要按时间顺序一张接一张画；分几次画和一次画完，得到的画面逐位相同。"""

    def __init__(self, radii_m, view_centre_y_m, camera, seed):
        self.radii_m, self.view_centre_y_m, self.camera = radii_m, view_centre_y_m, camera
        self.rng = np.random.default_rng([seed, 5])
        self.grain = camera["noise_sd"] * self.rng.standard_normal(tuple(camera["shape_px"]))

    def add(self, positions_m):
        """接着画这几张（帧 × 行 × 列，uint8）。positions_m：帧 × 粒子 × 3。"""
        camera, shape = self.camera, tuple(self.camera["shape_px"])
        sd, rho = camera["noise_sd"], camera["noise_frame_correlation"]
        out = np.empty((len(positions_m), *shape), dtype=np.uint8)
        for k, positions in enumerate(positions_m):
            grey = clean_picture(positions, self.radii_m, self.view_centre_y_m, camera)
            out[k] = np.clip(np.round(grey + self.grain), 0, 255)
            self.grain = rho * self.grain + sd * np.sqrt(1.0 - rho**2) * self.rng.standard_normal(shape)
        return out


def frames(positions_m, radii_m, view_centre_y_m, camera, seed):
    """一条运行的全部画面（帧 × 行 × 列，uint8）。positions_m：帧 × 粒子 × 3。"""
    return Pictures(radii_m, view_centre_y_m, camera, seed).add(positions_m)


def segmented(picture, background_grey):
    """一张画面只做跟踪程序的分割这一步（segment），不经过跟踪，所以刚出现、还没被跟踪程序确认的团也算。
    返回 (标签图, 每个暗区的轮廓点)：标签图里每个像素是它所在暗区的标签（0 = 背景）；轮廓点是像素位置（点数 × 1 × 2，列在前）。"""
    seg = bubble_tracker.SegParams()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seg.close, seg.close))
    return bubble_tracker.segment(picture.astype(np.float32), np.full(picture.shape, background_grey, dtype=np.float32), seg, kernel)[:2]


def largest_blobs(picture, background_grey, count):
    """一张画面里面积最大的 count 个暗区（分割的做法见 segmented）。
    返回 (标签图, 这几个暗区的标签)：标签图里每个像素是它所在暗区的标签（0 = 背景），标签按面积从大到小排。"""
    labels = segmented(picture, background_grey)[0]
    area = np.bincount(labels.ravel())[1:]
    return labels, np.argsort(-area, kind="stable")[:count] + 1


def waist_and_bend(xs, ys, cx, cy, angle_deg):
    """一个泡泡团的腰和弯（像素单位的弯）。xs, ys：它的全部像素；cx, cy, angle_deg：跟踪程序给的中心和长轴方向。"""
    a = np.radians(angle_deg)
    along = (xs - cx) * np.cos(a) + (ys - cy) * np.sin(a)
    across = -(xs - cx) * np.sin(a) + (ys - cy) * np.cos(a)
    bins = np.round(along).astype(int)
    widths = np.bincount(bins - bins.min())
    middle = widths[len(widths) // 4: 3 * len(widths) // 4]
    waist = middle.min() / widths.max() if len(middle) else 1.0
    if len(xs) < 5 or np.ptp(along) == 0:
        return waist, 0.0
    c2 = np.polyfit(along, across, 2)[0]
    half_length = np.ptp(np.percentile(along, [2, 98])) / 2
    return waist, c2 * half_length**2


def track(pictures, background_grey):
    """对一条运行的画面跑设备上的跟踪程序。background_grey：画面的背景灰度（仿真画面的背景是已知的均匀灰度）。

    返回 (objects, events, contours)：
        objects   每帧每个泡泡团一行的表（字典：frame, id, OBJECT_KEYS 各列，再加 waist, bend_px, at_edge）
        events    合并、分裂、出现、消失、进出画面的清单（跟踪程序的原样）
        contours  {帧: [(id, 轮廓点), ...]}
    """
    seg = bubble_tracker.SegParams()
    shape = pictures.shape[1:]
    background = np.full(shape, background_grey, dtype=np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seg.close, seg.close))
    tracker = bubble_tracker.Tracker(shape, bubble_tracker.TrackParams())
    for k, picture in enumerate(pictures):
        labels, found, _ = bubble_tracker.segment(picture.astype(np.float32), background, seg, kernel)
        tracker.step(k, labels, found)
    rows, events, contours, _, _ = tracker.finalize()

    by_key = {(row["frame"], row["id"]): row for row in rows}
    for frame, items in contours.items():
        for ident, contour in items:
            row = by_key[(frame, ident)]
            x, y, w, h = cv2.boundingRect(contour)
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, thickness=-1, offset=(-x, -y))
            ys, xs = np.nonzero(mask)
            row["waist"], row["bend_px"] = waist_and_bend(xs + x, ys + y, row["cx"], row["cy"], row["angle"])
            row["at_edge"] = bool(x == 0 or y == 0 or x + w == shape[1] or y + h == shape[0])
    keys = ("frame", "id", *OBJECT_KEYS, "waist", "bend_px", "at_edge")
    objects = {key: np.array([row[key] for row in rows]) for key in keys}
    return objects, events, contours


def stored_outlines(objects, frame):
    """从存下来的跟踪结果（objects.npz 的内容）里取出一张画面的轮廓：[(编号, 轮廓点), ...]，就是 owners 要的 outlines。"""
    return [(int(objects["contour_id"][k]),
             objects["contour_xy"][objects["contour_offset"][k]:objects["contour_offset"][k + 1]].astype(np.int32).reshape(-1, 1, 2))
            for k in np.flatnonzero(objects["contour_frame"] == frame)]


def owners(positions_m, view_centre_y_m, camera, outlines):
    """每个粒子在这张画面里属于哪个泡泡团：粒子中心落在谁的轮廓里就属于谁（返回编号；0 = 不在任何一个里）。

    positions_m：这张画面那一刻的粒子位置；outlines：这张画面的 [(编号, 轮廓点), ...]（track 返回的 contours[帧]）。
    """
    labels = np.zeros(tuple(camera["shape_px"]), np.int32)
    for ident, contour in outlines:
        cv2.drawContours(labels, [contour], -1, int(ident), thickness=-1)
    return labelled(positions_m, view_centre_y_m, camera, labels)


def pixels(positions_m, view_centre_y_m, camera):
    """每个粒子的中心在画面的第几行、第几列，和它在不在画面里（粒子，bool）。离了场的粒子（位置是空值）不在画面里，行列记 0。"""
    rows, cols = camera["shape_px"]
    px_per_m = 1.0 / (camera["um_per_px"] * 1e-6)
    here = np.isfinite(positions_m[:, 0])
    row, col = np.zeros(len(positions_m), int), np.zeros(len(positions_m), int)
    row[here] = np.floor(positions_m[here, 0] * px_per_m + rows / 2)
    col[here] = np.floor((positions_m[here, 1] - view_centre_y_m) * px_per_m + cols / 2)
    return row, col, here & (row >= 0) & (row < rows) & (col >= 0) & (col < cols)


def labelled(positions_m, view_centre_y_m, camera, labels):
    """每个粒子的中心落在标签图 labels（行 × 列）的哪个标签上（0 = 背景，或者粒子在画面外、离了场）。"""
    row, col, inside = pixels(positions_m, view_centre_y_m, camera)
    out = np.zeros(len(positions_m), np.int32)
    out[inside] = labels[row[inside], col[inside]]
    return out
