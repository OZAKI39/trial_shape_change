"""起始状态：1 到 4 个大团 + 2 到 64 个小团，放进相机画面，分组，一组泡变成一个粒子。

规则来自仿真器工程里已经和用户定下的几份记录（这里是把它们写成正式程序，规则不变）：
    小团的个数和大小     evidence/20261207_small_clumps（按录像定的）
    分组"同拍 + 紧凑"   evidence/20261206_grouped_comparison（INSTEP_MECHANISM.in_step_compact）
    一组变一个粒子       同上（MAKE_GROUPED_STARTS：体积加权的中心、总体积对应的半径、重叠的推开）
与那些记录不同的只有一处：泡的半径取到半径清单上（每 radius_step_m 一个），这样振动可以查共用的大表。

坐标都用仿真器的芯片坐标（米）：x 横跨竖通道，y 沿竖通道，z 向上，原点是 helmet 的对准点。
"""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from microbubble import initial_conditions
from microbubble.acoustics import MeasuredStandingWaves
from microbubble.io import read

from .vibration import SharedTableResponse

WATER_SOUND_SPEED_M_S = 1500.0  # 仿真器声源模型的水中声速（acoustics.WaterDiscs 的默认值）
WATER_DENSITY_KG_M3 = 1000.0    # 仿真器 parameters.Physics 的水密度
VALUES_AT_ONCE = 2_000_000      # trial_phases 里一次算多少个"泡对泡"的数（一个团上万个泡时，整张表一次算内存放不下）


def clump(count, seed, radius, sigma_g, aspect, radius_step_m, upright=False):
    """一个泡泡团：仿真器的弹道聚集生成器长出来，再转到一个随机朝向。返回每个泡的位置（中心在原点）和半径。
    upright：生成器的特殊方向（aspect 大于 1 时团沿它拉长，小于 1 时沿它压扁）竖起来，只绕竖直方向转一个随机角度
    （planner/size.py 的扁团用：aspect 0.5 = 宽是厚的两倍、平躺着的团）。不写 = 各个朝向等可能，和以前一样。"""
    rng = np.random.default_rng([seed, 1])
    grown = initial_conditions.cluster_radii(rng, 2 * count + 4, radius["median_m"], sigma_g, radius["range_m"])
    grown = np.round(grown / radius_step_m) * radius_step_m  # 取到半径清单上
    x, r = initial_conditions.irregular_cluster_3d(count, grown, aspect=aspect, seed=seed)
    if upright:
        angle = rng.uniform(0, 2 * np.pi)
        return np.column_stack([np.cos(angle) * x[:, 1] - np.sin(angle) * x[:, 2], np.sin(angle) * x[:, 1] + np.cos(angle) * x[:, 2], x[:, 0]]), r
    w, a, b, c = rng.normal(size=4)
    w, a, b, c = np.array([w, a, b, c]) / np.linalg.norm([w, a, b, c])
    turn = np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)],
                     [2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)],
                     [2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)]])
    return x @ turn.T, r


def draw_counts(seed, policy, cfg):
    """按规则抽出一个起始状态里有几个大团、几个小团、每个团多少个泡（只抽数，不长团、不摆位置）。

    返回 (rng, sigma_g, 每个大团的泡数, 每个小团的泡数)；rng 是抽完这些数之后的随机数发生器，draw_clumps 接着用它。
    """
    s, state = cfg["start"], policy["random_state"]
    rng = np.random.default_rng([seed, 20261207])
    large = int(rng.integers(s["large_clump_count"][0], s["large_clump_count"][1] + 1))
    small = int(round(np.exp(rng.uniform(*np.log(s["small_clump_count"])))))
    sigma_g = float(rng.uniform(*state["radius"]["sigma_g_range"]))
    # 大团的泡数：范围默认用仿真器策略文件的；抽法是均匀，或者按对数均匀（每翻一倍的那一段抽到的机会一样多）
    low, high = s["large_clump_bubbles"] or state["bubble_count_range"]
    if s["large_clump_draw"] == "log_uniform":
        large_bubbles = np.round(np.exp(rng.uniform(np.log(low), np.log(high), size=large))).astype(np.int64)
    else:
        large_bubbles = rng.integers(low, high + 1, size=large)
    # 小团：相机看到的面积是大团平均面积的 10–65 %，再用"面积 = c × 泡数^p"换成泡数（c 约掉了）
    relative_area = np.exp(rng.uniform(*np.log(s["small_relative_area"]), size=small))
    p = s["seen_area_law"]["p"]
    small_bubbles = np.maximum(2, np.round((relative_area * np.mean(large_bubbles.astype(float) ** p)) ** (1 / p))).astype(int)
    return rng, sigma_g, large_bubbles, small_bubbles


def draw_clumps(seed, policy, cfg, stem, view_centre_y_m):
    """按规则抽出一个起始状态的全部泡泡团并放好位置。

    返回清单，大团在前；每一项是 (泡的位置, 泡的半径)。所有团都落在"相机看得到"和"仿真器有壁"两段的重叠部分里，
    贴着通道顶；任意两个团的外接球至少隔 gap_between_clumps_m。
    """
    s, state, radius = cfg["start"], policy["random_state"], policy["random_state"]["radius"]
    rng, sigma_g, large_bubbles, small_bubbles = draw_counts(seed, policy, cfg)
    large, small = len(large_bubbles), len(small_bubbles)

    half_view_m = cfg["camera"]["shape_px"][1] * cfg["camera"]["um_per_px"] * 1e-6 / 2
    y_low = max(view_centre_y_m - half_view_m, stem["y_low_m"] + s["stem_end_margin_m"])
    y_high = min(view_centre_y_m + half_view_m, stem["y_high_m"] - s["stem_end_margin_m"])
    half_x = stem["half_width_m"] - s["side_wall_margin_m"]
    top = stem["half_depth_m"] - s["ceiling_gap_m"]

    clumps, centres, reaches = [], [], []
    for count in [*large_bubbles, *small_bubbles]:
        x, r = clump(int(count), int(rng.integers(2**31)), radius, sigma_g, float(rng.uniform(*state["aspect_range"])),
                     s["radius_step_m"])
        reach = float((np.linalg.norm(x, axis=1) + r).max())
        while True:
            centre = np.array([rng.uniform(-half_x + reach, half_x - reach), rng.uniform(y_low + reach, y_high - reach)])
            if all(np.linalg.norm(centre - other) >= reach + far + s["gap_between_clumps_m"] for other, far in zip(centres, reaches)):
                break
        centres.append(centre)
        reaches.append(reach)
        placed = x + np.array([*centre, 0.0])
        placed[:, 2] += top - (placed[:, 2] + r).max()  # 挂在通道顶下面
        clumps.append((placed, r))
    return clumps, dict(large_clumps=large, small_clumps=small, sigma_g=sigma_g,
                        large_bubbles=large_bubbles.tolist(), small_bubbles=small_bubbles.tolist())


def trial_phases(clumps, cfg, simulator_root, table_dir):
    """每个泡在"试探声"里振动的相位（相对它所在的团的总振动），用来把同拍的泡分到一组。

    试探声：2.75 MHz 的条纹、15 kPa、团的中心在零线和最响处的正中间（和分组对比时用的一样）。
    每个团单独算：每个泡自己的振动（查大表）→ 团里所有泡互相影响，联立求解 (I + χK) u = χp → u 的相位。
    I + χK 这张"泡对泡"的表一次只算几行（VALUES_AT_ONCE），每个数的算法和整张一起算时相同。
    """
    trial = cfg["start"]["trial_sound"]
    f = trial["frequency_Hz"]
    waves = MeasuredStandingWaves(read(simulator_root / trial["local_field"])["modes"], f)
    place = np.radians(trial["place_deg"])
    drive = trial["pressure_Pa"] * np.array([np.cos(place), np.sin(place), 0.0, 0.0])
    pressures = [drive @ waves.evaluate(x - x.mean(axis=0))[0] for x, r in clumps]
    response = SharedTableResponse(table_dir, np.concatenate([r for _, r in clumps]), f)
    per_pascal = response.query(np.concatenate(pressures))[:, 0] / np.concatenate(pressures)
    omega, phases, first = 2 * np.pi * f, [], 0
    for (x, r), pressure in zip(clumps, pressures):
        chi = per_pascal[first:first + len(r)]
        first += len(r)
        matrix, columns = np.empty((len(r), len(r)), complex), np.arange(len(r))
        for rows in np.array_split(columns, -(-len(r) ** 2 // VALUES_AT_ONCE)):
            distance = np.linalg.norm(x[rows, None] - x[None], axis=2)
            d = np.where(distance > 0, distance, 1.0)
            kernel = np.where(distance > 0, WATER_DENSITY_KG_M3 * omega**2 * np.exp(-1j * omega / WATER_SOUND_SPEED_M_S * d) / (4 * np.pi * d), 0.0)
            matrix[rows] = (rows[:, None] == columns) + chi[rows, None] * kernel
        u = np.linalg.solve(matrix, chi * pressure)
        phases.append(np.angle(u * np.conj(u.sum())))
    return phases


def in_step_compact(x, phase, groups, s, seed):
    """把一个团的泡分成 groups 组："挨得近、振动同拍"的泡在一组，而且一组不许伸得太远。

    做法：按位置做 k-means 得到初始分组；然后反复让每个泡改投"位置 + 相位"最像的那一组，
    但只能投中心离它不超过 group_cap_m 的组（没有这么近的组时投最近的）。返回每个泡的组号。
    """
    if groups == 1:
        return np.zeros(len(x), dtype=np.int64)
    place = x / s["group_scale_m"]
    features = np.hstack([place, s["phase_weight"] * np.column_stack([np.cos(phase), np.sin(phase)])])
    labels = kmeans2(place, groups, seed=seed, minit="++")[1]
    for _ in range(300):
        kept = np.unique(labels)
        centres = np.array([features[labels == g].mean(axis=0) for g in kept])
        apart = np.linalg.norm(place[:, None] - centres[None, :, :3], axis=2)
        cost = np.where(apart <= s["group_cap_m"] / s["group_scale_m"], np.linalg.norm(features[:, None] - centres[None], axis=2), np.inf)
        moved = kept[np.where(np.isfinite(cost).any(axis=1), cost.argmin(axis=1), apart.argmin(axis=1))]
        if np.array_equal(moved, labels):
            break
        labels = moved
    return np.unique(labels, return_inverse=True)[1]


def separate(centres, sizes, top_m, gap_m):
    """把互相重叠的粒子沿连心线推开、把顶到通道顶的粒子往下挪，直到都不重叠。每一对各让一半。"""
    x = centres.copy()
    first, second = np.triu_indices(len(x), 1)
    reach = sizes[first] + sizes[second] + gap_m
    while True:
        x[:, 2] = np.minimum(x[:, 2], top_m - sizes)
        distance = np.linalg.norm(x[second] - x[first], axis=1)
        short = np.flatnonzero(distance < reach - 0.5 * gap_m)
        if len(short) == 0:
            return x
        for k in short:
            delta = x[second[k]] - x[first[k]]
            distance = np.linalg.norm(delta)
            push = 0.5 * (reach[k] - distance) * delta / distance
            x[first[k]] -= push
            x[second[k]] += push


def touching_pairs(x, r, range_m):
    """表面相距不到 range_m 的成对编号（i < j，按 i、再按 j 从小到大排）。
    先用空间索引找出中心离得够近、有可能碰着的那些对，再逐对照原来的式子判断；不把全部的对都列出来（上万个泡时有几千万对）。"""
    first, second = cKDTree(x).query_pairs(1.001 * (2 * r.max() + range_m), output_type="ndarray").T
    order = np.lexsort((second, first))
    first, second = first[order], second[order]
    near = np.linalg.norm(x[second] - x[first], axis=1) - r[first] - r[second] < range_m
    return first[near], second[near]


def make_start(seed, policy, cfg, stem, view_centre_y_m, simulator_root, table_dir):
    """一条运行的起始状态。

    返回 (start, record)。start 里是数组：
        positions_m, radii_m          粒子（一组泡一个）的位置和接触半径
        clump                         每个粒子属于第几个团（大团在前）
        member_group, member_radii_m, member_positions_m, member_clump
                                      每个泡属于哪个粒子、它的半径、位置、属于第几个团
    record 里是这个起始状态的几个数（团数、泡数、粒子数、粘力）。
    """
    clumps, record = draw_clumps(seed, policy, cfg, stem, view_centre_y_m)
    return particles_of(clumps, record, seed, policy, cfg, stem, simulator_root, table_dir)


def particles_of(clumps, record, seed, policy, cfg, stem, simulator_root, table_dir):
    """把摆好位置的泡泡团分组，一组泡变成一个粒子。clumps：[(泡的位置, 泡的半径), ...]（draw_clumps 给的那种清单，
    也可以是别处摆好的，比如 planner/size.py 的单个大团）；record：这些团的几个数，原样带进返回的 record。
    返回同 make_start。"""
    s = cfg["start"]
    phases = trial_phases(clumps, cfg, simulator_root, table_dir)
    top = stem["half_depth_m"] - s["ceiling_gap_m"]
    adhesion_range_m = policy["adhesion"]["range_m"]
    parts = dict(positions_m=[], radii_m=[], clump=[], member_group=[], member_radii_m=[], member_positions_m=[], member_clump=[])
    particles = bubble_pairs_between_groups = particle_pairs = 0
    for k, ((x, r), phase) in enumerate(zip(clumps, phases)):
        labels = in_step_compact(x, phase, max(1, round(len(r) / s["bubbles_per_group"])), s, seed)
        volume = np.bincount(labels, weights=r**3)
        centres = np.stack([np.bincount(labels, weights=r**3 * x[:, axis]) / volume for axis in range(3)], axis=1)
        sizes = np.cbrt(volume)
        apart = separate(centres, sizes, top, s["ceiling_gap_m"])
        first, second = touching_pairs(x, r, adhesion_range_m)
        bubble_pairs_between_groups += int(np.count_nonzero(labels[first] != labels[second]))
        particle_pairs += len(touching_pairs(apart, sizes, adhesion_range_m)[0])
        parts["positions_m"].append(apart)
        parts["radii_m"].append(sizes)
        parts["clump"].append(np.full(len(sizes), k))
        parts["member_group"].append(labels + particles)
        parts["member_radii_m"].append(r)
        parts["member_positions_m"].append(x)
        parts["member_clump"].append(np.full(len(r), k))
        particles += len(sizes)
    start = {key: np.concatenate(value) for key, value in parts.items()}
    # 粒子之间的粘力：每单位"切开的面"上的拉力与逐泡时相同
    adhesion_N = s["adhesion_per_bubble_pair_N"] * bubble_pairs_between_groups / max(particle_pairs, 1)
    record.update(bubbles=len(start["member_radii_m"]), particles=particles, adhesion_force_N=adhesion_N,
                  bubble_pairs_between_groups=bubble_pairs_between_groups, touching_particle_pairs=particle_pairs)
    return start, record
