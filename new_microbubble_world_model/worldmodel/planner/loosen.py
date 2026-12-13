"""在已有的数据里找“把压实的团重新弄松、又不把它吹散”的旋钮。不算新的仿真，只把已经存下来的粒子位置重新量一遍。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；每份活只用一个线程，命令前面先定好 OPENBLAS_NUM_THREADS=1 等）：
    python -m worldmodel.planner.loosen measure DATA_DIR OUT_DIR WORKERS [TEST_DIR ...]   量（OUT_DIR 必须是新文件夹；同时算 WORKERS 份）
    python -m worldmodel.planner.loosen search OUT_DIR                                      找（读 measure 写的表）
DATA_DIR：正式的那一批样本（512 条运行）。TEST_DIR：从这批样本的起点出发的那几个测试的文件夹（“只开一对喇叭”“保持”“音调跟着团走”
“拉 + 四面压”“声阱的形状”；都有 PLANS.npz、PLANS.json 和 executions/…/outcome.npz）。

为什么要做：
    “声阱的形状”测试里，线形、点形声阱每压一下，团里的粒子就挨得更近；每个粒子挨到 5.7–6 个邻居以后团就捏不动了。
    想在长条和圆盘之间来回变，缺一组能把压实的团重新弄松的旋钮，并且弄松的时候不能把团吹散。
    已有的数据里旋钮是随机抽的（正式那批）或者按规则定的（几个测试），先看这些里面有没有出现过这样的事。

怎么量（两种数据用同一套量法，state）：
    挨着         两个粒子（一个粒子 = 一组 16 个泡）表面相隔不到 TOUCH_GAP_UM 算挨着。每个粒子挨着几个 = 团里各粒子的平均（越小越松）
    最大的一块   挨着的粒子连成一块；最大的一块里的泡占全团的几成（1 = 整团连在一起）
    直径、厚度   团的粒子位置的标准差 × 2√5（均匀的球这样算出来就是直径）：从上往下看的（两个水平方向一起算）、上下方向的
    正式那批     每条运行的每一步、相机画面里每个够大的团（这一步开始那一刻落在它轮廓里的粒子不少于 PARTICLES_MIN 个）各一行：
                 同一群粒子在这一步开始、结束两个时刻各量一次；再记这一步的旋钮（音调、开了几片、这群粒子所在处的声压幅值），
                 和结束那一刻相机怎么看这群粒子（最大的那一个团里有它们的几成泡、那个团里混进了几成别的泡）
    几个测试     每一次计算里主要的团（起点那一刻在它里面的粒子），在每一步开始那一刻和走完那一刻各量一次

measure 写出 OUT_DIR/LOOSEN.npz：
    batch_<名字>（行）          正式那批，一行 = 一步里的一个团：
        seed, step, cluster        哪条运行、第几步、相机给这个团的编号
        particles, bubbles         这群粒子有几个、一共代表几个泡
        at_edge                    这一步开始那一刻这个团碰到了画面的边（它在画面外面可能还有一截）
        tone_Hz, plates_on, stem_peak_Pa   这一步的音调、开了几片喇叭、竖通道里最大的声压
        on_cluster_Pa              这一步的旋钮下，这群粒子所在处的声压幅值按泡数平均；on_cluster_low_Pa、on_cluster_high_Pa = 其中最小、最大的
        gap_to_others_um           这一步开始那一刻，这群粒子离别的粒子最近有多远（表面到表面）
        moved_um                   这一步里这群粒子的中心在水平方向上挪了多远
        camera_share               结束那一刻相机画面里装着这群粒子最多的那个团，装了它们的几成泡（1 = 相机看还是完整的一个团）
        camera_foreign             那个团里不属于这群粒子的泡占几成（大于 0 = 和别的团并到一起了；这群粒子都不在画面里时是 NaN）
        touching, largest, joined, diameter_um, thickness_um   STATE 那几个数（行 × 2：这一步开始、结束）
    tests                         每个测试的文件夹名
    test<第几个>_<STATE 的名字>（起点 × 组 × 时刻）   那个测试每一次计算里主要的团的那个数；时刻 = 每一步开始那一刻，最后一个 = 走完；
                                  没算到的是 NaN。组的顺序同那个测试 PLANS.json 的 groups
measure 另写 OUT_DIR/LOOSEN.json：设置、行数、用时。

怎么找（search；数都在本文件开头的常数里）：
    只看干净的行    团没有碰到画面的边，这一步开始、结束时都没有别的粒子挨上它，结束时相机里装着它的那个团没有混进别的泡
    压实的          这一步开始时每个粒子挨着不少于 COMPACT_MIN 个
    波峰压在团上    团上的声压幅值不小于 CREST_MIN_PA
    变松了          这一步里每个粒子少挨了不少于 LOOSER 个
    没散            结束时相机画面里最大的那个团还装着这群粒子不少于 WHOLE 的泡
    然后把“压实的、波峰压在团上”的那些步按音调、团的直径、音调 × 直径分格子，数每一格里“变松了又没散”“散了”各占几成。
    合适的一段（band）= 音调 × 直径的那些格子里，“变松了又没散”不少于 BAND_LOOSER_MIN、“散了”不多于 BAND_NOT_WHOLE_MAX 的格子。
search 写出 OUT_DIR/FOUND.json：
    rows                      各种行各有多少
    tone_bins_MHz, diameter_classes_um, by_tone_and_diameter   每个直径档 × 每一格音调（挨着的 TONES_PER_BIN 个音调并成一格）的统计
    product_bins_MHz_um, by_product, by_product_and_diameter    按音调 × 直径分格子的统计（全部直径一起、每个直径档各自）
    band_MHz_um               合适的一段
    in_band, in_band_by_diameter, in_band_by_pressure            合适的一段里：一步下来变了多少、变松以后是什么样、按直径档分、按团上的声压分
    next_step                 在合适的一段里变松了又没散的团，下一步（同一条运行、相机还给它同一个编号、粒子数没变）在各种旋钮下又怎么变。
                              kinds 的第一种 = 下一步团上几乎没有声音，其余 = 下一步波峰压在团上、按下一步的音调 × 直径分档（product_MHz_um）；
                              neighbours_before_loosening、neighbours_before、neighbours_after = 这些团变松那一步之前、下一步之前、下一步之后
                              每个粒子挨着几个
    tests                     每个测试里每一种旋钮（组名去掉方向）：整次计算下来每个粒子少挨了几个、直径变了多少、相机最后看见几个团；
                              per_start = 每个起点各自的（几个方向的中位数、最小、最大）
"""

import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from ..datagen import camera, helmet
from . import pairs

HERE = Path(__file__).resolve().parents[2]
TOUCH_GAP_UM = 0.5                 # 两个粒子表面相隔不到这么多算挨着（粘力的作用范围是 0.2 微米）
PARTICLES_MIN = 10                 # 正式那批里，粒子少于这么多个的团不量（太小的团“每个粒子挨着几个”没有意义）
DIAMETER = 2 * np.sqrt(5)          # 均匀的球：直径 = 一个方向上位置的标准差 × 2√5
STATE = ("touching", "largest", "joined", "diameter_um", "thickness_um")
COMPACT_MIN = 5.5                  # 每个粒子挨着不少于这么多个算压实的（“声阱的形状”测试里挨到 5.7–6 个就捏不动了）
LOOSER = 1.0                       # 一步里每个粒子少挨了不少于这么多个算变松了
WHOLE = 0.95                       # 结束时相机里最大的那个团还装着这群粒子不少于这么多成的泡算没散
CREST_MIN_PA = 6000.0              # 团上的声压幅值不小于这么多算波峰压在团上（一片喇叭开到最大时对准点处是 6000 Pa）
QUIET_MAX_PA = 3000.0              # 团上的声压幅值小于这么多算团上几乎没有声音（只在 next_step 里用）
TONES_PER_BIN = 3                  # 按音调分格子时挨着的几个音调并成一格
DIAMETERS_UM = (20.0, 28.0, 36.0, 46.0, 58.0, np.inf)        # 按这一步开始时从上往下看的直径分档
PRODUCT_STEP, PRODUCT_TOP = 3.0, 90.0                        # 音调（MHz）× 直径（微米）每隔这么多一格，到这么多为止
BAND_LOOSER_MIN, BAND_NOT_WHOLE_MAX = 0.7, 0.05              # 合适的一段：“变松了又没散”不少于、“散了”不多于这么多
NEXT_PRODUCTS = (0.0, 20.0, 36.0, 48.0, 60.0, np.inf)        # next_step 里下一步的旋钮按音调 × 直径分的档
PERCENTILES = (10, 25, 50, 75, 90)


def surface_gaps(positions_um, radii_um):
    """每两个粒子表面相隔多远（微米；粒子 × 粒子，负的 = 压进去了）。"""
    return cdist(positions_um, positions_um) - radii_um[:, None] - radii_um[None]


def packing(gap_um, inside, bubbles):
    """这一刻一个团有多紧、连成几块。gap_um：surface_gaps 给的；inside：哪些粒子在这个团里；bubbles：每个粒子代表几个泡。
    返回 (团里每个粒子平均挨着几个团里的粒子, 最大的一块里的泡占全团的几成, 团外面有几个粒子挨上了团)。"""
    touch = gap_um < TOUCH_GAP_UM
    np.fill_diagonal(touch, False)
    within = touch[np.ix_(inside, inside)]
    label = connected_components(csr_matrix(within), directed=False)[1]
    in_piece = np.bincount(label, weights=bubbles[inside])
    return within.sum(axis=1).mean(), in_piece.max() / in_piece.sum(), int(touch[np.ix_(~inside, inside)].any(axis=1).sum())


def state(positions_um, gap_um, inside, bubbles):
    """这一刻一个团的 STATE 那几个数：每个粒子平均挨着几个、最大的一块占几成、外面挨上来几个粒子、从上往下看的直径、上下方向的厚度（微米）。"""
    weights = bubbles[inside] / bubbles[inside].sum()
    variance = weights @ (positions_um[inside] - weights @ positions_um[inside]) ** 2
    return *packing(gap_um, inside, bubbles), DIAMETER * np.sqrt(variance[:2].mean()), DIAMETER * np.sqrt(variance[2])


def batch_run(folder):
    """正式那批的一条运行：每一步里每个够大的团各一行（见本文件开头）。返回 [{列名: 数}, ...]。"""
    record = json.loads((folder / "RUN.json").read_text())
    cfg = record["config"]
    sim = cfg["simulation"]
    per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]       # 一步存了几张
    knobs, objects, start = (dict(np.load(folder / f"{name}.npz")) for name in ("knobs", "objects", "start"))
    positions_um = np.load(folder / "trajectory.npz")["positions_m"].astype(float) * 1e6
    radii_um = start["radii_m"] * 1e6
    bubbles = np.bincount(start["member_group"], minlength=len(radii_um))
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    at_edge = {(int(frame), int(ident)): bool(edge) for frame, ident, edge in zip(objects["frame"], objects["id"], objects["at_edge"])}

    def moment(n):
        """第 n 步开始那一刻：粒子的位置、每两个粒子表面相隔多远、每个粒子在相机画面里属于哪个团（0 = 不属于任何一个）。"""
        frame = n * per_step
        return (positions_um[frame], surface_gaps(positions_um[frame], radii_um),
                camera.owners(positions_um[frame] * 1e-6, record["view_centre_y_m"], cfg["camera"], camera.stored_outlines(objects, frame)))

    rows, after = [], moment(0)
    for n in range(record["steps_done"]):
        before, after = after, moment(n + 1)
        # 这一步的旋钮下每个粒子所在处的声压幅值（16 片各自的声压按强弱、先后加起来）
        tone = knobs["tone_Hz"][n]
        source = helmet.sound_source(discs, tone, "cpu", None)
        wave = knobs["amplitude_Pa_eq"][n] * np.exp(1j * knobs["timing_rad"][n])
        pressure = np.abs(wave @ source.evaluate(before[0] * 1e-6, source.quadrature_order(tone))[0])
        for cluster in np.unique(before[2]):
            inside = before[2] == cluster
            if cluster == 0 or inside.sum() < PARTICLES_MIN:
                continue
            weights = bubbles[inside] / bubbles[inside].sum()
            # 结束那一刻相机画面里装着这群粒子最多的那个团
            owned = np.bincount(after[2][inside], weights=bubbles[inside])
            owned[0] = 0.0                                   # 不在任何一个团的轮廓里的泡不算
            piece = owned.argmax()
            in_piece = after[2] == piece
            to_others = before[1][np.ix_(inside, ~inside)]
            row = dict(seed=record["seed"], step=n, cluster=cluster, particles=inside.sum(), bubbles=bubbles[inside].sum(),
                       at_edge=at_edge[n * per_step, int(cluster)], tone_Hz=tone, plates_on=knobs["on"][n].sum(),
                       stem_peak_Pa=knobs["stem_peak_Pa"][n], on_cluster_Pa=weights @ pressure[inside],
                       on_cluster_low_Pa=pressure[inside].min(), on_cluster_high_Pa=pressure[inside].max(),
                       gap_to_others_um=to_others.min() if to_others.size else np.inf,
                       moved_um=np.linalg.norm(weights @ (after[0][inside, :2] - before[0][inside, :2])),
                       camera_share=owned[piece] / bubbles[inside].sum(),
                       camera_foreign=bubbles[in_piece & ~inside].sum() / bubbles[in_piece].sum() if owned[piece] else np.nan)
            ends = [state(positions, gap, inside, bubbles) for positions, gap, _ in (before, after)]
            rows.append(dict(row, **{name: [ends[0][k], ends[1][k]] for k, name in enumerate(STATE)}))
    return rows


def test_case(job):
    """一个测试的一个起点：每一组的那一次计算里，主要的团在每一步开始那一刻和走完那一刻的 STATE（见本文件开头）。
    返回 [每一组的 (时刻 × STATE 的个数), ...]；这一组没有算的是空的。"""
    data_dir, test_dir, case = job
    plans, groups = np.load(test_dir / "PLANS.npz"), json.loads((test_dir / "PLANS.json").read_text())["groups"]
    folder = data_dir / "runs" / f"run_{plans['seed'][case]:06d}"
    cfg = json.loads((folder / "RUN.json").read_text())["config"]
    per_step = round(cfg["knobs"]["step_s"] / cfg["simulation"]["fixed_step_s"]) // int(plans["save_every_steps"])   # 一步存了几个时刻
    _, inside, bubbles = pairs.main_members(folder, int(plans["step"][case]), plans["main_id"][case])
    radii_um = np.load(folder / "start.npz")["radii_m"] * 1e6
    out = []
    for group in groups:
        path = test_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz"
        moved = np.load(path)["dense_positions_m"][::per_step].astype(float) * 1e6 if path.exists() else []
        out.append(np.array([state(positions, surface_gaps(positions, radii_um), inside, bubbles) for positions in moved]).reshape(-1, len(STATE)))
    return out


def measure(data_dir, out_dir, workers, *test_dirs):
    data_dir, out_dir, test_dirs = Path(data_dir), Path(out_dir), [Path(test) for test in test_dirs]
    out_dir.mkdir(parents=True)
    began = time.perf_counter()
    cases = [len(np.load(test / "PLANS.npz")["row"]) for test in test_dirs]
    jobs = [(data_dir, test, case) for test, count in zip(test_dirs, cases) for case in range(count)]
    with multiprocessing.get_context("spawn").Pool(int(workers)) as pool:
        rows = [row for run in pool.map(batch_run, sorted(data_dir.glob("runs/run_*")), chunksize=1) for row in run]
        measured = pool.map(test_case, jobs, chunksize=1)
    table = {f"batch_{name}": np.array([row[name] for row in rows]) for name in rows[0]}
    table["tests"] = np.array([test.name for test in test_dirs])
    for t, count in enumerate(cases):
        mine, measured = measured[:count], measured[count:]                       # 这个测试的各起点：起点 × 组 ×（时刻 × STATE）
        moments = max(len(one) for case in mine for one in case)
        values = np.full((count, len(mine[0]), moments, len(STATE)), np.nan)
        for c, case in enumerate(mine):
            for g, one in enumerate(case):
                values[c, g, :len(one)] = one
        table.update({f"test{t}_{name}": values[..., k] for k, name in enumerate(STATE)})
    np.savez_compressed(out_dir / "LOOSEN.npz", **table)
    record = dict(data_dir=str(data_dir), tests=[str(test) for test in test_dirs], touch_gap_um=TOUCH_GAP_UM, particles_min=PARTICLES_MIN,
                  batch_rows=len(rows), batch_runs=int(len(np.unique(table["batch_seed"]))),
                  test_runs={test.name: int(np.isfinite(table[f"test{t}_touching"][..., 0]).sum()) for t, test in enumerate(test_dirs)},
                  seconds=time.perf_counter() - began)
    (out_dir / "LOOSEN.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print("measured", len(rows), "rows of", record["batch_runs"], "runs;", record["test_runs"], f"{record['seconds']:.0f} s")


def spread_of(values):
    """一组数的个数和 PERCENTILES 那几个分位数。"""
    return dict(n=int(len(values)), percentiles=[float(v) for v in np.percentile(values, PERCENTILES)] if len(values) else None)


def tally(rows, change, growth, whole):
    """一批行的统计：有几步，变松了又没散、变松了、散了各占百分之几，每个粒子挨着的个数平均变了多少、中位数变了多少，直径的中位数变了百分之几。
    rows：哪些行；change、growth、whole：每一行挨着的个数变了多少、直径变了百分之几、没散。"""
    if not rows.any():
        return dict(steps=0)
    looser = change[rows] <= -LOOSER
    return dict(steps=int(rows.sum()), looser_and_whole_percent=float(100 * np.mean(looser & whole[rows])), looser_percent=float(100 * looser.mean()),
                not_whole_percent=float(100 * np.mean(~whole[rows])), neighbours_change_mean=float(change[rows].mean()),
                neighbours_change_median=float(np.median(change[rows])), diameter_growth_median_percent=float(np.median(growth[rows])))


def test_kinds(test_dir, touching, diameter, largest):
    """一个测试里每一种旋钮（组名去掉最前面的方向）整次计算下来的变化。touching、diameter、largest：起点 × 组 × 时刻。"""
    plans, executed = np.load(test_dir / "PLANS.npz"), np.load(test_dir / "EXECUTED.npz")
    groups = json.loads((test_dir / "PLANS.json").read_text())["groups"]
    reached = np.isfinite(touching).sum(axis=2)                                    # 每一次算到了第几个时刻
    done = np.stack([executed[f"{group}_done"] for group in groups], axis=1) & (reached > 1)
    last = np.maximum(reached - 1, 0)[..., None]
    end = lambda values: np.take_along_axis(values, last, axis=2)[..., 0]          # 每一次算到的最后一个时刻的值
    change, growth = end(touching) - touching[..., 0], 100 * np.log(end(diameter) / diameter[..., 0])
    # 相机画面里由主要的团变来的团有几个（同 pairs.measure 的 pieces）
    pieces = np.stack([(executed[f"{group}_after_mask"] & (executed[f"{group}_after_from"][:, :, 0] > 0)).sum(axis=1) for group in groups], axis=1)
    kind_of = np.array([group.split("_", 1)[-1] for group in groups])
    out = {}
    for kind in dict.fromkeys(kind_of):
        mine = kind_of == kind
        ok = done[:, mine]
        row = dict(runs=int(ok.sum()), steps_per_run=int(touching.shape[2] - 1), neighbours_change=spread_of(change[:, mine][ok]),
                   runs_looser_percent=float(100 * np.mean(change[:, mine][ok] <= -LOOSER)), diameter_growth_percent=spread_of(growth[:, mine][ok]),
                   largest_piece_at_end=spread_of(end(largest)[:, mine][ok]),
                   camera_one_piece_percent=float(100 * np.mean(pieces[:, mine][ok] == 1)), per_start=[])
        if "group_tone_Hz" in plans.files:
            row["tone_MHz"] = float(plans["group_tone_Hz"][mine][0] / 1e6)
        for case in np.flatnonzero(ok.any(axis=1)):
            own = ok[case]
            row["per_start"].append(dict(start=int(case), seed=int(plans["seed"][case]), step=int(plans["step"][case]),
                                         diameter_at_start_um=float(diameter[case, 0, 0]), touching_at_start=float(touching[case, 0, 0]),
                                         neighbours_change_median_min_max=[float(f(change[case, mine][own])) for f in (np.median, np.min, np.max)],
                                         diameter_growth_median_percent=float(np.median(growth[case, mine][own])),
                                         camera_one_piece=int((pieces[case, mine][own] == 1).sum()), runs=int(own.sum())))
        out[kind] = row
    return out


def search(out_dir):
    out_dir = Path(out_dir)
    table, record = np.load(out_dir / "LOOSEN.npz"), json.loads((out_dir / "LOOSEN.json").read_text())
    batch = {name[len("batch_"):]: table[name] for name in table.files if name.startswith("batch_")}
    before, after = batch["touching"].T
    change = after - before                                                         # 每个粒子挨着的个数这一步变了多少
    growth = 100 * np.log(batch["diameter_um"][:, 1] / batch["diameter_um"][:, 0])  # 直径这一步变了百分之几
    thicker = 100 * np.log(batch["thickness_um"][:, 1] / batch["thickness_um"][:, 0])
    diameter, tone_MHz = batch["diameter_um"][:, 0], batch["tone_Hz"] / 1e6
    product = tone_MHz * diameter
    whole = batch["camera_share"] >= WHOLE
    clean = ~batch["at_edge"] & (batch["joined"] == 0).all(axis=1) & (batch["camera_foreign"] == 0)
    compact = clean & (before >= COMPACT_MIN)
    crest = compact & (batch["on_cluster_Pa"] >= CREST_MIN_PA)
    count = lambda rows: tally(rows, change, growth, whole)

    # 按音调、按直径、按音调 × 直径分格子
    tones = np.unique(tone_MHz)
    tone_bin = np.searchsorted(tones, tone_MHz) // TONES_PER_BIN
    tone_bins = [[float(tones[k]), float(tones[min(k + TONES_PER_BIN, len(tones)) - 1])] for k in range(0, len(tones), TONES_PER_BIN)]
    classes = list(zip(DIAMETERS_UM[:-1], DIAMETERS_UM[1:]))
    in_class = [(diameter >= low) & (diameter < high) for low, high in classes]
    edges = np.arange(0.0, PRODUCT_TOP + PRODUCT_STEP / 2, PRODUCT_STEP)
    product_bin = np.floor(product / PRODUCT_STEP).astype(int)                      # 超过 PRODUCT_TOP 的不在任何一格里
    by_product = [count(crest & (product_bin == k)) for k in range(len(edges) - 1)]
    fits = [row["steps"] > 0 and row["looser_and_whole_percent"] >= 100 * BAND_LOOSER_MIN and row["not_whole_percent"] <= 100 * BAND_NOT_WHOLE_MAX
            for row in by_product]
    band = [float(edges[np.flatnonzero(fits)[0]]), float(edges[np.flatnonzero(fits)[-1] + 1])]
    in_band = crest & (product >= band[0]) & (product < band[1])
    found = in_band & (change <= -LOOSER) & whole                                   # 在合适的一段里变松了又没散的那些步

    # 下一步：同一条运行、相机给的编号没变、粒子数没变
    row_of = {key: k for k, key in enumerate(zip(batch["seed"], batch["step"], batch["cluster"]))}
    following = np.array([row_of.get((seed, step + 1, cluster), -1) for seed, step, cluster in zip(batch["seed"], batch["step"], batch["cluster"])])
    events = np.flatnonzero(found & (following >= 0))
    events = events[batch["particles"][following[events]] == batch["particles"][events]]
    then, earlier = np.zeros(len(before), bool), np.zeros(len(before), int)
    then[following[events]] = True                                                  # 紧跟在这样的一步后面的那些行
    earlier[following[events]] = events                                             # 它们各自跟在哪一行后面
    loud = batch["on_cluster_Pa"] >= CREST_MIN_PA
    kinds = [(dict(sound="almost none", product_MHz_um=None), then & (batch["on_cluster_Pa"] < QUIET_MAX_PA))]
    for low, high in zip(NEXT_PRODUCTS[:-1], NEXT_PRODUCTS[1:]):
        kinds.append((dict(sound="crest", product_MHz_um=[low, high if np.isfinite(high) else None]), then & loud & (product >= low) & (product < high)))

    tests = {}
    for t, test in enumerate(record["tests"]):
        tests[Path(test).name] = test_kinds(Path(test), *(table[f"test{t}_{name}"] for name in ("touching", "diameter_um", "largest")))

    result = dict(
        settings=dict(compact_min=COMPACT_MIN, looser=LOOSER, whole=WHOLE, crest_min_Pa=CREST_MIN_PA, quiet_max_Pa=QUIET_MAX_PA,
                      band_looser_min=BAND_LOOSER_MIN, band_not_whole_max=BAND_NOT_WHOLE_MAX, touch_gap_um=record["touch_gap_um"],
                      particles_min=record["particles_min"]),
        rows=dict(all=int(len(before)), runs=record["batch_runs"], clean=int(clean.sum()), compact=int(compact.sum()),
                  compact_with_crest=int(crest.sum()), neighbours_at_start_all=spread_of(before), all_compact=count(compact),
                  all_compact_with_crest=count(crest), compact_without_crest=count(compact & ~crest)),
        tone_bins_MHz=tone_bins, diameter_classes_um=[[low, high if np.isfinite(high) else None] for low, high in classes],
        by_tone_and_diameter=[[count(crest & inside & (tone_bin == k)) for k in range(len(tone_bins))] for inside in in_class],
        product_bins_MHz_um=[[float(low), float(high)] for low, high in zip(edges[:-1], edges[1:])], by_product=by_product,
        by_product_and_diameter=[[count(crest & inside & (product_bin == k)) for k in range(len(edges) - 1)] for inside in in_class],
        band_MHz_um=band,
        in_band=dict(count(in_band), found=int(found.sum()), neighbours_change=spread_of(change[in_band]), neighbours_after=spread_of(after[in_band]),
                     found_neighbours_before=spread_of(before[found]), found_neighbours_after=spread_of(after[found]),
                     found_diameter_growth_percent=spread_of(growth[found]), found_thickness_growth_percent=spread_of(thicker[found]),
                     found_largest_piece_after=spread_of(batch["largest"][found, 1]), found_centre_moved_um=spread_of(batch["moved_um"][found]),
                     found_tone_MHz=spread_of(tone_MHz[found]), found_on_cluster_kPa=spread_of(batch["on_cluster_Pa"][found] / 1e3),
                     found_runs=int(len(np.unique(batch["seed"][found])))),
        in_band_by_diameter=[count(in_band & inside) for inside in in_class],
        in_band_by_pressure=[dict(count(compact & (product >= band[0]) & (product < band[1]) & (batch["on_cluster_Pa"] >= 1e3 * low)
                                        & (batch["on_cluster_Pa"] < 1e3 * high)), on_cluster_kPa=[low, high])
                             for low, high in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 15), (15, 30))],
        next_step=dict(events=int(len(events)),
                       kinds=[dict(kind, **count(rows), neighbours_before_loosening=spread_of(before[earlier[rows]]),
                                   neighbours_before=spread_of(before[rows]), neighbours_after=spread_of(after[rows]),
                                   diameter_growth_percent=spread_of(growth[rows])) for kind, rows in kinds]),
        tests=tests,
        use="一行 = 正式那批里一步里的一个团。steps = 这一格里有几步；looser_and_whole_percent = 变松了又没散的占百分之几；not_whole_percent = 散了的；"
            "neighbours_change = 每个粒子挨着的个数这一步变了多少（负 = 变松）；diameter_growth = 100 × ln（结束时的直径 ÷ 开始时的）。"
            f"带 percentiles 的是第 {PERCENTILES} 百分位。found = 在合适的一段里变松了又没散的那些步。"
            "tests 里的变化是整次计算（steps_per_run 步）从起点到走完的变化，不是一步的。")
    (out_dir / "FOUND.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print("band", band, "MHz·µm;", result["in_band"]["steps"], "steps in it,", result["in_band"]["found"], "looser and whole")


if __name__ == "__main__":
    dict(measure=measure, search=search)[sys.argv[1]](*sys.argv[2:])
