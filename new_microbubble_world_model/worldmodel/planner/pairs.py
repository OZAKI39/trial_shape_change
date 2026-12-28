"""只开一对相对的喇叭的测试：同一个起点，换方向、音调、先后，各让仿真器算一步，看主要的团的形状跟不跟着这一对喇叭的方向走。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.pairs plan PAIR_JSON SITE_JSON DATA_DIR OUT_DIR    出题：挑起点，定每一组旋钮（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.execute SITE_JSON DATA_DIR OUT_DIR WORKERS          照每一组旋钮各算一步（规划程序测试用的同一个执行程序）
    python -m worldmodel.planner.pairs measure DATA_DIR OUT_DIR                      量：主要的团在这一步里每一个时刻的位置和形状
    python -m worldmodel.planner.pairs hold HOLD_JSON SITE_JSON DATA_DIR TEST_DIR SPECTRUM_DIR OUT_DIR
                                                                                     出"保持"测试的题（见下；之后同样用 execute、measure）

为什么这样出题（数都在 configs/pair_test.json）：
    造样本时 16 片喇叭随机开，声音地图的样子每一步都不同，看不出"旋钮往哪边拧，团就往哪边变"。这里每一组旋钮只开一对
    相对的喇叭（第 k 片和第 k + 8 片），两片的声音迎面相遇，在通道里排成一排条纹，条纹垂直于这两片的连线。8 对喇叭 = 8 个方向。
    两片的先后调成让条纹的波峰（crest）或者波谷（trough）正好压在主要的团的中心：这两种情况下团受到的整体推力都接近 0，
    剩下的只有"沿两片的连线挤它或者拉它"。如果变形是可控的，团变扁的方向就应该跟着这一对喇叭的方向转。
    另有一组 off（声音全关），看不加声音时团自己变多少。

plan 写出 OUT_DIR/PLANS.npz（第一维是起点；execute.py 认的那几项和规划程序测试的一样）和 PLANS.json：
    row, seed, step            这个起点是 dataset_main_clump.npz 的第几行、哪条运行、第几步
    size                       主要的团按长轴分的档（0 小、1 中、2 大）
    main_id                    主要的团在那张画面里的编号（跟踪程序给的）
    centre_m                   主要的团的中心（它里面的泡的平均位置，仿真器的坐标：横、沿、高）
    save_every_steps           仿真器每隔几个小步存一次位置
    pair_axis                  8 对喇叭的连线在通道平面里的方向（单位向量：横、沿）
    group_pair, group_tone_Hz, group_trough   每一组旋钮是第几对喇叭、什么音调、先后是波峰（0）还是波谷（1）；off 那一组都记 −1
    <组>_tone_Hz, _strength, _timing_rad, _amplitude_Pa_eq, _stem_peak_Pa    这一组旋钮
    <组>_centre_Pa             这一组旋钮在主要的团的中心的声压
"保持"测试（hold；数都在 configs/hold_test.json）：plan 挑的那些起点（TEST_DIR），波谷压在团上，音调按团来定：
    每个团自己的跷跷板频率（spectrum.py 的结果，SPECTRUM_DIR）乘以几个倍数；同一组旋钮连着保持几步（PLANS.npz 的 steps），
    execute.py 把这几步当成一长步来算。看团能不能顺着连线被拉成长条。PLANS.npz 和 plan 的一样，另有：
    steps                      保持几步
    own_dipole_Hz              每个起点自己的跷跷板频率
    group_ratio                每一组旋钮的音调是它的几倍（off 记 −1）；这时每一组的 <组>_tone_Hz 各个起点不一样，没有 group_tone_Hz
measure 写出 OUT_DIR/MEASURED.npz（第一维是起点，第二维是组，顺序同 PLANS.json 的 groups）：
    done                       这一步有没有算完（没算完 = 有粒子走到了有壁那一段的外面，仿真器停下；不一定是主要的团里的粒子）
    reached_s                  算到了什么时刻（算完的 = 最后一个时刻）
    times_s                    存下来的各个时刻（从这一步开始算起）
    centre_um                  主要的团（起点那一刻在它里面的那些粒子）在每个时刻的中心（时刻 × 2：横、沿）；没算到的时刻是 NaN
    spread_um2                 这些粒子在每个时刻散开的样子（时刻 × 2 × 2：位置的协方差，按每个粒子代表几个泡加权）；没算到的时刻是 NaN
    members, member_bubbles    主要的团有几个粒子、几个泡（起点）
    pieces                     一步以后相机画面里由主要的团变来的团有几个
    camera_before, camera_after   相机画面里主要的团、一步以后由它变来的最大的团的 8 个数（samples.NUMBERS）
"""

import json
import sys
from pathlib import Path

import numpy as np

from ..datagen import camera, chip, helmet

HERE = Path(__file__).resolve().parents[2]
SIZES = ("small", "medium", "large")
TIMINGS = ("crest", "trough")


def pair_axes(discs):
    """相对的喇叭两两一对：[(第 k 片, 第 k + 8 片), ...]，和每一对的连线在通道平面里的方向（单位向量：横、沿）。"""
    half = len(discs) // 2
    flat = np.array([disc["center_local_m"][:2] for disc in discs[:half]])
    return [(k, k + half) for k in range(half)], flat / np.linalg.norm(flat, axis=1, keepdims=True)


def columns(discs):
    """上下两圈的阵列：上圈的各片和它们正下方的那一片 —— (上圈各片的序号, 正下方那一片的序号)。正下方 = 位置只有高度反号的那一片。
    “下圈照抄上圈”的开法用它（datagen/designed.py 的 command；README 第 64.3 节）。"""
    centres = np.array([disc["center_local_m"] for disc in discs])
    upper = np.flatnonzero(centres[:, 2] > 0)
    below = np.array([int(np.linalg.norm(centres - one * [1, 1, -1], axis=1).argmin()) for one in centres[upper]])
    return upper, below


def channel_pairs(axes, zero_line_across):
    """线形声阱按通道的方向定时用哪一对（“改动清单（第三轮）”改动 2）。axes：pair_axes 给的各对连线的方向（横、沿）。
    zero_line_across 为真 = 声压为零的那条线横跨通道（团被沿着通道拉向零线）：连线最顺着竖通道的那一对；否则零线顺着通道
    （团被横着收到零线上）：连线最横着的那一对。16 片的圆环上没有正对着通道的一对，最接近的总是两对，连线各偏 11.25°、一左一右：
    两对都交回（序号小的在前），调用的一方轮流用，平均下来零线正好横跨（或者顺着）通道。"""
    lined_up = np.abs(axes[:, 1 if zero_line_across else 0])
    return [int(k) for k in np.flatnonzero(lined_up > lined_up.max() - 1e-9)]


def pick_starts(data_dir, stem, settings, used=()):
    """按规则挑起点（configs/pair_test.json 的 starts）。返回 (dataset_main_clump.npz 的行号, 每个起点的档, 每档有多少合格的)。
    used：这些运行（seed）不取（别的测试用过的）。long_axis_um 里没写的档不挑。
    settings 里写了 scene_end_margin_um 时再加一条：起点时这条运行的全部粒子
    （不只是主要的团）离有壁那一段的两端都不少于这么远；有粒子走到那一段的尽头仿真器就停下，离尽头近的别的小团常常让整次计算白算。
    这一条只在轮到某个候选时才查（要读它那一步的粒子位置），“每档有多少合格的”不算它。"""
    data = np.load(data_dir / "dataset_main_clump.npz")
    main = data["before"][:, 0]
    along, across, length, width, solidity = main[:, 0], main[:, 1], main[:, 3], main[:, 4], main[:, 7]
    view = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]["camera"]
    view_half_um = view["shape_px"][1] * view["um_per_px"] / 2
    others = np.where(data["before_mask"][:, 1:], data["before_gap_um"][:, 1:], np.inf).min(axis=1)
    fits = ((data["clump"] == 0) & (length / width <= settings["length_over_width_max"]) & (solidity >= settings["solidity_min"])
            & (others >= settings["nearest_clump_um_min"])
            & (stem["half_width_m"] * 1e6 - np.abs(across) - length / 2 >= settings["wall_margin_um"])
            & (along - stem["y_low_m"] * 1e6 >= settings["end_margin_um"]) & (stem["y_high_m"] * 1e6 - along >= settings["end_margin_um"])
            & (view_half_um - np.abs(along - data["view_centre_y_um"]) >= settings["view_margin_um"]))
    particles = {int(seed): json.loads((data_dir / "runs" / f"run_{seed:06d}" / "RUN.json").read_text())["start"]["particles"]
                 for seed in np.unique(data["seed"][fits])}
    fits[fits] = [particles[int(seed)] <= settings["particles_max"] for seed in data["seed"][fits]]
    rng = np.random.default_rng(settings["seed"])
    rows, sizes, fitting, used = [], [], {}, {int(seed) for seed in used}

    def clear_of_ends(row):
        if "scene_end_margin_um" not in settings:
            return True
        along_m = main_members(data_dir / "runs" / f"run_{data['seed'][row]:06d}", int(data["step"][row]), data["before_id"][row, 0])[0][:, 1]
        return min(along_m.min() - stem["y_low_m"], stem["y_high_m"] - along_m.max()) * 1e6 >= settings["scene_end_margin_um"]

    for size, name in enumerate(SIZES):
        if name not in settings["long_axis_um"]:
            continue
        low, high = settings["long_axis_um"][name]
        candidates = np.flatnonzero(fits & (length >= low) & (length <= high))
        fitting[name] = len(candidates)
        taken = 0
        for row in rng.permutation(candidates):
            if taken < settings["per_size"] and int(data["seed"][row]) not in used and clear_of_ends(row):
                used.add(int(data["seed"][row]))
                rows.append(int(row))
                sizes.append(size)
                taken += 1
    return np.array(rows), np.array(sizes), fitting


def main_members(run_folder, step, main_id):
    """这条运行第 step 步开始那一刻：粒子的位置（米）、哪些粒子在主要的团里、每个粒子代表几个泡。"""
    record = json.loads((run_folder / "RUN.json").read_text())
    cfg = record["config"]
    sim = cfg["simulation"]
    first_frame = step * (round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"])
    positions_m = np.load(run_folder / "trajectory.npz")["positions_m"][first_frame].astype(float)
    outlines = camera.stored_outlines(np.load(run_folder / "objects.npz"), first_frame)
    inside = camera.owners(positions_m, record["view_centre_y_m"], cfg["camera"], outlines) == main_id
    start = np.load(run_folder / "start.npz")
    return positions_m, inside, np.bincount(start["member_group"], minlength=len(start["radii_m"]))


def centre_and_spread(flat_um, weights):
    """一群粒子在每个时刻的中心（时刻 × 2）和散开的样子（时刻 × 2 × 2：位置的协方差），按 weights（加起来是 1）加权。
    flat_um：时刻 × 粒子 × 2。"""
    centre = np.einsum("p,tpc->tc", weights, flat_um)
    away = flat_um - centre[:, None]
    return centre, np.einsum("p,tpc,tpd->tcd", weights, away, away)


def two_halves(along_um, weights):
    """一群粒子是整团均匀变长，还是两半被拉开：沿连线方向从中心把它分成两半来看。along_um：时刻 × 粒子（每个粒子沿连线方向的位置，
    微米）；weights 加起来是 1。返回每个时刻的三样（时刻）：
        apart    两半各自的中心相隔多远（微米）
        half     每一半自己沿连线方向有多长（各粒子离它那一半的中心多远的标准差，两半合起来算；微米）
        middle   离整团的中心不到半个标准差（整团沿连线方向的）的泡占几成：均匀的球约 0.33，分成两坨以后趋于 0
    整团均匀拉长时 apart、half 按同一个比例变大，middle 不变；两半被拉开（快要裂开）时 apart 大得多，middle 变小。"""
    away = along_um - along_um @ weights[:, None]
    ahead = away > 0
    mean = lambda side: (weights * side * away).sum(axis=1) / (weights * side).sum(axis=1)
    front, back = mean(ahead), mean(~ahead)
    own = away - np.where(ahead, front[:, None], back[:, None])
    whole = np.sqrt((weights * away**2).sum(axis=1))
    return front - back, np.sqrt((weights * own**2).sum(axis=1)), (weights * (np.abs(away) < 0.5 * whole[:, None])).sum(axis=1)


def size_along(spread_um2, axis):
    """这群粒子沿 axis（单位向量）方向的大小：位置在这个方向上的标准差（微米）。spread_um2：（…, 2, 2）。"""
    return np.sqrt(np.einsum("c,...cd,d->...", axis, spread_um2, axis))


def pair_commands(discs, pairs, tone, centres, stem, helmet_cfg, strength, unit=None, squeeze=0.0, point=0.0, fan=0):
    """这个音调下，每一对喇叭、波峰和波谷各一组旋钮，每个起点各一份。centres：起点 × 3（主要的团的中心，米）。
    unit：helmet.unit_sound 给的这个音调的两样数（只跟音调有关，算一次约 0.6 秒；同一个音调要算很多次旋钮时先算好传进来）；
    不写就在这里算。
    squeeze：大于 0 时，每一组再加开和这一对垂直的那一对喇叭，强弱是 squeeze × strength，先后调成它两片的声音和这一对的第一片的
    声音同时到中心。这样垂直那一对在中心是波峰（全团的泡一起胀缩、互相吸，四面一起往里压），它的声压又和这一对的波谷在中心附近的
    声压差四分之一拍（两路声音合起来对整团没有净推力，团留在原地）。planner/follow.py 的“拉 + 四面压”测试用。
    point：大于 0 时，每一组再加开和这一对垂直的那一对喇叭，强弱是 point × strength，它自己也调成波谷压在中心（它的两片差半拍），
    整体再和这一对的条纹错开四分之一拍。只开一对时声压为零的地方是一条线（垂直于这一对的连线，从中心穿过）；两对都是波谷、
    又错开四分之一拍时，两排条纹不互相干涉，声压的平方直接相加，声压为零的地方只剩两条线的交点：一个点。不错开的话两排条纹
    会合成一排斜 45° 的条纹，还是一条线。planner/trap.py 的“声阱的形状”测试用。squeeze、point 只用其中一样。
    fan：大于 0 时，这一对两边各 fan 对相邻的喇叭（连线和这一对差 22.5°、45° ……）也开，强弱同这一对，先后调成和这一对同一种
    （波峰或者波谷）、同一个节拍，各对的条纹在中心附近同号相加。波谷时这几对的零线都穿过中心，合起来声压为零的地方仍是那条
    垂直于这一对连线的线（两边对称的两对在这条线上正好抵消），可是横着穿过这条线时声压涨得更快：两边各一对时是只开一对的
    1 + 2 cos 22.5° ≈ 2.85 倍，每片喇叭的强弱却不变。和 point 一起用时，垂直那一对两边的各对也照样开。
    planner/cycle.py 用它在不超过单片喇叭上限的前提下做更强的声阱。

    返回 [(第几对, 0 波峰 / 1 波谷, 强弱, 先后, 声源幅值, 竖通道里最大的声压, 中心的声压), ...]；后五项第一维是起点。
    """
    at_aim, in_stem = unit or helmet.unit_sound(discs, tone, stem, helmet_cfg, "cpu", None)
    source = helmet.sound_source(discs, tone, "cpu", None)
    each = source.evaluate(centres, source.quadrature_order(tone))[0]  # 片 × 起点：每片每单位声源幅值在各个中心的声压
    axes = pair_axes(discs)[1]

    def beside(k):
        """第 k 对两边各 fan 对：[(和第 k 对的头一片同一侧的那片, 对面的那片), ...]。"""
        rows = []
        for m in (n % len(pairs) for n in range(k - fan, k + fan + 1) if n != k):
            rows.append(pairs[m] if axes[m] @ axes[k] > 0 else pairs[m][::-1])
        return rows

    commands = []
    for k, (a, b) in enumerate(pairs):
        for trough in range(len(TIMINGS)):
            on, timing_rad = np.zeros((len(centres), len(discs))), np.zeros((len(centres), len(discs)))
            on[:, [a, b]] = strength
            # 第 a 片先后记 0；第 b 片的先后调到让两片的声音在中心同时到（波峰），或者正好差半拍（波谷）
            timing_rad[:, b] = np.mod(np.angle(each[a]) - np.angle(each[b]) + np.pi * trough, 2 * np.pi)
            if squeeze:
                side = list(pairs[(k + len(pairs) // 2) % len(pairs)])        # 垂直的那一对
                on[:, side] = squeeze * strength
                timing_rad[:, side] = np.mod(np.angle(each[a])[:, None] - np.angle(each[side]).T, 2 * np.pi)
            if point:
                side = list(pairs[(k + len(pairs) // 2) % len(pairs)])        # 垂直的那一对
                on[:, side] = point * strength
                # 这一对的条纹整体比第 a 片晚 trough × 四分之一拍（波谷时两片的声音相减）。垂直那一对两片差半拍（波谷），
                # 它的第一片再比第 a 片晚同样多，它的条纹就正好和这一对的条纹错开四分之一拍
                lead = np.angle(each[a])[:, None] - np.angle(each[side]).T + np.pi / 2 * trough
                timing_rad[:, side] = np.mod(lead + np.array([0.0, np.pi]), 2 * np.pi)
            if fan:
                for near, far in beside(k):
                    on[:, [near, far]] = strength
                    timing_rad[:, near] = np.mod(np.angle(each[a]) - np.angle(each[near]), 2 * np.pi)
                    timing_rad[:, far] = np.mod(np.angle(each[a]) - np.angle(each[far]) + np.pi * trough, 2 * np.pi)
                if point:
                    for near, far in beside((k + len(pairs) // 2) % len(pairs)):
                        on[:, [near, far]] = point * strength
                        lead = np.angle(each[a])[:, None] - np.angle(each[[near, far]]).T + np.pi / 2 * trough
                        timing_rad[:, [near, far]] = np.mod(lead + np.array([0.0, np.pi]), 2 * np.pi)
            on, amplitude, peak, _ = helmet.within_cap(on, timing_rad, at_aim, in_stem, helmet_cfg)
            commands.append((k, trough, on, timing_rad, amplitude, peak,
                             np.abs(np.einsum("nk,kn->n", amplitude * np.exp(1j * timing_rad), each))))
    return commands


def focus_command(discs, tone, centres, stem, helmet_cfg, strength, unit=None):
    """这个音调下全部喇叭都开、强弱都是 strength，先后调成每一片的声音同时到中心（四面八方一起来，波峰压在中心）。每个起点一份。
    centres、unit 同 pair_commands。返回 (强弱, 先后, 声源幅值, 竖通道里最大的声压, 中心的声压)，第一维都是起点。
    planner/cycle.py 的“弄松 → 压”测试用（看弄松这一步和开几片喇叭有没有关系）。"""
    at_aim, in_stem = unit or helmet.unit_sound(discs, tone, stem, helmet_cfg, "cpu", None)
    source = helmet.sound_source(discs, tone, "cpu", None)
    each = source.evaluate(centres, source.quadrature_order(tone))[0]  # 片 × 起点
    timing_rad = np.mod(-np.angle(each).T, 2 * np.pi)
    on, amplitude, peak, _ = helmet.within_cap(np.full(timing_rad.shape, float(strength)), timing_rad, at_aim, in_stem, helmet_cfg)
    return on, timing_rad, amplitude, peak, np.abs(np.einsum("nk,kn->n", amplitude * np.exp(1j * timing_rad), each))


def dipole_tones(spectrum_dir):
    """每个起点自己的跷跷板频率：波谷压在团上时，"两半反着振的那一份 ÷ 各振各的"按 8 个方向平均以后最大的那个音调
    （spectrum.py 写的 SPECTRUM.npz）。返回 (每个起点的这个音调, 表里全部的音调)，Hz。"""
    spectrum = np.load(Path(spectrum_dir) / "SPECTRUM.npz")
    gain = np.abs(spectrum["seesaw"][:, :, 1] / spectrum["seesaw_alone"][:, :, 1]).mean(axis=2)   # 起点 × 音调
    return spectrum["tones_Hz"][gain.argmax(axis=1)], spectrum["tones_Hz"]


def hold(hold_json, site_json, data_dir, test_dir, spectrum_dir, out_dir):
    settings = json.loads(Path(hold_json).read_text())
    site = json.loads(Path(site_json).read_text())
    data_dir, test_dir, out_dir = Path(data_dir), Path(test_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    first, record = np.load(test_dir / "PLANS.npz"), json.loads((test_dir / "PLANS.json").read_text())
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    pairs, axes = pair_axes(discs)
    centres, cases = first["centre_m"], len(first["row"])
    own, tones = dipole_tones(spectrum_dir)
    ratios = settings["commands"]["ratios"]
    # 每个起点、每个倍数用哪个音调：表里离"倍数 × 自己的跷跷板频率"最近的那个（起点 × 倍数）
    chosen = np.array([[tones[np.abs(tones - ratio * f).argmin()] for ratio in ratios] for f in own])
    # 用到的每个音调各算一遍 8 对喇叭、波谷压在团上的旋钮（每个起点各一份），再按起点挑
    trough = {}
    for tone in np.unique(chosen):
        trough[tone] = {k: made for k, timing, *made in pair_commands(discs, pairs, tone, centres, stem, cfg["helmet"], settings["commands"]["strength"])
                        if timing == 1}
        print(f"{tone / 1e6:.2f} MHz done", flush=True)
    columns, groups, meta = {}, [], []
    for r, ratio in enumerate(ratios):
        for k in range(len(pairs)):
            group = f"d{k}_x{round(100 * ratio):03d}"
            groups.append(group)
            meta.append((k, ratio))
            columns[f"{group}_tone_Hz"] = chosen[:, r]
            for i, name in enumerate(("strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa", "centre_Pa")):
                columns[f"{group}_{name}"] = np.stack([trough[chosen[case, r]][k][i][case] for case in range(cases)])
    still = np.zeros((cases, len(discs)))
    groups.append("off")
    meta.append((-1, -1.0))
    columns.update(off_tone_Hz=own, off_strength=still, off_timing_rad=still, off_amplitude_Pa_eq=still, off_stem_peak_Pa=np.zeros(cases),
                   off_centre_Pa=np.zeros(cases))

    pair, ratio = (np.array(column) for column in zip(*meta))
    np.savez_compressed(out_dir / "PLANS.npz", **{name: first[name] for name in ("row", "seed", "step", "size", "main_id", "centre_m")},
                        steps=settings["steps"], save_every_steps=settings["save_every_steps"], pair_axis=axes, own_dipole_Hz=own,
                        group_pair=pair, group_ratio=ratio, **columns)
    kept = dict(data_dir=str(data_dir.resolve()), starts_from=str(test_dir), spectrum_dir=str(spectrum_dir), settings=settings,
                starts=record["settings"]["starts"], groups=groups, cases=cases, sizes=record["sizes"], pairs=record["pairs"],
                pair_axis_deg=record["pair_axis_deg"])
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(len(groups), "groups ×", cases, "starts =", len(groups) * cases, "simulations of", settings["steps"], "steps")


def plan(pair_json, site_json, data_dir, out_dir):
    settings = json.loads(Path(pair_json).read_text())
    site = json.loads(Path(site_json).read_text())
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    pairs, axes = pair_axes(discs)

    rows, sizes, fitting = pick_starts(data_dir, stem, settings["starts"])
    data = np.load(data_dir / "dataset_main_clump.npz")
    seeds, steps, main_ids = data["seed"][rows], data["step"][rows], data["before_id"][rows, 0]
    centres = []
    for seed, step, main_id in zip(seeds, steps, main_ids):
        positions_m, inside, bubbles = main_members(data_dir / "runs" / f"run_{seed:06d}", int(step), main_id)
        centres.append(np.average(positions_m[inside], axis=0, weights=bubbles[inside]))
    centres = np.array(centres)
    print(len(rows), "starts;", fitting, "fit the rules", flush=True)

    columns, groups, meta = {}, [], []
    command, tones = settings["commands"], settings["commands"]["tones_Hz"]
    for tone in tones:
        for k, trough, strength, timing_rad, amplitude, peak, centre_Pa in pair_commands(discs, pairs, tone, centres, stem, cfg["helmet"],
                                                                                       command["strength"]):
            group = f"d{k}_f{round(tone / 1e3):04d}_{TIMINGS[trough]}"
            groups.append(group)
            meta.append((k, tone, trough))
            columns.update({f"{group}_tone_Hz": np.full(len(rows), float(tone)), f"{group}_strength": strength,
                            f"{group}_timing_rad": timing_rad, f"{group}_amplitude_Pa_eq": amplitude, f"{group}_stem_peak_Pa": peak,
                            f"{group}_centre_Pa": centre_Pa})
        print(f"{tone / 1e6:.2f} MHz done", flush=True)
    still = np.zeros((len(rows), len(discs)))
    groups.append("off")
    meta.append((-1, -1.0, -1))
    columns.update(off_tone_Hz=np.full(len(rows), float(tones[0])), off_strength=still, off_timing_rad=still, off_amplitude_Pa_eq=still,
                   off_stem_peak_Pa=np.zeros(len(rows)), off_centre_Pa=np.zeros(len(rows)))

    pair, tone_Hz, trough = (np.array(column) for column in zip(*meta))
    np.savez_compressed(out_dir / "PLANS.npz", row=rows, seed=seeds, step=steps, size=sizes, main_id=main_ids, centre_m=centres,
                        save_every_steps=settings["save_every_steps"], pair_axis=axes, group_pair=pair, group_tone_Hz=tone_Hz,
                        group_trough=trough, **columns)
    record = dict(data_dir=str(data_dir.resolve()), settings=settings, groups=groups, cases=int(len(rows)), fitting_starts=fitting,
                  sizes=list(SIZES), pairs=[list(p) for p in pairs],
                  pair_axis_deg=[float(v) for v in np.degrees(np.arctan2(axes[:, 0], axes[:, 1])) % 180])
    (out_dir / "PLANS.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(len(groups), "groups ×", len(rows), "starts =", len(groups) * len(rows), "one-step simulations")


def measure(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    plans, executed = np.load(out_dir / "PLANS.npz"), np.load(out_dir / "EXECUTED.npz")
    groups = json.loads((out_dir / "PLANS.json").read_text())["groups"]
    cases = len(plans["row"])
    done = np.stack([executed[f"{group}_done"] for group in groups], axis=1)
    case, g = np.argwhere(done)[0]
    times_s = np.load(out_dir / "executions" / f"case_{case:03d}_{groups[g]}" / "outcome.npz")["dense_times_s"]
    out = dict(done=done, members=np.zeros(cases, int), reached_s=np.zeros((cases, len(groups))), times_s=times_s,
               centre_um=np.full((cases, len(groups), len(times_s), 2), np.nan), spread_um2=np.full((cases, len(groups), len(times_s), 2, 2), np.nan),
               member_bubbles=np.zeros(cases, int), pieces=np.zeros((cases, len(groups)), int),
               camera_before=np.stack([executed[f"{group}_before"][:, 0, :8] for group in groups], axis=1),
               camera_after=np.zeros((cases, len(groups), 8)))
    for case in range(cases):
        _, inside, bubbles = main_members(data_dir / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), plans["main_id"][case])
        weights = bubbles[inside] / bubbles[inside].sum()
        out["members"][case], out["member_bubbles"][case] = inside.sum(), bubbles[inside].sum()
        for g, group in enumerate(groups):
            path = out_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz"
            if not path.exists():
                continue
            outcome = np.load(path)
            reached = len(outcome["dense_times_s"])
            out["reached_s"][case, g] = outcome["dense_times_s"][-1]
            # 时刻 × 粒子 × 2（横、沿），微米
            out["centre_um"][case, g, :reached], out["spread_um2"][case, g, :reached] = centre_and_spread(
                outcome["dense_positions_m"][:, inside, :2].astype(float) * 1e6, weights)
            if not out["done"][case, g]:
                continue
            # 相机画面里由主要的团变来的团（主要的团 = 交给模型的 4 个团里的第 0 个）
            from_main = executed[f"{group}_after_mask"][case] & (executed[f"{group}_after_from"][case][:, 0] > 0)
            out["pieces"][case, g] = from_main.sum()
            if from_main.any():
                out["camera_after"][case, g] = executed[f"{group}_after"][case][np.flatnonzero(from_main)[0]]
    np.savez_compressed(out_dir / "MEASURED.npz", **out)
    print("measured", cases, "starts ×", len(groups), "groups;", int(out["done"].sum()), "finished")


if __name__ == "__main__":
    dict(plan=plan, hold=hold, measure=measure)[sys.argv[1]](*sys.argv[2:])
