"""主要的团的集体响应谱：同一个起点，把音调从低到高扫一遍，每个音调让仿真器算一次力（不推进时间），看整团泡是怎么一起振动的、力往哪边使。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.spectrum SITE_JSON DATA_DIR TEST_DIR OUT_DIR WORKERS
    python -m worldmodel.planner.spectrum deformed SITE_JSON DATA_DIR HOLD_DIR OUT_DIR WORKERS
    python -m worldmodel.planner.spectrum halves SITE_JSON DATA_DIR TEST_DIR OUT_DIR WORKERS
TEST_DIR：pairs.py 出过题的文件夹（用它的起点和它的旋钮设置）。OUT_DIR 必须是新文件夹。同时算 WORKERS 个起点。
第二种（deformed）：HOLD_DIR 是"保持"测试的文件夹（pairs.py hold 出的题、execute.py 算完的结果）。团在保持的过程中变了形，
这里在每一步结束那一刻存下的粒子位置上，把音调再扫一遍，看变形以后的团自己的跷跷板频率挪到了哪里（见本文件最后的 deformed）。

为什么要算：
    挨在一起的泡通过水互相推拉，不再各振各的，整团有它自己的几种振法（集体模态）。最低的两种：
        一起呼吸   全团的泡同时胀、同时缩。团泡在均匀的声压里（条纹的波峰压在团上）时被激起来
        跷跷板     团的两半一胀一缩轮着来。团骑在声压为零的线上（波谷压在团上）时被激起来，这时两半受的声压正好相反
    每种振法有它自己的频率，由团的大小和泡的多少决定，比单个泡自己的共振频率低得多。音调在这个频率的哪一边，
    决定团是被拉开还是被压紧。所以研究"声场怎么让团变形"要先知道每个团的这两个频率。仿真器每一步算力时本来就把
    所有粒子的振动联立求解（集体耦合），这里只是把音调扫一遍，把它解出来的振动和力读出来。

怎么算（每个起点 × 每个音调 × 8 对喇叭 × 波峰、波谷 = 一次力计算）：
    旋钮       和 pairs.py 的测试是同一种（pairs.pair_commands）：只开一对相对的喇叭，强弱照测试的设置，先后调到波峰或者波谷
               压在主要的团的中心。音调换成造样本用的全部 54 个（100 kHz 到 2.75 MHz 每 50 kHz 一个；振动大表里有的就是这些）
    力         simulate.force_model：仿真器在一条运行里算力用的同一个对象、同一套设置，粒子放在起点的位置上
    整团的振动  仿真器联立求解出来的每个粒子的基频体积振动。受力对象不把它交出来，这里拿它这一次算力用的同一批量（粒子之间的
               距离、每个粒子处的声压、查表得到的振动）再调一次仿真器的 forces.collective_fundamental，得到的是同一个解
    单独振动    每个成员泡在同样的声压下自己振动（查大表直接得到的数），不算泡和泡之间的影响：当作"没有集体行为"的参照
    变形的快慢  每个粒子的速度按"声力 ÷ 它自己在水里的阻力"估（阻力半径 = 组内各泡半径之和，同仿真器）。不管接触和粘力，
               所以是这一刻力想让团怎么变，不是团真能变多快

写出 OUT_DIR/SPECTRUM.npz（没有另外说明的各项：起点 × 音调 × 先后（0 波峰、1 波谷）× 第几对喇叭）：
    tones_Hz, pair_axis, seed, step, size      音调；8 对喇叭的连线方向；每个起点是哪条运行的哪一步、哪一档（同 TEST_DIR/PLANS.npz）
    members, member_bubbles, radius_um         每个起点：主要的团有几个粒子、几个泡；把它当成均匀的球时的半径
    centre_Pa                  主要的团的中心处的声压
    volume, volume_alone       主要的团里各粒子的体积振动加起来（复数，m³）：联立求解的；每个泡单独振动的
    seesaw, seesaw_alone       各粒子的体积振动 × 它沿连线方向离中心多远，加起来（复数，m⁴）：两半反着振时它大
    rate_along, rate_across    团沿连线方向、沿垂直方向（通道平面里）的大小每秒相对变多少（1/s；0.1 = 每秒大 10 %；正 = 变大）
    rate_radius                团的半径（各粒子离中心的距离的均方根）每秒相对变多少（1/s；负 = 往里缩）
    outward_share              团里有多大一份泡被往外推（速度背着团的中心；0–1）
    force_N                    主要的团受的声力加起来（…× 3：横、沿、高）
    smallest                   仿真器联立求解的检查值（越接近 0 越接近整团的共振）
和 SPECTRUM.json（设置、用时）。

deformed 写出 OUT_DIR/DEFORMED.npz（没有另外说明的各项：起点 × 第几组旋钮 × 第几步结束 × 音调；没算到的时刻是 NaN）：
    tones_Hz, groups, group_pair, group_ratio   音调；HOLD_DIR/PLANS.json 里开着声音的那些组的名字、各是第几对喇叭、音调是跷跷板频率的几倍
    moments, times_s           每一步结束是存下来的第几个时刻、那一刻是几秒（第 0 个 = 起点）
    reached                    这一组算到了这一刻没有（起点 × 组 × 步）
    held_tone_Hz               保持测试里这一组用的音调（起点 × 组）
    centre_Pa, volume, volume_alone, seesaw, seesaw_alone, rate_along, rate_across, rate_radius, outward_share, smallest
                               同上面，只算这一组自己那一对喇叭、波谷压在团此刻的中心（团的中心、离中心多远都按此刻的位置算）
    held_rate_along, held_rate_across, held_centre_Pa, held_seesaw, held_seesaw_alone（起点 × 组 × 步）
                               不扫音调、不挪波谷：就用保持测试里那一组旋钮原样算一次（仿真当时用的就是这个力）
                               held_centre_Pa = 主要的团各粒子处的声压按泡数平均以后的大小（波谷不正好在团的中心时它不是 0）
和 DEFORMED.json（设置、用时）。

第三种（halves）：TEST_DIR 的那些起点、8 对喇叭、全部音调，波谷压在团上，把"声力想让团沿连线变大多少"拆成两样：两半被推开
（rate_apart）、每一半自己变长（rate_half）。整团被均匀拉长时两样一样大；只是两半被推开、每一半反而被压短时，团是在被扯成两坨。
写 OUT_DIR/HALVES.npz 和 HALVES.json（见本文件最后的 halves）。

别的程序也用这里的三样：Start.scan（在给定的粒子位置上把音调扫一遍）、Start.as_is（用一组旋钮原样算一次力）、dipole_peak
（从扫出来的曲线读团此刻自己的跷跷板频率）。planner/follow.py 的“音调跟着团走”每一步都靠它们读数。
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

from microbubble.forces import collective_fundamental

from ..datagen import chip, helmet, simulate
from . import pairs
from .execute import SINGLE_THREAD

HERE = Path(__file__).resolve().parents[2]
COMPLEX = ("volume", "volume_alone", "seesaw", "seesaw_alone")
REAL = ("centre_Pa", "rate_along", "rate_across", "rate_radius", "outward_share", "smallest")
HELD = ("rate_along", "rate_across", "centre_Pa", "seesaw", "seesaw_alone")   # 用保持测试原样的旋钮算的那一次留哪几项
PARTS = ("rate_apart", "rate_half")                                           # 沿连线方向的那一份再拆成两样（Start.halves）


class Start:
    """一个起点算力要用的全部东西：粒子的位置、哪些在主要的团里、8 对喇叭、仿真器的受力对象（停在音调 tone_Hz 上）。"""

    def __init__(self, site_json, data_dir, test_dir, case, tone_Hz=None, strength=None):
        """strength：commands 算旋钮时每片喇叭的强弱；不写 = 测试文件夹 PLANS.json 的设置里 commands 的 strength。"""
        self.site = json.loads(Path(site_json).read_text())
        plans = np.load(Path(test_dir) / "PLANS.npz")
        self.strength = json.loads((Path(test_dir) / "PLANS.json").read_text())["settings"]["commands"]["strength"] if strength is None else strength
        folder = Path(data_dir) / "runs" / f"run_{plans['seed'][case]:06d}"
        record = json.loads((folder / "RUN.json").read_text())
        self.cfg = record["config"]
        self.discs = helmet.load_discs(HERE / self.cfg["helmet"]["file"])
        self.stem = chip.walled_stem(chip.load_cavity(Path(self.site["simulator_root"]), self.cfg["chip"]["apparatus"]))
        self.pair_list, self.axes = pairs.pair_axes(self.discs)
        self.positions_m, self.inside, self.bubbles = pairs.main_members(folder, int(plans["step"][case]), plans["main_id"][case])
        self.start = dict(np.load(folder / "start.npz"))
        self.tones = helmet.tones_Hz(self.cfg["knobs"])
        self.forces = simulate.force_model(self.site, self.cfg, self.discs, self.start, record["start"]["adhesion_force_N"],
                                           self.tones[0] if tone_Hz is None else tone_Hz)
        self.weights = self.bubbles[self.inside] / self.bubbles[self.inside].sum()  # 主要的团里每个粒子代表几个泡，加起来是 1
        self.centre_m = self.weights @ self.positions_m[self.inside]
        self.away_m = self.positions_m[self.inside] - self.centre_m          # 每个粒子离团的中心多远（粒子 × 3）
        # 一个粒子在水里的阻力：6π × 黏度 × 阻力半径（组内各泡半径之和，同 simulate.run 交给仿真器的）
        self.drag = 6 * np.pi * self.forces.physics.viscosity_Pa_s * np.bincount(
            self.start["member_group"], weights=self.start["member_radii_m"], minlength=len(self.start["radii_m"]))[self.inside]
        self.unit = {}                                                       # 每个音调算旋钮要用的 helmet.unit_sound，算过的留着

    def set_tone(self, tone_Hz):
        """受力对象换到这个音调（已经在这个音调上就不动）。"""
        if tone_Hz != self.forces.physics.frequency_Hz:
            self.forces.set_frequency(helmet.sound_source(self.discs, tone_Hz, self.site["field"], self.site["device"]))

    def commands(self, tone_Hz, centres_m=None, squeeze=0.0, point=0.0, fan=0):
        """这个音调下 8 对喇叭、波峰和波谷各一组旋钮（pairs.pair_commands；受力对象先换到这个音调）。
        centres_m：波峰或者波谷压在哪里（几处 × 3），每处一份旋钮；不写 = 起点时主要的团的中心。
        squeeze：每一组再加开垂直那一对的波峰，强弱是这一对的几成；point：每一组再加开垂直那一对的波谷、错开四分之一拍，
        强弱是这一对的几成（点形声阱）；fan：每一对两边再各开几对（三对合成）。都见 pairs.pair_commands。"""
        self.set_tone(tone_Hz)
        if tone_Hz not in self.unit:
            self.unit[tone_Hz] = helmet.unit_sound(self.discs, tone_Hz, self.stem, self.cfg["helmet"], "cpu", None)
        return pairs.pair_commands(self.discs, self.pair_list, tone_Hz, self.centre_m[None] if centres_m is None else centres_m, self.stem,
                                   self.cfg["helmet"], self.strength, self.unit[tone_Hz], squeeze, point, fan)

    def solve(self, amplitude, timing_rad, positions_m=None):
        """定好旋钮，算一次力。返回 (仿真器交出的各项力, 每个粒子联立求解出来的体积振动, 每个粒子里各泡单独振动加起来的体积振动)。
        positions_m：全部粒子的位置；不写 = 起点的位置。"""
        positions_m = self.positions_m if positions_m is None else positions_m
        forces = self.forces
        forces.control(amplitude, timing_rad)
        force = forces(positions_m)
        pressure = force["pressure_Pa"]
        # 仿真器这一次联立求解出来的每个粒子的体积振动（同一批量再解一次，见本文件开头）
        vibration = collective_fundamental(forces.distance_workspace, forces.response.query(pressure), pressure, forces.physics,
                                           forces.chi_zero, forces.singular_guard, forces.wavenumber_rad_m)[0]
        # 每个成员泡单独振动（查表），再按粒子加起来
        alone = np.zeros(len(positions_m), complex)
        np.add.at(alone, self.start["member_group"], forces.response.response.query(pressure[forces.response.source_group])[:, 0])
        return force, vibration, alone

    def relative_velocity(self, force):
        """声力想让主要的团里每个粒子相对整团怎么动（粒子 × 3，米每秒）：声力 ÷ 它自己在水里的阻力，再去掉整团一起挪的那一份。"""
        velocity = (force["primary_force_N"] + force["secondary_force_N"])[self.inside] / self.drag[:, None]
        return velocity - self.weights @ velocity

    def halves(self, force, away_m, axis):
        """沿连线方向从中心把团分成两半，声力想让团沿连线变大的那一份（rate_along）拆成两样（1/s，正 = 变大）：
        rate_apart = 两半各自的中心相隔的距离每秒相对变多少；rate_half = 每一半自己沿连线方向的长短每秒相对变多少
        （两半合起来算，同 pairs.two_halves 的 half）。整团被均匀拉长时两样一样大；只是两半被推开时 rate_half 是 0 或者负的。"""
        weights = self.weights
        along = np.array([axis[0], axis[1], 0.0])
        place, speed = away_m @ along, self.relative_velocity(force) @ along
        ahead = place > 0
        mean = lambda values, side: weights[side] @ values[side] / weights[side].sum()
        own = place - np.where(ahead, mean(place, ahead), mean(place, ~ahead))
        drift = speed - np.where(ahead, mean(speed, ahead), mean(speed, ~ahead))
        return ((mean(speed, ahead) - mean(speed, ~ahead)) / (mean(place, ahead) - mean(place, ~ahead)),
                weights @ (own * drift) / (weights @ own**2))

    def read(self, force, vibration, alone, away_m, axis):
        """一次力计算里主要的团的各项数（名字和意思见本文件开头）。away_m：主要的团里每个粒子离团的中心多远（粒子 × 3）；
        axis：这一对喇叭的连线方向（横、沿）。"""
        inside, weights = self.inside, self.weights
        along = np.array([axis[0], axis[1], 0.0])
        across = np.array([-axis[1], axis[0], 0.0])
        apart = self.relative_velocity(force)
        out = dict(volume=vibration[inside].sum(), volume_alone=alone[inside].sum(),
                   seesaw=vibration[inside] @ (away_m @ along), seesaw_alone=alone[inside] @ (away_m @ along))
        for name, direction in (("rate_along", along), ("rate_across", across)):
            out[name] = weights @ ((away_m @ direction) * (apart @ direction)) / (weights @ (away_m @ direction) ** 2)
        out["rate_radius"] = weights @ (away_m * apart).sum(axis=1) / (weights @ (away_m**2).sum(axis=1))
        out["outward_share"] = weights @ ((away_m * apart).sum(axis=1) > 0)
        out["force_N"] = (force["primary_force_N"] + force["secondary_force_N"])[inside].sum(axis=0)
        return out

    def scan(self, states):
        """把音调扫一遍。states：[(第几对喇叭, 全部粒子此刻的位置), ...]。每个状态 × 每个音调：只开这一对喇叭、波谷压在这个状态里
        主要的团此刻的中心，算一次力（团的中心、离中心多远都按此刻的位置算）。返回 dict：COMPLEX、REAL 各项（状态 × 音调）。"""
        inside, weights = self.inside, self.weights
        centres = np.array([weights @ positions_m[inside] for _, positions_m in states])    # 每个状态里主要的团此刻的中心
        shape = (len(states), len(self.tones))
        out = dict({name: np.zeros(shape, complex) for name in COMPLEX}, **{name: np.zeros(shape) for name in REAL})
        for t, tone in enumerate(self.tones):
            # 这个音调下，波谷压在每个状态此刻的中心时各对喇叭的旋钮（每个状态一份）
            trough = {k: (timing_rad, amplitude, centre_Pa) for k, timing, _, timing_rad, amplitude, _, centre_Pa in self.commands(tone, centres)
                      if timing == 1}
            for s, (k, positions_m) in enumerate(states):
                timing_rad, amplitude, centre_Pa = trough[k]
                force, vibration, alone = self.solve(amplitude[s], timing_rad[s], positions_m)
                out["centre_Pa"][s, t], out["smallest"][s, t] = centre_Pa[s], self.forces.pending_check.result()
                for name, value in self.read(force, vibration, alone, positions_m[inside] - centres[s], self.axes[k]).items():
                    if name in out:
                        out[name][s, t] = value
        return out

    def as_is(self, pair, tone_Hz, amplitude, timing_rad, positions_m):
        """不扫音调、不挪波谷：就用这一组旋钮原样、在这些粒子位置上算一次力（仿真器走这一步时用的就是这个力）。
        返回 dict：HELD 各项（centre_Pa = 主要的团各粒子处的声压按泡数平均以后的大小，波谷不正好在团的中心时它不是 0）。"""
        inside, weights = self.inside, self.weights
        self.set_tone(tone_Hz)
        force, vibration, alone = self.solve(amplitude, timing_rad, positions_m)
        got = dict(self.read(force, vibration, alone, positions_m[inside] - weights @ positions_m[inside], self.axes[pair]),
                   centre_Pa=np.abs(weights @ force["pressure_Pa"][inside]))
        return {name: got[name] for name in HELD}


def dipole_peak(tones, gain, reached):
    """团此刻自己的跷跷板频率。gain（… × 音调）：扫音调得到的"两半反着振的那一份 ÷ 各振各的"（|seesaw ÷ seesaw_alone|）；
    reached（…）：这一刻算到了没有。返回 (grid, fine)，Hz，没算到的是 NaN：grid = 表里 gain 最大的那个音调；表里每 50 kHz 才有
    一个音调，所以 fine 另外用最大的那一点和左右两点（取对数）配一条抛物线，读它的顶点。"""
    top = np.where(reached[..., None], gain, 0.0).argmax(axis=-1)
    inner = np.clip(top, 1, len(tones) - 2)
    low, mid, high = (np.log(np.take_along_axis(gain, (inner + shift)[..., None], axis=-1)[..., 0]) for shift in (-1, 0, 1))
    bend = low - 2 * mid + high
    offset = np.where((top == inner) & (bend < 0), 0.5 * (low - high) / np.where(bend < 0, bend, -1.0), 0.0)
    grid = np.where(reached, tones[top], np.nan)
    return grid, grid + offset * (tones[1] - tones[0])


def pattern(site_json, data_dir, test_dir, case, tone_Hz, pair, trough):
    """一个起点、一个音调、一对喇叭、一种先后下，主要的团里每个粒子的振动（画"整团怎么振"用）。
    返回 dict：flat_um（粒子 × 2：横、沿，相对团的中心）、radii_um、vibration（复数，联立求解的体积振动）、
    alone（复数，同一批泡各振各的时的体积振动）、distance_um（离团的中心多远，三个方向都算）、axis（连线方向：横、沿）。"""
    one = Start(site_json, data_dir, test_dir, case, tone_Hz)
    _, _, _, timing_rad, amplitude, _, _ = next(c for c in one.commands(tone_Hz) if c[:2] == (pair, trough))
    _, vibration, alone = one.solve(amplitude[0], timing_rad[0])
    return dict(flat_um=one.away_m[:, :2] * 1e6, radii_um=one.start["radii_m"][one.inside] * 1e6, vibration=vibration[one.inside],
                alone=alone[one.inside], distance_um=np.linalg.norm(one.away_m, axis=1) * 1e6, axis=one.axes[pair])


def one_start(job):
    """一个起点的全部音调。返回 (第几个起点, 各项数组, 团的几个数, 用时)。"""
    site_json, data_dir, test_dir, case = job
    began = time.perf_counter()
    one = Start(site_json, data_dir, test_dir, case)
    forces, tones, pair_list, axes = one.forces, one.tones, one.pair_list, one.axes
    inside, weights, away_m = one.inside, one.weights, one.away_m
    shape = (len(tones), len(pairs.TIMINGS), len(pair_list))
    out = dict({name: np.zeros(shape, complex) for name in COMPLEX}, **{name: np.zeros(shape) for name in REAL},
               force_N=np.zeros(shape + (3,)))
    for t, tone in enumerate(tones):
        for k, trough, _, timing_rad, amplitude, _, centre_Pa in one.commands(tone):
            force, vibration, alone = one.solve(amplitude[0], timing_rad[0])
            at = (t, trough, k)
            out["centre_Pa"][at], out["smallest"][at] = centre_Pa[0], forces.pending_check.result()
            for name, value in one.read(force, vibration, alone, away_m, axes[k]).items():
                out[name][at] = value
    # 当成均匀的球：每个方向上位置的方差 = 半径² ÷ 5
    geometry = dict(members=int(inside.sum()), member_bubbles=int(one.bubbles[inside].sum()),
                    radius_um=1e6 * float(np.sqrt(5 / 3 * (weights @ (away_m**2).sum(axis=1)))))
    return case, out, geometry, time.perf_counter() - began


def main(site_json, data_dir, test_dir, out_dir, workers):
    test_dir, out_dir = Path(test_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    plans = np.load(test_dir / "PLANS.npz")
    cases = len(plans["row"])
    for name in SINGLE_THREAD:  # 每个起点只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    began, results = time.perf_counter(), {}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for case, out, geometry, seconds in pool.imap_unordered(one_start, [(site_json, str(data_dir), str(test_dir), case) for case in range(cases)]):
            results[case] = (out, geometry, seconds)
            print(f"start {case} done, {seconds:.0f} s; {len(results)}/{cases}, {time.perf_counter() - began:.0f} s", flush=True)
    cfg = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    tones = helmet.tones_Hz(cfg["knobs"])
    columns = {name: np.stack([results[case][0][name] for case in range(cases)]) for name in COMPLEX + REAL + ("force_N",)}
    columns.update({name: np.array([results[case][1][name] for case in range(cases)]) for name in ("members", "member_bubbles", "radius_um")})
    np.savez_compressed(out_dir / "SPECTRUM.npz", tones_Hz=tones, pair_axis=plans["pair_axis"], seed=plans["seed"], step=plans["step"],
                        size=plans["size"], **columns)
    record = dict(test_dir=str(test_dir), data_dir=str(Path(data_dir).resolve()), starts=cases, tones=len(tones),
                  force_evaluations=int(np.prod(columns["smallest"].shape)), workers=workers,
                  seconds_wall=round(time.perf_counter() - began, 1), seconds_per_start=[round(results[case][2], 1) for case in range(cases)],
                  smallest_check_value=float(columns["smallest"].min()))
    (out_dir / "SPECTRUM.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(record)


def halves_job(job):
    """一个起点：8 对喇叭 × 全部音调，波谷压在团上，各算一次力，把声力想让团沿连线怎么变拆成"两半被推开"和"每一半自己变长"。
    返回 (第几个起点, 各项数组（第几对喇叭 × 音调）, 用时)。"""
    site_json, data_dir, test_dir, case = job
    began = time.perf_counter()
    one = Start(site_json, data_dir, test_dir, case)
    shape = (len(one.pair_list), len(one.tones))
    out = dict(seesaw=np.zeros(shape, complex), seesaw_alone=np.zeros(shape, complex),
               **{name: np.zeros(shape) for name in ("rate_along", "rate_across") + PARTS})
    for t, tone in enumerate(one.tones):
        for k, trough, _, timing_rad, amplitude, _, _ in one.commands(tone):
            if trough:
                force, vibration, alone = one.solve(amplitude[0], timing_rad[0])
                got = one.read(force, vibration, alone, one.away_m, one.axes[k])
                got["rate_apart"], got["rate_half"] = one.halves(force, one.away_m, one.axes[k])
                for name in out:
                    out[name][k, t] = got[name]
    return case, out, time.perf_counter() - began


def halves(site_json, data_dir, test_dir, out_dir, workers):
    """每个起点 × 8 对喇叭 × 全部音调，波谷压在团上：声力是把整团均匀拉长，还是只把两半推开（halves_job）。写 OUT_DIR/HALVES.npz
    （各项：起点 × 第几对喇叭 × 音调）：tones_Hz、pair_axis、seed、step、size、seesaw、seesaw_alone、rate_along、rate_across、
    rate_apart、rate_half（意思见本文件开头和 Start.halves）、dipole_Hz（起点 × 第几对：团在这个方向上自己的跷跷板频率，
    dipole_peak 的抛物线顶点），和 HALVES.json（设置、用时）。"""
    test_dir, out_dir = Path(test_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    plans = np.load(test_dir / "PLANS.npz")
    cases = len(plans["row"])
    for name in SINGLE_THREAD:  # 每个起点只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    began, results = time.perf_counter(), {}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for case, out, seconds in pool.imap_unordered(halves_job, [(site_json, str(data_dir), str(test_dir), case) for case in range(cases)]):
            results[case] = (out, seconds)
            print(f"start {case} done, {seconds:.0f} s; {len(results)}/{cases}, {time.perf_counter() - began:.0f} s", flush=True)
    cfg = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    tones = helmet.tones_Hz(cfg["knobs"])
    columns = {name: np.stack([results[case][0][name] for case in range(cases)]) for name in results[0][0]}
    gain = np.abs(columns["seesaw"] / columns["seesaw_alone"])
    np.savez_compressed(out_dir / "HALVES.npz", tones_Hz=tones, pair_axis=plans["pair_axis"], seed=plans["seed"], step=plans["step"],
                        size=plans["size"], dipole_Hz=dipole_peak(tones, gain, np.ones(gain.shape[:2], bool))[1], **columns)
    record = dict(test_dir=str(test_dir), data_dir=str(Path(data_dir).resolve()), starts=cases, pairs=int(gain.shape[1]), tones=len(tones),
                  force_evaluations=int(gain.size), workers=workers, seconds_wall=round(time.perf_counter() - began, 1),
                  seconds_per_start=[round(results[case][1], 1) for case in range(cases)])
    (out_dir / "HALVES.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(record)


def deformed_job(job):
    """保持测试里一个起点、几组旋钮：每一步结束那一刻的粒子位置上，把音调扫一遍。返回 (第几个起点, 这几组各是第几组, 各项数组, 用时)。"""
    site_json, data_dir, hold_dir, case, chosen, moments = job
    began = time.perf_counter()
    one = Start(site_json, data_dir, hold_dir, case)
    plans = np.load(Path(hold_dir) / "PLANS.npz")
    record = json.loads((Path(hold_dir) / "PLANS.json").read_text())
    # 一个"状态" = 一组旋钮在某一步结束那一刻的全部粒子位置：(这一批里第几组, 第几步, 第几对喇叭, 位置)
    states = []
    for i, g in enumerate(chosen):
        stored = np.load(Path(hold_dir) / "executions" / f"case_{case:03d}_{record['groups'][g]}" / "outcome.npz")["dense_positions_m"]
        states += [(i, n, int(plans["group_pair"][g]), stored[m].astype(float)) for n, m in enumerate(moments) if m < len(stored)]
    shape = (len(chosen), len(moments), len(one.tones))
    out = dict({name: np.full(shape, np.nan, complex) for name in COMPLEX}, **{name: np.full(shape, np.nan) for name in REAL},
               **{f"held_{name}": np.full(shape[:2], np.nan, complex if name in COMPLEX else float) for name in HELD},
               reached=np.zeros(shape[:2], bool))
    scanned = one.scan([(k, positions_m) for _, _, k, positions_m in states])
    for s, (i, n, k, positions_m) in enumerate(states):
        out["reached"][i, n] = True
        for name in COMPLEX + REAL:
            out[name][i, n] = scanned[name][s]
        # 再用保持测试里这一组原样的旋钮（波谷压在起点时的中心）算一次
        group = record["groups"][chosen[i]]
        held = one.as_is(k, plans[f"{group}_tone_Hz"][case], plans[f"{group}_amplitude_Pa_eq"][case], plans[f"{group}_timing_rad"][case], positions_m)
        for name in HELD:
            out[f"held_{name}"][i, n] = held[name]
    return case, chosen, out, time.perf_counter() - began


def deformed(site_json, data_dir, hold_dir, out_dir, workers):
    """保持测试里变形以后的团：每个起点 × 每一组开着声音的旋钮 × 每一步结束那一刻，把音调扫一遍（只算这一组自己那一对喇叭、
    波谷压在团此刻的中心）。一个起点、一个倍数的 8 组（8 个方向）是一份活，同时算 workers 份，重的（大团）先算。"""
    hold_dir, out_dir = Path(hold_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    plans, record = np.load(hold_dir / "PLANS.npz"), json.loads((hold_dir / "PLANS.json").read_text())
    cfg = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    sim, tones = cfg["simulation"], helmet.tones_Hz(cfg["knobs"])
    every = int(plans["save_every_steps"])
    moments = np.arange(int(plans["steps"]) + 1) * (round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // every)
    sound_on = np.flatnonzero(plans["group_pair"] >= 0)
    cases = len(plans["row"])
    jobs = [(site_json, str(data_dir), str(hold_dir), int(case), [int(g) for g in sound_on[plans["group_ratio"][sound_on] == ratio]], moments)
            for case in np.argsort(-plans["size"], kind="stable") for ratio in np.unique(plans["group_ratio"][sound_on])]
    for name in SINGLE_THREAD:  # 每份活只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    shape = (cases, len(sound_on), len(moments), len(tones))
    columns = dict({name: np.full(shape, np.nan, complex) for name in COMPLEX}, **{name: np.full(shape, np.nan) for name in REAL},
                   **{f"held_{name}": np.full(shape[:3], np.nan, complex if name in COMPLEX else float) for name in HELD},
                   reached=np.zeros(shape[:3], bool))
    began, seconds = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for case, chosen, out, took in pool.imap_unordered(deformed_job, jobs):
            where = np.searchsorted(sound_on, chosen)
            for name, values in out.items():
                columns[name][case, where] = values
            seconds.append(took)
            print(f"start {case} groups {record['groups'][chosen[0]]}… done, {took:.0f} s; {len(seconds)}/{len(jobs)}, "
                  f"{time.perf_counter() - began:.0f} s", flush=True)
    np.savez_compressed(out_dir / "DEFORMED.npz", tones_Hz=tones, groups=np.array([record["groups"][g] for g in sound_on]),
                        group_pair=plans["group_pair"][sound_on], group_ratio=plans["group_ratio"][sound_on], moments=moments,
                        times_s=moments * every * sim["fixed_step_s"], pair_axis=plans["pair_axis"], seed=plans["seed"], step=plans["step"],
                        size=plans["size"], held_tone_Hz=np.stack([plans[f"{record['groups'][g]}_tone_Hz"] for g in sound_on], axis=1), **columns)
    kept = dict(hold_dir=str(hold_dir), data_dir=str(Path(data_dir).resolve()), starts=cases, groups=len(sound_on), moments=len(moments),
                tones=len(tones), states=int(columns["reached"].sum()), force_evaluations=int(columns["reached"].sum()) * (len(tones) + 1),
                workers=workers, jobs=len(jobs), seconds_wall=round(time.perf_counter() - began, 1),
                seconds_per_job=[round(v, 1) for v in seconds], smallest_check_value=float(np.nanmin(columns["smallest"])))
    (out_dir / "DEFORMED.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(kept)


if __name__ == "__main__":
    if sys.argv[1] in ("deformed", "halves"):
        dict(deformed=deformed, halves=halves)[sys.argv[1]](sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
