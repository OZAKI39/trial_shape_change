"""阻力算法的“不走时间步”核对：同一份声力，在几种阻力算法下让团平移多快、往零线上压扁多快；一个粒子、一小块粒子
从团上脱离的那一刻速度跳不跳。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.flow speeds FLOW_JSON SITE_JSON OUT_DIR   平移、压扁的快慢（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.flow detach FLOW_JSON SITE_JSON OUT_DIR   脱离那一刻的速度（OUT_DIR 是 speeds 用过的那个）
    python -m worldmodel.planner.flow switching FLOW_JSON SITE_JSON OUT_DIR   换一次音调要多久（OUT_DIR 同上）
    python -m worldmodel.planner.flow turn FLOW_JSON SITE_JSON OUT_DIR        粘成的一块转得对不对（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.flow wall FLOW_JSON SITE_JSON OUT_DIR        通道壁的修正接得对不对（OUT_DIR 必须是新文件夹）
数都在 configs/flow_test.json。

为什么要做：
    仿真器里一个粒子（一组 16 个泡）的速度 = 它受的力 ÷ 它自己在水里的阻力。原来阻力半径取组内各泡半径之和（约 28 微米），
    团被拖着整个走时慢了上百倍；“整团阻力”（cluster_drag = body）把连在一起的一块粒子的整体平移改成按实心球算，可是块内
    粒子之间的相对运动（变形）没有改，还是按 28 微米算。于是平移和变形的快慢差了几十倍。2026-12-14 仿真器加了两个运行开关：
        particle_drag = contact   粒子的阻力半径用接触半径（约 4.6 微米）
        cluster_drag = rpy        每个粒子的速度里算上别的粒子带起来的水流（Rotne–Prager–Yamakawa 公式；
                                  hydrodynamics.interaction_force），平移、变形用同一套算法
    这里不走时间步，直接用仿真器自己的那几个函数，把几种算法下“没有接触时该有的速度”算出来比。

几种算法（LAWS；速度 = (力 + 附加力) ÷ (6π × 黏度 × 阻力半径)）：
    each           每个粒子各受各的，阻力半径 = 组内各泡半径之和（最早的算法）
    contact        每个粒子各受各的，阻力半径 = 接触半径
    body           整团阻力，阻力半径 = 组内各泡半径之和（2026-12-13 起样本生成器用的）
    contact_body   整团阻力，阻力半径 = 接触半径
    rpy            粒子间流体相互影响（这时没有接触的速度和阻力半径取哪种无关）
    contact_rpyb   粒子间流体相互影响，另把粘在一起（表面相隔不到粘力的作用范围）的一块粒子在算水流时当成不变形的一块：只有整块
                   受的合力带起水流，附加力整块加起来再按各自的阻力分回去（cluster_drag = rpy_bonded），阻力半径 = 接触半径

speeds（每个起点）：
    力         simulate.force_model（仿真器在一条运行里算力用的同一个对象）给的声力（主声力 + 泡和泡之间的声力；不含粘力、浮力，
               它们在压实的团里由接触顶住，不走时间步时算不出来）。声阱 = 三对喇叭合成的线形声阱（同 planner/drag.py）
    平移       声阱放在离团的中心 offset_um 处，团里各粒子的速度按泡数平均，取沿头一对连线的那一份（微米每秒）
    压扁       声阱正好压在团的中心，团沿连线方向的大小每秒相对变多少（1/s，负 = 变小；算法同 spectrum.Start.read 的 rate_along）
    均匀的力   只留主要的团的粒子，每个粒子受同样大的力：rpy 下的平均速度 ÷ 同样大的实心球的速度（实心球的半径同整团阻力），
               和各粒子的速度 ÷ 平均速度的最小、最大值
    用时       hydrodynamics.interaction_force、body_drag_force 在这个起点的全部粒子上调用一次要几毫秒（重复 timing_repeats 次取中位数）
  写出 OUT_DIR/SPEEDS.npz（第一维都是起点，几批起点接在一起）：
    batch, case                  第几批（SPEEDS.json 的 batches 里第几个）、这一批里第几个起点
    particles, all_particles, bubbles, diameter_um   主要的团有几个粒子、画面里一共几个粒子、主要的团有几个泡、从上往下看的直径
    touching                     主要的团每个粒子平均挨着几个邻居
    each_um, contact_um, body_um     三种阻力半径：组内各泡半径之和加起来、接触半径加起来、整团当成实心球
    translate_um_s, squeeze_per_s    平移、压扁（起点 × LAWS）
    uniform_over_solid, uniform_low, uniform_high   均匀的力那三个数
    rpy_ms, body_ms              用时
  和 OUT_DIR/FIELDS.npz（画图用）：<批>_<起点>_x_um（主要的团各粒子相对团中心的位置）、_r_um（接触半径）、_axis（连线方向）、
    _v_<算法>（声阱压在团的中心时各粒子相对整团的速度，微米每秒）

detach（设置里 detach.cases 的那几个起点；只留主要的团的粒子）：
    要脱离的那一份 = 团沿连线方向最靠外的那个粒子，和离它最近的几个粒子，一共 1、2、4 …… 个（piece_particles；超过团的一半的不算）。
    把这一份沿连线往外挪开 gap（0 到 gaps_um），只给这一份的每个粒子一个往外的力，别的粒子不受力。量这一份相对其余粒子的
    速度（沿连线，按粒子平均），写成“每个粒子各受各的、阻力半径取组内各泡半径之和”时的几倍。四种算法：body（现状）、
    contact_body（只做 1a）、rpy（做了 1b）、contact_rpyb（1a + 1b，粘在一起的粒子当成不变形的一块）。
    另外照这个速度把这一份一小步一小步挪出去（两份各自当成不变形的一块；不算接触、粘力、声力），得到缝随时间怎么变。
  写出 OUT_DIR/DETACH.npz：
    case, piece_particles        哪几个起点；脱离的那一份各有几个粒子
    piece_radius_um              这一份当成实心球的半径（起点 × 份；团太小分不出这么大的一份时是 NaN，下同）
    gaps_um, speed               挪开多远；速度是几倍（起点 × 份 × DETACH_LAWS × gap）
    unlink_um                    挪开多远时这一份和其余粒子不再算连着（起点 × 份；连着 = 有两个粒子中心相隔不到半径之和的 1.25 倍，
                                 同仿真器的整团阻力）
    jump                         不再连着的前后一格，速度变成几倍（起点 × 份 × DETACH_LAWS）
    times_s, gap_um              一小步一小步挪出去：每一刻缝有多大（起点 × 份 × DETACH_LAWS × 时刻）
    <起点>_x_um, _r_um, _axis, _piece_<几个>   画图用：各粒子相对团中心的位置、接触半径、连线方向、哪些粒子是脱离的那一份

switching（设置里 switching.cases 的那几个起点；“一步里弄松和声阱交替”之前先量的开销）：
    仿真器每换一次音调，要按新音调重建声场、重算零压响应，并把每个泡的振动带到新音调上（forces.CPUForces.set_frequency）。
    这里用仿真器算力的同一个对象，在 switching.tones_Hz 的两个音调之间来回换 repeats 次，量：建新音调的声源要多久、
    set_frequency 要多久、换完以后头一次算力要多久、第二次算力要多久；另量不换音调时算一次力要多久。都取中位数（毫秒）。
  写出 OUT_DIR/SWITCH.json

turn（设置里 turn.batch 的每个起点；2026-12-14，仿真器加了 cluster_drag = rpy_bonded_turn 以后的核对，调整清单 A3）：
    rpy_bonded 只把粘成的一块的平移按不变形的一块算，转动还是每个粒子自己的力 ÷ 自己的阻力；rpy_bonded_turn 把转动也按不变形的一块算。
    每个起点取主要的团里最大的一块（表面相隔不到粘力的作用范围的粒子连成一块），不走时间步，阻力半径用接触半径，比两种开关：
        绕竖直轴转      给每个粒子“绕块的中心、绕竖直轴转”的那一圈力（力 = 自己的阻力 × 该有的速度），量块转多快，
                        除以这一块严格当成不变形的一块时该转多快（rigid_motion）
        均匀的拉力      每个粒子受同样大的力：两种开关下块的平均速度差多少
        成对抵消的力    块里每一对粘着的粒子互相推（各 pair_force_pN，合力、合力矩都是 0）：附加力该是 0
        上面有通道顶    在块的顶上加一面平壁（块靠着它）：绕竖直轴转得多快 ÷ 没有顶时；再给一个让块倾斜的力矩（绕水平轴），附加力该是 0
    用时：turn.timing_batch 里粒子最多的那个起点，hydrodynamics.interaction_force 两种开关各调用一次要几毫秒（重复 timing_repeats 次取中位数）
  写出 OUT_DIR/TURN.npz（第一维是起点）：
    case, particles, block_particles, diameter_um     第几个起点；主要的团、最大的一块各有几个粒子；主要的团的直径
    turn_over_rigid                 绕竖直轴转的快慢 ÷ 严格按不变形的一块算的（起点 × 2：rpy_bonded、rpy_bonded_turn）
    uniform_difference              均匀的拉力下，rpy_bonded_turn 的块的平均速度 ÷ rpy_bonded 的 − 1
    paired_extra_over_force         成对抵消的力下，附加力最大的那个粒子的附加力 ÷ pair_force_pN（起点 × 2）
    ceiling_turn_over_free          有通道顶时绕竖直轴转的快慢 ÷ 没有顶时（rpy_bonded_turn）
    ceiling_tilt_extra_over_force   有通道顶、让块倾斜的力矩下，附加力最大的 ÷ 所给的力最大的（rpy_bonded_turn）
  和 OUT_DIR/TURN.json（设置、用时）

wall（设置里 wall.batch 的每个起点；2026-12-14，仿真器加了运行开关 wall_strength 以后的核对，“小批试算之后的改动清单”改动 2）：
    仿真器里粘成的每一块的整体运动除以 1 + 强弱 ×（K − 1），K = 圆管公式的倍数（块的直径 ÷ 通道的高），封顶 10。
    每个起点取主要的团里最大的一块，不走时间步，阻力半径用接触半径，两种开关（rpy_bonded、rpy_bonded_turn）都核对：
        强弱为 0      wall_strength 写 0 和不写，附加力逐位相同
        均匀的拉力    每个粒子受同样大的力：强弱为 s 时块的平均速度 × 这一块的系数 ÷ 强弱为 0 时的 − 1，该是 0
        块内相对速度  每个粒子受各不相同的随机的力：强弱为 s 和为 0 的速度之差该是整块的同一个“平移 + 转动”
                      （rpy_bonded 时只有平移）；差里不属于它的那一份 ÷ 强弱为 0 时块内最大的相对速度，该是 0
        上面有通道顶  块靠着一面平壁时，均匀的横向拉力下同样核对一次
  写出 OUT_DIR/WALL.npz（第一维是起点）：
    case, particles, block_particles     第几个起点；主要的团、最大的一块各有几个粒子
    block_diameter_um, tube_factor       这一块的直径（2 × hydrodynamics.block_radii）、圆管公式的倍数 K（封顶以后）
    strengths                            核对了哪几个强弱（不含 0）
    identical                            强弱写 0 和不写逐位相同（起点 × 2 种开关）
    uniform_error, ceiling_error         均匀的拉力那一项、上面有通道顶那一项（起点 × 2 种开关 × 强弱）
    relative_error                       块内相对速度那一项（起点 × 2 种开关 × 强弱）
  和 OUT_DIR/WALL.json（设置、通道的高、用时）
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from microbubble.hydrodynamics import BODY_LINK_OVER_SUM, TUBE_FACTOR_TOP, block_radii, body_drag_force, interaction_force, tube_factor
from workflows import f10ag

from ..datagen import chip, helmet, simulate
from . import drag, loosen

LAWS = ("each", "contact", "body", "contact_body", "rpy", "contact_rpyb")
DETACH_LAWS = ("body", "contact_body", "rpy", "contact_rpyb")


def free_velocity(law, x, force, radii_m, members_m, walls, viscosity, bond_gap_m=None):
    """这种算法下没有接触时每个粒子的速度（粒子 × 3，米每秒）。radii_m：接触半径；members_m：组内各泡半径之和；
    bond_gap_m：粘力的作用范围（只有名字以 rpyb 结尾的算法用）。"""
    own = radii_m if law.startswith("contact") else members_m
    extra = 0.0
    if law.endswith("body"):
        extra = body_drag_force(x, force, radii_m, own, walls)
    if law.endswith("rpy"):
        extra = interaction_force(x, force, radii_m, own, walls)
    if law.endswith("rpyb"):
        extra = interaction_force(x, force, radii_m, own, walls, bond_gap_m)
    return (force + extra) / (6 * np.pi * viscosity * own[:, None])


def solid_radius_m(positions_m, radii_m):
    """一块粒子当成实心球时的半径（算法同仿真器的 hydrodynamics.body_drag_force；只有一两个粒子时也能算）。"""
    away = positions_m - positions_m.mean(axis=0)
    deviations = np.sqrt(np.clip(np.linalg.eigvalsh(away.T @ away / len(away)), 0.0, None))
    return max(np.sqrt(5) * np.cbrt(deviations.prod()), np.cbrt((radii_m**3).sum()))


def squeeze_rate(away, velocity, weights, direction):
    """团沿 direction 方向的大小每秒相对变多少（1/s）。away：各粒子离团的中心多远；velocity：各粒子的速度。"""
    relative = velocity - weights @ velocity
    return weights @ ((away @ direction) * (relative @ direction)) / (weights @ (away @ direction) ** 2)


def rigid_motion(x, radii_m, force, centre):
    """一块粒子严格当成不变形的一块时，在这些力下怎么动。粒子两两之间用和仿真器同一套 Rotne–Prager–Yamakawa 公式
    （hydrodynamics.interaction_force；挨得比相切还近的按相切算），要求各粒子的速度是同一个“平移 + 转动”，解出来。
    返回 (平移速度, 角速度)，都已乘 6π × 黏度；转动绕 centre。"""
    apart = x[:, None] - x[None]
    distance = np.linalg.norm(apart, axis=2)
    np.fill_diagonal(distance, 1.0)
    unit = apart / distance[:, :, None]
    r = np.maximum(distance, radii_m[:, None] + radii_m[None])
    squares = radii_m[:, None] ** 2 + radii_m[None] ** 2
    same, along = 0.75 / r * (1 + squares / (3 * r * r)), 0.75 / r * (1 - squares / (r * r))
    np.fill_diagonal(same, 0.0)
    np.fill_diagonal(along, 0.0)
    count = len(x)
    mobility = (np.einsum("i,ij,ab->iajb", 1 / radii_m, np.eye(count), np.eye(3)) + np.einsum("ij,ab->iajb", same, np.eye(3))
                + np.einsum("ij,ija,ijb->iajb", along, unit, unit)).reshape(3 * count, 3 * count)
    arm = x - centre
    # 每个粒子的速度 = 平移 + 角速度 × 它离中心的位置
    as_one = np.concatenate([np.tile(np.eye(3), (count, 1, 1)), np.cross(np.eye(3)[None], arm[:, None, :]).transpose(0, 2, 1)],
                            axis=2).reshape(3 * count, 6)
    motion = np.linalg.solve(as_one.T @ np.linalg.solve(mobility, as_one), as_one.T @ force.ravel())
    return motion[:3], motion[3:]


def fitted_turn(x, weights, velocity):
    """最接近这些速度的“平移 + 转动”里的角速度（按 weights 加权的最小二乘，绕按 weights 加权的中心；同 interaction_force 里的拟合）。"""
    arm = x - np.average(x, axis=0, weights=weights)
    relative = velocity - np.average(velocity, axis=0, weights=weights)
    inertia = (weights[:, None, None] * ((arm**2).sum(axis=1)[:, None, None] * np.eye(3) - arm[:, :, None] * arm[:, None, :])).sum(axis=0)
    return np.linalg.pinv(inertia) @ (weights[:, None] * np.cross(arm, relative)).sum(axis=0)


def turn(flow_json, site_json, out_dir):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    settings, site = json.loads(Path(flow_json).read_text()), json.loads(Path(site_json).read_text())
    out_dir, rules = Path(out_dir), settings["turn"]
    out_dir.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    bond_gap_m = f10ag.load_pretrain_policy(Path(site["simulator_root"]))["adhesion"]["range_m"]
    batch = settings["batches"][rules["batch"]]
    plans = np.load(Path(batch["plans_dir"]) / "PLANS.npz")
    names = ("case", "particles", "block_particles", "diameter_um", "turn_over_rigid", "uniform_difference", "paired_extra_over_force",
             "ceiling_turn_over_free", "ceiling_tilt_extra_over_force")
    rows = {name: [] for name in names}
    upright, level = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    for k in range(len(plans["seed"])):
        scene = drag.Scene(site, Path(batch["data_dir"]), plans, k, settings["trap"])
        x, a = scene.positions_m[scene.inside], scene.start["radii_m"][scene.inside]
        gap = np.linalg.norm(x[:, None] - x[None], axis=2) - a[:, None] - a[None]
        np.fill_diagonal(gap, np.inf)
        label = connected_components(csr_matrix(gap < bond_gap_m), directed=False)[1]
        largest = label == np.bincount(label).argmax()
        x, a, bonded = x[largest], a[largest], (gap < bond_gap_m)[largest][:, largest]
        centre = np.average(x, axis=0, weights=a)
        arm = x - centre

        def moved(force, turning, walls=None):
            """(各粒子的速度 × 6π × 黏度, 附加力)：阻力半径用接触半径。"""
            extra = interaction_force(x, force, a, a, walls, bond_gap_m, turning)
            return (force + extra) / a[:, None], extra

        spin = a[:, None] * np.cross(upright, arm)                                   # 每个粒子各受各的时，正好让块绕竖直轴转 1 弧度每秒
        exact = rigid_motion(x, a, spin, centre)[1] @ upright
        turned = [fitted_turn(x, a, moved(spin, turning)[0]) @ upright / exact for turning in (False, True)]
        even = np.tile(1e-12 * level, (len(x), 1))                                   # 每个粒子 1 pN，横着拉
        mean = [np.average(moved(even, turning)[0], axis=0, weights=a) @ even[0] for turning in (False, True)]
        first, second = np.nonzero(np.triu(bonded))
        pushed = np.zeros_like(x)
        along = (x[first] - x[second]) / np.linalg.norm(x[first] - x[second], axis=1, keepdims=True)
        np.add.at(pushed, first, rules["pair_force_pN"] * 1e-12 * along)
        np.add.at(pushed, second, -rules["pair_force_pN"] * 1e-12 * along)
        paired = [np.linalg.norm(moved(pushed, turning)[1], axis=1).max() / (rules["pair_force_pN"] * 1e-12) for turning in (False, True)]
        ceiling = (upright[None], np.array([(x[:, 2] + a).max() + 1e-9]))            # 块的顶上加一面平壁，块靠着它
        under = fitted_turn(x, a, moved(spin, True, ceiling)[0]) @ upright / exact
        tilt = a[:, None] * np.cross(level, arm)
        tilted = np.linalg.norm(moved(tilt, True, ceiling)[1], axis=1).max() / np.linalg.norm(tilt, axis=1).max()
        gaps = loosen.surface_gaps(scene.positions_m * 1e6, scene.start["radii_m"] * 1e6)
        diameter = loosen.state(scene.positions_m * 1e6, gaps, scene.inside, scene.bubbles)[3]
        for name, value in zip(names, (k, int(scene.inside.sum()), int(largest.sum()), diameter, turned, mean[1] / mean[0] - 1, paired,
                                       under / turned[1], tilted)):
            rows[name].append(value)
        print(f"start {k}: block {int(largest.sum())}/{int(scene.inside.sum())} particles, turn ÷ rigid {turned[0]:.2f} -> {turned[1]:.2f}, "
              f"uniform {mean[1] / mean[0] - 1:+.4f}, paired {paired[0]:.1e} {paired[1]:.1e}, ceiling {under / turned[1]:.2f}, tilt {tilted:.1e}", flush=True)
    # 用时：粒子最多的那个起点的全部粒子
    batch = settings["batches"][rules["timing_batch"]]
    plans = np.load(Path(batch["plans_dir"]) / "PLANS.npz")
    scenes = [drag.Scene(site, Path(batch["data_dir"]), plans, k, settings["trap"]) for k in range(len(plans["seed"]))]
    scene = max(scenes, key=lambda one: len(one.positions_m))
    x, a = scene.positions_m, scene.start["radii_m"]
    walls = chip.load_cavity(Path(site["simulator_root"]), scene.cfg["chip"]["apparatus"]).lumen.trunk_walls()
    force = np.random.default_rng(0).normal(0.0, 1e-11, x.shape)
    took = []
    for turning in (False, True):
        laps = []
        for _ in range(settings["timing_repeats"]):
            lap = time.perf_counter()
            interaction_force(x, force, a, a, walls, bond_gap_m, turning)
            laps.append(time.perf_counter() - lap)
        took.append(1e3 * float(np.median(laps)))
    table = {name: np.array(values) for name, values in rows.items()}
    np.savez_compressed(out_dir / "TURN.npz", **table)
    (out_dir / "TURN.json").write_text(json.dumps(dict(
        test="turning of a bonded block without time stepping", settings=settings, bond_gap_m=bond_gap_m, laws=["rpy_bonded", "rpy_bonded_turn"],
        timing=dict(particles=int(len(x)), rpy_bonded_ms=took[0], rpy_bonded_turn_ms=took[1]),
        seconds=round(time.perf_counter() - began, 1)), indent=1, ensure_ascii=False) + "\n")
    low_high = lambda values: (float(np.min(values).round(3)), float(np.median(values).round(3)), float(np.max(values).round(3)))
    print(len(table["case"]), "starts; block particles", table["block_particles"].min(), table["block_particles"].max(),
          "\n turn ÷ rigid (min, median, max): rpy_bonded", low_high(table["turn_over_rigid"][:, 0]), "rpy_bonded_turn", low_high(table["turn_over_rigid"][:, 1]),
          "\n uniform pull, mean velocity difference:", low_high(np.abs(table["uniform_difference"])),
          "\n pair-cancelling forces, largest extra ÷ force:", table["paired_extra_over_force"].max(axis=0),
          "\n ceiling: turn ÷ free", low_high(table["ceiling_turn_over_free"]), "; tilt extra ÷ force", table["ceiling_tilt_extra_over_force"].max(),
          "\n timing:", len(x), "particles,", [round(v, 1) for v in took], "ms")


def wall(flow_json, site_json, out_dir):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    settings, site = json.loads(Path(flow_json).read_text()), json.loads(Path(site_json).read_text())
    out_dir, rules = Path(out_dir), settings["wall"]
    out_dir.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    bond_gap_m = f10ag.load_pretrain_policy(Path(site["simulator_root"]))["adhesion"]["range_m"]
    batch = settings["batches"][rules["batch"]]
    plans = np.load(Path(batch["plans_dir"]) / "PLANS.npz")
    strengths = rules["strengths"]
    names = ("case", "particles", "block_particles", "block_diameter_um", "tube_factor", "identical", "uniform_error", "ceiling_error", "relative_error")
    rows = {name: [] for name in names}
    upright, level = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    rng = np.random.default_rng(0)
    for k in range(len(plans["seed"])):
        scene = drag.Scene(site, Path(batch["data_dir"]), plans, k, settings["trap"])
        height_m = 2 * scene.stem["half_depth_m"]
        x, a = scene.positions_m[scene.inside], scene.start["radii_m"][scene.inside]
        gap = np.linalg.norm(x[:, None] - x[None], axis=2) - a[:, None] - a[None]
        np.fill_diagonal(gap, np.inf)
        label = connected_components(csr_matrix(gap < bond_gap_m), directed=False)[1]
        largest = label == np.bincount(label).argmax()
        x, a = x[largest], a[largest]
        diameter_m = 2 * block_radii(x, a, np.zeros(len(x), int))[0]
        factor = min(float(tube_factor(diameter_m / height_m)), TUBE_FACTOR_TOP)
        even = np.tile(1e-12 * level, (len(x), 1))                                   # 每个粒子 1 pN，横着拉
        mixed = rng.normal(0.0, 1e-11, x.shape)                                      # 每个粒子各不相同的力
        ceiling = (upright[None], np.array([(x[:, 2] + a).max() + 1e-9]))            # 块的顶上加一面平壁，块靠着它
        same, uniform, under, relative = [], [], [], []
        for turning in (False, True):

            def moved(force, strength, walls=None):
                """各粒子的速度 × 6π × 黏度：阻力半径用接触半径。"""
                return (force + interaction_force(x, force, a, a, walls, bond_gap_m, turning, strength, height_m)) / a[:, None]

            same.append(all(np.array_equal(interaction_force(x, force, a, a, walls, bond_gap_m, turning),
                                           interaction_force(x, force, a, a, walls, bond_gap_m, turning, 0.0, height_m))
                            for force in (even, mixed) for walls in (None, ceiling)))
            free, held, plain = moved(even, 0.0), moved(even, 0.0, ceiling), moved(mixed, 0.0)
            inner = np.linalg.norm(plain - np.average(plain, axis=0, weights=a), axis=1).max()
            uniform.append([np.average(moved(even, s), axis=0, weights=a) @ level * (1 + s * (factor - 1)) / (np.average(free, axis=0, weights=a) @ level) - 1
                            for s in strengths])
            under.append([np.average(moved(even, s, ceiling), axis=0, weights=a) @ level * (1 + s * (factor - 1))
                          / (np.average(held, axis=0, weights=a) @ level) - 1 for s in strengths])
            left = []
            for s in strengths:
                change = moved(mixed, s) - plain
                arm = x - np.average(x, axis=0, weights=a)
                as_one = np.average(change, axis=0, weights=a) + (np.cross(fitted_turn(x, a, change), arm) if turning else 0.0)
                left.append(np.linalg.norm(change - as_one, axis=1).max() / inner)
            relative.append(left)
        for name, value in zip(names, (k, int(scene.inside.sum()), int(largest.sum()), diameter_m * 1e6, factor, same, uniform, under, relative)):
            rows[name].append(value)
        print(f"start {k}: block {int(largest.sum())}/{int(scene.inside.sum())} particles, diameter {diameter_m * 1e6:.1f} um, factor {factor:.2f}, "
              f"identical {same}, uniform {np.abs(uniform).max():.1e}, ceiling {np.abs(under).max():.1e}, relative {np.max(relative):.1e}", flush=True)
    table = {name: np.array(values) for name, values in rows.items()}
    np.savez_compressed(out_dir / "WALL.npz", strengths=np.array(strengths), **table)
    (out_dir / "WALL.json").write_text(json.dumps(dict(
        test="wall factor on bonded blocks without time stepping", settings=settings, bond_gap_m=bond_gap_m, channel_height_m=height_m,
        laws=["rpy_bonded", "rpy_bonded_turn"], seconds=round(time.perf_counter() - began, 1)), indent=1, ensure_ascii=False) + "\n")
    print(len(table["case"]), "starts; block diameter um", table["block_diameter_um"].min().round(1), table["block_diameter_um"].max().round(1),
          "; factor", table["tube_factor"].min().round(2), table["tube_factor"].max().round(2),
          "\n strength 0 written or not, bit-identical:", int(table["identical"].sum()), "of", table["identical"].size,
          "\n uniform pull, largest |mean velocity x factor / original - 1|:", np.abs(table["uniform_error"]).max(),
          "\n same under a ceiling:", np.abs(table["ceiling_error"]).max(),
          "\n relative velocities inside the block, largest change / largest relative velocity:", table["relative_error"].max())


def speeds(flow_json, site_json, out_dir):
    settings, site = json.loads(Path(flow_json).read_text()), json.loads(Path(site_json).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    names = ("batch", "case", "particles", "all_particles", "bubbles", "diameter_um", "touching", "each_um", "contact_um", "body_um",
             "translate_um_s", "squeeze_per_s", "uniform_over_solid", "uniform_low", "uniform_high", "rpy_ms", "body_ms")
    rows, fields = {name: [] for name in names}, {}
    bond_gap_m = f10ag.load_pretrain_policy(Path(site["simulator_root"]))["adhesion"]["range_m"]
    for b, (label, batch) in enumerate(settings["batches"].items()):
        plans = np.load(Path(batch["plans_dir"]) / "PLANS.npz")
        for k in range(len(plans["seed"])):
            scene = drag.Scene(site, Path(batch["data_dir"]), plans, k, settings["trap"])
            inside, weights, axis = scene.inside, scene.weights, scene.axis
            x, radii_m = scene.positions_m, scene.start["radii_m"]
            members_m = np.bincount(scene.start["member_group"], weights=scene.start["member_radii_m"], minlength=len(radii_m))
            walls = chip.load_cavity(Path(site["simulator_root"]), scene.cfg["chip"]["apparatus"]).lumen.trunk_walls()
            forces = simulate.force_model(site, scene.cfg, scene.discs, scene.start, scene.record["start"]["adhesion_force_N"], scene.trap["tone_Hz"])
            viscosity = forces.physics.viscosity_Pa_s
            sound = []
            for one in scene.knobs([0.0, settings["offset_um"]]):         # 声阱压在团的中心、挪开 offset_um
                forces.control(one["amplitude_Pa_eq"], one["timing_rad"])
                got = forces(x)
                sound.append(got["primary_force_N"] + got["secondary_force_N"])
            forces.response.close()
            away = x[inside] - scene.centre_m
            translate, squeeze = [], []
            for law in LAWS:
                centred = free_velocity(law, x, sound[0], radii_m, members_m, walls, viscosity, bond_gap_m)[inside]
                translate.append(weights @ free_velocity(law, x, sound[1], radii_m, members_m, walls, viscosity, bond_gap_m)[inside] @ axis * 1e6)
                squeeze.append(squeeze_rate(away, centred, weights, axis))
                fields[f"{label}_{k:02d}_v_{law}"] = ((centred - weights @ centred) * 1e6).astype(np.float32)
            fields[f"{label}_{k:02d}_x_um"], fields[f"{label}_{k:02d}_r_um"] = (away * 1e6).astype(np.float32), (radii_m[inside] * 1e6).astype(np.float32)
            fields[f"{label}_{k:02d}_axis"] = axis
            # 均匀的力：只留主要的团，每个粒子 1 pN，沿连线
            even = np.tile(1e-12 * axis, (int(inside.sum()), 1))
            alone = free_velocity("rpy", x[inside], even, radii_m[inside], members_m[inside], None, viscosity) @ axis
            body_m = solid_radius_m(x[inside], radii_m[inside])
            solid = even.sum(axis=0) @ axis / (6 * np.pi * viscosity * body_m)
            took = {}
            for name, function in (("rpy", interaction_force), ("body", body_drag_force)):
                laps = []
                for _ in range(settings["timing_repeats"]):
                    lap = time.perf_counter()
                    function(x, sound[1], radii_m, members_m, walls)
                    laps.append(time.perf_counter() - lap)
                took[name] = 1e3 * np.median(laps)
            gap = loosen.surface_gaps(x * 1e6, radii_m * 1e6)
            touching, _, _, diameter, _ = loosen.state(x * 1e6, gap, inside, scene.bubbles)
            for name, value in zip(names, (b, k, int(inside.sum()), len(x), int(scene.bubbles[inside].sum()), diameter, touching,
                                           members_m[inside].sum() * 1e6, radii_m[inside].sum() * 1e6, body_m * 1e6, translate, squeeze,
                                           alone.mean() / solid, alone.min() / alone.mean(), alone.max() / alone.mean(), took["rpy"], took["body"])):
                rows[name].append(value)
            print(f"{label} {k + 1}/{len(plans['seed'])}, {time.perf_counter() - began:.0f} s", flush=True)
    np.savez_compressed(out_dir / "SPEEDS.npz", **{name: np.array(values) for name, values in rows.items()})
    np.savez_compressed(out_dir / "FIELDS.npz", **fields)
    (out_dir / "SPEEDS.json").write_text(json.dumps(dict(
        test="drag laws without time stepping", settings=settings, batches=list(settings["batches"]), laws=LAWS, bond_gap_m=bond_gap_m,
        seconds=round(time.perf_counter() - began, 1)), indent=1, ensure_ascii=False) + "\n")
    table = {name: np.array(values) for name, values in rows.items()}
    for b, label in enumerate(settings["batches"]):
        some = table["batch"] == b
        over = lambda values, law: (values[some, LAWS.index(law)] / values[some, 0])
        print(label, int(some.sum()), "starts; diameter", table["diameter_um"][some].min().round(0), table["diameter_um"][some].max().round(0),
              "\n translate ÷ each:", {law: (over(table["translate_um_s"], law).min().round(1), over(table["translate_um_s"], law).max().round(1)) for law in LAWS[1:]},
              "\n squeeze ÷ each:", {law: (over(table["squeeze_per_s"], law).min().round(2), over(table["squeeze_per_s"], law).max().round(2)) for law in LAWS[1:]},
              "\n rpy ÷ body (trap):", (over(table["translate_um_s"], "rpy") / over(table["translate_um_s"], "body")).round(2),
              "\n uniform force, rpy ÷ solid sphere:", table["uniform_over_solid"][some].round(2),
              "\n rpy ms:", table["rpy_ms"][some].round(1))


def detach(flow_json, site_json, out_dir):
    settings, site = json.loads(Path(flow_json).read_text()), json.loads(Path(site_json).read_text())
    out_dir, rules = Path(out_dir), settings["detach"]
    batch = settings["batches"][rules["batch"]]
    plans = np.load(Path(batch["plans_dir"]) / "PLANS.npz")
    viscosity = json.loads((Path(batch["plans_dir"]) / "PLANS.json").read_text())["viscosity_Pa_s"]
    bond_gap_m = f10ag.load_pretrain_policy(Path(site["simulator_root"]))["adhesion"]["range_m"]
    counts = rules["piece_particles"]
    gaps_um = np.arange(0.0, rules["gaps_um"] + rules["gap_step_um"] / 2, rules["gap_step_um"])
    times_s = np.arange(round(rules["duration_s"] / rules["step_s"]) + 1) * rules["step_s"]
    shape = (len(rules["cases"]), len(counts))
    table = dict(piece_radius_um=np.full(shape, np.nan), unlink_um=np.full(shape, np.nan),
                 speed=np.full(shape + (len(DETACH_LAWS), len(gaps_um)), np.nan), jump=np.full(shape + (len(DETACH_LAWS),), np.nan),
                 gap_um=np.full(shape + (len(DETACH_LAWS), len(times_s)), np.nan))
    kept = {}
    for c, k in enumerate(rules["cases"]):
        scene = drag.Scene(site, Path(batch["data_dir"]), plans, k, settings["trap"])
        inside, axis = scene.inside, scene.axis
        x0, radii_m = scene.positions_m[inside], scene.start["radii_m"][inside]
        members_m = np.bincount(scene.start["member_group"], weights=scene.start["member_radii_m"], minlength=len(inside))[inside]
        outermost = np.argmax(x0 @ axis)                                 # 沿连线最靠外的那个粒子
        nearest = np.argsort(np.linalg.norm(x0 - x0[outermost], axis=1), kind="stable")   # 从它自己排起，由近到远
        kept.update({f"{k:02d}_x_um": (x0 - scene.centre_m) * 1e6, f"{k:02d}_r_um": radii_m * 1e6, f"{k:02d}_axis": axis})
        for p, count in enumerate(counts):
            if count > len(x0) // 2:                                     # 这个团太小，分不出这么大的一份
                continue
            piece = np.zeros(len(x0), bool)
            piece[nearest[:count]] = True
            kept[f"{k:02d}_piece_{count:02d}"] = piece
            force = np.where(piece[:, None], rules["force_pN"] * 1e-12 * axis, 0.0)
            unit = rules["force_pN"] * 1e-12 / (6 * np.pi * viscosity * members_m[piece].mean())   # 每个粒子各受各的时这一份的速度
            reach = BODY_LINK_OVER_SUM * (radii_m[piece][:, None] + radii_m[~piece][None])

            def apart(gap_m, law):
                """这一份挪开 gap_m 以后：(它相对其余粒子的速度，米每秒；它和其余粒子还连不连着)。"""
                x = x0 + np.where(piece[:, None], gap_m * axis, 0.0)
                along = free_velocity(law, x, force, radii_m, members_m, None, viscosity, bond_gap_m) @ axis
                linked = (np.linalg.norm(x[piece][:, None] - x[~piece][None], axis=-1) < reach).any()
                return along[piece].mean() - along[~piece].mean(), linked

            table["piece_radius_um"][c, p] = solid_radius_m(x0[piece], radii_m[piece]) * 1e6
            first = np.flatnonzero([not apart(gap * 1e-6, "rpy")[1] for gap in gaps_um])
            table["unlink_um"][c, p] = gaps_um[first[0]] if len(first) else np.nan
            for w, law in enumerate(DETACH_LAWS):
                table["speed"][c, p, w] = [apart(gap * 1e-6, law)[0] / unit for gap in gaps_um]
                if len(first) and first[0] > 0:
                    table["jump"][c, p, w] = table["speed"][c, p, w, first[0]] / table["speed"][c, p, w, first[0] - 1]
                gap_m = 0.0
                table["gap_um"][c, p, w, 0] = 0.0
                for n in range(1, len(times_s)):                         # 一小步一小步挪出去
                    gap_m += rules["step_s"] * apart(gap_m, law)[0]
                    table["gap_um"][c, p, w, n] = gap_m * 1e6
        print(f"start {k} ({len(x0)} particles): pieces {counts}, unlink at {table['unlink_um'][c]} um; largest change between neighbouring gaps, "
              f"piece x {DETACH_LAWS}:\n", (table["speed"][c, :, :, 1:] / table["speed"][c, :, :, :-1]).max(axis=-1).round(1), flush=True)
    np.savez_compressed(out_dir / "DETACH.npz", case=np.array(rules["cases"]), piece_particles=np.array(counts), gaps_um=gaps_um, times_s=times_s,
                        **table, **kept)
    (out_dir / "DETACH.json").write_text(json.dumps(dict(test="speed of a piece leaving the cluster", settings=settings, laws=DETACH_LAWS,
                                                         bond_gap_m=bond_gap_m),
                                                    indent=1, ensure_ascii=False) + "\n")


def switching(flow_json, site_json, out_dir):
    settings, site = json.loads(Path(flow_json).read_text()), json.loads(Path(site_json).read_text())
    out_dir, rules = Path(out_dir), settings["switching"]
    batch = settings["batches"][rules["batch"]]
    plans = np.load(Path(batch["plans_dir"]) / "PLANS.npz")

    def lap(action):
        began = time.perf_counter()
        made = action()
        return 1e3 * (time.perf_counter() - began), made

    rows = []
    for k in rules["cases"]:
        scene = drag.Scene(site, Path(batch["data_dir"]), plans, k, settings["trap"])
        forces = simulate.force_model(site, scene.cfg, scene.discs, scene.start, scene.record["start"]["adhesion_force_N"], scene.trap["tone_Hz"])
        knobs, x = scene.knobs([0.0])[0], scene.positions_m
        forces.control(knobs["amplitude_Pa_eq"], knobs["timing_rad"])
        took = dict(steady=[lap(lambda: forces(x))[0] for _ in range(rules["repeats"])], source=[], set_frequency=[], first=[], second=[])
        for n in range(2 * rules["repeats"]):                              # 来回换：先换到第一个音调，再换回第二个……
            ms, source = lap(lambda: helmet.sound_source(scene.discs, rules["tones_Hz"][n % 2], site["field"], site["device"]))
            took["source"].append(ms)
            took["set_frequency"].append(lap(lambda: forces.set_frequency(source))[0])
            forces.control(knobs["amplitude_Pa_eq"], knobs["timing_rad"])
            took["first"].append(lap(lambda: forces(x))[0])
            took["second"].append(lap(lambda: forces(x))[0])
        forces.response.close()
        rows.append(dict(case=int(k), particles=int(len(x)), **{f"{name}_ms": float(np.median(values)) for name, values in took.items()},
                         **{f"{name}_to_{rules['tones_Hz'][which] / 1e3:.0f}_kHz_ms": float(np.median(took[name][which::2]))
                            for name in ("set_frequency", "first") for which in (0, 1)}))
        print(rows[-1], flush=True)
    (out_dir / "SWITCH.json").write_text(json.dumps(dict(test="cost of one frequency switch", settings=rules, starts=rows), indent=1) + "\n")


if __name__ == "__main__":
    dict(speeds=speeds, detach=detach, switching=switching, turn=turn, wall=wall)[sys.argv[1]](*sys.argv[2:])
