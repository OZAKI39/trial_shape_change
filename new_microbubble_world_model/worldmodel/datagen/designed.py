"""设计的动作：对准一个团的声阱，和随机的动作在同一条运行里交叉出现（2026-12-14，预训练数据生成前的调整清单 B1–B4）。

为什么要有：每一步的旋钮全部随机抽时，前面那些测试里管用的摆法（零点对准团、两对错开四分之一拍、三对合成）几乎抽不到，
规划程序最需要的那些动作上就没有样本。只加精确的设计动作，样本又会分成互不相连的两堆。所以设计的动作每一步都加扰动，
并且和随机的动作混在同一条运行里。数都在 configs/generator.json 的 designed；配置里没有这一节 = 全部随机，和以前一样。

一条运行的动作表（draw_plan，同一个 seed 得到同一张表）：
    这条运行里设计步占多少   从 share_choices（0、0.25、0.5、0.75、1）里取一个；0 = 以前那样的全随机运行，1 = 全是设计步
    每一步的类别             RANDOM 随机（旋钮照 helmet.draw_knobs 抽的，不改）、DESIGNED 设计、RESCUE 捞回来（见下）
    设计步                   抽到设计时，同一种声阱连着保持 hold_steps（1–4）步，再换一种。一抽就是连着几步，所以每抽一次是
                             “设计”的概率取 share ÷（平均连着的步数 −（平均连着的步数 − 1）× share），设计步平均才占 share
    声阱的种类（KINDS）      line 线形：这条运行的头一对喇叭，波谷对准；cross 换方向的线形：垂直的那一对；
                             point 点形：两对都是波谷、错开四分之一拍。每一段再抽开一对还是三对合成（fan = 0 或 1）。
                             头一对是哪一对，每条运行抽一次（8 对里取一对）
    对准哪个团               每一段开头那一步，画面里面积最大的 targets（4）个团里随机取一个（样本就是按这 4 个团取的），
                             这一段一直对着它；每一步开始前按它此刻的位置重新对准（团的中心 = 开头那一刻在它里面的那些
                             粒子此刻的位置，按每个粒子代表的泡数加权，同 planner/cycle.py）
    捞回来的一步             一串随机步之后接着是设计步时，以 rescue_probability（一半）的概率先插一步点形声阱：对准一个团此刻
                             的位置，偏移 0、强弱 1、不加别的扰动。它保住这条运行，也多出“把团捞回来”的样本
    设计步的扰动（每一步各抽一次）：
        对准点离团的中心偏多远      aim_offset_m（0–80 微米），方向随机
        强弱                        strength（0.3–1）
        音调                        以 trap_tone_probability（一半）的概率取 trap_tone_Hz（2.75 MHz），否则从全部音调里随机取
        每片的先后再加一个随机量    标准差从 timing_noise_sd_deg（0°、5°、15°、45°）里抽
        另外随机多开几片            extra_plates（0–4 片），强弱 0–1、先后 0–360° 随机
旋钮（command）：planner/pairs.pair_commands 出声阱的旋钮，加上扰动以后再按竖通道里声压的上限调一次（helmet.within_cap）。

样本的标记（只存不喂给模型；generate.py 的 collect、retake 把它们按步写进样本文件）：TAGS 里的各项，另有 target_slot
（samples.aimed_at：这一步对准的团是交给模型的第几个团）。
"""

import numpy as np

from ..planner import pairs
from . import camera, helmet

RANDOM, DESIGNED, RESCUE = 0, 1, 2             # 一步的类别
KINDS = ("line", "cross", "point")             # 声阱的种类：线形、换方向的线形、点形
# 每一步一个数的标记：类别、声阱的种类（随机步是 −1）、三对合成没有、用的是第几对喇叭、这一段的第几步（从 0 数）、
# 对准点的偏移（微米、弧度）、抽到的强弱、先后的随机量的标准差（度）、另外多开了几片
TAGS = ("step_class", "trap_kind", "trap_fan", "trap_pair", "hold_step", "aim_offset_um", "aim_direction_rad", "trap_level",
        "timing_noise_deg", "extra_plates")


def draw_plan(seed, cfg, plates):
    """一条运行的动作表。返回 dict，除了 designed_share、base_pair 两个数，第一维都是步：
        step_class、trap_kind、trap_fan、trap_pair、hold_step    见 TAGS（trap_pair：这一步的声阱用的那一对；点形是头一对）
        aim_offset_um、aim_direction_rad、trap_level、trap_tone_Hz、timing_noise_deg、extra_plates   这一步的扰动（随机步都是 0）
        timing_noise_rad、extra_order、extra_strength、extra_timing_rad    每片一个数：先后的随机量、多开哪几片时按什么顺序挑、
                                                                          多开的那几片的强弱和先后
        target_pick              0–1 的一个数：面积最大的几个团里取第几个
        aim_m、target_centre_m、target_particles    算到这一步时才填（generate.py）：对准点、那一刻团的中心、哪些粒子在这个团里
    """
    d, steps = cfg["designed"], cfg["knobs"]["steps_per_run"]
    rng = np.random.default_rng([seed, 6])
    share = float(rng.choice(d["share_choices"]))
    base_pair = int(rng.integers(plates // 2))
    low, high = d["hold_steps"]
    mean_hold = (low + high) / 2
    chance = share / (mean_hold - (mean_hold - 1) * share)
    step_class, kind, fan, hold_step = [], [], [], []
    streak, last_kind = 0, None                                  # 已经连着几步随机；上一段是哪种声阱
    while len(step_class) < steps:
        if rng.random() >= chance:
            step_class.append(RANDOM), kind.append(-1), fan.append(0), hold_step.append(0)
            streak += 1
            continue
        if streak and rng.random() < d["rescue_probability"]:   # 一串随机步之后：先把团捞回来
            step_class.append(RESCUE), kind.append(KINDS.index("point")), fan.append(int(rng.choice(d["fan_choices"]))), hold_step.append(0)
        hold = int(rng.integers(low, high + 1))
        last_kind = int(rng.choice([k for k in range(len(KINDS)) if k != last_kind]))
        wide = int(rng.choice(d["fan_choices"]))
        step_class += [DESIGNED] * hold
        kind += [last_kind] * hold
        fan += [wide] * hold
        hold_step += list(range(hold))
        streak = 0
    step_class, kind, fan, hold_step = (np.array(values[:steps]) for values in (step_class, kind, fan, hold_step))

    # 扰动：每一步都抽，随机步用不上的清零，捞回来的那一步不加扰动
    aimed, perturbed = step_class != RANDOM, step_class == DESIGNED
    offset_um = perturbed * rng.uniform(*d["aim_offset_m"], steps) * 1e6
    direction = perturbed * rng.uniform(0.0, 2 * np.pi, steps)
    level = np.where(perturbed, rng.uniform(*d["strength"], steps), 1.0) * aimed
    fixed_tone = rng.random(steps) < d["trap_tone_probability"]
    tone = np.where(fixed_tone | ~perturbed, d["trap_tone_Hz"], rng.choice(helmet.tones_Hz(cfg["knobs"]), steps)) * aimed
    noise_deg = perturbed * rng.choice(d["timing_noise_sd_deg"], steps)
    noise = np.radians(noise_deg)[:, None] * rng.standard_normal((steps, plates))
    extra = perturbed * rng.integers(d["extra_plates"][0], d["extra_plates"][1] + 1, steps)
    half = plates // 2
    return dict(
        designed_share=share, base_pair=base_pair, step_class=step_class, trap_kind=kind, trap_fan=fan, hold_step=hold_step,
        trap_pair=np.where(aimed, (base_pair + np.where(kind == KINDS.index("cross"), half // 2, 0)) % half, -1),
        aim_offset_um=offset_um, aim_direction_rad=direction, trap_level=level, trap_tone_Hz=tone, timing_noise_deg=noise_deg,
        extra_plates=extra, timing_noise_rad=noise, extra_order=np.argsort(rng.random((steps, plates)), axis=1),
        extra_strength=rng.random((steps, plates)), extra_timing_rad=rng.uniform(0.0, 2 * np.pi, (steps, plates)),
        target_pick=rng.random(steps), aim_m=np.full((steps, 3), np.nan), target_centre_m=np.full((steps, 3), np.nan),
        target_particles=None)


def pick_target(picture, positions_m, view_centre_y_m, cfg, pick):
    """这一刻画面里面积最大的几个团里取一个，交回哪些粒子在它里面（粒子，bool）。画面里没有团时全是 False。
    picture：这一刻的相机画面；pick：0–1 的一个数，取第 floor(pick × 团数) 个（面积大的在前）。"""
    labels, largest = camera.largest_blobs(picture, cfg["camera"]["background_grey"], cfg["designed"]["targets"])
    if not len(largest):
        return np.zeros(len(positions_m), bool)
    return camera.labelled(positions_m, view_centre_y_m, cfg["camera"], labels) == largest[int(pick * len(largest))]


def unaimed(plan, n):
    """第 n 步本来是设计步，可是画面里没有团可以对准：改记成随机步（这一步照随机抽的旋钮算）。"""
    plan["step_class"][n], plan["trap_kind"][n], plan["trap_pair"][n] = RANDOM, -1, -1
    for name in ("trap_fan", "hold_step", "aim_offset_um", "aim_direction_rad", "trap_level", "trap_tone_Hz", "timing_noise_deg", "extra_plates"):
        plan[name][n] = 0


def command(plan, n, centre_m, discs, stem, cfg, unit):
    """第 n 步（设计步，或者捞回来的那一步）的旋钮：声阱对准“团此刻的中心 centre_m（米）+ 这一步的偏移”。
    unit(音调) → helmet.unit_sound 给的这个音调的两样数（算过的留着）。
    返回 (这一步的旋钮：tone_Hz、on、strength、timing_rad、amplitude_Pa_eq、stem_peak_Pa、scale，同 helmet.draw_knobs 的一步；对准点)。"""
    pair_list = pairs.pair_axes(discs)[0]
    kind, tone_Hz, level = KINDS[plan["trap_kind"][n]], float(plan["trap_tone_Hz"][n]), float(plan["trap_level"][n])
    turn = plan["aim_direction_rad"][n]
    aim_m = centre_m + plan["aim_offset_um"][n] * 1e-6 * np.array([np.cos(turn), np.sin(turn), 0.0])
    every = pairs.pair_commands(discs, pair_list, tone_Hz, aim_m[None], stem, cfg["helmet"], level, unit(tone_Hz),
                                point=cfg["designed"]["point"] if kind == "point" else 0.0, fan=int(plan["trap_fan"][n]))
    strength, timing_rad = (values[0].copy() for values in next(one for one in every if one[:2] == (int(plan["trap_pair"][n]), 1))[2:4])
    capped = strength.max() / level                              # pair_commands 已经按上限调过一次
    # 扰动：声阱用的那几片，先后各加一个随机量；另外从关着的里面随机多开几片
    timing_rad = np.where(strength > 0, np.mod(timing_rad + plan["timing_noise_rad"][n], 2 * np.pi), 0.0)
    more = [k for k in plan["extra_order"][n] if strength[k] == 0][:int(plan["extra_plates"][n])]
    strength[more], timing_rad[more] = plan["extra_strength"][n][more], plan["extra_timing_rad"][n][more]
    strength, amplitude, peak, scale = helmet.within_cap(strength, timing_rad, *unit(tone_Hz), cfg["helmet"])
    return dict(tone_Hz=tone_Hz, on=strength > 0, strength=strength, timing_rad=timing_rad, amplitude_Pa_eq=amplitude,
                stem_peak_Pa=float(peak), scale=float(capped * scale)), aim_m
