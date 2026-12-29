"""设计的动作：对准一个团的声阱，和随机的动作在同一条运行里交叉出现（2026-12-14，预训练数据生成前的调整清单 B1–B4；
同一天按“小批试算之后的改动清单”改动 3 改了抽法：一段可以保持得更久、同一个团连着压几段、扰动分级、强弱往高处取、音调多数在
2 MHz 以上；又按“大批生成前的改动清单”改动 1 把音调改成按段分类：每一段先抽一类，高音调的段从头到尾只用 2 MHz 及以上的音调）。

为什么要有：每一步的旋钮全部随机抽时，前面那些测试里管用的摆法（零点对准团、两对错开四分之一拍、三对合成）几乎抽不到，
规划程序最需要的那些动作上就没有样本。只加精确的设计动作，样本又会分成互不相连的两堆。所以设计的动作加扰动，
并且和随机的动作混在同一条运行里。数都在 configs/generator.json 的 designed；配置里没有这一节 = 全部随机，和以前一样。

一条运行的动作表（draw_plan，同一个 seed 得到同一张表）：
    这条运行里设计步占多少   从 share_choices（0、0.25、0.5、0.75、1）里取一个；0 = 以前那样的全随机运行，1 = 全是设计步
    每一步的类别             RANDOM 随机（旋钮照 helmet.draw_knobs 抽的，不改）、DESIGNED 设计、RESCUE 捞回来（见下）
    设计步                   抽到设计时，同一种声阱连着保持一段再换一种。一段有多长：先以 long_hold_probability（一半）的概率定它是
                             长的，长的在 hold_steps_long（6–12 步）里取，短的在 hold_steps（1–4 步）里取（压实的团约 1 秒 =
                             10 步才压得变形，只有短的时一段最长 0.41 秒）。一抽就是连着几步，所以每抽一次是“设计”的概率要换算
                             （start_chance，按这条运行的步数 knobs.steps_per_run 算），设计步在一条运行里平均才占 share
    声阱的种类（KINDS）      line 线形：这条运行的头一对喇叭，波谷对准；cross 换方向的线形：垂直的那一对；
                             point 点形：两对都是波谷、错开四分之一拍。种类和上一段不同。每一段再抽开一对还是三对合成（fan = 0 或 1）。
                             头一对是哪一对，每条运行抽一次（8 对里取一对）
    对准哪个团               每一段抽一个“沿用上一段的团”的是或否（keep_target_probability，七成是）。抽到沿用、而且上一段的团
                             还有粒子在画面里时，这一段接着对准它；否则从画面里面积最大的 targets（4）个团里随机取一个（样本就是
                             按这 4 个团取的）。捞回来的一步后面那一段固定沿用捞回来的那个团。这样同一个团上会接连出现线形、
                             点形、转过去的线形。一段里一直对着同一个团；每一步开始前按它此刻的位置重新对准（团的中心 = 当初在它
                             里面、此刻还在场的那些粒子的位置，按每个粒子代表的泡数加权，同 planner/cycle.py）
    捞回来的一步             一串随机步之后接着是设计步时，以 rescue_probability（一半）的概率先插一步点形声阱：对准一个团此刻
                             的位置，偏移 0、强弱 1、音调 rescue_tone_Hz（2.75 MHz）、不加别的扰动。它保住这条运行，也多出
                             “把团捞回来”的样本
    扰动有多大（每一段抽一次）   u：以 clean_probability（四分之一）的概率取 0（这一段不加扰动，是干净的声阱），其余在 0–1 均匀取
    设计步的扰动（每一步各抽一次，都乘上这一段的 u）：
        对准点离团的中心偏多远      u ×（aim_offset_m，0–80 微米里抽的数），方向随机
        每片的先后再加一个随机量    标准差 u × timing_noise_sd_deg（45°）
        另外随机多开几片            u ×（extra_plates，0–4 里抽的数）四舍五入，强弱 0–1、先后 0–360° 随机
    强弱（每一步各抽一次）   “强弱的平方”在 strength_squared（0.25–1）里均匀取再开方（声力按强弱的平方算；强弱落在 0.5–1）；
                             不加扰动的段（u = 0）强弱取 1
    音调的类别（每一段抽一次）   以 trap_tone_probability（六成）的概率是“高音调的段”，否则是另一类。两类步对团做的事正相反：
                             2 MHz 及以上的步每步把对着的团压长一点，1 MHz 以下的步一步就把团推散；段里插进一步低音调，前面压出来的
                             形状就没了，所以一段要么全在高音调里，要么不管
    音调（每一步各抽一次）   高音调的段：从不低于 trap_tone_min_Hz（2 MHz）的 16 个音调里均匀取；另一类的段：从全部 54 个音调里
                             均匀取（于是约 28 % 的设计步音调在 2 MHz 以下，都在另一类的段里）。高音调的段里每一步另有
                             tone_leak_probability 的机会改从全部音调里取（现在取 0，不用，留着以后好调）。不乘 u：不加扰动的段里
                             音调照样每步抽
旋钮（command）：planner/pairs.pair_commands 出声阱的旋钮，加上扰动以后再按竖通道里声压的上限调一次（helmet.within_cap）。
配置的 designed.setting 定声阱的旋钮照哪一种开法出（2026-12-28 起，README 第 65 节；不写 = 上面这个配方，和以前逐位相同）：
    "copied_below"   上下两圈的阵列：只把上圈的各片当成一个 helmet 交给配方，下圈每一片照抄它正上方那一片（强弱、先后都相同）
    "solved"         按需要求解（planner/pits.py）：声阱写成“要一个什么样的坑”——坑底在对准点上，点形是圆的坑、线形是长条的坑，
                     长条的零线取这一步动作表里的 zero_line_rad（严格的角度，clean_hold 写的；不再取最近的一对喇叭），陡度取
                     designed.solve.slopes 里这种声阱的那个数（line、point 各两个：只开一对、三对合成）× 这一步的强弱——再在这份
                     圆片清单上解出来。动作表里的 trap_pair 这时只是记录，不用
动作表里的几步也可以事后换成一段指定的干净声阱（clean_hold；generate.py 的读档分叉用它在同一个状态下换动作，2026-12-19 起；
2026-12-20 起可以另给强弱，“改动清单（第三轮）”改动 2）。

样本的标记（只存不喂给模型；generate.py 的 collect、retake 把它们按步写进样本文件）：TAGS 里的各项，另有 target_slot
（samples.aimed_at：这一步对准的团是交给模型的第几个团）。
"""

import numpy as np

from ..planner import pairs, pits
from . import camera, helmet

RANDOM, DESIGNED, RESCUE = 0, 1, 2             # 一步的类别
KINDS = ("line", "cross", "point")             # 声阱的种类：线形、换方向的线形、点形
# 每一步一个数的标记：类别、声阱的种类（随机步是 −1）、三对合成没有、用的是第几对喇叭、这一段的第几步（从 0 数）、
# 对准点的偏移（微米、弧度）、抽到的强弱、先后的随机量的标准差（度）、另外多开了几片、这一段抽到一共几步（捞回来的一步是 1）、
# 这一段的扰动有多大（u，0 = 不加扰动）、这一段对准的是不是上一段的那个团（算到这一步时才知道，generate.py 填）、
# 这一步所在的段是不是高音调的那一类（1 = 是；另一类的段、随机步、捞回来的一步都是 0）、
# 这一步的仿真小步减半了几次（粒子互相压进对方时这一步用更短的小步重算；算到这一步时才知道，generate.py 填）
TAGS = ("step_class", "trap_kind", "trap_fan", "trap_pair", "hold_step", "aim_offset_um", "aim_direction_rad", "trap_level",
        "timing_noise_deg", "extra_plates", "hold_length", "perturbation", "target_kept", "high_tone_hold", "substep_halvings")


def start_chance(share, d, steps):
    """每抽一次“这里开始一段设计步”的概率，使一条 steps 步的运行里设计步（不算捞回来的那一步）平均占 share。
    运行很长时它是 share ÷（平均一段几步 −（平均一段几步 − 1）× share）；一条运行只有二三十步，而一段可以有 12 步：运行从头
    开始排（第一步是设计步的概率只有“每抽一次的概率”，比 share 小），最后一段又会被运行的结尾截短，照这个式子排出来设计步
    偏少。所以按排的规则把“前 steps 步里设计步平均有几步”精确算出来（expected_designed），再用二分法找出让它等于
    share × steps 的那个概率。"""
    if share in (0.0, 1.0):
        return share
    low, high = 0.0, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if expected_designed(middle, d, steps) < share * steps else (low, middle)
    return (low + high) / 2


def expected_designed(chance, d, steps):
    """每抽一次是“设计”的概率为 chance 时，一条 steps 步的运行里设计步平均有几步（按 draw_plan 排的规则逐步递推）。"""
    (low, high), (long_low, long_high), long_chance = d["hold_steps"], d["hold_steps_long"], d["long_hold_probability"]
    lengths = {}                                                # 一段有几步：各自的概率
    for first, last, weight in ((low, high, 1 - long_chance), (long_low, long_high, long_chance)):
        for hold in range(first, last + 1):
            lengths[hold] = lengths.get(hold, 0.0) + weight / (last - first + 1)
    # at[n][streak]：走到第 n 步要抽下一次的概率，streak = 前面是不是刚有随机步（是的话抽到设计时可能先插一步捞回来的）
    at = np.zeros((steps + 1, 2))
    at[0, 0] = 1.0
    total = 0.0
    for n in range(steps):
        for streak in (0, 1):
            here = at[n, streak]
            at[n + 1, 1] += here * (1 - chance)
            for rescue, weight in ((1, d["rescue_probability"] * streak), (0, 1 - d["rescue_probability"] * streak)):
                for hold, often in lengths.items():
                    begin = n + rescue                          # 这一段从第几步开始；超出运行结尾的那几步不算
                    total += here * chance * weight * often * max(min(begin + hold, steps) - begin, 0)
                    if begin + hold <= steps:
                        at[begin + hold, 0] += here * chance * weight * often
    return total


def draw_plan(seed, cfg, plates):
    """一条运行的动作表。返回 dict，除了 designed_share、base_pair 两个数，第一维都是步：
        step_class、trap_kind、trap_fan、trap_pair、hold_step、hold_length、perturbation、high_tone_hold    见 TAGS（trap_pair：
                                                                          这一步的声阱用的那一对；点形是头一对）
        keep_target              这一步是一段的开头时：抽到的“沿用上一段的团”的是或否（别的步都是否）
        aim_offset_um、aim_direction_rad、trap_level、trap_tone_Hz、timing_noise_deg、extra_plates   这一步的扰动、强弱、音调（随机步都是 0）
        timing_noise_rad、extra_order、extra_strength、extra_timing_rad    每片一个数：先后的随机量、多开哪几片时按什么顺序挑、
                                                                          多开的那几片的强弱和先后
        target_pick              0–1 的一个数：面积最大的几个团里取第几个
        aim_m、target_centre_m、target_particles、target_kept、substep_halvings    算到这一步时才填（generate.py）：对准点、
                                                                 那一刻团的中心、哪些粒子在这个团里、对准的是不是上一段的那个团、
                                                                 这一步的仿真小步减半了几次
    """
    d, steps = cfg["designed"], cfg["knobs"]["steps_per_run"]
    rng = np.random.default_rng([seed, 6])
    share = float(rng.choice(d["share_choices"]))
    base_pair = int(rng.integers(plates // 2))
    chance = start_chance(share, d, steps)
    rows = []                                                    # 每一步：类别、种类、三对合成、这一段的第几步、这一段几步、沿用、u、高音调的段
    streak, last_kind = 0, None                                  # 已经连着几步随机；上一段是哪种声阱
    while len(rows) < steps:
        if rng.random() >= chance:
            rows.append((RANDOM, -1, 0, 0, 0, False, 0.0, False))
            streak += 1
            continue
        rescued = streak > 0 and rng.random() < d["rescue_probability"]   # 一串随机步之后：先把团捞回来
        if rescued:
            rows.append((RESCUE, KINDS.index("point"), int(rng.choice(d["fan_choices"])), 0, 1, rng.random() < d["keep_target_probability"], 0.0, False))
        long = rng.random() < d["long_hold_probability"]
        hold = int(rng.integers(d["hold_steps_long"][0] if long else d["hold_steps"][0], (d["hold_steps_long"][1] if long else d["hold_steps"][1]) + 1))
        last_kind = int(rng.choice([k for k in range(len(KINDS)) if k != last_kind]))
        wide = int(rng.choice(d["fan_choices"]))
        keep = bool(rng.random() < d["keep_target_probability"]) or rescued       # 捞回来的一步后面那一段固定沿用捞回来的那个团
        size = 0.0 if rng.random() < d["clean_probability"] else float(rng.random())
        high = bool(rng.random() < d["trap_tone_probability"])                    # 这一段是不是高音调的那一类
        rows += [(DESIGNED, last_kind, wide, k, hold, keep and k == 0, size, high) for k in range(hold)]
        streak = 0
    step_class, kind, fan, hold_step, hold_length, keep_target, size, high = (np.array(column) for column in zip(*rows[:steps]))

    # 每一步都抽，随机步用不上的清零；捞回来的那一步不加扰动、强弱 1、音调固定
    aimed, perturbed = step_class != RANDOM, step_class == DESIGNED
    offset_um = perturbed * size * rng.uniform(*d["aim_offset_m"], steps) * 1e6
    direction = perturbed * rng.uniform(0.0, 2 * np.pi, steps)
    level = np.where(perturbed & (size > 0), np.sqrt(rng.uniform(*d["strength_squared"], steps)), 1.0) * aimed
    tones = helmet.tones_Hz(cfg["knobs"])
    leak = rng.random(steps) < d["tone_leak_probability"]         # 高音调的段里，这一步改从全部音调里取
    drawn = np.where(high & ~leak, rng.choice(tones[tones >= d["trap_tone_min_Hz"]], steps), rng.choice(tones, steps))
    tone = np.where(perturbed, drawn, d["rescue_tone_Hz"]) * aimed
    noise_deg = perturbed * size * d["timing_noise_sd_deg"]
    noise = np.radians(noise_deg)[:, None] * rng.standard_normal((steps, plates))
    extra = (perturbed * np.floor(size * rng.integers(d["extra_plates"][0], d["extra_plates"][1] + 1, steps) + 0.5)).astype(int)
    half = plates // 2
    return dict(
        designed_share=share, base_pair=base_pair, step_class=step_class, trap_kind=kind, trap_fan=fan, hold_step=hold_step,
        hold_length=hold_length, perturbation=size, keep_target=keep_target, high_tone_hold=high.astype(int),
        trap_pair=np.where(aimed, (base_pair + np.where(kind == KINDS.index("cross"), half // 2, 0)) % half, -1),
        aim_offset_um=offset_um, aim_direction_rad=direction, trap_level=level, trap_tone_Hz=tone, timing_noise_deg=noise_deg,
        extra_plates=extra, timing_noise_rad=noise, extra_order=np.argsort(rng.random((steps, plates)), axis=1),
        extra_strength=rng.random((steps, plates)), extra_timing_rad=rng.uniform(0.0, 2 * np.pi, (steps, plates)),
        target_pick=rng.random(steps), aim_m=np.full((steps, 3), np.nan), target_centre_m=np.full((steps, 3), np.nan),
        target_particles=None, target_kept=np.zeros(steps, int), substep_halvings=np.zeros(steps, int))


def clean_hold(plan, first, steps, tone_Hz, trap_kind, trap_fan, trap_pair, aim_offset_um, aim_direction_rad, level=1.0, zero_line_rad=None):
    """把动作表 plan 里第 first 步起的 steps 步原地换成一段干净的设计步（读档分叉换动作用，generate.py 的 fork）：
    同一种声阱保持 steps 步，高音调的那一类，音调固定 tone_Hz，强弱 level（不写 = 1；声力按强弱的平方算），不加扰动
    （先后不加随机量、不多开喇叭）；
    对准这一段开头画面里面积最大的团（不沿用上一段的团，target_pick = 0），每一步的对准点离团此刻的中心 aim_offset_um 微米、
    方向 aim_direction_rad（0 = 横跨通道的正方向，π/2 = 沿竖通道的正方向；同 command）。
    trap_kind：KINDS 里的序号（这里线形用哪一对由 trap_pair 直接给，不分 line、cross）；trap_fan：0 只开这一对，1 三对合成；
    trap_pair：声阱用的那一对喇叭（点形是头一对）。线形声阱要按通道的方向定时（零线横跨通道或者顺着通道），用哪一对由
    planner/pairs.py 的 channel_pairs 给。
    zero_line_rad：线形声阱的零线朝哪（水平面里从 +x 起逆时针的角度），按需要求解时用（见本文件开头的 designed.setting）；
    给了才写进动作表的 zero_line_rad 一列（表里原来没有这一列时先补上，别的步是空值）。"""
    rows = slice(first, first + steps)
    if zero_line_rad is not None:
        plan.setdefault("zero_line_rad", np.full(len(plan["step_class"]), np.nan))[rows] = zero_line_rad
    plan["step_class"][rows], plan["trap_kind"][rows], plan["trap_fan"][rows], plan["trap_pair"][rows] = DESIGNED, trap_kind, trap_fan, trap_pair
    plan["hold_step"][rows], plan["hold_length"][rows], plan["high_tone_hold"][rows] = np.arange(steps), steps, 1
    plan["keep_target"][rows], plan["target_pick"][first] = False, 0.0
    plan["perturbation"][rows], plan["timing_noise_deg"][rows], plan["timing_noise_rad"][rows], plan["extra_plates"][rows] = 0.0, 0.0, 0.0, 0
    plan["aim_offset_um"][rows], plan["aim_direction_rad"][rows] = aim_offset_um, aim_direction_rad
    plan["trap_level"][rows], plan["trap_tone_Hz"][rows] = level, tone_Hz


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
    for name in ("trap_fan", "hold_step", "aim_offset_um", "aim_direction_rad", "trap_level", "trap_tone_Hz", "timing_noise_deg", "extra_plates",
                 "hold_length", "perturbation", "target_kept", "high_tone_hold"):
        plan[name][n] = 0


def pit_of(plan, n, aim_m, solve):
    """按需要求解时，第 n 步的声阱是一个什么样的坑（planner/pits.py 开头的四样）：坑底在对准点 aim_m（helmet 自己的坐标）上；点形是圆的坑，线形是长条的坑、
    零线取动作表里的 zero_line_rad；陡度 = solve.slopes 里这种声阱的那个数（line、point 各两个：只开一对、三对合成）× 这一步的强弱。
    solve：配置的 designed.solve。"""
    family = "point" if KINDS[plan["trap_kind"][n]] == "point" else "line"
    return dict(bottom_m=aim_m, round=family == "point", zero_line_rad=None if family == "point" else float(plan["zero_line_rad"][n]),
                slope=float(plan["trap_level"][n]) * solve["slopes"][family][int(plan["trap_fan"][n])])


def command(plan, n, centre_m, discs, stem, cfg, unit):
    """第 n 步（设计步，或者捞回来的那一步）的旋钮：声阱对准“团此刻的中心 centre_m（米）+ 这一步的偏移”。
    unit(音调) → helmet.unit_sound 给的这个音调的两样数（算过的留着）。
    旋钮在 helmet 自己的坐标里算：这一步 helmet 的对准点是 helmet.aim_point（helmet 跟着团走时是团的中心，否则是芯片坐标的原点），
    声阱的对准点减去它就是交给配方、求解的那个位置（helmet 不动时两个坐标是同一个）。
    返回 (这一步的旋钮：tone_Hz、on、strength、timing_rad、amplitude_Pa_eq、stem_peak_Pa、scale，同 helmet.draw_knobs 的一步；
    对准点（芯片坐标）)。"""
    kind, tone_Hz, level = KINDS[plan["trap_kind"][n]], float(plan["trap_tone_Hz"][n]), float(plan["trap_level"][n])
    turn = plan["aim_direction_rad"][n]
    aim_m = centre_m + plan["aim_offset_um"][n] * 1e-6 * np.array([np.cos(turn), np.sin(turn), 0.0])
    bottom_m = aim_m - helmet.aim_point(cfg["helmet"], centre_m)  # 声阱的对准点在 helmet 自己的坐标里
    setting = cfg["designed"].get("setting")                     # 照哪一种开法出（见本文件开头）；不写 = 配方
    if setting == "solved":
        made = pits.solve(discs, tone_Hz, pit_of(plan, n, bottom_m, cfg["designed"]["solve"]), *unit(tone_Hz), cfg["helmet"], cfg["designed"]["solve"])
        strength, timing_rad, capped = made["strength"], made["timing_rad"], 1.0
    else:
        ring, sound, rows = discs, unit(tone_Hz), np.arange(len(discs))[None]    # 交给配方的圆片、它们的单位声音、各是清单里的第几片
        if setting == "copied_below":                            # 只把上圈交给配方：一片的单位声音 = 它和正下方那一片的相加
            upper, below = pairs.columns(discs)
            ring, sound, rows = [discs[k] for k in upper], (sound[0][upper], sound[1][upper] + sound[1][below]), np.array([upper, below])
        every = pairs.pair_commands(ring, pairs.pair_axes(ring)[0], tone_Hz, bottom_m[None], stem, cfg["helmet"], level, sound,
                                    point=cfg["designed"]["point"] if kind == "point" else 0.0, fan=int(plan["trap_fan"][n]))
        one = next(one for one in every if one[:2] == (int(plan["trap_pair"][n]), 1))
        strength, timing_rad = np.zeros(len(discs)), np.zeros(len(discs))
        strength[rows], timing_rad[rows] = one[2][0], one[3][0]
        capped = strength.max() / level                          # pair_commands 已经按上限调过一次
    # 扰动：声阱用的那几片，先后各加一个随机量；另外从关着的里面随机多开几片
    timing_rad = np.where(strength > 0, np.mod(timing_rad + plan["timing_noise_rad"][n], 2 * np.pi), 0.0)
    more = [k for k in plan["extra_order"][n] if strength[k] == 0][:int(plan["extra_plates"][n])]
    strength[more], timing_rad[more] = plan["extra_strength"][n][more], plan["extra_timing_rad"][n][more]
    strength, amplitude, peak, scale = helmet.within_cap(strength, timing_rad, *unit(tone_Hz), cfg["helmet"])
    return dict(tone_Hz=tone_Hz, on=strength > 0, strength=strength, timing_rad=timing_rad, amplitude_Pa_eq=amplitude,
                stem_peak_Pa=float(peak), scale=float(capped * scale)), aim_m
