"""分叉检验的第一步：定起点和每个起点的候选动作，写成清单（“控制器的改动清单（第一轮）”改动 3）。不算仿真，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境；PYTHONPATH 里另要有仿真器工程根目录和跟踪程序所在目录，同画图的程序）：
    python -m worldmodel.planner.fork_states CONFIG_JSON OUT_JSON
    python -m worldmodel.planner.fork_states targets TARGETS_JSON DATA_DIR OUT_JSON [ROLE]
        大团靶子的清单（“改动清单（第二轮）”改动 2；这一条在仿真器的环境里跑）：TARGETS_JSON = configs/large_targets.json，DATA_DIR = 造好了起点的那一批
        （generate target 写的 DATA_DIR/prefix/run_<编号>/PREFIX.json）。只列 role = ROLE（不写就是 target）、已经造好的靶子。格式同下，每个起点另有
        tier_um（哪一档）、diameter_um（分叉那一刻相机看到的等效直径）、bubbles、particles、wall_strength；long = 是不是照长的起点
        造的（压实以后又用线形三对顺着长轴压过），量到的 ln(长 ÷ 宽) 在 ratio_ln；row 是 −1（不是从样本文件里取的）。check 里列出直径出了这一档的允许范围的、
        照长的造却不够长的起点（清单的规则：换一个编号）。
    python -m worldmodel.planner.fork_states moves MOVES_JSON START_SET OUT_JSON [CODE ...]
        不带漩涡的搬运声阱的清单（“改动清单（第三轮）”改动 2；仿真器的环境）：MOVES_JSON = configs/transport_forks.json，START_SET = 它的
        starts 里用哪一套起点（coarse、fine）；CODE：只列这几种做法（不写 = 全部）。起点的各项同 targets；candidates 里每种做法一项
        （move_steps），candidate_numbers、prefix_dir 两项交给 generate forks（候选号接在已有的后面；起点的存档在上一轮的文件夹里）。
        MOVES_JSON 也可以是 configs/new_action_forks.json（2026-12-20 起，把搬运的动作在更多的起点上各试一遍当训练数据，README 第 51 节）：
        一套起点可以是 data_dir + role（大团靶子，另可以用 tier_um 只取一档），也可以是 states_json（别的清单里现成的起点，比如第 48 节
        分叉检验的 96 个；这时存档由 generate forks 重算到这一批自己的 prefix/ 里，清单里不写 prefix_dir）；做法可以写 direction
        （搬运的方向：0 横跨通道的正方向、1 沿竖通道的正方向、2 横跨的反方向、3 沿竖通道的反方向；不写 = 1）。
        MOVES_JSON 还可以是 configs/two_step_forks.json（2026-12-21 起，“改动清单（第五轮）”改动 3，README 第 53 节）：没有 protocols，
        做法由它的 two_step 展开（two_step_protocols）：先开一步线形声阱、再开一步点形声阱，每个分叉两步；清单的 what 取配置自己写的。
CONFIG_JSON = configs/fork_test.json（规则和数都在它的 states、hold 两节，每个数的来历也写在那里）。
OUT_JSON = 清单，交给 datagen/generate.py 的 forks（成批算 prefix 和 fork）和 planner/fork_test.py：
    hold        steps（每个候选保持几步）、tone_Hz（音调）
    candidates  每个候选号是哪一种声阱（给人看和画图用的说明：trap 线形 / 点形，pairs 开几对，turn_deg 线形的零线和长轴夹几度，
                aim 对准点偏向哪边）；最后一个是“原样”
    states      每个起点一项：state 第几个，seed、step（原来那条运行的种子、第几步分叉）、run_folder（原来那条运行的文件夹）、
                row（样本文件里的行号）、long（起点是长的团还是圆的团）、fallback（那一类没有合格的步、改在全部合格的步里取的）、
                ratio_ln、angle_deg、area_um2（主要的团的 ln(长 ÷ 宽)、长轴方向、面积）、zero_pair（0° 的那一对喇叭）、
                candidates（按候选号排的一列，每个是交给 designed.clean_hold 的几个数；“原样”是 null，只有头几个起点有）
    check       核对用的几个数：长的、圆的起点各几个，退而求其次的几个，分叉的步号的平均和最大，头五个起点（种子, 步号）
    config、pair_axes   CONFIG_JSON 的内容；8 对喇叭的连线方向（横、沿）

线形的方向怎么定：团的长轴在通道平面里的方向是（横, 沿）=（sin θ, cos θ），θ = 样本里的 angle_deg（0 = 沿竖通道）；线形声阱声压为零的
那条线垂直于这一对喇叭的连线，所以连线和长轴最接近垂直的那一对，零线最顺着长轴，当作 0°；往后每隔两对（45°）一个方向。
严格的方向（2026-12-28 起，按需要求解时用，README 第 65 节）：candidates、move_offer、offered 给了 exact = {long_axis_rad 团的长轴朝哪,
channel_rad 通道朝哪}（都是水平面里从 +x 起逆时针的角度；芯片上通道 = 竖通道 = π/2，团的长轴 = π/2 − θ）时，每个线形声阱另带
zero_line_rad（零线朝哪）：压的候选是长轴 + 0°、45°、90°、135°，搬运的头一步严格垂直于搬运方向、第二步顺着搬运方向；方向一律相对
通道定——搬运的四个方向依次是横跨往右（通道方向 − 90°）、沿通道往前、横跨往左、沿通道往后，点形偏着对准的四个候选也一样。
芯片上这些方向和原来的写法是同一个数。不给 exact 时各个候选和以前逐项相同（没有 zero_line_rad）。

候选号的总表（各个配置共用，不重号；每个号的说明在 configs/fork_test.json 的 hold.use）：0–13 分叉检验的 14 种声阱（candidates），
14 “原样”，15–22 第 50 节搬运分叉的 8 种做法（move_steps），23–26 胜出的搬运做法的四个方向（move_offer），27–62 带参数的两族动作里
新加的候选（“改动清单（第四轮）”改动 3；parameter_offers，参数表在 configs/closed_loop_expected_params.json 的 parameters）：
压 27–42 = 一对或三对 × 强弱 0.5、0.7 × 零线的四个方向，搬 43–62 = 提前量 20、40 微米 × 两步的强弱 × 四个搬运方向；
63–110 “先压一步、再开点形”的两步分叉（two_step_protocols；只当训练数据，闭环里不出）；111–122 搬运的提前量 10、20、30 微米
× 四个搬运方向（configs/lead_forks.json 的 protocols；“改动清单（第八轮）”改动 3 的分叉，只用来算能力表，闭环里不出）；
123–182 不是声阱的编号：一遍闭环里的任务当成读档分叉并进训练数据时，每个起点的第几条任务占一个号（planner/closed_loop.py 的
as_forks；“第 12 轮改动清单”改动点 3，README 第 62 节）。
"""

import json
import sys
from pathlib import Path

import numpy as np

from ..datagen import designed, helmet
from ..datagen.samples import EXTRAS
from . import pairs

HERE = Path(__file__).resolve().parents[2]
TURNS = 4                                                    # 线形试几个方向：一圈 180° 里每隔 45° 一个
AIMS = ("across +", "along +", "across -", "along -")        # 搬运的四个候选，对准点依次偏向哪边（方向 = 第几个 × 90°）


def candidates(zero_pair, half, offset_um, exact=None, held_at=None, held=None):
    """一个起点的 14 个候选，候选号固定（configs/fork_test.json 的 hold）：每个是交给 designed.clean_hold 的几个数。
    zero_pair：0° 的那一对喇叭；half：一共几对；offset_um：搬运的候选对准点离团的中心多远；exact：见本文件开头“严格的方向”；
    held_at：保持用的候选（0–9）的零线／对准点过哪里 =（离团心多远（微米）, 朝哪边（从“横跨往右”起逆时针的角度，弧度））；
    不给 = 过团心，和以前逐项相同（闭环里记着漂移量时给，planner/closed_loop.py 末尾“漂移量”）。
    held：held_at 管哪几个候选号；不给 = 保持用的 10 个都管，给了就只有这几个偏开，别的仍过团心（同上，“一对的坑不偏开”）。"""
    line, point = designed.KINDS.index("line"), designed.KINDS.index("point")
    right = 0.0 if exact is None else exact["channel_rad"] - np.pi / 2    # 对准点偏向的头一个方向（横跨往右）
    centred = dict(aim_offset_um=0.0, aim_direction_rad=0.0)
    moved = centred if held_at is None else dict(aim_offset_um=held_at[0], aim_direction_rad=right + held_at[1])
    aims = [moved if held is None or number in held else centred for number in range(2 * (TURNS + 1))]   # 候选 0–9 各自的对准点
    turned = [(zero_pair + turn * half // TURNS) % half for turn in range(TURNS)]

    def lines(fan):
        """开一对（fan = 0，候选 0–3）或三对（fan = 1，候选 5–8）的四个线形声阱。"""
        made = [dict(trap_kind=line, trap_fan=fan, trap_pair=pair, **aims[fan * (TURNS + 1) + turn]) for turn, pair in enumerate(turned)]
        if exact is not None:
            made = [dict(one, zero_line_rad=exact["long_axis_rad"] + turn * np.pi / TURNS) for turn, one in enumerate(made)]
        return made

    return (lines(0) + [dict(trap_kind=point, trap_fan=0, trap_pair=zero_pair, **aims[TURNS])]
            + lines(1) + [dict(trap_kind=point, trap_fan=1, trap_pair=zero_pair, **aims[2 * TURNS + 1])]
            + [dict(trap_kind=point, trap_fan=1, trap_pair=zero_pair, aim_offset_um=offset_um, aim_direction_rad=right + k * np.pi / 2)
               for k in range(len(AIMS))])


def described():
    """每个候选号是哪一种声阱（顺序同 candidates，最后一个是“原样”），给人看和画图用。"""
    lines = lambda count: [dict(trap="line", pairs=count, turn_deg=turn * 180 // TURNS) for turn in range(TURNS)]
    return (lines(1) + [dict(trap="point", pairs=2)] + lines(3) + [dict(trap="point", pairs=3)]
            + [dict(trap="point", pairs=3, aim=aim) for aim in AIMS] + [dict(trap="unchanged")])


def main(config_json, out_json):
    from ..model.data import largest_fraction      # 要带 PyTorch 的环境；targets 用不着它，在仿真器的环境里也能跑

    cfg = json.loads(Path(config_json).read_text())
    s, hold = cfg["states"], cfg["hold"]
    data_dir = Path(s["data_dir"])
    data = dict(np.load(data_dir / s["sample_file"]))
    main_clump = data["before"][:, 0]
    ratio_ln = np.log(main_clump[:, 3] / main_clump[:, 4])
    in_scope = ~(largest_fraction(data) < s["largest_fraction_min"])            # 算不出这个数的（没有第 0 步）也算在范围里，同 data.load
    off_edge = data["before_extra"][:, 0, EXTRAS.index("at_edge")] == 0
    seeds = np.unique(data["seed"])
    seeds = seeds[(seeds >= s["seed_first"]) & (seeds % s["seed_modulus"] == s["seed_remainder"])]
    chosen = np.random.default_rng(0).permutation(seeds)[:s["count"]]
    first_run = json.loads((data_dir / "runs" / f"run_{chosen[0]:06d}" / "RUN.json").read_text())
    axes = pairs.pair_axes(helmet.load_discs(HERE / first_run["config"]["helmet"]["file"]))[1]

    states = []
    for i, seed in enumerate(chosen):
        mine = data["seed"] == seed
        fits = mine & (data["clump"] == 0) & in_scope & off_edge & (data["step"] + hold["steps"] <= data["step"][mine].max() + 1)
        wanted = fits & ((ratio_ln >= s["long_ratio_ln"]) == (i % 2 == 0))      # 双数取长的团，单数取圆的团
        fallback = not wanted.any()
        row = int(np.random.default_rng([0, int(seed)]).choice(np.flatnonzero(fits if fallback else wanted)))
        angle = np.radians(float(main_clump[row, 5]))
        zero_pair = int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())
        states.append(dict(
            state=i, seed=int(seed), step=int(data["step"][row]), run_folder=str(data_dir / "runs" / f"run_{seed:06d}"), row=row,
            long=bool(ratio_ln[row] >= s["long_ratio_ln"]), fallback=fallback, ratio_ln=float(ratio_ln[row]), angle_deg=float(main_clump[row, 5]),
            area_um2=float(main_clump[row, 2]), zero_pair=zero_pair,
            candidates=candidates(zero_pair, len(axes), hold["aim_offset_um"]) + [None] * (i < s["unchanged_states"])))
    steps = [one["step"] for one in states]
    check = dict(long=sum(one["long"] for one in states), round=sum(not one["long"] for one in states), fallbacks=sum(one["fallback"] for one in states),
                 fork_step_mean=float(np.mean(steps)), fork_step_max=int(max(steps)), fork_steps_total=int(sum(steps)),
                 states_at_step_0=sum(step == 0 for step in steps), forks=sum(len(one["candidates"]) for one in states),
                 first_five=[[one["seed"], one["step"]] for one in states[:5]])
    made = dict(what="分叉检验的起点和候选动作（planner/fork_states.py 写的；README 第 48 节）", config=cfg,
                hold=dict(steps=hold["steps"], tone_Hz=hold["tone_Hz"]), candidates=described(), pair_axes=axes.tolist(), check=check, states=states)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(check, ensure_ascii=False))


def targets(targets_json, data_dir, out_json, role="target"):
    """大团靶子的起点和候选的清单（见本文件开头）。role：列清单里哪一类靶子。"""
    listed = json.loads(Path(targets_json).read_text())
    hold, tiers = listed["hold"], listed["tiers"]
    states, axes = [], None
    for one in listed["targets"]:
        folder = Path(data_dir) / "prefix" / f"run_{one['seed']:06d}"
        if one["role"] != role or not (folder / "PREFIX.json").is_file():
            continue
        note = json.loads((folder / "PREFIX.json").read_text())
        if axes is None:
            axes = pairs.pair_axes(helmet.load_discs(HERE / json.loads((folder / "RUN.json").read_text())["config"]["helmet"]["file"]))[1]
        seen, angle = note["state"], np.radians(note["state"]["angle_deg"])
        zero_pair = int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())
        states.append(dict(
            state=len(states), seed=one["seed"], step=note["step"], run_folder=str(folder), row=-1, long=one["long"],
            fallback=False, ratio_ln=seen["ratio_ln"], angle_deg=seen["angle_deg"], area_um2=seen["area_um2"], zero_pair=zero_pair,
            tier_um=one["diameter_um"], diameter_um=seen["diameter_um"], bubbles=note["bubbles"], particles=note["particles"],
            wall_strength=note["wall_strength"], candidates=candidates(zero_pair, len(axes), hold["aim_offset_um"])))
    off_size = [one["seed"] for one in states if abs(one["diameter_um"] / one["tier_um"] - 1.0) > tiers["tolerance"]]
    not_long = [one["seed"] for one in states if one["long"] and one["ratio_ln"] < tiers["long_ratio_ln"]]
    check = dict(states=len(states), long=sum(one["long"] for one in states), round=sum(not one["long"] for one in states),
                 by_tier={f"{tier:g}": [[one["seed"], round(one["diameter_um"], 1), round(one["ratio_ln"], 3), one["particles"]]
                                        for one in states if one["tier_um"] == tier] for tier in tiers["diameter_um"]},
                 outside_the_size_range=off_size, made_long_but_not_long=not_long, forks=sum(len(one["candidates"]) for one in states))
    made = dict(what="大团靶子的起点和候选动作（planner/fork_states.py 的 targets 写的；README 第 49 节）", config=listed,
                hold=dict(steps=hold["steps"], tone_Hz=hold["tone_Hz"]), candidates=described()[:-1], pair_axes=axes.tolist(), check=check, states=states)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(check, ensure_ascii=False))


def move_offer(axes, direction, ahead_um, open_pairs, turn, levels=None, exact=None):
    """用线形声阱搬运的一个动作（两步，第 50 节胜出的做法）：[头一步, 第二步]，各是交给 designed.clean_hold 的几个数。头一步的零线垂直于
    搬运方向、放在团心朝搬运方向 ahead_um 远的地方；第二步开和它垂直的那一对，零线过团心。direction：0 横跨通道的正方向、1 沿竖通道的
    正方向、2 横跨的反方向、3 沿竖通道的反方向；open_pairs：三对合成还是只开一对；turn：已经做过几次搬运的动作（pairs.channel_pairs
    给的两对轮流用）；levels：两步各自的强弱，不给 = 都是 1（这时不写 level 这一项，和第 50 节的候选逐项相同）；exact：见本文件开头
    “严格的方向”。"""
    line, half = designed.KINDS.index("line"), len(axes)
    tied = pairs.channel_pairs(axes, direction % 2 == 1)          # 沿通道搬：零线横跨通道
    pair = tied[turn % len(tied)]
    way = direction * np.pi / 2 if exact is None else exact["channel_rad"] + (direction - 1) * np.pi / 2    # 搬运的方向
    first = dict(trap_kind=line, trap_fan=int(open_pairs == 3), trap_pair=pair, aim_offset_um=ahead_um, aim_direction_rad=way)
    second = dict(trap_kind=line, trap_fan=int(open_pairs == 3), trap_pair=(pair + half // 2) % half, aim_offset_um=0.0, aim_direction_rad=0.0)
    if exact is not None:
        first["zero_line_rad"], second["zero_line_rad"] = way + np.pi / 2, way
    if levels is not None:
        first["level"], second["level"] = levels
    return [first, second]


def parameter_offers(parameters, zero_pair, axes, turn, exact=None):
    """带参数的两族动作里新加的候选（“改动清单（第四轮）”改动 3；配置的 parameters，见 configs/closed_loop_expected_params.json）在一个状态上
    各是什么：一列（候选号, [这个动作每一步交给 designed.clean_hold 的几个数]）。
    press（压：线形声阱，零线过团心）的每一行：numbers 四个候选号依次是零线相对长轴 0°、45°、90°、135°（同 candidates），pairs 开一对
    还是三对，level 强弱；一个动作一步。move（搬）的每一行：numbers 四个候选号依次是四个方向（同 move_offer 的 direction），ahead_um
    提前量，levels 两步各自的强弱，pairs 开几对；一个动作两步。zero_pair：0° 的那一对喇叭；turn：已经做过几次搬运的动作；
    exact：见本文件开头“严格的方向”。"""
    line, half = designed.KINDS.index("line"), len(axes)
    made = []
    for row in parameters["press"]:
        for quarter, number in enumerate(row["numbers"]):
            made.append((number, [dict(trap_kind=line, trap_fan=int(row["pairs"] == 3), trap_pair=(zero_pair + quarter * half // TURNS) % half,
                                       aim_offset_um=0.0, aim_direction_rad=0.0, level=row["level"],
                                       **({} if exact is None else dict(zero_line_rad=exact["long_axis_rad"] + quarter * np.pi / TURNS)))]))
    for row in parameters["move"]:
        for direction, number in enumerate(row["numbers"]):
            made.append((number, move_offer(axes, direction, row["ahead_um"], row["pairs"], turn, row["levels"], exact)))
    return made


def offered(zero_pair, axes, offset_um, transport, parameters, turn, ahead_um=None, exact=None, held_at=None, held=None):
    """一个状态上能挑的全部候选（不含“全关”）：返回（候选号的一列, 每个候选的各步的一列：[头一步, 接着走的几步 …]，每一步是交给
    designed.clean_hold 的几个数）。依次是 candidates 的 14 种（各一步）、transport 的搬运候选（配置的 transport，没有就是 None；
    then_cross_trough 为真时两步）、parameters 的参数表里新加的候选（没有就是 None）。turn：已经做过几次搬运的动作；ahead_um：
    搬运的四个候选各自的提前量（闭环里提前量自动调时给，planner/closed_loop.py 的 leads_to），不给 = 都是 transport.ahead_um；
    exact：见本文件开头“严格的方向”；held_at：保持用的候选的零线／对准点过哪里，held：它管哪几个候选号（都见 candidates），
    不给 held_at = 过团心。闭环出候选（planner/closed_loop.py 的 simulate）和模型挑分叉（planner/pick.py）都用它。"""
    each = [[one] for one in candidates(zero_pair, len(axes), offset_um, exact, held_at, held)]
    numbers = list(range(len(each)))
    if transport:
        for direction, number in enumerate(transport["numbers"]):
            first, second = move_offer(axes, direction, transport["ahead_um"] if ahead_um is None else ahead_um[direction], transport["pairs"], turn,
                                       exact=exact)
            numbers.append(number)
            each.append([first, second] if transport["then_cross_trough"] else [first])
    if parameters:
        for number, steps in parameter_offers(parameters, zero_pair, axes, turn, exact):
            numbers.append(number)
            each.append(steps)
    return numbers, each


def two_step_protocols(two, aim_offset_um):
    """“先压一步、再开点形”的分叉的各种做法（configs/two_step_forks.json 的 two_step）：two.lines 里的每种线形声阱配 two.points 里的每种
    点形声阱，写的都是原有的候选号（candidates 的次序）。返回一列做法，格式同配置里的 protocols：number 候选号 = two.first_number +
    点形的种数 × 第几种线形 + 第几种点形，then = [第 1 步的候选号, 第 2 步的候选号]，aim_offset_um = 候选 10–13 的对准点偏多远。"""
    return [dict(code=f"line {line} then point {point}", number=two["first_number"] + len(two["points"]) * i + j, then=[line, point],
                 aim_offset_um=aim_offset_um, commanded_um=0.0)
            for i, line in enumerate(two["lines"]) for j, point in enumerate(two["points"])]


def move_steps(protocol, axes, zero_pair, steps):
    """一种搬运的做法（configs/transport_forks.json 的 protocols 里的一项）在一个起点上的候选。whole_hold 的做法：交给 designed.clean_hold 的
    几个数（整段一种声阱；点形的头一对用 zero_pair，同 candidates）。then 的做法（two_step_protocols）：“逐步的一串”，每一步是 candidates 里
    那个候选号的声阱。cycle 的做法：“逐步的一串”，steps 项，每项是一步的那几个数；
    横沟第 1、3、5 次开用 pairs.channel_pairs 给的头一对、第 2、4、6 次用另一对，纵沟用和它前一步的横沟垂直的那一对。
    对准点都朝搬运方向偏：protocol 的 direction（0 横跨通道的正方向、1 沿竖通道的正方向、2 横跨的反方向、3 沿竖通道的反方向；
    不写 = 1）。横着搬时“横沟”“纵沟”跟着转过去：line_across_channel 一律是零线垂直于搬运方向的那条线形声阱。"""
    if "then" in protocol:
        each = candidates(zero_pair, len(axes), protocol["aim_offset_um"])
        return [each[number] for number in protocol["then"]]
    line, point = designed.KINDS.index("line"), designed.KINDS.index("point")
    direction = protocol.get("direction", 1)
    ahead = direction * np.pi / 2                                 # designed.command 的 aim_direction_rad：0 = 横跨通道的正方向，π/2 = 沿竖通道的正方向
    if "whole_hold" in protocol:
        one = protocol["whole_hold"]
        return dict(trap_kind=point, trap_fan=int(one["pairs"] == 3), trap_pair=zero_pair, aim_offset_um=one["ahead_um"], aim_direction_rad=ahead,
                    level=one["level"])
    across, half = pairs.channel_pairs(axes, direction % 2 == 1), len(axes)   # 零线垂直于搬运方向的线形声阱用哪两对
    made, opened = [], 0                                          # opened：横沟已经开过几次
    for k in range(steps):
        one = protocol["cycle"][k % len(protocol["cycle"])]
        if one["trap"] == "line_across_channel":
            pair = across[opened % len(across)]
            opened += 1
        else:
            pair = (across[(opened - 1) % len(across)] + half // 2) % half
        made.append(dict(trap_kind=line, trap_fan=int(one["pairs"] == 3), trap_pair=pair, aim_offset_um=one["ahead_um"], aim_direction_rad=ahead))
    return made


def moves(moves_json, start_set, out_json, *codes):
    """不带漩涡的搬运声阱的起点和候选的清单（见本文件开头）。"""
    cfg = json.loads(Path(moves_json).read_text())
    listed = json.loads((HERE / cfg["targets_json"]).read_text())
    chosen, hold = cfg["starts"][start_set], cfg["hold"]
    listed_protocols = two_step_protocols(cfg["two_step"], hold["aim_offset_um"]) if "two_step" in cfg else cfg["protocols"]
    protocols = [one for one in listed_protocols if not codes or one["code"] in codes]
    states, axes = [], None
    if "states_json" in chosen:                                   # 别的清单里现成的起点：各项照抄，只换候选
        earlier = json.loads((HERE / chosen["states_json"]).read_text())
        axes = np.array(earlier["pair_axes"])
        states = [dict({key: value for key, value in one.items() if key != "candidates"},
                       candidates=[move_steps(protocol, axes, one["zero_pair"], hold["steps"]) for protocol in protocols]) for one in earlier["states"]]
    tier = chosen.get("tier_um", cfg.get("tier_um"))              # 只取这一档；不写 = 这一类靶子全要
    for one in listed["targets"] if "states_json" not in chosen else []:
        folder = Path(chosen["data_dir"]) / "prefix" / f"run_{one['seed']:06d}"
        if one["role"] != chosen["role"] or (tier is not None and one["diameter_um"] != tier) or not (folder / "PREFIX.json").is_file():
            continue
        note = json.loads((folder / "PREFIX.json").read_text())
        if axes is None:
            axes = pairs.pair_axes(helmet.load_discs(HERE / json.loads((folder / "RUN.json").read_text())["config"]["helmet"]["file"]))[1]
        seen, angle = note["state"], np.radians(note["state"]["angle_deg"])
        zero_pair = int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())
        states.append(dict(
            state=len(states), seed=one["seed"], step=note["step"], run_folder=str(folder), row=-1, long=one["long"],
            fallback=False, ratio_ln=seen["ratio_ln"], angle_deg=seen["angle_deg"], area_um2=seen["area_um2"], zero_pair=zero_pair,
            tier_um=one["diameter_um"], diameter_um=seen["diameter_um"], bubbles=note["bubbles"], particles=note["particles"],
            wall_strength=note["wall_strength"], along_um=seen["along_um"], across_um=seen["across_um"],
            candidates=[move_steps(protocol, axes, zero_pair, hold["steps"]) for protocol in protocols]))
    check = dict(states=len(states), start_set=start_set, seeds=[one["seed"] for one in states], protocols=[one["code"] for one in protocols],
                 forks=len(states) * len(protocols), pairs_for_the_trough_across_the_channel=pairs.channel_pairs(axes, True),
                 pairs_for_the_trough_along_the_channel=pairs.channel_pairs(axes, False))
    made = dict(what=cfg.get("what", "不带漩涡的搬运声阱的起点和候选（planner/fork_states.py 的 moves 写的；README 第 50 节）"), config=cfg,
                hold=dict(steps=hold["steps"], tone_Hz=hold["tone_Hz"]), candidate_numbers=[one["number"] for one in protocols],
                **(dict(prefix_dir=str(Path(chosen["data_dir"]) / "prefix")) if "data_dir" in chosen else {}),
                candidates=[dict(code=one["code"], number=one["number"], commanded_um=one["commanded_um"]) for one in protocols],
                pair_axes=axes.tolist(), check=check, states=states)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(check, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "targets":
        targets(*sys.argv[2:6])
    elif sys.argv[1] == "moves":
        moves(*sys.argv[2:])
    else:
        main(sys.argv[1], sys.argv[2])
