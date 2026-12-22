"""大团上的最小闭环（2026-12-19，“改动清单（第二轮）：把模型和控制搬到 130 微米以上的大团”改动 4；README 第 49 节）。

分叉检验说明模型的排序基本可靠、幅度不可靠。闭环每一步都从相机看到的真实状态出发重新挑声阱，误差不会一步一步攒起来；再把“模型说的”
和“实际看到的”每步比一次，实时修正幅度。真机上也只能这样用模型。

用法（在本工程根目录；PYTHONPATH 里要有本工程、仿真器工程根目录、跟踪程序所在目录）：
    python -m worldmodel.planner.closed_loop tasks    CONFIG_JSON STATES_JSON OUT_DIR       列任务（仿真器的环境或带 PyTorch 的环境都行）
    python -m worldmodel.planner.closed_loop batch    SITE_JSON CONFIG_JSON OUT_DIR WORKERS  把没做完的任务做完，同时做 WORKERS 条
    python -m worldmodel.planner.closed_loop run      SITE_JSON CONFIG_JSON TASK_DIR         做一条任务（batch 调它）
    python -m worldmodel.planner.closed_loop simulate SITE_JSON TASK_DIR                     仿真器的环境：走一步，出下一步的候选
    python -m worldmodel.planner.closed_loop ahead    SITE_JSON TASK_DIR                     仿真器的环境：算第二个动作的旋钮（多看一个动作时）
    python -m worldmodel.planner.closed_loop control  CONFIG_JSON TASK_DIR                   带 PyTorch 的环境：看结果，挑下一步
    python -m worldmodel.planner.closed_loop collect  CONFIG_JSON OUT_DIR                    汇总、判据（带 PyTorch 的环境）
CONFIG_JSON = configs/closed_loop.json（每个数的来历写在那里）；STATES_JSON = planner/fork_states.py targets 写的大团靶子的清单；
SITE_JSON 里另要有 python（simulator、torch 两个解释器的路径）：run 轮流用它们启动 simulate 和 control，两个环境之间只用文件交接。

一条任务 = 一个起点（大团靶子留着存档的那个文件夹）× 一个任务 × 一种控制器，写在 OUT_DIR/tasks/<名字>/：
    TASK.json        任务的说明：起点、目标、最多几步、用哪种控制器
    run/             仿真的运行文件夹（同读档分叉的一个分叉：从起点的存档分出来，每走完一步照 finish_run 收尾一次，存档留着）
    SAMPLES.npz      到此刻为止每一步的“主要的团 + 近邻”样本（generate.retake_run 的各列，一行一条）
    OFFER.npz、OFFER.json   下一步的候选：14 种声阱按团此刻的位置和长轴算出来的旋钮（强弱、先后、音调）
    steps/choice_XX.json    控制器为第 XX 步挑的候选（candidate = 候选号；null = 全关）
    HISTORY.json     每一步：挑了什么、模型说的变化、实际看到的变化、那时的幅度系数
    RESULT.json      这条任务怎么结束的（做完才有）
    TIMES.json       run 每启动一次 simulate、ahead、control 用了多少秒（第几步、哪一个、秒数）
一步怎么走：simulate 把上一个选择写进存档里的动作表（designed.clean_hold，一步一段，对准那一刻画面里最大的团；全关 = 16 片全关的
    一步），仿真器从存档接着走一步，照分叉结尾的做法跟踪、取样本；再按团此刻的位置和长轴（样本里主要的团一步以后的朝向）出下一步
    14 个候选的旋钮（候选号的含义同分叉检验，planner/fork_states.py 的 candidates）。control 读样本：
    1. 上一步出没出事（model/data.py 的 step_flags，新定义：分裂、丢泡、散开；配置里有 split_max 时分裂带容差、并按累计算，见本文件
       末尾“小的掉块不算出事”）、团出没出画面：出了就结束，不成功；
       上一步没算完仿真的运行就结束了（团被甩到有壁那一段的尽头、粒子离了场）也结束，不成功（ended = simulation ended: …）；
    2. 更新幅度系数（见下）；主要的团进了目标范围就结束，成功；步数用完也结束，不成功；
    3. 挑下一步：手工规则，或者让模型（几个种子平均）对每个候选推一步，取代价最小的。
代价 = (位置差 ÷ cost.position_um)² + (长宽比之差 ÷ cost.ratio_ln)²；只管形状的任务没有位置那一项。“全关”不问模型，按不变算。有一个
    种子认为团会没了（答不出团）的候选不参加。
幅度系数（只有 model_gain 这种控制器用）：三个数，每条任务开始时都是 gain.start：线形声阱的形状变化一个、点形声阱的形状变化一个、位移
    一个。每走完一步，模型说的变化够大时（形状不小于 gain.shape_min_ln，位移不小于 gain.move_min_um）把对应的系数更新为
    (1 − gain.mix) × 原来的 + gain.mix ×（看到的 ÷ 模型说的），限制在 gain.min 到 gain.max 之间；位移的“看到的 ÷ 模型说的”取看到的位移
    在模型说的方向上的分量 ÷ 模型说的长度。打分时模型说的变化先乘上系数。
两个任务（数在配置的 tasks）：shape = 变到指定的形状（圆的起点 ln(长 ÷ 宽) 加 round_change_ln，长的起点加 long_change_ln；进到
    ± tolerance_ln 算成功，位置不要求）；move = 沿竖通道搬 along_um，到了以后长宽比和起点相差不超过 shape_tolerance_ln（位置进到
    ± tolerance_um 并且形状合格算成功）。
手工规则（配置的 hand）：形状离目标还差 strong_gap_ln 以上用三对的那一种（变长 longer[0]，变圆 rounder[0]），不到用弱的（longer[1]、
    rounder[1]）；过头了就是反方向的弱的。搬运：没到位时用对准点偏向目标的那一个搬运候选，到位以后照形状的规则把形状修回来。
汇总（collect；CLOSED_LOOP.json）：每条任务的结果；每种控制器成功几条、用了几步、结束时的位置差和形状差、出事和出画面的条数、结束时的
    幅度系数。判据（范围 = 按起点成对有放回地重抽 bootstraps 次的中间 95 %，随机数种子 0）：
    able     带幅度系数的模型成功的条数不少于手工规则：成功率之差（model_gain − hand）的范围不整个在 0 以下
    gain     幅度系数有用：结束时离目标的代价，带系数 − 不带系数，范围不整个在 0 以上（结束时团已经没了的任务，代价按全部任务里
             最大的那个算）

大团上换候选（2026-12-20，“改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 3；README 第 50 节；配置另写一份
configs/closed_loop_no_swirl.json，原来的那一份不动，上一轮的结果照原来的配置还能重算）。配置里多这几项时才起作用：
    candidates.allowed   控制器只在这几个候选号里挑（大团上点形的 6 种会甩团，不放进来）；不写 = 全部候选
    transport            用线形声阱搬运的动作，四个方向各一个候选（numbers：候选号，依次是横跨的正方向、沿竖通道的正方向、横跨的反方向、
                         沿竖通道的反方向，接在已有的编号后面）：把线形声阱的零线放在团心朝那个方向 ahead_um 远的地方，零线垂直于搬运
                         方向（沿通道搬用横跨通道的零线，横着搬用顺着通道的零线；用哪一对喇叭看 planner/pairs.py 的 channel_pairs，
                         最接近的两对按这条任务里已经做过几次搬运的动作轮流用）。pairs：三对合成还是只开一对。then_cross_trough 为真时
                         一个动作是两步：先这一步，再开垂直的那条线形声阱（零线过团心），控制器挑了它就连着走两步再重新挑；模型只对
                         头一步打分。move_by_measurement_um：给了数，这种动作的位移不问模型，按这个数（分叉里量到的每步净位移）朝搬运
                         方向算，形状仍然问模型；不给 = 位移也问模型。
    flung_um             任何一步里相机看到的团心挪动超过它，这条任务结束，不成功（ended = flung）
    criteria             这一轮的两条判据（collect）：move_successes_min = 三种控制器里最好的一种，搬运任务成功不少于几条；
                         thrown_max = 全部搬运任务里因为出事、被甩、或者团被甩到有壁那一段的尽头仿真结束而结束的不超过几条
OFFER.json 另有 numbers（各个候选的候选号）和 follow（各个候选头一步以后还要接着走的几步，没有就是空的）；选择里也带着 follow。
HISTORY.json 的每一项另有 steps（这个动作一共几步）；任务的步数上限按走过的步数算。

一条界线（2026-12-20，“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”改动 2、3 和 12-20 夜的修订；README 第 52 节；
配置另写 configs/closed_loop_expected.json 和带参数表的 configs/closed_loop_expected_params.json，原有的几份不动，照旧能重算）。配置里有
hazard_max 时，model 这种控制器照下面的办法挑，不再有人工的候选清单和兜底规则：
    失败的把握 p 超过 hazard_max 的候选不参加；其余候选里取 D 最小的。“全关”不问模型：p = 0，D = 此刻的距离²；没有候选的 D 比它小，
    或者全部候选都被挡掉，这一步就全关。
    D   没失败时离目标多远：三份模型各自答出“动作做完以后的状态”，各算一个离目标的距离²（cost_of），再取平均。三份平均答案的距离²
        加上三份答案散开的程度（spread_of），正好等于这个平均，所以三份说法不一的动作自动吃亏，不用另设罚项。
    p   这个动作失败的把握：每一步取三份模型 failure 出口的把握的平均；几步的动作 p = 1 −（1 − p₁）×（1 − p₂）…；
        哪一份答不出团，那一份在这一步（和它以后的各步）的把握按 1 算，它不参加 D 的平均。
    几步的动作（follow）连着推几步（rolled）：模型从自己头一步的答案出发接着推（check.own_main_start，和训练时连着推两步的做法相同），
    D 按最后一步以后的状态算。simulate 出候选时把 follow 各步的旋钮也写进 OFFER.npz（follow_strength、follow_timing_rad、follow_tone_Hz、
    follow_duration_s：候选 × 接着走的最多几步 × …），按团此刻的中心算：搬运的第二步零线顺着搬运方向，团沿这个方向挪了不影响它。
    HISTORY.json 的每一项另记每个候选的 failure（p）、failure_by_step、distance（D）、blocked（被 hazard_max 挡掉没有）、
    distance_of_staying（“全关”的 D），和三份模型各自的回答（models：每份每个候选动作做完以后的 ln(长 ÷ 宽)、位置，每一步的把握，
    答不答得出团）。
    清单原来写的是期望代价 =（1 − p）× D + p × 失败的代价（50），取最小的。12-20 夜改成一条界线，原因：那样安全的动作只要有 1 % 的
    失败把握，控制器就会停在离目标约 28 微米处（那里的距离² 是 0.49，抵不过 0.01 × 50 = 0.5），进不了 20 微米的容差。
    配置里同时写了 candidates.allowed 时（2026-12-21 起，“改动清单（第五轮）”改动 4 里“没过闸”的那一路；README 第 53 节）：不在这几个候选号里的
    候选不参加（模型照样把它们答一遍、记下来，HISTORY.json 的 not_allowed 标出是哪几个），其余照上面的办法挑。模型对大团上点形声阱的
    把握不可靠时用它把点形声阱挡在外面。
配置里另可以有：
    parameters           带参数的两族动作里新加的候选（改动 3；planner/fork_states.py 的 parameter_offers）：press（压）每一行四个候选号 =
                         零线相对长轴的四个方向，开一对或三对，强弱 level；move（搬）每一行四个候选号 = 四个方向，提前量 ahead_um，
                         两步各自的强弱 levels。强弱经 designed.clean_hold 的 level 进旋钮。
    candidates.swirl_max 出候选以后核一次漩涡数：control 第一次读到一份候选时，用声场公式层（model/field.py 的 swirl）算每个候选每一步在团心
                         处（相机看到的团心）的漩涡数，记进 OFFER.json 的 swirl；candidates.line 里的候选（压、搬两族）有哪一步的绝对值超过
                         swirl_max 就报错。
    criteria             model_ended_badly_max、model_move_successes_min（collect 的判据 2-1、2-2）：model 的任务里因为出事、被甩或仿真提前
                         结束而结束的不多于几条；model 的搬运任务成功不少于几条。
两份闭环成对比较（versus；判据 3-1、3-2）：
    python -m worldmodel.planner.closed_loop versus CONFIG_JSON WITH_DIR WITHOUT_DIR OUT_JSON
    CONFIG_JSON = 带参数表的那一份配置；WITH_DIR、WITHOUT_DIR = 带参数、不带参数各跑一遍的文件夹（都 collect 过）。model 的每条任务结束时
    离目标的代价，带参数 − 不带参数，按起点成对有放回地重抽 bootstraps 次的中间 95 %（结束时团已经没了的任务，代价按两遍全部任务里
    最大的那个算，同 collect）：范围不整个在 0 以上算“不变坏”；带参数的那一遍里 model 挑的不是全关的动作中，参数表里新加的候选占几成：
    不少于 criteria.new_parameter_share_min 算“用得上”。

小的掉块不算出事，控制器多看一个动作（2026-12-22，“改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”改动 1、3；README 第 54 节）。
配置里多这两项时才起作用，不写 = 和以前逐位相同：
    split_max   分裂的容差。一步里掉出去的面积占比（model/data.py 的 split_share = 1 − 最大的一块 ÷ 各块之和）不超过它的分裂不算出事
                （变成的团没存全的那一步照旧算）。闭环里另按累计算：从任务的第一步起，把所控制的团（每一步开始时画面里最大的团，样本里
                clump = 0 的那一行）每一步的（1 − split_share）连乘，1 − 连乘积超过 split_max，这条任务结束，ended 仍是 event: split；
                掉出去的块后来并回来也不往回算。两种控制器都用这一条。HISTORY.json 的每一项另记这个动作的 split_share（它的几步合起来）
                和到它为止的累计值 split_cumulative；RESULT.json 另记 split_cumulative 和 split_exceeded_by（single step 单步就超了 /
                cumulative 单步都没超、累计超了 / null 没超）。
    plan.depth  model 这种控制器往前看几个动作（1 = 只看一个，和不写一样；2 = 看两个）。看两个时照“一条界线”先算每个候选 a 的 p 和 D，
                p 超过 hazard_max 的 a 不参加；对留下的每个 a，把每个候选 b 接在后面当第二个动作，模型从自己对 a 的回答出发接着推
                （rolled，和搬运第二步的连推相同）。一串的 p = 1 −（1 − 各步的把握）连乘，超过 hazard_max 的串丢掉，a 不因此吃亏。
                V(a) = a 自己的 D 和留下的各串的 D 里最小的；取 V 最小的 a，没有 V 比“全关”的 D 小就全关。只执行 a，下一步照相机看到的
                重新挑。D 的算法不变。
                第二个动作的旋钮不能沿用按团此刻的中心算出的那一份：control 先把留下的各个 a 做完以后预测的位移（答得出团的几份模型的
                平均）写进 steps/ahead_XX.json 就退出；run 接着启动 ahead（仿真器的环境），它对每个 a 按“团此刻的中心 + 这个位移”
                把全部候选的旋钮重算一遍（零线和对准点跟着预测的团心走；a 是搬运时“已经做过几次搬运”多算一次，和真走完 a 以后出的
                候选一样），写 steps/ahead_XX.npz；run 再启动 control 挑。候选相对长轴的方向仍按相机此刻看到的长轴定（模型答的朝向
                没有拿来换）。OFFER.json 为此另记团此刻的中心 centre_m（米，声阱对准用的那个：粒子位置按泡数加权）。
                HISTORY.json 的每一项另记 distance_ahead（每个候选的 V；不参加的是 null）、follow_up（每个候选最好的第二个动作的候选号；
                a 自己的 D 最小、或者不参加时是 null）、failure_ahead（V 取的那一串的 p）、ahead（留下的各个 a × 每个 b 的 D 和 p）；
                挑中的动作另记 said_ahead（模型说的“两个动作以后”相对此刻的变化：follow_up、shape_ln、move_um、failure）。
两遍闭环成对比较（deeper；判据 5-1、5-2）：
    python -m worldmodel.planner.closed_loop deeper CONFIG_JSON DEEP_DIR SHALLOW_DIR OUT_JSON
    DEEP_DIR、SHALLOW_DIR = plan.depth 是 2、是 1 各跑一遍的文件夹（都 collect 过）；界线在 CONFIG_JSON 的 criteria。
    5-1  看两个动作的那一遍里，criteria.long_move_tasks 点的几条搬运任务结束时离目标位置不超过 criteria.long_move_position_um；
    5-2  model 的任务：看两个动作比看一个动作，成功的条数不少，出事的条数不多（比条数，不比结束时的代价）。
    另报（不作判据）：两个动作的预测准不准 —— 下一次决策真的挑了 follow_up 的那些决策上，said_ahead 和实际看到的两个动作以后的变化
    差多少（位置、形状各取中位数），和同一遍里一个动作的预测（said 对 seen）并排；每次决策用了多少秒（TIMES.json 里 control 和 ahead
    的秒数按步相加）；每条任务怎么结束、几步、每一步挑了什么、累计掉出去的面积占比。
"""

import copy
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
AIMS = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])    # 搬运的四个候选的对准方向（沿、横），同 planner/fork_test.py
SILENT = ("on", "strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa")   # 全关的一步里清零的几样旋钮


def tasks(config_json, states_json, out_dir):
    """列任务：清单里 cfg.tiers_um 那几档的每个起点 × 两个任务 × 每种控制器，各建一个文件夹、写 TASK.json；全部任务的名字写进
    OUT_DIR/TASKS.json。已经有的文件夹不动。"""
    cfg, listed = json.loads(Path(config_json).read_text()), json.loads(Path(states_json).read_text())
    out_dir, names = Path(out_dir), []
    for one in listed["states"]:
        if one["tier_um"] not in cfg["tiers_um"]:
            continue
        common = start_task(cfg, listed, one)
        start = common["start"]
        shape, move = cfg["tasks"]["shape"], cfg["tasks"]["move"]
        goals = dict(shape=dict(ratio_ln=start["ratio_ln"] + (shape["long_change_ln"] if one["long"] else shape["round_change_ln"]), steps=shape["steps"]),
                     move=dict(ratio_ln=start["ratio_ln"], along_um=start["along_um"] + move["along_um"], across_um=start["across_um"], steps=move["steps"]))
        for kind, goal in goals.items():
            for controller in cfg["controllers"]:
                name = f"{kind}_{one['seed']}_{controller}"
                names.append(name)
                folder = out_dir / "tasks" / name
                if not (folder / "TASK.json").is_file():
                    (folder / "steps").mkdir(parents=True)
                    task = dict(name=name, kind=kind, controller=controller, **common, goal=goal)
                    (folder / "TASK.json").write_text(json.dumps(task, indent=1) + "\n")
    (out_dir / "TASKS.json").write_text(json.dumps(names, indent=1) + "\n")
    print(len(names), "tasks")


def start_task(cfg, listed, one):
    """一条任务里说起点和候选的那几项（simulate 只用这几项）：one = 清单 listed 里的一个起点。tasks 再加上名字、任务、控制器和目标；
    planner/pick.py 给每个起点出候选时也用它。"""
    seen = json.loads((Path(one["run_folder"]) / "PREFIX.json").read_text())["state"]
    task = dict(seed=one["seed"], tier_um=one["tier_um"], long=one["long"], run_folder=one["run_folder"], fork_step=one["step"],
                tone_Hz=listed["hold"]["tone_Hz"], aim_offset_um=listed["config"]["hold"]["aim_offset_um"],
                start=dict(ratio_ln=seen["ratio_ln"], along_um=seen["along_um"], across_um=seen["across_um"], diameter_um=seen["diameter_um"]))
    for name in ("transport", "parameters"):
        if name in cfg:
            task[name] = cfg[name]
    return task


def choices_of(task_dir):
    """这条任务已经写下的各个选择（steps/choice_XX.json 的内容，按步号排），和它们一共是几步（一个选择 = 它的头一步 + follow 里的几步）。"""
    chosen = [json.loads(path.read_text()) for path in sorted((Path(task_dir) / "steps").glob("choice_*.json"))]
    return chosen, sum(1 + len(one.get("follow") or []) for one in chosen)


def simulate(site_json, task_dir):
    """仿真器的环境：有新的选择就照它走一步（见本文件开头），然后写 SAMPLES.npz 和下一步的候选 OFFER.npz、OFFER.json。"""
    from ..datagen import chip, designed, generate
    from . import fork_states, pairs

    begin = time.perf_counter()
    task_dir, site = Path(task_dir), json.loads(Path(site_json).read_text())
    task = json.loads((task_dir / "TASK.json").read_text())
    source, folder = Path(task["run_folder"]), task_dir / "run"
    record = json.loads((source / "RUN.json").read_text())
    cfg, seed = record["config"], record["seed"]
    choices, taken = choices_of(task_dir)
    step = task["fork_step"] + taken                              # 下一步的步号；有选择时先把最后一个选择的那几步走完
    cavity, discs = generate.apparatus(site, cfg)
    stem = chip.walled_stem(cavity)
    start = dict(np.load(source / "start.npz"))
    run = source
    if choices:
        run = folder
        if (folder / generate.CHECKPOINT).is_file():
            with open(folder / generate.CHECKPOINT, "rb") as handle:
                saved = pickle.load(handle)
        else:                                                     # 第一步：从起点的存档分出来
            saved = generate.branch(source, folder)
        choice = choices[-1]
        if choice["candidate"] is None:                           # 全关的一步
            designed.unaimed(saved["plan"], step - 1)
            for name in SILENT:
                saved["knobs"][name][step - 1] = 0
        else:                                                     # 一步一段；带 follow 的动作连着走几步
            traps = [choice["trap"], *(choice.get("follow") or [])]
            for k, trap in enumerate(traps):
                designed.clean_hold(saved["plan"], step - len(traps) + k, 1, tone_Hz=task["tone_Hz"], **trap)
        generate.write_whole(folder / generate.CHECKPOINT, lambda handle: pickle.dump(saved, handle))
        made = generate.finish_run(site, cfg, cavity, discs, folder, seed, record["view_centre_y_m"], start, record["start"], saved["knobs"], begin,
                                   saved["plan"], until=step, keep=True)
        run_ended = made["simulation"]["ended"] if made["steps_done"] < step else None    # 这一步没算完运行就结束了（粒子走到尽头离了场等）
    how = json.loads((HERE / "configs" / "generator.json").read_text())["main_clump_samples"]
    rows = generate.retake_run((run, how))
    np.savez_compressed(task_dir / "SAMPLES.npz", **rows)
    if choices and run_ended is not None:                         # 没有下一步了：只告诉控制器这条运行是怎么结束的
        np.savez_compressed(task_dir / "OFFER.npz", tone_Hz=np.zeros(0))
        (task_dir / "OFFER.json").write_text(json.dumps(dict(step=step, offers=[], zero_pair=None, run_ended=run_ended), indent=1) + "\n")
        return

    # 下一步的候选：按团此刻的位置和长轴出 14 种声阱的旋钮
    with open(run / generate.CHECKPOINT, "rb") as handle:
        saved = pickle.load(handle)
    with np.load(run / generate.CHECKPOINT_FRAMES / f"step_{step - 1:02d}.npz") as frames:
        picture = frames["pictures"][-1]
    target = designed.pick_target(picture, saved["now_m"], record["view_centre_y_m"], cfg, 0.0) & saved["here"]
    last = np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))
    offer = dict(step=step, offers=[], zero_pair=None)
    made = dict(strength=np.zeros((0, len(discs))), timing_rad=np.zeros((0, len(discs))), tone_Hz=np.zeros(0), duration_s=np.zeros(0))
    if target.any() and len(last) and rows["after_mask"][last[0], 0] and step < len(saved["plan"]["step_class"]):   # 动作表里还有位置
        bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
        centre_m = np.average(saved["now_m"][target], axis=0, weights=bubbles[target])
        axes = pairs.pair_axes(discs)[1]
        angle = np.radians(float(rows["after"][last[0], 0, 5]))
        zero_pair = int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())
        turn = transports_done(task, choices)[1]
        numbers, each = fork_states.offered(zero_pair, axes, task["aim_offset_um"], task.get("transport"), task.get("parameters"), turn)
        offers, follow = [steps[0] for steps in each], [steps[1:] for steps in each]
        made = knobs_at(saved["plan"], step, task["tone_Hz"], each, centre_m, discs, stem, cfg, unit_sounds(discs, stem, cfg, site))
        offer.update(offers=[{name: (int(value) if name.startswith("trap") else float(value)) for name, value in trap.items()} for trap in offers],
                     zero_pair=zero_pair, numbers=numbers, follow=follow, centre_m=centre_m.tolist())
    np.savez_compressed(task_dir / "OFFER.npz", **made)
    (task_dir / "OFFER.json").write_text(json.dumps(offer, indent=1) + "\n")


def transports_done(task, choices):
    """（搬运的候选号的集合, 这条任务里已经做过几次搬运的动作）。搬运的候选 = task 的 transport 和 parameters 里搬的那几行；
    choices：已经写下的各个选择（choices_of）。"""
    move, more = task.get("transport"), task.get("parameters")
    moving = set(move["numbers"] if move else []) | {number for row in (more["move"] if more else []) for number in row["numbers"]}
    return moving, sum(one["candidate"] in moving for one in choices)


def unit_sounds(discs, stem, cfg, site):
    """designed.command 要的那个函数：unit(音调) → helmet.unit_sound 给的这个音调的两样数，算过的留着。仿真器的环境。"""
    from ..datagen import helmet

    sounds = {}

    def unit(tone_Hz):
        if tone_Hz not in sounds:
            sounds[tone_Hz] = helmet.unit_sound(discs, tone_Hz, stem, cfg["helmet"], site["field"], site["device"])
        return sounds[tone_Hz]

    return unit


def knobs_at(plan, step, tone_Hz, each, centre_m, discs, stem, cfg, unit):
    """一列候选按团心 centre_m（米）算出的旋钮：dict，就是 OFFER.npz 的各项 —— strength、timing_rad（候选 × 片）、tone_Hz、duration_s
    （候选）是头一步的；follow_strength、follow_timing_rad（候选 × 接着走的最多几步 × 片）、follow_tone_Hz、follow_duration_s（候选 ×
    最多几步）是接着走的几步的，没有这一步的填 0。几步的动作各步都按这同一个团心算（搬运的第二步零线顺着搬运方向，团沿这个方向挪了
    不影响它）。each：每个候选的各步（[头一步, 接着走的几步 …]，各是交给 designed.clean_hold 的几个数；fork_states.offered 给的）；
    plan：存档里的动作表（不改它：每个声阱都在它的一份拷贝上把第 step 步换掉再算）；tone_Hz：声阱的音调；unit：unit_sounds 给的。
    仿真器的环境。"""
    from ..datagen import designed

    def knobs_of(trap):
        table = copy.deepcopy(plan)
        designed.clean_hold(table, step, 1, tone_Hz=tone_Hz, **trap)
        return designed.command(table, step, centre_m, discs, stem, cfg, unit)[0]

    knobs = [knobs_of(steps[0]) for steps in each]
    made = dict(strength=np.array([one["strength"] for one in knobs]), timing_rad=np.array([one["timing_rad"] for one in knobs]),
                tone_Hz=np.array([one["tone_Hz"] for one in knobs]), duration_s=np.full(len(knobs), cfg["knobs"]["step_s"]))
    longest = max(len(steps) - 1 for steps in each)
    later = dict(follow_strength=np.zeros((len(each), longest, len(discs))), follow_timing_rad=np.zeros((len(each), longest, len(discs))),
                 follow_tone_Hz=np.zeros((len(each), longest)), follow_duration_s=np.zeros((len(each), longest)))
    for c, steps in enumerate(each):
        for k, trap in enumerate(steps[1:]):
            one = knobs_of(trap)
            later["follow_strength"][c, k], later["follow_timing_rad"][c, k] = one["strength"], one["timing_rad"]
            later["follow_tone_Hz"][c, k], later["follow_duration_s"][c, k] = one["tone_Hz"], cfg["knobs"]["step_s"]
    made.update(later)
    return made


def ahead(site_json, task_dir):
    """仿真器的环境：控制器多看一个动作时（见本文件末尾 plan.depth），按它给的团心算第二个动作的旋钮。读 steps/ahead_XX.json
    （first：留下的各个第一个动作在这份候选里的位置；move_um：模型说的它做完以后团心的位移，沿、横），写 steps/ahead_XX.npz：
    first，和 knobs_at 的各项前面多一维（第一个动作）——第二个动作的全部候选按“团此刻的中心 + 这个位移”算的旋钮。"""
    from ..datagen import chip, generate
    from . import fork_states, pairs

    task_dir, site = Path(task_dir), json.loads(Path(site_json).read_text())
    task, offer = json.loads((task_dir / "TASK.json").read_text()), json.loads((task_dir / "OFFER.json").read_text())
    asked = task_dir / "steps" / f"ahead_{offer['step']:02d}.json"
    ask, choices = json.loads(asked.read_text()), choices_of(task_dir)[0]
    cfg = json.loads((Path(task["run_folder"]) / "RUN.json").read_text())["config"]
    cavity, discs = generate.apparatus(site, cfg)
    stem, axes = chip.walled_stem(cavity), pairs.pair_axes(discs)[1]
    unit = unit_sounds(discs, stem, cfg, site)
    with open((task_dir / "run" if choices else Path(task["run_folder"])) / generate.CHECKPOINT, "rb") as handle:
        plan = pickle.load(handle)["plan"]
    moving, turn = transports_done(task, choices)
    made = []
    for first, (along_um, across_um) in zip(ask["first"], ask["move_um"]):
        centre_m = np.array(offer["centre_m"]) + 1e-6 * np.array([across_um, along_um, 0.0])   # 芯片上 x 横跨通道、y 沿竖通道
        each = fork_states.offered(offer["zero_pair"], axes, task["aim_offset_um"], task.get("transport"), task.get("parameters"),
                                   turn + (offer["numbers"][first] in moving))[1]
        made.append(knobs_at(plan, offer["step"], task["tone_Hz"], each, centre_m, discs, stem, cfg, unit))
    np.savez_compressed(asked.with_suffix(".npz"), first=np.array(ask["first"]), **{name: np.array([one[name] for one in made]) for name in made[0]})


def largest_now(rows, step):
    """第 step 步开始时画面里最大的团在样本 rows 里的行号（它是那条样本一步以后的第 0 个团）：还没走过一步时，下一步的声阱对着的就是它；
    画面里有碎块时，它不一定是上一步开始时最大的那个团变来的。"""
    mine = np.flatnonzero(rows["step"] == step - 1)
    return int(mine[np.where(rows["after_mask"][mine, 0], rows["after"][mine, 0, 2], 0.0).argmax()])


def ratio_of(numbers):
    """样本里一个团的 8 个数 → ln(长 ÷ 宽)。"""
    return float(np.log(numbers[3] / numbers[4]))


def gains_after(history, gain, used):
    """把走过的各步重放一遍，得到此刻的三个幅度系数 {line, point, move}（见本文件开头）。used 为假（不带幅度系数的控制器）时一直是
    gain.start。history：HISTORY.json 的各项，只用已经有结果（seen）、挑的不是全关的那几步。"""
    now = dict(line=gain["start"], point=gain["start"], move=gain["start"])
    for one in history if used else []:
        if "seen" not in one or one["candidate"] is None:
            continue
        said, seen = one["said"], one["seen"]
        if abs(said["shape_ln"]) >= gain["shape_min_ln"]:
            now[one["trap_family"]] = float(np.clip((1 - gain["mix"]) * now[one["trap_family"]] + gain["mix"] * seen["shape_ln"] / said["shape_ln"],
                                                    gain["min"], gain["max"]))
        length = float(np.hypot(*said["move_um"]))
        if length >= gain["move_min_um"]:
            along = float(np.dot(seen["move_um"], said["move_um"])) / length**2
            now["move"] = float(np.clip((1 - gain["mix"]) * now["move"] + gain["mix"] * along, gain["min"], gain["max"]))
    return now


def cost_of(ratio_ln, place_um, goal, cost):
    """离目标的代价（见本文件开头）：goal 里有位置时带位置那一项。"""
    total = ((ratio_ln - goal["ratio_ln"]) / cost["ratio_ln"]) ** 2
    if "along_um" in goal:
        total += (np.hypot(place_um[0] - goal["along_um"], place_um[1] - goal["across_um"]) / cost["position_um"]) ** 2
    return float(total)


def first_inputs(model_cfg, tones_Hz, rows, last, made, now):
    """一份模型对每个候选的头一步的那一批输入：主要的团是此刻的团（now，8 个数），没有近邻；“上一步挪了多少”和上一步的旋钮取自
    上一步的那条样本（rows 的第 last 行）；这一步的旋钮是 made（OFFER.npz）里各个候选的。"""
    import torch

    from ..model import clumps, data

    count = len(made["tone_Hz"])
    before = np.zeros((count, rows["before"].shape[1], 8), np.float32)
    before[:, 0] = now
    mask = np.zeros(before.shape[:2], bool)
    mask[:, 0] = True
    gone = np.zeros((count, rows["before"].shape[1], 2), np.float32)
    gone[:, 0] = now[:2] - rows["before"][last, 0, :2]                # 上一步挪了多少
    repeat = lambda values: np.repeat(np.asarray(values)[None], count, axis=0)
    return dict(
        before_inside=clumps.to_inside(torch.as_tensor(before)), before_move=torch.as_tensor(gone), before_has_move=torch.as_tensor(mask),
        before_mask=torch.as_tensor(mask), tone=torch.as_tensor(data.tone_index(made["tone_Hz"], tones_Hz)),
        knobs=torch.as_tensor(data.knob_numbers(made["tone_Hz"], made["duration_s"], made["strength"], made["timing_rad"], model_cfg)),
        last_tone=torch.as_tensor(data.tone_index(repeat(rows["tone_Hz"][last]), tones_Hz)),
        last_knobs=torch.as_tensor(data.knob_numbers(repeat(rows["tone_Hz"][last]), repeat(rows["duration_s"][last]), repeat(rows["strength"][last]),
                                                     repeat(rows["timing_rad"][last]), model_cfg)),
        has_history=torch.ones(count, dtype=torch.bool), wall=torch.full((count,), float(rows["wall_strength"][last])),
        held_steps=torch.zeros(count))


def predicted(cfg, rows, last, made, now):
    """模型对每个候选推一步（几个种子平均）：返回（每个候选的形状变化 Δln(长 ÷ 宽)（候选）, 位移（候选 × 2：沿、横，微米）,
    每个种子都答得出团的候选（真假））。rows：SAMPLES.npz；last：上一步的那条样本的行号；made：OFFER.npz；now：主要的团此刻的 8 个数。"""
    import torch

    from ..model.net import answered
    from ..model.shape_net import load_model

    count = len(made["tone_Hz"])
    shape, move, good = [], [], np.ones(count, bool)
    for model_dir in cfg["model_dirs"]:
        model, model_cfg, tones_Hz = load_model(HERE / model_dir)
        torch.set_num_threads(model_cfg["training"]["threads"])
        x = first_inputs(model_cfg, np.asarray(tones_Hz, float), rows, last, made, now)
        with torch.no_grad():
            out = model(x)
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        said = out["inside"][torch.arange(count), best].numpy()
        good &= present.any(1).numpy()
        shape.append(said[:, 3] - said[:, 4] - ratio_of(now))
        move.append(said[:, :2] - now[:2])
    return np.mean(shape, axis=0), np.mean(move, axis=0), good


def rolled(cfg, rows, last, made, now, steps):
    """每份模型把每个候选连着推完它的几步（见本文件开头“一条界线”）。steps（候选）：各个候选一共几步（1 + OFFER.json 里它的 follow 的
    长度）；别的参数同 predicted。返回 dict（模型 = cfg.model_dirs 的顺序）：
    ratio_ln   （模型 × 候选）动作做完以后的 ln(长 ÷ 宽)
    place_um   （模型 × 候选 × 2：沿、横）动作做完以后的位置
    failure    （模型 × 候选 × 最多几步）每一步“会失败”的把握；这个候选没有的步是 0；答不出团的那一步和它以后的各步是 1
    answered   （模型 × 候选）每一步都答得出团"""
    import torch

    from ..model import check, data
    from ..model.net import answered
    from ..model.shape_net import load_model

    steps = np.asarray(steps)
    count, longest = len(steps), int(steps.max())
    made_all = dict(ratio_ln=[], place_um=[], failure=[], answered=[])
    for model_dir in cfg["model_dirs"]:
        model, model_cfg, tones_Hz = load_model(HERE / model_dir)
        torch.set_num_threads(model_cfg["training"]["threads"])
        tones_Hz = np.asarray(tones_Hz, float)
        ratio, place = np.zeros(count), np.zeros((count, 2))
        failure, good = np.zeros((count, longest)), np.ones(count, bool)
        keep = np.arange(count)                                   # 还有这一步的候选
        x = first_inputs(model_cfg, tones_Hz, rows, last, made, now)
        for k in range(longest):
            if k:
                more = steps[keep] > k
                tone, duration, strength, timing = (made["follow_" + name][keep[more], k - 1] for name in ("tone_Hz", "duration_s", "strength", "timing_rad"))
                start = check.own_main_start({name: out[name][more] for name in ("inside", "reference")}, present[more],
                                             {name: x[name][more] for name in ("before_inside", "before_mask", "before_move", "before_has_move")}, x)
                x = dict(start, tone=torch.as_tensor(data.tone_index(tone, tones_Hz)),
                         knobs=torch.as_tensor(data.knob_numbers(tone, duration, strength, timing, model_cfg)),
                         last_tone=x["tone"][more], last_knobs=x["knobs"][more], has_history=x["has_history"][more], wall=x["wall"][more],
                         held_steps=x["held_steps"][more])
                keep = keep[more]
            with torch.no_grad():
                out = model(x)
            present, _ = answered(out)
            best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
            said = out["inside"][torch.arange(len(keep)), best].numpy()
            good[keep] &= present.any(1).numpy()
            failure[keep, k] = np.where(good[keep], out["failure"].sigmoid().numpy(), 1.0)
            ratio[keep], place[keep] = said[:, 3] - said[:, 4], said[:, :2]
        for name, value in (("ratio_ln", ratio), ("place_um", place), ("failure", failure), ("answered", good)):
            made_all[name].append(value)
    return {name: np.array(value) for name, value in made_all.items()}


def offer_swirl(cfg, made, now, steps):
    """一份候选里每个候选每一步的声场在团此刻的中心（now 的头两个数：相机看到的团心）处的漩涡数：一列，每个候选一列数（它的几步）。
    用 cfg.model_dirs 头一份模型的声场公式层（model/field.py 的 swirl）。"""
    import torch

    from ..model.shape_net import load_model

    field = load_model(HERE / cfg["model_dirs"][0])[0].base.field
    tone, drive, owner = [made["tone_Hz"]], [made["strength"] * np.exp(1j * made["timing_rad"])], [np.arange(len(steps))]
    for c, count in enumerate(steps):                             # 头一步以后的各步，接在全部候选的头一步后面
        tone.append(made["follow_tone_Hz"][c, :count - 1])
        drive.append(made["follow_strength"][c, :count - 1] * np.exp(1j * made["follow_timing_rad"][c, :count - 1]))
        owner.append(np.full(count - 1, c))
    tone, drive, owner = np.concatenate(tone), np.concatenate(drive), np.concatenate(owner)
    here = np.repeat(np.asarray(now[None, :2], float), len(tone), axis=0)
    swirl = field.swirl(torch.as_tensor(tone), torch.as_tensor(drive), torch.as_tensor(here)).numpy()
    return [swirl[owner == c].tolist() for c in range(len(steps))]


def spread_of(ratio_ln, place_um, cost):
    """几份模型的答案散开的程度（候选）：各份答案到它们的平均的距离²（按 cost_of 的两个除数）的平均。ratio_ln（模型 × 候选）、
    place_um（模型 × 候选 × 2）。带位置的目标下，各份的距离²的平均 = 平均答案的距离² + 这个数。"""
    return ((((ratio_ln - ratio_ln.mean(0)) / cost["ratio_ln"]) ** 2).mean(0)
            + ((np.linalg.norm(place_um - place_um.mean(0), axis=-1) / cost["position_um"]) ** 2).mean(0))


def failure_of(answers):
    """每个候选失败的把握（见本文件开头的 p）：返回（p（候选）, 每一步三份模型的把握的平均（候选 × 步））。answers = rolled 的结果。"""
    by_step = answers["failure"].mean(0)
    return 1 - np.prod(1 - by_step, axis=1), by_step


def weighed(answers, goal, cost):
    """每个候选的 p 和 D（见本文件开头“一条界线”）：answers = rolled 的结果。返回 dict：failure（候选）p；failure_by_step（候选 × 步）
    每一步三份模型的把握的平均；distance（候选）D = 答得出团的几份模型各自的距离²的平均，没有一份答得出的是 None。"""
    p, by_step = failure_of(answers)
    distance = []
    for c in range(len(p)):
        mine = np.flatnonzero(answers["answered"][:, c])
        distance.append(float(np.mean([cost_of(answers["ratio_ln"][m, c], answers["place_um"][m, c], goal, cost) for m in mine])) if len(mine) else None)
    return dict(failure=p.tolist(), failure_by_step=by_step.tolist(), distance=distance)


def looked_ahead(cfg, rows, last, made, now, steps, first, later, goal, left_out):
    """多看一个动作（见本文件末尾 plan.depth）：first 里的每个候选 a 后面接上每个候选 b，每份模型把这一串连着推完（rolled）。
    made：OFFER.npz（各个候选按团此刻的中心算的旋钮；a 用它）；steps（候选）：各个候选一共几步；first：留下的各个 a 在候选里的位置；
    later：steps/ahead_XX.npz（b 的旋钮，按 a 做完以后预测的团心算的，第一维是 first 里的第几个）；left_out（候选）：不参加的候选，
    也不当第二个动作。返回 dict，第一维都是 first 里的各个 a：
    distance   （a × b）每一串的 D（同 weighed：答得出团的几份模型各自的距离²的平均），没有一份答得出的是 None
    failure    （a × b）每一串的 p = 1 −（1 − 各步的把握）连乘
    best       （a）留下的串（p 不超过 hazard_max、b 参加、有 D）里 D 最小的那个 b 在候选里的位置；一串也没留下是 None
    ratio_ln、place_um   （a × b）两个动作以后的 ln(长 ÷ 宽)、位置：答得出团的几份模型的平均（没有一份答得出的是 None）"""
    steps = np.asarray(steps)
    count, plates = len(steps), made["strength"].shape[1]
    a, b = np.repeat(np.asarray(first), count), np.tile(np.arange(count), len(first))   # 每一串的第一个、第二个动作
    which = np.repeat(np.arange(len(first)), count)                                    # 这一串的 a 是 first 里的第几个
    longest = int((steps[a] + steps[b]).max()) - 1
    chain = dict({name: made[name][a] for name in ("tone_Hz", "duration_s", "strength", "timing_rad")},
                 follow_tone_Hz=np.zeros((len(a), longest)), follow_duration_s=np.zeros((len(a), longest)),
                 follow_strength=np.zeros((len(a), longest, plates)), follow_timing_rad=np.zeros((len(a), longest, plates)))
    for n in range(len(a)):
        own = steps[a[n]] - 1                                     # a 头一步以后还有几步；后面接 b 的头一步和它接着走的几步
        for name in ("tone_Hz", "duration_s", "strength", "timing_rad"):
            chain["follow_" + name][n, :own] = made["follow_" + name][a[n], :own]
            chain["follow_" + name][n, own] = later[name][which[n], b[n]]
            chain["follow_" + name][n, own + 1:own + steps[b[n]]] = later["follow_" + name][which[n], b[n], :steps[b[n]] - 1]
    answers = rolled(cfg, rows, last, chain, now, steps[a] + steps[b])
    scored = weighed(answers, goal, cfg["cost"])
    square = lambda values: [list(values[k * count:(k + 1) * count]) for k in range(len(first))]
    distance, failure = square(scored["distance"]), square(scored["failure"])
    best = []
    for k in range(len(first)):
        kept = [c for c in range(count) if not left_out[c] and failure[k][c] <= cfg["hazard_max"] and distance[k][c] is not None]
        best.append(min(kept, key=lambda c: distance[k][c], default=None))
    mean = lambda values: square([values[answers["answered"][:, n], n].mean(0).tolist() if answers["answered"][:, n].any() else None for n in range(len(a))])
    return dict(distance=distance, failure=failure, best=best, ratio_ln=mean(answers["ratio_ln"]), place_um=mean(answers["place_um"]))


def by_hand(cfg, task, ratio_ln, place_um):
    """手工规则挑的候选号（见本文件开头）。"""
    hand, goal = cfg["hand"], task["goal"]

    def shape_rule():
        gap = goal["ratio_ln"] - ratio_ln
        weak = abs(gap) < hand["strong_gap_ln"]
        return (hand["longer"] if gap > 0 else hand["rounder"])[int(weak)]

    if task["kind"] == "shape":
        return shape_rule()
    away = np.array([goal["along_um"] - place_um[0], goal["across_um"] - place_um[1]])
    if np.hypot(*away) > cfg["tasks"]["move"]["tolerance_um"]:
        return cfg["candidates"]["move"][int((AIMS @ away).argmax())]
    return shape_rule()


def control(config_json, task_dir):
    """带 PyTorch 的环境：读样本，看上一步的结果，结束这条任务（写 RESULT.json）或者挑下一步（写 steps/choice_XX.json）。"""
    from ..model.data import step_flags

    cfg, task_dir = json.loads(Path(config_json).read_text()), Path(task_dir)
    task, offer = json.loads((task_dir / "TASK.json").read_text()), json.loads((task_dir / "OFFER.json").read_text())
    rows, made = dict(np.load(task_dir / "SAMPLES.npz")), dict(np.load(task_dir / "OFFER.npz"))
    history = json.loads((task_dir / "HISTORY.json").read_text()) if (task_dir / "HISTORY.json").is_file() else []
    step, goal, kinds = offer["step"], task["goal"], cfg["tasks"][task["kind"]]
    if history and history[-1]["step"] == step:                   # 上一次在这一步挑完还没写下选择就断了：重挑
        history.pop()
    if offer.get("run_ended"):                                    # 上一步没算完仿真的运行就结束了（团被甩到有壁那一段的尽头、粒子离了场等）
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=False, ended="simulation ended: " + offer["run_ended"], steps=sum(one.get("steps", 1) for one in history), state=None, goal=goal,
                      gains=gains_after(history, cfg["gain"], task["controller"] == "model_gain"), cost=None, history=history)
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    walked = sum(one.get("steps", 1) for one in history)          # 已经走了几步
    if not ((rows["step"] == step - 1) & (rows["clump"] == 0)).any():   # 连着几步的动作：头一步以后画面里就没有团了，后面的步没有对准的团
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=False, ended="event: no cluster in view during the action", steps=walked, state=None, goal=goal,
                      gains=gains_after(history, cfg["gain"], task["controller"] == "model_gain"), cost=None, history=history)
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    last = int(np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))[0])   # 上一步的声阱对着的团（那一步开始时画面里最大的）
    if not history:                                               # 还没走过一步
        last = largest_now(rows, step)
    every = step_flags(rows, cfg["unseen_max"], cfg.get("split_max"))
    flags = {name: bool(values[last]) for name, values in every.items()}
    now = rows["after"][last, 0]
    ended = None
    split = {}                                                    # 分裂的容差（见本文件末尾）：RESULT.json 里多记的两项
    if "split_max" in cfg:                                        # 所控制的团从任务第一步起累计掉出去的面积占比
        gone = lambda some: float(1 - np.prod(1 - every["split_share"][some]))
        split = dict(split_cumulative=gone(np.flatnonzero((rows["step"] >= task["fork_step"]) & (rows["clump"] == 0))), split_exceeded_by=None)
    if history:                                                   # 上一个动作的结果（一个动作可以是连着的几步）
        acted = [int(np.flatnonzero((rows["step"] == step - 1 - back) & (rows["clump"] == 0))[0]) for back in range(history[-1].get("steps", 1))][::-1]
        event = [name for name in ("split", "bubbles", "scattered") if any(every[name][row] for row in acted)]
        if split:
            history[-1].update(split_share=gone(acted), split_cumulative=split["split_cumulative"])
            if "split" in event:
                split["split_exceeded_by"] = "single step"
            elif split["split_cumulative"] > cfg["split_max"]:
                split["split_exceeded_by"] = "cumulative"
                event.insert(0, "split")
        jump = max((float(np.hypot(*(rows["after"][row, 0, :2] - rows["before"][row, 0, :2]))) for row in acted if every["still_there"][row]), default=0.0)
        if event:
            ended = "event: " + ", ".join(event)
        elif "flung_um" in cfg and jump > cfg["flung_um"]:
            ended = "flung"
        elif any(every["out"][row] for row in acted):
            ended = "out of view"
        if flags["still_there"]:
            before = rows["before"][acted[0], 0]
            history[-1]["seen"] = dict(shape_ln=ratio_of(now) - ratio_of(before), move_um=(now[:2] - before[:2]).tolist(),
                                       area_ratio=float(now[2] / before[2]))
    state = dict(ratio_ln=ratio_of(now), along_um=float(now[0]), across_um=float(now[1]), area_um2=float(now[2])) if flags["still_there"] else None
    place = None if state is None else (state["along_um"], state["across_um"])
    gains = gains_after(history, cfg["gain"], task["controller"] == "model_gain")
    reached = False
    if ended is None:
        apart = dict(ratio_ln=state["ratio_ln"] - goal["ratio_ln"])
        if task["kind"] == "shape":
            reached = abs(apart["ratio_ln"]) <= kinds["tolerance_ln"]
        else:
            apart["position_um"] = float(np.hypot(place[0] - goal["along_um"], place[1] - goal["across_um"]))
            reached = apart["position_um"] <= kinds["tolerance_um"] and abs(apart["ratio_ln"]) <= kinds["shape_tolerance_ln"]
        if reached:
            ended = "reached"
        elif walked >= goal["steps"]:
            ended = "steps used up"
        elif not offer["offers"]:
            ended = "no cluster to aim at"
    if ended is not None:
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=reached, ended=ended, steps=walked, state=state, goal=goal, gains=gains,
                      cost=None if state is None else cost_of(state["ratio_ln"], place, goal, cfg["cost"]), **split, history=history)
        (task_dir / "HISTORY.json").write_text(json.dumps(history, indent=1) + "\n")
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    family = lambda candidate: "line" if candidate in cfg["candidates"]["line"] else "point"
    numbers = offer.get("numbers") or list(range(len(offer["offers"])))          # 各个候选的候选号；pick 是它在这一列里的位置
    follow = offer.get("follow") or [[] for _ in numbers]
    permitted = cfg["candidates"].get("allowed")
    entry = dict(step=step, state=state, gains=gains)
    if "swirl_max" in cfg["candidates"]:                          # 核一次这份候选的漩涡数（见本文件开头）
        offer["swirl"] = offer_swirl(cfg, made, now, [1 + len(rest) for rest in follow])
        (task_dir / "OFFER.json").write_text(json.dumps(offer, indent=1) + "\n")
        swirling = {number: values for number, values in zip(numbers, offer["swirl"])
                    if number in cfg["candidates"]["line"] and max(abs(value) for value in values) > cfg["candidates"]["swirl_max"]}
        if swirling:
            raise ValueError(f"{task['name']} 第 {step} 步：压、搬两族的候选里有漩涡数超过 {cfg['candidates']['swirl_max']} 的：{swirling}")
    if task["controller"] == "hand":
        pick = numbers.index(by_hand(cfg, task, state["ratio_ln"], place))
    elif "hazard_max" in cfg:                                     # 一条界线（见本文件开头）
        lengths = [1 + len(rest) for rest in follow]
        answers = rolled(cfg, rows, last, made, now, lengths)
        scored = weighed(answers, goal, cfg["cost"])
        stay = cost_of(state["ratio_ln"], place, goal, cfg["cost"])
        blocked = [p > cfg["hazard_max"] for p in scored["failure"]]
        left_out = [permitted is not None and number not in permitted for number in numbers]   # 不在 candidates.allowed 里的不参加
        open_ = [c for c in range(len(numbers)) if not blocked[c] and not left_out[c]]
        worth, looked = scored["distance"], None                  # 每个候选按什么数比：只看一个动作时是它的 D
        if cfg.get("plan", {}).get("depth", 1) > 1 and open_:     # 看两个动作（见本文件末尾）：比 V
            asked = task_dir / "steps" / f"ahead_{step:02d}.json"
            if not asked.with_suffix(".npz").is_file():           # 先请仿真器那一侧按预测的团心算第二个动作的旋钮，run 算完再回到这里
                move = [(answers["place_um"][answers["answered"][:, c], c].mean(0) - now[:2]).tolist() for c in open_]
                asked.write_text(json.dumps(dict(step=step, first=open_, move_um=move), indent=1) + "\n")
                return
            looked = looked_ahead(cfg, rows, last, made, now, lengths, open_, dict(np.load(asked.with_suffix(".npz"))), goal, left_out)
            worth, then, chance = [None] * len(numbers), [None] * len(numbers), [None] * len(numbers)
            for k, c in enumerate(open_):
                b = looked["best"][k]
                further = b is not None and looked["distance"][k][b] < scored["distance"][c]   # 接上 b 比做完 a 就停更近
                worth[c], then[c] = (looked["distance"][k][b], numbers[b]) if further else (scored["distance"][c], None)
                chance[c] = looked["failure"][k][b] if further else scored["failure"][c]
        best = min(open_, key=lambda c: worth[c], default=None)
        pick = best if best is not None and worth[best] < stay else None
        entry.update(numbers=numbers, **scored, blocked=blocked, distance_of_staying=stay, models={name: value.tolist() for name, value in answers.items()})
        if permitted is not None:
            entry["not_allowed"] = left_out
        if looked is not None:
            entry.update(distance_ahead=worth, follow_up=then, failure_ahead=chance,
                         ahead=dict(first=[numbers[c] for c in open_], distance=looked["distance"], failure=looked["failure"]))
        if pick is not None and answers["answered"][:, pick].any():
            mine = answers["answered"][:, pick]
            entry["said"] = dict(shape_ln=float(answers["ratio_ln"][mine, pick].mean() - state["ratio_ln"]),
                                 move_um=(answers["place_um"][mine, pick].mean(0) - np.array(place)).tolist(), failure=scored["failure"][pick])
            if looked is not None:                                # 模型说的“两个动作以后”；a 做完就停最近时，就是一个动作以后
                entry["said_ahead"] = dict(entry["said"], follow_up=then[pick])
                if then[pick] is not None:
                    k, b = open_.index(pick), numbers.index(then[pick])
                    entry["said_ahead"] = dict(follow_up=then[pick], shape_ln=looked["ratio_ln"][k][b] - state["ratio_ln"],
                                               move_um=(np.array(looked["place_um"][k][b]) - np.array(place)).tolist(), failure=chance[pick])
    else:
        shape, move, good = predicted(cfg, rows, last, made, now)
        measured = cfg.get("transport", {}).get("move_by_measurement_um")
        if measured is not None:                                  # 搬运的动作：位移按分叉里量到的算，不问模型
            for k, number in enumerate(cfg["transport"]["numbers"]):
                move[numbers.index(number)] = measured * AIMS[k]
        good &= np.array([permitted is None or number in permitted for number in numbers])
        scaled = [gains[family(numbers[c])] * shape[c] for c in range(len(shape))]
        costs = [cost_of(state["ratio_ln"] + scaled[c], (place[0] + gains["move"] * move[c, 0], place[1] + gains["move"] * move[c, 1]), goal, cfg["cost"])
                 if good[c] else None for c in range(len(shape))]
        stay = cost_of(state["ratio_ln"], place, goal, cfg["cost"])
        best = min((c for c in range(len(shape)) if good[c]), key=lambda c: costs[c], default=None)
        pick = best if best is not None and costs[best] < stay else None
        entry.update(numbers=numbers, model_shape_ln=shape.tolist(), model_move_um=move.tolist(), answered=good.tolist(), costs=costs, cost_of_staying=stay)
        if pick is not None:
            entry["said"] = dict(shape_ln=float(shape[pick]), move_um=move[pick].tolist())
    candidate = None if pick is None else numbers[pick]
    entry.update(candidate=candidate, trap_family=None if candidate is None else family(candidate), steps=1 if pick is None else 1 + len(follow[pick]))
    history.append(entry)
    (task_dir / "HISTORY.json").write_text(json.dumps(history, indent=1) + "\n")
    choice = dict(step=step, candidate=candidate, trap=None if pick is None else offer["offers"][pick], follow=[] if pick is None else follow[pick])
    (task_dir / "steps" / f"choice_{step:02d}.json").write_text(json.dumps(choice, indent=1) + "\n")


def run(site_json, config_json, task_dir):
    """做一条任务：轮流启动 simulate（仿真器的解释器）和 control（带 PyTorch 的解释器），到写出 RESULT.json 为止。被打断以后再跑一遍
    就从断的地方接着做（走到哪一步看文件夹里的文件）。子进程出错时报错停下。"""
    task_dir, python = Path(task_dir), json.loads(Path(site_json).read_text())["python"]
    task = json.loads((task_dir / "TASK.json").read_text())
    env = dict(os.environ, PYTHONFAULTHANDLER="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    spent = json.loads((task_dir / "TIMES.json").read_text()) if (task_dir / "TIMES.json").is_file() else []
    with open(task_dir / "log.txt", "ab") as log:
        while not (task_dir / "RESULT.json").is_file():
            taken = choices_of(task_dir)[1]
            offered = json.loads((task_dir / "OFFER.json").read_text())["step"] if (task_dir / "OFFER.json").is_file() else -1
            asked = task_dir / "steps" / f"ahead_{offered:02d}.json"
            if offered < task["fork_step"] + taken:               # 最新的选择还没走，或者还没有第一份候选
                words = [python["simulator"], "-B", "-m", "worldmodel.planner.closed_loop", "simulate", site_json, str(task_dir)]
            elif asked.is_file() and not asked.with_suffix(".npz").is_file():   # 控制器要第二个动作的旋钮（多看一个动作）
                words = [python["simulator"], "-B", "-m", "worldmodel.planner.closed_loop", "ahead", site_json, str(task_dir)]
            else:
                words = [python["torch"], "-B", "-m", "worldmodel.planner.closed_loop", "control", config_json, str(task_dir)]
            begin = time.perf_counter()
            subprocess.run(words, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            spent.append(dict(step=max(offered, task["fork_step"] + taken), call=words[4], seconds=time.perf_counter() - begin))
            (task_dir / "TIMES.json").write_text(json.dumps(spent, indent=1) + "\n")
    return task["name"]


def batch(site_json, config_json, out_dir, workers):
    """把 OUT_DIR/TASKS.json 里没做完的任务做完，同时做 workers 条；每条做完打印一行。"""
    out_dir = Path(out_dir)
    names = [name for name in json.loads((out_dir / "TASKS.json").read_text()) if not (out_dir / "tasks" / name / "RESULT.json").is_file()]
    print(len(names), "tasks to do,", workers, "at a time", flush=True)
    begin = time.perf_counter()

    def one(name):
        try:
            run(site_json, config_json, out_dir / "tasks" / name)
            made = json.loads((out_dir / "tasks" / name / "RESULT.json").read_text())
            return f"{name}: {'success' if made['success'] else 'not reached'} ({made['ended']}), {made['steps']} steps"
        except subprocess.CalledProcessError as error:
            return f"{name}: ERROR, exit code {error.returncode}, see its log.txt"

    with ThreadPoolExecutor(int(workers)) as pool:
        for count, words in enumerate(pool.map(one, names), start=1):
            print(f"{count}/{len(names)} {words}; {time.perf_counter() - begin:.0f} s", flush=True)


def decision_seconds(task_dir):
    """一条任务每次决策用了多少秒（一列，按步排）：TIMES.json 里这一步的 control 和 ahead 的秒数相加，只算写下了选择的那些步。
    没有 TIMES.json 的任务（2026-12-22 以前跑的）是空的一列。"""
    task_dir = Path(task_dir)
    spent = {}
    for one in json.loads((task_dir / "TIMES.json").read_text()) if (task_dir / "TIMES.json").is_file() else []:
        if one["call"] != "simulate" and (task_dir / "steps" / f"choice_{one['step']:02d}.json").is_file():
            spent[one["step"]] = spent.get(one["step"], 0.0) + one["seconds"]
    return [spent[step] for step in sorted(spent)]


def collect(config_json, out_dir):
    """汇总全部做完的任务、算两条判据（见本文件开头），写 OUT_DIR/CLOSED_LOOP.json。"""
    from ..model import check

    cfg, out_dir = json.loads(Path(config_json).read_text()), Path(out_dir)
    names = json.loads((out_dir / "TASKS.json").read_text())
    results = [json.loads((out_dir / "tasks" / name / "RESULT.json").read_text()) for name in names if (out_dir / "tasks" / name / "RESULT.json").is_file()]
    slim = [{key: value for key, value in one.items() if key != "history"} for one in results]
    table = {(one["kind"], one["seed"], one["controller"]): one for one in results}
    pairs = sorted({(kind, seed) for kind, seed, _ in table})       # 一个起点上的一个任务
    seeds = np.array([seed for _, seed in pairs])
    worst = max((one["cost"] for one in results if one["cost"] is not None), default=0.0)
    value = lambda key, controller, name: np.array([float(table[(kind, seed, controller)][name] if table[(kind, seed, controller)][name] is not None else worst)
                                                    for kind, seed in pairs])
    by_controller = {}
    for controller in cfg["controllers"]:
        mine = [one for one in results if one["controller"] == controller]
        by_kind = {}
        for kind in ("shape", "move"):
            some = [one for one in mine if one["kind"] == kind]
            done = [one for one in some if one["state"] is not None]
            by_kind[kind] = dict(
                tasks=len(some), successes=sum(one["success"] for one in some), steps_of_successes=[one["steps"] for one in some if one["success"]],
                events=sum(one["ended"].startswith("event") for one in some), flung=sum(one["ended"] == "flung" for one in some),
                out_of_view=sum(one["ended"] == "out of view" for one in some),
                picked={str(number): count for number, count in sorted(
                    {number: sum(step["candidate"] == number for one in some for step in one["history"])
                     for number in {step["candidate"] for one in some for step in one["history"]}}.items(), key=lambda item: str(item[0]))},
                simulation_ended=sum(one["ended"].startswith("simulation ended") for one in some),
                steps_used_up=sum(one["ended"] == "steps used up" for one in some),
                end_ratio_error_ln_median=float(np.median([abs(one["state"]["ratio_ln"] - one["goal"]["ratio_ln"]) for one in done])) if done else None,
                end_position_error_um_median=float(np.median([np.hypot(one["state"]["along_um"] - one["goal"]["along_um"],
                                                                        one["state"]["across_um"] - one["goal"]["across_um"]) for one in done]))
                if done and kind == "move" else None,
                gains_at_the_end={name: [one["gains"][name] for one in some] for name in ("line", "point", "move")})
        by_controller[controller] = by_kind

    def statistic(times):
        mean = lambda values: float(np.average(values, weights=times))
        success = {controller: mean(value(None, controller, "success")) for controller in cfg["controllers"]}
        cost = {controller: mean(value(None, controller, "cost")) for controller in cfg["controllers"]}
        made = {**{f"success.{name}": number for name, number in success.items()}, **{f"cost.{name}": number for name, number in cost.items()}}
        for name, numbers, a, b in (("success", success, "model_gain", "hand"), ("cost", cost, "model_gain", "model"), ("success", success, "model", "hand")):
            if a in numbers and b in numbers:                     # 只比这份配置里有的控制器
                made[f"{name}.{a}_minus_{b}"] = numbers[a] - numbers[b]
        return made

    complete = all((kind, seed, controller) in table for kind, seed in pairs for controller in cfg["controllers"])
    record = dict(config=cfg, tasks=len(names), finished=len(results), by_controller=by_controller, results=slim)
    spent = {controller: [seconds for one in results if one["controller"] == controller for seconds in decision_seconds(out_dir / "tasks" / one["name"])]
             for controller in cfg["controllers"]}
    if any(spent.values()):                                       # 每次决策用了多少秒（run 记的 TIMES.json）
        record["decision_seconds"] = {controller: dict(decisions=len(some), median=float(np.median(some)), largest=float(max(some)))
                                      for controller, some in spent.items() if some}
    if complete and pairs:
        made = check.resample(statistic, seeds, np.random.default_rng(0), cfg["bootstraps"])
        record.update(compared=made, cost_when_the_cluster_is_gone=worst)
        if "model_gain" in cfg["controllers"]:
            record["criteria"] = dict(
                able=dict(model_gain_minus_hand=made["success.model_gain_minus_hand"], passed=bool(made["success.model_gain_minus_hand"]["high"] >= 0)),
                gain=dict(model_gain_minus_model=made["cost.model_gain_minus_model"], passed=bool(made["cost.model_gain_minus_model"]["low"] <= 0)))
    if "model_ended_badly_max" in cfg.get("criteria", {}):        # 第四轮的判据 2-1、2-2（见本文件开头“一条界线”）
        mine = [one for one in results if one["controller"] == "model"]
        badly = [one["name"] for one in mine if one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"]
        moved = by_controller["model"]["move"]["successes"]
        record.setdefault("criteria", {}).update(
            model_not_failing=dict(model_tasks=len(mine), ended_by_event_flung_or_simulation_end=badly, allowed=cfg["criteria"]["model_ended_badly_max"],
                                   passed=bool(len(badly) <= cfg["criteria"]["model_ended_badly_max"])),
            model_moves=dict(successes=moved, needed=cfg["criteria"]["model_move_successes_min"],
                             passed=bool(moved >= cfg["criteria"]["model_move_successes_min"])))
    if "move_successes_min" in cfg.get("criteria", {}):           # 第三轮的两条判据（见本文件开头）
        moves = [one for one in results if one["kind"] == "move"]
        most = max(by_controller[controller]["move"]["successes"] for controller in cfg["controllers"])
        thrown = sum(one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung" for one in moves)
        record.setdefault("criteria", {}).update(
            move_done=dict(best_controller_successes=most, needed=cfg["criteria"]["move_successes_min"], passed=bool(most >= cfg["criteria"]["move_successes_min"])),
            not_thrown=dict(move_tasks=len(moves), ended_by_event_or_thrown=thrown, allowed=cfg["criteria"]["thrown_max"],
                            passed=bool(thrown <= cfg["criteria"]["thrown_max"])))
    (out_dir / "CLOSED_LOOP.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key not in ("config", "results")}, indent=1))


def versus(config_json, with_dir, without_dir, out_json):
    """带参数、不带参数两遍闭环成对比较（判据 3-1、3-2；见本文件开头）：写 OUT_JSON。"""
    from ..model import check

    cfg = json.loads(Path(config_json).read_text())
    both = [json.loads((Path(folder) / "CLOSED_LOOP.json").read_text()) for folder in (with_dir, without_dir)]
    worst = max(one["cost"] for made in both for one in made["results"] if one["cost"] is not None)
    table = [{(one["kind"], one["seed"]): (one["cost"] if one["cost"] is not None else worst) for one in made["results"] if one["controller"] == "model"}
             for made in both]
    pairs = sorted(table[0])                                      # 一个起点上的一个任务
    gap = np.array([table[0][pair] - table[1][pair] for pair in pairs])
    made = check.resample(lambda times: {"cost.with_minus_without": float(np.average(gap, weights=times))}, np.array([seed for _, seed in pairs]),
                          np.random.default_rng(0), cfg["bootstraps"])["cost.with_minus_without"]
    picked = {}
    for kind in both[0]["by_controller"]["model"].values():
        for number, count in kind["picked"].items():
            picked[number] = picked.get(number, 0) + count
    new = {str(number) for family in ("press", "move") for row in cfg["parameters"][family] for number in row["numbers"]}   # parameters 里另有一项说明文字 use
    acted = sum(count for number, count in picked.items() if number != "None")
    share = sum(count for number, count in picked.items() if number in new) / acted if acted else 0.0
    record = dict(
        with_dir=str(with_dir), without_dir=str(without_dir), cost_when_the_cluster_is_gone=worst,
        tasks=[dict(kind=kind, seed=seed, cost_with=table[0][(kind, seed)], cost_without=table[1][(kind, seed)]) for kind, seed in pairs],
        picked_with=picked,
        criteria=dict(not_worse=dict(cost_with_minus_without=made, passed=bool(made["low"] <= 0)),
                      used=dict(actions=acted, new_parameter_actions=sum(count for number, count in picked.items() if number in new), share=share,
                                needed=cfg["criteria"]["new_parameter_share_min"], passed=bool(share >= cfg["criteria"]["new_parameter_share_min"]))))
    record["criteria"]["both_passed"] = bool(record["criteria"]["not_worse"]["passed"] and record["criteria"]["used"]["passed"])
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


def deeper(config_json, deep_dir, shallow_dir, out_json):
    """看两个动作、看一个动作两遍闭环成对比较（判据 5-1、5-2 和几样只报告的数；见本文件末尾）：写 OUT_JSON。"""
    c = json.loads(Path(config_json).read_text())["criteria"]
    both, tables = {}, {}
    for depth, folder in (("two_actions", Path(deep_dir)), ("one_action", Path(shallow_dir))):
        both[depth] = json.loads((folder / "CLOSED_LOOP.json").read_text())
        tables[depth] = {name: json.loads((folder / "tasks" / name / "RESULT.json").read_text()) for name in json.loads((folder / "TASKS.json").read_text())}

    def away(one):
        """这条任务结束时离目标位置多远（微米）；只管形状的任务、团已经没了的是 None。"""
        if one["state"] is None or "along_um" not in one["goal"]:
            return None
        return float(np.hypot(one["state"]["along_um"] - one["goal"]["along_um"], one["state"]["across_um"] - one["goal"]["across_um"]))

    rows = {depth: [dict(name=one["name"], ended=one["ended"], success=one["success"], steps=one["steps"], cost=one["cost"], position_error_um=away(one),
                         ratio_error_ln=None if one["state"] is None else one["state"]["ratio_ln"] - one["goal"]["ratio_ln"],
                         split_cumulative=one.get("split_cumulative"), split_exceeded_by=one.get("split_exceeded_by"),
                         picked=[step["candidate"] for step in one["history"]], follow_up=[step.get("said_ahead", {}).get("follow_up") for step in one["history"]])
                    for one in table.values() if one["controller"] == "model"] for depth, table in tables.items()}
    count = lambda depth, test: sum(test(one) for one in rows[depth])
    reached = {depth: count(depth, lambda one: one["success"]) for depth in rows}
    events = {depth: count(depth, lambda one: one["ended"].startswith("event")) for depth in rows}
    badly = {depth: count(depth, lambda one: one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung") for depth in rows}
    long_moves = [dict(name=name, position_error_um=away(tables["two_actions"][name]),
                       one_action_position_error_um=away(tables["one_action"][name])) for name in c["long_move_tasks"]]
    within = [one["position_error_um"] is not None and one["position_error_um"] <= c["long_move_position_um"] for one in long_moves]

    # 两个动作的预测准不准：下一次决策真的挑了 follow_up 的那些决策；并排的是同一遍里一个动作的预测
    two, single = [], []
    for one in tables["two_actions"].values():
        if one["controller"] != "model":
            continue
        states = [step["state"] for step in one["history"]] + [one["state"]]
        for k, step in enumerate(one["history"]):
            if "said" in step and "seen" in step:
                single.append((float(np.hypot(*(np.array(step["said"]["move_um"]) - step["seen"]["move_um"]))), abs(step["said"]["shape_ln"] - step["seen"]["shape_ln"])))
            wanted = step.get("said_ahead", {}).get("follow_up")
            if wanted is not None and k + 1 < len(one["history"]) and one["history"][k + 1]["candidate"] == wanted and states[k + 2] is not None:
                seen_move = np.array([states[k + 2]["along_um"] - states[k]["along_um"], states[k + 2]["across_um"] - states[k]["across_um"]])
                seen_shape = states[k + 2]["ratio_ln"] - states[k]["ratio_ln"]
                two.append((float(np.hypot(*(np.array(step["said_ahead"]["move_um"]) - seen_move))), abs(step["said_ahead"]["shape_ln"] - seen_shape)))
    errors = lambda some: dict(predictions=len(some), position_error_um_median=float(np.median([p for p, _ in some])) if some else None,
                               shape_error_ln_median=float(np.median([s for _, s in some])) if some else None)
    deep = both["two_actions"]["criteria"]
    record = dict(
        deep_dir=str(deep_dir), shallow_dir=str(shallow_dir), model_tasks=rows, reached=reached, events=events,
        ended_by_event_flung_or_simulation_end=badly, decision_seconds={depth: made.get("decision_seconds") for depth, made in both.items()},
        prediction_errors=dict(two_actions=errors(two), one_action=errors(single)),
        criteria={"5-1": dict(tasks=long_moves, allowed_um=c["long_move_position_um"], passed=bool(all(within))),
                  "5-2": dict(reached=reached, events=events, passed=bool(reached["two_actions"] >= reached["one_action"] and events["two_actions"] <= events["one_action"])),
                  "2-1": deep["model_not_failing"], "2-2": deep["model_moves"]})
    record["criteria"]["all_passed"] = bool(all(record["criteria"][name]["passed"] for name in ("5-1", "5-2", "2-1", "2-2")))
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "model_tasks"}, indent=1))


if __name__ == "__main__":
    dict(tasks=tasks, simulate=simulate, ahead=ahead, control=control, run=run, batch=batch, collect=collect, versus=versus,
         deeper=deeper)[sys.argv[1]](*sys.argv[2:])
