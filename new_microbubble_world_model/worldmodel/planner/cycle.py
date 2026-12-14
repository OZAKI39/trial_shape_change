"""“弄松 → 压”的循环测试和它的参数扫描：先用“波峰压在团上、音调按团的大小取”把压实的团弄松一步，再用声阱压，反复几次，
看团能不能在长条和圆盘之间来回变。一份设置里可以列很多种参数组合，每个起点把每一种都算一遍。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.cycle starts CYCLE_JSON SITE_JSON DATA_DIR FOLLOW_DIR OUT_DIR   再挑一批没用过的起点（见下；OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.cycle plan CYCLE_JSON DATA_DIR FOLLOW_DIR OUT_DIR [LAW]   出题（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.cycle run SITE_JSON DATA_DIR OUT_DIR WORKERS [ONLY] 算：一个起点的一种组合是一份活，同时算 WORKERS 份。
                                                                                     ONLY（可以不写）= 只算这几次，写成 起点:组,起点:组,…（如 8:g0062,40:g0061）
    python -m worldmodel.planner.cycle gather DATA_DIR OUT_DIR                       只汇总：把已经量完的那些次写成 CYCLED.npz（run 算完时自己会做；
                                                                                     中途停下、还有没算的时候用它）
FOLLOW_DIR：“音调跟着团走”测试的文件夹（用它的起点），或者 starts 写出的文件夹（那些起点再加新挑的）。
数都在 CYCLE_JSON（configs/cycle_test.json、configs/cycle_scan.json、configs/cycle_extend.json、configs/cycle_body.json、
configs/loosen_node.json、configs/loosen_hold.json、configs/loosen_both.json）。
CYCLE_JSON 里可以多写一项 simulation（不写 = 没有）：这一轮另外改的仿真设置，盖在起点那条运行自己的仿真设置上
（configs/cycle_body.json 用它打开仿真器的“整团阻力”）。也可以写一项 laws（几种算法各自的仿真设置），出题时在命令行最后写
其中一种的名字 LAW，这一轮的 simulation 就取它（同一份设置在几种阻力算法下各算一遍时用，一种算法一个 OUT_DIR）。

为什么要做：
    “声阱的形状”测试（planner/trap.py）里，声阱能把松的团压成长条、不会扯断，可是每压一下团就更紧，压实以后就捏不动了。
    后来在已有的数据里找到一种能把压实的团重新弄松又不吹散的旋钮（planner/loosen.py）：团上的声压够大（波峰压在团上），
    音调（MHz）× 团的直径（µm）在 39–45 之间。这里把两样接起来真算：弄松一步 → 压 → 再弄松 → 换一种声阱压 ……

一步里做什么（设置里 sequences 的每一段 = [做什么, 几步]）：
    loosen   弄松：波峰压在团上。音调 = 表里“音调（MHz）× 团此刻的直径（µm）不小于 loosen_product”的最低的那个（偏低会吹散，
             偏高只是松得少，所以往高取）；每一个弄松的步开始前都重新量团的直径。这里的直径只算团的主体：主要的团的粒子里，
             表面相隔不到相机分不开的距离（分割程序的闭运算核，5 个像素 ≈ 8.7 µm）的连成一块，取最大的一块（body_diameter_um）。
             甩出去的小块不算，和找这组旋钮时的量法一样（那时量的是相机画面里同一个团里的粒子）。
             loosen_tone 写 start 的那些组不重新量，每一次弄松都用起点时的直径（音调不变）；写 now 的每次重新量。
             loosen_tone 写 dipole 的那些组不看直径，看团此刻自己的跷跷板频率（2026-12-14，在零点上弄松用）：只开头一对、波谷
             压在团此刻的中心，把表里 54 个音调扫一遍，读“两半反着振的那一份 ÷ 各振各的”最大处（spectrum.Start.scan、
             spectrum.dipole_peak，同 planner/follow.py）；音调 = 它 × loosen_dipole_factor，取表里最近的一个。每一个弄松的
             步开始前都重新读。
             强弱 loosen_strength。开哪几片（loosen_plates）：
                 pair     头一对的两片（团上的声压 = 12 kPa × loosen_strength）
                 pairs2   头一对和垂直那一对的四片同时到，每片的强弱减半（团上的声压不变）
                 all16    16 片同时到，每片的强弱是八分之一（团上的声压不变）
                 hold     头一对的波峰，再加垂直那一对的波谷、错开四分之一拍（团上的声压不变，同时把团往垂直那一对的零线上拢）
                 node2    在零点上弄松：头一对和垂直那一对都把波谷压在团上、错开四分之一拍（点形声阱的摆法，团的中心处声压
                          为零），每片的强弱是 loosen_strength。音调低于团的跷跷板频率时团沿两对的连线都被往外拉，
                          音调高于团的呼吸频率时整团又被拉向零点，所以团留在原地
             loosen_product 是 0（loosen_tone 写 dipole 时：loosen_dipole_factor 是 0）的那些组是对照：弄松的那几步不出声，别的完全一样
             弄松和声阱交替（loosen_alternate，2026-12-14；“声阱稳住、同时用低音调弄松”的近似，不改仿真器）：写 [弄松几秒, 声阱几秒]
             时，弄松的步切成一轮一轮的小段，每一轮先出这么久弄松的声音，再出这么久点形声阱（同下面的 point：声阱的音调、强弱、
             开哪几片），排满这一步；两个时长都要是仿真小步（0.51 毫秒）的整数倍，一轮的时长要能整除一步，一次交给仿真器的
             小段不超过 64 个（仿真器 configs/pretrain_policy.json 的 max_segments）。不写或者写 [0, 0] = 不交替（整步都是弄松的声音）
             声阱稳住、同时弄松（loosen_hold_strength，2026-12-14；仿真器“第二个音调”的运行开关）：写一个大于 0 的数时，弄松的步里
             除了弄松的声音，同时一直出点形声阱（同下面的 point：声阱的音调、开哪几片；强弱 = trap_strength × 这个数），仿真器把
             两个音调的声力相加。两个音调的声压叠在一起，所以除了各自按竖通道里声压的上限调小，两个音调在竖通道里的最大值
             之和超过上限时，两组旋钮再一起按比例调小（两个最大值不一定在同一处，这样算偏保守）。不写或者写 0 = 没有
    line     线形声阱：头一对的两片，波谷压在团上（声压为零的线垂直于头一对的连线）
    cross    线形声阱换方向：垂直那一对的两片，波谷压在团上
    point    点形声阱：两对都是波谷，错开四分之一拍（pairs.pair_commands 的 point）
    off      不出声
    声阱的音调 trap_tone_Hz、强弱 trap_strength。波峰、波谷都压在主要的团起点时的中心，不跟着团挪。
    声阱开哪几片（trap_plates，不写就是 pair）：
        pair     一对喇叭（线形）、两对垂直的喇叭（点形）
        fan3     每一对再加上两边紧挨着的两对（连线差 22.5°），三对的条纹在中心附近同号相加（pairs.pair_commands 的 fan）：
                 零线不变，横着穿过零线时声压涨得快到约 2.85 倍，每片喇叭的强弱不变。线形 6 片，点形 12 片
    强弱超过竖通道里声压的上限时，整组旋钮按比例调小（helmet.within_cap，和造样本时一样）。

起点：FOLLOW_DIR 里 starts.sizes 那几档大小、每个粒子挨着不少于 starts.touching_min 个邻居的那些；starts 里写了 cases 时只用
这几个（FOLLOW_DIR 里第几个）。

starts（再挑一批起点）：
    规则在 CYCLE_JSON 的 new_starts：一套或者几套，每一套同 configs/pair_test.json 的 starts（pairs.pick_starts），管它的 long_axis_um
    里写了的那几档；FOLLOW_DIR 里用过的、前一套挑走的那些运行不取。
    写出 OUT_DIR/PLANS.npz、PLANS.json，格式同“音调跟着团走”测试的：FOLLOW_DIR 的起点在前，新挑的在后。另有两项：
    fresh    这个起点是不是新挑的
    turn     这个起点的头一对喇叭在每一组写的那一对（group_pair）上再往后数几对。FOLLOW_DIR 的起点是 0（和以前一样），
             新挑的在每一档大小里依次是 0、1、2 ……（8 对轮着用），这样新起点同时把 8 个方向都走到

怎么算：
    走一步     execute.one_step 的“一步一定旋钮”。从一个弄松的步到下一个弄松的步之前是一段，连成一串交给仿真器（旋钮在这一段
               开始时就都定好了）；下一段开始前再量一次团的直径
    量         每张画面（一步 5 张，20.4 毫秒一张）量一次。先看相机：起点时主要的团的那些粒子，现在落在相机画面里的哪几个团里；
               装着它们最多泡的那个团是“主体”（camera_share = 主体里的泡占全部的几成，camera_pieces = 分在几个团里）。
               别的数都只量主体里的粒子：每个粒子挨着几个邻居、最大的一块、直径、厚度（loosen.state），沿头一对的连线（size_a）、
               沿垂直方向（size_b）各有多大，最长、最短的方向各有多大（long、short）、最长的方向朝哪边（long_deg），
               主体的中心离起点时团的中心多远（moved_um）。大小都是 2√5 × 位置的标准差（均匀的球这样算出来是直径）

plan 写出 OUT_DIR/PLANS.npz（起点那几项、pair_axis、from_case、save_every_steps 同“声阱的形状”测试）和 PLANS.json（组名 g0000…）：
    touching_at_start, diameter_at_start_um   起点时主要的团每个粒子挨着几个邻居、直径
    turn, fresh        见 starts（FOLLOW_DIR 里没有这两项时都是 0）
    group_pair, group_product, group_loosen_strength, group_plates, group_tone_rule, group_trap_tone_Hz, group_trap_strength, group_trap_plates,
    group_sequence, group_dipole_factor, group_loosen_part_s, group_hold_part_s, group_hold_strength
                       每一组：头一对是第几对（每个起点再加上自己的 turn）、弄松的“音调 × 直径”取多少（0 = 对照）、弄松的强弱、
                       开哪几片（PLATES 里第几种）、弄松的音调怎么取（RULES 里第几种）、声阱的音调、声阱的强弱、
                       声阱开哪几片（TRAPS 里第几种）、第几种顺序（PLANS.json 的 sequences 里第几个）、弄松的音调是跷跷板频率的
                       几倍（只有音调照 dipole 取的组不是 0；2026-12-14 以前出的题没有这一项）、弄松和点形声阱交替时一轮里
                       弄松几秒、声阱几秒（不交替的组都是 0；2026-12-14 以前出的题没有这两项）、弄松的步里同时出的点形声阱的
                       强弱是 trap_strength 的几倍（没有的组是 0）
    group_steps, step_kind   每一组一共几步；每一步做什么（组 × 步，KINDS 里第几种；没有的步是 −1）
run 写出：
    OUT_DIR/executions/case_XXX_<组>/   每一次的原始输出：step_XX/sim、outcome.npz（同 execute.py）、measured.npz（这一次量出来的数，
                                       和每一步每片喇叭的强弱、先后、声源幅值 step_strength、step_timing_rad、step_amplitude_Pa_eq；
                                       已经有它的活不再重算，中途断了可以接着算；断在半路的那一次的文件夹改名成 …_interrupted 留着）
    OUT_DIR/CYCLED.npz：
        group_...、step_kind、pair_axis、seed、step、size、from_case、touching_at_start、diameter_at_start_um、turn、fresh   同 PLANS.npz
        have                 这一次算过了没有（起点 × 组；还没算的是 False，它的各项是 NaN）
        done                 这一次算完了没有（起点 × 组；算过、被仿真器中途停下的是 False）
        step_tone_Hz, step_centre_Pa, step_stem_peak_Pa   每一步用的音调、起点时团的中心处的声压、竖通道里最大的声压（起点 × 组 × 步）
        step_diameter_um     弄松的步开始前量到的直径（别的步是 NaN）
        step_dipole_Hz       弄松的步开始前读到的团的跷跷板频率（只有音调照 dipole 取的组有，别的是 NaN）
        step_second_stem_peak_Pa   弄松的步里同时出的点形声阱在竖通道里最大的声压（没有同时出声阱的步是 NaN）
        frame_<FRAME 各项>   每张画面量到的数（起点 × 组 × 画面；第 0 张 = 起点；没算到的是 NaN）
        frame_s              每张画面是第几秒
    OUT_DIR/CYCLED.json      设置、用时
"""

import itertools
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..datagen import camera, chip, helmet, simulate
from . import execute, loosen, pairs, spectrum

KINDS = ("off", "loosen", "line", "point", "cross")
PLATES = ("pair", "pairs2", "all16", "hold", "node2")
RULES = ("now", "start", "dipole")  # 弄松的音调按团此刻的直径取、一直按起点时的直径取、按团此刻的跷跷板频率取
TRAPS = ("pair", "fan3")           # 声阱开哪几片
FAN = dict(pair=0, fan3=1)         # 声阱的每一对两边再各开几对（pairs.pair_commands 的 fan）
SETTINGS = ("pair", "product", "loosen_strength", "plates", "tone_rule", "trap_tone_Hz", "trap_strength", "trap_plates", "sequence",
            "dipole_factor", "loosen_part_s", "hold_part_s", "hold_strength")   # 一组的几项设置
REAL = ("product", "loosen_strength", "trap_tone_Hz", "trap_strength", "dipole_factor", "loosen_part_s", "hold_part_s", "hold_strength")   # 其中不是整数的几项
STEP = ("tone_Hz", "centre_Pa", "stem_peak_Pa", "diameter_um", "dipole_Hz", "second_stem_peak_Pa")   # 每一步一个数的几项
EACH = ("strength", "timing_rad", "amplitude_Pa_eq")             # 每一步每片喇叭一个数的几项（只留在每一次自己的 measured.npz 里）
FRAME = loosen.STATE + ("size_a_um", "size_b_um", "long_um", "short_um", "long_deg", "camera_share", "camera_pieces", "moved_um")


def members(data_dir, plans, case):
    """一个起点：(那条运行的文件夹, 全部粒子起点时的位置, 哪些粒子在主要的团里, 每个粒子代表几个泡, 每个粒子的半径（µm）)。"""
    folder = Path(data_dir) / "runs" / f"run_{plans['seed'][case]:06d}"
    positions_m, inside, bubbles = pairs.main_members(folder, int(plans["step"][case]), plans["main_id"][case])
    return folder, positions_m, inside, bubbles, np.load(folder / "start.npz")["radii_m"] * 1e6


def loosening_tone(tones_Hz, diameter_um, product):
    """表里“音调（MHz）× 直径（µm）不小于 product”的最低的那个音调；最高的音调也不够时取最高的。"""
    enough = np.flatnonzero(tones_Hz / 1e6 * diameter_um >= product)
    return tones_Hz[enough[0]] if len(enough) else tones_Hz[-1]


def body_diameter_um(positions_um, radii_um, inside, bubbles, link_um):
    """主要的团的主体的直径：团里的粒子表面相隔不到 link_um 的连成一块，取泡最多的一块，2√5 × 它水平位置的标准差。"""
    gap = loosen.surface_gaps(positions_um[inside], radii_um[inside])
    label = connected_components(csr_matrix(gap < link_um), directed=False)[1]
    body = label == np.bincount(label, weights=bubbles[inside]).argmax()
    weights = bubbles[inside][body] / bubbles[inside][body].sum()
    away = positions_um[inside][body, :2] - weights @ positions_um[inside][body, :2]
    return loosen.DIAMETER * np.sqrt((weights @ away**2).mean())


def frame_state(positions_um, radii_um, inside, bubbles, axis, owner, start_um):
    """一张画面里 FRAME 各项。inside：起点时主要的团的粒子；axis：头一对的连线方向（横、沿）；owner：每个粒子落在相机画面里
    哪个团的轮廓里（0 = 不在任何一个里）；start_um：起点时团的中心。相机一个团也没看见时，除了 camera_share、camera_pieces 都是 NaN。"""
    seen = np.bincount(owner[inside], weights=bubbles[inside])     # 相机画面里每个团各装着主要的团的几个泡
    seen[0] = 0
    if not seen.any():
        return (np.nan,) * (len(FRAME) - 3) + (0.0, 0, np.nan)
    body = inside & (owner == seen.argmax())                       # 主体：装着最多的那个团里的粒子
    weights = bubbles[body] / bubbles[body].sum()
    centre = weights @ positions_um[body]
    away = positions_um[body, :2] - centre[:2]
    spread = (away * weights[:, None]).T @ away                    # 水平位置的方差（2 × 2）
    across = np.array([-axis[1], axis[0]])
    values, vectors = np.linalg.eigh(spread)                       # 从小到大：最短、最长的方向
    values = values.clip(0)                                        # 主体只剩两个粒子时最短方向的方差是 0，算出来会是 −1e-17 这样的舍入误差
    size = lambda variance: loosen.DIAMETER * np.sqrt(variance)
    return (*loosen.state(positions_um, loosen.surface_gaps(positions_um, radii_um), body, bubbles),
            size(weights @ (away @ axis) ** 2), size(weights @ (away @ across) ** 2), size(values[1]), size(values[0]),
            np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])) % 180,
            seen.max() / bubbles[inside].sum(), int((seen > 0).sum()), np.linalg.norm(centre[:2] - start_um[:2]))


def starts(cycle_json, site_json, data_dir, follow_dir, out_dir):
    settings, site = json.loads(Path(cycle_json).read_text())["new_starts"], json.loads(Path(site_json).read_text())
    data_dir, follow_dir, out_dir = Path(data_dir), Path(follow_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    first, record = np.load(follow_dir / "PLANS.npz"), json.loads((follow_dir / "PLANS.json").read_text())
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    data = np.load(data_dir / "dataset_main_clump.npz")
    rows, sizes, fitting = np.zeros(0, int), np.zeros(0, int), {}
    for rules in settings:
        some, their, fit = pairs.pick_starts(data_dir, stem, rules, np.concatenate([first["seed"], data["seed"][rows]]))
        rows, sizes = np.concatenate([rows, some]), np.concatenate([sizes, their])
        fitting.update(fit)
    seeds, steps, main_ids = data["seed"][rows], data["step"][rows], data["before_id"][rows, 0]
    centres = []
    for seed, step, main_id in zip(seeds, steps, main_ids):
        positions_m, inside, bubbles = pairs.main_members(data_dir / "runs" / f"run_{seed:06d}", int(step), main_id)
        centres.append(np.average(positions_m[inside], axis=0, weights=bubbles[inside]))
    old = len(first["row"])
    turn = np.concatenate([np.arange((sizes == size).sum()) for size in np.unique(sizes)]) % len(first["pair_axis"])   # 每一档大小里依次 0、1、2 ……
    np.savez_compressed(out_dir / "PLANS.npz", row=np.concatenate([first["row"], rows]), seed=np.concatenate([first["seed"], seeds]),
                        step=np.concatenate([first["step"], steps]), size=np.concatenate([first["size"], sizes]),
                        main_id=np.concatenate([first["main_id"], main_ids]), centre_m=np.concatenate([first["centre_m"], np.array(centres)]),
                        pair_axis=first["pair_axis"], fresh=np.arange(old + len(rows)) >= old, turn=np.concatenate([np.zeros(old, int), turn]))
    kept = dict(data_dir=record["data_dir"], starts_from=str(follow_dir), starts=record["starts"], new_starts=settings, fitting_new_starts=fitting,
                cases=int(old + len(rows)), sizes=record["sizes"], pairs=record["pairs"], pair_axis_deg=record["pair_axis_deg"])
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(old, "starts kept,", len(rows), "new;", fitting, "fit the rules before the scene rule")
    print("new starts (run, step, size, turn):", [(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(seeds, steps, sizes, turn)])


def plan(cycle_json, data_dir, follow_dir, out_dir, law=None):
    settings = json.loads(Path(cycle_json).read_text())
    if law is not None:
        settings["simulation"] = settings["laws"][law]
    data_dir, follow_dir, out_dir = Path(data_dir), Path(follow_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    first, record = np.load(follow_dir / "PLANS.npz"), json.loads((follow_dir / "PLANS.json").read_text())
    touching, diameter = np.zeros(len(first["row"])), np.zeros(len(first["row"]))
    for case in range(len(touching)):
        _, positions_m, inside, bubbles, radii_um = members(data_dir, first, case)
        touching[case], _, _, diameter[case], _ = loosen.state(positions_m * 1e6, loosen.surface_gaps(positions_m * 1e6, radii_um), inside, bubbles)
    chosen = np.flatnonzero(np.isin(first["size"], [record["sizes"].index(name) for name in settings["starts"]["sizes"]])
                            & (touching >= settings["starts"]["touching_min"]))
    if "cases" in settings["starts"]:
        chosen = np.array(settings["starts"]["cases"])

    names = list(settings["sequences"])
    rows = []
    for block in settings["blocks"]:
        for pair, product, strength, plates, rule, tone, trap, trap_plates, sequence, factor, (loosen_s, hold_s), hold in itertools.product(
                block["pairs"], block["loosen_product"], block["loosen_strength"], block["loosen_plates"], block["loosen_tone"],
                block["trap_tone_Hz"], block["trap_strength"], block.get("trap_plates", ["pair"]), block["sequence"],
                block.get("loosen_dipole_factor", [0.0]), block.get("loosen_alternate", [[0.0, 0.0]]), block.get("loosen_hold_strength", [0.0])):
            # 音调照跷跷板频率取的组不看“音调 × 直径”，别的组不看“跷跷板频率的几倍”：用不着的那一项记成 0
            product, factor = (0.0, factor) if rule == "dipole" else (product, 0.0)
            on = bool(product or factor)
            # 对照（不弄松）的组和弄松的强弱、开哪几片、音调怎么取、交替不交替没有关系，都记成同一种，免得同样的计算重复几遍
            row = (pair, product, strength if on else 0.0, PLATES.index(plates) if on else 0, RULES.index(rule) if on else 0,
                   tone, trap, TRAPS.index(trap_plates), names.index(sequence), factor, loosen_s if on else 0.0, hold_s if on else 0.0,
                   hold if on else 0.0)
            if row not in rows:
                rows.append(row)
    table = np.array(rows, float)
    kinds = [[KINDS.index(kind) for kind, count in settings["sequences"][names[row[SETTINGS.index("sequence")]]] for _ in range(count)] for row in rows]
    step_kind = np.full((len(rows), max(len(one) for one in kinds)), -1)
    for g, one in enumerate(kinds):
        step_kind[g, :len(one)] = one
    groups = [f"g{g:04d}" for g in range(len(rows))]
    np.savez_compressed(out_dir / "PLANS.npz", **{name: first[name][chosen] for name in ("row", "seed", "step", "size", "main_id", "centre_m")},
                        pair_axis=first["pair_axis"], from_case=chosen, save_every_steps=settings["save_every_steps"],
                        touching_at_start=touching[chosen], diameter_at_start_um=diameter[chosen],
                        **{name: first[name][chosen] if name in first.files else np.zeros(len(chosen), kind)
                           for name, kind in (("turn", int), ("fresh", bool))},
                        **{f"group_{name}": table[:, k].astype(float if name in REAL else int) for k, name in enumerate(SETTINGS)},
                        group_steps=np.array([len(one) for one in kinds]), step_kind=step_kind)
    kept = dict(data_dir=record["data_dir"], starts_from=str(follow_dir), settings=settings, law=law, starts=record["starts"], groups=groups,
                cases=int(len(chosen)), sizes=record["sizes"], pairs=record["pairs"], pair_axis_deg=record["pair_axis_deg"], sequences=names,
                kinds=KINDS, plates=PLATES, rules=RULES, traps=TRAPS)
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(len(groups), "groups ×", kept["cases"], "starts =", len(groups) * kept["cases"], "simulations;",
          "steps in all:", int(step_kind.shape[0] and (step_kind >= 0).sum() * kept["cases"]))
    print("starts (index in the follow test, diameter µm, touching neighbours):",
          [(int(case), round(float(diameter[case]), 1), round(float(touching[case]), 2)) for case in chosen])


def one_run(job):
    """一个起点的一组：照这一组的顺序一段一段算完，每张画面量一次，写 measured.npz。返回 (第几个起点, 第几组, 用时)。"""
    site_json, data_dir, out_dir, case, g = job
    began = time.perf_counter()
    out_dir = Path(out_dir)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    site, settings = json.loads(Path(site_json).read_text()), record["settings"]
    folder, positions_m, inside, bubbles, radii_um = members(data_dir, plans, case)
    cfg = json.loads((folder / "RUN.json").read_text())["config"]
    discs = helmet.load_discs(execute.HERE / cfg["helmet"]["file"])
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    pair_list, axes = pairs.pair_axes(discs)
    tones = helmet.tones_Hz(cfg["knobs"])
    weights = bubbles[inside] / bubbles[inside].sum()
    centre_m = weights @ positions_m[inside]
    first, steps = (int(plans["group_pair"][g]) + int(plans["turn"][case])) % len(pair_list), int(plans["group_steps"][g])
    side = (first + len(pair_list) // 2) % len(pair_list)                # 垂直的那一对
    product, strength, plates = float(plans["group_product"][g]), float(plans["group_loosen_strength"][g]), PLATES[plans["group_plates"][g]]
    trap_tone, trap_strength = float(plans["group_trap_tone_Hz"][g]), float(plans["group_trap_strength"][g])
    fan = FAN[TRAPS[plans["group_trap_plates"][g]]]
    rule = RULES[plans["group_tone_rule"][g]]
    factor = float(plans["group_dipole_factor"][g]) if "group_dipole_factor" in plans.files else 0.0
    # 弄松和点形声阱交替时一轮里各出多久（不交替、2026-12-14 以前出的题：都是 0）
    part_s = [float(plans[f"group_{name}"][g]) if f"group_{name}" in plans.files else 0.0 for name in ("loosen_part_s", "hold_part_s")]
    hold_strength = float(plans["group_hold_strength"][g]) if "group_hold_strength" in plans.files else 0.0   # 弄松的步里同时出的点形声阱
    kinds = [KINDS[k] for k in plans["step_kind"][g, :steps]]
    unit, made = {}, {}                                                  # 算过的留着：每个音调的 helmet.unit_sound、每种声阱的旋钮
    link_um = camera.bubble_tracker.SegParams().close * cfg["camera"]["um_per_px"]   # 相机分不开的距离

    def paired(tone_Hz, pair, trough, level, **more):
        """这个音调下第 pair 对喇叭、波峰（trough = 0）或者波谷（1）压在起点时团的中心的旋钮（pairs.pair_commands）。"""
        if tone_Hz not in unit:
            unit[tone_Hz] = helmet.unit_sound(discs, tone_Hz, stem, cfg["helmet"], "cpu", None)
        every = pairs.pair_commands(discs, pair_list, tone_Hz, centre_m[None], stem, cfg["helmet"], level, unit[tone_Hz], **more)
        return [values[0] for values in next(one for one in every if one[:2] == (pair, trough))[2:]]

    def command(kind, diameter_um, seesaw_Hz):
        """这一步的旋钮。diameter_um、seesaw_Hz：弄松的步开始前量到的团的直径、读到的团的跷跷板频率（不照它取音调的组是 NaN）。"""
        if kind == "loosen" and (product or factor):
            tone_Hz = tones[np.abs(tones - factor * seesaw_Hz).argmin()] if rule == "dipole" else loosening_tone(tones, diameter_um, product)
            if plates == "node2":
                values = paired(tone_Hz, first, 1, strength, point=1.0)
            elif plates == "all16":
                paired(tone_Hz, first, 0, strength)                      # 只为了把这个音调的 unit 算好
                values = [each[0] for each in pairs.focus_command(discs, tone_Hz, centre_m[None], stem, cfg["helmet"],
                                                                  strength / len(pair_list), unit[tone_Hz])]
            else:
                values = paired(tone_Hz, first, 0, strength / 2 if plates == "pairs2" else strength,
                                **dict(pairs2=dict(squeeze=1.0), hold=dict(point=1.0)).get(plates, {}))
        elif kind in ("off", "loosen"):
            tone_Hz, values = trap_tone, [np.zeros(len(discs)), np.zeros(len(discs)), np.zeros(len(discs)), 0.0, 0.0]
        else:
            tone_Hz = trap_tone
            if kind not in made:
                made[kind] = paired(tone_Hz, side if kind == "cross" else first, 1, trap_strength, fan=fan,
                                    **(dict(point=settings["point"]) if kind == "point" else {}))
            values = made[kind]
        one = dict(zip(("strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa", "centre_Pa"), values), tone_Hz=tone_Hz,
                   diameter_um=diameter_um if kind == "loosen" else np.nan, dipole_Hz=seesaw_Hz if kind == "loosen" else np.nan,
                   second_stem_peak_Pa=np.nan)
        if kind == "loosen" and hold_strength and (product or factor):   # 同时出点形声阱（第二个音调）
            held = paired(trap_tone, first, 1, trap_strength * hold_strength, fan=fan, point=settings["point"])
            # 两个音调的声压叠在一起：竖通道里两个最大值之和超过上限时，两组旋钮一起按比例调小
            scale = min(1.0, cfg["helmet"]["largest_pressure_in_stem_Pa"] / (one["stem_peak_Pa"] + held[3]))
            for name in ("strength", "amplitude_Pa_eq", "stem_peak_Pa", "centre_Pa"):
                one[name] = one[name] * scale
            one.update(second_tone_Hz=trap_tone, second_timing_rad=held[1], second_amplitude_Pa_eq=held[2] * scale, second_stem_peak_Pa=held[3] * scale)
        return one

    def parts(one, kind):
        """一步的旋钮切成交给仿真器的几段。交替的弄松步：弄松 part_s[0] 秒、点形声阱 part_s[1] 秒，一轮一轮排满这一步；别的步就是一段。"""
        if kind != "loosen" or not part_s[0] or not np.any(one["amplitude_Pa_eq"]):
            return [one]
        hold = command("point", np.nan, np.nan)
        return [dict(piece, duration_s=span) for _ in range(round(cfg["knobs"]["step_s"] / sum(part_s)))
                for piece, span in ((one, part_s[0]), (hold, part_s[1]))]

    log = []
    reader = spectrum.Start(site_json, data_dir, out_dir, case, strength=strength) if rule == "dipole" and factor else None

    def choose(n, now_m):
        """第 n 步开始前：把从这一步到下一个弄松的步之前的旋钮都定好（弄松的音调按团此刻的直径、或者此刻的跷跷板频率取）。"""
        diameter_um = body_diameter_um((positions_m if rule == "start" else now_m) * 1e6, radii_um, inside, bubbles, link_um)
        seesaw_Hz = np.nan
        if reader is not None and kinds[n] == "loosen":
            scanned = {name: values[0] for name, values in reader.scan([(first, now_m)]).items()}
            seesaw_Hz = float(spectrum.dipole_peak(tones, np.abs(scanned["seesaw"] / scanned["seesaw_alone"]), np.ones((), bool))[1])
        several = [command(kinds[n], diameter_um, seesaw_Hz)]
        while n + len(several) < steps and kinds[n + len(several)] != "loosen":
            several.append(command(kinds[n + len(several)], diameter_um, seesaw_Hz))
        log.extend(several)
        return [part for one, kind in zip(several, kinds[n:]) for part in parts(one, kind)]

    name = f"case_{case:03d}_{record['groups'][g]}"
    if (out_dir / "executions" / name).exists():                         # 上一次断在半路的：改名留着，重新算
        (out_dir / "executions" / name).rename(out_dir / "executions" / f"{name}_interrupted")
    result = execute.one_step(site, folder, int(plans["step"][case]), choose, out_dir / "executions" / name, int(plans["save_every_steps"]),
                              steps, None, settings.get("simulation"))
    if reader is not None:
        reader.forces.response.close()
    frames = np.zeros((0, len(FRAME)))
    if result["done"]:
        outcome = np.load(out_dir / "executions" / name / "outcome.npz")
        frames = np.array([frame_state(now.astype(float) * 1e6, radii_um, inside, bubbles, axes[first], owner, centre_m * 1e6)
                           for now, owner in zip(outcome["positions_m"], outcome["frame_owner"])])
    np.savez_compressed(out_dir / "executions" / name / "measured.npz", done=result["done"], status=result["status"], seconds=result["seconds"],
                        frames=frames, **{f"step_{key}": np.array([one[key] for one in log], float) for key in STEP + EACH})
    return case, g, time.perf_counter() - began


def run(site_json, data_dir, out_dir, workers, only=""):
    out_dir, workers = Path(out_dir), int(workers)
    wanted = {(int(one.split(":")[0]), one.split(":")[1]) for one in only.split(",") if one}   # 只算这几次；空着 = 都算
    plans, groups = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())["groups"]
    for name in execute.SINGLE_THREAD:  # 每份活只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    measured = lambda case, g: out_dir / "executions" / f"case_{case:03d}_{groups[g]}" / "measured.npz"
    # 重的（大团）先算；已经量完的不再算
    jobs = [(site_json, str(data_dir), str(out_dir), int(case), g) for case in np.argsort(-plans["size"], kind="stable") for g in range(len(groups))
            if not measured(case, g).exists() and (not wanted or (int(case), groups[g]) in wanted)]
    began, seconds = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for case, g, took in pool.imap_unordered(one_run, jobs):
            seconds.append(took)
            if len(seconds) % 20 == 0 or len(seconds) == len(jobs):
                print(f"{len(seconds)}/{len(jobs)} done, {time.perf_counter() - began:.0f} s", flush=True)

    gather(data_dir, out_dir, workers=workers, jobs=len(jobs), seconds_wall=round(time.perf_counter() - began, 1),
           seconds_per_job=[round(v, 1) for v in seconds])


def gather(data_dir, out_dir, **timing):
    """把已经量完的那些次（executions/*/measured.npz）汇成 OUT_DIR/CYCLED.npz、CYCLED.json。timing：run 交过来的用时那几项。"""
    out_dir = Path(out_dir)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    groups, cases, steps = record["groups"], len(plans["row"]), int(plans["group_steps"].max())
    cfg = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    sim = cfg["simulation"]
    per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]   # 一步几张画面
    columns = dict(have=np.zeros((cases, len(groups)), bool), done=np.zeros((cases, len(groups)), bool),
                   **{f"step_{key}": np.full((cases, len(groups), steps), np.nan) for key in STEP},
                   **{f"frame_{key}": np.full((cases, len(groups), steps * per_step + 1), np.nan, np.float32) for key in FRAME})
    for case in range(cases):
        for g in range(len(groups)):
            path = out_dir / "executions" / f"case_{case:03d}_{groups[g]}" / "measured.npz"
            if not path.exists():   # 还没算的
                continue
            one = np.load(path)
            columns["have"][case, g] = True
            columns["done"][case, g] = one["done"]
            for key in STEP:
                if f"step_{key}" in one.files:   # 2026-12-14 以前量完的那些次没有 dipole_Hz
                    columns[f"step_{key}"][case, g, :len(one[f"step_{key}"])] = one[f"step_{key}"]
            for k, key in enumerate(FRAME):
                columns[f"frame_{key}"][case, g, :len(one["frames"])] = one["frames"][:, k]
    np.savez_compressed(out_dir / "CYCLED.npz", groups=np.array(groups), frame_s=np.arange(steps * per_step + 1) * cfg["knobs"]["step_s"] / per_step,
                        **{name: plans[name] for name in plans.files if name.startswith("group_") or name in (
                            "step_kind", "pair_axis", "seed", "step", "size", "from_case", "touching_at_start", "diameter_at_start_um", "turn", "fresh")},
                        **columns)
    kept = dict(data_dir=str(Path(data_dir).resolve()), starts=cases, groups=len(groups), simulations=cases * len(groups),
                simulations_computed=int(columns["have"].sum()), simulations_finished=int(columns["done"].sum()), **timing)
    (out_dir / "CYCLED.json").write_text(json.dumps(kept, ensure_ascii=False) + "\n")
    print({name: value for name, value in kept.items() if name != "seconds_per_job"})


if __name__ == "__main__":
    dict(starts=starts, plan=plan, run=run, gather=gather)[sys.argv[1]](*sys.argv[2:])
