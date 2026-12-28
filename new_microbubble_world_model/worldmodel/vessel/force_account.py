"""力的账：团放进血管段以后，沿路线每一处“需要多大的力”和“候选的声阱能给多大的力”。不跑动力学，只在冻结的团上直接求力。

用法（在本工程根目录，用仿真器的环境；数都在 RIG_JSON = configs/vessel_rig.json，那里写着每一项的意思）：
    python -m worldmodel.vessel.force_account check RIG_JSON OUT_DIR
        核对：helmet 对准 W2 时，W2 处的 Q1、Q2 和第 63.4 节那个布置的数差多少。写 OUT_DIR/CHECK.json，超过容差就报错停下
    python -m worldmodel.vessel.force_account route RIG_JSON OUT_DIR
        路线上的各个点（中心线上的位置、管腔顶、团心、管顶的切向和坡度、对准点离块中心多远）。写 OUT_DIR/ROUTE.json
    python -m worldmodel.vessel.force_account slopes RIG_JSON SITE_JSON OUT_DIR
        几种声阱在团心处的声压斜率：水平的有多陡、竖直的是不是 0；原来的写法直接用在 16 片上、只开上圈、“下圈照抄上圈”各算一遍。
        写 OUT_DIR/SLOPES.json
    python -m worldmodel.vessel.force_account pits RIG_JSON SITE_JSON OUT_DIR
        按需要求解（planner/pits.py；README 第 65 节）：先核对新阵列上长条的坑、圆的坑能做到的最大陡度和理论极限（配置的 traps.check，
        差得超过容差就报错停下），再列一张表——18 个候选各自翻译成了什么坑，在芯片的 helmet 和新阵列上各做到多少。写 OUT_DIR/PITS.json
    python -m worldmodel.vessel.force_account forces RIG_JSON SITE_JSON OUT_DIR NUMBER [SETTING]
        一个起点（运行的编号 NUMBER）的团：浮力、阻力，和每个候选的声阱在路线每个点上把团挪开各个距离时的声力。
        SETTING：圆片照哪一种开法（不写 = 配置的 traps.setting；写 copied_below 就是对照的“下圈照抄上圈”）。
        写 OUT_DIR/FORCES_NUMBER.npz（约半小时一个起点，几个起点可以同时算）
    python -m worldmodel.vessel.force_account collect RIG_JSON OUT_DIR
        把各个起点的结果合成一张账：需要的力、能给的力、余量。写 OUT_DIR/FORCE_ACCOUNT.json

为什么可以只在 helmet 自己的坐标里算：helmet 整体平移、对准团心、不转，声场按均匀的水算，所以团周围的声场在路线上每一处都一样；
换一处只是血管的方向（管顶的切向）和坡度不同。团的朝向取起点里原来的朝向（相对 helmet），它相对血管朝哪边是假定的。

需要的力（每个起点、路线上每个点）：
    浮力沿管顶切向的分量     仿真器力函数交出的浮力（每个粒子 ρ g (4/3)π R³，R 是粒子的接触半径）加起来，乘坡度的正弦
    搬运时的阻力            整团沿切向受 1 牛的力时没有接触的速度（mobility）由仿真器的 hydrodynamics.interaction_force 给出：
                            粘成一块的粒子按整块算，设置同起点自己的配置；阻力 = 搬运速度 ÷ 这个速度。算两份：
                            照起点自己的通道壁修正的强弱、通道的高换成管腔直径（mobility）；不加通道壁修正（mobility_open）
    不开声场时顺坡滑的速度   浮力的切向分量 × 上面那个速度
能给的力（每个起点、每个声阱、路线上每个点）：见配置的 account_use。声阱的喇叭设置由闭环自己的程序出（closed_loop.knobs_at），
只把阱心放在团心上；圆片照哪一种开法由配置的 traps.setting 定（trap_knobs；datagen/designed.py 的 designed.setting）。按需要求解时
“通道方向”取管顶的切向在俯视图里的方向，路线上每个点各算各的：搬运的声阱零线严格垂直于它。

FORCES_NUMBER.npz：
    displacement_um                     团从阱心沿切向挪开的各个距离（正 = 往 W3 那一头）
    primary_N、secondary_N（点 × 距离 × 声阱 × 3）
                                        整团受的两部分声力（场景坐标的 x、y、z）：声场直接给每个泡的力加起来；泡与泡之间的力加起来
                                        （仿真器里它带传播时延，整团加起来不为 0）
    buoyancy_N（3）                     整团的浮力
    mobility、mobility_open（点）       见上（米每秒每牛）
    trap_candidates（声阱 × 候选）       每个声阱是哪几个候选；candidates 是候选号。一个候选一个声阱（第 64 节的那一批文件里，
                                        设置逐位相同的候选并成了一个声阱）
    strength、timing_rad、amplitude_Pa_eq（点 × 声阱 × 片）、peak_Pa（点 × 声阱）
                                        每个声阱在路线每个点上的喇叭设置；按上限调小以后“竖通道点网”（相对对准点的同一张网）里
                                        最大的声压。第 64 节的那一批文件里没有“点”这一维（各点相同）
    setting、channel_deg（点）          圆片照哪一种开法；每个点的通道方向（管顶的切向在俯视图里从 +x 起逆时针的角度）
    zero_pair、angle_deg、bubbles、particles、blocks   0° 的那一对、团的朝向、泡数、粒子数、粘成几块
FORCE_ACCOUNT.json：route（路线各点）；starts[编号]：need_buoyancy_pN、need_drag_pN、need_pN、slide_mm_s、give_hold_pN、
    give_transport_pN、hold_candidate、transport_candidate、margin_hold、margin_transport、vertical_share、hold_offset_um（各点；
    带 _direct 的 = 只算声场直接给的那一部分）；table：三个工作点和余量最小的那一处；traps：每个声阱的最大声压；
    passes：各条余量、“抵住浮力要离阱心多远”各过没过线。
"""

import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import workflows.f10ag as f10ag
from microbubble.hydrodynamics import interaction_force
from microbubble.parameters import Physics

from ..datagen import chip, designed, helmet, simulate
from ..planner import closed_loop, fork_states, pairs, pits
from . import helmet_design, scene

HERE = Path(__file__).resolve().parents[2]
VERTICAL = np.array([0.0, 0.0, 1.0])


def check(config_json, out_dir):
    """对准 W2 时 W2 处的 Q1、Q2（两处、三个音调里最小的），和第 63.4 节那个布置的数比。"""
    cfg = json.loads(Path(config_json).read_text())
    one = cfg["check"]
    design_cfg = json.loads((HERE / one["design_config"]).read_text())
    orientation = Path(cfg["scene_dir"]).name
    point = json.loads((HERE / cfg["scene_dir"] / "work_points.json").read_text())["work_points"][one["point"]]
    aim_mm = np.array(point["centreline_mm"])
    discs = [dict(disc, center_local_m=(np.array(disc["center_local_m"]) + aim_mm * 1e-3).tolist())
             for disc in helmet.load_discs(HERE / cfg["helmet"]["file"])]
    scores = helmet_design.scores(discs, aim_mm, {one["point"]: point}, design_cfg, helmet_design.baseline(design_cfg))[0]
    mine = helmet_design.worst(scores[one["point"]])
    earlier = json.loads((HERE / one["design_json"]).read_text())["orientations"][orientation][one["layout"]]["worst"][one["point"]]
    gaps = {name: mine["q1"][name] - earlier["q1"][name] for name in helmet_design.DIRECTIONS}
    gaps["q2"] = mine["q2"] - earlier["q2"]
    passed = max(abs(gap) for gap in gaps.values()) <= one["tolerance"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "CHECK.json").write_text(json.dumps(dict(
        what="helmet（configs/vessel_rig.json 的 helmet.file）对准 W2 时 W2 处的 Q1（已除以基准）、Q2，和第 63.4 节的数",
        rig=dict(q1=mine["q1"], q2=mine["q2"]), earlier=dict(layout=one["layout"], q1=earlier["q1"], q2=earlier["q2"]),
        difference=gaps, tolerance=one["tolerance"], passed=passed), indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(rig=mine["q1"] | {"q2": mine["q2"]}, difference=gaps, passed=passed), indent=1))
    if not passed:
        raise SystemExit("Q1 / Q2 differ from the earlier layout by more than the tolerance")


def route(cfg):
    """路线上的各个点（场景坐标，毫米）。返回 dict，第一维都是点：
    distance_mm（从头一个工作点起沿中心线走了多远）、work_point（这个点是哪个工作点，不是就是空）、centreline_mm、lumen_top_mm、
    cluster_mm（团心 = 对准点）、centreline_tangent、tangent（管顶的切向，朝路线的前方）、slope_deg（管顶的坡度，往前走是上坡为正）、
    aim_from_block_centre_mm、inside_travel（对准点的水平位置在不在 helmet 能到的范围里）。"""
    r, scene_dir = cfg["route"], HERE / cfg["scene_dir"]
    rows = {int(row["node"]): row for row in csv.DictReader((scene_dir / "centreline.csv").open())}
    nodes = [r["last_node"]]
    while nodes[0] != r["first_node"]:
        nodes.insert(0, int(rows[nodes[0]]["parent"]))
    line_mm = np.array([[float(rows[node][key]) for key in ("x_mm", "y_mm", "z_mm")] for node in nodes])
    along_mm = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line_mm, axis=0), axis=1))])   # 每个中心线点的里程
    on_line = lambda s: np.array([np.interp(s, along_mm, line_mm[:, k]) for k in range(3)])
    points = json.loads((scene_dir / "work_points.json").read_text())["work_points"]
    marks = [float(np.mean([along_mm[nodes.index(node)] for node in points[name]["nodes"]])) for name in r["work_points"]]
    where = np.concatenate([np.arange(first, last, r["step_mm"]) for first, last in zip(marks[:-1], marks[1:])] + [marks[-1:]])
    corners_mm = np.load(scene_dir / "wall.npz")["corners_mm"].astype(float)

    centre, top, cluster, heading = [], [], [], []
    for s in where:
        here = on_line(s)
        way = on_line(min(s + r["tangent_half_window_mm"], along_mm[-1])) - on_line(max(s - r["tangent_half_window_mm"], 0.0))
        way = way / np.linalg.norm(way)
        lift = VERTICAL - (VERTICAL @ way) * way                      # 截面里朝上的方向（同 scene.work_points）
        lift = lift / np.linalg.norm(lift)
        to_top_mm = scene.first_hit_mm(here, lift, corners_mm)
        centre.append(here)
        top.append(here + to_top_mm * lift)
        cluster.append(here + (to_top_mm - 1e-3 * r["cluster_below_lumen_top_um"]) * lift)
        heading.append(way)
    cluster = np.array(cluster)
    before, after = np.maximum(np.arange(len(where)) - 1, 0), np.minimum(np.arange(len(where)) + 1, len(where) - 1)
    tangent = cluster[after] - cluster[before]                        # 管顶的切向：前后两个团心的连线
    tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
    from_block = cluster - np.array(cfg["helmet"]["block_centre_in_scene_mm"])
    reach = cfg["helmet"]["travel_from_block_centre_mm"]
    inside = np.all([(from_block[:, k] >= reach[axis][0]) & (from_block[:, k] <= reach[axis][1]) for k, axis in enumerate("xy")], axis=0)
    names = np.array(["" if not np.isclose(s, marks).any() else r["work_points"][int(np.abs(np.array(marks) - s).argmin())] for s in where])
    return dict(distance_mm=where - marks[0], work_point=names, centreline_mm=np.array(centre), lumen_top_mm=np.array(top), cluster_mm=cluster,
                centreline_tangent=np.array(heading), tangent=tangent, slope_deg=np.degrees(np.arcsin(tangent[:, 2])),
                aim_from_block_centre_mm=from_block, inside_travel=inside)


def write_route(config_json, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    made = route(cfg)
    stored = json.loads((HERE / cfg["scene_dir"] / "work_points.json").read_text())["work_points"]
    off_um = {name: float(1e3 * np.linalg.norm(made["cluster_mm"][made["work_point"] == name][0] - np.array(stored[name]["cluster_mm"])))
              for name in cfg["route"]["work_points"]}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "ROUTE.json").write_text(json.dumps(dict(
        what="路线上的各个点（worldmodel/vessel/force_account.py 的 route；场景坐标，毫米）", scene_dir=cfg["scene_dir"], route=cfg["route"],
        length_mm=float(made["distance_mm"][-1]), points=len(made["distance_mm"]),
        cluster_spot_off_work_points_um=off_um, all_inside_travel=bool(made["inside_travel"].all()),
        **{name: values.tolist() for name, values in made.items()}), indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(length_mm=float(made["distance_mm"][-1]), points=len(made["distance_mm"]), cluster_spot_off_work_points_um=off_um,
                          slope_deg=[float(made["slope_deg"].min()), float(made["slope_deg"].max())],
                          all_inside_travel=bool(made["inside_travel"].all())), indent=1))


def frozen_cluster(cfg, number):
    """一个考试起点在起点那一刻的团：(运行的记录, 起点那一刻的状态, 起始状态的各项, 粒子相对团心的位置（米）, 每个粒子代表几个泡,
    团心在芯片上的位置（米）)。团心 = 粒子的位置按每个粒子代表的泡数加权的平均（同生成器对准一个团时的取法）。"""
    folder = HERE / cfg["account"]["starts_dir"] / "prefix" / f"run_{number:06d}"
    record = json.loads((folder / "RUN.json").read_text())
    state = json.loads((folder / "PREFIX.json").read_text())["state"]
    start = dict(np.load(folder / "start.npz"))
    positions_m = np.load(folder / "trajectory.npz")["positions_m"][-1].astype(float)
    bubbles = np.bincount(start["member_group"], minlength=len(positions_m))
    centre_m = bubbles @ positions_m / bubbles.sum()
    return record, state, start, positions_m - centre_m, bubbles, centre_m


def with_setting(cfg, record_cfg, setting):
    """起点那条运行自己的配置，换上一种圆片的开法（designed.setting；按需要求解时另带配置的 traps.solve）。"""
    more = dict(setting=setting, **(dict(solve=cfg["traps"]["solve"]) if setting == "solved" else {}))
    return dict(record_cfg, designed=dict(record_cfg["designed"], **more))


def trap_knobs(cfg, run_cfg, site, discs, stem, number, angle_deg, channel_rad):
    """这个团上各个候选的声阱（阱心在团心上）的喇叭设置，路线上每个点一份：候选由闭环自己的程序出（fork_states.offered），设置也是
    （closed_loop.knobs_at → designed.command）；圆片照 run_cfg 的 designed.setting 开。channel_rad（点）：每个点的通道方向。
    按需要求解时候选的方向跟着通道走，每个点各算各的；别的开法和通道方向无关，只算一次。

    返回 dict：candidates（候选号）、trap_candidates（声阱 × 候选，一个候选一个声阱）、strength、timing_rad、amplitude_Pa_eq
    （点 × 声阱 × 片）、peak_Pa（点 × 声阱）、zero_pair、tone_Hz、setting、channel_deg（点）。"""
    account = cfg["account"]
    loop, fork = (json.loads((HERE / account[key]).read_text()) for key in ("closed_loop_json", "fork_json"))
    axes = closed_loop.recipe_axes(discs, run_cfg)
    zero_pair = closed_loop.zero_pair_at(axes, angle_deg)
    wanted, tone_Hz = account["hold_candidates"] + account["transport_candidates"], fork["hold"]["tone_Hz"]
    unit, plan = closed_loop.unit_sounds(discs, stem, run_cfg, site), designed.draw_plan(number, run_cfg, len(discs))
    solved = run_cfg["designed"]["setting"] == "solved"
    rows = []
    for channel in channel_rad if solved else channel_rad[:1]:
        exact = dict(closed_loop.exact_of(run_cfg, angle_deg), channel_rad=float(channel)) if solved else None
        numbers, each = fork_states.offered(zero_pair, axes, fork["hold"]["aim_offset_um"], loop["transport"], None, 0, exact=exact)
        centred = [[dict(each[numbers.index(number)][0], aim_offset_um=0.0, aim_direction_rad=0.0)] for number in wanted]
        made = closed_loop.knobs_at(plan, 0, tone_Hz, centred, np.zeros(3), discs, stem, run_cfg, unit)
        _, amplitude, peak, _ = helmet.within_cap(made["strength"], made["timing_rad"], *unit(tone_Hz), run_cfg["helmet"])
        rows.append(dict(strength=made["strength"], timing_rad=made["timing_rad"], amplitude_Pa_eq=amplitude, peak_Pa=peak))
    every = lambda name: np.repeat(np.array([row[name] for row in rows]), len(channel_rad) // len(rows), axis=0)
    return dict(candidates=np.array(wanted), trap_candidates=np.eye(len(wanted), dtype=bool), zero_pair=zero_pair, tone_Hz=tone_Hz,
                setting=run_cfg["designed"]["setting"], channel_deg=np.degrees(channel_rad),
                **{name: every(name) for name in ("strength", "timing_rad", "amplitude_Pa_eq", "peak_Pa")})


def slopes(config_json, site_json, out_dir):
    """几种声阱在团心处的声压斜率，四份：chip_helmet = 芯片用的 helmet（起点的配置里的那一份）照原来的写法，当参照；
    direct = 原来的写法（pairs.pair_commands）直接用在新阵列的 16 片上；upper_ring = 只把上圈 8 片交给原来的写法、下圈不开；
    mirrored = 上圈 8 片交给原来的写法、下圈照抄。
    每种声阱记：团心处的声压、水平方向最陡的斜率、竖直方向的斜率（都除以波数 × 单片在对准点的声压，成为不带单位的数）、
    竖直 ÷ 水平、开了几片、点网里最大的声压，和喇叭的设置（画声场用）。"""
    cfg, site = json.loads(Path(config_json).read_text()), json.loads(Path(site_json).read_text())
    record_cfg = frozen_cluster(cfg, cfg["account"]["starts"][0])[0]["config"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), record_cfg["chip"]["apparatus"]))
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    tone_Hz = json.loads((HERE / cfg["account"]["fork_json"]).read_text())["hold"]["tone_Hz"]
    single, point = record_cfg["helmet"]["single_disc_pressure_at_aim_Pa"], record_cfg["designed"]["point"]
    upper, below = pairs.columns(discs)
    kinds = dict(line_one_pair=dict(fan=0), line_three_pairs=dict(fan=1), point_one_pair=dict(fan=0, point=point), point_three_pairs=dict(fan=1, point=point))

    def measured(some, amplitude, timing_rad, peak):
        seen = pits.measured(some, tone_Hz, amplitude, timing_rad, np.zeros(3), single)
        return dict(pressure_at_centre=seen["pressure"], horizontal=seen["horizontal"], vertical=seen["vertical"],
                    vertical_over_horizontal=seen["vertical"] / seen["horizontal"], discs_on=int((amplitude > 0).sum()), peak_Pa=float(peak),
                    amplitude_Pa_eq=amplitude.tolist(), timing_rad=timing_rad.tolist())

    out = dict(chip_helmet={}, direct={}, upper_ring={}, mirrored={})
    chip_discs = helmet.load_discs(HERE / record_cfg["helmet"]["file"])
    chip_unit = helmet.unit_sound(chip_discs, tone_Hz, stem, record_cfg["helmet"], site["field"], site["device"])
    whole = helmet.unit_sound(discs, tone_Hz, stem, record_cfg["helmet"], site["field"], site["device"])
    ring, ring_unit = [discs[k] for k in upper], (whole[0][upper], whole[1][upper] + whole[1][below])   # 一片的单位声音 = 它和正下方那一片的相加
    for name, switches in kinds.items():
        trough = lambda some, unit: next(one for one in pairs.pair_commands(
            some, pairs.pair_axes(some)[0], tone_Hz, np.zeros((1, 3)), stem, record_cfg["helmet"], 1.0, unit, **switches) if one[:2] == (0, 1))
        for way, some, unit in (("chip_helmet", chip_discs, chip_unit), ("direct", discs, whole)):
            _, _, _, timing_rad, amplitude, peak, _ = trough(some, unit)
            out[way][name] = measured(some, amplitude[0], timing_rad[0], peak[0])
        for way, unit, copied in (("upper_ring", (whole[0][upper], whole[1][upper]), upper), ("mirrored", ring_unit, np.concatenate([upper, below]))):
            _, _, _, timing_rad, amplitude, peak, _ = trough(ring, unit)
            both = np.zeros((2, len(discs)))
            both[:, copied] = np.tile([amplitude[0], timing_rad[0]], len(copied) // len(upper))
            out[way][name] = measured(discs, both[0], both[1], peak[0])
    axes = {name: np.degrees(np.arctan2(*pairs.pair_axes(some)[1].T[::-1])).round(3).tolist()
            for name, some in (("chip_helmet", chip_discs), ("direct", discs), ("upper_ring", ring), ("mirrored", ring))}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "SLOPES.json").write_text(json.dumps(dict(
        what="几种声阱（头一对、波谷、强弱 1）在团心处的声压斜率：chip_helmet = 芯片用的 helmet 照原来的写法（参照），"
             "direct = 原来的写法直接用在新阵列的 16 片上，upper_ring = 只把上圈 8 片交给原来的写法、下圈不开，"
             "mirrored = 上圈 8 片交给原来的写法、下圈照抄",
        tone_Hz=tone_Hz, discs=dict(chip_helmet=record_cfg["helmet"]["file"], **{way: cfg["helmet"]["file"] for way in ("direct", "upper_ring", "mirrored")}),
        pair_axes_deg=axes, traps=out), indent=1, ensure_ascii=False) + "\n")
    for way, traps in out.items():
        for name, one in traps.items():
            print(way, name, {key: round(value, 4) for key, value in one.items() if not isinstance(value, list)})


def pit_table(config_json, site_json, out_dir):
    """按需要求解的核对，和“18 个候选各自翻译成了什么坑、在两种阵列上各做到多少”的表（见本文件开头的 pits）。
    核对（配置的 traps.check）：新阵列、坑底在对准点上——长条的坑零线取 zero_line_deg（从、到、间隔）里每一个方向时能做到的最大陡度
    的范围、圆的坑能做到的最大陡度、理论极限（相对的两束平面波合成驻波、波腹的声压正好是上限时的水平斜率 = 上限 ÷ 单片的声压 ×
    cos(仰角)），各和 expected 里的数相差不超过 tolerance；超过就报错停下。核对时上限只管坑底周围那一圈（同用户试算的做法）；
    下面的表里“竖通道点网”也在求解里（同闭环实际用的）。
    轮数怎么定的（配置的 traps.rounds_scan；记在 PITS.json 的 rounds_scan）：求解迭代的轮数取 rounds 里的每一个时，上面核对的
    几个数（long_at_aim、round_at_aim），和闭环实际用的长条的坑——坑底在团的高度、沿通道离开对准点 off_aim_um 的各处，零线取
    zero_line_deg 的各个方向，点网也在求解里——能做到的最大陡度的范围（long_in_use）、坑底正下方对准平面上离坑底 ring_um 的一圈
    （8 个方向）上最大的漩涡数（swirl_max；闭环挑候选前查的就是对准平面上团心处的漩涡数，线是 candidates.swirl_max）。
    表：团取 account.starts 的头一个起点的朝向和它在芯片里的高度（团浮在通道顶，团心比对准点高几十微米），通道方向取竖通道；团心的
    水平位置放在对准点上，和沿通道离开对准点 traps.table.off_aim_um 的各处。每个候选的每一步一行：坑底相对团心在哪、圆还是长条、
    零线的角度、要的陡度；在每种阵列、每一处：这个坑上能做到的最大陡度（largest）、按“竖通道点网”查过上限以后在坑底
    量到的（pits.measured 的各项：水平陡度 horizontal、和它垂直的方向 horizontal_least、竖直陡度 vertical、坑底的声压 pressure、
    最陡的方向 steepest_deg、漩涡数 swirl）、坑底正下方对准平面（z = 0，模型的声场公式层看的那个平面）上量到的同样几项
    （in_aim_plane）、最大的强弱、点网里最大的声压、为了不超上限调小到几成（scale），和坑底的位置、各片的设置（bottom_m、
    amplitude_Pa_eq、timing_rad；画声场用）。出表时“坑底处竖直斜率最多是水平陡度的几成”每种阵列照配置的 traps.vertical_max
    求解（2026-12-28 起，README 第 66 节：芯片的 helmet 0.01，新阵列 0；第 65 节的那一份 PITS.json 两种阵列都是 0）。"""
    cfg, site = json.loads(Path(config_json).read_text()), json.loads(Path(site_json).read_text())
    traps, account = cfg["traps"], cfg["account"]
    record, state, _, _, _, cluster_m = frozen_cluster(cfg, account["starts"][0])
    run_cfg = with_setting(cfg, record["config"], "solved")
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), run_cfg["chip"]["apparatus"]))
    loop, fork = (json.loads((HERE / account[key]).read_text()) for key in ("closed_loop_json", "fork_json"))
    tone_Hz, single = fork["hold"]["tone_Hz"], run_cfg["helmet"]["single_disc_pressure_at_aim_Pa"]
    arrays = dict(chip_helmet=helmet.load_discs(HERE / run_cfg["helmet"]["file"]), new_array=helmet.load_discs(HERE / cfg["helmet"]["file"]))
    units = {name: closed_loop.unit_sounds(discs, stem, run_cfg, site) for name, discs in arrays.items()}

    # 核对：新阵列，坑底在对准点上
    check, discs, (at_aim, in_stem) = traps["check"], arrays["new_array"], units["new_array"](tone_Hz)
    angles = np.arange(*check["zero_line_deg"])
    flattest = max(np.hypot(*disc["center_local_m"][:2]) / np.linalg.norm(disc["center_local_m"]) for disc in discs)   # 各片里最小的仰角的余弦
    steepest = lambda solve_cfg, in_cap, bottom_m, zero_line_deg: pits.solve(discs, tone_Hz, dict(
        bottom_m=bottom_m, round=zero_line_deg is None, zero_line_rad=None if zero_line_deg is None else float(np.radians(zero_line_deg)), slope=np.inf),
        at_aim, in_cap, run_cfg["helmet"], solve_cfg)
    long = [steepest(traps["solve"], None, np.zeros(3), angle) for angle in angles]
    seen = [pits.measured(discs, tone_Hz, one["strength"] * single / at_aim, one["timing_rad"], np.zeros(3), single) for one in long]
    got = dict(long=[min(one["largest_slope"] for one in long), max(one["largest_slope"] for one in long)],
               round=steepest(traps["solve"], None, np.zeros(3), None)["largest_slope"],
               limit=run_cfg["helmet"]["largest_pressure_in_stem_Pa"] / single * float(flattest))
    gaps = dict(long=[got["long"][k] - check["expected"]["long"][k] for k in range(2)], round=got["round"] - check["expected"]["round"],
                limit=got["limit"] - check["expected"]["limit"])
    passed = max(abs(gap) for gap in (*gaps["long"], gaps["round"], gaps["limit"])) <= check["tolerance"]
    checked = dict(tone_Hz=tone_Hz, zero_line_deg=angles.tolist(), long_by_angle=[one["largest_slope"] for one in long],
                   vertical_by_angle=[one["vertical"] for one in seen], pressure_by_angle=[one["pressure"] for one in seen],
                   along_the_zero_line_by_angle=[one["horizontal_least"] for one in seen], got=got, expected=check["expected"],
                   difference=gaps, tolerance=check["tolerance"], passed=bool(passed))
    print(json.dumps({key: checked[key] for key in ("got", "expected", "difference", "passed")}, indent=1))
    if not passed:
        raise SystemExit("the solver's slopes differ from the expected numbers by more than the tolerance")

    exact = closed_loop.exact_of(run_cfg, state["angle_deg"])
    along = np.array([np.cos(exact["channel_rad"]), np.sin(exact["channel_rad"]), 0.0])

    # 轮数怎么定的：各个轮数下核对的几个数、闭环实际用的长条的坑的最大陡度、对准平面上离坑底一圈的漩涡数
    scan, by_rounds = traps["rounds_scan"], []
    around = [1e-6 * scan["ring_um"] * np.array([np.cos(turn), np.sin(turn), 0.0]) for turn in np.arange(8) * np.pi / 4]
    for rounds in scan["rounds"]:
        some = dict(traps["solve"], rounds=rounds)
        at_the_aim = [steepest(some, None, np.zeros(3), angle)["largest_slope"] for angle in angles]
        in_use, swirl = [], []
        for off_um in scan["off_aim_um"]:
            bottom_m = np.array([0.0, 0.0, cluster_m[2]]) + 1e-6 * off_um * along
            for angle in scan["zero_line_deg"]:
                made = steepest(some, in_stem, bottom_m, angle)
                in_use.append(made["largest_slope"])
                swirl.append(max(pits.measured(discs, tone_Hz, made["strength"] * single / at_aim, made["timing_rad"], (bottom_m + way) * [1.0, 1.0, 0.0],
                                               single)["swirl"] for way in around))
        by_rounds.append(dict(rounds=rounds, long_at_aim=[min(at_the_aim), max(at_the_aim)], round_at_aim=steepest(some, None, np.zeros(3), None)["largest_slope"],
                              long_in_use=[min(in_use), max(in_use)], swirl_max=max(swirl)))
        print("rounds", rounds, {key: np.round(value, 4).tolist() for key, value in by_rounds[-1].items() if key != "rounds"}, flush=True)

    # 表：每个候选的每一步
    rows = []
    for name, discs in arrays.items():
        solve_cfg = dict(traps["solve"], vertical_max=traps["vertical_max"][name])     # 竖直斜率放宽多少，每种阵列各用各的
        array_cfg = dict(run_cfg, designed=dict(run_cfg["designed"], solve=solve_cfg))
        axes = closed_loop.recipe_axes(discs, run_cfg)
        numbers, each = fork_states.offered(closed_loop.zero_pair_at(axes, state["angle_deg"]), axes, fork["hold"]["aim_offset_um"], loop["transport"],
                                            None, 0, exact=exact)
        plan, unit, count = designed.draw_plan(account["starts"][0], run_cfg, len(discs)), units[name], 0
        for number, steps in zip(numbers, each):
            for k, trap in enumerate(steps):
                if name == "chip_helmet":                             # 头一种阵列时建这一行；坑的描述两种阵列相同
                    rows.append(dict(candidate=number, step=k + 1, got={}))
                row = rows[count]
                count += 1
                table = copy.deepcopy(plan)
                designed.clean_hold(table, 0, 1, tone_Hz=tone_Hz, **trap)
                for off_um in traps["table"]["off_aim_um"]:
                    centre_m = np.array([0.0, 0.0, cluster_m[2]]) + 1e-6 * off_um * along
                    knobs, aim_m = designed.command(table, 0, centre_m, discs, stem, array_cfg, unit)
                    pit = designed.pit_of(table, 0, aim_m, solve_cfg)
                    most = pits.solve(discs, tone_Hz, dict(pit, slope=np.inf), *unit(tone_Hz), run_cfg["helmet"], solve_cfg)
                    there, below = (pits.measured(discs, tone_Hz, knobs["amplitude_Pa_eq"], knobs["timing_rad"], point, single)
                                    for point in (aim_m, aim_m * [1.0, 1.0, 0.0]))
                    row.update(bottom_from_cluster_um=(1e6 * (aim_m - centre_m)[:2]).tolist(), round=bool(pit["round"]),
                               zero_line_deg=None if pit["round"] else float(np.degrees(pit["zero_line_rad"]) % 180.0), wanted=pit["slope"])
                    row["got"].setdefault(name, {})[f"{off_um:g}"] = dict(
                        largest=most["largest_slope"], **there, in_aim_plane=below, strength_max=float(knobs["strength"].max()),
                        discs_on=int(knobs["on"].sum()), peak_Pa=knobs["stem_peak_Pa"], scale=knobs["scale"], bottom_m=aim_m.tolist(),
                        amplitude_Pa_eq=knobs["amplitude_Pa_eq"].tolist(), timing_rad=knobs["timing_rad"].tolist())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "PITS.json").write_text(json.dumps(dict(
        what="按需要求解（worldmodel/planner/pits.py；README 第 65 节）：check = 新阵列上能做到的最大陡度和试算的数的核对；rounds_scan = "
             "求解迭代的轮数取各个数时的陡度和漩涡数（新阵列）；table = 18 个候选各自翻译成了什么坑、在芯片的 helmet（chip_helmet）和"
             "新阵列（new_array）上各做到多少。陡度都除以波数 × 单片在对准点的声压。",
        discs=dict(chip_helmet=run_cfg["helmet"]["file"], new_array=cfg["helmet"]["file"]), solve=traps["solve"], vertical_max=traps["vertical_max"],
        check=checked,
        rounds_scan=dict(scan, swirl_line=loop["candidates"]["swirl_max"], by_rounds=by_rounds),
        cluster=dict(start=account["starts"][0], angle_deg=state["angle_deg"], long_axis_deg=float(np.degrees(exact["long_axis_rad"])),
                     channel_deg=float(np.degrees(exact["channel_rad"])), height_um=1e6 * float(cluster_m[2]), off_aim_um=traps["table"]["off_aim_um"]),
        table=rows), indent=1, ensure_ascii=False) + "\n")
    for row in rows:
        print(row["candidate"], row["step"], "round" if row["round"] else f"long {row['zero_line_deg']:.1f} deg", np.round(row["bottom_from_cluster_um"], 1),
              f"wanted {row['wanted']:.3f}")
        for name, places in row["got"].items():
            print("     ", name, " | ".join(f"{off}: {one['horizontal']:.3f} (largest {one['largest']:.3f}, vertical {one['vertical']:.1e}; z = 0: "
                                            f"{one['in_aim_plane']['horizontal']:.3f}, swirl {one['in_aim_plane']['swirl']:.3f})" for off, one in places.items()))


def forces(config_json, site_json, out_dir, number, setting=None):
    cfg, site, number = json.loads(Path(config_json).read_text()), json.loads(Path(site_json).read_text()), int(number)
    account, began = cfg["account"], time.perf_counter()
    record, state, start, relative_m, bubbles, _ = frozen_cluster(cfg, number)
    record_cfg, sim = record["config"], record["config"]["simulation"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), record_cfg["chip"]["apparatus"]))
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    tangent = route(cfg)["tangent"]
    traps = trap_knobs(cfg, with_setting(cfg, record_cfg, setting or cfg["traps"]["setting"]), site, discs, stem, number, state["angle_deg"],
                       np.arctan2(tangent[:, 1], tangent[:, 0]))
    print(f"start {number}: trap settings ({traps['setting']}) ready, {time.perf_counter() - began:.0f} s", flush=True)
    low, high, step = account["displacements_um"]
    displacement_um = np.arange(low, high + step / 2, step)

    model = simulate.force_model(site, record_cfg, discs, start, record["start"]["adhesion_force_N"], traps["tone_Hz"])
    primary_N, secondary_N = (np.zeros((len(tangent), len(displacement_um), len(traps["candidates"]), 3)) for _ in range(2))
    for p, way in enumerate(tangent):
        for d, moved_um in enumerate(displacement_um):
            for t, (amplitude, timing_rad) in enumerate(zip(traps["amplitude_Pa_eq"][p], traps["timing_rad"][p])):
                model.control(amplitude, timing_rad)
                out = model(relative_m + 1e-6 * moved_um * way)
                model.wait_for_singular_value_check()
                primary_N[p, d, t], secondary_N[p, d, t] = out["primary_force_N"].sum(axis=0), out["secondary_force_N"].sum(axis=0)
        print(f"start {number}: route point {p + 1} of {len(tangent)}, {time.perf_counter() - began:.0f} s", flush=True)

    # 阻力：整团沿切向受 1 牛的力（按各粒子自己的阻力分；粘成一块时仿真器也是这样分的）时没有接触的速度
    radii_m, physics = start["radii_m"], Physics(frequency_Hz=traps["tone_Hz"])
    bond_gap_m = f10ag.load_pretrain_policy(Path(site["simulator_root"]))["adhesion"]["range_m"]
    turning = sim["cluster_drag"] == "rpy_bonded_turn"

    def speed_per_newton(way, wall_strength):
        pull = np.outer(radii_m / radii_m.sum(), way)
        extra = interaction_force(relative_m, pull, radii_m, radii_m, None, bond_gap_m, turning, wall_strength, 1e-3 * cfg["block"]["lumen_diameter_mm"])
        return float(bubbles @ ((pull + extra) / (6 * np.pi * physics.viscosity_Pa_s * radii_m[:, None])) @ way / bubbles.sum())

    # 粘成几块（表面相隔不到粘力作用范围的粒子算粘在一起，同仿真器的判法）：只记个数，看整团是不是一整块
    near = cKDTree(relative_m).query_pairs(2 * radii_m.max() + bond_gap_m, output_type="ndarray")
    bonded = near[np.linalg.norm(relative_m[near[:, 0]] - relative_m[near[:, 1]], axis=1) - radii_m[near].sum(axis=1) < bond_gap_m]
    blocks = connected_components(coo_matrix((np.ones(len(bonded)), (bonded[:, 0], bonded[:, 1])), shape=(len(radii_m),) * 2), directed=False)[0]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        Path(out_dir) / f"FORCES_{number:06d}.npz", displacement_um=displacement_um, primary_N=primary_N, secondary_N=secondary_N,
        buoyancy_N=out["buoyancy_force_N"].sum(axis=0),
        mobility=np.array([speed_per_newton(way, record["wall_strength"]) for way in tangent]),
        mobility_open=np.array([speed_per_newton(way, 0.0) for way in tangent]), wall_strength=record["wall_strength"],
        angle_deg=state["angle_deg"], ratio_ln=state["ratio_ln"], diameter_um=state["diameter_um"], bubbles=int(bubbles.sum()), particles=len(radii_m),
        blocks=blocks, thickness_um=1e6 * float(np.ptp(relative_m[:, 2]) + 2 * np.median(radii_m)), seconds=time.perf_counter() - began, **traps)
    print(f"start {number}: done, {time.perf_counter() - began:.0f} s", flush=True)


def restoring(force_N, tangent, displacement_um):
    """整团受的力（点 × 距离 × 声阱 × 3）里沿管顶切向、指回阱心的分量（点 × 距离 × 声阱）：团在阱心前面时是往后的力，
    在后面时是往前的力。阱心那一格（距离 0）取 0。"""
    return -np.sign(displacement_um)[None, :, None] * np.einsum("pdtc,pc->pdt", force_N, tangent)


def largest(back, displacement_um):
    """每个声阱“能给的力”（点 × 声阱）：往前、往后两边各取指回阱心的力的最大值，再取两边里小的那个。"""
    return np.minimum(back[:, displacement_um > 0].max(axis=1), back[:, displacement_um < 0].max(axis=1))


def reach_um(back, displacement_um, need):
    """团离阱心多远时，指回阱心的力头一次够到 need（点 × 声阱；need 每个点一个数）：从阱心往两边各自一格一格找，
    两格之间线性内插，取两边里大的那个；这个范围里够不到 = inf。"""
    middle, sides = int(np.flatnonzero(displacement_um == 0)[0]), []
    for rows in (np.arange(middle, len(displacement_um)), np.arange(middle, -1, -1)):
        far, force = np.abs(displacement_um[rows]), back[:, rows]
        enough = force >= need[:, None, None]
        first = enough.argmax(axis=1)                                             # 头一格够到的（点 × 声阱）
        before = np.maximum(first - 1, 0)
        at = lambda index: np.take_along_axis(force, index[:, None, :], axis=1)[:, 0]
        part = np.where(first > 0, (need[:, None] - at(before)) / np.where(first > 0, at(first) - at(before), 1.0), 0.0)
        sides.append(np.where(enough.any(axis=1), far[before] + part * (far[first] - far[before]), np.inf))
    return np.maximum(*sides)


def collect(config_json, out_dir):
    cfg, out_dir = json.loads(Path(config_json).read_text()), Path(out_dir)
    account, way = cfg["account"], route(cfg)
    speed_m_s, points = 1e-3 * account["transport_speed_mm_s"], np.arange(len(way["tangent"]))
    families = ("hold", "transport")
    starts, traps = {}, {}
    for number in account["starts"]:
        data = np.load(out_dir / f"FORCES_{number:06d}.npz")
        moved_um = data["displacement_um"]
        uphill = data["buoyancy_N"] @ way["tangent"].T                                # 浮力沿切向的分量（正 = 把团往前推）
        need = np.abs(uphill) + speed_m_s / data["mobility"]
        one = dict(need_buoyancy_pN=1e12 * np.abs(uphill), need_drag_pN=1e12 * speed_m_s / data["mobility"],
                   need_drag_open_pN=1e12 * speed_m_s / data["mobility_open"], need_pN=1e12 * need, slide_mm_s=1e3 * uphill * data["mobility"])
        used = {family: data["trap_candidates"][:, np.isin(data["candidates"], account[f"{family}_candidates"])].any(axis=1) for family in families}
        named = lambda family, rows: np.array([int(next(c for c in data["candidates"][data["trap_candidates"][t]] if c in account[f"{family}_candidates"]))
                                               for t in rows])                         # 每个声阱在这一族里的头一个候选号
        # 两种读法：整份声力（声场直接给的 + 泡与泡之间的，仿真器力函数的原样）；只算声场直接给的那一部分（_direct）
        parts = {"": data["primary_N"] + data["secondary_N"], "_direct": data["primary_N"]}
        back = {tag: restoring(force_N, way["tangent"], moved_um) for tag, force_N in parts.items()}
        for tag, give in ((tag, largest(values, moved_um)) for tag, values in back.items()):
            for family in families:
                best = np.flatnonzero(used[family])[give[:, used[family]].argmax(axis=1)]
                one[f"give_{family}{tag}_pN"] = 1e12 * give[points, best]
                one[f"{family}{tag}_candidate"] = named(family, best)
                one[f"margin_{family}{tag}"] = give[points, best] / need
        # 保持用的声阱里，团离阱心最少要多远，声力才抵得住浮力沿管顶的分量（闭环里每一步声阱都重新对准团心，这就是每一步让出去的距离）
        for tag, values in back.items():
            offset = reach_um(values, moved_um, np.abs(uphill))[:, used["hold"]]
            one[f"hold_offset{tag}_um"] = offset.min(axis=1)
            one[f"hold_offset{tag}_candidate"] = named("hold", np.flatnonzero(used["hold"])[offset.argmin(axis=1)])
        # 竖直方向的声力最大有多大，是浮力的几分之几（核对“团在竖直方向靠浮力和管顶”）：整个范围、阱心两侧 25 微米以内、只算声场直接给的
        near = np.abs(moved_um) <= 25.0
        for name, values in (("vertical_share", parts[""]), ("vertical_share_near", parts[""][:, near]), ("vertical_share_direct", parts["_direct"])):
            one[name] = np.abs(values[..., 2]).max(axis=(1, 2)) / data["buoyancy_N"][2]
        starts[str(number)] = dict({name: values.tolist() for name, values in one.items()}, buoyancy_pN=1e12 * float(data["buoyancy_N"][2]),
                                   speed_per_force_mm_s_per_nN=1e-6 * float(data["mobility"].mean()),
                                   speed_per_force_open_mm_s_per_nN=1e-6 * float(data["mobility_open"].mean()),
                                   wall_strength=float(data["wall_strength"]), angle_deg=float(data["angle_deg"]), ratio_ln=float(data["ratio_ln"]),
                                   diameter_um=float(data["diameter_um"]), thickness_um=float(data["thickness_um"]), bubbles=int(data["bubbles"]),
                                   particles=int(data["particles"]), blocks=int(data["blocks"]), zero_pair=int(data["zero_pair"]),
                                   give_by_trap_pN=(1e12 * largest(back[""], moved_um)).tolist(),
                                   give_by_trap_direct_pN=(1e12 * largest(back["_direct"], moved_um)).tolist())
        strength, peak = data["strength"].reshape(-1, *data["strength"].shape[-2:]), data["peak_Pa"].reshape(-1, data["peak_Pa"].shape[-1])   # 点 × 声阱 …
        traps[str(number)] = [dict(candidates=data["candidates"][row].tolist(), discs_on=int((strength[:, t] > 0).sum(axis=1).max()),
                                   strength=float(strength[:, t].max()), peak_kPa=1e-3 * float(peak[:, t].max()))
                              for t, row in enumerate(data["trap_candidates"])]

    # 一张表：三个工作点和余量最小的那一处。每一格取 4 个起点里最差的那个；余量最小的那一处按“只算声场直接给的”那种读法找。
    every = lambda key: np.array([starts[str(number)][key] for number in account["starts"]])
    margin = {f"{family}{tag}": every(f"margin_{family}{tag}") for family in families for tag in ("", "_direct")}
    lowest = np.minimum(margin["hold_direct"], margin["transport_direct"]).min(axis=0)
    rows = [(name, int(np.flatnonzero(way["work_point"] == name)[0])) for name in cfg["route"]["work_points"]] + [("smallest margin", int(lowest.argmin()))]
    # 过线要把声压加到几倍：声场直接给的力和声压的平方成正比（强弱减半，这部分力是原来的 0.250 倍），所以是 √(过关线 ÷ 余量)
    times = lambda value: float(np.sqrt(account["margin_min"] / value))
    table = [dict(place=name, distance_mm=float(way["distance_mm"][p]), slope_deg=float(way["slope_deg"][p]),
                  need_buoyancy_pN=float(every("need_buoyancy_pN")[:, p].max()), need_drag_pN=float(every("need_drag_pN")[:, p].max()),
                  need_pN=float(every("need_pN")[:, p].max()), slide_mm_s=[float(every("slide_mm_s")[:, p].min()), float(every("slide_mm_s")[:, p].max())],
                  hold_offset_um=float(every("hold_offset_um")[:, p].max()), hold_offset_direct_um=float(every("hold_offset_direct_um")[:, p].max()),
                  **{f"give_{key}_pN": float(every(f"give_{key}_pN")[:, p].min()) for key in margin},
                  **{f"margin_{key}": float(values[:, p].min()) for key, values in margin.items()},
                  pressure_times_to_pass={family: times(margin[f"{family}_direct"][:, p].min()) for family in families})
             for name, p in rows]
    passes = {key: bool(values.min() >= account["margin_min"]) for key, values in margin.items()}
    passes.update({name: bool(every(name).max() <= account["hold_offset_max_um"]) for name in ("hold_offset_um", "hold_offset_direct_um")})
    (out_dir / "FORCE_ACCOUNT.json").write_text(json.dumps(dict(
        what="力的账（worldmodel/vessel/force_account.py；README 第 64、65 节）：路线上每一处需要的力、候选的声阱能给的力、余量。力的单位皮牛。"
             "不带 _direct 的 = 整份声力（仿真器力函数的原样）；带 _direct 的 = 只算声场直接给的那一部分。setting = 圆片照哪一种开法。",
        config=cfg, route={name: values.tolist() for name, values in way.items()}, starts=starts, traps=traps, table=table,
        smallest_margin={key: dict(value=float(values.min()), start=account["starts"][int(values.min(axis=1).argmin())],
                                   distance_mm=float(way["distance_mm"][int(values.min(axis=0).argmin())]),
                                   share_of_route_passing=float((values.min(axis=0) >= account["margin_min"]).mean())) for key, values in margin.items()},
        pressure_times_to_pass={family: times(margin[f"{family}_direct"].min()) for family in families},
        largest_hold_offset_um=float(every("hold_offset_um").max()), largest_hold_offset_direct_um=float(every("hold_offset_direct_um").max()),
        setting=str(np.load(out_dir / f"FORCES_{account['starts'][0]:06d}.npz")["setting"]),
        vertical_share={name: float(every(name).max()) for name in ("vertical_share", "vertical_share_near", "vertical_share_direct")},
        passes=passes), indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(table=table, passes=passes), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    dict(check=check, route=write_route, slopes=slopes, pits=pit_table, forces=forces, collect=collect)[sys.argv[1]](*sys.argv[2:])
