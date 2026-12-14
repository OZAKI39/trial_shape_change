"""“声阱的形状”测试：靠声阱的形状让团变形。只开一对喇叭时声阱是一条线，再开垂直的那一对时声阱是一个点；在两者之间切换，
看团是不是跟着在长条和圆盘之间变。团原样（紧）和摊开（松）各试一遍。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.trap plan TRAP_JSON SITE_JSON DATA_DIR FOLLOW_DIR OUT_DIR [LAW]   出题（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.trap run SITE_JSON DATA_DIR OUT_DIR WORKERS                 算：一个起点的一组是一份活，同时算 WORKERS 份
    python -m worldmodel.planner.pairs measure DATA_DIR OUT_DIR                              量：和“保持”测试同一个程序
FOLLOW_DIR：“音调跟着团走”测试的文件夹（用它的起点）。数都在 TRAP_JSON：configs/trap_test.json，configs/trap_rpy.json（2026-12-14：
换一种阻力算法重算），configs/trap_turn.json（2026-12-14：声阱转向，看团跟不跟着转）。LAW（可以不写）：TRAP_JSON 的 laws 里一种算法的名字，这一轮另外照它改仿真设置（盖在起点那条运行自己的
仿真设置上，execute.one_step 的 simulation）；不写 = 都照起点那条运行。

为什么要做：
    前面几个测试是在团自己的跷跷板频率附近“拉”它，团常常从腰上被扯成两坨。这里换一个办法：不拉，用外加的声阱来压。
    声阱 = 声压为零的地方。波谷压在团上时，团里的泡被往声压为零的地方推（只算力的核对里 120 次全是这样）。
        线形声阱   只开一对相对的喇叭：声压为零的地方是一条线，垂直于这一对的连线。团被往这条线上压，该变成顺着线的长条
        点形声阱   再开垂直的那一对，也是波谷，并且两排条纹错开四分之一拍：声压为零的地方只剩两条线的交点。团被从四面往这个点压，
                   该变成圆盘
    压的是外加的声阱，不是泡和泡互相推，所以不该从中间断。已有的结果里，压得很紧的团在这种旋钮下几乎不动，松的团才肯动；
    宽的团也更肯动，但那些宽的团正好也是松的。所以每个团原样试一遍，再把它摊开（变宽、变松，泡数不变）试一遍。

怎么算（每个起点 × 几对喇叭 × 原样、摊开 = 一次仿真）：
    摊开       主要的团里每个粒子（一组 16 个泡）离团的中心的水平距离乘以一个倍数，高度不变，别的粒子不动（spread_out）
    旋钮       音调不变。两种声阱的旋钮各在起点定一次（pairs.pair_commands；点形声阱 = 它的 point），波谷压在主要的团起点时的
               中心，之后不挪地方、不跟着团走。原样、摊开的中心是同一个，所以两组的旋钮完全一样
    分段切换   照设置里的 phases 依次用哪种声阱、各几步。一段也可以写成 [哪种声阱, 几步, 转几对]（2026-12-14）：这一段的声阱用
               “这一组的那一对往后数第几对”的喇叭（一对差 22.5°），波谷仍压在团起点时的中心。线形声阱一段一段转过去，
               长条形的团受到一个让它转向新零线的力矩（“声阱转向”测试；仿真器的 cluster_drag = rpy_bonded_turn 管的就是这时团转多快）
    声阱开几对 设置里 commands 写了 fan 时，每一对两边再各开这么多对（pairs.pair_commands 的 fan）；不写 = 只开这一对
    走一步     execute.one_step 的“一步一定旋钮”：每一步单独交给仿真器，接着上一步结束时的粒子位置往下算
    另算一次力  每一步开始那一刻，用这一步的旋钮原样算一次力（spectrum.Start.as_is），看这一刻的声力想让团怎么变

plan 写出 OUT_DIR/PLANS.npz（起点那几项、pair_axis、save_every_steps 同“保持”测试）和 PLANS.json（组名 d<第几对>_asis、d<第几对>_spread；
写了 LAW 时另有 law 和 settings.simulation）：
    from_case          每个起点是 FOLLOW_DIR 里的第几个
    steps, step_trap   一共几步；每一步用哪种声阱（0 线形、1 点形）
    step_turn          每一步的声阱转了几对（没有转向的测试都是 0）
    group_pair, group_spread   每一组是第几对喇叭、原样（0）还是摊开（1）
    spread_factor      每个起点、每一组摊开的倍数（原样 = 1；不同大小的团倍数不同）
    width_um           起点时主要的团的宽度（当成均匀的球从上往下看的直径 = 2√5 × 水平方向位置的标准差；起点 × 组）
    gap_to_others_um, gap_to_wall_um   起点时主要的团的粒子离别的粒子、离竖通道侧壁最近有多远（表面到表面；起点 × 组）
run 写出：
    OUT_DIR/executions/case_XXX_<组>/   每一次的原始输出：step_XX/sim（仿真器每一步的输出）、outcome.npz（同 execute.py）
    OUT_DIR/EXECUTED.npz                同 execute.py（pairs.py measure 要用）
    OUT_DIR/TRAPPED.npz：
        groups, group_pair, group_spread, spread_factor, step_trap, pair_axis, seed, step, size, from_case   同 PLANS.npz
        moments, times_s           每一步开始是存下来的第几个时刻、那一刻是几秒（最后一个 = 最后一步结束）
        tone_Hz                    音调
        strength, timing_rad, amplitude_Pa_eq   两种声阱的旋钮（起点 × 组 × 哪种声阱 × 片；没有转过的那一对的）
        stem_peak_Pa, centre_Pa    两种声阱下竖通道里最大的声压、起点时团的中心处的声压（起点 × 组 × 哪种声阱；同上）
        reached                    这一步开始算了没有（起点 × 组 × 步）
        rate_along, rate_across    每一步开始那一刻，这一步的旋钮下声力想让团沿这一步用的那一对的连线方向（= 往线上压的方向）、沿垂直方向
                                   （= 顺着线的方向）的大小每秒相对变多少（1/s，负 = 变小；起点 × 组 × 步；没算到的是 NaN）
        on_cluster_Pa              那一刻主要的团各粒子处的声压按泡数平均以后的大小
    OUT_DIR/TRAPPED.json                设置、用时
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..datagen import chip, simulate
from . import execute, pairs, spectrum

TRAPS = ("line", "point")          # 线形声阱、点形声阱
ARMS = ("asis", "spread")          # 团原样、摊开
EACH = ("strength", "timing_rad", "amplitude_Pa_eq")   # 每片喇叭一个数的几项


def spread_out(positions_m, inside, weights, factor):
    """把主要的团摊开：团里每个粒子离团的中心（按泡数加权）的水平距离（横、沿）乘以 factor，高度不变；别的粒子不动。
    positions_m：全部粒子 × 3；inside：哪些粒子在主要的团里；weights：团里每个粒子代表的泡占几成（加起来是 1）。"""
    out = positions_m.copy()
    centre = weights @ positions_m[inside]
    out[inside, :2] = centre[:2] + factor * (positions_m[inside, :2] - centre[:2])
    return out


def plan(trap_json, site_json, data_dir, follow_dir, out_dir, law=None):
    settings = json.loads(Path(trap_json).read_text())
    if law is not None:
        settings["simulation"] = settings["laws"][law]
    site = json.loads(Path(site_json).read_text())
    data_dir, follow_dir, out_dir = Path(data_dir), Path(follow_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    first, record = np.load(follow_dir / "PLANS.npz"), json.loads((follow_dir / "PLANS.json").read_text())
    chosen = np.flatnonzero(np.isin(first["size"], [record["sizes"].index(name) for name in settings["starts"]["sizes"]]))
    command = settings["commands"]
    groups = [f"d{k}_{arm}" for arm in ARMS for k in command["pairs"]]
    group_spread = np.repeat(np.arange(len(ARMS)), len(command["pairs"]))
    step_trap = np.concatenate([np.full(phase[1], TRAPS.index(phase[0])) for phase in command["phases"]])
    step_turn = np.concatenate([np.full(phase[1], phase[2] if len(phase) > 2 else 0) for phase in command["phases"]])
    # 每个起点、每一组摊开的倍数：按团的大小那一档取
    factors = np.array([[settings["starts"]["spread"][record["sizes"][first["size"][case]]][arm] for arm in group_spread] for case in chosen])

    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    width, others, wall = (np.zeros(factors.shape) for _ in range(3))
    for c, case in enumerate(chosen):
        folder = data_dir / "runs" / f"run_{first['seed'][case]:06d}"
        positions_m, inside, bubbles = pairs.main_members(folder, int(first["step"][case]), first["main_id"][case])
        radii_m, weights = np.load(folder / "start.npz")["radii_m"], bubbles[inside] / bubbles[inside].sum()
        for g, factor in enumerate(factors[c]):
            moved = spread_out(positions_m, inside, weights, factor)
            away = moved[inside, :2] - weights @ moved[inside, :2]
            width[c, g] = 2e6 * np.sqrt(5 * (weights @ (away**2).sum(axis=1)) / 2)
            between = np.linalg.norm(moved[inside][:, None] - moved[~inside][None], axis=-1) - radii_m[inside][:, None] - radii_m[~inside][None]
            others[c, g] = 1e6 * between.min() if between.size else np.inf
            wall[c, g] = 1e6 * (stem["half_width_m"] - np.abs(moved[inside, 0]) - radii_m[inside]).min()

    np.savez_compressed(out_dir / "PLANS.npz", **{name: first[name][chosen] for name in ("row", "seed", "step", "size", "main_id", "centre_m")},
                        pair_axis=first["pair_axis"], from_case=chosen, steps=len(step_trap), step_trap=step_trap, step_turn=step_turn,
                        save_every_steps=settings["save_every_steps"], group_pair=np.tile(command["pairs"], len(ARMS)), group_spread=group_spread,
                        spread_factor=factors, width_um=width, gap_to_others_um=others, gap_to_wall_um=wall)
    kept = dict(data_dir=record["data_dir"], starts_from=str(follow_dir), settings=settings, law=law, starts=record["starts"], groups=groups,
                cases=int(len(chosen)), sizes=record["sizes"], pairs=record["pairs"], pair_axis_deg=record["pair_axis_deg"])
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(len(groups), "groups ×", kept["cases"], "starts =", len(groups) * kept["cases"], "simulations of", len(step_trap), "steps")
    print("width_um\n", width.round(0), "\ngap_to_others_um\n", others.round(0), "\ngap_to_wall_um\n", wall.round(0))


def one_run(job):
    """一个起点的一组：照每一段的声阱一步一步算完。
    返回 (第几个起点, 第几组, execute.one_step 交回的, 两种声阱的旋钮, 每一步开始那一刻原样算的力, 用时)。"""
    site_json, data_dir, out_dir, case, g = job
    began = time.perf_counter()
    out_dir = Path(out_dir)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    command = record["settings"]["commands"]
    one = spectrum.Start(site_json, data_dir, out_dir, case)
    pair, tone_Hz = int(plans["group_pair"][g]), command["tone_Hz"]
    step_turn = plans["step_turn"] if "step_turn" in plans.files else np.zeros(int(plans["steps"]), int)
    every = [one.commands(tone_Hz, point=point, fan=command.get("fan", 0)) for point in (0.0, command["point"])]   # 顺序同 TRAPS

    def trap_knobs(trap, turn):
        """第 trap 种声阱（顺序同 TRAPS）、用往后数第 turn 对喇叭时的旋钮，和用的是第几对。"""
        which = (pair + turn) % len(one.pair_list)
        _, _, strength, timing_rad, amplitude, peak, centre_Pa = next(c for c in every[trap] if c[:2] == (which, 1))
        return dict(tone_Hz=tone_Hz, strength=strength[0], timing_rad=timing_rad[0], amplitude_Pa_eq=amplitude[0],
                    stem_peak_Pa=peak[0], centre_Pa=centre_Pa[0]), which

    knobs = [trap_knobs(trap, 0)[0] for trap in range(len(TRAPS))]
    factor = float(plans["spread_factor"][case, g])
    start_m = None if factor == 1 else spread_out(one.positions_m, one.inside, one.weights, factor)
    log = []

    def choose(n, positions_m):
        """第 n 步开始前：取这一段的声阱的旋钮，原样算一次这一刻的力记下来。"""
        now, which = trap_knobs(int(plans["step_trap"][n]), int(step_turn[n]))
        log.append(one.as_is(which, tone_Hz, now["amplitude_Pa_eq"], now["timing_rad"], positions_m))
        return now

    result = execute.one_step(one.site, Path(data_dir) / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), choose,
                              out_dir / "executions" / f"case_{case:03d}_{record['groups'][g]}", int(plans["save_every_steps"]),
                              int(plans["steps"]), start_m, record["settings"].get("simulation"))
    return case, g, result, knobs, log, time.perf_counter() - began


def run(site_json, data_dir, out_dir, workers):
    out_dir, workers = Path(out_dir), int(workers)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    groups, cases, steps = record["groups"], len(plans["row"]), int(plans["steps"])
    cfg = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    sim, every = cfg["simulation"], int(plans["save_every_steps"])
    moments = np.arange(steps + 1) * (round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // every)
    for name in execute.SINGLE_THREAD:  # 每份活只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    # 重的（大团）先算
    jobs = [(site_json, str(data_dir), str(out_dir), int(case), g) for case in np.argsort(-plans["size"], kind="stable") for g in range(len(groups))]
    discs = 2 * len(plans["pair_axis"])
    columns = dict({name: np.full((cases, len(groups), len(TRAPS), discs), np.nan) for name in EACH},
                   **{name: np.full((cases, len(groups), len(TRAPS)), np.nan) for name in ("stem_peak_Pa", "centre_Pa")},
                   **{name: np.full((cases, len(groups), steps), np.nan) for name in ("rate_along", "rate_across", "on_cluster_Pa")},
                   reached=np.zeros((cases, len(groups), steps), bool))
    began, results, seconds = time.perf_counter(), {}, []
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for case, g, result, knobs, log, took in pool.imap_unordered(one_run, jobs):
            results[case, groups[g]] = result
            for kind, now in enumerate(knobs):
                for name in EACH + ("stem_peak_Pa", "centre_Pa"):
                    columns[name][case, g, kind] = now[name]
            for n, force in enumerate(log):
                columns["reached"][case, g, n] = True
                columns["rate_along"][case, g, n], columns["rate_across"][case, g, n] = force["rate_along"], force["rate_across"]
                columns["on_cluster_Pa"][case, g, n] = force["centre_Pa"]
            seconds.append(took)
            print(f"start {case} {groups[g]} {'done' if result['done'] else 'stopped: ' + result['status']}, {took:.0f} s; "
                  f"{len(seconds)}/{len(jobs)}, {time.perf_counter() - began:.0f} s", flush=True)
    np.savez_compressed(out_dir / "TRAPPED.npz", groups=np.array(groups), tone_Hz=record["settings"]["commands"]["tone_Hz"], moments=moments,
                        times_s=moments * every * sim["fixed_step_s"],
                        **{name: plans[name] for name in ("group_pair", "group_spread", "spread_factor", "step_trap", "pair_axis", "seed", "step",
                                                          "size", "from_case")},
                        step_turn=plans["step_turn"] if "step_turn" in plans.files else np.zeros(steps, int), **columns)
    execute.save(out_dir, groups, cases, results)
    kept = dict(data_dir=str(Path(data_dir).resolve()), starts=cases, groups=len(groups), steps=steps, simulations=len(results),
                simulations_finished=int(sum(result["done"] for result in results.values())), workers=workers, jobs=len(jobs),
                seconds_wall=round(time.perf_counter() - began, 1), seconds_per_job=[round(v, 1) for v in seconds])
    (out_dir / "TRAPPED.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(kept)


if __name__ == "__main__":
    dict(plan=plan, run=run)[sys.argv[1]](*sys.argv[2:])
