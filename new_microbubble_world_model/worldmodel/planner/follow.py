"""“音调跟着团走”的测试：每一步开始前重新读团此刻自己的跷跷板频率，把音调定在它的几成，看团能不能一直被顺着连线拉长。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.follow plan FOLLOW_JSON HOLD_DIR OUT_DIR          出题（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.follow run SITE_JSON DATA_DIR OUT_DIR WORKERS      算：一个起点的一个方向是一份活，同时算 WORKERS 份
    python -m worldmodel.planner.pairs measure DATA_DIR OUT_DIR                     量：和“保持”测试同一个程序
    python -m worldmodel.planner.follow squeeze SQUEEZE_JSON FOLLOW_DIR OUT_DIR    出“拉 + 四面压”测试的题（见下；之后同样用 run、measure）
HOLD_DIR：“保持”测试的文件夹（用它的起点）。数都在 configs/follow_test.json。

为什么要做：
    “保持”测试里同一个音调保持 10 步。团被顺着连线拉长以后，它自己的跷跷板频率会往下掉；一旦掉到保持的音调下面
    （音调落到了团此刻的跷跷板频率上面），沿连线的力就从“往外拉”变成“往里压”，团往回缩（spectrum.py deformed 算出来的）。
    所以这里让音调跟着团走：每一步都重新读一次团此刻的跷跷板频率，音调总是定在它下面同样的地方。

怎么算（每个起点 × 8 个方向 × 两种做法 = 一次仿真，steps 步）：
    读数       这一步开始那一刻的粒子位置上，只开这一对喇叭、波谷压在团此刻的中心，把表里 54 个音调扫一遍（spectrum.Start.scan），
               “两半反着振的那一份 ÷ 各振各的”最大处就是团此刻自己的跷跷板频率（spectrum.dipole_peak 的抛物线顶点）
    定音调     读数 × ratio，取表里最近的一个音调（一样近时取低的）
    旋钮       这个音调下这一对喇叭的旋钮（pairs.pair_commands）：强弱照设置，先后调成波谷压在起点时主要的团的中心。
               两种做法都不挪波谷，只有音调不同
    follow     每一步开始前都重新读、重新定音调
    fixed      对照：只用起点那一次读数定音调，之后不变。它每一步也照样读一遍（只记下来，不用），好和 follow 比
    走一步     execute.one_step 的“一步一定旋钮”：每一步单独交给仿真器，接着上一步结束时的粒子位置往下算。两种做法走的是同一段
               程序，第一步的旋钮完全一样
    另算两次力  每一刻用“刚走完的那一步的旋钮”“接下来这一步的旋钮”原样各算一次力（spectrum.Start.as_is），用来看这一刻音调落在
               团的跷跷板频率的哪一边、力想把团往哪边变

“拉 + 四面压”的测试（squeeze；数都在 configs/squeeze_test.json）：
    fixed 里中等的团常常不是被均匀拉长，而是从腰上被扯成两坨：两半反着振，互相推开。这里在拉的那一对喇叭（波谷压在团上、音调只在
    起点定一次，同 fixed）之外，再加开和它垂直的那一对，强弱是它的几成，让它的波峰压在团上（pairs.pair_commands 的 squeeze）：全团的泡
    一起胀缩、互相吸，四面一起往里压，把两半往一起拉。看加了以后团是不是不再被扯开。起点 = FOLLOW_DIR（“音调跟着团走”的测试）里
    指定大小的那些；每个起点 × 8 个方向 × 几档强弱各一次仿真，其中 0 那一档和 fixed 是同一组旋钮、走同一段程序。别的都同上面。

plan 写出 OUT_DIR/PLANS.npz（起点那几项、steps、save_every_steps、pair_axis 同“保持”测试；group_pair = 每一组是第几对喇叭，
group_follow = 0 fixed / 1 follow）和 PLANS.json（组名 d<第几对>_fixed、d<第几对>_follow）。
squeeze 写出的 PLANS.npz 另有 group_squeeze（每一组垂直那一对的强弱是拉的那一对的几成；没有这一项 = 都不加）、from_case（每个起点
是 FOLLOW_DIR 里的第几个）；group_follow 都是 0；组名 d<第几对>_s<几成 × 100>。
run 写出：
    OUT_DIR/executions/case_XXX_<组>/   每一次的原始输出：step_XX/sim（仿真器每一步的输出）、outcome.npz（同 execute.py）
    OUT_DIR/EXECUTED.npz                同 execute.py（pairs.py measure 要用）；<组>_seconds 这里连每一步前的读数也算在内
    OUT_DIR/FOLLOWED.npz（没有另外说明的各项：起点 × 组 × 第几步开始那一刻，第 steps 个 = 最后一步结束；没算到的时刻是 NaN）：
        tones_Hz, groups, group_pair, group_follow, moments, times_s, pair_axis, seed, step, size
        reached                    这一刻算到了没有
        centre_Pa, volume, volume_alone, seesaw, seesaw_alone, rate_along, rate_across, rate_radius, outward_share, smallest
                                   这一刻把音调扫一遍得到的各项（… × 音调；名字和意思同 spectrum.py 的 DEFORMED.npz）
        grid_Hz, dipole_Hz         团此刻自己的跷跷板频率：表里最强的那个音调、抛物线顶点
        tone_Hz, strength, timing_rad, amplitude_Pa_eq, stem_peak_Pa, start_centre_Pa
                                   从这一刻开始的那一步用的旋钮（强弱、先后、声源幅值：… × 片；start_centre_Pa = 起点时团的中心处的声压）。
                                   最后一刻的 = 如果再走一步会用的，没有用上
        next_rate_along, next_rate_across, next_centre_Pa, next_seesaw, next_seesaw_alone
                                   用从这一刻开始的那一步的旋钮原样算的力（名字和意思同 DEFORMED.npz 的 held_*）
        prev_...                   同上，用刚走完的那一步的旋钮（第 0 刻没有）
    OUT_DIR/FOLLOWED.json               设置、用时
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..datagen import helmet, simulate
from . import execute, spectrum

ARMS = ("fixed", "follow")
ONE = ("tone_Hz", "stem_peak_Pa", "start_centre_Pa")          # 一步的旋钮里一个数的几项
EACH = ("strength", "timing_rad", "amplitude_Pa_eq")          # 每片喇叭一个数的几项


def plan(follow_json, hold_dir, out_dir):
    settings = json.loads(Path(follow_json).read_text())
    hold_dir, out_dir = Path(hold_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    first, record = np.load(hold_dir / "PLANS.npz"), json.loads((hold_dir / "PLANS.json").read_text())
    pairs = len(first["pair_axis"])
    groups = [f"d{k}_{arm}" for arm in ARMS for k in range(pairs)]
    np.savez_compressed(out_dir / "PLANS.npz", **{name: first[name] for name in ("row", "seed", "step", "size", "main_id", "centre_m", "pair_axis")},
                        steps=settings["steps"], save_every_steps=settings["save_every_steps"],
                        group_pair=np.tile(np.arange(pairs), len(ARMS)), group_follow=np.repeat(np.arange(len(ARMS)), pairs))
    kept = dict(data_dir=record["data_dir"], starts_from=str(hold_dir), settings=settings, starts=record["starts"], groups=groups,
                cases=int(len(first["row"])), sizes=record["sizes"], pairs=record["pairs"], pair_axis_deg=record["pair_axis_deg"])
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(len(groups), "groups ×", kept["cases"], "starts =", len(groups) * kept["cases"], "simulations of", settings["steps"], "steps")


def squeeze(squeeze_json, follow_dir, out_dir):
    settings = json.loads(Path(squeeze_json).read_text())
    follow_dir, out_dir = Path(follow_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    first, record = np.load(follow_dir / "PLANS.npz"), json.loads((follow_dir / "PLANS.json").read_text())
    chosen = np.flatnonzero(np.isin(first["size"], [record["sizes"].index(name) for name in settings["starts"]["sizes"]]))
    shares, pairs = settings["commands"]["squeeze"], len(first["pair_axis"])
    groups = [f"d{k}_s{round(100 * share):02d}" for share in shares for k in range(pairs)]
    np.savez_compressed(out_dir / "PLANS.npz", **{name: first[name][chosen] for name in ("row", "seed", "step", "size", "main_id", "centre_m")},
                        pair_axis=first["pair_axis"], from_case=chosen, steps=settings["steps"], save_every_steps=settings["save_every_steps"],
                        group_pair=np.tile(np.arange(pairs), len(shares)), group_follow=np.zeros(len(groups), int),
                        group_squeeze=np.repeat(shares, pairs))
    kept = dict(data_dir=record["data_dir"], starts_from=str(follow_dir), settings=settings, starts=record["starts"], groups=groups,
                cases=int(len(chosen)), sizes=record["sizes"], pairs=record["pairs"], pair_axis_deg=record["pair_axis_deg"])
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(len(groups), "groups ×", kept["cases"], "starts =", len(groups) * kept["cases"], "simulations of", settings["steps"], "steps")


def one_pair(job):
    """一个起点、一个方向：这个方向的每一组各算一遍。返回 (第几个起点, 第几对喇叭, {组名: (execute.one_step 交回的, 每一刻的记录)}, 用时)。"""
    site_json, data_dir, out_dir, case, pair = job
    began = time.perf_counter()
    out_dir = Path(out_dir)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    ratio = record["settings"]["commands"]["ratio"]
    squeezes = plans["group_squeeze"] if "group_squeeze" in plans.files else np.zeros(len(record["groups"]))
    one = spectrum.Start(site_json, data_dir, out_dir, case)
    tones, steps = one.tones, int(plans["steps"])

    def reading(positions_m):
        """把音调扫一遍，读团此刻自己的跷跷板频率。返回 (扫出来的各项（音调）, 表里最强的那个音调, 抛物线顶点)。"""
        scanned = {name: values[0] for name, values in one.scan([(pair, positions_m)]).items()}
        return (scanned,) + spectrum.dipole_peak(tones, np.abs(scanned["seesaw"] / scanned["seesaw_alone"]), np.ones((), bool))

    def command(tone_Hz, share):
        """这个音调下这一对喇叭的旋钮：波谷压在起点时主要的团的中心；share 大于 0 时再加开垂直那一对的波峰，强弱是这一对的 share 倍。"""
        _, _, strength, timing_rad, amplitude, peak, centre_Pa = next(c for c in one.commands(tone_Hz, squeeze=share) if c[:2] == (pair, 1))
        return dict(tone_Hz=tone_Hz, strength=strength[0], timing_rad=timing_rad[0], amplitude_Pa_eq=amplitude[0], stem_peak_Pa=peak[0],
                    start_centre_Pa=centre_Pa[0])

    opening = reading(one.positions_m)   # 起点那一刻的读数各组共用，所以 fixed、follow 第一步的旋钮完全一样
    out = {}
    for g in np.flatnonzero(plans["group_pair"] == pair):
        follows, share = bool(plans["group_follow"][g]), float(squeezes[g])
        log = []                         # 每一刻的记录

        def choose(n, positions_m):
            """第 n 步开始前：读数、定这一步的旋钮、记下来。"""
            scanned, grid, fine = opening if n == 0 else reading(positions_m)
            knobs = command(tones[np.abs(tones - ratio * fine).argmin()], share) if n == 0 or follows else log[-1]["knobs"]
            as_is = lambda k: one.as_is(pair, k["tone_Hz"], k["amplitude_Pa_eq"], k["timing_rad"], positions_m)
            coming = as_is(knobs)
            if n == 0:
                before = None
            else:  # 音调没换时旋钮也没换，不用再算一次
                before = coming if knobs["tone_Hz"] == log[-1]["knobs"]["tone_Hz"] else as_is(log[-1]["knobs"])
            log.append(dict(scanned=scanned, grid_Hz=grid, dipole_Hz=fine, knobs=knobs, next=coming, prev=before))
            return knobs

        result = execute.one_step(one.site, Path(data_dir) / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), choose,
                                  out_dir / "executions" / f"case_{case:03d}_{record['groups'][g]}", int(plans["save_every_steps"]), steps)
        if result["done"]:
            choose(steps, result["last_m"])   # 最后一步结束那一刻也读一次（定出来的旋钮没有用上）
        out[record["groups"][g]] = (result, log)
    return case, pair, out, time.perf_counter() - began


def run(site_json, data_dir, out_dir, workers):
    out_dir, workers = Path(out_dir), int(workers)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    groups, cases, steps = record["groups"], len(plans["row"]), int(plans["steps"])
    cfg = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    sim, tones, every = cfg["simulation"], helmet.tones_Hz(cfg["knobs"]), int(plans["save_every_steps"])
    moments = np.arange(steps + 1) * (round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // every)
    for name in execute.SINGLE_THREAD:  # 每份活只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    # 重的（大团）先算
    jobs = [(site_json, str(data_dir), str(out_dir), int(case), k) for case in np.argsort(-plans["size"], kind="stable")
            for k in range(len(plans["pair_axis"]))]
    shape = (cases, len(groups), steps + 1)
    held = [f"{when}_{name}" for when in ("prev", "next") for name in spectrum.HELD]
    columns = dict({name: np.full(shape + (len(tones),), np.nan, complex) for name in spectrum.COMPLEX},
                   **{name: np.full(shape + (len(tones),), np.nan) for name in spectrum.REAL},
                   **{name: np.full(shape, np.nan) for name in ("grid_Hz", "dipole_Hz") + ONE},
                   **{name: np.full(shape + (2 * len(plans["pair_axis"]),), np.nan) for name in EACH},
                   **{name: np.full(shape, np.nan, complex if name.split("_", 1)[1] in spectrum.COMPLEX else float) for name in held},
                   reached=np.zeros(shape, bool))
    began, results, seconds = time.perf_counter(), {}, []
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for case, pair, out, took in pool.imap_unordered(one_pair, jobs):
            for group, (result, log) in out.items():
                results[case, group] = result
                for n, now in enumerate(log):
                    at = (case, groups.index(group), n)
                    columns["reached"][at], columns["grid_Hz"][at], columns["dipole_Hz"][at] = True, now["grid_Hz"], now["dipole_Hz"]
                    for name, values in now["scanned"].items():
                        columns[name][at] = values
                    for name in ONE + EACH:
                        columns[name][at] = now["knobs"][name]
                    for when in ("prev", "next"):
                        if now[when] is not None:
                            for name in spectrum.HELD:
                                columns[f"{when}_{name}"][at] = now[when][name]
            seconds.append(took)
            print(f"start {case} pair {pair} done, {took:.0f} s; {len(seconds)}/{len(jobs)}, {time.perf_counter() - began:.0f} s", flush=True)
    np.savez_compressed(out_dir / "FOLLOWED.npz", tones_Hz=tones, groups=np.array(groups), group_pair=plans["group_pair"],
                        group_follow=plans["group_follow"], moments=moments, times_s=moments * every * sim["fixed_step_s"],
                        pair_axis=plans["pair_axis"], seed=plans["seed"], step=plans["step"], size=plans["size"], **columns)
    execute.save(out_dir, groups, cases, results)
    states = int(columns["reached"].sum())
    kept = dict(data_dir=str(Path(data_dir).resolve()), starts=cases, groups=len(groups), steps=steps, tones=len(tones), states=states,
                simulations=len(results), simulations_finished=int(sum(result["done"] for result in results.values())),
                workers=workers, jobs=len(jobs), seconds_wall=round(time.perf_counter() - began, 1),
                seconds_per_job=[round(v, 1) for v in seconds], smallest_check_value=float(np.nanmin(columns["smallest"])))
    (out_dir / "FOLLOWED.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
    print(kept)


if __name__ == "__main__":
    dict(plan=plan, squeeze=squeeze, run=run)[sys.argv[1]](*sys.argv[2:])
