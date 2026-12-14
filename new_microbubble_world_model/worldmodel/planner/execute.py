"""规划程序第一次测试的第二步：从每个案例的起点出发，让仿真器照每一组旋钮各算一步，再按造样本的做法换成泡泡团。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.execute SITE_JSON DATA_DIR OUT_DIR WORKERS [GROUPS]
OUT_DIR：plan.py 写了 PLANS.npz 的那个文件夹。同时算 WORKERS 个。GROUPS：只算这几组旋钮（逗号隔开，比如 planner）；
不写就把 PLANS.json 里的几组都算。写出：
    OUT_DIR/EXECUTED.npz             每个案例、每一组旋钮算出来的结果（第一维都是案例）：
        <组>_done                        这一步有没有算完（没算完 = 有粒子走到了有壁那一段的外面，仿真器停下）
        <组>_after, _after_mask, _after_from   一步以后由那 4 个团变来的泡泡团（格子 × 8 个数）、哪些格子有团、各来自谁
        <组>_before, _before_mask        起点那张画面里最大的 4 个团（重画以后量的，用来核对和原来的样本是不是同一个起点）
        <组>_seconds                     仿真用时
    OUT_DIR/executions/case_XXX_<组>/  每一次的原始输出：sim/（仿真器自己的输出）、outcome.npz（这一步 6 张画面那一刻的粒子位置、
                                       一步结束那张画面里泡泡团的轮廓，画图用）
PLANS.npz 里如果有 save_every_steps（每隔几个仿真小步存一次粒子位置，比原来的 40 小），仿真器就照它多存几个时刻，
outcome.npz 里多一项 dense_positions_m（全部存下来的时刻）和 dense_times_s；算出来的东西不变，跟踪程序仍然只看原来那 6 张画面。
这时没算完的那些次也留一份 outcome.npz，里面只有停下之前存下来的那些时刻（dense_positions_m、dense_times_s）。
PLANS.npz 里如果有 steps（大于 1），同一组旋钮连着保持这么多步，整个当成一长步："之后" = 最后一步结束那张画面
（planner/pairs.py 的"保持"测试用）。
旋钮也可以一步一定（one_step 的 knobs 交一个函数；planner/follow.py 的"音调跟着团走"测试、planner/trap.py 的"声阱的形状"测试用，
它们自己分派计算，不走这里的 main）：
每一步开始前把全部粒子此刻的位置交给这个函数，照它交回的旋钮算这一步。这时每一步单独交给仿真器算一次，接着上一步结束时的
位置往下算（状态只有粒子位置，见下），每一步的原始输出在 executions/case_XXX_<组>/step_XX/sim。这个函数也可以一次交回接下来
几步的旋钮（一个列表；planner/cycle.py 的“弄松 → 压”测试用）：这几步连成一段交给仿真器，下一次从这几步之后再问它。
列表里的一项也可以比一步短：多写一项 duration_s（秒，仿真小步的整数倍），这一项就只保持这么久（一步里弄松和声阱交替时用，
2026-12-14）；列表里各项的时长加起来要是整数步。一项里还可以多写 second_tone_Hz、second_amplitude_Pa_eq、second_timing_rad：
这一项同时出第二个音调（声源幅值、先后各一片一个数），仿真器把两个音调的声力相加（datagen/simulate.py 的说明）。
outcome.npz 里另有 frame_owner：新算出来的每一张画面里，每个粒子落在相机画面里哪个泡泡团的轮廓里（编号；0 = 不在任何一个里）。

怎么"从起点出发"：仿真器里一条运行的状态只有粒子的位置（振动是查表，没有记忆），所以把原来那条运行在这一步开始时
存下的粒子位置当作新的起始状态，别的（每个粒子代表哪些泡、粘力、通道、相机）都照原来那条运行。

怎么"换成泡泡团"：跟踪程序要连续看到一个团 camera.FRAMES_TO_CONFIRM 张画面（5 张）才认它，而一步只有 6 张画面，
单独跟踪这 6 张时，轨迹不满 5 张的团会被丢掉（试跑时一个一步挪了 259 微米的团就这样丢了）。所以交给跟踪程序的画面是三段接起来的：
    原来那条运行在这一步之前的全部画面（照存下的粒子位置重画，和造样本时是同一批画面）
    + 新算出来的这一步的 6 张
    + 最后一张再停 4 张（粒子不动，只有相机噪声在变；相当于声音关掉以后相机又看了 80 毫秒）
这样起点那张画面里的团和原来的样本一样，一步结束时画面里的团也都来得及被认出来。
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
SINGLE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
KEPT = ("after", "after_mask", "after_from", "before", "before_mask")


def one_step(site, run_folder, step, knobs, out_dir, save_every_steps=None, steps=1, start_m=None, simulation=None):
    """从 run_folder 这条运行第 step 步开始时的状态出发，照 knobs（一步旋钮：tone_Hz、strength、timing_rad、amplitude_Pa_eq）算一步。

    save_every_steps：仿真器每隔几个小步存一次粒子位置；不写 = 照原来那条运行（每张画面存一次）。要能整除原来的间隔。
    steps：同一组旋钮连着保持几步（仿真器里是 steps 段一样的旋钮接起来）；大于 1 时整个当成一长步。
    knobs 也可以是一个函数 knobs(n, positions_m)：第 n 步（从 0 数）开始前拿到全部粒子此刻的位置，交回这一步的旋钮，
    或者一个列表（从第 n 步起接下来几步的旋钮，连成一段交给仿真器；下一次从这几步之后再问；一项里写了 duration_s 就只保持
    这么久，各项加起来要是整数步）。这时每问一次交给仿真器一次
    （原始输出在 out_dir/step_XX，XX = 这一段的第一步），有一段没算完就停。
    start_m：不写 = 从那条运行在这一步开始时存下的粒子位置出发；写了就从这些位置出发（全部粒子 × 3，米；planner/trap.py 把团
    摊开以后的位置）。这时交给跟踪程序的"这一步之前的画面"也照这些位置画，当作粒子之前一直停在这里。
    simulation：这一次另外改的仿真设置（盖在那条运行的 config.simulation 上；planner/drag.py 用它开“整团阻力”）。不写 = 都照原来。
    返回 dict：done（这一步有没有算完）、seconds（仿真用时）、last_m（最后算到的那一刻全部粒子的位置）；算完时另有
    samples.from_run 给的这一步的各项（before、after、after_mask、after_from……，都去掉了"步"那一维）。原始输出写在 out_dir。
    """
    from ..datagen import camera, chip, helmet, samples, simulate

    run_folder, out_dir = Path(run_folder), Path(out_dir)
    record = json.loads((run_folder / "RUN.json").read_text())
    cfg, seed, view_centre_y_m = record["config"], record["seed"], record["view_centre_y_m"]
    sim = cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    span = steps * frames_per_step                                     # 这一次从头到尾隔着几张画面
    first_frame, last_frame = step * frames_per_step, step * frames_per_step + span
    history_m = np.load(run_folder / "trajectory.npz")["positions_m"][:first_frame + 1].astype(float)
    if start_m is not None:
        history_m = np.repeat(np.asarray(start_m, float)[None], first_frame + 1, axis=0)
    start = dict(np.load(run_folder / "start.npz"))
    start["positions_m"] = history_m[-1]

    def chained(several):  # 几段旋钮一段接一段，写成仿真器要的一串；一段多长写在它自己的 duration_s 里（不写 = 一步）
        chain = dict(tone_Hz=np.array([one["tone_Hz"] for one in several], float),
                     duration_s=np.array([one.get("duration_s", cfg["knobs"]["step_s"]) for one in several]),
                     **{name: np.stack([one[name] for one in several]) for name in ("strength", "timing_rad", "amplitude_Pa_eq")})
        both = [one for one in several if "second_tone_Hz" in one]
        if both:  # 有的段同时出第二个音调（一次交给仿真器的几段里只能有一个第二音调）；没有它的段这两项是 0
            blank = np.zeros_like(both[0]["second_amplitude_Pa_eq"])
            chain.update(second_tone_Hz=float(both[0]["second_tone_Hz"]),
                         **{name: np.stack([one.get(name, blank) for one in several]) for name in ("second_amplitude_Pa_eq", "second_timing_rad")})
        return chain

    root = Path(site["simulator_root"])
    began = time.perf_counter()
    stride = sim["save_every_steps"] // (save_every_steps or sim["save_every_steps"])  # 存下来的时刻里每隔几个是一张画面
    detailed = dict(cfg, simulation={**sim, "save_every_steps": sim["save_every_steps"] // stride, **(simulation or {})})
    cavity, discs = chip.load_cavity(root, cfg["chip"]["apparatus"]), helmet.load_discs(HERE / cfg["helmet"]["file"])
    if callable(knobs):
        dense_s, dense_m, summary, n = np.zeros(1), start["positions_m"][None], dict(status="PASS"), 0
        while n < steps and summary["status"] == "PASS":
            start["positions_m"] = dense_m[-1]
            chosen = knobs(n, dense_m[-1])
            several = chosen if isinstance(chosen, list) else [chosen]
            chain = chained(several)
            times_s, moved_m, summary = simulate.run(site, detailed, cavity, discs, start, record["start"]["adhesion_force_N"],
                                                     chain, out_dir / f"step_{n:02d}", f"{out_dir.name}_step_{n:02d}")
            dense_s, dense_m = np.concatenate([dense_s, dense_s[-1] + times_s[1:]]), np.concatenate([dense_m, moved_m[1:]])
            n += round(chain["duration_s"].sum() / cfg["knobs"]["step_s"])
    else:
        dense_s, dense_m, summary = simulate.run(site, detailed, cavity, discs, start, record["start"]["adhesion_force_N"],
                                                 chained([knobs] * steps), out_dir, out_dir.name)
    positions_m = dense_m[::stride]
    out = dict(done=len(positions_m) == span + 1, seconds=time.perf_counter() - began, status=summary["status"], last_m=dense_m[-1])
    if not out["done"]:
        if stride > 1:  # 没算完：停下之前算出来的那一段也留下
            np.savez_compressed(out_dir / "outcome.npz", first_frame=first_frame, dense_positions_m=dense_m.astype(np.float32), dense_times_s=dense_s)
        return out
    shown_m = np.concatenate([history_m[:-1], positions_m, np.repeat(positions_m[-1:], camera.FRAMES_TO_CONFIRM - 1, axis=0)])
    pictures = camera.frames(shown_m, start["radii_m"], view_centre_y_m, cfg["camera"], seed)
    objects, _, contours = camera.track(pictures, cfg["camera"]["background_grey"])
    objects["frame"] = objects["frame"] - first_frame  # 让这一步开始那张画面是第 0 张，samples.from_run 就把它当成唯一的一步
    owners = np.array([camera.owners(shown_m[frame], view_centre_y_m, cfg["camera"], contours.get(frame, [])) for frame in (first_frame, last_frame)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    made = samples.from_run(objects, owners, bubbles, view_centre_y_m, cfg["camera"], 1, span, cfg["samples"]["clumps_in"],
                            cfg["samples"]["slots_out"])
    last = contours.get(last_frame, [])
    # 新算出来的每一张画面里每个粒子属于相机画面里的哪个团（第 0 张 = 这一步开始那张）
    frame_owner = np.array([camera.owners(shown_m[frame], view_centre_y_m, cfg["camera"], contours.get(frame, []))
                            for frame in range(first_frame, last_frame + 1)])
    dense = dict(dense_positions_m=dense_m.astype(np.float32), dense_times_s=dense_s) if stride > 1 else {}
    np.savez_compressed(out_dir / "outcome.npz", positions_m=positions_m.astype(np.float32), first_frame=first_frame, **dense,
                        contour_id=np.array([ident for ident, _ in last], np.int32),
                        contour_offset=np.cumsum([0] + [len(contour) for _, contour in last]),
                        contour_xy=np.concatenate([contour.reshape(-1, 2) for _, contour in last]).astype(np.int16) if last else np.zeros((0, 2), np.int16),
                        after_id=made["after_id"][0], frame_owner=frame_owner.astype(np.int32))
    out.update({name: value[0] for name, value in made.items()})
    return out


def worker(job):
    """一次计算的外壳：读这个案例这一组的旋钮，算一步。"""
    site_json, data_dir, out_dir, case, group = job
    plans = np.load(Path(out_dir) / "PLANS.npz")
    knobs = {name: plans[f"{group}_{name}"][case] for name in ("tone_Hz", "strength", "timing_rad", "amplitude_Pa_eq")}
    site = json.loads(Path(site_json).read_text())
    result = one_step(site, Path(data_dir) / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), knobs,
                      Path(out_dir) / "executions" / f"case_{case:03d}_{group}",
                      int(plans["save_every_steps"]) if "save_every_steps" in plans.files else None,
                      int(plans["steps"]) if "steps" in plans.files else 1)
    return case, group, result


def save(out_dir, groups, cases, results):
    """把每个案例、每一组的结果（results[案例, 组] = one_step 交回的）收成 OUT_DIR/EXECUTED.npz。"""
    columns = {}
    for group in groups:
        columns[f"{group}_done"] = np.array([results[case, group]["done"] for case in range(cases)])
        columns[f"{group}_seconds"] = np.array([results[case, group]["seconds"] for case in range(cases)])
        finished = next(results[case, group] for case in range(cases) if results[case, group]["done"])
        for name in KEPT:
            columns[f"{group}_{name}"] = np.stack([results[case, group][name] if results[case, group]["done"] else np.zeros_like(finished[name])
                                                   for case in range(cases)])
    np.savez_compressed(Path(out_dir) / "EXECUTED.npz", **columns)
    print({group: f"{int(columns[group + '_done'].sum())}/{cases} done" for group in groups})


def main(site_json, data_dir, out_dir, workers, groups=None):
    from ..datagen import simulate

    out_dir = Path(out_dir)
    groups = groups.split(",") if groups else json.loads((out_dir / "PLANS.json").read_text())["groups"]
    cases = len(np.load(out_dir / "PLANS.npz")["row"])
    for name in SINGLE_THREAD:  # 每次计算只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    jobs = [(site_json, str(data_dir), str(out_dir), case, group) for case in range(cases) for group in groups]
    began, results = time.perf_counter(), {}
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=16) as pool:
        for count, (case, group, result) in enumerate(pool.imap_unordered(worker, jobs), start=1):
            results[case, group] = result
            if count % 20 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} done, {time.perf_counter() - began:.0f} s", flush=True)
    save(out_dir, groups, cases, results)
    print(f"{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), *sys.argv[5:6])
