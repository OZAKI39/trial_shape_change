"""造样本的命令行入口。

用法（在本工程根目录；PYTHONPATH 里要有本工程、仿真器工程根目录、跟踪程序所在目录，见 README）：
    python -m worldmodel.datagen.generate table   SITE_JSON                      建振动大表（只需一次）
    python -m worldmodel.datagen.generate run     SITE_JSON OUT_DIR SEED [STEPS [CHANGES_JSON]]
                                                                                 跑一条运行（STEPS：只跑前几步，试跑用）
    python -m worldmodel.datagen.generate batch   SITE_JSON OUT_DIR FIRST LAST WORKERS [CHANGES_JSON]
                                                                                 成批跑 SEED = FIRST … LAST − 1，同时跑 WORKERS 条
    python -m worldmodel.datagen.generate collect OUT_DIR                        把跑完的运行汇总成一个数据文件
    python -m worldmodel.datagen.generate retake  OUT_DIR WORKERS                从跑完的运行重新取"主要的团 + 近邻"样本
                                                                                 （不重跑仿真；写 OUT_DIR/dataset_main_clump.npz）

SITE_JSON：这台机器上的路径和算力设置（configs/site_laptop.json、configs/site_server.json）。
CHANGES_JSON：可以不给。给了就是一个只写"要改的数"的文件，形如 {"start": {"bubbles_per_group": 16}}，盖在
configs/generator.json 上（做对比时用）；每条运行实际用的整份配置都记在它的 RUN.json 里。
一条运行写在 OUT_DIR/runs/run_<SEED 六位>/：
    RUN.json         这条运行的全部说明：画面位置、起始状态、是否跑完、用时
    start.npz        起始状态（粒子和它们代表的泡）
    knobs.npz        每一步的旋钮；配置里有 designed（设计的动作）时另有这条运行的动作表（datagen/designed.py 的 draw_plan）
    trajectory.npz   每 20.4 毫秒一次的粒子位置
    objects.npz      跟踪程序找到的泡泡团（每帧每个一行）、事件、轮廓
    samples.npz      按步取好的样本
    sim/             仿真器自己的输出（SUMMARY.json、trajectory.h5）；只有配置里没有 designed、整条运行一次算完时才有
    parts/step_XX/sim/   配置里有 designed 的运行一步一步交给仿真器（见下），每一步的输出各放一个文件夹，XX = 第几步；
                         这一步里有粒子离场、要接着算时，后面每一次的输出在 parts/step_XX_cYY/sim/（YY = 这一步里的第几次，从 1 数）
已经有 RUN.json 的运行，成批跑时跳过（中断后可以接着跑）。

配置里有 designed 时（2026-12-14 起；datagen/designed.py），一条运行里随机步和设计步交叉出现（设计步占 0 成的运行全是随机步，
也走这条路）。设计步的声阱要对着团此刻的位置，所以不能把全部旋钮抽好、一次交给仿真器：每一步之前停下，看此刻的画面和粒子位置，
出这一步的旋钮，再接着算（in_parts）。仿真器里一条运行的状态只有粒子的位置，所以接着算就是把上一次结束时的位置当作新的起始状态。
每一次交给仿真器用了多久记在 RUN.json 的 simulation.parts（call_s）里。

粒子走到有壁那一段的尽头时离场（2026-12-14 起，“小批试算之后的改动清单”改动 1；配置的 simulation.open_ends）：有壁那一段的两头
是开口，粒子到了那里是离开了这一段，不是出了错。仿真器不再让整条运行停下，而是正常结束这一次计算，交回是哪几个粒子到了尽头；
in_parts 把它们从起始状态里拿掉，从它们到尽头之前最后算完的那个小步接着算（先算到下一张画面的时刻，再把这一步剩下的算完；
没有重算的小步）。整条运行存下来的粒子位置保持原来的粒子编号，离了场的粒子之后的位置是空值（NaN）；相机画面和取样本的程序
跳过它们。全部粒子都离了场、或者画面里连着几步一个团都没有（配置的 run_end.empty_view_steps）时，这条运行提前结束
（RUN.json 的 ended：all_steps 走完了、no_cluster_in_view、all_particles_left；stopped = 仿真器出了别的错）。
每条运行的通道壁修正的强弱（配置的 wall；RUN.json 的 wall_strength）在这里抽，写进这条运行的仿真设置。

粒子互相压进对方时，这一步用减半的小步重算（2026-12-14 起，“大批生成前的改动清单”改动 3b；配置的 simulation.overlap_halvings）：
仿真器算完一个小步发现有粒子互相压进了对方时会停下（PRETRAIN_OVERLAP；低音调的步里粒子一个小步走得远，才会碰到）。以前整条
运行就此停下；现在 in_parts 回到这一步开始时的状态（粒子位置、哪些粒子在场、画面），把小步减半重算这一步，存位置的间隔不变；
还是停下就再减半，最多减半 overlap_halvings 次（2 次：0.255、0.1275 毫秒），仍然停下才像以前一样结束这条运行。只有这一步用
短的小步，下一步回到配置里的小步。每一步减半了几次记在动作表的 substep_halvings 和 RUN.json 的 simulation.substep_halvings 里；
被丢掉重算的那几次计算也记在 simulation.parts 里（redone = true），用时照算。

collect、retake 把动作表里每一步的标记（designed.TAGS，和 designed_share）、每一步的总音量（loudness；helmet.py）、这条运行的
wall_strength 按步写进样本文件；标记和总音量只存不喂给模型，wall_strength 是模型的一个输入。
"""

import copy
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
SINGLE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def load(site_json, changes_json=None):
    """读这台机器的设置和造样本的配置。changes_json：只写了要改的数的文件（{节名: {数名: 值}}），盖在配置上。"""
    site = json.loads(Path(site_json).read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    if changes_json:
        for section, values in json.loads(Path(changes_json).read_text()).items():
            cfg[section].update(values)
    return site, cfg


def build_table(site_json):
    from . import helmet, vibration

    site, cfg = load(site_json)
    os.chdir(site["simulator_root"])  # 仿真器缓存的 APECSS 库路径是相对它的根目录记的
    meta = vibration.build(Path(site["simulator_root"]), cfg, helmet.tones_Hz(cfg["knobs"]), site["table_dir"],
                           site["apecss_dir"], site["apecss_threads"])
    print("table built:", len(meta["radii_m"]), "radii,", len(meta["tones_Hz"]), "tones,", meta["levels"], "levels,",
          meta["seconds_total"], "s")


def one_run(site_json, out_dir, seed, steps=None, changes_json=None):
    """一条运行的全过程：画面位置 → 起始状态 → 旋钮 → 仿真 → 相机画面 → 跟踪 → 样本。返回 RUN.json 的内容。"""
    import workflows.f10ag as f10ag

    from . import chip, designed, helmet, starts

    begin = time.perf_counter()
    site, cfg = load(site_json, changes_json)
    if steps is not None:
        cfg["knobs"]["steps_per_run"] = steps
    root = Path(site["simulator_root"])
    folder = Path(out_dir) / "runs" / f"run_{seed:06d}"
    folder.mkdir(parents=True)
    policy = f10ag.load_pretrain_policy(root)
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    stem = chip.walled_stem(cavity)
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])

    reach = cfg["camera"]["view_centre_range_m"]
    view_centre_y_m = float(np.random.default_rng([seed, 4]).uniform(-reach, reach))
    start, start_record = starts.make_start(seed, policy, cfg, stem, view_centre_y_m, root, site["table_dir"])
    knobs = helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"])
    plan = designed.draw_plan(seed, cfg, len(discs)) if "designed" in cfg else None
    if "wall" in cfg:  # 这条运行的通道壁修正的强弱
        cfg["simulation"]["wall_strength"] = float(np.random.default_rng([seed, 7]).uniform(*cfg["wall"]["strength_range"]))
    return finish_run(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, start_record, knobs, begin, plan)


def in_parts(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, adhesion_force_N, knobs, plan):
    """有动作表的运行的仿真：每一步之前停下；是设计步（或捞回来的那一步）就按团此刻的位置出这一步的旋钮，再交给仿真器算这一步。
    knobs、plan 里设计步的那几行在这里填上（没算到的设计步，knobs 里留着随机抽的那一份，没有用过）。
    有粒子到了尽头时（仿真器的 status 是 PARTICLES_AT_END）把它们拿掉，从停下的那个小步接着算这一步剩下的（见本文件开头）。
    有粒子互相压进对方时（PRETRAIN_OVERLAP），回到这一步开始时的状态，小步减半重算这一步（见本文件开头）。
    返回 (times_s, positions_m, summary, pictures)，都只含算完的整步；positions_m 是全部粒子的（离了场的是空值）。
    summary 的各项是各次合起来的（用时、小步数相加，每个小步各部分的用时按小步数平均），另有 ended（这条运行怎么结束的）、
    particles_left（一共有几个粒子离了场）、substep_halvings（算过的每一步小步减半了几次）、parts：每一次是第几步、交进去几个
    粒子、算完几个小步、有几个粒子到了尽头、用时 call_s（秒，含建力的计算对象）、小步减半了几次（halvings）、这一次的结果是不是
    被丢掉重算了（redone）。"""
    from . import camera, chip, designed, helmet, simulate

    sim, steps = cfg["simulation"], len(knobs["tone_Hz"])
    coarse_per_knob, coarse_every = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]), sim["save_every_steps"]
    frames_per_step = coarse_per_knob // coarse_every
    stem = chip.walled_stem(cavity)
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    plan["target_particles"] = np.zeros((steps, len(bubbles)), bool)
    shots = camera.Pictures(start["radii_m"], view_centre_y_m, cfg["camera"], seed)
    now_m = np.array(start["positions_m"], float)                 # 全部粒子此刻的位置；离了场的是空值
    here = np.ones(len(bubbles), bool)                            # 还在场的粒子
    positions_m = [now_m.copy()]                                  # 每张画面那一刻的位置
    pictures = [shots.add(now_m[None])[0]]
    sounds = {}                                                   # 算过的留着：每个音调的 helmet.unit_sound

    def unit(tone_Hz):
        if tone_Hz not in sounds:
            sounds[tone_Hz] = helmet.unit_sound(discs, tone_Hz, stem, cfg["helmet"], site["field"], site["device"])
        return sounds[tone_Hz]

    target, parts, n, empty, ended = np.zeros(len(bubbles), bool), [], 0, 0, None
    while n < steps and ended is None:
        if plan["step_class"][n] != designed.RANDOM:
            if plan["hold_step"][n] == 0:                         # 一段的开头：沿用上一段的团（它还有粒子在画面里时），或者重新挑一个
                kept = bool(plan["keep_target"][n]) and bool((target & camera.pixels(now_m, view_centre_y_m, cfg["camera"])[2]).any())
                if not kept:
                    target = designed.pick_target(pictures[-1], now_m, view_centre_y_m, cfg, plan["target_pick"][n])
            target = target & here
            if target.any():
                centre_m = np.average(now_m[target], axis=0, weights=bubbles[target])
                one, plan["aim_m"][n] = designed.command(plan, n, centre_m, discs, stem, cfg, unit)
                for name, value in one.items():
                    knobs[name][n] = value
                knobs["loudness"][n] = 1.0                        # 总音量只乘在随机步上；设计步、捞回来的一步记 1
                plan["target_centre_m"][n], plan["target_particles"][n], plan["target_kept"][n] = centre_m, target, kept
            else:
                designed.unaimed(plan, n)
        # 这一步开始时的状态：有粒子互相压进对方时回到这里，用减半的小步重算这一步
        at_start = (now_m.copy(), here.copy(), copy.deepcopy(shots), len(positions_m), len(parts))
        halvings, again = 0, True
        while again:
            again, finer = False, 2 ** halvings
            step_s, steps_per_knob, every = sim["fixed_step_s"] / finer, coarse_per_knob * finer, coarse_every * finer
            done, calls = 0, 0                                    # 这一步已经算完几个小步、交给仿真器几次
            while done < steps_per_knob and here.any() and ended is None and not again:
                # 不在存画面的时刻上（刚有粒子离了场）：先只算到下一张画面；否则把这一步剩下的算完
                span = every - done % every if done % every else steps_per_knob - done
                name = f"step_{n:02d}" + (f"_h{halvings}" if halvings else "") + (f"_c{calls:02d}" if calls else "")
                began = time.perf_counter()
                part_s, part_m, summary = simulate.run(
                    site, cfg, cavity, discs, simulate.remaining(start, here, now_m[here]), adhesion_force_N,
                    dict({key: values[n:n + 1] for key, values in knobs.items()}, duration_s=np.array([span * step_s])),
                    folder / "parts" / name, f"{folder.name}_{name}", step_s)
                at_end = summary.pop("particles_at_end", [])
                parts.append(dict(summary, step=n, particles=int(here.sum()), particles_at_end=len(at_end), call_s=time.perf_counter() - began,
                                  halvings=halvings, redone=False))
                stamps = done + np.rint(part_s / step_s).astype(int)               # 存下来的各个状态是这一步的第几个小步
                for stamp, state in zip(stamps[1:], part_m[1:]):
                    now_m[here] = state
                    if stamp % every == 0:                        # 落在画面时刻上的才是画面；另一种是粒子到尽头之前最后算完的那个小步
                        positions_m.append(now_m.copy())
                        pictures.append(shots.add(now_m[None])[0])
                done, calls = int(stamps[-1]), calls + 1
                if summary["status"] == "PARTICLES_AT_END":
                    now_m[np.flatnonzero(here)[at_end]] = np.nan
                    here[np.flatnonzero(here)[at_end]] = False
                elif "PRETRAIN_OVERLAP" in str(summary["reason"]) and halvings < sim.get("overlap_halvings", 0):
                    again, halvings = True, halvings + 1          # 粒子互相压进了对方：回到这一步开始时的状态，小步减半重算
                    now_m, here, shots = at_start[0].copy(), at_start[1].copy(), copy.deepcopy(at_start[2])
                    del positions_m[at_start[3]:], pictures[at_start[3]:]
                    for part in parts[at_start[4]:]:
                        part["redone"] = True
                elif summary["status"] != "PASS":
                    ended = "stopped"
        plan["substep_halvings"][n] = halvings
        if ended is None and not here.any():                      # 全部粒子都离了场：这一步剩下的画面是空的，这条运行到此为止
            for _ in range(frames_per_step - done // every):
                positions_m.append(now_m.copy())
                pictures.append(shots.add(now_m[None])[0])
            ended = "all_particles_left"
        n += 1
        if "run_end" in cfg and ended is None:                    # 画面里连着几步一个团都没有：提前结束
            empty = 0 if len(camera.largest_blobs(pictures[-1], cfg["camera"]["background_grey"], 1)[1]) else empty + 1
            if empty == cfg["run_end"]["empty_view_steps"]:
                ended = "no_cluster_in_view"
    ended = ended or "all_steps"
    whole = (len(positions_m) - 1) // frames_per_step * frames_per_step + 1        # 只留算完的整步
    total = sum(part["accepted_steps"] for part in parts)
    counted = [part for part in parts if not part["redone"]]                        # 没有被丢掉重算的那些次
    kinds = dict(all_steps="PASS", no_cluster_in_view="ENDED_NO_CLUSTER_IN_VIEW", all_particles_left="ENDED_ALL_PARTICLES_LEFT")
    summary = dict(
        parts[-1], status=kinds.get(ended, parts[-1]["status"]), reason=parts[-1]["reason"] if ended == "stopped" else None, ended=ended,
        particles_left=int((~here).sum()), substep_halvings=plan["substep_halvings"][:n].tolist(),
        completed_s=sum(part["completed_s"] for part in counted), requested_s=float(knobs["duration_s"].sum()),
        accepted_steps=total, wall_s=sum(part["wall_s"] for part in parts),
        step_ms={key: sum(part["step_ms"].get(key, 0.0) * part["accepted_steps"] for part in parts) / max(total, 1)
                 for key in sorted({key for part in parts for key in part["step_ms"]})},
        min_collective_singular_value=min(part["min_collective_singular_value"] for part in parts),
        steps_failing_gates={gate: sum(part["steps_failing_gates"].get(gate, 0) for part in parts)
                             for gate in sorted({gate for part in parts for gate in part["steps_failing_gates"]})},
        parts=[{key: part[key] for key in ("step", "particles", "accepted_steps", "particles_at_end", "status", "wall_s", "call_s", "halvings",
                                           "redone")} for part in parts])
    del summary["step"], summary["particles"], summary["particles_at_end"], summary["call_s"], summary["halvings"], summary["redone"]
    times_s = np.arange(whole) * coarse_every * sim["fixed_step_s"]
    return times_s, np.array(positions_m[:whole]), summary, np.array(pictures[:whole])


def finish_run(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, start_record, knobs, begin, plan=None):
    """一条运行从“起始状态和旋钮都有了”往后的全过程：存起始状态和旋钮 → 仿真 → 相机画面 → 跟踪 → 样本 → RUN.json。
    one_run 用它；起始状态不是按造样本的规则抽的运行也用它（planner/size.py 的单个大团），写出来的文件夹和造样本的一样。
    folder：这条运行的文件夹（已经建好）；begin：这条运行开始的时刻（time.perf_counter()）。
    plan：这条运行的动作表（designed.draw_plan）；不写 = 全部照 knobs 一次算完。返回 RUN.json 的内容。"""
    from . import camera, designed, samples, simulate

    np.savez_compressed(folder / "start.npz", **start)
    prepared = time.perf_counter()

    # 只用跑完的整步：每步 frames_per_step 张画面，第 0 张是起始状态
    sim = cfg["simulation"]
    steps_per_knob = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"])
    frames_per_step = steps_per_knob // sim["save_every_steps"]
    if plan is None:
        times_s, positions_m, summary = simulate.run(site, cfg, cavity, discs, start, start_record["adhesion_force_N"], knobs,
                                                     folder, folder.name)
        simulate_s = time.perf_counter() - prepared
        done = summary["accepted_steps"] // steps_per_knob
        times_s, positions_m = times_s[:done * frames_per_step + 1], positions_m[:done * frames_per_step + 1]
        pictures = camera.frames(positions_m, start["radii_m"], view_centre_y_m, cfg["camera"], seed)
        np.savez_compressed(folder / "knobs.npz", **knobs)
    else:
        times_s, positions_m, summary, pictures = in_parts(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start,
                                                           start_record["adhesion_force_N"], knobs, plan)
        simulate_s = sum(part["call_s"] for part in summary["parts"])
        done = (len(times_s) - 1) // frames_per_step
        np.savez_compressed(folder / "knobs.npz", **knobs, **plan)
    np.savez_compressed(folder / "trajectory.npz", times_s=times_s, positions_m=positions_m.astype(np.float32),
                        radii_m=start["radii_m"])
    objects, events, contours = camera.track(pictures, cfg["camera"]["background_grey"])
    points = [(frame, ident, contour.reshape(-1, 2)) for frame in sorted(contours) for ident, contour in contours[frame]]
    np.savez_compressed(
        folder / "objects.npz", **objects,
        events=json.dumps([dict(frame=int(e["frame"]), type=e["type"], ids=[int(i) for i in e["ids"]], result=int(e["result"]))
                           for e in events]),
        contour_frame=np.array([p[0] for p in points], np.int32), contour_id=np.array([p[1] for p in points], np.int32),
        contour_offset=np.cumsum([0] + [len(p[2]) for p in points]),
        contour_xy=np.concatenate([p[2] for p in points]).astype(np.int16) if points else np.zeros((0, 2), np.int16),
    )
    # 每一步开始那张画面里，每个粒子属于哪个泡泡团；每个粒子代表几个泡
    owners = np.array([camera.owners(positions_m[k * frames_per_step], view_centre_y_m, cfg["camera"],
                                     contours.get(k * frames_per_step, [])) for k in range(done + 1)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    made = samples.from_run(objects, owners, bubbles, view_centre_y_m, cfg["camera"], done, frames_per_step,
                            cfg["samples"]["clumps_in"], cfg["samples"]["slots_out"])
    if plan is not None:  # 设计步对准的是交给模型的第几个团、一步以后还看不看得见
        aimed = [samples.aimed_at(owners[k], owners[k + 1], made["before_id"][k], plan["target_particles"][k], bubbles) for k in range(done)]
        made.update(target_slot=np.array([slot for slot, _ in aimed], np.int32), target_seen=np.array([seen for _, seen in aimed], np.float32))
    # 每个团的泡在这一步里有几成从尽头离了场、几成还在场但到了画面外面；这一步一共多少个泡离场
    here, in_view = at_step_ends(positions_m, frames_per_step, done, view_centre_y_m, cfg["camera"])
    went = [samples.gone(owners[k], made["before_id"][k], bubbles, here[k + 1], in_view[k + 1]) for k in range(done)]
    made.update(left_fraction=np.array([left for left, _ in went]).reshape(done, -1), outside_fraction=np.array([out for _, out in went]).reshape(done, -1),
                left_bubbles=np.array([bubbles[here[k] & ~here[k + 1]].sum() for k in range(done)], np.int32))
    np.savez_compressed(folder / "samples.npz", **made)
    finished = time.perf_counter()

    record = dict(
        seed=seed, view_centre_y_m=view_centre_y_m, wall_strength=sim.get("wall_strength", 0.0), start=start_record,
        steps_requested=cfg["knobs"]["steps_per_run"],
        steps_done=int(done), frames=len(times_s), simulation=summary,
        events={kind: sum(e["type"] == kind for e in events) for kind in ("merge", "split", "appear", "lost", "enter", "exit")},
        seconds=dict(prepare=prepared - begin, simulate=simulate_s, camera_and_samples=finished - prepared - simulate_s),
        site=site, config=cfg,
    )
    if plan is not None:
        record["designed"] = dict(designed_share=plan["designed_share"], base_pair=plan["base_pair"],
                                  steps_by_class=np.bincount(plan["step_class"][:done], minlength=3).tolist())
    (folder / "RUN.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return record


def at_step_ends(positions_m, frames_per_step, steps, view_centre_y_m, camera_cfg):
    """每一步开始（也就是上一步结束）那张画面那一刻，每个粒子还在不在场、在不在画面里：两个（步数 + 1）× 粒子的 bool 数组。"""
    from . import camera

    at = positions_m[:steps * frames_per_step + 1:frames_per_step]
    return np.isfinite(at[:, :, 0]), np.array([camera.pixels(x, view_centre_y_m, camera_cfg)[2] for x in at])


def worker(job):
    """成批跑时一条运行的外壳：程序本身出错时把出错信息写进这条运行的文件夹（ERROR.txt），其余运行照常进行。"""
    site_json, out_dir, seed, changes_json = job
    begin = time.perf_counter()
    try:
        record = one_run(site_json, out_dir, seed, changes_json=changes_json)
    except Exception:
        (Path(out_dir) / "runs" / f"run_{seed:06d}" / "ERROR.txt").write_text(traceback.format_exc())
        return seed, 0, "ERROR", 0, time.perf_counter() - begin
    return seed, record["steps_done"], record["simulation"]["status"], record["start"]["particles"], sum(record["seconds"].values())


def batch(site_json, out_dir, first, last, workers, changes_json=None):
    out_dir = Path(out_dir)
    todo = [seed for seed in range(first, last) if not (out_dir / "runs" / f"run_{seed:06d}" / "RUN.json").is_file()]
    for seed in todo:  # 上次中断留下的半截运行（没有 RUN.json）清掉重跑
        shutil.rmtree(out_dir / "runs" / f"run_{seed:06d}", ignore_errors=True)
    print(len(todo), "runs to do,", workers, "at a time", flush=True)
    # 每条运行只用一个线程，线程数要在子进程启动、载入 numpy 之前定好
    for name in SINGLE_THREAD:
        os.environ[name] = "1"
    site, _ = load(site_json)
    from . import simulate

    simulate.libraries(site)  # 先在这里编译好，子进程都用缓存
    begin = time.perf_counter()
    samples_done = 0
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for count, (seed, done, status, particles, seconds) in enumerate(
                pool.imap_unordered(worker, [(site_json, str(out_dir), seed, changes_json) for seed in todo]), start=1):
            samples_done += done
            print(f"{count}/{len(todo)} run {seed}: {status}, {done} steps, {particles} particles, {seconds:.0f} s; "
                  f"{samples_done} samples in {time.perf_counter() - begin:.0f} s", flush=True)


def collect(out_dir):
    """把所有跑完的运行汇总成 OUT_DIR/dataset.npz（一行一条样本）和 OUT_DIR/DATASET.json（统计）。"""
    from . import designed

    out_dir = Path(out_dir)
    columns, runs = {}, []
    for folder in sorted((out_dir / "runs").glob("run_*")):
        if not (folder / "RUN.json").is_file():
            continue
        record = json.loads((folder / "RUN.json").read_text())
        steps = record["steps_done"]
        runs.append(dict(seed=record["seed"], steps_done=steps, status=record["simulation"]["status"],
                         reason=record["simulation"]["reason"], particles=record["start"]["particles"],
                         bubbles=record["start"]["bubbles"], large_clumps=record["start"]["large_clumps"],
                         small_clumps=record["start"]["small_clumps"], view_centre_y_m=record["view_centre_y_m"],
                         seconds=sum(record["seconds"].values()), step_ms=record["simulation"]["step_ms"],
                         events=record["events"], **record.get("designed", {}),
                         **{key: record["simulation"][key] for key in ("ended", "particles_left", "substep_halvings", "parts") if key in record["simulation"]},
                         **({"wall_strength": record["wall_strength"]} if "wall_strength" in record else {})))
        if steps == 0:
            continue
        made, knobs = np.load(folder / "samples.npz"), np.load(folder / "knobs.npz")
        row = {name: made[name] for name in made.files}
        row.update(seed=np.full(steps, record["seed"]), step=np.arange(steps),
                   view_centre_y_um=np.full(steps, record["view_centre_y_m"] * 1e6),
                   wall_strength=np.full(steps, record.get("wall_strength", 0.0)))   # 更早造的运行没有壁的修正，就是强弱 0
        for name in ("tone_Hz", "duration_s", "strength", "timing_rad", "stem_peak_Pa"):
            row[name] = knobs[name][:steps]
            row["last_" + name] = np.concatenate([np.zeros_like(knobs[name][:1]), knobs[name][:steps - 1]])
        row["loudness"] = knobs["loudness"][:steps]                                  # 每一步的总音量（只存不喂）
        if "designed" in record:  # 有设计步的运行：每一步的标记（只存不喂）
            row.update({name: knobs[name][:steps] for name in designed.TAGS}, designed_share=np.full(steps, knobs["designed_share"]))
        for name, values in row.items():
            columns.setdefault(name, []).append(values)
    dataset = {name: np.concatenate(values) for name, values in columns.items()}
    np.savez_compressed(out_dir / "dataset.npz", **dataset)
    statuses = [run["status"] for run in runs]
    summary = dict(runs=len(runs), runs_complete=statuses.count("PASS"), samples=int(len(dataset["seed"])),
                   samples_with_split=int(dataset["split"].sum()), samples_with_merge=int(dataset["merge"].sum()),
                   samples_with_merge_with_other=int(dataset["merge_with_other"].sum()),
                   samples_with_a_lost_clump=int(dataset["lost"].any(axis=1).sum()),
                   run_seconds_total=float(sum(run["seconds"] for run in runs)), per_run=runs)
    if any("ended" in run for run in runs):  # 粒子到尽头时离场的一批：每条运行是怎么结束的、一共有多少条样本里有泡离场
        summary["runs_by_end"] = {kind: sum(run.get("ended") == kind for run in runs)
                                  for kind in ("all_steps", "no_cluster_in_view", "all_particles_left", "stopped")}
        summary["samples_with_bubbles_leaving"] = int((dataset["left_bubbles"] > 0).sum())
    if "step_class" in dataset:  # 有设计步的一批：随机步、各种设计步、捞回来的步各有多少条样本，各自有多少条里有团找不到了
        action = np.where(dataset["step_class"] == designed.DESIGNED, 1 + dataset["trap_kind"],
                          np.where(dataset["step_class"] == designed.RESCUE, 1 + len(designed.KINDS), 0))
        aimed = dataset["target_slot"] >= 0
        summary["samples_by_action"] = {
            name: dict(samples=int((action == k).sum()), with_a_lost_clump=int(dataset["lost"][action == k].any(axis=1).sum()),
                       aimed_at_one_of_the_clumps=int(aimed[action == k].sum()),
                       target_still_seen=int((dataset["target_seen"][action == k] > 0.5).sum()))
            for k, name in enumerate(("random", *designed.KINDS, "rescue"))}
        summary["runs_by_designed_share"] = {
            f"{share:g}": dict(runs=sum(run["designed_share"] == share for run in runs),
                               runs_complete=sum(run["designed_share"] == share and run["status"] == "PASS" for run in runs),
                               steps_done=sum(run["steps_done"] for run in runs if run["designed_share"] == share))
            for share in sorted({run["designed_share"] for run in runs})}
    summary["per_run"] = summary.pop("per_run")  # 每条运行的清单仍放在最后
    (out_dir / "DATASET.json").write_text(json.dumps(summary, indent=1) + "\n")
    print({key: value for key, value in summary.items() if key != "per_run"})


def retake_run(job):
    """一条跑完的运行重新取"主要的团 + 近邻"样本。返回 {列名: 数组}（一行一条样本）；这条运行一步都没跑完时返回 None。

    每个粒子属于哪个团，照造样本时的做法从存下来的粒子位置和轮廓重新定（存的位置是单精度的，压在轮廓边上的粒子可能和当时差一个像素）。
    """
    from . import camera, designed, samples

    folder, how = job
    record = json.loads((folder / "RUN.json").read_text())
    steps = record["steps_done"]
    if steps == 0:
        return None
    cfg = record["config"]
    sim = cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    objects, start = dict(np.load(folder / "objects.npz")), np.load(folder / "start.npz")
    positions_m = np.load(folder / "trajectory.npz")["positions_m"].astype(float)
    owners = np.array([camera.owners(positions_m[k * frames_per_step], record["view_centre_y_m"], cfg["camera"],
                                     camera.stored_outlines(objects, k * frames_per_step)) for k in range(steps + 1)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    row = samples.around_main(objects, owners, bubbles, record["view_centre_y_m"], cfg["camera"], steps, frames_per_step,
                              how["mains"], how["neighbours"], how["slots_out"])
    step, knobs = row["step"], np.load(folder / "knobs.npz")
    row.update(seed=np.full(len(step), record["seed"]), view_centre_y_um=np.full(len(step), record["view_centre_y_m"] * 1e6),
               wall_strength=np.full(len(step), record.get("wall_strength", 0.0)))
    here, in_view = at_step_ends(positions_m, frames_per_step, steps, record["view_centre_y_m"], cfg["camera"])
    went = [samples.gone(owners[k], ids, bubbles, here[k + 1], in_view[k + 1]) for k, ids in zip(step, row["before_id"])]
    row.update(left_fraction=np.array([left for left, _ in went]).reshape(len(step), -1), outside_fraction=np.array([out for _, out in went]).reshape(len(step), -1),
               left_bubbles=np.array([bubbles[here[k] & ~here[k + 1]].sum() for k in step], np.int32))
    for name in ("tone_Hz", "duration_s", "strength", "timing_rad", "stem_peak_Pa"):
        row[name] = knobs[name][step]
        row["last_" + name] = np.where((step > 0).reshape(-1, *[1] * (knobs[name].ndim - 1)), knobs[name][np.maximum(step - 1, 0)], 0)
    row["loudness"] = knobs["loudness"][step]                                        # 每一步的总音量（只存不喂）
    if "designed" in record:  # 有设计步的运行：每一步的标记（只存不喂）；对准的团是这条样本交给模型的第几个（主要的团是第 0 个）
        row.update({name: knobs[name][step] for name in designed.TAGS}, designed_share=np.full(len(step), knobs["designed_share"]))
        aimed = [samples.aimed_at(owners[k], owners[k + 1], ids, knobs["target_particles"][k], bubbles) for k, ids in zip(step, row["before_id"])]
        row.update(target_slot=np.array([slot for slot, _ in aimed], np.int32), target_seen=np.array([seen for _, seen in aimed], np.float32))
    return row


def retake(out_dir, workers):
    """所有跑完的运行重新取"主要的团 + 近邻"样本，写 OUT_DIR/dataset_main_clump.npz 和 OUT_DIR/DATASET_MAIN_CLUMP.json。
    取法的三个数用 configs/generator.json 的 main_clump_samples。row 一列 = 这条样本那一步在 OUT_DIR/dataset.npz 里是第几行。"""
    out_dir = Path(out_dir)
    how = json.loads((HERE / "configs" / "generator.json").read_text())["main_clump_samples"]
    begin = time.perf_counter()
    folders = [folder for folder in sorted((out_dir / "runs").glob("run_*")) if (folder / "RUN.json").is_file()]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        made = [row for row in pool.imap(retake_run, [(folder, how) for folder in folders], chunksize=4) if row is not None]
    dataset = {name: np.concatenate([row[name] for row in made]) for name in made[0]}
    old = np.load(out_dir / "dataset.npz")
    where = {(int(s), int(k)): n for n, (s, k) in enumerate(zip(old["seed"], old["step"]))}
    dataset["row"] = np.array([where[(int(s), int(k))] for s, k in zip(dataset["seed"], dataset["step"])])
    np.savez_compressed(out_dir / "dataset_main_clump.npz", **dataset)
    summary = dict(how=how, runs=len(made), samples=int(len(dataset["seed"])), samples_with_split=int(dataset["split"].sum()),
                   samples_with_merge=int(dataset["merge"].sum()), samples_with_merge_with_other=int(dataset["merge_with_other"].sum()),
                   samples_with_main_clump_lost=int(dataset["lost"].sum()),
                   samples_by_nodes=np.bincount(dataset["before_mask"].sum(axis=1), minlength=how["neighbours"] + 2).tolist(),
                   seconds=time.perf_counter() - begin)
    (out_dir / "DATASET_MAIN_CLUMP.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(summary)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "table":
        build_table(sys.argv[2])
    elif command == "run":
        record = one_run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None,
                         sys.argv[6] if len(sys.argv) > 6 else None)
        print(json.dumps({key: record[key] for key in ("seed", "steps_done", "start", "events", "seconds")}, indent=1, default=float))
        print(json.dumps(record["simulation"], indent=1, default=float))
    elif command == "batch":
        batch(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] if len(sys.argv) > 7 else None)
    elif command == "collect":
        collect(sys.argv[2])
    elif command == "retake":
        retake(sys.argv[2], int(sys.argv[3]))
