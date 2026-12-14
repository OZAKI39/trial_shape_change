"""第三轮（大批生成前的改动清单）改动 3a：低音调的步，把仿真小步减半重算，看一步以后团一级的结果变不变。

从第二轮小批（data/20261214_round2_batch）里挑出来的步，每一步从它开始时存下的粒子位置出发，各算几遍（ARM）：
    dt510          小步 0.51 毫秒（原样）
    dt510_repeat   小步 0.51 毫秒，16 片的声源幅值都乘 1.000001：小步不变、只有百万分之一的差别时结果自己会差多少，当作对照
                   （起始位置挪 1 纳米的做法试过，仿真器不收：挨着的粒子会互相压进去）
    dt255          小步 0.255 毫秒（save_every_steps 从 40 改成 80，画面的间隔不变）
    dt1275         小步 0.1275 毫秒（save_every_steps 160）
    quiet32_…、quiet10_…   同一步旋钮，16 片的声源幅值都乘 0.316、0.1（相当于总音量 0.316、0.1，声力约为原来的十分之一、百分之一），
                   各算三遍：_dt510（0.51 毫秒）、_repeat（0.51 毫秒，幅值再乘 1.000001）、_dt255（0.255 毫秒）。清单里没有这几遍，
                   是补的：看声压弱的低音调步是不是也这样一点差别就变样
算法就是生成器的 in_parts（一步旋钮、有粒子到尽头时拿掉接着算），旋钮取这一步当时实际用的那一份（knobs.npz 里的那一行），
设置取这条运行自己的 RUN.json 里记的整份配置（含这条运行的壁的强弱），只换小步长。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261214_run_scripts/r3_substep.py run SITE_JSON BATCH_DIR OUT_DIR SEED STEP ARM   算一遍（STEP 从 0 数）
    python data/20261214_run_scripts/r3_substep.py numbers OUT_DIR                                 汇总成 OUT_DIR/SUBSTEP.json
一遍的结果写在 OUT_DIR/seed<SEED>_step<STEP>/<ARM>/：result.npz（各张画面那一刻全部粒子的位置，离了场、没算到的是空值；
相机画面）、RESULT.json（怎么结束的、用时）。只有这一步完整算完时才有步末的画面；被仿真器停下的只有开始那一张。

numbers 比的是团一级的数（这类步对微小的差别很敏感，单个粒子的位置不会逐个对上）：
    开始那张画面里面积最大的 4 个团（只做跟踪程序的分割这一步，同 designed.pick_target；各遍用同一批粒子。不能用这一步自己的
    跟踪结果定：跟踪程序只认连着看到几张画面的团，一步之内就被打散的团会被当成闪烁丢掉，剩下的全是没被打散的小团）各自：
        挪了多远、朝哪边   团里到步末还在场的粒子的中心（按每个粒子代表的泡数加权）一步前后的位移
        找不找得到         步末的画面里，这个团的粒子一个都不在跟踪程序认出来的团里 = 找不到（同 samples.from_run 的 lost）
        看得见的份额       这个团的泡到步末有几成在认出来的团里
    多少粒子从尽头离场；全部粒子（步末还在场的）位移的中位数和九成位数。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from worldmodel.datagen import camera, chip, designed, generate, helmet, simulate

REPEAT_FACTOR = 1.0 + 1.0e-6                                # 对照的那一遍：声源幅值再乘上它
# 每一遍：把小步分成几份、声源幅值乘多少
ARMS = dict(dt510=(1, 1.0), dt510_repeat=(1, REPEAT_FACTOR), dt255=(2, 1.0), dt1275=(4, 1.0),
            quiet32_dt510=(1, 0.316), quiet32_repeat=(1, 0.316 * REPEAT_FACTOR), quiet32_dt255=(2, 0.316),
            quiet10_dt510=(1, 0.1), quiet10_repeat=(1, 0.1 * REPEAT_FACTOR), quiet10_dt255=(2, 0.1))
GROUPS = dict(full=("dt510", "dt510_repeat", "dt255", "dt1275"), quiet32=("quiet32_dt510", "quiet32_repeat", "quiet32_dt255"),
              quiet10=("quiet10_dt510", "quiet10_repeat", "quiet10_dt255"))     # 同一个音量的几遍，头一遍是比的基准
CLUSTERS = 4                                                # 比面积最大的几个团
KNOBS = ("tone_Hz", "duration_s", "on", "strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa", "scale")


def run(site_json, batch_dir, out_dir, seed, step, arm):
    site = json.loads(Path(site_json).read_text())
    source = Path(batch_dir) / "runs" / f"run_{seed:06d}"
    record = json.loads((source / "RUN.json").read_text())
    cfg, (finer, factor) = record["config"], ARMS[arm]
    sim = cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    sim["fixed_step_s"], sim["save_every_steps"] = sim["fixed_step_s"] / finer, sim["save_every_steps"] * finer
    start = dict(np.load(source / "start.npz"))
    now_m = np.load(source / "trajectory.npz")["positions_m"][step * frames_per_step].astype(float)
    here = np.isfinite(now_m[:, 0])
    stored = np.load(source / "knobs.npz")
    knobs = {name: stored[name][step:step + 1] for name in KNOBS}
    knobs["amplitude_Pa_eq"], knobs["stem_peak_Pa"] = knobs["amplitude_Pa_eq"] * factor, knobs["stem_peak_Pa"] * factor
    folder = Path(out_dir) / f"seed{seed:02d}_step{step:02d}" / arm
    folder.mkdir(parents=True)
    root = Path(site["simulator_root"])
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    discs = helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
    began = time.perf_counter()
    times_s, positions_m, summary, pictures = generate.in_parts(
        site, cfg, cavity, discs, folder, seed, record["view_centre_y_m"], simulate.remaining(start, here, now_m[here]),
        record["start"]["adhesion_force_N"], knobs, dict(step_class=np.array([designed.RANDOM]), substep_halvings=np.zeros(1, int)))
    whole = np.full((len(times_s), len(here), 3), np.nan)
    whole[:, here] = positions_m
    np.savez_compressed(folder / "result.npz", times_s=times_s, positions_m=whole, pictures=pictures, radii_m=start["radii_m"],
                        bubbles=np.bincount(start["member_group"], minlength=len(start["radii_m"])))
    result = dict(seed=seed, step=step, arm=arm, fixed_step_s=sim["fixed_step_s"], save_every_steps=sim["save_every_steps"],
                  tone_Hz=float(knobs["tone_Hz"][0]), stem_peak_Pa=float(knobs["stem_peak_Pa"][0]), step_class=int(stored["step_class"][step]),
                  wall_strength=record["wall_strength"], particles=int(len(here)), particles_at_start=int(here.sum()),
                  view_centre_y_m=record["view_centre_y_m"], camera=cfg["camera"], ended=summary["ended"], status=summary["status"],
                  reason=summary["reason"], accepted_steps=summary["accepted_steps"], particles_left=summary["particles_left"],
                  seconds=time.perf_counter() - began, simulator_s=sum(part["call_s"] for part in summary["parts"]), parts=summary["parts"])
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(folder, result["ended"], result["reason"], round(result["seconds"]), "s", flush=True)


def measured(case, arm, sets):
    """一遍的团一级的数。sets：要量的几个团各自的粒子（bool 数组的清单）；不给 = 按这一遍自己开始那张画面的分割结果定
    （面积最大的 CLUSTERS 个暗区）。返回 (这一遍的数, 这几个团各自的粒子)。"""
    result = json.loads((case / arm / "RESULT.json").read_text())
    data = np.load(case / arm / "result.npz")
    x, bubbles, view, cam = data["positions_m"], data["bubbles"], result["view_centre_y_m"], result["camera"]
    out = dict(arm=arm, fixed_step_s=result["fixed_step_s"], ended=result["ended"], reason=result["reason"],
               accepted_steps=result["accepted_steps"], simulator_s=result["simulator_s"], complete=len(x) > 1)
    objects, _, contours = camera.track(data["pictures"], cam["background_grey"])
    if sets is None:
        labels, largest = camera.largest_blobs(data["pictures"][0], cam["background_grey"], CLUSTERS)
        first = camera.labelled(x[0], view, cam, labels)
        sets = [first == label for label in largest if (first == label).any()]
    if not out["complete"]:
        return out, sets
    last = camera.owners(x[-1], view, cam, contours.get(len(x) - 1, []))
    stays = np.isfinite(x[0, :, 0]) & np.isfinite(x[-1, :, 0])
    moved_um = np.linalg.norm(x[-1, stays] - x[0, stays], axis=1) * 1e6
    out.update(particles_left=int((np.isfinite(x[0, :, 0]) & ~np.isfinite(x[-1, :, 0])).sum()),
               particle_move_median_um=float(np.median(moved_um)), particle_move_p90_um=float(np.percentile(moved_um, 90)), clusters=[])
    for members in sets:
        kept = members & stays
        one = dict(particles=int(members.sum()), bubbles=int(bubbles[members].sum()), particles_left=int((members & ~stays).sum()),
                   lost=not bool((last[members] > 0).any()), seen_share=float(bubbles[members & (last > 0)].sum() / bubbles[members].sum()))
        if kept.any():
            shift = (np.average(x[-1, kept], axis=0, weights=bubbles[kept]) - np.average(x[0, kept], axis=0, weights=bubbles[kept]))[:2] * 1e6
            spread = [float(np.sqrt(np.average(((x[k, kept, :2] - np.average(x[k, kept, :2], axis=0, weights=bubbles[kept])) ** 2).sum(axis=1),
                                               weights=bubbles[kept])) * 1e6) for k in (0, -1)]
            one.update(move_um=float(np.hypot(*shift)), move_across_um=float(shift[0]), move_along_um=float(shift[1]),
                       direction_deg=float(np.degrees(np.arctan2(shift[0], shift[1]))), spread_start_um=spread[0], spread_end_um=spread[1])
        out["clusters"].append(one)
    return out, sets


def numbers(out_dir):
    out_dir, cases = Path(out_dir), []
    for case in sorted(out_dir.glob("seed*_step*")):
        first = json.loads((case / "dt510" / "RESULT.json").read_text())
        one = dict(case=case.name, seed=first["seed"], step=first["step"], tone_Hz=first["tone_Hz"], stem_peak_Pa=first["stem_peak_Pa"],
                   step_class=first["step_class"], wall_strength=first["wall_strength"], particles_at_start=first["particles_at_start"], arms={})
        one["arms"]["dt510"], sets = measured(case, "dt510", None)
        for arm in ARMS:
            if arm != "dt510" and (case / arm / "RESULT.json").is_file():
                one["arms"][arm] = measured(case, arm, sets)[0]
        one["groups"] = {name: [arm for arm in arms if arm in one["arms"]] for name, arms in GROUPS.items()}
        cases.append(one)
        print(one["case"], f"{one['tone_Hz'] / 1e6:.2f} MHz, wall {one['wall_strength']:.2f}, {one['particles_at_start']} particles")
        for arm, got in one["arms"].items():
            if not got["complete"]:
                print(f"   {arm:13s} {got['ended']} {got['reason']} after {got['accepted_steps']} substeps, {got['simulator_s']:.0f} s")
                continue
            print(f"   {arm:13s} left {got['particles_left']:3d}; particle move median {got['particle_move_median_um']:6.1f}, p90 {got['particle_move_p90_um']:6.1f} um; "
                  f"{got['simulator_s']:5.0f} s; clusters: " + "; ".join(
                      (f"{c['move_um']:6.1f} um at {c['direction_deg']:6.1f} deg" if "move_um" in c else "all left") + (" LOST" if c["lost"] else "")
                      for c in got["clusters"]))
    (out_dir / "SUBSTEP.json").write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    else:
        numbers(sys.argv[2])
