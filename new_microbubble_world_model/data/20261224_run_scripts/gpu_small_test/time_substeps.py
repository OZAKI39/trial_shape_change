"""小测试第 1 步：量现状。从大团起点的分叉那一步出发，把一个候选动作的头一步交给仿真器算若干个小步，记下一个小步各部分用多久。

不改任何程序：读起点的存档、出候选的旋钮、把一步交给仿真器，用的都是闭环走一步时用的那几个现成函数
（planner/closed_loop.py 的 simulate、datagen/generate.py 的 in_parts 里的做法），只是让仿真器把每个小步的记录留着
（simulation.keep_step_records），算完按部分平均。相机画面、跟踪、取样本不在这里面（它们在仿真器外面）。

用法（仿真器的解释器；线程数的四个环境变量在启动前设成 1，同闭环）：
    python -B data/20261224_run_scripts/gpu_small_test/time_substeps.py SITE_JSON SETTINGS_JSON OUT_DIR SET NAME
SETTINGS_JSON：configs/substep_timing.json；SET：用其中 variant_sets 的哪一套；NAME：这一份的名字（结果写在 OUT_DIR/NAME.json，
仿真器的输出在 OUT_DIR/sim/NAME/）。同时跑 12 份时每份一个名字。

每一格（起点 × 候选 × 设置）记的数，都是每个小步平均的毫秒：
    field 声场；lookup 每个泡查振动表；group 每组泡组内联立（response − lookup）；distances 粒子之间的距离；
    assembly、lu、solve、check 粒子之间联立方程的组装、分解、求解、检查；pair_forces 粒子两两之间的力；primary 主声力；
    flow 粒子间水流和整块阻力（forces − 上面各项）；contact 接触步，其中 qp_build、qp_setup、qp_update、qp_solve 是它里面的几段；
    forces 力的计算合计；loop = forces + contact；call = 把这一步交给仿真器的整个调用 ÷ 小步数（含建对象、读表、写轨迹）。
另记 total_median（每个小步 forces + contact 的中位数）、coupling_reuse 的记数、接触步的对数、200 个小步以后粒子最远挪了多少、
和同一格第一种设置比粒子位置最多差多少。
"""

import copy
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from worldmodel.datagen import chip, designed, generate, simulate
from worldmodel.planner import closed_loop, fork_states, pairs

FORCE_PARTS = ("field", "response", "distances", "assembly", "lu", "solve", "check", "coupling", "pair_forces", "primary")
CONTACT_PARTS = ("qp_build", "qp_setup", "qp_update", "qp_solve")


def fork_state(site, one):
    """清单里的一个起点 one 在分叉那一刻的东西：dict（cfg 起点记录的整份配置、cavity、discs、stem、start、record、saved 存档、
    centre_m 画面里最大的团的中心）。做法同 closed_loop.simulate 出候选之前的那一段。"""
    source = Path(one["run_folder"])
    record = json.loads((source / "RUN.json").read_text())
    cfg = record["config"]
    cavity, discs = generate.apparatus(site, cfg)
    start = dict(np.load(source / "start.npz"))
    with open(source / generate.CHECKPOINT, "rb") as handle:
        saved = pickle.load(handle)
    with np.load(source / generate.CHECKPOINT_FRAMES / f"step_{one['step'] - 1:02d}.npz") as frames:
        picture = frames["pictures"][-1]
    target = designed.pick_target(picture, saved["now_m"], record["view_centre_y_m"], cfg, 0.0) & saved["here"]
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    centre_m = np.average(saved["now_m"][target], axis=0, weights=bubbles[target])
    return dict(cfg=cfg, cavity=cavity, discs=discs, stem=chip.walled_stem(cavity), start=start, record=record, saved=saved, centre_m=centre_m)


def first_step_knobs(site, listed, loop, one, at, candidate):
    """候选 candidate 的头一步在这个起点上的旋钮（一行，时长先不填）：动作表的一份拷贝上把分叉那一步换成这个候选，
    再按团此刻的中心算旋钮（同 closed_loop.knobs_at 里的做法，这里另要声源幅值 amplitude_Pa_eq）。"""
    axes = pairs.pair_axes(at["discs"])[1]
    numbers, each = fork_states.offered(one["zero_pair"], axes, listed["config"]["hold"]["aim_offset_um"], loop["transport"], None, 0)
    table = copy.deepcopy(at["saved"]["plan"])
    designed.clean_hold(table, one["step"], 1, tone_Hz=listed["hold"]["tone_Hz"], **each[numbers.index(candidate)][0])
    made = designed.command(table, one["step"], at["centre_m"], at["discs"], at["stem"], at["cfg"],
                            closed_loop.unit_sounds(at["discs"], at["stem"], at["cfg"], site))[0]
    return {name: np.array([made[name]]) for name in ("tone_Hz", "strength", "timing_rad", "amplitude_Pa_eq")}


def measured(site, at, knobs, changes, substeps, folder):
    """照 changes 盖过的 simulation 算 substeps 个小步。返回 (这一格的各个数, 最后那一刻粒子的位置)。"""
    cfg = dict(at["cfg"], simulation=dict(at["cfg"]["simulation"], keep_step_records=True, **changes))
    step_s = cfg["simulation"]["fixed_step_s"]
    here, now_m = at["saved"]["here"], at["saved"]["now_m"]
    begin = time.perf_counter()
    _, positions_m, summary = simulate.run(site, cfg, at["cavity"], at["discs"], simulate.remaining(at["start"], here, now_m[here]),
                                           at["record"]["start"]["adhesion_force_N"], dict(knobs, duration_s=np.array([substeps * step_s])),
                                           folder, folder.name, step_s)
    call_s = time.perf_counter() - begin
    records = json.loads((folder / "sim" / "STEP_RECORDS.json").read_text())
    count = len(records)
    ms = {name: 1e3 * float(np.mean([row["force_parts"].get(name + "_s", 0.0) for row in records])) for name in FORCE_PARTS}
    ms.update({name: 1e3 * float(np.mean([row[name + "_s"] for row in records])) for name in CONTACT_PARTS})
    ms["forces"] = 1e3 * float(np.mean([row["forces_s"] for row in records]))
    ms["contact"] = 1e3 * float(np.mean([row["contact_s"] for row in records]))
    ms["lookup"] = 1e3 * summary["response"]["seconds_in_lookup"] / summary["response"]["lookups"]
    ms["group"] = ms["response"] - ms["lookup"]
    ms["flow"] = ms["forces"] - sum(ms[name] for name in ("field", "response", "distances", "coupling", "pair_forces", "primary"))
    ms["loop"] = ms["forces"] + ms["contact"]
    ms["call"] = 1e3 * call_s / count
    row = dict(status=summary["status"], substeps=count, particles=int(here.sum()), bubbles=summary["response"]["bubbles"],
               ms=ms, total_median=1e3 * float(np.median([row["forces_s"] + row["contact_s"] for row in records])),
               wall_s=summary["wall_s"], call_s=call_s, coupling_reuse=summary["coupling_reuse"], contact_rows=summary["contact_rows"],
               largest_move_um=float(np.linalg.norm(positions_m[-1] - positions_m[0], axis=1).max() * 1e6))
    return row, positions_m[-1]


def main(site_json, settings_json, out_dir, variant_set, name):
    site, settings = json.loads(Path(site_json).read_text()), json.loads(Path(settings_json).read_text())
    listed, loop = json.loads(Path(settings["states_json"]).read_text()), json.loads(Path(settings["loop_config"]).read_text())
    now = json.loads((generate.HERE / "configs" / "generator.json").read_text())["simulation"]
    out_dir, rows, warm = Path(out_dir), [], False
    begin = time.perf_counter()
    for seed in settings["seeds"]:
        one = next(state for state in listed["states"] if state["seed"] == seed)
        at = fork_state(site, one)
        recorded = at["cfg"]["simulation"]
        differs = sorted(key for key in set(recorded) | set(now) if recorded.get(key) != now.get(key))
        for candidate in settings["candidates"]:
            knobs = first_step_knobs(site, listed, loop, one, at, candidate)
            if not warm:                                          # 这个进程头一回：每种设置先空算几个小步
                for variant, changes in settings["variant_sets"][variant_set].items():
                    measured(site, at, knobs, changes, settings["warm_up_substeps"], out_dir / "sim" / name / f"warm_up_{variant}")
                warm = True
            reference = None
            for variant, changes in settings["variant_sets"][variant_set].items():
                row, last_m = measured(site, at, knobs, changes, settings["substeps"], out_dir / "sim" / name / f"run_{seed}_c{candidate:02d}_{variant}")
                reference = last_m if reference is None else reference
                rows.append(dict(seed=seed, long=one["long"], candidate=candidate, variant=variant, changes=changes, **row,
                                 simulation_differs_from_generator_json=differs,
                                 largest_difference_from_first_variant_nm=float(np.abs(last_m - reference).max() * 1e9)))
                print(seed, candidate, variant, row["status"], row["substeps"], "substeps;", "ms per substep:", round(row["ms"]["loop"], 2),
                      "call:", round(row["ms"]["call"], 2), flush=True)
                (out_dir / f"{name}.json").write_text(json.dumps(dict(
                    settings=settings, variant_set=variant_set, site=site, threads={key: os.environ.get(key) for key in generate.SINGLE_THREAD},
                    seconds=time.perf_counter() - begin, rows=rows), indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
