"""第三轮（大批生成前的改动清单）抽法的核对，不跑仿真：
    1  不写 knobs.loudness 时，helmet.draw_knobs 抽出来的旋钮和改动前的程序逐位相同（种子 0–47，20 步和 30 步各一遍）；
       写了以后音调、开关、先后不变，总音量是 1 的步强弱也不变
    2  PLAN_SEEDS 个种子的总音量：是 1 的占多少、其余三档各占多少
    3  PLAN_SEEDS 个种子的动作表（designed.draw_plan）：设计步实际占的成数和抽到的成数对不对得上；高音调的段占段的多少、
       这些段里有没有 2 MHz 以下的步；全部设计步里 2 MHz 以下的占多少；每条运行平均有几段压满 10 步以上的高音调长段
       （20 步和 30 步各算一遍，看加长运行多出来多少）
用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261214_run_scripts/r3_draw_checks.py SITE_JSON OLD_HELMET_PY OUT_JSON
OLD_HELMET_PY：改动前的 worldmodel/datagen/helmet.py（另存的一份）。
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.datagen import chip, designed, generate, helmet

PLAN_SEEDS = 2000
KNOB_SEEDS = 48
LOW_TONE_HZ = 2.0e6
LONG_HOLD = 10
BANDS = (0.1, 0.1 * 10 ** (1 / 3), 0.1 * 10 ** (2 / 3), 1.0)        # 总音量小于 1 的三档的边（按倍数等分）

site, cfg = generate.load(sys.argv[1])
spec = importlib.util.spec_from_file_location("old_helmet", sys.argv[2])
old_helmet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_helmet)
cavity = chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"])
stem, discs = chip.walled_stem(cavity), helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
made = {}

# 1 旋钮逐位相同
plain = copy.deepcopy(cfg)
del plain["knobs"]["loudness"]
same = {}
for steps in (20, 30):
    plain["knobs"]["steps_per_run"] = steps
    differing = 0
    for seed in range(KNOB_SEEDS):
        new = helmet.draw_knobs(seed, plain, discs, stem, site["field"], site["device"])
        old = old_helmet.draw_knobs(seed, plain, discs, stem, site["field"], site["device"])
        differing += sum(not np.array_equal(new[name], old[name]) for name in old)
        differing += int(not np.all(new["loudness"] == 1.0))
    same[f"{steps}_steps"] = dict(seeds=KNOB_SEEDS, arrays_that_differ=differing)
kept, full_rows, full_same, quiet_rows, below_6kPa, peaks = 0, 0, 0, 0, 0, []
for seed in range(KNOB_SEEDS):
    new = helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"])
    old = helmet.draw_knobs(seed, plain, discs, stem, site["field"], site["device"])
    kept += sum(np.array_equal(new[name], old[name]) for name in ("tone_Hz", "on", "timing_rad", "duration_s"))
    full = new["loudness"] == 1.0
    full_rows, quiet_rows = full_rows + int(full.sum()), quiet_rows + int((~full).sum())
    full_same += int(sum(np.array_equal(new[name][k], old[name][k]) for k in np.flatnonzero(full) for name in ("strength", "amplitude_Pa_eq", "stem_peak_Pa", "scale")))
    peaks.append(new["stem_peak_Pa"])
peaks = np.concatenate(peaks)
made["knobs_without_loudness_equal_to_before"] = same
made["knobs_with_loudness"] = dict(
    seeds=KNOB_SEEDS, steps_per_run=cfg["knobs"]["steps_per_run"], arrays_unchanged_of_tone_on_timing_duration=f"{kept} of {4 * KNOB_SEEDS}",
    steps_at_full_loudness=full_rows, their_strength_amplitude_peak_scale_unchanged=f"{full_same} of {4 * full_rows}", steps_below_full_loudness=quiet_rows,
    stem_peak_kPa=dict(median=float(np.median(peaks) / 1e3), p5=float(np.percentile(peaks, 5) / 1e3), p95=float(np.percentile(peaks, 95) / 1e3),
                       share_below_6kPa=float((peaks < 6e3).mean()), share_below_3kPa=float((peaks < 3e3).mean())))

# 2、3 总音量和动作表
loud = cfg["knobs"]["loudness"]
for steps in (20, 30):
    here = copy.deepcopy(cfg)
    here["knobs"]["steps_per_run"] = steps
    d = here["designed"]
    plans = [designed.draw_plan(seed, here, len(discs)) for seed in range(PLAN_SEEDS)]
    level = np.array([helmet.loudness(np.random.default_rng([seed, 8]), loud, steps) for seed in range(PLAN_SEEDS)])
    kind = np.array([plan["step_class"] for plan in plans])
    share = np.array([plan["designed_share"] for plan in plans])
    tone = np.array([plan["trap_tone_Hz"] for plan in plans])
    high = np.array([plan["high_tone_hold"] for plan in plans]) == 1
    aimed, random = kind == designed.DESIGNED, kind == designed.RANDOM
    by_share = [dict(share_drawn=value, seeds=int((share == value).sum()), designed_share_mean=float(aimed[share == value].mean()),
                     designed_share_standard_error=float(aimed[share == value].mean(axis=1).std(ddof=1) / np.sqrt((share == value).sum())),
                     rescue_share_mean=float((kind[share == value] == designed.RESCUE).mean()),
                     chance_per_draw=float(designed.start_chance(value, d, steps))) for value in d["share_choices"]]
    holds = []                                                      # 每一段：种子、在运行里实际几步、抽到几步、高音调、干净、线形
    for seed, plan in enumerate(plans):
        for n in np.flatnonzero((plan["step_class"] == designed.DESIGNED) & (plan["hold_step"] == 0)):
            holds.append((seed, min(int(plan["hold_length"][n]), steps - n), int(plan["hold_length"][n]), bool(plan["high_tone_hold"][n]),
                          plan["perturbation"][n] == 0, plan["trap_kind"][n] != designed.KINDS.index("point")))
    seed_of, in_run, drawn, high_hold, clean, line = (np.array(column) for column in zip(*holds))
    long = in_run >= LONG_HOLD
    per_run = lambda flags: float(flags.sum() / PLAN_SEEDS)
    first48 = seed_of < KNOB_SEEDS
    quiet = level[random][level[random] < 1.0]
    made[f"plans_{steps}_steps"] = dict(
        seeds=PLAN_SEEDS, steps_per_run=steps, by_share=by_share,
        steps_by_class=dict(random=float(random.mean()), designed=float(aimed.mean()), rescue=float((kind == designed.RESCUE).mean())),
        holds=int(len(drawn)), holds_per_run=per_run(np.ones(len(drawn), bool)),
        high_tone_holds_share=float(high_hold.mean()), designed_steps_in_high_tone_holds_share=float(high[aimed].mean()),
        steps_below_2MHz_in_high_tone_holds=int((aimed & high & (tone < LOW_TONE_HZ)).sum()),
        designed_steps_below_2MHz_share=float((tone[aimed] < LOW_TONE_HZ).mean()),
        designed_steps_below_2MHz_share_in_other_holds=float((tone[aimed & ~high] < LOW_TONE_HZ).mean()),
        holds_drawn_long=int((drawn >= d["hold_steps_long"][0]).sum()), of_them_cut_short_by_the_run_end=int(((drawn >= d["hold_steps_long"][0]) & (in_run < drawn)).sum()),
        per_run=dict(holds_of_10_steps_or_more=per_run(long), high_tone_holds_of_10_steps_or_more=per_run(long & high_hold),
                     clean_high_tone_line_holds_of_10_steps_or_more=per_run(long & high_hold & clean & line),
                     random_steps=float(random.sum() / PLAN_SEEDS), random_steps_at_full_loudness=float((random & (level == 1.0)).sum() / PLAN_SEEDS)),
        in_seeds_0_to_47=dict(holds_of_10_steps_or_more=int((long & first48).sum()), high_tone_holds_of_10_steps_or_more=int((long & high_hold & first48).sum()),
                              clean_high_tone_line_holds_of_10_steps_or_more=int((long & high_hold & clean & line & first48).sum())),
        loudness_of_random_steps=dict(steps=int(random.sum()), share_at_1=float((level[random] == 1.0).mean()),
                                      **{f"share_{low:.3f}_to_{high_edge:.3f}": float(((quiet >= low) & (quiet < high_edge)).sum() / random.sum())
                                         for low, high_edge in zip(BANDS[:-1], BANDS[1:])},
                                      lowest=float(quiet.min()), highest_below_1=float(quiet.max())),
        loudness_of_all_drawn_steps=dict(steps=int(level.size), share_at_1=float((level == 1.0).mean())))
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(made, indent=1) + "\n")
print(json.dumps(made, indent=1))
