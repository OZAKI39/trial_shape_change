"""“声阱已开几步”这一个输入有没有用（2026-12-18 之二的改动清单，改动 1；README 第 46 节）。只读模型和检验结果，小网络只往前算一遍，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.held_steps OUT_DIR DATA_DIR OLD_DIR NEW_DIR
DATA_DIR  第 45 节合起来的样本（data/20261218_check_runs_with_512）
OLD_DIR   第 43 节的小网络（models/20261217_shape_net，里面 field_no_plates_shape_net_seed0–2；现在默认模型里的就是它们）
NEW_DIR   这一轮的文件夹（models/20261218_held_steps，里面 field_no_plates_held_steps_seed0–2 和 compare_holds 写的 COMPARE_HOLDS.json）
写 OUT_DIR/fig_held_steps.png、.pdf 和 OUT_DIR/HELD_STEPS.json。

a  一步的长宽比变化答错多少：|小网络答的 Δln(L/W) − 相机看到的| 按 hold_step（这一步之前声阱已经对着这个团开了几步）分组的平均，
   旧、新小网络各一条线（三个种子各自的平均再平均）。样本 = DATA_DIR 的验证、测试运行里，设计步、声阱对着主要的团、在范围里
   （largest_fraction ≥ 0.5）、主要的团一步以后还在的（shape_net.training_samples）；都是没参加训练的运行。小网络只答一步，起点是相机看到的。
   相机看到的一步变化里有跟踪的抖动，所以拿两个小网络的误差在同一批样本上比，不拿"答的变化有多大"和相机的比。
   HELD_STEPS.json 另按两类保持段（高音调的段、其余的段）分开记。
b  整段误差的成对的差（新 − 旧，每段先在三个种子上平均，compare_holds）：全部段、4–6 步的段、7 步以上的段，横线 = 95 % 范围。
c  五档答对率：每个种子旧、新各一个点连成线（细）；三个种子合起来的连成线（粗，compare_holds 的值）；灰色虚线 = 永远答“基本不变”。
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from . import style
from .field import DOWN, UP
from ..model import clumps
from ..model.data import DESIGNED
from ..model.shape_net import load_model, training_samples

OLD, NEW = "field_no_plates_shape_net_seed", "field_no_plates_held_steps_seed"
SEEDS = (0, 1, 2)
GREY, MAIN, REFERENCE = "#9A9A9A", "#0072B2", "#7A7A7A"
NAMES = dict(old="Shape network, 15 inputs (current)", new="+ held steps (16 inputs)")


def main(out_dir, data_dir, old_dir, new_dir):
    style.use_arial()
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    nets = {name: [load_model(folder / f"{stem}{k}")[0].shape for k in SEEDS]
            for name, folder, stem in (("old", old_dir, OLD), ("new", new_dir, NEW))}
    base = load_model(old_dir / f"{OLD}0")[1]
    made = training_samples(data_dir, base, dict(data=dict(scope=dict(largest_fraction_min=0.5))))
    raw = np.load(Path(data_dir) / "dataset_main_clump.npz")
    rows = torch.cat([made["rows"]["validation"], made["rows"]["test"]]).numpy()
    rows = rows[(raw["step_class"][rows] == DESIGNED) & (raw["target_slot"][rows] == 0)]
    step, high = raw["hold_step"][rows], raw["high_tone_hold"][rows] == 1
    aspect = lambda change: change[:, 0] - change[:, 1]                       # 一步的 Δln 长 − Δln 宽
    true = aspect(made["target"][rows].numpy())
    with torch.no_grad():
        wrong = {name: [np.abs(aspect((net(made["inputs"][rows]) * net.out_std).numpy()) - true) for net in group] for name, group in nets.items()}
    steps = np.arange(step.max() + 1)

    def by_step(keep):
        """keep 这些样本按 hold_step 分组：样本数，旧、新小网络每个种子的平均误差和三个种子的平均。"""
        mean = lambda values: np.array([values[keep & (step == s)].mean() for s in steps])
        return dict(samples=[int((keep & (step == s)).sum()) for s in steps],
                    **{name: dict(seeds=[mean(one).tolist() for one in group], mean=np.mean([mean(one) for one in group], 0).tolist())
                       for name, group in wrong.items()})

    per_step = dict(hold_step=steps.tolist(), all=by_step(np.ones(len(rows), bool)), high_tone_holds=by_step(high), other_holds=by_step(~high))
    compared = json.loads((new_dir / "COMPARE_HOLDS.json").read_text())
    holds = np.load(new_dir / f"{NEW}0" / "CHECK_HOLDS_SCOPE.npz")
    keep = np.logical_and.reduce([np.load(Path(folder) / "CHECK_HOLDS_SCOPE.npz")["answered"] for folder in compared["old_dirs"] + compared["new_dirs"]])
    unchanged = float(np.mean(clumps.elongation_level(holds["true_change_ln"][keep]) == 2))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 58 / 25.4), gridspec_kw=dict(width_ratios=(1.45, 1.0, 0.8)))
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.2, top=0.8, wspace=0.42)
    for name, colour in (("old", GREY), ("new", MAIN)):
        a.plot(steps, per_step["all"][name]["mean"], color=colour, lw=1.0, marker="o", ms=3, label=NAMES[name], zorder=3)
    a.set_xticks(steps)
    a.set_xlim(-0.5, steps[-1] + 0.5)
    a.set_ylim(0, max(per_step["all"]["old"]["mean"] + per_step["all"]["new"]["mean"]) * 1.2)
    a.set_xlabel("Steps the trap has been on (hold step)")
    a.set_ylabel(f"One-step error, |Δln(L/W)| {DOWN}")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=1, borderaxespad=0.0, handlelength=2.0)

    words = (("All holds", compared["error_ln"], compared["holds_used"]),
             (f"{compared['by_length']['short']['steps'][0]}–{compared['by_length']['short']['steps'][1]} steps", compared["by_length"]["short"],
              compared["by_length"]["short"]["holds"]),
             (f"{compared['by_length']['long']['steps'][0]}–{compared['by_length']['long']['steps'][1]} steps", compared["by_length"]["long"],
              compared["by_length"]["long"]["holds"]))
    for y, (word, numbers, count) in enumerate(words):
        d = numbers["new_minus_old"]
        b.plot([d["low"], d["high"]], [y, y], color=MAIN, lw=1.0, solid_capstyle="butt")
        b.plot(d["value"], y, "o", color=MAIN, ms=3.6)
    b.axvline(0, color=REFERENCE, lw=0.6, zorder=0)
    b.set_yticks(range(len(words)))
    b.set_yticklabels([f"{word}\n(n = {count})" for word, _, count in words])
    b.set_ylim(len(words) - 0.5, -0.5)
    b.set_xlabel("Whole-hold error, new − current")
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)

    for k in SEEDS:
        c.plot([0, 1], [100 * compared["seeds"]["old"][k]["level_accuracy"], 100 * compared["seeds"]["new"][k]["level_accuracy"]],
               color=MAIN, alpha=0.45, lw=0.7, marker="o", ms=2.6, mfc="white", mew=0.7)
    c.plot([0, 1], [100 * compared["level_accuracy"]["old"]["value"], 100 * compared["level_accuracy"]["new"]["value"]],
           color=MAIN, lw=1.4, marker="o", ms=3.6, zorder=4)
    c.axhline(100 * unchanged, color=REFERENCE, lw=0.8, ls=(0, (4, 2)), zorder=0)
    c.set_xticks([0, 1])
    c.set_xticklabels(["Current", "+ held\nsteps"])
    c.set_xlim(-0.35, 1.35)
    c.set_ylim(30, 70)
    c.set_ylabel(f"Five-level accuracy (%) {UP}")
    c.legend([Line2D([], [], color=MAIN, alpha=0.45, lw=0.7, marker="o", ms=2.6, mfc="white", mew=0.7),
              Line2D([], [], color=MAIN, lw=1.4, marker="o", ms=3.6), Line2D([], [], color=REFERENCE, lw=0.8, ls=(0, (4, 2)))],
             ["Each seed", "3 seeds together", "Always “unchanged”"], loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0,
             handlelength=2.0)
    for ax, text, dx in ((a, "a", -0.1), (b, "b", -0.3), (c, "c", -0.38)):
        style.letter(ax, text, dx=dx, dy=1.04)
    style.save(fig, out_dir, "fig_held_steps")
    record = dict(data_dir=str(data_dir), samples=int(len(rows)), per_step=per_step, compare_holds=str(new_dir / "COMPARE_HOLDS.json"),
                  always_unchanged_accuracy=unchanged, holds_used=int(keep.sum()))
    (Path(out_dir) / "HELD_STEPS.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:5])
