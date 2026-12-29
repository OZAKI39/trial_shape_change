"""README 第 70 节的闭环配置（用户 2026-12-29 “这一轮换一个做法”第四部分的第三、四条线，第五部分“连着走”）。都从现成的配置复制，
只换下面写明的几项；候选、界线、打分的除数、提前量的限制、路标表、Ki、求解的轮数、漩涡的检查线原样不动，只跑 model 这一种控制器。

用法（在本工程根目录）：python data/20261229_run_scripts/thrust/make_configs.py

第三条线（第 67.4 节的 36 条：薄片芯片、芯片的 helmet、配方；0°、5°、10° 各 12 条）
    configs/closed_loop_free_drift_slope_{0,5,10}deg.json   ← configs/closed_loop_drift_integral_slope_*.json
第四条线的考试（第 60 节的 18 条，五组；平放）
    configs/closed_loop_free_drift_exam_<组名>.json          ← configs/closed_loop_drift_integral_exam_<组名>.json
  这两套换的三项（这一轮芯片上的闭环都这样）：
    model_dirs          新模型（models/20261229_unit_free_drift 的三个种子）
    free_drift          量自由漂移、交给模型：开头关一步声量一次，以后每次挑到全关就更新（planner/closed_loop.py 末尾“自由漂移”）
    drift.reading_only  b 不用：照旧算出来、记下来当读数，预测里不加、声阱不照它偏；积分控制照旧
  wall_strength 不改写：模型拿到的是运行记录里的真值（起点自己的）。
重标误差范围用的第六组（第 59 节：换了模型要重标；照第 12 轮的做法，用新模型自己的 26 条平放的闭环 = 这一组 8 条 + 考试的 18 条）
    configs/closed_loop_free_drift_expected.json            ← configs/closed_loop_free_drift_exam_back.json，tasks、criteria 两节换成
                                                               configs/closed_loop_expected.json 的（4 个考试起点各一条形状任务、一条往前搬 150 微米）

“连着走”（薄片芯片、新阵列、helmet 和画面跟着团平移、按需要求解带 swirl_max、漩涡检查只挡候选；沿通道斜 10°；4 个考试起点 ×
顺着推力、逆着推力各一条；每条稳住 20 步 → 5 个路标（每 0.2 毫米一个）→ 稳住 20 步）
    configs/closed_loop_route_thrust_default.json      ← configs/closed_loop_route_10deg.json；默认模型 + b + 积分控制
    configs/closed_loop_route_thrust_free_drift.json   ← 同上；新模型 + 积分控制，不带 b（只当读数），量自由漂移
  两份都多一项 run_changes_by_start：每个起点的 simulation.wall_strength 改写成这个团在血管里的减慢倍数对应的值
  （data/20261229_thrust_forks/combos/STARTS.json 的 slow_factor_in_vessel：（倍数 − 1）÷（芯片上圆管公式的倍数 − 1））。
"""
import json
from pathlib import Path

MODEL = "models/20261229_unit_free_drift"
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
STARTS = json.loads(Path("data/20261229_thrust_forks/combos/STARTS.json").read_text())
FREE_USE = ("量自由漂移（不开声场时团一步漂多少），交给模型当输入：任务的头一次决策不挑，直接全关一步，这一步团心挪了多少就是它；以后每次挑到"
            "“全关”，做完都拿它的结果更新（planner/closed_loop.py 末尾“自由漂移”；和训练数据同一种量法）。量的那一步算在任务的步数里。")
READING_USE = ("reading_only（2026-12-29，README 第 70 节）：b 不用——照旧每次决策更新、记进记录当读数（模型每一步还差多少没算到），"
               "预测里不加它，声阱瞄路标本身；积分控制（integral）照旧。")
FROZEN = "候选、界线、打分的除数、提前量的限制、路标表、Ki、求解的轮数、漩涡的检查线都和被复制的那一份配置逐项相同；跑完以后不针对这批任务调任何东西。"


def with_free_drift(cfg):
    """这一轮芯片上的闭环共有的三项：新模型、量自由漂移、b 只当读数。"""
    cfg["model_dirs"] = [f"{MODEL}/seed{k}/combined" for k in range(3)]
    cfg["free_drift"] = dict(use=FREE_USE)
    cfg["drift"]["reading_only"] = True
    cfg["drift_use"] = cfg.get("drift_use", "") + " " + READING_USE
    return cfg


def written(name, cfg, purpose, source):
    cfg["purpose"] = purpose + f"从 {source} 复制（data/20261229_run_scripts/thrust/make_configs.py 写的，不要手改）。{FROZEN}"
    out = Path(f"configs/closed_loop_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)


for tilt in (0, 5, 10):
    source = f"configs/closed_loop_drift_integral_slope_{tilt}deg.json"
    written(f"free_drift_slope_{tilt}deg", with_free_drift(json.loads(Path(source).read_text())),
            f"第三条线（README 第 70 节）：第 67.4 节的 12 条任务，芯片斜 {tilt}°，新模型，量自由漂移交给模型，不带 b（只当读数），保留积分控制；"
            "wall_strength 是起点自己的。", source)
for group in GROUPS:
    source = f"configs/closed_loop_drift_integral_exam_{group}.json"
    written(f"free_drift_exam_{group}", with_free_drift(json.loads(Path(source).read_text())),
            f"第四条线的考试（README 第 70 节）：第 60 节确认考试的“{group}”一组，平放，新模型，量自由漂移交给模型，不带 b（只当读数），保留积分控制。", source)

source = "configs/closed_loop_free_drift_exam_back.json"
cfg, expected = json.loads(Path(source).read_text()), json.loads(Path("configs/closed_loop_expected.json").read_text())
cfg.update({key: expected[key] for key in ("tasks", "criteria")})
written("free_drift_expected", cfg, "重标误差范围用的一组（README 第 70 节；不是过关线）：configs/closed_loop_expected.json 的 8 条任务（tasks、criteria 两节是它的），"
        "平放，新模型，量自由漂移交给模型，不带 b（只当读数），保留积分控制——和第四条线的考试同一种做法。", source)

source = "configs/closed_loop_route_10deg.json"
in_vessel = {str(start["seed"]): dict(simulation=dict(wall_strength=(start["slow_factor_in_vessel"] - 1) / (start["k_chip"] - 1)))
             for start in STARTS if start["set"] == "exam"}
WALL_USE = ("每个起点自己另有的改动（planner/closed_loop.py 末尾“任务自带的改动”）：simulation.wall_strength 改写成这个团在血管里的减慢倍数"
            "对应的值（血管里通道壁只把它减慢 1.05–1.22 倍，芯片上是 3–9.5 倍；data/20261229_thrust_forks/combos/STARTS.json）。任务的样本里"
            "记的、模型拿到的都是改写后的值。芯片上不需要管壁，用没改过的仿真器。")
for name, free in (("route_thrust_default", False), ("route_thrust_free_drift", True)):
    cfg = json.loads(Path(source).read_text())
    cfg["run_changes_by_start"] = in_vessel
    cfg["run_changes_by_start_use"] = WALL_USE
    if free:
        cfg = with_free_drift(cfg)
    written(name, cfg, "“连着走”（README 第 70 节）：设置同 configs/closed_loop_route_10deg.json（薄片芯片、新阵列、helmet 和画面跟着团平移、按需要求解、"
            "漩涡检查只挡候选、沿通道斜 10°、4 个考试起点各两条），wall_strength 改写成各个团在血管里的减慢倍数对应的值；"
            + ("新模型 + 积分控制，不带 b（只当读数），量自由漂移交给模型。" if free else "默认模型 + b + 积分控制。"), source)
