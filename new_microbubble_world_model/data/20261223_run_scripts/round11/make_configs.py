"""README 第 60 节（“第十一轮：冻结配置的确认考试”）的五份配置：从 configs/closed_loop_expected.json 复制，只换 tasks 和 criteria 两节，
写到 configs/closed_loop_exam_<组名>.json。别的各节（模型、候选、界线、打分、提前量、路标表、手工规则……）原样不动。

用法（在本工程根目录）：python data/20261223_run_scripts/round11/make_configs.py

五组题（清单定的；“起点”= 每条任务的 TASK.json 里的 start）：
    back          ① 往回搬：沿竖通道 −150 微米，横向位置、形状同起点；位置容差 20 微米、形状容差 0.15；步数上限 20；四个起点
    far           ② 搬得更远：沿竖通道 +300 微米，其余同 ①；步数上限 40；四个起点
    across        ③ 横着挪：沿竖通道不动，横向 +100 微米，形状同起点；容差同 ①；步数上限 20；四个起点
    rounder       ④ 长团变圆：变形任务，ln(长 ÷ 宽) 比起点小 0.45，位置不要求；形状容差 0.10；步数上限 10；只有两个长的起点
    move_reshape  ⑤ 搬过去再变形：沿竖通道 +150 微米，横向同起点，ln(长 ÷ 宽) 圆的起点 +0.4、长的起点 −0.3；位置容差 20 微米、
                  形状容差 0.10；步数上限 30；四个起点
hand、model 两种控制器都跑：18 × 2 = 36 条任务。"""
import copy
import json
from pathlib import Path

BASE = Path("configs/closed_loop_expected.json")
LONG_STARTS = [130071, 130079]
OPTIONAL = ("tasks 里可以不写的几项（planner/closed_loop.py 的 tasks 读；不写时和原来一样）：kinds = 只列哪几种任务；seeds = 只列哪几个起点；"
            "move.across_um = 搬运任务的目标位置横着偏多少微米；move.round_change_ln、move.long_change_ln = 搬运任务的目标形状"
            "（ln(长 ÷ 宽)）比起点变多少（圆的起点、长的起点）。")
FROZEN = ("这批目标没有参与过任何设置的选择（模型、候选、界线、提前量、步数上限、路标表都是在原来的 8 道题上定的），跑完以后也不针对它们调"
          "任何东西。起点是 data/20261220_large_test_starts 的四个；这份配置除了 tasks 和 criteria 两节，和 configs/closed_loop_expected.json "
          "逐项相同（data/20261223_run_scripts/round11/make_configs.py 写的）。")
GROUPS = dict(
    back=dict(kinds=["move"], move=dict(along_um=-150.0, steps=20),
              what="第 ① 组“往回搬”：搬运任务，沿竖通道往回搬 150 微米（move.along_um = −150），横向位置和形状同起点；位置进到 ± 20 微米并且 "
                   "ln(长 ÷ 宽) 和起点相差不超过 0.15 算到位；步数上限 20。四个起点。shape 一节这一组不列任务，照原样留着。"),
    far=dict(kinds=["move"], move=dict(along_um=300.0, steps=40),
             what="第 ② 组“搬得更远”：搬运任务，沿竖通道搬 300 微米（move.along_um = 300），横向位置和形状同起点；容差同第 ① 组（位置 20 微米、"
                  "形状 0.15）；步数上限 40（动作表从起点分出来时照 datagen/generate.py 的 lengthen 加长）。四个起点。shape 一节这一组不列任务，"
                  "照原样留着。"),
    across=dict(kinds=["move"], move=dict(along_um=0.0, across_um=100.0, steps=20),
                what="第 ③ 组“横着挪”：搬运任务，沿竖通道不动（move.along_um = 0），横向挪 100 微米（move.across_um = 100），形状同起点；"
                     "容差同第 ① 组（位置 20 微米、形状 0.15）；步数上限 20。四个起点。shape 一节这一组不列任务，照原样留着。"),
    rounder=dict(kinds=["shape"], seeds=LONG_STARTS, shape=dict(long_change_ln=-0.45, tolerance_ln=0.1, steps=10),
                 what="第 ④ 组“长团变圆”：变形任务，目标 ln(长 ÷ 宽) 比起点小 0.45（shape.long_change_ln = −0.45），位置不要求；进到目标 "
                      "± 0.10 算到位；步数上限 10。只有两个长的起点（seeds）。move 一节这一组不列任务，照原样留着（路标表的位置容差仍读 "
                      "move.tolerance_um）。"),
    move_reshape=dict(kinds=["move"], move=dict(along_um=150.0, round_change_ln=0.4, long_change_ln=-0.3, shape_tolerance_ln=0.1, steps=30),
                      what="第 ⑤ 组“搬过去再变形”：搬运任务，沿竖通道搬 150 微米，横向位置同起点，目标 ln(长 ÷ 宽) 圆的起点比起点大 0.4"
                           "（move.round_change_ln）、长的起点比起点小 0.3（move.long_change_ln）；位置进到 ± 20 微米并且形状进到目标 ± 0.10"
                           "（move.shape_tolerance_ln）算到位；步数上限 30（动作表照 lengthen 加长）。四个起点。任务的种类仍是 move，所以路标表"
                           "照旧是“先到位置（保持），再是任务目标”。shape 一节这一组不列任务，照原样留着。"))
CRITERIA = dict(
    model_ended_badly_max=0, model_move_successes_min=0,
    total_model_tasks=18, total_model_ended_badly_max=0, total_model_reached_min=15,
    use="第十一轮确认考试的判据（清单在跑之前定的；README 第 60 节）。每条任务：步数上限以内到了目标（planner/closed_loop.py 的 reached_by）、"
        "没有出事、团没有出画面，算到位——定义和以前一样（control 判，记在 RESULT.json 的 success 和 ended）。这一组：collect 照判据 2-1 的"
        "算法数 model 的任务里因为出事、被甩或仿真提前结束而结束的有几条，不多于 model_ended_badly_max 条；model_move_successes_min = 0 "
        "只是因为 collect 要读这一项，单独一组不设到位条数的要求。五组合起来（只看 model 的 total_model_tasks 条任务）：出事的不多于 "
        "total_model_ended_badly_max 条，到位的不少于 total_model_reached_min 条；collect 一次只汇总一个文件夹，合起来的数由 "
        "data/20261223_run_scripts/round11/report.py 从五个文件夹的 CLOSED_LOOP.json 加出来。不过的题照原样记下来，当作这套方法目前的边界，"
        "不为了过而改任何东西。")

base = json.loads(BASE.read_text())
for name, group in GROUPS.items():
    cfg = copy.deepcopy(base)
    for kind in ("shape", "move"):
        cfg["tasks"][kind].update(group.get(kind, {}))
    cfg["tasks"].update({key: group[key] for key in ("kinds", "seeds") if key in group})
    cfg["tasks"]["use"] = f"第十一轮确认考试（README 第 60 节）{group['what']}{FROZEN}{OPTIONAL}"
    cfg["criteria"] = CRITERIA
    out = Path(f"configs/closed_loop_exam_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)
