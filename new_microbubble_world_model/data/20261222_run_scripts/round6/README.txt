README 第 54 节（“改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”）跑的几步，按次序。第 1、2 步只读文件，在笔记本上跑；
第 3–5 步在租的机器上跑。

1  数标签（改动 1 的闸：改判的应是 1 936 条，差超过 20 条就停）和默认模型在新标签下的判据 1-1、1-2（只报告）：
       python -m worldmodel.model.unit relabelled configs/unit.json data/20261221_train_runs_with_picked_forks models/20261221_unit_continued models/20261222_unit_tolerance/RELABELLED.json
2  核对“不写新的开关时和以前逐位相同”：旧程序、新程序在同一份文件上各跑一遍 control，输出逐字节比；用 plan.depth = 1 把
   data/20261221_closed_loop_expected_final 的 move_130079_model 的第一次决策重算一遍（新建一个只有 TASK.json 的任务文件夹，
   先 simulate、再 control），和存着的 HISTORY.json 第一项比。
3  改动 2：只重训失败出口的两层（别的参数冻住，形状小网络和档次头沿用上一版；12 遍，学习率三分之一，留最后一遍，大团权重 20）：
       PY=/workspace/envs/worldmodel_torch/bin/python ONLY=failure bash tools/retrain_unit.sh models/20261222_unit_tolerance data/20261221_train_runs_with_picked_forks models/20261221_unit_continued
   四条判据（models/20261222_unit_tolerance/CRITERIA.json）全过，并且 1-3、1-4 和 models/20261221_unit_continued/CRITERIA.json 的完全相同，默认模型才换。
   最后一步（unit criteria）被“浮点异常”停掉（退出码 136）时原样重跑那一步：
       PYTHONPATH=. /workspace/envs/worldmodel_torch/bin/python -B -m worldmodel.model.unit criteria configs/unit.json models/20261222_unit_tolerance
   这一轮四条都过了，第 4 步用的是 models/20261222_unit_tolerance。
4  改动 3：闭环跑两遍，MODEL = 第 3 步过了用 models/20261222_unit_tolerance，没过用 models/20261221_unit_continued：
       bash data/20261222_run_scripts/round6/closed_loop_depth.sh 1 MODEL data/20261222_closed_loop_tolerance 12
       bash data/20261222_run_scripts/round6/closed_loop_depth.sh 2 MODEL data/20261222_closed_loop_ahead 12
5  成对比较（判据 5-1、5-2，连同看两个动作那一遍的 2-1、2-2）：
       python -m worldmodel.planner.closed_loop deeper configs/closed_loop_expected.json data/20261222_closed_loop_ahead data/20261222_closed_loop_tolerance data/20261222_closed_loop_ahead/AHEAD_VERSUS.json
各步的日志算完以后放在 data/20261222_run_logs/；模型训练的日志在 models/20261222_unit_tolerance/logs/。
图和例子动画在笔记本上画（动画的脚本同第 53 节）：
       python -m worldmodel.figures.unit_model ahead figures/20261222_look_ahead data/20261221_closed_loop_expected_final data/20261222_closed_loop_tolerance data/20261222_closed_loop_ahead move_130055_model move_130063_model move_130071_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_ahead 20261222_closed_loop_ahead_cases move_130055_model move_130063_model move_130071_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_tolerance 20261222_closed_loop_tolerance_cases move_130071_model move_130079_model
