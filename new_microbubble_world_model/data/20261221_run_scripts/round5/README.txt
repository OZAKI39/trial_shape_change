README 第 53 节（“改动清单（第五轮）：让模型在按下之前认出大团上的危险”）在租的机器上跑的几步，按次序。每一级做完都看同一张判据表
（OUT_DIR/CRITERIA.json 的 all_passed）：四条全过就是过闸，后面的台阶不做，直接到第 4 步。

1  台阶一第一试：从 models/20261220_unit 出发，大团样本在“失败”一项里加权，只训失败出口的两层（12 遍，学习率三分之一，留最后一遍）；
   每个种子训完先核对别的出口逐位不变，形状小网络和档次头沿用上一版的：
       PY=/workspace/envs/worldmodel_torch/bin/python ONLY=failure bash tools/retrain_unit.sh models/20261221_unit_failure_outlet data/20261220_train_runs_with_new_forks models/20261220_unit
2  台阶一第二试（第一试没过闸时）：同样的加权，整个模型 B 接着训，形状小网络和档次头重训：
       PY=/workspace/envs/worldmodel_torch/bin/python bash tools/retrain_unit.sh models/20261221_unit_weighted data/20261220_train_runs_with_new_forks models/20261220_unit
3  台阶二（第二试也没过闸时）：造 8 个新的 130 微米起点，算 608 个分叉，仍从 models/20261220_unit 出发加权接着训：
       bash data/20261220_run_scripts/round4/train_starts.sh
       bash data/20261221_run_scripts/round5/two_step_forks.sh 20
       PY=/workspace/envs/worldmodel_torch/bin/python bash tools/retrain_unit.sh models/20261221_unit_two_step data/20261221_train_runs_with_two_step_forks models/20261220_unit
4  第四轮剩下的 B、C、D（过不过闸都做；这一轮台阶二四条全过 = 过闸，走清单“两条路”里过闸的那一路：候选全部放开，两份闭环配置里没有
   candidates.allowed，模型自己挑分叉的池子也是全部候选）。8 个新起点第 3 步已经造好，不再造；算过的分叉不重复算
   （configs/pick_forks.json 的 computed_data = data/20261221_train_runs_with_two_step_forks，C 的训练数据在它上面再加模型挑的 64 个分叉）。
   C 里接着训和这一轮一样：加权、定长、留最后一遍（configs/unit.json 的 continue）。
   B  控制器只用一条界线（hazard_max）的闭环（判据 2-1、2-2）。两份闭环配置（configs/closed_loop_expected.json、
      configs/closed_loop_expected_params.json）的 model_dirs = models/20261221_unit_two_step：
          bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_expected.json data/20261221_closed_loop_expected 12
   C  模型自己挑分叉、接着训练（判据 4-1、4-2）：
          bash data/20261220_run_scripts/round4/picked_forks.sh 20
          PY=/workspace/envs/worldmodel_torch/bin/python bash tools/retrain_unit.sh models/20261221_unit_continued data/20261221_train_runs_with_picked_forks models/20261221_unit_two_step
   D  带参数、不带参数两份配置各跑一遍闭环，成对比较（判据 3-1、3-2）：
          bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_expected.json data/20261221_closed_loop_expected_final 12
          bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_expected_params.json data/20261221_closed_loop_expected_params 12
          python -m worldmodel.planner.closed_loop versus configs/closed_loop_expected_params.json data/20261221_closed_loop_expected_params data/20261221_closed_loop_expected_final data/20261221_closed_loop_expected_params/VERSUS.json
      这两遍用的是 C 以后采纳的那一版模型：跑之前两份配置的 model_dirs 改成那一版（每一遍用的配置原样记在它的 CLOSED_LOOP.json 里）。
各步的日志在机器的 /workspace/scratch/round5_20261221/（train_starts.sh 的在 /workspace/scratch/round4b_20261220/），算完以后拿回来放在
data/20261221_run_logs/（train_starts.sh 的在它的 train_starts/ 里）；每一版模型训练的日志在那一版的 logs/ 里。
例子动画在笔记本上画：model_cases.sh（没见过的大团起点上的六个分叉）、loop_cases.sh（闭环里的几条任务），用法见各自开头。
