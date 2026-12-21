README 第 52 节（“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”）在租的机器上跑的几步，按次序：

A  整体重训（三块 × 三个种子，判据 1-1 … 1-4）：
       PY=/workspace/envs/worldmodel_torch/bin/python bash tools/retrain_unit.sh models/20261220_unit data/20261220_train_runs_with_new_forks
B  控制器只用一条界线（hazard_max）的闭环（判据 2-1、2-2；脚本是第 51 节的那一个，只换配置和文件夹）：
       bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_expected.json data/20261220_closed_loop_expected 12
C  模型自己挑分叉、接着训练（判据 4-1、4-2）：
       bash data/20261220_run_scripts/round4/train_starts.sh
       bash data/20261220_run_scripts/round4/picked_forks.sh 20
       PY=/workspace/envs/worldmodel_torch/bin/python bash tools/retrain_unit.sh models/20261220_unit_continued data/20261220_train_runs_with_picked_forks models/20261220_unit
D  带参数、不带参数两份配置各跑一遍闭环，成对比较（判据 3-1、3-2）：
       bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_expected.json data/20261220_closed_loop_expected_final 12
       bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_expected_params.json data/20261220_closed_loop_expected_params 12
       python -m worldmodel.planner.closed_loop versus configs/closed_loop_expected_params.json data/20261220_closed_loop_expected_params data/20261220_closed_loop_expected_final data/20261220_closed_loop_expected_params/VERSUS.json
   这两遍用的是接着训练以后采纳的那一版模型：跑之前两份配置的 model_dirs 已经改成那一版（B 那一遍用的配置原样记在它的 CLOSED_LOOP.json 里）。
各步的日志在机器的 /workspace/scratch/round4b_20261220/，算完以后和结果一起拿回来放在各自的文件夹里。
