README 第 52 节（“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”）在租的机器上跑的几步，按次序：

A  整体重训（三块 × 三个种子，判据 1-1 … 1-4）：
       PY=/workspace/envs/worldmodel_torch/bin/python bash tools/retrain_unit.sh models/20261220_unit data/20261220_train_runs_with_new_forks
B、C、D（控制器只用一条界线的闭环；模型自己挑分叉、接着训练；带参数、不带参数的成对比较）在第 52 节那一轮没有跑：判据 1-1 没过，停下等了新清单。
它们是第 53 节那一轮过闸以后接着做的，命令和实际用的文件夹见 data/20261221_run_scripts/round5/README.txt 的第 4 步；
用到的脚本仍是这里的 train_starts.sh、picked_forks.sh 和 data/20261220_run_scripts/closed_loop_all.sh。
A 的日志在机器的 /workspace/scratch/round4b_20261220/，算完以后和结果一起拿回来放在模型的文件夹里。
