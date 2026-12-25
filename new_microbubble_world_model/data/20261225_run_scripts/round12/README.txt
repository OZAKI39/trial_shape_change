README 第 62 节（“第 12 轮改动清单：补偏离中心的闭环数据（固定显卡开关，成绩只看总数）”）跑的几步，按次序。默认模型
（models/20261222_unit_tolerance）、18 个候选、手工规则、模型控制器、路标表、打分都不动；考试用的四个起点（130055、130063、
130071、130079）的记录一条都不进训练。两条规矩：A 这一轮的闭环一律在站点设置里写 "group_solve": "gpu"（脚本从
configs/site_server.json 抄一份、加上这一行，存成结果文件夹里的 site.json；默认的设置文件不改）；B 成绩只按一批任务的总数读
（到位条数和它的 95 % Wilson 区间、出事条数、总步数），不从单条任务下结论。

1  做收数据的配置（笔记本上；8 个进训练的大团起点 × 20 个随机目标 × hand、model、model_explore = 480 条搬运任务）：
       python data/20261225_run_scripts/round12/make_config.py
2  跑之前在笔记本上的核对（都不在机器上算；八项，写在 README 第 62 节“跑之前在笔记本上的核对”）。
3  在租的机器上跑（用户同意以后；12 条任务同时做）。先试跑 24 条，五项核对都对了再跑其余的：
       bash data/20261225_run_scripts/round12/collect_data.sh 12 pilot
       python data/20261225_run_scripts/round12/check_pilot.py data/20261225_closed_loop_off_centre data/20261225_closed_loop_off_centre/PILOT_CHECK.json
       bash data/20261225_run_scripts/round12/collect_data.sh 12 rest
4  并进训练集、从默认模型接着训三个种子、两个模型各把第 60 节的记录重答一遍（机器上）：
       bash data/20261225_run_scripts/round12/train.sh
   里面的 same_earlier_rows.py 核对原有的行逐个数没变、考试用的四个起点一行都没有。
   四条判据（unit criteria）在机器上以“浮点异常”退出（13 次都是，死在 worldmodel/model/data.py 的 knob_numbers 那一句），改在笔记本上算：
       python -m worldmodel.model.unit criteria configs/unit.json models/20261225_unit_off_centre
   （笔记本上的样本文件夹里要有 data/20261225_train_runs_with_closed_loop/runs/run_000000 这一个链接，读音调表用。）
5  新模型打开显卡开关重跑 26 条模型任务，再照第 59 节的方法给新模型标误差范围（机器上）：
       bash data/20261225_run_scripts/round12/closed_loop_new_model.sh 12
6  “还差几步”的离线检查（笔记本上，仿真器的环境里有 scikit-learn）：
       python -m worldmodel.planner.steps_to_go configs/steps_to_go.json data/20261225_off_centre_checks/STEPS_TO_GO.json
7  记录拉回笔记本以后出表、画图：
       python data/20261225_run_scripts/round12/report.py data/20261225_off_centre_checks/REPORT.json
       python -m worldmodel.figures.off_centre data  figures/20261225_off_centre data/20261225_off_centre_checks/REPORT.json data/20261225_closed_loop_off_centre data/20261225_train_runs_with_closed_loop
       python -m worldmodel.figures.off_centre model figures/20261225_off_centre data/20261225_off_centre_checks/REPORT.json data/20261225_off_centre_checks
       python -m worldmodel.figures.off_centre steps figures/20261225_off_centre data/20261225_off_centre_checks/STEPS_TO_GO.json
8  过关线 12-2 没过以后多查的一件事（笔记本上）：两个模型各把 480 条收数据的任务里执行过的动作重答一遍，再比强的线形声阱的步：
       python -m worldmodel.planner.closed_loop retold data/20261225_off_centre_checks/model_dirs_off_centre.json data/20261225_closed_loop_off_centre data/20261225_off_centre_checks/retold_off_centre_collected.json
       python -m worldmodel.planner.closed_loop retold data/20261225_off_centre_checks/model_dirs_default.json data/20261225_closed_loop_off_centre data/20261225_off_centre_checks/retold_default_collected.json
       python data/20261225_run_scripts/round12/told_on_collected.py data/20261225_off_centre_checks data/20261225_off_centre_checks/TOLD_ON_COLLECTED.json
9  新模型的六个闭环例子动画（笔记本上；六组题各一条）：
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261225_unit_off_centre data/20261225_closed_loop_off_centre_model/<组名> 20261225_off_centre_cases/<组名> <任务名>

跑之前定好的过关线（清单）：12-1 新模型原来的四条判据全过；12-2 偏离中心的 13 步强拉长上新模型预测的沿通道漂移平均不小于
2.5 微米；12-3 实测的误差范围盖住多少，只报告；12-4 新模型在 26 条模型任务上出事 0 条、到位不少于 24 条。12-2 不过就照原样
报告，这一轮不改结构。“还差几步”：第一次决策 16 / 16 并且排序相关不低于 0.85 才考虑下一轮放进闭环试，否则只记录。

结果（12-25，机器上的时刻是 UTC）：
  试跑 24 条 11:13:41–11:21:44（8 分 3 秒），五项核对都对；其余 456 条 11:23:24–13:45:16（2 小时 21 分 52 秒）。
  480 条：hand 到位 159 / 160（96.5–99.9 %）、2,247 步；model 159 / 160（96.5–99.9 %）、1,930 步，两者分不清；
          model_explore 152 / 160（90.4–97.4 %）、2,334 步，随机挑的决策 265 / 1,313（20.2 %）；三种都没有出事。
          6 条任务（起点 130143 的第 06、08 个目标 × 三种控制器）一步没走就到位，没有运行记录。
  新数据里强的线形声阱的漂移对离中心位置的斜率 0.014（293 步）；清单里的 0.020 是确认考试的 42 步。
  并进训练集 + 接着训 13:47:31–15:09:44（1 小时 22 分 13 秒）：474 条运行的 6,511 步并进去，原有的行没变，考试起点 0 行。
  新模型的 26 条闭环 15:15:09–15:30:30（15 分 21 秒）。
  12-1 过（四条判据全过，笔记本上算的）；12-2 没过（新模型 −0.2 微米，默认模型 +0.1，实测 +5.0）；
  12-3 新模型的范围：搬运 24.0 微米、其余动作 10.3 微米；12-4 过（到位 25 / 26，出事 0，258 步；默认模型也是 25 / 26）。
  多查的那件事：新模型在自己训练过的 186 步偏离中心的强的线形声阱上，说的往外漂平均 +0.3 微米，量到的是 +2.8 微米。
  “还差几步”：平均差 2.83 步；排序相关 0.73（手写打分 0.59）；第一次决策 15 / 16；强拉长的两项 4 / 7、11 / 20；两条线都没到，只记录。
  默认模型和各份默认配置都没有换。日志在 data/20261225_run_logs/round12/。
