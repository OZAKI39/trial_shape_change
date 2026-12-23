README 第 60 节（“第十一轮：冻结配置的确认考试”）跑的几步，按次序。模型（models/20261222_unit_tolerance）、18 个候选、控制器都不动；
程序只改了 planner/closed_loop.py 的 tasks()（配置的 tasks 里加了几项可以不写的：kinds、seeds、move.across_um、move.round_change_ln、
move.long_change_ln；不写时和原来逐字相同）。五组题：back ① 往回搬、far ② 搬得更远、across ③ 横着挪、rounder ④ 长团变圆、
move_reshape ⑤ 搬过去再变形；四个起点是 data/20261220_large_test_starts 的四个；hand、model 两种控制器，一共 36 条任务。

1  做五份配置（笔记本上；和 configs/closed_loop_expected.json 只差 tasks、criteria 两节）：
       python data/20261223_run_scripts/round11/make_configs.py
2  跑之前的三项核对（笔记本上，都不跑仿真；清单定的是对不上就先停下来报告）：
   一  回归：用改过的 tasks() 加原来的 configs/closed_loop_expected.json 重列任务，16 份 TASK.json 和
       data/20261222_closed_loop_lead_20_steps_lengthened/tasks/*/TASK.json 逐字节比；
   二  列出五组的任务（每组一条命令），目标的数和清单里的比：
           python -m worldmodel.planner.closed_loop tasks configs/closed_loop_exam_<组名>.json data/20261220_large_test_starts/FORK_STATES.json data/20261223_closed_loop_exam/<组名>
   三  第一次决策该挑哪个候选，和清单里的比：
           python data/20261223_run_scripts/round11/first_decision.py data/20261222_closed_loop_lead_20_steps_lengthened data/20261223_closed_loop_exam data/20261223_closed_loop_exam/FIRST_DECISION.json
3  在租的机器上跑（用户同意以后；传上去的是 closed_loop.py、五份配置和这个文件夹；12 条任务同时做，五组一组接一组）：
       bash data/20261223_run_scripts/round11/closed_loop_exam.sh 12
4  记录拉回笔记本以后出表（data/20261223_closed_loop_exam/EXAM.json）和图：
       python data/20261223_run_scripts/round11/report.py data/20261223_closed_loop_exam models/20261222_unit_tolerance/ERROR_RANGE.json data/20261223_closed_loop_exam/EXAM.json
       python -m worldmodel.figures.unit_model exam figures/20261223_confirmation_exam data/20261223_closed_loop_exam
跑之前定好的规矩（清单）：只看 model 的 18 条，出事 0 条、到位不少于 15 条；不过的题照原样记下来，当作这套方法目前的边界，
不为了过而改任何东西；不重跑原来的 8 道题，不加候选，不改容差，不做别的对照。
结果（12-23）：三项核对全部对上；机器上 19:17:19–19:47:23 UTC 跑完（30 分 4 秒）；model 的 18 条到位 17 条、没有出事，两条线都过；
没到位的是 move_reshape 的 move_130063_model（步数用完：位置在圈里，形状差 −0.454）；hand 的 18 条都到位。日志在
data/20261223_run_logs/round11/run_exam.log。跑完以后没有调任何东西。
