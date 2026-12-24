README 第 61 节（小测试“量一量把仿真器的计算搬到显卡上值不值得”）跑的几步，按次序。只计时、只试一小块：
configs/generator.json 没有改，没有重造起点或样本，没有重训，接触步没有动。

用的起点和动作：data/20261220_large_train_starts 的 130087（圆的）、130119（长的），各 289 个粒子、18,500 个泡，从分叉那一步出发；
线形三对（候选 5）和搬运的第一步（候选 24），各算 200 个小步；单线程（四个线程数的环境变量都设成 1，同闭环）。

改了的程序（都是一个默认不用的开关，不用时和以前逐位相同，四个例子比过）：
    仿真器 microbubble/_warp_groups.py（新）、microbubble/gpu.py（加 GPUGroupSolve）、microbubble/bubble_response.py（GroupedResponse 加 device）
    本工程 worldmodel/datagen/simulate.py（运行的 simulation 里或站点设置里认 group_solve: "gpu"；从存档接着算的运行，比如闭环，
           要写在站点设置里——写进 simulation 会让存档对不上）

1  第 1 步的脚本和设置：time_substeps.py + configs/substep_timing.json。一格 = 起点 × 候选 × 设置。三种设置：
       reuse_on   原样（configs/generator.json 的 simulation；coupling_reuse 12-15 起本来就开着）
       reuse_off  只关掉 coupling_reuse
       group_gpu  只打开 group_solve: "gpu"
2  第 2 步的脚本和设置：time_group_solve.py + configs/group_solve_timing.json。搬的一块是“每组泡组内联立解一次”
   （清单预计的是查振动表；量出来查表只占一成、组内联立占近六成，报给用户以后改成搬这一块）。
   处理器版 = 仿真器现在的写法；显卡版 rows = gpu.GPUGroupSolve；显卡版 one_thread = 最直接的写法，只当对照。
   泡数四档 4,000、10,000、18,500、40,000（按起点的组循环取够数）；每一遍都把输入传上去、把结果传回来。
3  在租的机器上跑（用户同意以后；传上去的是这个文件夹、两份设置、simulate.py 和仿真器的三个文件，两边 md5 相同）：
       bash data/20261224_run_scripts/gpu_small_test/run.sh
   五段：单独一份量小步；12 份同时（原样）；12 份同时（组内联立在显卡上）；单独一份量这一块；12 份同时量这一块。
4  结果拉回笔记本以后出表（data/20261224_gpu_small_test/REPORT.json，并打印两张表）：
       python -B data/20261224_run_scripts/gpu_small_test/report.py data/20261224_gpu_small_test

跑之前定好的读法（清单）：三个推算的倍数里，(3)“除接触以外全部不花时间”不到 2 倍，这条路对现在这个大小的团就此关掉；
(2)“每个泡各算各的那些块都按同样的倍数加速”不小于 2 倍，值得考虑完整地搬，报给用户定；两者之间照实报告。

结果（12-24；机器是 32 核 + 一块 RTX 4090，跑之前空闲）：15:10:08–15:21:10 UTC 跑完（11 分 2 秒），五段都正常结束。
    一个小步（力 + 接触，单独一份原样）75.5 毫秒：组内联立 43.4（58 %）、接触 16.8（22 %）、查振动表 7.5（10 %）、
        粒子两两之间的力 2.5（3 %）、粒子之间的联立方程 2.8（4 %）、粒子间水流 1.6（2 %）、声场 0.7（1 %）。
    关掉 coupling_reuse：79.7 毫秒（慢 5.5 %）。
    12 份同时：每份 117.9 毫秒（是单独一份的 1.56 倍）。
    这一块在 18,500 个泡上：处理器 41.9 毫秒，显卡 rows 5.39 毫秒（7.8 倍），one_thread 86.3 毫秒（比处理器慢）；
        显卡版和处理器版的结果相对差最大 9.5e-16。12 份同时一刻不停地用同一块显卡时 rows 65.4 毫秒，和处理器的 66.8 毫秒一样。
    三个推算的倍数：(1) 2.00；(2) 2.68；(3) 4.50。照读法：(2) 不小于 2，值得考虑完整地搬，报给用户定。
    开关打开以后实测：单独一份 75.5 → 37.7 毫秒（2.00 倍）；12 份同时 117.9 → 69.2 毫秒（1.71 倍）。
    200 个小步以后粒子位置和原样比：线形三对的一步最多差 1e-6 纳米（关 coupling_reuse、开显卡开关都是）；
        搬运的第一步（粒子挪 66–72 微米）130087 上关 coupling_reuse 差到 3,110 纳米、开显卡开关差到 358 纳米，
        130119 上是 3.95、3.31 纳米——这一步里舍入大小的差每 40 个小步涨十倍左右。
日志在 data/20261224_run_logs/gpu_small_test/run.log 和 data/20261224_gpu_small_test/logs/。跑完以后没有改任何默认设置。

用户看过上面的结果以后同意再做一件事：把开关放进闭环验一次（第 60 节确认考试的 36 条任务原样重跑，只多打开开关）。
5  笔记本上先试一条任务的头一步（站点设置里加 group_solve: "gpu"）：从起点的存档接着算、只多算了这一步，RUN.json 的 site 里记着开关。
6  在租的机器上跑（传上去的是 simulate.py 和下面这个脚本；closed_loop.py、generate.py、五份配置和第 60 节跑的时候 md5 相同）：
       bash data/20261224_run_scripts/gpu_small_test/closed_loop_exam_group_gpu.sh 12
   脚本从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，写成结果文件夹里的 site.json；结果在
   data/20261224_closed_loop_exam_group_gpu/<组名>，原来的 data/20261223_closed_loop_exam 不动。
7  记录拉回笔记本以后：把第 60 节那份跑之前的核对抄过来（report.py 要读），出这一遍的汇总表，再把两遍逐条比：
       cp data/20261223_closed_loop_exam/FIRST_DECISION.json data/20261224_closed_loop_exam_group_gpu/
       python -B data/20261223_run_scripts/round11/report.py data/20261224_closed_loop_exam_group_gpu models/20261222_unit_tolerance/ERROR_RANGE.json data/20261224_closed_loop_exam_group_gpu/EXAM.json
       python -B data/20261224_run_scripts/gpu_small_test/compare_exam.py data/20261223_closed_loop_exam data/20261224_closed_loop_exam_group_gpu data/20261224_closed_loop_exam_group_gpu/COMPARED.json
结果（12-24）：16:50:08–17:08:00 UTC 跑完（17 分 52 秒；原来的一遍 30 分 4 秒，快 1.68 倍），36 条都正常结束。
    模型 18 条：到位 17 条、没有出事（原来也是 17 条、没有出事，没到的是同一条）；手工规则 18 条：到位 17 条（原来 18 条），没有出事。
    每步旋钮 20.2 → 11.6 秒（1.74 倍）；仿真器里每个小步 93.4 → 50.5 毫秒（1.85 倍）；两遍都走了 452 步旋钮。
    36 条里每次决策挑的候选两遍全相同的只有 10 条：头一个动作以后团就有零点几到两三微米的差，三个动作以后差到十几微米，
    挑的候选从第 4、5 次决策起不同。手工规则少到位的那一条是圆 2 的“搬过去再拉长”（模型两遍都没到的同一道题）。
日志在 data/20261224_run_logs/gpu_small_test/run_exam_group_gpu.log。跑完以后没有改任何默认设置；用不用等用户定。
