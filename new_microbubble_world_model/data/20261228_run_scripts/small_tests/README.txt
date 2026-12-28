README 第 65 节（用户 2026-12-28 的清单）在薄片芯片上做的两个小试验，一次只换一样；按次序。默认模型
（models/20261222_unit_tolerance）、18 个候选的含义、模型控制器、默认配置（configs/generator.json、configs/closed_loop_expected.json）
都不动；只跑 model 这一种控制器；考试用的四个起点（130055、130063、130071、130079）的记录不进训练。闭环照规矩打开显卡开关
（run.sh 从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，存成结果文件夹里的 site.json）；成绩只按总数读。

小试验一“只加坡”：芯片的 helmet、配方、模型、控制器全部原样，只把重力方向绕横跨通道的那条轴转 0°、5°、10°（运行配置的
simulation.tilt_deg；浮力多出一个沿通道的分量）。4 个起点 × 3 种任务（稳住 20 步、顺着推力搬 200 微米、逆着推力搬 200 微米）
× 3 个坡度 = 36 条，每条上限 20 步。0° 先做回归：确认考试“往回搬”一组的 move_130055_model 加 tilt_deg = 0 重跑，和第 61 节
那一遍里的同一条逐步比。
小试验二“只换阵列”：平放的芯片，模型和控制器原样，对准点在芯片中心不动，圆片清单换成新阵列（上下两圈各 8 片）。两种开法
各跑一遍第 60 节的 18 条任务：对照 = 配方 + 下圈照抄上圈（designed.setting = "copied_below"），新开法 = 按需要求解（"solved"，
worldmodel/planner/pits.py）。共 36 条。参照是第 61 节打开显卡开关的那一遍（data/20261224_closed_loop_exam_group_gpu，18 条到位 17 条）。

1  做配置（笔记本上；写 configs/closed_loop_slope_{0,5,10}deg.json、closed_loop_slope_regression.json、
   closed_loop_array_{copied_below,solved}_{back,far,across,rounder,move_reshape}.json，共 14 份）：
       python data/20261228_run_scripts/small_tests/make_configs.py
2  笔记本上各试跑一条、只走 3–4 步（确认程序走得通；记录不留）：加坡 5° 的一条、对照开法的一条、按需要求解的一条。
3  在租的机器上跑（清单里写明可以跑；开始前报了估计的机时 40–60 分钟，低于 2 小时的线）。先备份机器上要换的 8 个文件，再上传
   改过的程序、14 份配置、新阵列的圆片清单和这个文件夹，28 个文件逐个核对过和笔记本上的相同（md5）：
       bash data/20261228_run_scripts/small_tests/run.sh 12
   次序：回归（same_steps.py，不同就停）→ 0°、5°、10° 各 12 条（12 条同时做）→ 两种开法同时跑，各自一组接一组（每组 4 条同时做）。
4  记录拉回笔记本（日志里机器的账户名换成 <user>）以后出表、画图：
       python -B data/20261228_run_scripts/small_tests/report.py data/20261228_small_tests models/20261222_unit_tolerance/ERROR_RANGE.json data/20261228_small_tests/SMALL_TESTS.json
       python -m worldmodel.figures.small_tests figures/20261228_small_tests data/20261228_small_tests/SMALL_TESTS.json

跑之前定好的过关线（清单）：小试验一——5° 和 10° 各 12 条里，到位（结束时团心离目标不超过 20 微米）不少于 11 条，没有出事；
小试验二——每种开法 18 条里到位不少于 16 条，没有出事。只报告、不设线的：稳住时每一步团心挪了多少、控制器每一步挑了哪个
候选、模型预测和实际的差落在第 59 节范围里的比例、每个候选被挑中的次数。不过线时不动手改。

结果（12-28，机器上的时刻是 UTC；01:52:30 开始，02:28:32 结束，共 36 分钟；73 条任务都有结果，没有程序报错停下的）：
    回归            和原来的记录每一步相同（5 次决策、10 步；SAME_STEPS.json）
    只加坡  0°      12 条里到位 11 条（稳住 3、顺着 4、逆着 4），没有出事
            5°      到位 8 条（稳住 0、顺着 4、逆着 4），没有出事——没过线
            10°     到位 5 条（稳住 0、顺着 2、逆着 3），没有出事——没过线
    只换阵列 对照   18 条里到位 3 条，15 条出事或被甩——没过线
            按需要求解   到位 16 条，没有出事——过线
            参照    到位 17 条，没有出事
细的数在 data/20261228_small_tests/SMALL_TESTS.json 和 README 第 65 节。

run.log 开头记的 worldmodel/planner/pits.py 的 md5 是上传时的那一份；仓库里的这个文件后来只改了开头的说明（把“轮数怎么定的”
那一段的数换成正式扫描的数），去掉说明以后的程序和机器上跑的那一份相同（逐个语法节点比过）。
