README 第 66 节（用户 2026-12-28 “对第 65 节的答复，和下一步”）：控制器记一个漂移量 b（“模型每一步没算到的那一截”），用它修正
预测、摆声阱（worldmodel/planner/closed_loop.py 末尾“漂移量”；闭环配置里写了 drift 一节才起作用）；先离线重放，对上了再跑闭环。
默认模型（models/20261222_unit_tolerance）、18 个候选、hazard_max、成本、容差、搬运的两步结构都不动；只跑 model 这一种控制器；
考试用的四个起点（130055、130063、130071、130079）的记录不进训练。闭环照规矩打开显卡开关（run.sh 从 configs/site_server.json 抄
一份、加上 "group_solve": "gpu"，存成结果文件夹里的 site.json）；成绩只按总数读。没过线时不换做法，不调 mix、40 微米这些数再跑。

1  离线重放（笔记本上；不跑仿真、不跑模型，只读第 65.5 节三个坡度的记录）：
       python -B data/20261228_run_scripts/drift_tests/replay.py models/20261222_unit_tolerance/ERROR_RANGE.json 0.5 data/20261228_drift_tests/DRIFT_REPLAY.json \
           0=data/20261228_small_tests/slope_0deg 5=data/20261228_small_tests/slope_5deg 10=data/20261228_small_tests/slope_10deg
   落在第 59 节范围里的次数（不带 b → 带 b）：0° 116 → 114（127 次里），5° 94 → 109（121），10° 57 → 98（120）——和用户的数全部相同。
2  “抵住浮力要离阱心多远”的两种算法（第 65.4 节：两边取大的；用户：只看被推的那一边）：
       python -B data/20261228_run_scripts/drift_tests/offset_readings.py configs/vessel_rig.json data/20261228_force_account_solved data/20261228_drift_tests/OFFSET_READINGS.json
3  求解里“竖直斜率为 0”放宽成可设项以后的表（configs/vessel_rig.json 的 traps.vertical_max：芯片的 helmet 0.01，新阵列 0；只是求解）：
       python -m worldmodel.vessel.force_account pits configs/vessel_rig.json SITE_JSON data/20261228_drift_tests/pits_vertical_1pct
       python -m worldmodel.figures.drift_tests pits figures/20261228_drift_tests data/20261228_drift_tests/pits_vertical_1pct/PITS.json data/20261228_force_account_solved/PITS.json
4  做配置（写 configs/closed_loop_drift_slope_{0,5,10}deg.json、closed_loop_drift_slope_{5,10}deg_planned.json、
   closed_loop_drift_exam_{back,far,across,rounder,move_reshape}.json、closed_loop_drift_rehearsal.json、
   closed_loop_drift_rehearsal_planned.json，共 12 份）：
       python data/20261228_run_scripts/drift_tests/make_configs.py
5  笔记本上各试跑一条、只走 4 步（确认程序走得通；记录不留）：斜 10°、规划给初值的稳住一条；排练的一条。
6  在租的机器上跑（清单里写明可以跑；开始前报了估计的机时不到 1 小时，低于 2 小时的线）。先备份机器上要换的 3 个程序，再上传
   改过的程序、12 份配置和这个文件夹的 run.sh，16 个文件逐个核对过和笔记本上的相同（md5）：
       bash data/20261228_run_scripts/drift_tests/run.sh tests 12
   次序：0° 的回归（small_tests/same_steps.py，不同就停）→ 试验一 0°、5° 甲、5° 乙、10° 甲、10° 乙各 12 条（12 条同时做）；
   试验二的五组同时在旁边跑，一组接一组（每组 4 条同时做）。
       bash data/20261228_run_scripts/drift_tests/run.sh rehearsal rehearsal 12        试验三（条件满足了才跑；这一轮没有跑）
7  记录拉回笔记本（日志里机器的账户名换成 <user>）以后出表、画图：
       python -B data/20261228_run_scripts/drift_tests/report.py data/20261228_drift_tests models/20261222_unit_tolerance/ERROR_RANGE.json data/20261228_drift_tests/DRIFT_TESTS.json
       python -m worldmodel.figures.drift_tests tests figures/20261228_drift_tests data/20261228_drift_tests/DRIFT_TESTS.json

跑之前定好的过关线（清单）：试验一——甲（b 初值 0，只靠反馈）、乙（规划给初值，5° 是 5.2、10° 是 10.4 微米/步）各自看，5° 和
10° 各 12 条里到位（结束时团心离目标不超过 20 微米）不少于 11 条，没有出事；0° 不少于 11 条，没有出事。试验二——到位不少于
16 条，没有出事。试验三（试验一里甲或乙过线、并且试验二过线才跑）——到位不少于 10 条，没有出事。

结果（12-28，机器上的时刻是 UTC；11:23:45 开始，11:53:49 结束，共 30 分钟；79 条任务都有结果，没有程序报错停下的）：
    回归              和原来的记录每一步相同（5 次决策、10 步；regression/SAME_STEPS.json）
    试验一  0°  甲    12 条里到位 12 条（稳住 4、顺着 4、逆着 4），没有出事——过线            （第 65 节不带 b：11 条）
            5°  甲    到位 11 条（稳住 3、顺着 4、逆着 4），没有出事——过线                    （不带 b：8 条）
            5°  乙    到位 10 条（稳住 2、顺着 4、逆着 4），没有出事——没过线
            10° 甲    到位 9 条（稳住 2、顺着 4、逆着 3），没有出事——没过线                   （不带 b：5 条）
            10° 乙    到位 9 条（稳住 2、顺着 4、逆着 3），1 条被甩——没过线
    试验二            18 条里到位 18 条，没有出事——过线                                        （参照不带 b：17 条）
    试验三            没有跑（甲、乙都没过线）
卡在“稳住”上：一对的长条坑拉不住团而模型以为拉得住；一对的圆坑偏开团心以后把团拉出去一两倍远，唯一的一条出事就出在它上面。
照清单什么都没有改，等用户定。细的数在 data/20261228_drift_tests/DRIFT_TESTS.json 和 README 第 66 节。
