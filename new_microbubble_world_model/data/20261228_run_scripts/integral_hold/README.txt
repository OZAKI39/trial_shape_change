README 第 67 节（用户 2026-12-28 “对第 66 节的答复，和下一步”）：闭环里“坑摆在哪儿”改两处，两种做法并排比——
    lines（清单里的“丙”）    保持用的候选里只有三对的长条坑（5–8）可以偏开团心，一对的坑和两种圆坑一律过团心；其余同第 66 节的甲
    integral（清单里的“丁”） 再加积分控制：三对的长条坑稳住时摆在“路标 − 偏移量 c”，c 按“团心离路标多远”累加
程序在 worldmodel/planner/closed_loop.py 末尾“漂移量”“积分控制”（闭环配置的 drift.held、drift.integral；不写时和原来逐位相同）。
默认模型（models/20261222_unit_tolerance）、18 个候选、hazard_max、成本、容差、搬运的两步结构、mix 都不动；只跑 model 这一种控制器；
考试用的四个起点（130055、130063、130071、130079）的记录不进训练。闭环照规矩打开显卡开关（run.sh 从 configs/site_server.json 抄
一份、加上 "group_solve": "gpu"，存成结果文件夹里的 site.json）；成绩只按总数读。没过线时不换做法，不调 Ki、mix、40 微米这些数再跑。

1  离线核对（笔记本上；不跑仿真、不跑模型，只读第 66 节甲的三遍记录）：
       python -B data/20261228_run_scripts/integral_hold/pull_readings.py data/20261220_large_test_starts/FORK_STATES.json \
           data/20261228_integral_hold/PULL_READINGS_SECTION66.json 0=data/20261228_drift_tests/slope_0deg 5=data/20261228_drift_tests/slope_5deg 10=data/20261228_drift_tests/slope_10deg
   “坑偏开多远 d、团朝坑走多少”拟的直线（三对的长条坑 1.12 × d − 8.6、1.27 × d − 14.0、1.18 × d − 19.1；一对的长条坑 0.26 × d − 1.4、
   −0.20 × d − 0.2、0.34 × d − 10.5）和朝坑走的动作占比（71、78、51 %；80、10、12 %）——和用户的数全部相同。
2  做配置（写 configs/closed_loop_drift_{lines,integral}_slope_{0,5,10}deg.json、closed_loop_drift_{lines,integral}_exam_{back,far,across,
   rounder,move_reshape}.json、closed_loop_drift_{lines,integral}_rehearsal.json，共 18 份；数在 configs/vessel_rig.json 的 hold_tests）：
       python data/20261228_run_scripts/integral_hold/make_configs.py
3  笔记本上试跑两条、各走几步（确认程序走得通；记录不留）：integral、斜 10°，稳住的一条和逆着推力搬的一条。
4  在租的机器上跑（清单里写明可以跑；开始前估计约 1 小时，低于 2 小时的线）。先备份机器上要换的 2 个程序，再上传改过的程序、
   18 份配置和这个文件夹的 run.sh，连同两条回归要用的 3 个旧文件共 24 个，逐个核对过和笔记本上的相同（md5）：
       bash data/20261228_run_scripts/integral_hold/run.sh tests 12
   次序：两条回归（small_tests/same_steps.py，不同就停）→ 试验一 0°、5°、10° × lines、integral 各 12 条（12 条同时做）；
   试验二两种做法的五组同时在旁边跑，一组接一组（每组 4 条同时做）。
       bash data/20261228_run_scripts/integral_hold/run.sh rehearsal METHOD 12        试验三（条件满足了才跑）
5  记录拉回笔记本（日志里机器的账户名换成 <user>）以后出表、画图：
       python -B data/20261228_run_scripts/integral_hold/report.py data/20261228_integral_hold models/20261222_unit_tolerance/ERROR_RANGE.json data/20261228_integral_hold/HOLD_TESTS.json
       python -B data/20261228_run_scripts/integral_hold/pull_readings.py data/20261220_large_test_starts/FORK_STATES.json data/20261228_integral_hold/PULL_READINGS.json \
           "lines 0=data/20261228_integral_hold/lines/slope_0deg" ...（两种做法 × 三个坡度，名字写成“做法 坡度”）
       python -m worldmodel.figures.integral_hold tests figures/20261228_integral_hold data/20261228_integral_hold/HOLD_TESTS.json data/20261228_integral_hold/PULL_READINGS.json
6  排练里有 3 条任务被闭环已有的检查（长条坑和搬运的候选在团心处的漩涡数超过 0.05 就报错停下）拦停。在笔记本上把这几次决策
   离线复算一遍（仿真器的环境；不跑仿真、不跑模型，不改任何设置；约 7 分钟），再画图：
       python -B data/20261228_run_scripts/integral_hold/swirl_scan.py configs/vessel_rig.json SITE_JSON data/20261228_small_tests/array_solved \
           data/20261228_integral_hold/integral/rehearsal data/20261228_integral_hold/SWIRL_SCAN.json
       python -m worldmodel.figures.integral_hold swirl figures/20261228_integral_hold data/20261228_integral_hold/SWIRL_SCAN.json

跑之前定好的过关线（清单）：试验一——两种做法各自看，0°、5°、10° 各 12 条里到位（团心离目标位置不超过 20 微米）不少于 11 条，
没有出事；逆着推力搬的任务步数上限 40 步，按第 20 步时到没到位来数，另报 40 步的读数。试验二——到位不少于 16 条，没有出事；
不过的那种做法出局。试验三（某一种做法在试验一的 5°、10° 都过线、并且它的试验二也过线才跑；都满足用到位条数多的，一样多用
lines）——到位不少于 10 条，没有出事。

结果（README 第 67 节）：
    离线核对      和用户的数全部相同
    两条回归      每一步相同
    试验一        integral：0°、5°、10° 各到位 11 条，没有出事——都过线。lines：0°、5° 各 11 条（过线），10° 9 条（没过）
    试验二        lines、integral 都是 18 条到位，没有出事——都过线
    试验三        条件只有 integral 满足，用它跑了：12 条里 9 条到位、没有出事，3 条被漩涡数的检查拦停——没过线（10 条）
    离线复算      拦停的 24 个候选重算的漩涡数和闭环当时记的相差不超过 0.0002；零线离 45° 的整数倍 15° 以上时，求解迭代 50 轮
                  解出来的坑一部分漩涡数过线（8 个位置 × 36 个方向里坑底正下方 16 个、40 微米的一圈上 21 个，最大 0.084），20 轮
                  没有（最大 0.014，能做到的最大陡度低 0–2.2 %）
照清单事先说好的读法（试验三不过而前面过：报差在哪，等用户定），什么都没有改：轮数、检查线、Ki、mix、40 微米都没有动。
