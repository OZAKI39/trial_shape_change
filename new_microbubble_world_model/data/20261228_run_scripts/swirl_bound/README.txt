README 第 68 节（用户 2026-12-28 “对第 67 节的答复，和下一步”）：只改两处——
    改动一  求解里加“漩涡数的要求”（worldmodel/planner/pits.py；只对长条的坑）：对准平面上以坑底的正对处为中心的 17 个点
            （中心 1 个，半径 20、40 微米的两圈各 8 个）上，“沿零线方向的声压斜率”不超过 swirl_max × 坑的陡度，swirl_max = 0.015
            （configs/vessel_rig.json 的 traps.swirl_max.new_array；闭环配置的 run_changes.designed.solve.swirl_max）
    改动二  闭环的漩涡检查从“报错、整条任务停下”改成“只挡掉过线的候选”（worldmodel/planner/closed_loop.py；闭环配置的
            candidates.swirl_blocks）
两项都是可以不写的；不写时和原来逐位相同。求解的轮数 50、漩涡的检查线 0.05、默认模型（models/20261222_unit_tolerance）、18 个候选、
hazard_max、成本、容差、b（mix = 0.5）、积分控制（Ki = 0.5、40 微米）都不动；只跑 model 这一种控制器；考试用的四个起点（130055、
130063、130071、130079）的记录不进训练。闭环照规矩打开显卡开关（run.sh 从 configs/site_server.json 抄一份、加上
"group_solve": "gpu"，存成结果文件夹里的 site.json）；成绩只按总数读。没过线时不换做法，不调 swirl_max、轮数、检查线、Ki、mix、
40 微米这些数再跑。

1  离线核对（笔记本上，仿真器的环境；不跑仿真、不跑模型；12 个进程、线性代数库各用一个线程时约 80 秒）：
       OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B data/20261228_run_scripts/swirl_bound/swirl_check.py \
           configs/vessel_rig.json SITE_JSON data/20261228_integral_hold/integral/rehearsal data/20261228_integral_hold/SWIRL_SCAN.json \
           data/20261228_swirl_bound/SWIRL_CHECK.json 12
   照第 67.6 节的同一套扫描（新阵列，长条的坑解到能做到的最大陡度；36 个零线方向 × 8 个位置 = 288 个坑，加上排练里被拦停的三次
   决策上长条坑的 24 个候选），每个坑解两遍：现在的求解，和带 swirl_max 的。另照用户试算的设置（上限只管坑底周围那一圈，坑底在
   对准点正上方 30 微米；0、20、50 轮）重算一遍，供对照。
       python -m worldmodel.figures.swirl_bound check figures/20261228_swirl_bound data/20261228_swirl_bound/SWIRL_CHECK.json
2  做配置（写 configs/closed_loop_swirl_bound_rehearsal.json、closed_loop_swirl_bound_exam_{back,far,across,rounder,move_reshape}.json、
   closed_loop_swirl_bound_plain_exam_{同样五组}.json，共 11 份；数在 configs/vessel_rig.json 的 traps.swirl_max、swirl_tests、hold_tests）：
       python data/20261228_run_scripts/swirl_bound/make_configs.py
3  笔记本上试跑一条、走一次决策（确认程序走得通；记录不留）：排练的配置，起点 130079 顺着推力搬的一条。
4  在租的机器上跑（清单里写明可以跑；开始前估计 15–25 分钟，低于 2 小时的线）。先备份机器上要换的 2 个程序，再上传改过的 2 个
   程序、11 份配置和这个文件夹的 4 个脚本，共 17 个，逐个核对过和笔记本上的相同（md5）：
       bash data/20261228_run_scripts/swirl_bound/run.sh tests 12
   次序：两条回归（small_tests/same_steps.py，不同就停）→ 试验一“排练，重跑”12 条同时做；试验二“新阵列上平放的考试”的五组同时
   在旁边跑，一组接一组（每组 4 条同时做）。
       bash data/20261228_run_scripts/swirl_bound/run.sh plain_exam        试验二不过时才跑（不带 b、不带积分控制的 18 条）
5  记录拉回笔记本（日志里机器的账户名换成 <user>）以后出表、画图：
       python -B data/20261228_run_scripts/swirl_bound/report.py data/20261228_swirl_bound models/20261222_unit_tolerance/ERROR_RANGE.json data/20261228_swirl_bound/SWIRL_TESTS.json
       python -m worldmodel.figures.swirl_bound tests figures/20261228_swirl_bound data/20261228_swirl_bound/SWIRL_TESTS.json

跑之前定好的过关线（清单）：离线核对——288 个坑的漩涡数在坑底正对处和 40 微米的一圈上最大都不超过 0.03；能做到的最大陡度和现在的
50 轮比降低不超过 2 %；两条都过才跑闭环。试验一——12 条里到位（团心离目标位置不超过 20 微米；逆着推力搬的按第 20 步数）不少于
10 条，没有出事，12 条都跑到底、没有报错停下的。试验二——18 条里到位（位置和形状都在容差以内）不少于 16 条，没有出事。

结果（README 第 68 节）：
    求解、控制的回归  两项都不写时：84 个坑逐位相同；被拦停的三次决策照旧报错、数相同。写了 swirl_blocks：只挡候选，任务继续
    离线核对        漩涡数最大：坑底正对处 0.024、40 微米的一圈上 0.029（线 0.03；现在的求解是 0.079、0.084，过 0.05 的 16、21 个）；
                    24 个候选最大 0.019。能做到的最大陡度降得最多的坑降了 0.04 %（线 2 %）。两条线都过
    用户的设置      现在的求解 50 轮、20 轮：最大的都是 5°、50°、95°、140° 四个方向（0.050）；带要求 0.008、0.007；陡度没有降——
                    和用户的数对上。漩涡出现在哪些方向取决于声压上限管着哪些点
    两条闭环回归    每一步相同
    试验一          12 条里 11 条到位，没有出事，12 条都跑到底——过线。没到位的一条是起点 130063 稳住（结束时离目标 47 微米）
    试验二          18 条到位，没有出事——过线。所以 plain_exam 没有跑
    漩涡检查        排练 145 次决策、考试 133 次决策，压、搬两族的候选漩涡数最大 0.024、0.023；没有一个候选被挡掉
照清单事先说好的读法（试验一、二都过线）：带积分控制的做法（integral，清单里的“丁”）定为有坡时的默认，记在
configs/vessel_rig.json 的 closed_loop.on_slopes；进血管前的清单和补数据方案的答复写在 README 第 68.7、68.8 节，都没有开跑。
