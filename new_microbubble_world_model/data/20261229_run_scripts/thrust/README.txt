README 第 70 节（用户 2026-12-29 “这一轮换一个做法”）：不再为新环境逐个加修正，把“换环境”交给模型的两个输入（wall_strength、
自由漂移）和一个从最近几步估这两样的办法。这里只写怎么跑；数和读法在 README 第 70 节。
默认模型（models/20261222_unit_tolerance）不动；新模型另存 models/20261229_unit_free_drift。4 个考试起点（130055、130063、130071、
130079）的分叉单放一个文件夹（data/20261229_thrust_forks_exam），一条不进训练。

0  组合怎么取（笔记本上；planner/thrust.py，设置在 configs/slope_forks.json）
       python -m worldmodel.planner.thrust draw   configs/slope_forks.json data/20261229_thrust_forks/combos          抽推力比、方向、减慢倍数
                                                                         （小一些的团太轻，推力比取不满 0–1：直接抽 sin 坡度，推力比照实反算）
       python -m worldmodel.planner.thrust pull   configs/slope_forks.json SITE_JSON data/20261229_thrust_forks/combos SET [FIRST LAST]
                                                                         每个起点在冻结的团上求浮力和三对长条坑的最大拉力（不跑动力学）
       python -m worldmodel.planner.thrust combos configs/slope_forks.json data/20261229_thrust_forks/combos          换成倾角、up 的方向、wall_strength
       python -m worldmodel.planner.thrust inputs configs/slope_forks.json data/20261229_thrust_forks/combos COUNTS_JSON
                                                                         开跑前的输入核对（INPUT_CHECK.json；ARCHIVES.json 是租的机器上
                                                                         python -m worldmodel.planner.fork_states archives 写的存档的粒子数）
1  出清单（笔记本上）：python -m worldmodel.planner.fork_states slopes configs/slope_forks.json SET COMBOS_JSON OUT_JSON
   → data/20261229_thrust_forks/lists/{large_a,large_b,small,exam}.json；量速度用的头 16 条：fork_states first → pilot_low、pilot_high
2  算分叉（租的机器；大团照规矩打开显卡开关，小团在处理器上）：
       bash data/20261229_run_scripts/thrust/chain.sh WORKERS SET [SET …]      一套接一套（里面调 forks.sh SET WORKERS）
   → data/20261229_thrust_forks/（进训练的）、data/20261229_thrust_forks_exam/（考试起点的）
3  并进训练集、从默认模型接着训三个种子、算四条判据和第一条线：
       bash data/20261229_run_scripts/thrust/train.sh
   第一条线不过就到此为止（日志里是 LINE_ONE_FAILED），后面的都不跑。
4  闭环（第一条线过了才跑；租的机器）：
       bash data/20261229_run_scripts/thrust/loops.sh regression            两条回归（这一轮合到一起的程序和原来的记录逐步比）
       bash data/20261229_run_scripts/thrust/loops.sh lines WORKERS         第三条线 36 条、第四条线的考试 18 条、重标范围用的 8 条，末尾重标范围
       bash data/20261229_run_scripts/thrust/loops.sh route NAME WORKERS    “连着走”：NAME = default（默认模型 + b + 积分控制）或
                                                                         free_drift（新模型 + 积分控制，不带 b；四条线都过才跑）
   配置是 make_configs.py 写的。第三、四条线的数用第 67 节的 data/20261228_run_scripts/integral_hold/report.py 原样来数
   （data/20261229_thrust_loops 的文件夹照它的摆法）；“连着走”用 python -m worldmodel.planner.legs report。
5  只读样本的两样（租的机器，闭环之后——第二条线要用重标后的范围）：
       bash data/20261229_run_scripts/thrust/checks.sh                      第二条线（lines.py … all …）、估计办法的离线检验
                                                                         （python -m worldmodel.planner.estimate offline …）
   第一、二条线每一格怎么算、哪些样本算在内，写在 lines.py 开头（跑之前定的）。
6  笔记本上不花机时的几样：
       bash data/20261229_run_scripts/thrust/wall_scan.sh                   默认模型的位置预测对 wall_strength 的扫描（wall_scan.py 汇总）
       bash data/20261229_run_scripts/thrust/laptop_regression.sh SITE NAME 改过程序以后的回归（和第 69 节在笔记本上留的基线逐步比）
       python data/20261229_run_scripts/thrust/facet_angles.py RIG_JSON OUT_JSON   沿管顶路线相邻三角面法向夹角的分布
       python data/20261229_run_scripts/thrust/records.py COMBOS_JSON TRAIN_FORKS_DIR TRAIN_DATA_DIR EXAM_DIR OUT_JSON
                                                                         每一套分叉怎么结局、用了多久，没正常跑完的逐条，
                                                                         每个组合的自由漂移（RECORDS.json；分叉的记录拉回笔记本以后跑）
       bash data/20261229_run_scripts/thrust/cases.sh                       新模型在 6 条考试起点的分叉上的例子动画
                                                                         （figures/20261229_thrust_cases；用种子 0，带形状小网络和档次头）
