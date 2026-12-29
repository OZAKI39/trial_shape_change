README 第 69 节（用户 2026-12-28 “对第 68 节末尾五件待定事项的答复，和这一轮要做的事”第二部分）：补数据——让模型懂坡。
方案是第 67.7 节的，四条线是第 68.8 节的；这里只写怎么跑。模型多一项输入“自由漂移”（关一步声，这一步团心挪了多少；沿、横两个数，
微米/步），训练和闭环里是同一种量法：都是一步，不是几步的平均（worldmodel/model/data.py 的 free_drift、planner/closed_loop.py）。
默认模型（models/20261222_unit_tolerance）不动；新模型另存 models/20261228_unit_free_drift。4 个考试起点（130055、130063、130071、
130079）的分叉单放一个文件夹，一条不进训练。

状态（2026-12-28）：程序、配置、清单写完并传到了租的机器；先试了 24 条分叉；正式的补数据没有开跑，等用户定。先试里大团的 16 条
用错了起点的那一份（见第 0 步），不进训练。

0  起点用哪一份：130023、130031、130039、130047 这 4 个团有两份存档——data/20261219_large_targets（1 156 个粒子，细）和
   data/20261219_large_targets_coarse_check（289 个粒子，粗）。12-20 以后每一轮造数据和默认模型的训练用的都是粗的那一份，这一轮
   也应当用粗的。configs/slope_forks.json 的 large_a 现在指的还是细的那一份（程序作者写错的，用户 12-28 指出），开跑前要改回粗的、
   重出 lists/FORK_STATES_large_a.json；改不改、什么时候开跑等用户定。
1  出清单（笔记本上；每一套起点一次）：python -m worldmodel.planner.fork_states slopes configs/slope_forks.json SET OUT_JSON
   → data/20261228_free_drift/lists/FORK_STATES_{large_a,large_b,small,exam,pilot_large,pilot_small}.json
       large_a、large_b   12 个进训练的 130 微米起点：每个 4 个坡度 × 43 条 + 平放时偏开的 24 条 = 196 条，共 2 352 条
       small              第 48 节的 96 个起点里的 24 个：每个 2 个坡度 × 25 条，共 1 200 条
       exam               4 个考试用的起点：5°、10° × 43 条，共 344 条（只检验）
2  算分叉（租的机器；大团照规矩打开显卡开关，小团在处理器上）：
       bash data/20261228_run_scripts/free_drift/forks.sh SET WORKERS
   → data/20261228_slope_forks/（进训练的）、data/20261228_slope_forks_exam/（考试起点的）
3  并进训练集、接着训三个种子、算四条判据和第一条线：
       bash data/20261228_run_scripts/free_drift/train.sh
   第一条线不过就到此为止（日志最后一行 LINE_ONE_FAILED），后面的闭环不跑，机器空着也不插别的试验。
4  只读样本就能算的两条线（第一条、第二条）和默认模型的对照：
       python data/20261228_run_scripts/free_drift/lines.py MODEL_DIR DATA_DIR PART OUT_JSON [RANGE_JSON]
   五种动作各自的斜率怎么算、哪些样本算在内，写在 lines.py 开头（跑之前定的）。
5  第三、四条线是闭环（第一条线过了才跑）；配置在那时从第 68 节的排练、考试的配置出，新模型、把量到的自由漂移交给模型。

机时：用户同意约 9–10 小时；先试量到速度以后重估，合计超过 12 小时先停下来问。先试和两次估算记在
data/20261228_free_drift/pilot/PILOT.json（按细的那一份推的 16.8 小时作废；4 个团改用粗的那一份以后估 8.7–10.1 小时，其中粗颗粒
分叉的速度没有在这一轮的设置下量过）。
仿真器：租的机器上那一份在补数据期间不动；开始前的校验和在 data/20261228_free_drift/SIMULATOR_MD5_before.txt（70 个文件），
全部结束时再记一次、按路径逐个比。
