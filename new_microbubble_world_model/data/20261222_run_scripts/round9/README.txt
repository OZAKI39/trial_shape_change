README 第 57 节（“第九轮（小改动）：自动调提前量定为默认，搬运任务的步数上限放宽到 20 步”）跑的几步，按次序。只改配置、跑一遍闭环；
模型（models/20261222_unit_tolerance）和程序都不动。配置的两处改动在 configs/closed_loop_expected.json：transport.ahead_min_um = 10，
tasks.move.steps 12 → 20。

1  不花仿真时间的核对（笔记本上）：照闭环脚本的写法做出这一遍要用的配置，和第 56 节提前量自动调的那一遍（data/20261222_closed_loop_lead/config.json）
   比，除了 tasks.move.steps 和几段说明文字以外逐项相同。
2  用新的默认配置跑一遍闭环（16 条任务；在租的机器上，和第 56 节的几遍同一台）。脚本用第 56 节的那一个，给的往前看一个动作、提前量的
   下限 10 都是默认配置里已有的值，所以这一遍用的配置（OUT/config.json）就是默认配置本身：
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_lead_20_steps 12 1 10
3  和第 56 节提前量自动调的那一遍比，并出要报的数（model 的 8 条里除 move_130071_model 以外的 7 条应逐步相同，move_130071_model 的前 12 步
   应相同；有不同时退出码是 1，先停下来报告）：
       python data/20261222_run_scripts/round9/against_lead.py data/20261222_closed_loop_lead_20_steps data/20261222_closed_loop_lead data/20261222_closed_loop_lead_20_steps/STEPS.json
跑之前定好的规矩（清单）：model 的 8 条都到位、没有出事，这一轮结束；不然不自己加改动，报告卡在哪里，交回用户定。
A、B、D 不重跑，旧规则（上限 12 步）下的数引用第 56 节。日志在 data/20261222_run_logs/round9/。
第 2、3 步头一回跑出来的结果（12-22）：核对通过；可是 20 步的上限没有起作用——四个检验起点的存档里动作表只有“压实的几步 + 12 步”那么长
（configs/large_targets.json 的 steps_after_fork = 12），move_130071_model 和 move_130071_hand 走完第 12 步以后没有候选，任务结束。
到位 7 条、没有出事；照规矩没有自己加改动，报给了用户。

用户同意以后改了一处程序（datagen/generate.py 的 lengthen，planner/closed_loop.py 的 simulate 在从起点分出运行时调用）：动作表和旋钮表加长到
“压实的几步 + 任务的步数上限”步，起点的存档不动。然后：
4  笔记本上的核对：加长的函数在两个起点的存档上试（原有的行不变、多出来的行 = 最后一行、够长时不动）；用新程序、新的默认配置做两条任务——
   move_130063_model 的 run/trajectory.npz、run/samples.npz 和第八轮笔记本上那一遍逐字节相同（表从 15 行变成 23 行，原有的部分相同），
   move_130071_model 走过了第 12 步。笔记本和租的机器算出的结果不是逐字节相同，所以和第 56 节的比较在第 5 步、机器上做。
5  在租的机器上把闭环重跑一遍，再和第 56 节提前量自动调的那一遍比（同第 3 步；run/knobs.npz 这一份因为表加长了，只比旧文件有的那一段）：
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_lead_20_steps_lengthened 12 1 10
       python data/20261222_run_scripts/round9/against_lead.py data/20261222_closed_loop_lead_20_steps_lengthened data/20261222_closed_loop_lead data/20261222_closed_loop_lead_20_steps_lengthened/STEPS.json
第 5 步跑出来的结果（12-22）：核对通过（7 条和第 56 节的那一遍逐步相同，move_130071_model 的前 12 步相同）；model 的 8 条全部到位、没有出事，
20 步以内到位 8 条、12 步以内 7 条；move_130071_model 第 12 步以后挑了一步线形三对（5 号）修形状，第 13 步到位。照规矩这一轮结束。
例子动画（笔记本上；一个起点一次只能画一条任务，后画的一条会把 cases/runs 里同一个起点的链接换掉，所以两条分两次画、画到两个文件夹）：
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_lead_20_steps_lengthened 20261222_closed_loop_lead_20_steps_hand_cases move_130071_hand
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_lead_20_steps_lengthened 20261222_closed_loop_lead_20_steps_cases move_130071_model
