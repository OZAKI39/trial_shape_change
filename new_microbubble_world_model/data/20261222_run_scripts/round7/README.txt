README 第 55 节（“改动清单（第七轮）：先全局规划，再局部修正”）跑的几步，按次序。模型不重训（models/20261222_unit_tolerance），
不算新的仿真数据；不规划的那一遍就是第 54 节的 data/20261222_closed_loop_tolerance，不重跑。第 1 步在笔记本上，第 2–5 步在租的机器上。

1  笔记本上的两项核对（旧程序 = 这一轮改动之前的 planner/closed_loop.py）：
   不写 plan.global：新程序把 data/20261222_closed_loop_tolerance 的 shape_130055_model、move_130063_model 重算一遍
       （配置用那一遍的 config.json；先 closed_loop tasks 列任务，再对每条任务 closed_loop run），和存着的逐字节比；
       move_130063_model 另用旧程序在笔记本上重算一遍，新、旧两遍逐字节比。
   plan.global = two_stage：四条变形状任务（shape_1300xx_model）在笔记本上各跑一遍，和笔记本上不写 plan.global 的一遍比：
       python data/20261222_run_scripts/round7/same_as_before.py picks 新的文件夹 旧的文件夹 任务 …
   笔记本和租的机器算出的结果不是处处逐字节相同（三对喇叭合成的旋钮在千万分之一的量级上不同，搬运以后仿真就走开了），所以笔记本上
   重算的只和笔记本上重算的比；这一处不同照用户的意见记录在 README 第 55 节，不追究，机器上不另外重算。
2  第一版规划器的闭环，和“变形状任务每一步挑的和不规划时相同”的核对（和机器上不规划的那一遍比，不相同就停）：
       bash data/20261222_run_scripts/round7/closed_loop_global.sh two_stage data/20261222_closed_loop_two_stage 12
       python data/20261222_run_scripts/round7/same_as_before.py picks data/20261222_closed_loop_two_stage data/20261222_closed_loop_tolerance shape_130055_model shape_130063_model shape_130071_model shape_130079_model
3  第二版规划器先单独量一次（长的起点 1 的搬运任务，只排第一份规划；一份规划超过 300 秒就停）：
       bash data/20261222_run_scripts/round7/first_plan.sh data/20261222_search_first_plan move_130071_model
4  第二版规划器的闭环：
       bash data/20261222_run_scripts/round7/closed_loop_global.sh search data/20261222_closed_loop_search 12
5  三遍比较（判据 2-1、6-1、6-2、6-3，默认用哪一版，和只报告的几样数）：
       python -m worldmodel.planner.closed_loop planners configs/closed_loop_expected.json data/20261222_closed_loop_tolerance data/20261222_closed_loop_two_stage data/20261222_closed_loop_search data/20261222_closed_loop_search/PLANNERS.json
6  收尾（第 2 步里 move_130079_model 只剩 1 步时挑了要 2 步的搬运，simulate 出错，这条任务没有结果，第 5 步因此头一次没算出来；用户同意以后
   闭环程序加了“任务剩下的步数装不下的动作不参加挑选”）：上传新的 planner/closed_loop.py，只重做这条任务的最后一次决策，再重做
   第一版那一遍的汇总和第 5 步。脚本是 data/20261222_run_logs/round7/redo.sh（先把头一次的记录另存，删掉那一次的选择文件
   steps/choice_17.json 和 TIMES.json 里它的那一条，再用 closed_loop batch 把这条任务做完）。
各步的日志在 data/20261222_run_logs/round7/（pipeline.log = 第 2–5 步，planners_first_try.log = 第 5 步头一次，redo.log、planners.log = 第 6 步，
move_130079_model_first_try/ = 那条任务头一次的记录）。
图和例子动画在笔记本上画（动画的脚本同第 53 节）：
       python -m worldmodel.figures.unit_model planners figures/20261222_global_plan data/20261222_closed_loop_tolerance data/20261222_closed_loop_two_stage data/20261222_closed_loop_search data/20261222_closed_loop_search/PLANNERS.json move_130055_model move_130063_model move_130071_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_two_stage 20261222_closed_loop_two_stage_cases move_130071_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_search 20261222_closed_loop_search_cases move_130071_model move_130079_model
