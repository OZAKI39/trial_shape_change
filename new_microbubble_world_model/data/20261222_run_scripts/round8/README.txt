README 第 56 节（“改动清单（第八轮）：规划只出状态，连推放进控制”）跑的几步，按次序。模型不重训（models/20261222_unit_tolerance）。
基线（看一个动作、提前量 40 微米）不重跑：就是第 55 节的 data/20261222_closed_loop_two_stage，它是在同一台租的机器上算的。
第 1、2 步在笔记本上（不算新的仿真数据，只把几条任务重算一遍核对程序；第 1 步在租的机器上跑闭环之前又做了一次），第 3、4 步在租的机器上
（一趟连着跑：data/20261222_run_logs/round8/run_b_forks.sh），第 5 步是用户同意以后在租的机器上补跑的第二趟
（data/20261222_run_logs/round8/run_c_d.sh），第 6 步的比较、图和例子动画在笔记本上。

1  改动 1 的核对（不算仿真）：把第 55 节第一版规划器那一遍里 model 的每个决策点的状态交给走表的规则，当前路标和记录的都相同才往下做：
       python -m worldmodel.planner.closed_loop replay data/20261222_closed_loop_two_stage/config.json data/20261222_closed_loop_two_stage data/20261222_closed_loop_running/REPLAY.json
2  笔记本上的几项核对（旧程序 = 这一轮改动之前的 planner/closed_loop.py、planner/fork_states.py；笔记本和租的机器算出的结果不是处处
   逐字节相同，所以笔记本上重算的只和笔记本上重算的比）：
   看两个动作、不写 plan.score：shape_130055_model、shape_130079_model 新、旧程序各算一遍，HISTORY.json、RESULT.json、每一步的选择文件
       逐字节比（python data/20261222_run_scripts/round7/same_as_before.py bytes 新的文件夹 旧的文件夹 任务 …）；
   默认的配置（看一个动作、照路标表走）：move_130063_model 新、旧程序各算一遍，去掉新记的 pointer 以后内容相同；
   plan.score = running、再加 transport.ahead_min_um：move_130063_model 各算一遍，照记录的数把分和提前量重算一遍对一下。
3  看两个动作、每个动作之后都算分、提前量 40 微米的闭环（B）：
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_running 12 2
4  提前量 10、20、30 微米的 144 个分叉和能力表（判据 T1–T4、提前量的下限；先等第 3 步跑完，免得两边抢处理器、每次决策的秒数不能和基线比）：
       bash data/20261222_run_scripts/round8/lead_forks.sh 28
5  提前量按剩余距离自动调的两遍，看一个动作（C）、看两个动作（D）。清单定的是能力表说自动调成立（CAPABILITY.json 的
   auto_lead = holds）才跑，下限取能力表的 ahead_min_um：
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_lead 12 1 下限
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_running_lead 12 2 下限
   这一轮能力表的结论是 does not hold（30 微米一档的落点偏差没过 T3），下限没有定，照清单这两遍先没有跑；把数报给用户以后，
   用户 12-22 同意把它们当作只报告、不改默认的试验各跑一遍，下限用 10（唯一四条判据都过的一档）：
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_lead 12 1 10
       bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_running_lead 12 2 10
6  各遍和基线比（判据 8-1、8-2、8-3，默认用哪一遍，和只报告的几样数；写在前面的算简单的，没跑的那几遍不写）：
       python -m worldmodel.planner.closed_loop compared configs/closed_loop_expected.json data/20261222_closed_loop_two_stage data/20261222_closed_loop_running/COMPARED.json lead=data/20261222_closed_loop_lead running=data/20261222_closed_loop_running running_lead=data/20261222_closed_loop_running_lead
   COMPARED.json 的 default 一项是照清单“默认用哪个”的规矩算出来的（这一轮是 lead）；C、D 是在清单的闸门之外跑的，
   默认的配置没有照它改，等用户定（README 第 56 节）。
各步的日志在 data/20261222_run_logs/round8/。
图和例子动画在笔记本上画（动画的脚本同第 53 节）：
       python -m worldmodel.figures.unit_model capability figures/20261222_state_waypoints data/20261222_lead_forks
       python -m worldmodel.figures.unit_model paths figures/20261222_state_waypoints data/20261222_closed_loop_running/COMPARED.json configs/closed_loop_expected.json move_130071_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_running 20261222_closed_loop_running_cases move_130055_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_lead 20261222_closed_loop_lead_cases move_130071_model move_130079_model
       bash data/20261221_run_scripts/round5/loop_cases.sh models/20261222_unit_tolerance data/20261222_closed_loop_running_lead 20261222_closed_loop_running_lead_cases move_130055_model
