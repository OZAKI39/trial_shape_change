README 第 69 节（用户 2026-12-28 “对第 68 节末尾五件待定事项的答复，和这一轮要做的事”第三部分第 4 项、第四部分）：把“稳住 → 连着搬
几个路标 → 稳住”写成一条闭环任务（worldmodel/planner/legs.py、closed_loop.py），和在斜着的芯片上的“连着走”试验。

规矩（都是用户定的起点）：漂移量 b 整条任务不清零；积分控制的偏移量 c 每换一个要去的点清零；搬运的步数按整段路算总数
（路标个数 × steps_per_waypoint）；路标到了就换下一个。换路标的规则（程序作者的做法，理由写在 legs.py 开头和 README 第 69 节）：
稳住的一段走满它的步数就换；搬运的一段，团心进了当前路标 20 微米的圈就换；中间的路标另加一条“沿前进方向已经过了它”也换；
后面紧跟着稳住的那个路标只认 20 微米的圈。

1  做配置（数在 configs/vessel_rig.json 的 route_tests）：
       python data/20261228_run_scripts/legs_in_a_row/make_configs.py
   configs/closed_loop_route_10deg.json   试验本身：薄片芯片、新阵列、helmet 和画面跟着团走、按需要求解（swirl_max 0.015）、漩涡检查
                                          只挡候选、b + 积分控制、斜 10°；4 个考试起点 × 顺着推力、逆着推力 = 8 条；每条：稳住 20 步
                                          → 连着搬 5 个路标（每 0.2 毫米一个）→ 稳住 20 步，搬运最多 100 步；默认模型
   configs/closed_loop_route_trial.json   笔记本上试走的两条（起点 130055，往前、往回各一条；稳住 4 步、2 个路标）
2  笔记本上试走（只看程序走不走得通、记录全不全，不算成绩；两条同时跑 15 分钟）：
       bash data/20261228_run_scripts/legs_in_a_row/laptop_trial.sh SITE_JSON route_trial
   结果在 data/20261228_vessel_programs/route_trial/：每条任务的 TASK.json、RESULT.json、HISTORY.json、SAMPLES.npz、run/，
   和 ROUTE_REPORT.json（python -m worldmodel.planner.legs report CONFIG OUT_DIR OUT_JSON 写的两条过关线和读数）。
   同一个脚本第三个参数给别的配置：血管里 W1 处的试走见 ../vessel_programs/README.txt。
3  试验本身（8 条；新模型过了补数据的四条线才另跑 8 条）在租的机器上跑，排在补数据全部结束、校验和对过以后——这一轮还没有跑。

跑之前定好的过关线（用户定的）：① 全部跑到底，没有出事；② 最后一个路标在步数上限内进 20 微米的圈。
只报、不设线的（ROUTE_REPORT.json 里都有）：每次稳住结束时团心离要稳住的那一点多远、几步在圈里；每个路标用了几步；团心沿前进
方向冲过当前要去的点最远多少；每次换路标时 b、c 的值；每个动作预测和实际的差（只用模型的、加上 b 的）。

笔记本上试走的结果（README 第 69 节；不算成绩）：两条都走完（route finished）。顺着推力 20 步、两个路标各 6 步；逆着推力 28 步、
两个路标 9 步和 11 步。记录齐全（每次决策的 route、drift_um、integral_um、helmet_at_m）。
血管里 W1 处试走的一条（data/20261228_vessel_programs/w1_trial/）也走完：22 步，两个路标 8 步和 6 步，另有 lumen_top_above_um。
