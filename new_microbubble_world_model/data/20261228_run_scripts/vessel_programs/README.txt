README 第 69 节（用户 2026-12-28 “对第 68 节末尾五件待定事项的答复，和这一轮要做的事”第三部分）：进血管的程序，第 68.7 节第一部分的
第 1–4 项。都在笔记本上写、笔记本上核；写完、回归做完就停，不跑血管里的闭环（B）。仿真器只为管壁改（只在笔记本上，不提交、不推送）。

    第 1 项  helmet 整体平移、跟着团走（run_changes.helmet.follows）：交给仿真器的圆片清单整体平移，仿真器不用动
    第 2 项  声压上限查的点换成对准点周围的球（helmet.cap_points = "sphere" / "lower_half_sphere"；不写 = 竖通道点网）
    第 3 项  管壁：仿真器里的壁改成“每个粒子自己的一组平面”；血管的三角面管壁和三个切口由 MeshCavity 给
             （microbubble/geometry.py；接触计算 native/contact_step.cpp、contact.py；“贴着墙”的阻力 hydrodynamics.py；integration.py）
    第 4 项  闭环这一头：连着走（worldmodel/planner/legs.py）、画面跟着团走（run_changes.camera.follows）、
             把血管接进闭环（worldmodel/vessel/lumen.py，run_changes.chip.vessel）

1  回归（每改完一处跑一次；笔记本上一遍约 3.5 分钟）：第 65 节那条回归任务（configs/closed_loop_slope_regression.json 的
   move_130055_model）跑一遍，和底逐步比，必须每一步相同，不同就停在那一处报。
       bash data/20261228_run_scripts/vessel_programs/laptop_regression.sh SITE_JSON NAME [BASELINE]
   底 = 这一轮动手之前的程序在笔记本上跑的一遍（data/20261228_vessel_programs/laptop_baseline/）。笔记本和租的机器算出来的数不是
   逐位相同，所以笔记本上的回归只和笔记本上的底比。
2  第 2 项的离线扫描（仿真器的环境；不跑仿真、不跑模型）：
       OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B data/20261228_run_scripts/vessel_programs/cap_points_scan.py \
           configs/vessel_rig.json SITE_JSON data/20261228_swirl_bound/SWIRL_CHECK.json data/20261228_vessel_programs/cap_points/CAP_POINTS_SCAN.json 12
   两条线照第 68.3 节（漩涡数不超过 0.03、能做到的最大陡度最多降 2 %）；另报新的点上的最大陡度和现在的并排（低 10 % 以上就停下来报）。
3  血管里 W1 处试走一条（第 4 项的回归里写的“在 W1 处试走几步看记录全不全”；不是 B，不算成绩）：
       python -B data/20261228_run_scripts/vessel_programs/make_w1_trial.py          写 configs/closed_loop_route_w1_trial.json
       bash data/20261228_run_scripts/legs_in_a_row/laptop_trial.sh SITE_JSON w1_trial configs/closed_loop_route_w1_trial.json
4  图：python -m worldmodel.figures.vessel_programs figures/20261228_vessel_programs data/20261228_vessel_programs/cap_points/CAP_POINTS_SCAN.json \
           data/20261228_vessel_programs/route_trial data/20261228_vessel_programs/w1_trial

结果（README 第 69 节；记录都在 data/20261228_vessel_programs/）：
    回归  9 遍都是每一步相同（4 次决策、8 步）：regression_free_drift_code（补数据的程序）、regression_free_drift_code_repeat（同一份
          程序再跑一遍）、regression_helmet_at_origin、regression_route_code、regression_view_follow_code、regression_wall_3a_contact、
          regression_wall_3b_resting、regression_wall_3c_cavity、regression_vessel_side（全部写完以后）
    扫描  helmet 跟着团走时，整个球、下半个球两条线都过（漩涡数最大 0.00035，陡度不降；最大陡度 3.89–4.03，现在的点是 3.77–3.92）；
          照第 68.3 节原样的 8 处（helmet 不动）：整个球漩涡数 0.0301（线 0.03）、下半个球两条都不过；没有一个坑的最大陡度比现在低
          10 % 以上；现在的点、那 8 处和第 68.3 节的 288 个数逐位相同
    管壁  simulator_wall_change/WALL_CHANGE.diff（仿真器这一轮的改动：五个文件，加 204 行减 62 行）、MESH_WALL_CHECK.json（最近点、
          粒子朝管壁推 300 个小步不穿壁、每个小步找平面多花多少时间）
    试走  route_trial（斜 10° 的芯片上两条）、w1_trial（血管里 W1 处一条）：都走到底，记录齐全；每条任务的 TASK.json、RESULT.json、
          HISTORY.json、SAMPLES.npz、run/ 都留着，汇总在各自的 ROUTE_REPORT.json
