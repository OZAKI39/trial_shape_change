README 第 71 节（用户 2026-12-29 “对第 70 节的答复：第一条线没过以后怎么走”）：先跑默认模型的“连着走”；模型的位置答案里直接加
“份额 × 自由漂移”（份额分方向，方向用公式层算好的），从默认模型接着训三个种子、24 遍；第一条线照改过的算法算。这里只写怎么跑；
数和读法在 README 第 71 节。默认模型（models/20261222_unit_tolerance）不动；新模型另存 models/20261229_unit_drift_share；
第 70 节的模型（models/20261229_unit_free_drift）留着不动、不再用。不造新数据。

1  默认模型的“连着走”（租的机器；配置是第 70 节写好的 configs/closed_loop_route_thrust_default.json，原样）：
       bash data/20261229_run_scripts/thrust/loops.sh route default 8
   → data/20261229_thrust_loops/route/default/。拉回笔记本以后：
       python -m worldmodel.planner.legs report OUT_DIR                                          两条过关线、每次稳住、每个路标（ROUTE_REPORT.json）
       python3 data/20261229_run_scripts/drift_share/route_readings.py OUT_DIR OUT_JSON           每一步挪了多少、离当前的点多远，每次决策的
                                                                         b、c，被 hazard_max、被漩涡检查挡掉的候选（ROUTE_READINGS.json）
2  开训前的两件核对、训练、四条判据、第一条线（租的机器；核对不过就不训）：
       bash data/20261229_run_scripts/drift_share/train.sh
   里面依次是 start_checks.py（平放的样本上和默认模型逐位相同；全关的样本上差 = 起点的份额 × 自由漂移）、
   tools/retrain_unit.sh（UNIT=configs/unit_drift_share.json：从默认模型接着训，24 遍）、lines.py（第一条线）。
   日志里是 LINE_ONE_PASSED 或 LINE_ONE_FAILED；不过就到此为止。
   第一条线怎么算、哪些样本算在内、只报不设线的有哪些，写在 lines.py 开头（跑之前定的）：
       python data/20261229_run_scripts/drift_share/lines.py MODEL_DIR DATA_DIR PART COMBOS_JSON OUT_JSON [RANGE_JSON]
   PART = train（进训练的大团新样本：第一条线）、all（检验分叉：第二条线）、all_failure_only（只出失败出口那一张表）。
3  第一条线过了以后（租的机器；配置由 make_configs.py 从第 70 节的那一套复制，只换模型和文件夹）：
       python data/20261229_run_scripts/drift_share/make_configs.py
       NAME=drift_share OUT=data/20261229_drift_share_loops bash data/20261229_run_scripts/thrust/loops.sh lines WORKERS
       MODEL=models/20261229_unit_drift_share LINES=data/20261229_run_scripts/drift_share/lines.py RESULTS=data/20261229_drift_share \
           bash data/20261229_run_scripts/thrust/checks.sh
       NAME=drift_share OUT=data/20261229_drift_share_loops bash data/20261229_run_scripts/thrust/loops.sh route drift_share 8
   （第三、四条线的闭环和重标范围 → 第二条线和估计办法的离线检验 → “连着走”里新模型的那一种；哪条不过就停。）
4  笔记本上：
       MODEL=models/20261229_unit_drift_share FIGURES=figures/20261229_drift_share_cases bash data/20261229_run_scripts/thrust/cases.sh
                                                                         新模型在同样六条考试起点的分叉上的例子动画
       python3 data/20261228_run_scripts/integral_hold/report.py data/20261229_drift_share_loops \
           models/20261229_unit_drift_share/ERROR_RANGE.json data/20261229_drift_share_loops/REPORT.json
                                                                         第三、四条线的闭环到位几条（第 67 节的汇总脚本）
       python3 data/20261229_run_scripts/drift_share/range_by_kind.py LINE_TWO_JSON OUT_JSON
                                                                         第二条线“落在范围里的比例”按长条的坑、圆的坑分开（只报）
       python -m worldmodel.figures.drift_share route|lines|report|later …    这一节的图（用法在那个文件开头）
       python -m worldmodel.figures.thrust estimate OUT_DIR ESTIMATE_JSON     估计办法的离线检验的图
