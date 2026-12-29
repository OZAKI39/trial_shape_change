"""把本工程运行要用的代码、关键数据、日志列成清单，做成一次 git 提交（给 GitHub 上的 trial_shape_change 仓库用）。

用法（系统自带的 python3 就行）：
    python3 tools/sync_to_github.py list [BRANCH]                      # 只列清单：各部分多少个文件、多少 MB，最大的 15 个文件
    python3 tools/sync_to_github.py commit GIT_DIR MESSAGE [BRANCH [KEPT]]   # 把清单里的文件做成一次提交，接在 GIT_DIR 里这个分支的后面
BRANCH 不写就是 main；另一个分支 brava-bg001-vessel-models 只放血管模型（见最后一段），它的第一次提交没有上一个提交。
KEPT 是一个工程的文件夹名（例如 new_microbubble_aggregation）：写了它，这次提交里这个文件夹整个照上一次提交的样子留着，
不读现在工作目录里的（第 70 节那一次用它把仿真器没定下来的改动留在外面）。
GIT_DIR 是一个只有 git 记录、没有工作文件的文件夹（git init --bare 或 git clone --bare 得到的）。推送另外用 git push 做。
仓库里的路径 = 在 /home/lzy/projects 下面的路径，每个工程各占一个文件夹；main 分支首页的 README.md 取自 tools/sync_to_github_README.md，
血管模型分支的取自 tools/sync_to_github_vessel_models_README.md。
不复制任何源文件；仿真器、实验工程各自的 git 记录不动。

带什么（清单就是下面 chosen() 这一段）：
    本工程     AGENTS*.md、README.md、configs/、worldmodel/、tools/、inputs/ 全部
               figures/  只带 .png、.json、.mp4（.pdf 和 .png 是同一张图）
               models/   只带训练好的参数（.pt）、设置和记录（.json、.log、.txt、.sh、.py、DONE）；.npz 是能重算的预测结果
               data/     只带汇总表、清单、日志：不带每次仿真的原始输出（sim/、step_*/、*_interrupted/、SUMMARY.json、
                         outcome.npz、trajectory.h5、measured.npz、positions_*.npz）、没算完就停掉的运行留下的存档（resume_frames/、
                         resume.pkl；12-18 再生成的训练运行里停掉的两条，约 160 MB，查错的经过在 data/20261219_stopped_runs）、
                         每条运行各自的文件（PER_RUN，
                         汇总后的在 dataset*.npz 里）、能重算的大表（practice.npz、per_pascal.npy、声场公式层预先算好的声场 field_*.npz）。
                         例外：“团的大小”测试的起点（data/20261213_size_starts*）除 sim/ 以外全带，重算时不用再造起点；
                         12-14 的两批小批试算（data/20261214_adjust_batch、data/20261214_round2_batch，各 48 条运行）
                         和第二轮另算的四组（data/20261214_round2_clean_holds，64 条运行）每条运行各自的文件也带，
                         它们的图、验收表和动画（figures/adjust.py 的 batch、accept、movie、hold）要读每条运行的粒子位置和旋钮；
                         第三轮改动清单的 48 条小批、另算的两组、种子 36 的重跑（data/20261214_round3_batch、
                         data/20261214_round3_clean_holds、data/20261214_round3_checks，81 条运行）同样带每条运行各自的文件，
                         figures/round3.py 的 accept、clean_hold 要读。"仿真小步减半"那 60 遍每一遍的粒子位置和画面
                         （data/20261214_round3_substep 里的 result.npz，一共约 127 MB，能重算）只带动画用到的那一步
                         （seed43_step01），各遍量出来的数都在带着的 SUBSTEP.json 和 RESULT.json 里；
                         正式的一批预训练数据（data/20261215_pretrain_512，512 条运行）、只用来检验的一批
                         （data/20261218_check_runs，256 条运行）和再生成的一批训练运行（data/20261218_train_runs，384 条，
                         停掉的两条没有这三个文件）每条运行只带小的三个文件：记录、旋钮和样本（RUN.json、knobs.npz、
                         samples.npz），不带起始状态、粒子位置和跟踪结果（512 条约 0.6 GB），
                         只有“测试运行的例子动画”画的三十一条（SHOWN：正式的一批里第 38、40 节的六条，第 41 节的六条，
                         第 43 节的六条里前面没有的四条，第 44 节的七条里前面没有的六条；只用来检验的一批里第 46 节的六条里
                         前面没有的五条，第 47 节的六条里前面没有的四条）这三样也带，figures/test_cases.py 要读粒子位置和跟踪结果；
                         分叉检验的那一批（data/20261219_fork_test，1368 个分叉，第 48 节）同样每个分叉只带这三个小文件，
                         例子动画画的七个分叉、fig_fork_case 画的两个起点的 28 个分叉、fig_fork_direction 画的一个分叉（FORK_SHOWN）
                         别的文件也带；prefix/ 里每条运行只带 PREFIX.json（存档只在算它的机器上）；
                         大团靶子的两批（data/20261219_large_targets、data/20261219_large_targets_coarse_check：起点和 154 个分叉，
                         第 49 节）和闭环的 42 条任务（data/20261219_closed_loop/tasks/<任务>/run）同样每条运行只带这三个小文件，
                         例子动画画的四个分叉（SHOWN）和三条闭环任务（LOOP_SHOWN）别的文件也带；起点的存档只在算它的机器上；
                         两档合起来的一份（data/20261219_large_targets_both_tiers）和闭环例子动画用的一小批
                         （data/20261219_closed_loop/cases）的 runs/ 里是链接，不带，只带汇总成的数据集；
                         第 50 节用线形声阱搬运的 40 个分叉（data/20261220_transport_forks、data/20261220_transport_forks_fine）和闭环的
                         24 条任务（data/20261220_closed_loop/tasks/<任务>/run）照同样的规则：每条运行只带这三个小文件，例子动画画的
                         三个分叉（SHOWN）和三条闭环任务（LOOP_SHOWN）别的文件也带，data/20261220_closed_loop/cases 的 runs/ 是链接、不带；
                         第 51 节搬运四个方向的分叉（data/20261220_new_action_forks*，412 个）、4 个检验用的大团起点和它们的 72 个分叉
                         （data/20261220_large_test_starts）、全部候选都放开的两次闭环（data/20261220_closed_loop_all_candidates*，各 24 条）
                         照同样的规则，例子动画画的三个分叉和三条闭环任务别的文件也带；
                         第 52 节没有新的仿真数据，只多带它的例子动画画的六个分叉（4 个检验用的大团起点上的，SHOWN）别的文件；
                         第 53 节新造的 8 个进训练的大团起点（data/20261220_large_train_starts）、“先压一步、再开点形”和搬运的
                         608 个分叉（data/20261221_two_step_forks）、模型自己挑的 64 个分叉（data/20261221_picked_forks）、三遍闭环
                         （data/20261221_closed_loop_expected*，各 16 条任务）照同样的规则：每条运行只带这三个小文件，例子动画画的
                         闭环任务（LOOP_SHOWN）别的文件也带（例子动画的六个分叉同第 52 节）；闭环例子动画用的小批（…/cases）和
                         合起来的两份训练数据（data/20261221_train_runs_with_two_step_forks、data/20261221_train_runs_with_picked_forks）
                         的 runs/ 是链接、不带，只带汇总成的数据集；
                         第 54 节没有新的仿真数据，两遍闭环（data/20261222_closed_loop_tolerance、data/20261222_closed_loop_ahead，
                         各 16 条任务）照同样的规则，例子动画画的闭环任务（LOOP_SHOWN）别的文件也带，…/cases 的 runs/ 是链接、不带；
                         第 55 节也没有新的仿真数据，两遍闭环（data/20261222_closed_loop_two_stage、data/20261222_closed_loop_search，
                         各 16 条任务）和单独量的一份规划（data/20261222_search_first_plan）照同样的规则，每条任务的各份规划
                         （plans/）都带，例子动画画的闭环任务（LOOP_SHOWN）别的文件也带，…/cases 的 runs/ 是链接、不带；
                         第 56 节提前量 10、20、30 微米的 144 个搬运分叉（data/20261222_lead_forks）和三遍闭环（看两个动作、每个动作
                         之后都算分的 data/20261222_closed_loop_running，提前量自动调的 data/20261222_closed_loop_lead、
                         data/20261222_closed_loop_running_lead，各 16 条任务）照同样的规则，例子动画画的五条闭环任务（LOOP_SHOWN）
                         别的文件也带，…/cases 的 runs/ 是链接、不带；
                         第 57 节用新的默认配置（提前量自动调、搬运任务 20 步）跑的两遍闭环（只改配置的 data/20261222_closed_loop_lead_20_steps、
                         动作表加长以后的 data/20261222_closed_loop_lead_20_steps_lengthened，各 16 条任务）照同样的规则，例子动画画的
                         两条闭环任务（LOOP_SHOWN）别的文件也带；
                         第 60 节确认考试的五组闭环（data/20261223_closed_loop_exam/<组名>，一共 36 条任务）照同样的规则：每条运行只带
                         这三个小文件，每条任务的决策记录全带；这一轮没有做例子动画；
                         第 61 节小测试的计时结果（data/20261224_gpu_small_test）带汇总和每一格的数（REPORT.json、substeps/*.json、
                         group_solve/*.json）和日志；每一格仿真器的原始输出（substeps/sim/，约 47 MB，能重算）照上面的规则不带，
                         只有单独一份那一批的粒子位置（substeps/sim/single/<格>/sim/trajectory.h5：12 格和 3 次热身，一共 0.8 MB）带着：那一节
                         “每 40 个小步位置差多少”的表是从它们量的（TIMING_SHOWN）；打开显卡开关重跑的五组闭环
                         （data/20261224_closed_loop_exam_group_gpu/<组名>，36 条任务）照第 60 节同样的规则；
                         第 62 节收数据的 480 条闭环（data/20261225_closed_loop_off_centre）和新模型的 26 条闭环
                         （data/20261225_closed_loop_off_centre_model/<组名>）也照第 60 节的规则：每条运行只带这三个小文件，每条任务的
                         决策记录全带；新模型的例子动画画的六条任务（LOOP_SHOWN 里写成“文件夹/组名”）别的文件也带，…/cases 的 runs/
                         是链接、不带；并进闭环运行的训练数据（data/20261225_train_runs_with_closed_loop）的 runs/ 是链接、不带，
                         只带汇总成的数据集；
                         和正式的一批合起来的两份（data/20261218_check_runs_with_512、data/20261218_train_runs_with_512）
                         的 runs/ 里都是指向各批运行文件夹的链接，不带（os.walk 不进链接的文件夹），只带汇总成的数据集；
                         加快生成的改动清单的对照（data/20261215_accel_checks）：“断了接着算”那两遍每条运行各自的文件也带
                         （figures/accel.py 要读粒子位置和记录）；接触步窄名单的对照里每一遍的粒子位置和画面（result.npz，
                         10 个约 22 MB，能重算）只带动画用到的那一步的三遍（candidates/runs/seed36_step04），
                         各遍量出来的数都在带着的 CANDIDATES.json、RESULT.json 和每个小步的记录 records.npz 里；
                         第 63 节“血管环境”第一步的场景文件（data/20261227_vessel_scene：两种 z 的取法各一份中心线、管壁、工作点）
                         和 helmet 声场设计研究的结果（data/20261227_helmet_design）全带，一共约 0.7 MB；它们的程序要用的
                         worldmodel/figures/vessel.py 和 12-26 画的血管模型三维图（figures/20261226_vessel_model/）从这一次起也带；
                         第 65 节两个小试验的 73 条闭环任务（data/20261228_small_tests/<文件夹>，“只换阵列”的是 …/<开法>/<组名>）
                         照第 60 节的规则：每条运行只带这三个小文件，每条任务的决策记录全带；这一节没有做例子动画；
                         第 66 节回归和两个闭环试验的 79 条任务（data/20261228_drift_tests/<文件夹>，考试的是 …/exam/<组名>）照同样的规则，
                         也没有做例子动画；
                         第 67 节两条回归和三个闭环试验的 122 条任务（data/20261228_integral_hold/ 下面：regression、regression_drift，
                         和两种做法各一层的 <做法>/slope_*、<做法>/exam/<组名>、integral/rehearsal）也照同样的规则，没有做例子动画；
                         第 68 节两条回归和两个闭环试验的 32 条任务（data/20261228_swirl_bound/ 下面：regression、regression_drift、
                         rehearsal、exam/<组名>）也照同样的规则，没有做例子动画；
                         第 69 节先试的分叉和两次试走（data/20261228_free_drift、data/20261228_vessel_programs）照现有的规则，
                         只是仿真器里没定下来的改动抄成的那份对比（WALL_CHANGE.diff）不带；
                         第 70 节带推力的 4,640 条分叉（data/20261229_thrust_forks 进训练的 3,780 条、
                         data/20261229_thrust_forks_exam 考试起点的 860 条）每条只带这三个小文件，新模型的例子动画画的六个分叉
                         （SHOWN）别的文件也带；两条回归的闭环（data/20261229_thrust_loops）照第 60 节的规则；
                         并进分叉的训练数据（data/20261229_train_runs_with_thrust_forks）的 runs/ 是链接、不带；
                         第 71 节默认模型“连着走”的 8 条任务（data/20261229_thrust_loops/route/default）和新模型的 62 条闭环任务
                         （data/20261229_drift_share_loops/integral/ 下面：slope_*、expected、exam/<组名>）也照第 60 节的规则，
                         新模型的例子动画画的还是第 70 节那六个分叉
    仿真器     根目录的说明和设置文件、microbubble/、workflows/、configs/、native/、tests/ 全部（现在工作目录里的样子；
               提交时写了 KEPT 就照上一次提交的样子）；
               docs/ 只带说明文档（.md），不带服务器清理记录、任务定义和技术路线两份草稿、附图、PDF；
               inputs/ 不带预先算好的声场（coarse.h5）；visualization/ 只带程序。不带 evidence/、results/、build/
    跟踪程序   实验工程里本工程用到的那一个文件 bubble_tracker.py，和它的说明、依赖清单
    helmet 设计 实验工程里 16 片喇叭的 helmet 装置：设计文件 helmet_file/（.3dm、.step），和 experiment/validation/ 下的四个文件夹
               （20261202_helmet_array_v6、20261202_helmet_array_v7、20261204_helmet_rotation：从设计文件读出的尺寸、估算、图、
               动画和程序；20261227_vessel_rig_two_rings：血管段装置（上下两圈 helmet + PDMS 双锥块）的说明、尺寸表、图、
               生成程序和零件的源文件，它的三维模型是 helmet_file/pzt_vessel_rig_two_rings.3dm 和同名的 .step；
               .pdf 和 .png 是同一张图，不带），外加转动那一份估算的程序要读的 VIEW_RANGE.py.txt

分支 brava-bg001-vessel-models 带什么（清单是 vessel_models()）：同一个人（BraVa 数据库，编号 BG001）的五个脑动脉模型，只带模型本身
    整个脑的动脉树         血管打印工程 inputs/references/brava_source/ 全部（中心线三份、半径检查的两份表）
    整棵右大脑中动脉       血管打印工程 inputs/references/brava/manufacturing_roi/ 全部（中心线、表面、对照表、报告、打印姿态的变换）
    这棵树切成的 6 小块    血管打印工程 archive/…/BG001/RMCA/refined_roi/ 里的中心线、表面、对照表、报告和检查用的图
                           （.swc、.stl、.json、.csv、.md、.png；.vtk 版的表面、运行日志、测试记录不带）
    现在用的这一段         血管打印工程 inputs/references/brava/compact_manufacturing_roi/ 全部（从哪一小块切出来、原来的和加粗以后的半径），
                           人体血管流场工程 inputs/geometry/ 全部（加了四根接口管的表面、拟合的中心线、接口和坐标变换的说明）
    另一种切法             血管打印工程 inputs/references/brava/support_aware_roi_60x50/ 全部（候选 0008：中心线和说明，没有表面）
    不带：现在用的这一段的计算网格和流场，小鼠的血管，人造的通道。
"""
import os
import subprocess
import sys
from pathlib import Path

PROJECTS = Path("/home/lzy/projects")
WORLD, SIMULATOR, TRACKER = "new_microbubble_world_model", "new_microbubble_aggregation", "new_microbubble_experiment/experiment/microbubble_tracking"
EXPERIMENT = "new_microbubble_experiment"
HELMET = ("helmet_file", "experiment/validation/20261202_helmet_array_v6", "experiment/validation/20261202_helmet_array_v7",
          "experiment/validation/20261204_helmet_rotation",
          "experiment/validation/20261227_vessel_rig_two_rings")   # 实验工程里 helmet 装置的设计文件和四个说明文件夹
HELMET_READS = "experiment/validation/20261204_view_position_range/VIEW_RANGE.py.txt"   # 转动那一份估算的程序要读的圆片声场函数
FRONT_PAGE = f"{WORLD}/tools/sync_to_github_README.md"
PRINTING, HUMAN_FLOW = "new_vessel_printing", "new_human_vessel_flow"
VESSEL_BRANCH = "brava-bg001-vessel-models"
VESSEL_FRONT_PAGE = f"{WORLD}/tools/sync_to_github_vessel_models_README.md"
VESSEL_FOLDERS = (f"{PRINTING}/inputs/references/brava_source", f"{PRINTING}/inputs/references/brava/manufacturing_roi",
                  f"{PRINTING}/inputs/references/brava/compact_manufacturing_roi",
                  f"{PRINTING}/inputs/references/brava/support_aware_roi_60x50", f"{HUMAN_FLOW}/inputs/geometry")   # 血管模型分支里整个文件夹都带的
VESSEL_PIECES = f"{PRINTING}/archive/imported_data/github_sync_20260928_latest/outputs/topbrain_brava_transfer/nn_production/BG001/RMCA/refined_roi"
VESSEL_PIECE_KINDS = {".swc", ".stl", ".json", ".csv", ".md", ".png"}   # 6 小块的文件夹里带这几种；.vtk 版的表面、运行日志、测试记录不带

CACHES = {"__pycache__", ".pytest_cache", ".ruff_cache"}
RAW_FOLDERS = ("sim", "step_", "resume_frames")     # 每次仿真的原始输出、没算完的运行的存档所在的文件夹（名字以它们开头）
RAW_FILES = {"SUMMARY.json", "outcome.npz", "trajectory.h5", "measured.npz", "practice.npz", "per_pascal.npy", "resume.pkl"}
SIMULATOR_CHANGE = "WALL_CHANGE.diff"             # 仿真器里没定下来的改动抄成的一份对比（data/20261228_vessel_programs/simulator_wall_change）：不带
RAW_STARTS = ("positions_", "field_")              # 名字以它们开头的也不带：每条运行的粒子位置大表、声场公式层预先算好的声场（读样本时会重算）
PER_RUN = {"start.npz", "objects.npz", "trajectory.npz", "samples.npz", "knobs.npz", "RUN.json"}
PER_RUN_KEPT = ("20261213_size_starts", "20261214_adjust_batch", "20261214_round2_batch", "20261214_round2_clean_holds",
                "20261214_round3_batch", "20261214_round3_clean_holds", "20261214_round3_checks",
                "20261215_accel_checks")   # data/ 下这几个文件夹（名字以它们开头）里，每条运行各自的文件也带
PER_RUN_RECORDS = {"RUN.json", "knobs.npz", "samples.npz"}   # 每条运行各自的文件里小的三个：记录、旋钮、样本
PER_RUN_RECORDS_KEPT = ("20261215_pretrain_512", "20261218_check_runs", "20261218_train_runs", "20261219_fork_test",
                        "20261219_large_targets", "20261219_closed_loop", "20261220_transport_forks", "20261220_closed_loop",
                        "20261220_new_action_forks", "20261220_large_test_starts", "20261220_large_train_starts",
                        "20261221_two_step_forks", "20261221_picked_forks",
                        "20261221_closed_loop", "20261222_closed_loop", "20261222_lead_forks", "20261223_closed_loop",
                        "20261224_closed_loop", "20261225_closed_loop", "20261228_small_tests", "20261228_drift_tests",
                        "20261228_integral_hold", "20261228_swirl_bound", "20261229_thrust_forks", "20261229_thrust_loops",
                        "20261229_drift_share_loops")   # data/ 下这几个文件夹（名字以它们开头）里，每条运行只带上面这三个
FORK_STRIDE = 8_000_000          # 分叉的编号 = 原来的种子 + FORK_STRIDE ×（候选号 + 1），同 worldmodel/datagen/generate.py
FORK_SHOWN = tuple(f"run_{seed + FORK_STRIDE * (candidate + 1):06d}"
                   for seed, candidates in ((1527, (5,)), (1319, (5,)), (807, (0, 9)), (975, (6,)), (1167, (2,)), (623, (12,)), (1223, (10,)),
                                            (1487, range(14)), (695, range(14)))
                   for candidate in candidates)   # 分叉检验里图和例子动画画到的分叉（原来的种子, 候选号）：每个分叉各自的文件全带
SHOWN = {"20261215_pretrain_512": ("run_000007", "run_000087", "run_000191", "run_000359", "run_000415", "run_000447",
                                   "run_000127", "run_000207", "run_000263", "run_000303", "run_000423", "run_000439",
                                   "run_000311", "run_000335", "run_000367", "run_000511",
                                   "run_000015", "run_000055", "run_000119", "run_000135", "run_000151", "run_000343"),
         "20261218_check_runs": ("run_000751", "run_000783", "run_000847", "run_000871", "run_001031",
                                 "run_000935", "run_001223", "run_001327", "run_001471"),
         "20261219_fork_test": FORK_SHOWN,
         "20261219_large_targets_coarse_check": ("run_24130039", "run_80130023"),
         "20261219_large_targets": ("run_48160031", "run_80160023"),
         "20261220_transport_forks": ("run_160130023", "run_168130023", "run_176130023"),
         "20261220_large_test_starts": ("run_96130055", "run_200130055", "run_192130055",
                                        "run_80130055", "run_88130063", "run_104130071", "run_48130071", "run_192130063", "run_200130079"),
         "20261229_thrust_forks_exam": ("run_1816130055", "run_1824130063", "run_1864130071", "run_1856130079",
                                        "run_2240130055", "run_2896130063")}   # 例子动画画的三十一条测试运行、分叉检验画到的分叉、大团靶子画的四个分叉、搬运做法画的三个分叉、带推力的分叉里画的六个：每条运行各自的文件全带
LOOP_SHOWN = {"20261219_closed_loop": ("shape_130039_model_gain", "shape_130023_model_gain", "move_130047_model_gain"),
              "20261220_closed_loop": ("move_130023_model_gain", "move_130047_model_gain", "move_130031_model"),
              "20261220_closed_loop_all_candidates_new_actions": ("shape_130055_model", "shape_130071_model", "move_130063_model"),
              "20261221_closed_loop_expected": ("move_130055_model", "shape_130063_model", "move_130079_model"),
              "20261221_closed_loop_expected_final": ("shape_130071_model", "move_130063_model", "move_130079_model"),
              "20261221_closed_loop_expected_params": ("move_130055_model", "shape_130079_model", "shape_130071_model"),
              "20261222_closed_loop_tolerance": ("move_130071_model", "move_130079_model"),
              "20261222_closed_loop_ahead": ("move_130055_model", "move_130063_model", "move_130071_model", "move_130079_model"),
              "20261222_closed_loop_two_stage": ("move_130071_model", "move_130079_model"),
              "20261222_closed_loop_search": ("move_130071_model", "move_130079_model"),
              "20261222_closed_loop_running": ("move_130055_model", "move_130079_model"),
              "20261222_closed_loop_lead": ("move_130071_model", "move_130079_model"),
              "20261222_closed_loop_running_lead": ("move_130055_model",),
              "20261222_closed_loop_lead_20_steps_lengthened": ("move_130071_model", "move_130071_hand"),
              "20261225_closed_loop_off_centre_model/expected": ("move_130079_model",),
              "20261225_closed_loop_off_centre_model/back": ("move_130055_model",),
              "20261225_closed_loop_off_centre_model/far": ("move_130071_model",),
              "20261225_closed_loop_off_centre_model/across": ("move_130063_model",),
              "20261225_closed_loop_off_centre_model/rounder": ("shape_130071_model",),
              "20261225_closed_loop_off_centre_model/move_reshape": ("move_130063_model",)}   # 闭环：例子动画画的任务，运行文件夹里的文件全带（闭环文件夹在 data/ 下面再深一层时写成“文件夹/组名”）
SUBSTEP_FOLDER, SUBSTEP_SHOWN = "20261214_round3_substep", "seed43_step01"   # “仿真小步减半”的对比：每一遍的 result.npz 只带动画用到的这一步
ACCEL_FOLDER, ACCEL_SHOWN = "20261215_accel_checks", ("candidates", "runs", "seed36_step04")   # 接触步窄名单的对照：每一遍的 result.npz 只带这个文件夹里的
TIMING_FOLDER, TIMING_SHOWN = "20261224_gpu_small_test", ("substeps", "sim", "single")   # 第 61 节的计时：仿真器的原始输出里只带这个文件夹下面的粒子位置（trajectory.h5）
FIGURE_KINDS = {".png", ".json", ".mp4"}
MODEL_KINDS = {".pt", ".json", ".log", ".txt", ".sh", ".py", ""}
NOT_FOR_RUNNING = ("SERVER_CLEANUP_", "TASK_DEFINITION", "TECHNICAL_ROUTE")   # 仿真器 docs/ 里不带的：服务器清理记录（写着服务器地址）、两份规划草稿


def files(folder):
    """folder（相对 PROJECTS 的路径）下面的全部文件，不进缓存文件夹；返回相对 PROJECTS 的路径。"""
    found = []
    for here, folders, names in os.walk(PROJECTS / folder):
        folders[:] = sorted(f for f in folders if f not in CACHES)
        found += [str((Path(here) / n).relative_to(PROJECTS)) for n in sorted(names) if not n.endswith(".pyc")]
    return found


def key_data(path):
    """data/ 里的一个文件带不带。"""
    parts = Path(path).parts[2:]                    # data/ 后面的各段
    name = parts[-1]
    if parts[0] == TIMING_FOLDER and parts[1:4] == TIMING_SHOWN and name == "trajectory.h5":
        return True
    if any(p.startswith(RAW_FOLDERS) or p.endswith("_interrupted") for p in parts[:-1]) or name in RAW_FILES or name.startswith(RAW_STARTS) or name == SIMULATOR_CHANGE:
        return False
    if parts[0] == SUBSTEP_FOLDER and name == "result.npz":
        return parts[1] == SUBSTEP_SHOWN
    if parts[0] == ACCEL_FOLDER and name == "result.npz":
        return parts[1:4] == ACCEL_SHOWN
    if name in PER_RUN_RECORDS and parts[0].startswith(PER_RUN_RECORDS_KEPT):
        return True
    if parts[1:3] in [("runs", run) for run in SHOWN.get(parts[0], ())]:
        return True
    if any(parts[:len(where)] == where and parts[len(where):len(where) + 3] == ("tasks", task, "run")
           for folder, tasks in LOOP_SHOWN.items() for where in [tuple(folder.split("/"))] for task in tasks):
        return True
    return name not in PER_RUN or parts[0].startswith(PER_RUN_KEPT)


def chosen():
    """清单：相对 PROJECTS 的路径，排好序。"""
    paths = [f"{WORLD}/{n}" for n in ("AGENTS.md", "AGENTS_CODING.md", "README.md")]
    for folder in ("configs", "worldmodel", "tools", "inputs"):
        paths += files(f"{WORLD}/{folder}")
    paths += [p for p in files(f"{WORLD}/figures") if Path(p).suffix in FIGURE_KINDS]
    paths += [p for p in files(f"{WORLD}/models") if Path(p).suffix in MODEL_KINDS]
    paths += [p for p in files(f"{WORLD}/data") if key_data(p)]
    paths += [f"{SIMULATOR}/{n}" for n in ("AGENTS.md", "AGENTS_CODING.md", "README.md", "TODO.md", "main.py", "pyproject.toml", "requirements-lock.txt", ".gitignore")]
    for folder in ("microbubble", "workflows", "configs", "native", "tests"):
        paths += files(f"{SIMULATOR}/{folder}")
    paths += [p for p in files(f"{SIMULATOR}/docs") if p.endswith(".md") and not Path(p).name.startswith(NOT_FOR_RUNNING)]
    paths += [p for p in files(f"{SIMULATOR}/inputs") if Path(p).name != "coarse.h5"]
    paths += [p for p in files(f"{SIMULATOR}/visualization") if p.endswith(".py")]
    paths += [f"{TRACKER}/{n}" for n in ("bubble_tracker.py", "README.md", "requirements.txt")]
    for folder in HELMET:
        paths += [p for p in files(f"{EXPERIMENT}/{folder}") if not p.endswith(".pdf")]
    paths.append(f"{EXPERIMENT}/{HELMET_READS}")
    return sorted(paths)


def vessel_models():
    """血管模型分支的清单：BraVa BG001 的五个脑动脉模型，相对 PROJECTS 的路径，排好序。"""
    paths = [p for folder in VESSEL_FOLDERS for p in files(folder)]
    paths += [p for p in files(VESSEL_PIECES) if Path(p).suffix in VESSEL_PIECE_KINDS]
    return sorted(paths)


BRANCHES = {"main": (chosen, FRONT_PAGE), VESSEL_BRANCH: (vessel_models, VESSEL_FRONT_PAGE)}   # 分支名 → (列清单的函数, 首页的源文件)


def listing(branch="main"):
    paths = BRANCHES[branch][0]()
    sizes = {p: (PROJECTS / p).stat().st_size for p in paths}
    parts = {}
    for p in paths:
        seg = Path(p).parts
        part = "/".join(seg[:2]) if len(seg) > 2 else seg[0]
        count, total = parts.get(part, (0, 0))
        parts[part] = (count + 1, total + sizes[p])
    for part, (count, total) in sorted(parts.items()):
        print(f"{total / 1e6:9.1f} MB {count:6d}  {part}")
    print(f"{sum(sizes.values()) / 1e6:9.1f} MB {len(paths):6d}  in all")
    for p in sorted(paths, key=sizes.get, reverse=True)[:15]:
        print(f"{sizes[p] / 1e6:9.1f} MB  {p}")


def commit(git_dir, message, branch="main", kept=None):
    """做一次提交。kept：一个工程的文件夹名，这次提交里它整个照上一次提交的样子留着。"""
    listed, front_page = BRANCHES[branch]
    paths = [p for p in listed() if Path(p).parts[0] != kept]
    env = dict(os.environ, GIT_DIR=git_dir, GIT_INDEX_FILE=str(Path(git_dir) / "sync.index"))
    git = lambda *words, text=None: subprocess.run(["git", *words], cwd=PROJECTS, env=env, input=text, capture_output=True, text=True, check=True).stdout
    sources = paths + [front_page]
    hashes = git("hash-object", "-w", "--no-filters", "--stdin-paths", text="\n".join(sources) + "\n").split()
    names = paths + ["README.md"]
    mode = lambda p: "100755" if os.access(PROJECTS / p, os.X_OK) else "100644"
    Path(env["GIT_INDEX_FILE"]).unlink(missing_ok=True)
    git("update-index", "-z", "--add", "--index-info", text="".join(f"{mode(s)} {h}\t{n}\0" for s, h, n in zip(sources, hashes, names)))
    earlier = subprocess.run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"], env=env, capture_output=True, text=True).stdout.strip()
    if kept:
        git("update-index", "-z", "--add", "--index-info", text=git("ls-tree", "-r", "-z", earlier, f"{kept}/"))
    tree = git("write-tree").strip()
    made = git("commit-tree", tree, *(["-p", earlier] if earlier else []), "-m", message).strip()
    git("update-ref", f"refs/heads/{branch}", made)
    print(made, len(names), "files")


if __name__ == "__main__":
    dict(list=listing, commit=commit)[sys.argv[1]](*sys.argv[2:])
