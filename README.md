# trial_shape_change

用声音给微泡泡团"改形状"的仿真试验。这里是三个工程里**运行要用的代码、关键数据和日志**的一份同步，按 2026-12-15 各工程工作目录里的样子。

## 从哪里看起

- 想知道做了什么、结果怎样：`new_microbubble_world_model/README.md`。它按节写，一节一轮试验，结论都在每节开头；最新的是第 38 节（正式的一批预训练数据，512 条运行 × 30 步，12-15 算完：15262 步样本，506 条走完 30 步，2 条被仿真器停下，4 条提前结束；在它上面重新训练了一个响应模型，在测试运行上和“猜它不动”对照，并按样本里存下的标记分三种方式各报一遍；这一节记着做了什么、这些数、用时花在哪里、哪些没做），图在 `new_microbubble_world_model/figures/20261215_pretrain/`。和它同一天的第 39 节是“加快预训练数据生成的改动清单”（正式的一批在服务器上断了以后，换到另一台机器上算其余 459 条之前改了六处——一条运行里的小团由 2–64 个减到 2–24 个；每走完一步存档，断了从存下的那一步接着算；联立求解沿用旧分解；粒子间水流的求和改成编译的循环；接触步只把“自己可能碰上”的粒子对交给求解器；启动脚本把大运行放在快核上——各处的对照结果、哪一处有保留、哪些没做都在这一节），图和动画在 `new_microbubble_world_model/figures/20261215_accel/`。再前面的第 37 节是 12-14 夜里的一轮（照 12-14 的"大批生成前的改动清单"改了四处、核对了一处：一段设计步先抽一类音调，六成的段从头到尾只用 2 MHz 及以上的音调；一条运行从 20 步加到 30 步；被"粒子互相压进对方"的保护停下的一步，把仿真小步减半重算；随机的动作另抽一个总音量，把声压往低处抽宽；核对的是仿真小步够不够细；换验收表，重跑 48 条），图和动画在 `new_microbubble_world_model/figures/20261214_round3/`。再前面的第 36 节是同一天晚上的一轮（照"小批试算之后的改动清单"改了四处：粒子走到竖通道尽头时只让它离场、运行接着算；加通道壁的修正；改设计步的抽法；换验收表，重跑 48 条），图和动画在 `new_microbubble_world_model/figures/20261214_round2/`。再前面的第 35 节是同一天下午的一轮（照"预训练数据生成前的调整清单"，把大批生成样本之前的 14 件事做了：粘力设为 0、粘成的一块连转动也按整块算、样本里加进对着团的声阱、48 条的小批试算），图和动画在 `new_microbubble_world_model/figures/20261214_adjust/`。最早的第 34 节是同一天早些时候的一轮（照修改方案改阻力的算法：粒子的阻力半径换成接触半径、算上粒子之间互相带起来的水流；粒子离开团时速度的突变；弄松的时候把团留在原地），图和动画在 `new_microbubble_world_model/figures/20261214_drag_laws/`。
- 想看图和动画：`new_microbubble_world_model/figures/`，一轮试验一个文件夹，文件夹名以日期开头。每个文件夹里的 `.json` 是图上那些数。
- 想知道仿真器怎么算：`new_microbubble_aggregation/docs/MODEL_AND_CALLFLOW.md`。

## 三个文件夹

| 文件夹 | 是什么 |
|---|---|
| `new_microbubble_world_model/` | 主工程。造预训练样本、训练"旋钮 → 泡泡团怎么变"的响应模型、规划器，以及各轮形变试验（一对喇叭压团、音调跟着团走、线形和点形声阱、弄松 → 压、整团阻力、团的大小、阻力算法的修改方案问题一到三、预训练数据生成前的调整清单、小批试算之后的改动清单、大批生成前的改动清单、加快生成的改动清单）的程序、设置、汇总数据、日志、图和动画。 |
| `new_microbubble_aggregation/` | 仿真器：算每个泡受的声力、泡与泡的接触和粘力、阻力，一小步一小步往前走。主工程调用它。 |
| `new_microbubble_experiment/experiment/microbubble_tracking/` | 从相机画面里找泡泡团的跟踪程序。只带了主工程用到的 `bubble_tracker.py` 和它的说明。 |

仓库里的路径和本机 `/home/lzy/projects/` 下面的路径一一对应。

## 带了什么

**主工程**

- `README.md`、`AGENTS.md`、`AGENTS_CODING.md`、`configs/`（全部设置文件，每一项的意思写在文件里）、`worldmodel/`（全部程序）、`tools/`、`inputs/`。
- `figures/`：全部图（`.png`）、图上的数（`.json`）、动画（`.mp4`）。
- `models/`：训练好的模型参数（`.pt`）、训练设置和训练日志。`models/20261215_pretrain_512/` 是在正式的那一批样本上重新训练的一个模型（第 38 节），带它的检验结果（`CHECK.json`、`CHECK_BY_TAG.json`）。`models/20261214_adjust_check/` 不是新训练的模型：是 12-08 第一版模型的拷贝，和它在 12-14 小批试算上只做推断得到的检验记录（用来走一遍"随机步、设计步的误差分开报"）。
- `data/`：每一轮试验的清单（`PLANS.*`）、汇总表（`CYCLED.*`、`FOLLOWED.*`、`MEASURED.npz`、`DEFORMED.npz`、`LOOSEN.npz`、`SPECTRUM.npz` 等）、预训练样本汇总（`dataset.npz`、`dataset_main_clump.npz`、`DATASET.json`）、各批的运行日志和启动脚本。
- `data/20261213_size_starts*/`："团的大小"测试的 84 个起点（2000–16000 个泡的单个大团，三种分组各一批），重算时不用再造。
- `data/20261214_*/`（名字不带 `adjust`、`round2`、`round3` 的）：12-14 的第一轮（主工程 `README.md` 第 34 节）。`20261214_flow_checks/` 是不走时间步的核对；`20261214_drag_rpy/`、`20261214_drag_rpyb/` 是"声阱挪一下"；`20261214_trap_rpy/`、`20261214_loosen_node/`、`20261214_loosen_hold/`、`20261214_loosen_both/` 里一种阻力算法一个文件夹（`body` = 整团阻力，`contact_body` = 只换接触半径，`contact_rpy` = 方案原样，`contact_rpyb` = 最后用的新算法）。名字带 `_no_wall_rule`、`_before_net_force_rule` 的是新算法前两版算出来的，已经作废，留作记录。`20261214_run_scripts/` 是这一轮在服务器上用的启动脚本，和"开关关着时逐位相同"那项核对的脚本、设置；`20261214_run_logs/` 是这些脚本在服务器上跑出来的日志，和脚本同名（`q5_flow.log`、`q6_flow.log` 是 `q5.sh`、`q6b.sh` 里另起的那一个进程写的）。现在用的结果出自：`p1_runs.log`（"声阱挪一下"；方案原样那种算法的声阱对照）、`q2.log` 的后三段（整团阻力、只换接触半径、方案原样三种算法的"弄松一步"）、`q6a.log` 和 `q6b.log`（其余各轮）、`q6_flow.log`（不走时间步的核对）。`q2.log` 的第一段、`q3.log`、`q5.log` 是新算法前两版的，结果已经作废；`p3_runs.log`、`q4.log` 是空的（那两份排队没开始就换掉了）；`*_smoke.log` 是正式算之前的小试算。
- `data/20261214_adjust_*/`：12-14 的第二轮，调整清单（第 35 节）。`adjust_silent/`（不出声放一步）、`adjust_trap/`（压实的团放进线形 → 点形 → 线形声阱）、`adjust_trial/`（生成器试算 12 条）是清单的 D1；`adjust_turn_static/`（不走时间步）、`adjust_turn/`（"声阱转向"测试，`contact_rpyb_adh0` = 只有平移按整块算，`contact_rpybt_adh0` = 转动也按整块算）是 A3；`adjust_timing/` 是 125、250 个粒子的团一个仿真小步的计时；`adjust_batch/` 是 D2 的 48 条小批试算。**这一批连每条运行各自的文件都带了**（`runs/run_*/` 里的起点、旋钮、粒子位置、跟踪结果、样本、记录），`worldmodel.figures.adjust batch` 拿它直接能重画图和动画、重算"为什么没过门槛"的那几张表。这一轮的启动脚本 `d1.sh`、`a3.sh`、`a3_static2.sh`、`d2.sh` 和四个核对脚本 `adjust_*.py` 在 `20261214_run_scripts/`；日志 `d1.log`、`d1_trial.log`、`a3.log`、`a3_turn_rpyb.log`、`a3_turn_rpybt.log`、`a4_error.log`、`d2.log` 在 `20261214_run_logs/`。`a3_static.log` 是作废的头一遍（比值的正负号写反了，数的大小不受影响），`a3_static2.log` 是改了以后重算的。
- `data/20261214_round2_*/`：12-14 的第三轮，小批试算之后的改动清单（第 36 节）。`round2_wall_static/` 是通道壁修正不走时间步的核对；`round2_drag_wall/` 是"声阱挪一下，团多久跟上"在四个壁的强弱下各算一遍；`round2_batch/` 是改完以后用同样的种子重跑的 48 条小批；`round2_clean_holds/` 是另算的四组（`fixed_*` = 每步都是 2.75 MHz，`drawn_*` = 音调照生成器的抽法每步各抽各的；`_s0`、`_s1` = 壁的强弱 0、1；每组 16 条运行），用来看"不加扰动、连着压 10 步"压不压得动团。**后两个文件夹连每条运行各自的文件都带了**，`worldmodel.figures.adjust` 的 `accept`、`movie`、`hold` 三个命令拿它们直接能重出验收表、图和动画。这一轮的启动脚本、核对脚本和四组的设置在 `20261214_run_scripts/`，都以 `r2_` 开头（`r2_batch_numbers.py` 是按音调分档的统计）；日志在 `20261214_run_logs/`，也都以 `r2_` 开头：`r2_checks1.log`（开关不写时逐位相同、不走时间步的核对）、`r2_smoke_*.log`（两条试跑）、`r2_drag.log`（"声阱挪一下"）、`r2_batch*.log`（48 条小批，分五个进程算，`r2_batch.log` 是最后的汇总，`r2_collect_47.log` 是最后一条还没算完时先汇总的一遍）、`r2_clean.log` 和 `r2_clean_logs/`（另算的四组，每条运行一份）。
- `data/20261214_round3_*/`：12-14 的第四轮，大批生成前的改动清单（第 37 节；清单自己的标题叫"第三轮"，文件夹和文件名里的 `round3`、`r3_` 是照它起的）。`round3_checks/` 里的 `DRAW_CHECKS.json` 是新抽法在 2000 个种子上的统计，`seed36_retry/` 是"减半重算"的核对（上一批唯一被仿真器停下的那条运行，用上一批的抽法重跑，一条运行各自的文件都带）。`round3_substep/` 是"仿真小步够不够细"的对比：六个最猛的低音调步，一步一个文件夹，每个文件夹里一遍一个子文件夹（`dt510` = 现在的小步 0.51 毫秒，`dt255`、`dt1275` = 减半、再减半，`dt510_repeat` = 小步不变、只把声源幅值乘 1.000001 的对照；`quiet32_*`、`quiet10_*` = 声源幅值乘 0.316、0.1 以后的三遍）。每一遍量出来的数在 `RESULT.json`，汇总在 `SUBSTEP.json`；每一遍的粒子位置和相机画面（`result.npz`）只带了动画用到的那一步（`seed43_step01`）。`round3_batch/` 是改完以后用同样的种子重跑的 48 条小批（每条 30 步）；`round3_clean_holds/` 是另算的两组（`high_s0`、`high_s1` = 壁的强弱 0、1；每组 16 条运行，全是不加扰动、连着压 10 步的高音调的段）。**后两个文件夹连每条运行各自的文件都带了**，`worldmodel.figures.round3` 的 `accept`、`clean_hold` 和 `worldmodel.figures.adjust` 的 `movie`、`hold` 拿它们直接能重出验收表、图和动画。这一轮的启动脚本、核对脚本和设置在 `20261214_run_scripts/`，都以 `r3_` 开头；日志在 `20261214_run_logs/`，也都以 `r3_` 开头：`r3_substep.log` 和 `r3_substep_logs/`（小步的对比，每一遍一份）、`r3_substep_repeat.log`（对照的那一遍）、`r3_substep_quiet.log`（声压降下来的两组）、`r3_draw_checks.log`（抽法的统计）、`r3_seed36_retry.log`（减半重算的核对）、`r3_batch*.log`（48 条小批：粒子最多的五条各占一个进程 `r3_batch_04/06/28/38/41.log`，其余分两个进程 `r3_batch_a.log`、`r3_batch_b.log`，`r3_batch.log` 是最后的汇总）、`r3_clean.log` 和 `r3_clean_logs/`（另算的两组，每条运行一份）。`r3_laptop_*` 和两个 `*_laptop.sh` 是服务器有一小时登不上时在笔记本上开的后备计算留下的：小批的后备没算完就停了，结果没有用；声压降下来的两组在笔记本上重算了一遍，只用来和服务器的结果对了一下。
- `data/20261215_*/`：12-15 生成的正式一批预训练数据（第 38 节）。`20261215_pretrain_512/` 里是这一批的说明和所用的提交号（`BATCH_RECORD.json`）、汇总成的数据集（`dataset.npz` 一步一条样本，`dataset_main_clump.npz` 是“主要的团 + 近邻”的样本，各带一份 `.json` 统计），和 512 条运行每条的记录、旋钮和样本（`RUN.json`、`knobs.npz`、`samples.npz`；种子 0–47 是从 `20261214_round3_batch/` 原样拷来的）。`20261215_practice_pretrain_512/` 是这一批练习题的说明（题目本身没带）。`20261215_run_scripts/` 是启动脚本（`pretrain_batch.sh` 是断了的那台服务器上用的，`pretrain_batch_two_streams.sh` 是另一台机器上用的）、启动顺序和记录（`pretrain_record.json`，写明这一批里两种设置各是哪些运行）、启动后头一个小时取数的程序（`pretrain_first_hour.py`），以及第 39 节各项对照的程序（`accel_*`）；`20261215_run_logs/pretrain_server/` 是服务器断开前拉回来的日志，`20261215_run_logs/pretrain_new_machine/` 是另一台机器上这一批的日志（总日志、启动顺序、459 条运行各一份、头一个小时的数、两条运行出错时的记录），`20261215_run_logs/accel_checks/` 是“断了接着算”那项对照的日志。`20261215_accel_checks/` 是第 39 节的对照结果：`counts/`（小团个数改了以后每个种子多少个泡）、`resume/`（同一条运行不打断和杀两次的两遍，**每条运行各自的文件都带**）、`flow_sum/`（粒子间水流新旧两种算法算出来的力）、`candidates/`（接触步窄名单：先看记录、逐位相同、三个步的对照；每一遍量出来的数在 `runs/CANDIDATES.json` 和各自的 `RESULT.json`，每个小步的记录在 `records.npz`）。`worldmodel.figures.accel` 拿它直接能重画第 39 节的图和两段动画。

**仿真器**

- 程序（`microbubble/`、`workflows/`、`native/`、`main.py`）、策略和设置（`configs/`、`inputs/` 里的装置、声场测量值、响应表）、测试（`tests/`）、说明文档（`docs/*.md`）。
- 仿真器另有自己的仓库 `OZAKI39/microbubble-aggregation`，那里停在 2026-11-09 的提交；这里是之后一直在改的工作目录现在的样子。

## 没带什么，要用时怎么得到

| 没带的 | 为什么 | 怎么得到 |
|---|---|---|
| 每次仿真的原始输出（每一步的粒子位置、仿真器的逐步记录；约 4 GB） | 大，能重算 | 按主工程 `README.md` 第 4 节的命令，用带着的清单和设置重算 |
| 每条预训练运行各自的文件（起点、相机画面里的团、样本）；12-14 的三批小批试算（各 48 条）、第三轮另算的四组（64 条）、第四轮另算的两组（32 条）和核对用的一条除外，它们带了；12-15 正式的一批每条运行只带记录、旋钮和样本，不带起点、粒子位置和跟踪结果 | 汇总后的样本已经在 `dataset*.npz` 里 | `worldmodel.datagen.generate batch` 重跑 |
| `data/20261214_round3_substep/` 里其余五步每一遍的 `result.npz`（50 个，约 107 MB） | 大，能重算；各遍量出来的数已经在 `SUBSTEP.json` 里 | `data/20261214_run_scripts/` 里的 `r3_substep.sh`、`r3_substep_repeat.sh`、`r3_substep_quiet.sh` |
| `data/20261215_accel_checks/candidates/` 里另外两步每一遍、和“改动以前”那两遍的 `result.npz`（7 个，约 15 MB；带了动画用到的 `runs/seed36_step04` 的三遍） | 能重算；各遍量出来的数已经在 `runs/CANDIDATES.json` 里 | `data/20261215_run_scripts/accel_candidates_arm.sh` |
| 振动大表 `data/vibration_table/per_pascal.npy`（108 MB） | 超过 GitHub 单个文件 100 MB 的上限 | `worldmodel.datagen.generate table`（只带了它的说明 `TABLE.json`） |
| 练习题 `practice.npz`（三份，各约 170 MB） | 同上 | `worldmodel.datagen.practice` |
| `models/` 里的 `.npz`（模型在各批样本上的预测结果） | 能由模型参数和样本重算 | `worldmodel.model.check` 等，见主工程 `README.md` |
| 图的 `.pdf` 版 | 和 `.png` 是同一张图 | 重跑对应的 `worldmodel.figures.*` |
| 仿真器的 `evidence/`、`results/`（以前的证据和结果，约 41 GB）、预先算好的声场 `inputs/fields/*/coarse.h5`、`visualization/` 里的旧图 | 大，这一轮试验用不到 | 在本机 |
| 仿真器 `docs/` 里的任务定义和技术路线草稿、附图、PDF、服务器清理记录 | 不是运行要用的 | 在本机 |
| Python 环境、第三方库（DAQP、QPALM、APECSS） | 不属于这几个工程 | 版本见 `new_microbubble_aggregation/requirements-lock.txt`、`pyproject.toml` |

## 怎么跑

主工程 `README.md` 第 4 节列着每一个命令。换一台机器要改两处：

1. `configs/site_*.json`：这台机器上仿真器在哪、大表放哪、第三方库在哪、声场用显卡还是 CPU。
2. `PYTHONPATH`：主工程、仿真器、跟踪程序三个文件夹。

```bash
cd new_microbubble_world_model
export PYTHONPATH=.:../new_microbubble_aggregation:../new_microbubble_experiment/experiment/microbubble_tracking
python -m worldmodel.datagen.generate table configs/site_laptop.json     # 先建一次振动大表
```

## 读结果要知道的

- 这是仿真，不是实验；仿真器是给预训练用的简化模型，看的是趋势。
- 同一次计算换一台机器，结果可能不一样（主工程 `README.md` 第 32 节），次数和百分数只能当机会看。
- 12-13 的"团的大小"测试在 128 个泡一组那一批算到 90 次里的 63 次时停下了，没算的在第 33 节列着。
- 样本生成器现在的设置（`configs/generator.json`）是 12-14 四轮改下来的：粘力 0；第 34 节的新阻力算法加"粘成的一块连转动也按整块算"；样本里随机的动作和对着团的声阱交叉出现（第 35 节）；粒子走到竖通道尽头时离场、每条运行随机取一个通道壁修正的强弱、设计步照"小批试算之后的改动清单"抽（第 36 节）；一段设计步先抽一类音调、一条运行 30 步、随机的动作另抽一个总音量、被仿真器的保护停下的一步把小步减半重算（第 37 节）；12-15 起一条运行里的小团由 2–64 个减到 2–24 个，并打开了两处只改算法、不改方程的开关（联立求解沿用旧分解、接触步的窄名单；第 39 节）。其中几个取值还等确认，列在第 35、36、37 节的末尾。
- 第 35 节的 48 条小批试算**没有达到当时的两条门槛**：65 % 的运行提前停下，12.8 % 的样本里有团一步以后找不到，原因是音调低的步里团一步走得太远（`figures/20261214_adjust/fig_adjust_batch_cause.png`）。
- 第 36 节换了验收表以后重跑的 48 条：47 条走完 20 步（上一批 17 条），样本从 600 条变成 944 条；但**七项里有两项没有达到期望**。压长的团在全是设计步的运行里占 18 %，全是随机步的占 22 %，没有"明显高于"；不加扰动、连着压 10 步以上的线形段只有 3 段。另算的四组找到了原因：设计步的音调每一步各抽各的，一段里插进一步低音调，前面压出来的形状就被毁掉；每步都用 2.75 MHz 时 26 段全部把团压长到 1.5 倍以上（`figures/20261214_round2/fig_round2_accept.png` 的 e 格，`round2_clean_hold_000031.mp4`）。
- 第 37 节改完以后重跑的 48 条：**48 条全部走完 30 步**，1440 条样本，没有一条被仿真器停下；每 100 条样本里找不到的团从 16.9 个降到 9.4 个。清单定的五行验收里四行达到，**一行差 0.01**：高音调的线形段里，对着的团每一步的长宽比变成 1.04 倍，期望是不低于 1.05（整段看，算了 5 步以上的 7 段全部变长，中位数 1.47 倍）。另算的两组（全是不加扰动、连着压 10 步的高音调的段）29 段里 26 段把团压长到 1.5 倍以上（`figures/20261214_round3/fig_round3_accept.png`，`round3_clean_hold_000031.mp4`）。
- 第 37 节"仿真小步够不够细"的核对，照清单的判断是没有对上，可是原因不在小步：六个最猛的低音调步，小步减半以后 24 个团里只有 10 个的位移和原来相差不超过一成；小步不变、只把声源幅值改百万分之一的对照也只有 11 个。把声压降到约三分之一，同一步算几遍就对得上了。这类步本身对极小的差别敏感（`figures/20261214_round3/fig_round3_substep.png`）。
- 第 39 节接触步窄名单的对照有保留：平稳的步里开不开几乎一样（粒子位置相差不到百万分之一微米）；猛的低音调步本来就对极小的差别敏感，开关带来的差别和“声源幅值改百万分之一”的对照同样大，但对照每个步只算了一遍，单看差得最多的那个团是开关更大（`figures/20261215_accel/fig_accel_checks.png` 的 f 格）。后算的 459 条一共用了 51 核小时，但没有同一条运行改动以前和以后的对照，所以整批快了多少说不出一个倍数（第 38 节“用时”）。
- 正式的一批样本（第 38 节）里两种设置混着：先算完的 53 条是第 39 节改动以前的，其余 459 条是改动以后的，各是哪些运行写在 `data/20261215_pretrain_512/BATCH_RECORD.json`。512 条里 2 条被仿真器停下（接触步的求解器解不出来，原因没有查），4 条提前结束；有 2 条是整批算完以后给生成器加了一条结束规则（场里剩不到 4 个粒子就提前结束）才接着算完的。
- 在这一批上重新训练的模型（`models/20261215_pretrain_512/`，只训练了一个、一个随机种子）：团在哪里、多大比“猜它不动”准（“一对团差多少” 1.79 对 2.09）；团有几个不如“猜它不动”（个数答对的样本 80.4 % 对 87.9 %）；**声阱把团压长了多少没有学到**（变长还是变圆说对的占 46 %，和瞎猜分不开）。`data/20261208_*` 里的样本和 `models/` 里更早的模型都还是旧算法、带粘力时做的，两批的数不能直接比。
- 第 35、36、37 节哪些核对通过、哪些没通过、哪些没算，列在各自"各项核对的结果"的表里；第 34 节的列在它开头的表里。

## 这份同步是怎么做的

`new_microbubble_world_model/tools/sync_to_github.py`：把上面"带了什么"写成一张文件清单，做成一次提交。三个工程本机的文件和各自的 git 记录都没有动。
