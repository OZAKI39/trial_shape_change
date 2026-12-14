# trial_shape_change

用声音给微泡泡团"改形状"的仿真试验。这里是三个工程里**运行要用的代码、关键数据和日志**的一份同步，按 2026-12-14 各工程工作目录里的样子。

## 从哪里看起

- 想知道做了什么、结果怎样：`new_microbubble_world_model/README.md`。它按节写，一节一轮试验，结论都在每节开头；最新的是第 35 节（照 12-14 的"预训练数据生成前的调整清单"，把大批生成样本之前的 14 件事做了：粘力设为 0、粘成的一块连转动也按整块算、样本里加进对着团的声阱、48 条的小批试算），图和动画在 `new_microbubble_world_model/figures/20261214_adjust/`。它前面的第 34 节是同一天早些时候的一轮（照修改方案改阻力的算法：粒子的阻力半径换成接触半径、算上粒子之间互相带起来的水流；粒子离开团时速度的突变；弄松的时候把团留在原地），图和动画在 `new_microbubble_world_model/figures/20261214_drag_laws/`。
- 想看图和动画：`new_microbubble_world_model/figures/`，一轮试验一个文件夹，文件夹名以日期开头。每个文件夹里的 `.json` 是图上那些数。
- 想知道仿真器怎么算：`new_microbubble_aggregation/docs/MODEL_AND_CALLFLOW.md`。

## 三个文件夹

| 文件夹 | 是什么 |
|---|---|
| `new_microbubble_world_model/` | 主工程。造预训练样本、训练"旋钮 → 泡泡团怎么变"的响应模型、规划器，以及各轮形变试验（一对喇叭压团、音调跟着团走、线形和点形声阱、弄松 → 压、整团阻力、团的大小、阻力算法的修改方案问题一到三、预训练数据生成前的调整清单）的程序、设置、汇总数据、日志、图和动画。 |
| `new_microbubble_aggregation/` | 仿真器：算每个泡受的声力、泡与泡的接触和粘力、阻力，一小步一小步往前走。主工程调用它。 |
| `new_microbubble_experiment/experiment/microbubble_tracking/` | 从相机画面里找泡泡团的跟踪程序。只带了主工程用到的 `bubble_tracker.py` 和它的说明。 |

仓库里的路径和本机 `/home/lzy/projects/` 下面的路径一一对应。

## 带了什么

**主工程**

- `README.md`、`AGENTS.md`、`AGENTS_CODING.md`、`configs/`（全部设置文件，每一项的意思写在文件里）、`worldmodel/`（全部程序）、`tools/`、`inputs/`。
- `figures/`：全部图（`.png`）、图上的数（`.json`）、动画（`.mp4`）。
- `models/`：训练好的模型参数（`.pt`）、训练设置和训练日志。`models/20261214_adjust_check/` 不是新训练的模型：是 12-08 第一版模型的拷贝，和它在 12-14 小批试算上只做推断得到的检验记录（用来走一遍"随机步、设计步的误差分开报"）。
- `data/`：每一轮试验的清单（`PLANS.*`）、汇总表（`CYCLED.*`、`FOLLOWED.*`、`MEASURED.npz`、`DEFORMED.npz`、`LOOSEN.npz`、`SPECTRUM.npz` 等）、预训练样本汇总（`dataset.npz`、`dataset_main_clump.npz`、`DATASET.json`）、各批的运行日志和启动脚本。
- `data/20261213_size_starts*/`："团的大小"测试的 84 个起点（2000–16000 个泡的单个大团，三种分组各一批），重算时不用再造。
- `data/20261214_*/`（名字不带 `adjust` 的）：12-14 的第一轮（主工程 `README.md` 第 34 节）。`20261214_flow_checks/` 是不走时间步的核对；`20261214_drag_rpy/`、`20261214_drag_rpyb/` 是"声阱挪一下"；`20261214_trap_rpy/`、`20261214_loosen_node/`、`20261214_loosen_hold/`、`20261214_loosen_both/` 里一种阻力算法一个文件夹（`body` = 整团阻力，`contact_body` = 只换接触半径，`contact_rpy` = 方案原样，`contact_rpyb` = 最后用的新算法）。名字带 `_no_wall_rule`、`_before_net_force_rule` 的是新算法前两版算出来的，已经作废，留作记录。`20261214_run_scripts/` 是这一轮在服务器上用的启动脚本，和"开关关着时逐位相同"那项核对的脚本、设置；`20261214_run_logs/` 是这些脚本在服务器上跑出来的日志，和脚本同名（`q5_flow.log`、`q6_flow.log` 是 `q5.sh`、`q6b.sh` 里另起的那一个进程写的）。现在用的结果出自：`p1_runs.log`（"声阱挪一下"；方案原样那种算法的声阱对照）、`q2.log` 的后三段（整团阻力、只换接触半径、方案原样三种算法的"弄松一步"）、`q6a.log` 和 `q6b.log`（其余各轮）、`q6_flow.log`（不走时间步的核对）。`q2.log` 的第一段、`q3.log`、`q5.log` 是新算法前两版的，结果已经作废；`p3_runs.log`、`q4.log` 是空的（那两份排队没开始就换掉了）；`*_smoke.log` 是正式算之前的小试算。
- `data/20261214_adjust_*/`：12-14 的第二轮，调整清单（第 35 节）。`adjust_silent/`（不出声放一步）、`adjust_trap/`（压实的团放进线形 → 点形 → 线形声阱）、`adjust_trial/`（生成器试算 12 条）是清单的 D1；`adjust_turn_static/`（不走时间步）、`adjust_turn/`（"声阱转向"测试，`contact_rpyb_adh0` = 只有平移按整块算，`contact_rpybt_adh0` = 转动也按整块算）是 A3；`adjust_timing/` 是 125、250 个粒子的团一个仿真小步的计时；`adjust_batch/` 是 D2 的 48 条小批试算。**这一批连每条运行各自的文件都带了**（`runs/run_*/` 里的起点、旋钮、粒子位置、跟踪结果、样本、记录），`worldmodel.figures.adjust batch` 拿它直接能重画图和动画、重算"为什么没过门槛"的那几张表。这一轮的启动脚本 `d1.sh`、`a3.sh`、`a3_static2.sh`、`d2.sh` 和四个核对脚本 `adjust_*.py` 在 `20261214_run_scripts/`；日志 `d1.log`、`d1_trial.log`、`a3.log`、`a3_turn_rpyb.log`、`a3_turn_rpybt.log`、`a4_error.log`、`d2.log` 在 `20261214_run_logs/`。`a3_static.log` 是作废的头一遍（比值的正负号写反了，数的大小不受影响），`a3_static2.log` 是改了以后重算的。

**仿真器**

- 程序（`microbubble/`、`workflows/`、`native/`、`main.py`）、策略和设置（`configs/`、`inputs/` 里的装置、声场测量值、响应表）、测试（`tests/`）、说明文档（`docs/*.md`）。
- 仿真器另有自己的仓库 `OZAKI39/microbubble-aggregation`，那里停在 2026-11-09 的提交；这里是之后一直在改的工作目录现在的样子。

## 没带什么，要用时怎么得到

| 没带的 | 为什么 | 怎么得到 |
|---|---|---|
| 每次仿真的原始输出（每一步的粒子位置、仿真器的逐步记录；约 4 GB） | 大，能重算 | 按主工程 `README.md` 第 4 节的命令，用带着的清单和设置重算 |
| 每条预训练运行各自的文件（起点、相机画面里的团、样本）；12-14 小批试算的 48 条除外，那一批带了 | 汇总后的样本已经在 `dataset*.npz` 里 | `worldmodel.datagen.generate batch` 重跑 |
| 振动大表 `data/vibration_table/per_pascal.npy`（108 MB） | 超过 GitHub 单个文件 100 MB 的上限 | `worldmodel.datagen.generate table`（只带了它的说明 `TABLE.json`） |
| 练习题 `practice.npz`（两份，各约 170 MB） | 同上 | `worldmodel.datagen.practice` |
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
- 12-14 第一轮（第 34 节）的新阻力算法，在第二轮（第 35 节）里已经写进样本生成器的设置 `configs/generator.json`：粘力 0、新算法加"粘成的一块连转动也按整块算"、样本里随机的动作和对着团的声阱交叉出现。其中四个取值还等确认，列在第 35 节。
- 改完以后的 48 条小批试算**没有达到两条验收门槛**：65 % 的运行提前停下（门槛是不超过 10 %），12.8 % 的样本里有团一步以后找不到（门槛是不超过 5 %）。原因是音调低的步里团一步走得太远（`figures/20261214_adjust/fig_adjust_batch_cause.png`）。所以大批样本没有重新生成，模型也没有重新训练；`data/20261208_*` 里的样本和 `models/` 里的模型都还是旧算法、带粘力时做的。
- 第 35 节哪些核对通过、哪些没通过、哪些没算，列在那一节"各项核对的结果"的表里；第 34 节的列在它开头的表里。

## 这份同步是怎么做的

`new_microbubble_world_model/tools/sync_to_github.py`：把上面"带了什么"写成一张文件清单，做成一次提交。三个工程本机的文件和各自的 git 记录都没有动。
