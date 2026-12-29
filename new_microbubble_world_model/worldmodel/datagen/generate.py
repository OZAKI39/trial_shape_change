"""造样本的命令行入口。

用法（在本工程根目录；PYTHONPATH 里要有本工程、仿真器工程根目录、跟踪程序所在目录，见 README）：
    python -m worldmodel.datagen.generate table   SITE_JSON                      建振动大表（只需一次）
    python -m worldmodel.datagen.generate run     SITE_JSON OUT_DIR SEED [STEPS [CHANGES_JSON]]
                                                                                 跑一条运行（STEPS：只跑前几步，试跑用）
    python -m worldmodel.datagen.generate batch   SITE_JSON OUT_DIR FIRST LAST WORKERS [CHANGES_JSON]
                                                                                 成批跑 SEED = FIRST … LAST − 1，同时跑 WORKERS 条
    python -m worldmodel.datagen.generate collect OUT_DIR                        把跑完的运行汇总成一个数据文件
    python -m worldmodel.datagen.generate retake  OUT_DIR WORKERS                从跑完的运行重新取"主要的团 + 近邻"样本
                                                                                 （不重跑仿真；写 OUT_DIR/dataset_main_clump.npz）
    python -m worldmodel.datagen.generate prefix  SITE_JSON RUN_FOLDER STEP OUT_DIR
                                                                                 把一条算完的运行重算到第 STEP 步开始之前，留下存档（见下“读档分叉”）
    python -m worldmodel.datagen.generate fork    SITE_JSON STATES_JSON OUT_DIR STATE CANDIDATE
                                                                                 清单里第 STATE 个起点换成第 CANDIDATE 个候选动作再走几步
    python -m worldmodel.datagen.generate forks   SITE_JSON STATES_JSON OUT_DIR WORKERS
                                                                                 成批跑清单里全部的 prefix 和 fork，同时跑 WORKERS 个
    python -m worldmodel.datagen.generate target  SITE_JSON TARGETS_JSON OUT_DIR INDEX
                                                                                 造清单里第 INDEX 个大团靶子的起点（见下“大团靶子”）

SITE_JSON：这台机器上的路径和算力设置（configs/site_laptop.json、configs/site_server.json）。
CHANGES_JSON：可以不给。给了就是一个只写"要改的数"的文件，形如 {"start": {"bubbles_per_group": 16}}，盖在
configs/generator.json 上（做对比时用）；每条运行实际用的整份配置都记在它的 RUN.json 里。
一条运行写在 OUT_DIR/runs/run_<SEED 六位>/：
    RUN.json         这条运行的全部说明：画面位置、起始状态、是否跑完、用时
    start.npz        起始状态（粒子和它们代表的泡）
    knobs.npz        每一步的旋钮；配置里有 designed（设计的动作）时另有这条运行的动作表（datagen/designed.py 的 draw_plan）
    trajectory.npz   每 20.4 毫秒一次的粒子位置
    objects.npz      跟踪程序找到的泡泡团（每帧每个一行）、事件、轮廓
    samples.npz      按步取好的样本
    sim/             仿真器自己的输出（SUMMARY.json、trajectory.h5）；只有配置里没有 designed、整条运行一次算完时才有
    parts/step_XX/sim/   配置里有 designed 的运行一步一步交给仿真器（见下），每一步的输出各放一个文件夹，XX = 第几步；
                         这一步里有粒子离场、要接着算时，后面每一次的输出在 parts/step_XX_cYY/sim/（YY = 这一步里的第几次，从 1 数）
    resume.pkl、resume_frames/   没算完的运行的存档（见下“断了接着算”）；RUN.json 写完以后删掉
    ERROR.txt、STOP  成批跑时看护的主程序留下的（见下“成批跑的看护”）：子进程出过什么事；STOP = 这条运行卡住过，被停下了
已经有 RUN.json 的运行，成批跑时跳过；没有 RUN.json 但有存档的运行从存档的那一步接着算；两样都没有的半截文件夹清掉重算。
成批跑时每条运行的输出（run 命令打印的摘要、出错信息、出事时的调用栈）接在 OUT_DIR/logs/run_<SEED 六位>.log 后面。

成批跑的看护（2026-12-19 起，“控制器的改动清单（第一轮）”改动 1；watch，batch 和 forks 都用它）：每条运行单开一个子进程
（python -m worldmodel.datagen.generate run …，解释器和它的选项同主程序，单线程），主程序每隔 POLL_S 秒把在跑的子进程看一遍。
    子进程没了      退出码不是 0（程序出错是 1；被信号结束时是哪个信号）：写进这条运行的 ERROR.txt；文件夹里有存档时从存档再启动
                    一次，只一次。以前用进程池，子进程被直接结束时主程序会一直空等。
    卡住了          超过配置的 watch.stall_s 秒没有算完新的一步（看存档 resume.pkl 的修改时间；这一次启动以后还没有新存档时
                    从启动算起）：主程序给子进程发 SIGABRT 结束它，在文件夹里写 STOP，也记进 ERROR.txt，再从存档启动一次。in_parts
                    读到 STOP 就不再交给仿真器，这条运行按“停下”收尾（RUN.json 的 simulation：ended = stopped，status = STALLED，
                    reason 写第几步超时），算完的整步照常取样本。仿真器自己的时限（simulation.budget_s）只在每个小步开头看表，
                    一个小步里面出不来时管不到，所以另设这一道。还没有存档就卡住的运行（第 0 步里）没有算完的整步，只记 ERROR.txt。
    调用栈          子进程开着 PYTHONFAULTHANDLER：崩溃、被 SIGABRT 结束时把 Python 的调用栈写进它的日志。
配置的 watch 一节只给看护用，不影响算出来的数：存档对不对得上（read_checkpoint）不看它，所以加上它以前留下的存档照样能接着算。

断了接着算（2026-12-15 起，“加快预训练数据生成的改动清单”改动 2；只有配置里有 designed、一步一步交给仿真器的运行）：
每算完一步旋钮，in_parts 把这一刻的状态存进这条运行的文件夹。resume.pkl 是整份重写的一小份：下一步的序号、全部粒子的位置和
还在不在场、相机对象（里面有画面噪声的随机数状态）、每次交给仿真器的记录、旋钮和动作表（设计步的那几行是算到那一步才填的）、
声阱对着的粒子和这一段是不是沿用上一段的团、“画面里连着几步没有团”的计数、这条运行的种子和整份配置。resume_frames/step_XX.npz 是这一步里新出的画面和
粒子位置（每步 5 张，第 0 步另带开始那一张），按步追加，不重写前面的；不压缩（带噪声的画面压不动，压一次要 0.4 秒左右，
一步 5 张约 4.6 MB，运行算完就删）。两种文件都是先写到临时文件再改名，写到一半被打断不会
留下坏文件。运行启动时起始状态和旋钮照旧按种子重新生成；文件夹里有存档、而且存档里记的种子和整份配置与这一次相同，就从存档的
那一步接着算（没算完的那一步在 parts/ 里的输出先删掉：仿真器要求输出文件夹事先不存在），否则丢掉存档从头算。每一步本来就是
单独交给仿真器的一次计算，只带粒子位置进去，所以接着算和不打断算出来的样本、旋钮、粒子位置逐个数相同。存档只在一步和一步
之间，一步里面不存；续算过几次记在 RUN.json 的 simulation.resumes，存档一共用了多久记在 simulation.checkpoint_s。
RUN.json 的 seconds 把各次启动的用时加在一起；被打断的那一步已经花掉的时间不在内（进程被杀掉时来不及记）。

配置里有 designed 时（2026-12-14 起；datagen/designed.py），一条运行里随机步和设计步交叉出现（设计步占 0 成的运行全是随机步，
也走这条路）。设计步的声阱要对着团此刻的位置，所以不能把全部旋钮抽好、一次交给仿真器：每一步之前停下，看此刻的画面和粒子位置，
出这一步的旋钮，再接着算（in_parts）。仿真器里一条运行的状态只有粒子的位置，所以接着算就是把上一次结束时的位置当作新的起始状态。
每一次交给仿真器用了多久记在 RUN.json 的 simulation.parts（call_s）里。

粒子走到有壁那一段的尽头时离场（2026-12-14 起，“小批试算之后的改动清单”改动 1；配置的 simulation.open_ends）：有壁那一段的两头
是开口，粒子到了那里是离开了这一段，不是出了错。仿真器不再让整条运行停下，而是正常结束这一次计算，交回是哪几个粒子到了尽头；
in_parts 把它们从起始状态里拿掉，从它们到尽头之前最后算完的那个小步接着算（先算到下一张画面的时刻，再把这一步剩下的算完；
没有重算的小步）。整条运行存下来的粒子位置保持原来的粒子编号，离了场的粒子之后的位置是空值（NaN）；相机画面和取样本的程序
跳过它们。全部粒子都离了场、或者画面里连着几步一个团都没有（配置的 run_end.empty_view_steps）时，这条运行提前结束。
场里还剩粒子、但不到 FEWEST_PARTICLES 个（4 个）时也提前结束（2026-12-15 起）：仿真器算团的形状至少要 4 个粒子，少了就
报错；剩下的这一步没法算完，所以不要，前面算完的整步照常取样本。
（RUN.json 的 ended：all_steps 走完了、no_cluster_in_view、all_particles_left、too_few_particles；stopped = 仿真器出了别的错）。
每条运行的通道壁修正的强弱（配置的 wall；RUN.json 的 wall_strength）在这里抽，写进这条运行的仿真设置。

粒子互相压进对方时，这一步用减半的小步重算（2026-12-14 起，“大批生成前的改动清单”改动 3b；配置的 simulation.overlap_halvings）：
仿真器算完一个小步发现有粒子互相压进了对方时会停下（PRETRAIN_OVERLAP；低音调的步里粒子一个小步走得远，才会碰到）。以前整条
运行就此停下；现在 in_parts 回到这一步开始时的状态（粒子位置、哪些粒子在场、画面），把小步减半重算这一步，存位置的间隔不变；
还是停下就再减半，最多减半 overlap_halvings 次（2 次：0.255、0.1275 毫秒），仍然停下才像以前一样结束这条运行。只有这一步用
短的小步，下一步回到配置里的小步。每一步减半了几次记在动作表的 substep_halvings 和 RUN.json 的 simulation.substep_halvings 里；
被丢掉重算的那几次计算也记在 simulation.parts 里（redone = true），用时照算。

collect、retake 把动作表里每一步的标记（designed.TAGS，和 designed_share）、每一步的总音量（loudness；helmet.py）、这条运行的
wall_strength 按步写进样本文件；标记和总音量只存不喂给模型，wall_strength 是模型的一个输入。

读档分叉（2026-12-19 起，“控制器的改动清单（第一轮）”改动 2）：回到一条算完的运行的某一步，换一个动作再走几步，看同一个状态下
不同的动作各有什么结果。仿真器里一条运行的状态只有粒子的位置，存档里另有相机噪声的随机数状态，所以不用新写仿真的代码：把存档里
后面几步的动作表换掉，照常接着算。清单 STATES_JSON 由 planner/fork_states.py 写：hold（steps = 保持几步，tone_Hz = 音调）、
states（每个起点：run_folder = 原来那条运行的文件夹，step = 第几步分叉，candidates = 各个候选，每个是交给 designed.clean_hold 的
几个数；null = “原样”，动作表不改，核对用；2026-12-20 起也可以是“逐步的一串”：一列 hold.steps 个这样的几个数，每一步一段
clean_hold，每一步开始前重新对准那一刻画面里最大的团，和闭环里一步一段的走法相同，用来写两种声阱轮流开）。清单里另可以有
candidate_numbers：candidates 里的各项依次是第几号候选（不写 = 从 0 数起）；新加的候选接在已有的编号后面时用它，分叉的编号照
候选号算；某个起点自己另写了 candidate_numbers 时，这个起点用它自己的（每个起点算的候选不一样时用）。
prefix_dir：起点的存档在哪个文件夹里（不写 = OUT_DIR/prefix）；起点是别的批里已经造好的大团靶子时用它。
2026-12-28 起（带坡的分叉，README 第 67.7、69 节）清单里的一个起点另可以写三样，都不写时和以前逐项相同：
    run_changes            {节名: {数名: 值}}（同 CHANGES_JSON）：这个起点的各条分叉从分叉那一步起照盖上这几处改动的配置算，
                           比如 {"simulation": {"tilt_deg": 5.0}} = 芯片斜放 5°；分叉之前的步是存档里的，不重算。同一条运行要在几个
                           坡度下各分一遍时，清单里把它列成几个起点，各用各的候选号（分叉的编号照候选号算，不能重）。
    “逐步的一串”里的 "off"  这一步 16 片全关（动作表记成随机步，喇叭的几样旋钮清零）。
    free_drift_candidate   这个起点（同一个坡度）下“全关”的那条分叉的候选号：它的每条分叉的 RUN.json 的 fork 里多记
                           free_drift_from = 那条分叉的编号，retake 抄进样本文件的 free_drift_from 一列（没写的运行是 −1）；
                           模型的“自由漂移”这项输入从那条分叉的头一步量（model/data.py 的 free_drift）。
    prefix   运行算完以后存档就删了，所以先照原来那条运行 RUN.json 里记的种子和整份配置把它重算到第 STEP 步开始之前（起始状态、
             旋钮、动作表按种子重新生成，同 one_run），留下存档。写在 OUT_DIR/prefix/run_<种子六位>/：start.npz、resume.pkl、
             resume_frames/、parts/，算完写 PREFIX.json（不写 RUN.json，collect 不会把它当成一条运行）。第 0 步分叉的起点不用 prefix。
    fork     一个分叉是一条新的运行，写在 OUT_DIR/runs/run_<分叉的编号>/，编号 = 原来的种子 + FORK_STRIDE ×（候选号 + 1）
             （除以 8 的余数和原来的种子相同，按运行划分训练、验证、测试时它和原来那条运行在同一份里）。prefix 的 resume.pkl 复制
             一份、把动作表第 STEP 步起的 hold.steps 步换成候选（designed.clean_hold），resume_frames/ 里旧的画面用链接；第 0 步
             分叉的照种子从头造起始状态，直接改动作表。只算到第 STEP + hold.steps 步开始之前（in_parts 的 until），然后照
             finish_run 收尾。跟踪程序连续看到一个团 camera.FRAMES_TO_CONFIRM 张画面才认它，所以交给跟踪程序的画面在最后多加
             FRAMES_TO_CONFIRM − 1 张（粒子停在最后那一刻，只有相机噪声在变；同 planner/execute.py 的做法），样本只取到最后算完的
             那一步。RUN.json 多一项 fork（seed 原来的种子、step、state、candidate、id 分叉的编号），steps_requested = 要它算到的
             那一步；算完以后自己的存档和 parts/ 删掉。
    forks    先算全部 prefix，再算全部分叉，都由 watch 看着；已经有 PREFIX.json、RUN.json 的跳过。prefix 的存档留着不删。
collect、retake 对分叉只留第 STEP 步以后的样本（前面的步是原来那条运行的重复），seed 一列写分叉的编号，另有两列
fork_state、fork_candidate（2026-12-19 的第二轮起，平常的运行也有这两列，都是 −1，这样分叉和平常的运行可以汇总在同一个文件里）。

大团靶子（2026-12-19 起，“改动清单（第二轮）”改动 2；target）：实验要用的团在 130 微米以上，造样本的运行里几乎没有。不造整批数据，
只造少数几个单独的大团，在它们上面把读档分叉的那几种声阱各试一遍。清单 TARGETS_JSON（configs/large_targets.json）：shape（aspect：
团长得多扁）、settle（先压实的几步各几步）、hold（steps、tone_Hz，同分叉的清单）、targets（每个靶子：seed 运行的编号，bubbles 泡数，long 是不是长的起点，
start 可以不写 = 盖在配置的 start 一节上的数，比如换成 64 个泡一个粒子）。一个起点怎么造：
    长团、放   starts.clump 长一个团（shape.aspect 小于 1 时是压扁的方向竖着的扁团，同 planner/size.py），中心在对准点的正上方、
               最高的泡贴着通道顶；画面中心也在那里，画面里只有它一个团。刚长出来时上下有多厚记在 RUN.json 的 start.thickness_um。分组照造样本的规则（starts.particles_of）。通道壁修正的强弱照造样本的规则按编号抽。
    先压实     刚长出来的团是松的，实验里的团都是压实的。动作表照编号抽好以后，头几步原地换掉（designed.clean_hold）：
               静置 settle.silent_steps 步（16 片全关）；再压 settle.press_steps 步，得到圆的起点；长的起点在这之后再用线形三对压
               settle.line_steps 步，声压为零的那条线顺着那一刻团的长轴（相机画面里最大的团的朝向，算法同
               planner/fork_states.py：连线和长轴最接近垂直的那一对喇叭）。压的那几步怎么压看 settle.press：
               point = 点形三对（清单原来定的；用这条运行抽到的头一对喇叭）。探路时 1 万个泡的团在它的第 2 步里被一下甩出
               约 530 微米，所以正式的起点不用它；
               line_across = 线形三对，每一步开始前看那一刻团的长轴，声压为零的那条线垂直于长轴（连线和长轴最接近平行的那一对），
               一步一步把长的方向压回去；线形三对不甩团，面积能压小两成多。
    留下存档   只算到分叉那一步开始之前（步数 = 压实的几步 + 清单的 steps_after_fork，后面的几步留给分叉和闭环去换；闭环任务的
               步数上限比 steps_after_fork 大时，从起点分出来的那条运行把两张表加长，见 lengthen），写在
               OUT_DIR/prefix/run_<编号六位>/：同一个文件夹既是一条算完的运行（RUN.json、samples.npz 等，同 finish_run），
               又留着存档（resume.pkl、resume_frames/、parts/、start.npz），fork、forks 直接拿它当起点，不用 prefix 重算；
               另写 PREFIX.json：造起点用的时间和内存最高占用、每一步的用时、分叉那一刻相机看到的这个团（面积、等效直径、
               ln(长 ÷ 宽)、朝向、位置）。
"""

import copy
import json
import multiprocessing
import os
import pickle
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
SINGLE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
CHECKPOINT = "resume.pkl"                                   # 一条没算完的运行的存档（in_parts）
CHECKPOINT_FRAMES = "resume_frames"                         # 存档里按步追加的画面和粒子位置
FEWEST_PARTICLES = 4                                        # 仿真器至少要这么多个粒子（microbubble/analysis.py 的 geometry）；场里少于它，运行提前结束
STOP = "STOP"                                               # 看护的主程序停过一条卡住的运行时在它的文件夹里留下的文件（watch、in_parts）
POLL_S = 5.0                                                # 看护的主程序每隔这么久把在跑的子进程看一遍
ABORT_WAIT_S = 30.0                                         # 给卡住的子进程发 SIGABRT 以后等这么久，还不退出就 SIGKILL
FORK_STRIDE = 8_000_000                                     # 分叉的编号 = 原来的种子 + 它 ×（候选号 + 1）；是 8 的倍数，余数不变
SILENT = ("on", "strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa")   # 16 片全关的一步里清零的几样旋钮


def load(site_json, changes_json=None):
    """读这台机器的设置和造样本的配置。changes_json：只写了要改的数的文件（{节名: {数名: 值}}），盖在配置上。"""
    site = json.loads(Path(site_json).read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    if changes_json:
        for section, values in json.loads(Path(changes_json).read_text()).items():
            cfg[section].update(values)
    return site, cfg


def build_table(site_json):
    from . import helmet, vibration

    site, cfg = load(site_json)
    os.chdir(site["simulator_root"])  # 仿真器缓存的 APECSS 库路径是相对它的根目录记的
    meta = vibration.build(Path(site["simulator_root"]), cfg, helmet.tones_Hz(cfg["knobs"]), site["table_dir"],
                           site["apecss_dir"], site["apecss_threads"])
    print("table built:", len(meta["radii_m"]), "radii,", len(meta["tones_Hz"]), "tones,", meta["levels"], "levels,",
          meta["seconds_total"], "s")


def apparatus(site, cfg):
    """这份配置用的通道和声源清单：(仿真器的通道对象, 16 片圆片的清单)。配置的 chip 里有 vessel 时通道是一段血管（vessel/lumen.py：
    管壁是三角面，摆在 vessel.scene_at_m 处），没有时是芯片。"""
    from . import chip, helmet

    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    if "vessel" in cfg["chip"]:
        from ..vessel import lumen

        return lumen.cavity(cfg["chip"]["vessel"]), discs
    return chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]), discs


def prepare(site, cfg, seed):
    """一条运行开算之前按种子定下来的东西：画面位置、起始状态、旋钮、动作表（同一个种子、同一份配置得到同样的）。
    配置里有 wall 时把这条运行的通道壁修正的强弱写进 cfg["simulation"]["wall_strength"]（改的是传进来的 cfg）。
    返回 dict：cavity、discs（apparatus）、view_centre_y_m、start、start_record（starts.make_start）、knobs（helmet.draw_knobs）、
    plan（designed.draw_plan；配置里没有 designed 时是 None）。"""
    import workflows.f10ag as f10ag

    from . import chip, designed, helmet, starts

    root = Path(site["simulator_root"])
    policy = f10ag.load_pretrain_policy(root)
    cavity, discs = apparatus(site, cfg)
    stem = chip.walled_stem(cavity)
    reach = cfg["camera"]["view_centre_range_m"]
    view_centre_y_m = float(np.random.default_rng([seed, 4]).uniform(-reach, reach))
    start, start_record = starts.make_start(seed, policy, cfg, stem, view_centre_y_m, root, site["table_dir"])
    knobs = helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"])
    plan = designed.draw_plan(seed, cfg, len(discs)) if "designed" in cfg else None
    if "wall" in cfg:  # 这条运行的通道壁修正的强弱
        cfg["simulation"]["wall_strength"] = float(np.random.default_rng([seed, 7]).uniform(*cfg["wall"]["strength_range"]))
    return dict(cavity=cavity, discs=discs, view_centre_y_m=view_centre_y_m, start=start, start_record=start_record, knobs=knobs, plan=plan)


def one_run(site_json, out_dir, seed, steps=None, changes_json=None):
    """一条运行的全过程：画面位置 → 起始状态 → 旋钮 → 仿真 → 相机画面 → 跟踪 → 样本。返回 RUN.json 的内容。"""
    begin = time.perf_counter()
    site, cfg = load(site_json, changes_json)
    if steps is not None:
        cfg["knobs"]["steps_per_run"] = steps
    folder = Path(out_dir) / "runs" / f"run_{seed:06d}"
    folder.mkdir(parents=True, exist_ok=True)                     # 有存档的运行，文件夹已经在了
    made = prepare(site, cfg, seed)
    return finish_run(site, cfg, made["cavity"], made["discs"], folder, seed, made["view_centre_y_m"], made["start"], made["start_record"],
                      made["knobs"], begin, made["plan"])


def write_whole(path, write):
    """先写到临时文件再改名：写到一半被打断时不会留下半截的坏文件。write(文件对象) 负责写内容。"""
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as handle:
        write(handle)
    os.replace(part, path)


def identity(cfg):
    """一份配置里决定算出来的数的那一部分，写成一行字（存档里记的就是它）：只给看护用的 watch 一节不算在内。"""
    return json.dumps({section: values for section, values in cfg.items() if section != "watch"}, sort_keys=True)


def read_checkpoint(folder, seed, cfg):
    """读一条运行的存档（in_parts 每算完一步写的 resume.pkl）。没有存档、或者存档里记的种子、配置（identity）和这一次不同时返回 None。"""
    if not (folder / CHECKPOINT).is_file():
        return None
    with open(folder / CHECKPOINT, "rb") as handle:
        state = pickle.load(handle)
    return state if state["seed"] == seed and state["config"] == identity(cfg) else None


def in_parts(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, adhesion_force_N, knobs, plan, begin=None, until=None, linger=0):
    """有动作表的运行的仿真：每一步之前停下；是设计步（或捞回来的那一步）就按团此刻的位置出这一步的旋钮，再交给仿真器算这一步。
    配置里写了 helmet.follows 时（datagen/helmet.py 开头）每个设计步开始时 helmet 整体平移到对着的团的中心，这一步的声场照平移以后的
    圆片清单算；每一步 helmet 在哪记在动作表的 helmet_at_m（步 × 3，米）。不写时 helmet 在原点不动，走的是同一段程序。
    配置里写了 camera.follows 时画面跟着团走：每个设计步开始时把画面平移到对着的团的中心在画面正中（水平两个方向，挪整数个像素），
    这一步的各张画面都这样拍；每一步画面从原来的地方挪开了多少记在动作表的 view_at_m（步 × 3，米；第三个数是 0）。相机的程序
    不改：交给它的是“粒子的位置 − 画面挪开的量”。不写时画面不动（挪开的量一直是 0），走的是同一段程序。
    knobs、plan 里设计步的那几行在这里填上（没算到的设计步，knobs 里留着随机抽的那一份，没有用过）。
    有粒子到了尽头时（仿真器的 status 是 PARTICLES_AT_END）把它们拿掉，从停下的那个小步接着算这一步剩下的（见本文件开头）。
    拿掉以后场里不到 FEWEST_PARTICLES 个粒子时，不再交给仿真器：这条运行到此为止（ended = too_few_particles），没算完的这一步不要。
    有粒子互相压进对方时（PRETRAIN_OVERLAP），回到这一步开始时的状态，小步减半重算这一步（见本文件开头）。
    文件夹里有 STOP 时（看护的主程序停过这条运行，见本文件开头）不再交给仿真器：ended = stopped，status = STALLED，reason 写第几步超时。
    until：只算到第 until 步开始之前为止（读档分叉用；不写 = 算到旋钮的最后一步），这样结束的也记 ended = all_steps。
    linger：算完以后再多画这么多张画面接在 pictures 后面，粒子停在最后那一刻、只有相机噪声在变（times_s、positions_m 里没有它们）。
    返回 (times_s, positions_m, summary, pictures)，都只含算完的整步；positions_m 是全部粒子的（离了场的是空值）。
    summary 的各项是各次合起来的（用时、小步数相加，每个小步各部分的用时按小步数平均），另有 ended（这条运行怎么结束的）、
    particles_left（一共有几个粒子离了场）、substep_halvings（算过的每一步小步减半了几次）、parts：每一次是第几步、交进去几个
    粒子、算完几个小步、有几个粒子到了尽头、用时 call_s（秒，含建力的计算对象）、小步减半了几次（halvings）、这一次的结果是不是
    被丢掉重算了（redone）；开了“旧分解 + 迭代修正”时 coupling_reuse 是各次的记数加起来的；contact_rows 是接触步每个小步平均的
    对数（按小步数平均）和一共补了几轮（simulate.run）。
    begin：这条运行在这个进程里开始的时刻（time.perf_counter()）。给了就每算完一步存档、文件夹里有对得上的存档时从那一步接着算
    （见本文件开头“断了接着算”），summary 里另有 resumes（续算过几次）、checkpoint_s（存档一共用了多久）、
    earlier_s（以前几次启动到最后一次存档为止用掉的时间：total 全部，prepare 其中造起始状态和旋钮的）。不给 = 不存档也不读存档。"""
    from . import camera, chip, designed, helmet, simulate

    sim, steps = cfg["simulation"], len(knobs["tone_Hz"])
    coarse_per_knob, coarse_every = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]), sim["save_every_steps"]
    frames_per_step = coarse_per_knob // coarse_every
    stem = chip.walled_stem(cavity)
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    plan["target_particles"] = np.zeros((steps, len(bubbles)), bool)
    shots = camera.Pictures(start["radii_m"], view_centre_y_m, cfg["camera"], seed)
    now_m = np.array(start["positions_m"], float)                 # 全部粒子此刻的位置；离了场的是空值
    here = np.ones(len(bubbles), bool)                            # 还在场的粒子
    view_m = np.zeros(3)                                          # 画面此刻从原来的地方挪开了多少（米）；画面不跟团走时一直是 0
    positions_m = [now_m.copy()]                                  # 每张画面那一刻的位置
    pictures = [shots.add((now_m - view_m)[None])[0]]
    sounds = {}                                                   # 算过的留着：每个音调的 helmet.unit_sound

    def unit(tone_Hz):
        if tone_Hz not in sounds:
            sounds[tone_Hz] = helmet.unit_sound(discs, tone_Hz, stem, cfg["helmet"], site["field"], site["device"])
        return sounds[tone_Hz]

    at_m = np.zeros(3)                                            # helmet 的对准点此刻在哪（芯片坐标，米）；helmet 不跟团走时一直是原点
    target, parts, n, empty, ended = np.zeros(len(bubbles), bool), [], 0, 0, None
    last, stalled = steps if until is None else until, None       # 算到哪一步为止；被看护停下的是第几步（没有 = None）
    kept = False                                                  # 这一段的声阱是不是沿用上一段对着的团（每一段开头定）
    entered = time.perf_counter()
    saved, resumes, checkpoint_s, earlier = 0, 0, 0.0, dict(total=0.0, prepare=0.0)   # saved：已经存进存档的画面张数
    state = read_checkpoint(folder, seed, cfg) if begin is not None else None
    if state is not None:                                         # 从存档接着算
        n, ended, empty, target, kept, now_m, here, shots, parts = (
            state[key] for key in ("next_step", "ended", "empty", "target", "kept", "now_m", "here", "shots", "parts"))
        for mine, stored in ((knobs, state["knobs"]), (plan, state["plan"])):   # 调用者手里的这两份接着用，原地换成存档里的
            mine.clear()
            mine.update(stored)
        positions_m, pictures = [], []
        for k in range(n):
            with np.load(folder / CHECKPOINT_FRAMES / f"step_{k:02d}.npz") as frames:
                positions_m.extend(frames["positions_m"])
                pictures.extend(frames["pictures"])
        saved, resumes, checkpoint_s = len(positions_m), state["resumes"] + 1, state["checkpoint_s"]
        if n and "helmet_at_m" in plan:
            at_m = plan["helmet_at_m"][n - 1]
        if n and "view_at_m" in plan:
            view_m = plan["view_at_m"][n - 1]
        earlier = dict(total=state["elapsed_s"], prepare=state["prepare_s"])
        for unfinished in (folder / "parts").glob(f"step_{n:02d}*"):      # 没算完的那一步留下的输出
            shutil.rmtree(unfinished)
    elif begin is not None:                                       # 没有存档，或者存档是另一种设置下的：从头算
        (folder / CHECKPOINT).unlink(missing_ok=True)
        for old in ("parts", CHECKPOINT_FRAMES):
            shutil.rmtree(folder / old, ignore_errors=True)
        (folder / CHECKPOINT_FRAMES).mkdir()
    while n < last and ended is None:
        if (folder / STOP).is_file():                             # 看护的主程序停过这条运行（这一步一直没算完）：不再交给仿真器
            ended, stalled = "stopped", n
            break
        if plan["step_class"][n] != designed.RANDOM:
            if plan["hold_step"][n] == 0:                         # 一段的开头：沿用上一段的团（它还有粒子在画面里时），或者重新挑一个
                kept = bool(plan["keep_target"][n]) and bool((target & camera.pixels(now_m - view_m, view_centre_y_m, cfg["camera"])[2]).any())
                if not kept:
                    target = designed.pick_target(pictures[-1], now_m - view_m, view_centre_y_m, cfg, plan["target_pick"][n])
            target = target & here
            if target.any():
                centre_m = np.average(now_m[target], axis=0, weights=bubbles[target])
                at_m = helmet.aim_point(cfg["helmet"], centre_m)  # helmet 跟着团走时：这一步开始时挪到团的中心
                if cfg["camera"].get("follows"):                  # 画面跟着团走：这一步开始时挪到团的中心在画面正中
                    view_m = view_onto(centre_m, view_centre_y_m, cfg["camera"])
                one, plan["aim_m"][n] = designed.command(plan, n, centre_m, discs, stem, cfg, unit)
                for name, value in one.items():
                    knobs[name][n] = value
                knobs["loudness"][n] = 1.0                        # 总音量只乘在随机步上；设计步、捞回来的一步记 1
                plan["target_centre_m"][n], plan["target_particles"][n], plan["target_kept"][n] = centre_m, target, kept
            else:
                designed.unaimed(plan, n)
        if cfg["helmet"].get("follows"):                          # 这一步 helmet 在哪记进动作表（没有重新对准的步留在上一步的地方）
            plan.setdefault("helmet_at_m", np.full((steps, 3), np.nan))[n] = at_m
        if cfg["camera"].get("follows"):                          # 这一步画面挪开了多少记进动作表（同上）
            plan.setdefault("view_at_m", np.zeros((steps, 3)))[n] = view_m
        placed = helmet.moved(discs, at_m)                        # 这一步算声场用的圆片清单：整体平移到对准点上
        # 这一步开始时的状态：有粒子互相压进对方时回到这里，用减半的小步重算这一步
        at_start = (now_m.copy(), here.copy(), copy.deepcopy(shots), len(positions_m), len(parts))
        halvings, again = 0, True
        while again:
            again, finer = False, 2 ** halvings
            step_s, steps_per_knob, every = sim["fixed_step_s"] / finer, coarse_per_knob * finer, coarse_every * finer
            done, calls = 0, 0                                    # 这一步已经算完几个小步、交给仿真器几次
            while done < steps_per_knob and here.sum() >= FEWEST_PARTICLES and ended is None and not again:
                # 不在存画面的时刻上（刚有粒子离了场）：先只算到下一张画面；否则把这一步剩下的算完
                span = every - done % every if done % every else steps_per_knob - done
                name = f"step_{n:02d}" + (f"_h{halvings}" if halvings else "") + (f"_c{calls:02d}" if calls else "")
                began = time.perf_counter()
                part_s, part_m, summary = simulate.run(
                    site, cfg, cavity, placed, simulate.remaining(start, here, now_m[here]), adhesion_force_N,
                    dict({key: values[n:n + 1] for key, values in knobs.items()}, duration_s=np.array([span * step_s])),
                    folder / "parts" / name, f"{folder.name}_{name}", step_s)
                at_end = summary.pop("particles_at_end", [])
                parts.append(dict(summary, step=n, particles=int(here.sum()), particles_at_end=len(at_end), call_s=time.perf_counter() - began,
                                  halvings=halvings, redone=False))
                stamps = done + np.rint(part_s / step_s).astype(int)               # 存下来的各个状态是这一步的第几个小步
                for stamp, state in zip(stamps[1:], part_m[1:]):
                    now_m[here] = state
                    if stamp % every == 0:                        # 落在画面时刻上的才是画面；另一种是粒子到尽头之前最后算完的那个小步
                        positions_m.append(now_m.copy())
                        pictures.append(shots.add((now_m - view_m)[None])[0])
                done, calls = int(stamps[-1]), calls + 1
                if summary["status"] == "PARTICLES_AT_END":
                    now_m[np.flatnonzero(here)[at_end]] = np.nan
                    here[np.flatnonzero(here)[at_end]] = False
                elif "PRETRAIN_OVERLAP" in str(summary["reason"]) and halvings < sim.get("overlap_halvings", 0):
                    again, halvings = True, halvings + 1          # 粒子互相压进了对方：回到这一步开始时的状态，小步减半重算
                    now_m, here, shots = at_start[0].copy(), at_start[1].copy(), copy.deepcopy(at_start[2])
                    del positions_m[at_start[3]:], pictures[at_start[3]:]
                    for part in parts[at_start[4]:]:
                        part["redone"] = True
                elif summary["status"] != "PASS":
                    ended = "stopped"
        plan["substep_halvings"][n] = halvings
        if ended is None and not here.any():                      # 全部粒子都离了场：这一步剩下的画面是空的，这条运行到此为止
            for _ in range(frames_per_step - done // every):
                positions_m.append(now_m.copy())
                pictures.append(shots.add((now_m - view_m)[None])[0])
            ended = "all_particles_left"
        elif ended is None and here.sum() < FEWEST_PARTICLES:     # 场里只剩一两个、三个粒子：仿真器算不了，这条运行到此为止
            ended = "too_few_particles"                           # 这一步没算完时，它的画面在返回前去掉（只留算完的整步）
        n += 1
        if "run_end" in cfg and ended is None:                    # 画面里连着几步一个团都没有：提前结束
            empty = 0 if len(camera.largest_blobs(pictures[-1], cfg["camera"]["background_grey"], 1)[1]) else empty + 1
            if empty == cfg["run_end"]["empty_view_steps"]:
                ended = "no_cluster_in_view"
        if begin is not None:                                     # 存档：这一步新出的画面和位置追加着存，其余的整份重写
            saving = time.perf_counter()
            write_whole(folder / CHECKPOINT_FRAMES / f"step_{n - 1:02d}.npz",
                        lambda handle: np.savez(handle, positions_m=np.array(positions_m[saved:]), pictures=np.array(pictures[saved:])))
            saved = len(positions_m)
            state = dict(seed=seed, config=identity(cfg), next_step=n, ended=ended, empty=empty, target=target, kept=kept,
                         now_m=now_m, here=here, shots=shots, parts=parts, knobs=knobs, plan=plan, resumes=resumes,
                         checkpoint_s=checkpoint_s + time.perf_counter() - saving,
                         elapsed_s=earlier["total"] + time.perf_counter() - begin, prepare_s=earlier["prepare"] + entered - begin)
            write_whole(folder / CHECKPOINT, lambda handle: pickle.dump(state, handle))
            checkpoint_s += time.perf_counter() - saving
    ended = ended or "all_steps"
    whole = (len(positions_m) - 1) // frames_per_step * frames_per_step + 1        # 只留算完的整步
    total = sum(part["accepted_steps"] for part in parts)
    counted = [part for part in parts if not part["redone"]]                        # 没有被丢掉重算的那些次
    kinds = dict(all_steps="PASS", no_cluster_in_view="ENDED_NO_CLUSTER_IN_VIEW", all_particles_left="ENDED_ALL_PARTICLES_LEFT",
                 too_few_particles="ENDED_TOO_FEW_PARTICLES")
    status, reason = kinds.get(ended, parts[-1]["status"]), parts[-1]["reason"] if ended == "stopped" else None
    if stalled is not None:
        status, reason = "STALLED", f"第 {stalled + 1} 步超时（STALLED）：超过 watch.stall_s 没有算完，被成批跑的看护停下"
    summary = dict(
        parts[-1], status=status, reason=reason, ended=ended,
        particles_left=int((~here).sum()), substep_halvings=plan["substep_halvings"][:n].tolist(),
        completed_s=sum(part["completed_s"] for part in counted), requested_s=float(knobs["duration_s"].sum()),
        accepted_steps=total, wall_s=sum(part["wall_s"] for part in parts),
        step_ms={key: sum(part["step_ms"].get(key, 0.0) * part["accepted_steps"] for part in parts) / max(total, 1)
                 for key in sorted({key for part in parts for key in part["step_ms"]})},
        min_collective_singular_value=min(part["min_collective_singular_value"] for part in parts),
        steps_failing_gates={gate: sum(part["steps_failing_gates"].get(gate, 0) for part in parts)
                             for gate in sorted({gate for part in parts for gate in part["steps_failing_gates"]})},
        coupling_reuse={key: sum(part["coupling_reuse"][key] for part in parts) for key in parts[-1]["coupling_reuse"]}
        if parts[-1].get("coupling_reuse") else None,
        contact_rows=dict({key: sum(part["contact_rows"].get(key, 0.0) * part["accepted_steps"] for part in parts) / max(total, 1)
                           for key in ("candidates", "solver", "active")},
                          refill_rounds=sum(part["contact_rows"].get("refill_rounds", 0) for part in parts)),
        parts=[{key: part[key] for key in ("step", "particles", "accepted_steps", "particles_at_end", "status", "wall_s", "call_s", "halvings",
                                           "redone")} for part in parts])
    del summary["step"], summary["particles"], summary["particles_at_end"], summary["call_s"], summary["halvings"], summary["redone"]
    if begin is not None:
        summary.update(resumes=resumes, checkpoint_s=checkpoint_s, earlier_s=earlier)
    times_s = np.arange(whole) * coarse_every * sim["fixed_step_s"]
    shown = np.array(pictures[:whole])
    if linger:                                                    # 最后那一刻再多看几张：粒子不动，只有相机噪声在变
        shown = np.concatenate([shown, shots.add(np.repeat((positions_m[whole - 1] - view_m)[None], linger, axis=0))])
    return times_s, np.array(positions_m[:whole]), summary, shown


def finish_run(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, start_record, knobs, begin, plan=None, until=None, fork=None,
               keep=False):
    """一条运行从“起始状态和旋钮都有了”往后的全过程：存起始状态和旋钮 → 仿真 → 相机画面 → 跟踪 → 样本 → RUN.json。
    one_run 用它；起始状态不是按造样本的规则抽的运行也用它（planner/size.py 的单个大团），写出来的文件夹和造样本的一样。
    folder：这条运行的文件夹（已经建好）；begin：这条运行开始的时刻（time.perf_counter()）。
    plan：这条运行的动作表（designed.draw_plan）；不写 = 全部照 knobs 一次算完。有动作表的运行每算完一步存档，被打断后
    再启动时从存档接着算（in_parts）；RUN.json 写完以后存档删掉。
    until、fork（读档分叉用，见本文件开头；要有动作表）：只算到第 until 步开始之前，交给跟踪程序的画面在最后多加
    camera.FRAMES_TO_CONFIRM − 1 张停住的；fork 原样记进 RUN.json。keep：算完以后存档留着不删（大团靶子的起点用，target）。
    返回 RUN.json 的内容。"""
    from . import camera, designed, samples, simulate

    np.savez_compressed(folder / "start.npz", **start)
    prepared = time.perf_counter()
    earlier = dict(total=0.0, prepare=0.0)                        # 以前几次启动用掉的时间（只有从存档接着算的运行不是 0）

    # 只用跑完的整步：每步 frames_per_step 张画面，第 0 张是起始状态
    sim = cfg["simulation"]
    steps_per_knob = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"])
    frames_per_step = steps_per_knob // sim["save_every_steps"]
    if plan is None:
        times_s, positions_m, summary = simulate.run(site, cfg, cavity, discs, start, start_record["adhesion_force_N"], knobs,
                                                     folder, folder.name)
        simulate_s = time.perf_counter() - prepared
        done = summary["accepted_steps"] // steps_per_knob
        times_s, positions_m = times_s[:done * frames_per_step + 1], positions_m[:done * frames_per_step + 1]
        pictures = camera.frames(positions_m, start["radii_m"], view_centre_y_m, cfg["camera"], seed)
        np.savez_compressed(folder / "knobs.npz", **knobs)
    else:
        times_s, positions_m, summary, pictures = in_parts(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start,
                                                           start_record["adhesion_force_N"], knobs, plan, begin, until,
                                                           0 if until is None else camera.FRAMES_TO_CONFIRM - 1)
        earlier = summary.pop("earlier_s")
        simulate_s = sum(part["call_s"] for part in summary["parts"])
        done = (len(times_s) - 1) // frames_per_step
        np.savez_compressed(folder / "knobs.npz", **knobs, **plan)
    np.savez_compressed(folder / "trajectory.npz", times_s=times_s, positions_m=positions_m.astype(np.float32),
                        radii_m=start["radii_m"])
    view_at_m = view_of_frames({} if plan is None else plan, len(pictures), frames_per_step, done)   # 每张画面拍的时候画面挪开了多少
    objects, events, contours = camera.track(pictures, cfg["camera"]["background_grey"])
    points = [(frame, ident, contour.reshape(-1, 2)) for frame in sorted(contours) for ident, contour in contours[frame]]
    np.savez_compressed(
        folder / "objects.npz", **objects,
        events=json.dumps([dict(frame=int(e["frame"]), type=e["type"], ids=[int(i) for i in e["ids"]], result=int(e["result"]))
                           for e in events]),
        contour_frame=np.array([p[0] for p in points], np.int32), contour_id=np.array([p[1] for p in points], np.int32),
        contour_offset=np.cumsum([0] + [len(p[2]) for p in points]),
        contour_xy=np.concatenate([p[2] for p in points]).astype(np.int16) if points else np.zeros((0, 2), np.int16),
    )
    # 每一步开始那张画面里，每个粒子属于哪个泡泡团；每个粒子代表几个泡
    owners = np.array([camera.owners(positions_m[k * frames_per_step] - view_at_m[k * frames_per_step], view_centre_y_m, cfg["camera"],
                                     contours.get(k * frames_per_step, [])) for k in range(done + 1)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    made = samples.from_run(objects, owners, bubbles, view_centre_y_m, cfg["camera"], done, frames_per_step,
                            cfg["samples"]["clumps_in"], cfg["samples"]["slots_out"], view_at_m)
    if plan is not None:  # 设计步对准的是交给模型的第几个团、一步以后还看不看得见
        aimed = [samples.aimed_at(owners[k], owners[k + 1], made["before_id"][k], plan["target_particles"][k], bubbles) for k in range(done)]
        made.update(target_slot=np.array([slot for slot, _ in aimed], np.int32), target_seen=np.array([seen for _, seen in aimed], np.float32))
    # 每个团的泡在这一步里有几成从尽头离了场、几成还在场但到了画面外面；这一步一共多少个泡离场
    here, in_view = at_step_ends(positions_m - view_at_m[:len(positions_m), None], frames_per_step, done, view_centre_y_m, cfg["camera"])
    went = [samples.gone(owners[k], made["before_id"][k], bubbles, here[k + 1], in_view[k + 1]) for k in range(done)]
    made.update(left_fraction=np.array([left for left, _ in went]).reshape(done, -1), outside_fraction=np.array([out for _, out in went]).reshape(done, -1),
                left_bubbles=np.array([bubbles[here[k] & ~here[k + 1]].sum() for k in range(done)], np.int32))
    np.savez_compressed(folder / "samples.npz", **made)
    total_s, prepare_s = earlier["total"] + time.perf_counter() - begin, earlier["prepare"] + prepared - begin

    record = dict(
        seed=seed, view_centre_y_m=view_centre_y_m, wall_strength=sim.get("wall_strength", 0.0), start=start_record,
        steps_requested=cfg["knobs"]["steps_per_run"] if until is None else until,
        steps_done=int(done), frames=len(times_s), simulation=summary,
        events={kind: sum(e["type"] == kind for e in events) for kind in ("merge", "split", "appear", "lost", "enter", "exit")},
        seconds=dict(prepare=prepare_s, simulate=simulate_s, camera_and_samples=total_s - prepare_s - simulate_s),
        site=site, config=cfg,
    )
    if plan is not None:
        record["designed"] = dict(designed_share=plan["designed_share"], base_pair=plan["base_pair"],
                                  steps_by_class=np.bincount(plan["step_class"][:done], minlength=3).tolist())
    if fork is not None:
        record["fork"] = fork
    (folder / "RUN.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    if plan is not None and not keep:  # 算完了，存档用不着了
        (folder / CHECKPOINT).unlink()
        shutil.rmtree(folder / CHECKPOINT_FRAMES)
    return record


def view_onto(centre_m, view_centre_y_m, camera_cfg):
    """画面跟着团走时（in_parts）：把团的中心 centre_m（米）放到画面正中，画面要从原来的地方（x = 0、y = view_centre_y_m）挪开多少
    （3 个数，米；只挪水平两个方向，挪整数个像素，这样挪前挪后像素的格子对得上）。"""
    px_m = camera_cfg["um_per_px"] * 1e-6
    return np.array([np.round(centre_m[0] / px_m) * px_m, np.round((centre_m[1] - view_centre_y_m) / px_m) * px_m, 0.0])


def view_of_frames(plan, frames, frames_per_step, steps):
    """每张画面拍的时候画面从原来的地方挪开了多少（frames × 3，米）。plan：动作表（或者存下来的 knobs.npz），画面跟着团走的运行里有
    view_at_m（步 × 3，in_parts 记的）；没有这一项 = 画面没有挪过，全是 0。第 0 张是起始状态，没有挪；以后每一步的各张（连同这一步
    结束、也就是下一步开始的那一张）都照这一步的挪法拍；算完的 steps 步以后多拍的那几张停住的画面（in_parts 的 linger）照最后一步的。"""
    if "view_at_m" not in plan or steps == 0:
        return np.zeros((frames, 3))
    step = np.minimum(np.maximum(np.arange(frames) - 1, 0) // frames_per_step, steps - 1)
    return np.where(np.arange(frames)[:, None] > 0, np.asarray(plan["view_at_m"])[step], 0.0)


def at_step_ends(positions_m, frames_per_step, steps, view_centre_y_m, camera_cfg):
    """每一步开始（也就是上一步结束）那张画面那一刻，每个粒子还在不在场、在不在画面里：两个（步数 + 1）× 粒子的 bool 数组。
    positions_m：交给相机的位置（画面跟着团走时已经减去画面挪开的量）。"""
    from . import camera

    at = positions_m[:steps * frames_per_step + 1:frames_per_step]
    return np.isfinite(at[:, :, 0]), np.array([camera.pixels(x, view_centre_y_m, camera_cfg)[2] for x in at])


def launch(words, log):
    """启动一个子进程：python -m worldmodel.datagen.generate <words>。解释器和它的选项（-B、-W …）同主程序；每个进程只用一个线程
    （线程数要在载入 numpy 之前定好）；开着 PYTHONFAULTHANDLER；输出接在 log 这个文件后面。返回 subprocess.Popen。"""
    options = sys.orig_argv[1:sys.orig_argv.index("-m")]
    env = dict(os.environ, PYTHONFAULTHANDLER="1", **dict.fromkeys(SINGLE_THREAD, "1"))
    with open(log, "ab") as handle:
        return subprocess.Popen([sys.executable, *options, "-m", "worldmodel.datagen.generate", *map(str, words)],
                                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, env=env)


def modified(path):
    """文件最后一次改动的时刻（time.time() 的秒）；没有这个文件时是 0。"""
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return 0.0


def watch(jobs, workers, stall_s):
    """成批跑的看护（见本文件开头）：同时最多开 workers 个子进程把 jobs 算完，每隔 POLL_S 秒看一遍；一个 job 有了最后的结果
    （算完了，或者出了事又不再启动）就交回它的名字。
    jobs：[(名字, 这条运行的文件夹, generate 后面的那几个词, 日志文件), ...]；stall_s：超过这么多秒没有算完新的一步算卡住。
    出过事的 job 在它的文件夹里留下 ERROR.txt（每件事一行）；卡住的另留下 STOP。子进程没了、卡住各自最多从存档再启动一次。"""
    waiting, running = list(jobs), {}
    while waiting or running:
        while waiting and len(running) < workers:
            name, folder, words, log = waiting.pop(0)
            running[name] = dict(folder=folder, words=words, log=log, process=launch(words, log), began=time.time(), restarted=False, stopped=False)
        time.sleep(POLL_S)
        for name, job in list(running.items()):
            folder, process = job["folder"], job["process"]
            code = process.poll()
            if code == 0:
                del running[name]
                yield name
                continue
            if code is None and time.time() - max(job["began"], modified(folder / CHECKPOINT)) <= stall_s:
                continue
            folder.mkdir(parents=True, exist_ok=True)             # 子进程还没建文件夹就没了的也要记
            now = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
            if code is None:                                      # 卡住了
                process.send_signal(signal.SIGABRT)               # 开着 PYTHONFAULTHANDLER：把 Python 的调用栈写进日志再退出
                try:
                    process.wait(ABORT_WAIT_S)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                what, again = f"stalled: no new step for {stall_s:g} s, stopped by the supervisor", not job["stopped"]
                job["stopped"] = True
                (folder / STOP).write_text(f"{now} {what}\n")
            else:                                                 # 子进程没了
                what = f"killed by signal {signal.Signals(-code).name}" if code < 0 else f"exit code {code}"
                again, job["restarted"] = not job["restarted"], True
            with open(folder / "ERROR.txt", "a") as handle:
                handle.write(f"{now} {what}; see {job['log']}\n")
            if again and (folder / CHECKPOINT).is_file():         # 从存档再启动一次
                job.update(process=launch(job["words"], job["log"]), began=time.time())
            else:
                del running[name]
                yield name


def batch(site_json, out_dir, first, last, workers, changes_json=None):
    """成批跑 SEED = first … last − 1，由 watch 看着，同时跑 workers 条；每条有了结果打印一行。"""
    out_dir = Path(out_dir)
    todo = [seed for seed in range(first, last) if not (out_dir / "runs" / f"run_{seed:06d}" / "RUN.json").is_file()]
    for seed in todo:  # 上次中断留下的半截运行（没有 RUN.json）：有存档的留着接着算，没有存档的清掉重跑
        folder = out_dir / "runs" / f"run_{seed:06d}"
        if (folder / CHECKPOINT).is_file():
            (folder / "ERROR.txt").unlink(missing_ok=True)        # 上一次出错时写的，这一次重新来过
        else:
            shutil.rmtree(folder, ignore_errors=True)
    print(len(todo), "runs to do,", workers, "at a time", flush=True)
    for name in SINGLE_THREAD:                                    # 主程序自己也只用一个线程
        os.environ[name] = "1"
    site, cfg = load(site_json, changes_json)
    from . import simulate

    simulate.libraries(site)  # 先在这里编译好，子进程都用缓存
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    extra = [cfg["knobs"]["steps_per_run"], changes_json] if changes_json else []     # run 命令里 CHANGES_JSON 排在 STEPS 后面
    jobs = [(f"run_{seed:06d}", out_dir / "runs" / f"run_{seed:06d}", ["run", site_json, out_dir, seed, *extra], out_dir / "logs" / f"run_{seed:06d}.log")
            for seed in todo]
    begin = time.perf_counter()
    samples_done = 0
    for count, name in enumerate(watch(jobs, workers, cfg["watch"]["stall_s"]), start=1):
        done, words = outcome(out_dir / "runs" / name)
        samples_done += done
        print(f"{count}/{len(todo)} {name}: {words}; {samples_done} samples in {time.perf_counter() - begin:.0f} s", flush=True)


def outcome(folder):
    """一条运行有了结果以后：(算完几步, 成批跑时打印的一句话)。没有 RUN.json 的（出了事，见它的 ERROR.txt）算 0 步。"""
    if not (folder / "RUN.json").is_file():
        return 0, "ERROR, 0 steps"
    record = json.loads((folder / "RUN.json").read_text())
    return record["steps_done"], (f"{record['simulation']['status']}, {record['steps_done']} steps, {record['start']['particles']} particles, "
                                  f"{sum(record['seconds'].values()):.0f} s")


def prefix(site_json, run_folder, step, out_dir):
    """读档分叉的第一步（见本文件开头）：把 run_folder 这条算完的运行照它 RUN.json 里记的种子和整份配置重算到第 step 步开始之前
    （step ≥ 1），存档留在 out_dir/prefix/run_<种子六位>/，算完写 PREFIX.json。被打断后再启动时从存档接着算。"""
    begin = time.perf_counter()
    site = json.loads(Path(site_json).read_text())
    record = json.loads((Path(run_folder) / "RUN.json").read_text())
    cfg, seed = record["config"], record["seed"]
    folder = Path(out_dir) / "prefix" / f"run_{seed:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    made = prepare(site, cfg, seed)
    np.savez_compressed(folder / "start.npz", **made["start"])
    _, _, summary, _ = in_parts(site, cfg, made["cavity"], made["discs"], folder, seed, made["view_centre_y_m"], made["start"],
                                made["start_record"]["adhesion_force_N"], made["knobs"], made["plan"], begin, until=step)
    note = dict(seed=seed, step=step, run_folder=str(run_folder), ended=summary["ended"], resumes=summary["resumes"],
                seconds=summary["earlier_s"]["total"] + time.perf_counter() - begin)
    (folder / "PREFIX.json").write_text(json.dumps(note, indent=1) + "\n")
    return note


def branch(source, folder):
    """从 source（留着存档的文件夹：prefix、target 写的）分出一条新的运行 folder：resume_frames/ 里旧的画面用链接；返回读出来的存档
    （调用的一方改完动作表以后自己写进 folder）。fork 和闭环（planner/closed_loop.py）都用它。"""
    (folder / CHECKPOINT_FRAMES).mkdir(parents=True)
    for old in sorted((source / CHECKPOINT_FRAMES).iterdir()):
        (folder / CHECKPOINT_FRAMES / old.name).symlink_to(old.resolve())
    with open(source / CHECKPOINT, "rb") as handle:
        return pickle.load(handle)


def lengthen(saved, steps):
    """把存档 saved（branch 读出来的）里的动作表和旋钮表原地加长到 steps 步；已经够长的不动。起点的存档只留了“压实的几步 +
    steps_after_fork”步的位置，步数上限比它大的闭环任务从起点分出来时用（planner/closed_loop.py 的 simulate）；起点自己的存档不改。
    多出来的行照表里最后一行抄，只是占位、保证每一样都是合法的数：闭环的每一步在算之前都把这一行换掉——选了声阱的一步由
    designed.clean_hold 整行重写、旋钮按团此刻的位置重算；全关的一步把喇叭的几样清零，音调用抄来的那一个。原有的行一个数都不变。"""
    for table in (saved["knobs"], saved["plan"]):
        for name, values in table.items():
            if np.ndim(values) and len(values) < steps:          # 动作表里的 designed_share、base_pair 两个数不分步
                table[name] = np.concatenate([values, np.repeat(values[-1:], steps - len(values), axis=0)])


def candidate_numbers(listed, one):
    """清单 listed 里起点 one 的各个候选依次是第几号（见本文件开头的 candidate_numbers）。起点自己写了 candidate_numbers 时用它自己的
    （2026-12-20 起，模型挑的分叉每个起点的候选不一样，planner/pick.py）。"""
    return list(one.get("candidate_numbers", listed.get("candidate_numbers", range(len(one["candidates"])))))


def prefix_folder(listed, out_dir, seed):
    """种子 seed 的起点的存档所在的文件夹（见本文件开头的 prefix_dir）。"""
    return Path(listed.get("prefix_dir", Path(out_dir) / "prefix")) / f"run_{seed:06d}"


def fork(site_json, states_json, out_dir, state, candidate):
    """读档分叉（见本文件开头）：清单 states_json 里第 state 个起点、第 candidate 个候选，从分叉那一步起换成候选的动作（“原样”的
    候选不换）走 hold.steps 步，照 finish_run 收尾，写在 out_dir/runs/run_<分叉的编号>/。被打断后再启动时从自己的存档接着算。
    起点写了 run_changes 时分叉照改过的配置算；写了 free_drift_candidate 时 RUN.json 的 fork 里多记 free_drift_from。
    返回 RUN.json 的内容。"""
    from . import designed

    begin = time.perf_counter()
    site, listed = json.loads(Path(site_json).read_text()), json.loads(Path(states_json).read_text())
    one, hold = listed["states"][state], listed["hold"]
    change, step = one["candidates"][candidate_numbers(listed, one).index(candidate)], one["step"]
    record = json.loads((Path(one["run_folder"]) / "RUN.json").read_text())
    cfg, seed = record["config"], record["seed"]
    for section, values in one.get("run_changes", {}).items():    # 这个起点自带的改动（比如芯片斜放）
        cfg[section].update(values)
    ident = seed + FORK_STRIDE * (candidate + 1)
    folder, source = Path(out_dir) / "runs" / f"run_{ident:06d}", prefix_folder(listed, out_dir, seed)
    noted = dict(seed=seed, step=step, state=state, candidate=candidate, id=ident)
    if "run_changes" in one:
        noted["run_changes"] = one["run_changes"]
    if "free_drift_candidate" in one:                             # 量自由漂移的那条“全关”分叉的编号
        noted["free_drift_from"] = seed + FORK_STRIDE * (one["free_drift_candidate"] + 1)

    def switch(plan, knobs):
        """动作表第 step 步起的 hold.steps 步换成这个候选；“原样”的候选不动；“逐步的一串”每一步各换成一段，"off" 的一步 16 片全关。"""
        if isinstance(change, list):
            for k, one_step in enumerate(change):
                if one_step == "off":
                    designed.unaimed(plan, step + k)
                    for name in SILENT:
                        knobs[name][step + k] = 0
                else:
                    designed.clean_hold(plan, step + k, 1, tone_Hz=hold["tone_Hz"], **one_step)
        elif change is not None:
            designed.clean_hold(plan, step, hold["steps"], tone_Hz=hold["tone_Hz"], **change)

    if step:                                                      # 从 prefix 的存档出发
        if not (folder / CHECKPOINT).is_file():                   # 第一次启动：存档复制一份、换掉动作表，旧的画面用链接
            saved = branch(source, folder)
            saved["config"] = identity(cfg)                       # 起点自带的改动：从这里起这条运行照改过的配置算（没有改动时就是原来的）
            switch(saved["plan"], saved["knobs"])
            write_whole(folder / CHECKPOINT, lambda handle: pickle.dump(saved, handle))
        with open(folder / CHECKPOINT, "rb") as handle:
            saved = pickle.load(handle)
        cavity, discs = apparatus(site, cfg)
        made = dict(cavity=cavity, discs=discs, view_centre_y_m=record["view_centre_y_m"], start=dict(np.load(source / "start.npz")),
                    start_record=record["start"], knobs=saved["knobs"], plan=saved["plan"])
    else:                                                         # 第 0 步分叉：没有要重算的步，照种子从头造，直接改动作表
        folder.mkdir(parents=True, exist_ok=True)
        made = prepare(site, cfg, seed)
        switch(made["plan"], made["knobs"])
    made = finish_run(site, cfg, made["cavity"], made["discs"], folder, seed, made["view_centre_y_m"], made["start"], made["start_record"],
                      made["knobs"], begin, made["plan"], until=step + hold["steps"], fork=noted)
    shutil.rmtree(folder / "parts", ignore_errors=True)           # 一步都没交给仿真器的分叉（一启动就读到 STOP）没有这个文件夹
    return made


def forks(site_json, states_json, out_dir, workers):
    """成批跑读档分叉（见本文件开头）：清单 states_json 里每个起点先算 prefix（第 0 步分叉的不用），再算它的每个候选，都由 watch 看着，
    同时跑 workers 个。已经有 PREFIX.json、RUN.json 的跳过；上次中断留下的半截分叉，有存档的接着算，没有存档的清掉重算。"""
    out_dir = Path(out_dir)
    listed = json.loads(Path(states_json).read_text())
    for name in SINGLE_THREAD:                                    # 主程序自己也只用一个线程
        os.environ[name] = "1"
    site, cfg = load(site_json)                                   # 看护的时限用现在的配置里的
    from . import simulate

    simulate.libraries(site)  # 先在这里编译好，子进程都用缓存
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    seeds = [json.loads((Path(one["run_folder"]) / "RUN.json").read_text())["seed"] for one in listed["states"]]

    def prefixed(seed):
        """这条运行的 prefix 算到分叉那一步了没有（被看护停下的、提前结束的不算，它的分叉不算）。"""
        note = prefix_folder(listed, out_dir, seed) / "PREFIX.json"
        return note.is_file() and json.loads(note.read_text())["ended"] == "all_steps"

    def run_all(jobs, what, say):
        """看着 jobs 算完，每个有了结果打印一行；say(名字) = 这一行里说结果的那句话。"""
        print(len(jobs), what, "to do,", workers, "at a time", flush=True)
        for count, name in enumerate(watch(jobs, workers, cfg["watch"]["stall_s"]), start=1):
            print(f"{count}/{len(jobs)} {name}: {say(name)}; {time.perf_counter() - begin:.0f} s", flush=True)

    first = {seed: one for seed, one in zip(seeds, listed["states"]) if one["step"] and not prefixed(seed)}   # 同一条运行列成几个起点时只算一次
    run_all([(f"prefix_run_{seed:06d}", out_dir / "prefix" / f"run_{seed:06d}", ["prefix", site_json, one["run_folder"], one["step"], out_dir],
              out_dir / "logs" / f"prefix_run_{seed:06d}.log")
             for seed, one in first.items()],
            "prefixes", lambda name: "done" if prefixed(int(name[-6:])) else "ERROR")
    jobs = []
    for state, (seed, one) in enumerate(zip(seeds, listed["states"])):
        if one["step"] and not prefixed(seed):
            print(f"state {state} (run {seed}): no prefix, its forks are left out", flush=True)
            continue
        for candidate in candidate_numbers(listed, one):
            name = f"run_{seed + FORK_STRIDE * (candidate + 1):06d}"
            folder = out_dir / "runs" / name
            if (folder / "RUN.json").is_file():
                continue
            if (folder / CHECKPOINT).is_file():
                (folder / "ERROR.txt").unlink(missing_ok=True)    # 上一次出错时写的，这一次重新来过
            else:
                shutil.rmtree(folder, ignore_errors=True)
            jobs.append((name, folder, ["fork", site_json, states_json, out_dir, state, candidate], out_dir / "logs" / f"{name}.log"))
    run_all(jobs, "forks", lambda name: outcome(out_dir / "runs" / name)[1])


def target(site_json, targets_json, out_dir, index):
    """造一个大团靶子的起点（见本文件开头“大团靶子”）：清单 targets_json 里第 index 个。写在 out_dir/prefix/run_<编号六位>/，
    返回 PREFIX.json 的内容。被打断后再启动时，团重新长一遍（同一个编号长出同样的团），压实的几步从存档接着算。"""
    import resource

    import workflows.f10ag as f10ag

    from ..planner import pairs
    from . import camera, chip, designed, helmet, samples, starts

    begin = time.perf_counter()
    listed = json.loads(Path(targets_json).read_text())
    one, settle, hold = listed["targets"][index], listed["settle"], listed["hold"]
    site, cfg = load(site_json)
    cfg["start"].update(one.get("start", {}))
    seed = one["seed"]
    pressed = settle["silent_steps"] + settle["press_steps"]          # 圆的起点在这一步分叉
    fork_step = pressed + (settle["line_steps"] if one["long"] else 0)
    cfg["knobs"]["steps_per_run"] = fork_step + listed["steps_after_fork"]
    folder = Path(out_dir) / "prefix" / f"run_{seed:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    root = Path(site["simulator_root"])
    policy = f10ag.load_pretrain_policy(root)
    cavity, discs = apparatus(site, cfg)
    stem = chip.walled_stem(cavity)
    s, state = cfg["start"], policy["random_state"]
    rng = np.random.default_rng([seed, 20261219])
    sigma_g, cluster_seed = float(rng.uniform(*state["radius"]["sigma_g_range"])), int(rng.integers(2**31))
    x, r = starts.clump(one["bubbles"], cluster_seed, state["radius"], sigma_g, listed["shape"]["aspect"], s["radius_step_m"], upright=True)
    x[:, 2] += stem["half_depth_m"] - s["ceiling_gap_m"] - (x[:, 2] + r).max()   # 挂在通道顶下面
    record = dict(large_clumps=1, small_clumps=0, sigma_g=sigma_g, large_bubbles=[one["bubbles"]], small_bubbles=[], cluster_seed=cluster_seed,
                  aspect=listed["shape"]["aspect"], thickness_um=float((x[:, 2] + r).max() - (x[:, 2] - r).min()) * 1e6)
    start, record = starts.particles_of([(x, r)], record, seed, policy, cfg, stem, root, site["table_dir"])
    knobs = helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"])
    plan = designed.draw_plan(seed, cfg, len(discs))
    cfg["simulation"]["wall_strength"] = float(np.random.default_rng([seed, 7]).uniform(*cfg["wall"]["strength_range"]))
    made_s, made_GB = time.perf_counter() - begin, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6    # Linux 上 ru_maxrss 的单位是 kB

    silent = np.arange(settle["silent_steps"])
    for name in SILENT:                                           # 静置的几步：16 片全关
        knobs[name][silent] = 0
    for n in silent:
        designed.unaimed(plan, n)
    view_centre_y_m, sim = 0.0, cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    line, point = designed.KINDS.index("line"), designed.KINDS.index("point")
    axes = pairs.pair_axes(discs)[1]

    def seen_now(pictures, step):
        """第 step 步开始那张画面里面积最大的团（相机跟踪的结果，设备上的单位）：{列名: 数}。pictures：到那一刻为止的画面，
        后面带着 camera.FRAMES_TO_CONFIRM − 1 张停住的。"""
        table = samples.device_units(camera.track(pictures, cfg["camera"]["background_grey"])[0], view_centre_y_m, cfg["camera"])
        rows = np.flatnonzero(table["frame"] == step * frames_per_step)
        main = rows[table["area_um2"][rows].argmax()]
        return {name: float(values[main]) for name, values in table.items()}

    def settle_to(step):
        return in_parts(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, record["adhesion_force_N"], knobs, plan, begin,
                        until=step, linger=camera.FRAMES_TO_CONFIRM - 1)

    def hold_from(step, steps, kind, along):
        """存档里的动作表从第 step 步起的 steps 步换成一段干净的三对声阱（先算到第 step 步）。kind = 点形时用这条运行抽到的头一对；
        线形时看那一刻团的长轴：along 为真，声压为零的那条线顺着长轴，否则垂直于长轴。"""
        _, _, _, pictures = settle_to(step)
        with open(folder / CHECKPOINT, "rb") as handle:
            saved = pickle.load(handle)
        pair = saved["plan"]["base_pair"]
        if kind == line:
            angle = np.radians(seen_now(pictures, step)["angle_deg"])
            lined_up = np.abs(axes @ np.array([np.sin(angle), np.cos(angle)]))        # 每一对的连线和长轴有多平行
            pair = int(lined_up.argmin() if along else lined_up.argmax())
        designed.clean_hold(saved["plan"], step, steps, hold["tone_Hz"], kind, 1, pair, 0.0, 0.0)
        write_whole(folder / CHECKPOINT, lambda handle: pickle.dump(saved, handle))

    done = 0                                                      # 存档里已经算完几步（被打断后再启动时不是 0）
    if (folder / CHECKPOINT).is_file():
        with open(folder / CHECKPOINT, "rb") as handle:
            done = pickle.load(handle)["next_step"]
    todo = ([(settle["silent_steps"], settle["press_steps"], point, False)] if settle["press"] == "point" else
            [(n, 1, line, False) for n in range(settle["silent_steps"], pressed)])
    for first, count, kind, along in todo + ([(pressed, settle["line_steps"], line, True)] if one["long"] else []):
        if done <= first:                                         # 这一段还没开始算
            hold_from(first, count, kind, along)
    _, _, summary, pictures = settle_to(fork_step)
    made = finish_run(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, record, knobs, begin, plan, until=fork_step, keep=True)
    now = seen_now(pictures, fork_step)
    step_s = [sum(part["call_s"] for part in summary["parts"] if part["step"] == n) for n in range(fork_step)]
    note = dict(seed=seed, step=fork_step, run_folder=str(folder), ended=summary["ended"], resumes=summary["resumes"], target=one,
                bubbles=record["bubbles"], particles=record["particles"], wall_strength=sim["wall_strength"],
                start_seconds=made_s, start_peak_memory_GB=made_GB, step_seconds=step_s, peak_memory_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                trap_pairs=plan["trap_pair"][:fork_step].tolist(), trap_kinds=plan["trap_kind"][:fork_step].tolist(),
                state=dict(area_um2=now["area_um2"], diameter_um=2.0 * float(np.sqrt(now["area_um2"] / np.pi)),
                           ratio_ln=float(np.log(now["length_um"] / now["width_um"])), angle_deg=now["angle_deg"],
                           along_um=now["along_um"], across_um=now["across_um"], at_edge=now["at_edge"]),
                steps_done=made["steps_done"], seconds=summary["earlier_s"]["total"] + time.perf_counter() - begin)
    (folder / "PREFIX.json").write_text(json.dumps(note, indent=1) + "\n")
    return note


def kept_from(record):
    """这条运行在样本文件里记的编号，和从第几步起的样本才留：(编号, 第几步)。平常的运行是 (种子, 0)；读档分叉是
    (分叉的编号, 分叉那一步)，前面的步是原来那条运行的重复，不留。"""
    return (record["fork"]["id"], record["fork"]["step"]) if "fork" in record else (record["seed"], 0)


def collect(out_dir):
    """把所有跑完的运行汇总成 OUT_DIR/dataset.npz（一行一条样本）和 OUT_DIR/DATASET.json（统计）。
    读档分叉的运行只留分叉那一步以后的样本，seed 一列是分叉的编号，另有 fork_state、fork_candidate 两列（见本文件开头）。"""
    from . import designed

    out_dir = Path(out_dir)
    columns, runs = {}, []
    for folder in sorted((out_dir / "runs").glob("run_*")):
        if not (folder / "RUN.json").is_file():
            continue
        record = json.loads((folder / "RUN.json").read_text())
        steps = record["steps_done"]
        ident, first = kept_from(record)
        runs.append(dict(seed=ident, steps_done=steps, status=record["simulation"]["status"],
                         reason=record["simulation"]["reason"], particles=record["start"]["particles"],
                         bubbles=record["start"]["bubbles"], large_clumps=record["start"]["large_clumps"],
                         small_clumps=record["start"]["small_clumps"], view_centre_y_m=record["view_centre_y_m"],
                         seconds=sum(record["seconds"].values()), step_ms=record["simulation"]["step_ms"],
                         events=record["events"], **record.get("designed", {}),
                         **{key: record["simulation"][key] for key in ("ended", "particles_left", "substep_halvings", "parts", "resumes",
                                                                       "coupling_reuse", "contact_rows") if key in record["simulation"]},
                         **({"wall_strength": record["wall_strength"]} if "wall_strength" in record else {})))
        if steps == 0:
            continue
        made, knobs = np.load(folder / "samples.npz"), np.load(folder / "knobs.npz")
        row = {name: made[name] for name in made.files}
        row.update(seed=np.full(steps, ident), step=np.arange(steps),
                   view_centre_y_um=np.full(steps, record["view_centre_y_m"] * 1e6),
                   wall_strength=np.full(steps, record.get("wall_strength", 0.0)))   # 更早造的运行没有壁的修正，就是强弱 0
        for name in ("tone_Hz", "duration_s", "strength", "timing_rad", "stem_peak_Pa"):
            row[name] = knobs[name][:steps]
            row["last_" + name] = np.concatenate([np.zeros_like(knobs[name][:1]), knobs[name][:steps - 1]])
        row["loudness"] = knobs["loudness"][:steps]                                  # 每一步的总音量（只存不喂）
        if "designed" in record:  # 有设计步的运行：每一步的标记（只存不喂）
            row.update({name: knobs[name][:steps] for name in designed.TAGS}, designed_share=np.full(steps, knobs["designed_share"]))
        fork = record.get("fork", dict(state=-1, candidate=-1))                      # 平常的运行这两列是 −1
        row.update(fork_state=np.full(steps, fork["state"]), fork_candidate=np.full(steps, fork["candidate"]))
        for name, values in row.items():
            columns.setdefault(name, []).append(values[first:])
    dataset = {name: np.concatenate(values) for name, values in columns.items()}
    np.savez_compressed(out_dir / "dataset.npz", **dataset)
    statuses = [run["status"] for run in runs]
    summary = dict(runs=len(runs), runs_complete=statuses.count("PASS"), samples=int(len(dataset["seed"])),
                   samples_with_split=int(dataset["split"].sum()), samples_with_merge=int(dataset["merge"].sum()),
                   samples_with_merge_with_other=int(dataset["merge_with_other"].sum()),
                   samples_with_a_lost_clump=int(dataset["lost"].any(axis=1).sum()),
                   run_seconds_total=float(sum(run["seconds"] for run in runs)), per_run=runs)
    if any("ended" in run for run in runs):  # 粒子到尽头时离场的一批：每条运行是怎么结束的、一共有多少条样本里有泡离场
        summary["runs_by_end"] = {kind: sum(run.get("ended") == kind for run in runs)
                                  for kind in ("all_steps", "no_cluster_in_view", "all_particles_left", "too_few_particles", "stopped")}
        summary["samples_with_bubbles_leaving"] = int((dataset["left_bubbles"] > 0).sum())
        # 从存档接着算过的运行有几条；被仿真器每一步的时限（配置的 simulation.budget_s）停下的运行有几条
        summary["runs_resumed"] = sum(run.get("resumes", 0) > 0 for run in runs)
        summary["runs_stopped_by_step_budget"] = sum("PRETRAIN_WALL_BUDGET" in str(run["reason"]) for run in runs)
        summary["runs_stopped_by_the_supervisor"] = sum("STALLED" in str(run["reason"]) for run in runs)   # 卡住、被成批跑的看护停下的
    if "step_class" in dataset:  # 有设计步的一批：随机步、各种设计步、捞回来的步各有多少条样本，各自有多少条里有团找不到了
        action = np.where(dataset["step_class"] == designed.DESIGNED, 1 + dataset["trap_kind"],
                          np.where(dataset["step_class"] == designed.RESCUE, 1 + len(designed.KINDS), 0))
        aimed = dataset["target_slot"] >= 0
        summary["samples_by_action"] = {
            name: dict(samples=int((action == k).sum()), with_a_lost_clump=int(dataset["lost"][action == k].any(axis=1).sum()),
                       aimed_at_one_of_the_clumps=int(aimed[action == k].sum()),
                       target_still_seen=int((dataset["target_seen"][action == k] > 0.5).sum()))
            for k, name in enumerate(("random", *designed.KINDS, "rescue"))}
        summary["runs_by_designed_share"] = {
            f"{share:g}": dict(runs=sum(run["designed_share"] == share for run in runs),
                               runs_complete=sum(run["designed_share"] == share and run["status"] == "PASS" for run in runs),
                               steps_done=sum(run["steps_done"] for run in runs if run["designed_share"] == share))
            for share in sorted({run["designed_share"] for run in runs})}
    summary["per_run"] = summary.pop("per_run")  # 每条运行的清单仍放在最后
    (out_dir / "DATASET.json").write_text(json.dumps(summary, indent=1) + "\n")
    print({key: value for key, value in summary.items() if key != "per_run"})


def retake_run(job):
    """一条跑完的运行重新取"主要的团 + 近邻"样本。返回 {列名: 数组}（一行一条样本）；这条运行一步都没跑完时返回 None。
    读档分叉的运行只留分叉那一步以后的样本，seed 一列是分叉的编号，另有 fork_state、fork_candidate 两列（kept_from）。
    free_drift_from 一列：量这条运行的自由漂移的那条“全关”分叉的编号（RUN.json 的 fork.free_drift_from；没有的运行是 −1，见本文件开头）。

    每个粒子属于哪个团，照造样本时的做法从存下来的粒子位置和轮廓重新定（存的位置是单精度的，压在轮廓边上的粒子可能和当时差一个像素）。
    """
    from . import camera, designed, samples

    folder, how = job
    record = json.loads((folder / "RUN.json").read_text())
    steps = record["steps_done"]
    if steps == 0:
        return None
    cfg = record["config"]
    sim = cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    objects, start = dict(np.load(folder / "objects.npz")), np.load(folder / "start.npz")
    positions_m = np.load(folder / "trajectory.npz")["positions_m"].astype(float)
    knobs = np.load(folder / "knobs.npz")
    view_at_m = view_of_frames(knobs, max(len(positions_m), 1 + int(objects["frame"].max(initial=0))), frames_per_step, steps)   # 每张画面拍的时候画面挪开了多少
    owners = np.array([camera.owners(positions_m[k * frames_per_step] - view_at_m[k * frames_per_step], record["view_centre_y_m"], cfg["camera"],
                                     camera.stored_outlines(objects, k * frames_per_step)) for k in range(steps + 1)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    row = samples.around_main(objects, owners, bubbles, record["view_centre_y_m"], cfg["camera"], steps, frames_per_step,
                              how["mains"], how["neighbours"], how["slots_out"], view_at_m)
    step = row["step"]
    ident, first = kept_from(record)
    row.update(seed=np.full(len(step), ident), view_centre_y_um=np.full(len(step), record["view_centre_y_m"] * 1e6),
               wall_strength=np.full(len(step), record.get("wall_strength", 0.0)))
    here, in_view = at_step_ends(positions_m - view_at_m[:len(positions_m), None], frames_per_step, steps, record["view_centre_y_m"], cfg["camera"])
    went = [samples.gone(owners[k], ids, bubbles, here[k + 1], in_view[k + 1]) for k, ids in zip(step, row["before_id"])]
    row.update(left_fraction=np.array([left for left, _ in went]).reshape(len(step), -1), outside_fraction=np.array([out for _, out in went]).reshape(len(step), -1),
               left_bubbles=np.array([bubbles[here[k] & ~here[k + 1]].sum() for k in step], np.int32))
    for name in ("tone_Hz", "duration_s", "strength", "timing_rad", "stem_peak_Pa"):
        row[name] = knobs[name][step]
        row["last_" + name] = np.where((step > 0).reshape(-1, *[1] * (knobs[name].ndim - 1)), knobs[name][np.maximum(step - 1, 0)], 0)
    row["loudness"] = knobs["loudness"][step]                                        # 每一步的总音量（只存不喂）
    if "designed" in record:  # 有设计步的运行：每一步的标记（只存不喂）；对准的团是这条样本交给模型的第几个（主要的团是第 0 个）
        row.update({name: knobs[name][step] for name in designed.TAGS}, designed_share=np.full(len(step), knobs["designed_share"]))
        aimed = [samples.aimed_at(owners[k], owners[k + 1], ids, knobs["target_particles"][k], bubbles) for k, ids in zip(step, row["before_id"])]
        row.update(target_slot=np.array([slot for slot, _ in aimed], np.int32), target_seen=np.array([seen for _, seen in aimed], np.float32))
    fork = record.get("fork", dict(state=-1, candidate=-1))                          # 平常的运行这两列是 −1
    row.update(fork_state=np.full(len(step), fork["state"]), fork_candidate=np.full(len(step), fork["candidate"]),
               free_drift_from=np.full(len(step), fork.get("free_drift_from", -1)))
    return {name: values[step >= first] for name, values in row.items()}       # 读档分叉只留分叉那一步以后的样本


def retake(out_dir, workers):
    """所有跑完的运行重新取"主要的团 + 近邻"样本，写 OUT_DIR/dataset_main_clump.npz 和 OUT_DIR/DATASET_MAIN_CLUMP.json。
    取法的三个数用 configs/generator.json 的 main_clump_samples。row 一列 = 这条样本那一步在 OUT_DIR/dataset.npz 里是第几行。"""
    out_dir = Path(out_dir)
    how = json.loads((HERE / "configs" / "generator.json").read_text())["main_clump_samples"]
    begin = time.perf_counter()
    folders = [folder for folder in sorted((out_dir / "runs").glob("run_*")) if (folder / "RUN.json").is_file()]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        made = [row for row in pool.imap(retake_run, [(folder, how) for folder in folders], chunksize=4) if row is not None]
    dataset = {name: np.concatenate([row[name] for row in made]) for name in made[0]}
    old = np.load(out_dir / "dataset.npz")
    where = {(int(s), int(k)): n for n, (s, k) in enumerate(zip(old["seed"], old["step"]))}
    dataset["row"] = np.array([where[(int(s), int(k))] for s, k in zip(dataset["seed"], dataset["step"])])
    np.savez_compressed(out_dir / "dataset_main_clump.npz", **dataset)
    summary = dict(how=how, runs=len(made), samples=int(len(dataset["seed"])), samples_with_split=int(dataset["split"].sum()),
                   samples_with_merge=int(dataset["merge"].sum()), samples_with_merge_with_other=int(dataset["merge_with_other"].sum()),
                   samples_with_main_clump_lost=int(dataset["lost"].sum()),
                   samples_by_nodes=np.bincount(dataset["before_mask"].sum(axis=1), minlength=how["neighbours"] + 2).tolist(),
                   seconds=time.perf_counter() - begin)
    (out_dir / "DATASET_MAIN_CLUMP.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(summary)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "table":
        build_table(sys.argv[2])
    elif command == "run":
        record = one_run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None,
                         sys.argv[6] if len(sys.argv) > 6 else None)
        print(json.dumps({key: record[key] for key in ("seed", "steps_done", "start", "events", "seconds")}, indent=1, default=float))
        print(json.dumps(record["simulation"], indent=1, default=float))
    elif command == "batch":
        batch(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] if len(sys.argv) > 7 else None)
    elif command == "collect":
        collect(sys.argv[2])
    elif command == "retake":
        retake(sys.argv[2], int(sys.argv[3]))
    elif command == "prefix":
        print(json.dumps(prefix(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]), indent=1))
    elif command == "fork":
        record = fork(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
        print(json.dumps({key: record[key] for key in ("fork", "steps_done", "events", "seconds")}, indent=1, default=float))
    elif command == "forks":
        forks(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif command == "target":
        print(json.dumps(target(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])), indent=1))
