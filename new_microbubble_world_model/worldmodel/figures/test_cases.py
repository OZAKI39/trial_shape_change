"""模型在测试运行上的几个例子的动画（mp4）：粒子怎么动、这一步的声压底色、这一步 16 片喇叭的旋钮、模型答的和相机看到的。
汇报用，图上的字是英文（泡泡团写 cluster，音调写 Frequency）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.test_cases SITE_JSON DATA_DIR MODEL_DIR OUT_DIR [reliability | levels | forks TEST_DIR [起点:候选 ...] | fork_steps 分叉的编号 ... | SEED ...]
MODEL_DIR 里要有 worldmodel.model.check 写的 PREDICTIONS.npz（"主要的团 + 近邻"的模型）；SEED 要是测试运行。
每条运行写 OUT_DIR/test_case_run_XXXXXX.mp4 和最后一刻的 .png、.pdf，另写 OUT_DIR/TEST_CASES.json
（挑的是哪几条、按什么规则、每条运行每一步的数）。只给一部分 SEED 重做时，TEST_CASES.json 里别的运行的记录留着不动。
几条运行同时画，一个进程画一条（最多 PROCESSES 个进程）。

另一种用法（同一个环境）：把几个模型的 fig_case_selection 排成一行比较（selection_row）
    python -m worldmodel.figures.test_cases selection CASES_DIR DATA_DIR MODEL_DIR [MODEL_DIR ...]
CASES_DIR = 按 reliability 画过例子动画的文件夹；每个 MODEL_DIR 里要有 PREDICTIONS.npz。每个模型都在全部测试运行上算一遍方向、变形
两个数（pick_by_reliability），一个模型一个面板，按给的顺序从左到右排，轴的范围和刻度都一样；只有画例子动画的那个模型
（CASES_DIR/TEST_CASES.json 的 model_dir；要放在最后一个）的面板标出当初挑中的运行，别的面板只有灰点。写 CASES_DIR/fig_case_selection_methods
（PNG + PDF）、CASES_DIR/CASE_SELECTION_METHODS.json（每个模型每条测试运行的两个数、中位数），顺带用同样的数重画单张的
CASES_DIR/fig_case_selection。

模型每一步都从相机看到的真实状态出发，只往后答一步（和检验时一样，答案就是 PREDICTIONS.npz 里存的）；不是让它自己一路接着往下答。
动画一路跟着一个团：起始画面里最大的那个；它跟不上了（这一步以后找不到了，或者不在这一步交给模型的团里）就改跟当时画面里
最大的团（sample_movie.follow 的 again）。

SEED 不给时在测试运行里按规则挑六条（pick_cases；挑的时候不看模型答得好不好，一条运行只挑一次）：
    1  全是随机步、跟着的团 30 步都跟得上的运行里，它每步挪得最远的一条（各步挪动距离的中位数最大）
    2  同样这些运行里，它裂开、有近邻混进来的次数最多的一条
    3  高音调的线形声阱对着跟着的团的步数最多的一条
    4  高音调的转过去的线形声阱对着跟着的团的步数最多的一条
    5  高音调的点形声阱对着跟着的团的步数最多的一条
    6  团挪得最远的一条：这条运行全部测试样本里"猜它不动"的位置差（PREDICTIONS.npz 的 still_apart_um）的中位数最大
    （"高音调的……对着跟着的团"：这一步是设计步、在高音调的段里、声阱对着的就是这一步跟着的团）

写 reliability 时改成看着模型的答案挑（pick_by_reliability）：答得可靠的、不可靠的各 EACH 条，另画一张
OUT_DIR/fig_case_selection（全部测试运行的这两个数，挑中的标出来；黑框白心的菱形加横竖两条线 = 两个数各自的中位数和四分位范围），两个数和排的名次记在 TEST_CASES.json 的 selection 里。
    两个数都只看跟着的团（动画里粗的橙色椭圆、b 和 d 画的那个），模型的答案取算答案的格子里面积最大的那个：
    方向    这一步它只是挪动（没有分裂、合并）、真实挪了 MOVED_UM 微米以上的那些步里，模型说的挪动方向和真实方向的夹角余弦的平均
            （和 model.check 的 direction_cosine 同一个算法，只是换成这一条运行、这一个团）
    变形    长宽比（长 ÷ 宽）一步里变了多少（对数）：模型答的和相机看到的，在这条运行各步上的排序相关
            （真实压得越长的步，模型答的是不是也越长）
    拿来挑的运行：跟着的团的长宽比明显变了（一步变了 RATIO_CLEAR 以上，对数）的步不少于 CLEAR_STEPS 步；形状没怎么变的运行
    谈不上变形答得好不好，不挑。这些运行按两个数各排一次名次（大的在前），两个名次相加：和最小的 EACH 条 = 可靠，
    和最大的 EACH 条 = 不可靠；和一样时方向那个数大的排前面。

写 levels 时（2026-12-18 起）改成按档次头对整个保持段的预测挑保持段（pick_by_levels）。MODEL_DIR 是带档次头的组合模型，它上一层文件夹里
要有 check_levels 写的 CHECK_LEVELS_SCOPE.npz（三个种子合抽的五档概率、校准过的 90 % 档次范围、真实的档）和 hold_paths 写的
HOLD_PATHS_SCOPE.npz（每一步以后的连推）。只看三个种子都算进来的测试保持段：
    可靠    真实的档在档次范围里、又不是“基本不变”（第 2 档，看不出形状变了）的段里，给真实那一档的概率最大的 EACH 段
    不可靠  真实的档不在档次范围里的段里，给真实那一档的概率最小的 EACH 段
    一条运行只挑一段。每段一个动画 test_case_run_XXXXXX_steps_AA-BB.mp4（第 AA 到 BB 步，从 1 数）：只放这一段的几步，跟着的团就是
    这一段声阱对着的团（各步样本里的主要的团），版面下面多一行 e（level_row）。另画 OUT_DIR/fig_level_holds（level_figure），
    全部保持段的数和挑法记在 TEST_CASES.json 的 selection 里。

写 forks TEST_DIR 时（2026-12-19 起）画分叉检验的例子（fork_holds、pick_by_forks）；后面再写几个“起点:候选”（清单里第几个起点、候选号）
时不照规则挑，只画指定的这几个分叉（第二轮的大团靶子每档画一个用）。DATA_DIR = 分叉的那一批，MODEL_DIR 里的 PREDICTIONS.npz 是
模型在分叉的样本上的一步检验，TEST_DIR 里是 planner/fork_test.py score 写的 FORK_TEST.json、FORK_TEST.npz、FORK_PATHS.npz。一个例子 = 一个起点上
模型挑中的那个候选的分叉，放它保持的那几步（第 AA 到 BB 步），版面同按档次挑的例子；真实的保持段中途断了的（团没了，或者不在面积
最大的几个团里了），断了以后的步照样放，只是没有跟着的团。挑法：
    变形   模型为“变长”“变圆”挑中的候选里，成了的（挑中的候选真实里成功）取真实的整段变化朝目标方向最大的，没成的取模型说的整段变化
           朝目标方向最大的（模型最有把握却没成；先在撑到最后一步的里面取，一段都没有才取没撑到的）；两类各取“变长”FORK_EACH[0] 段、
           “变圆”FORK_EACH[1] 段
    搬运   模型挑中、撑到最后一步的候选里，第 1 步真实位移朝目标方向走的距离最接近中位数的一段（典型的）、最少的一段
    一条原来的运行（一个起点）只出一段。动画叫 fork_case_run_<原来的种子>_steps_AA-BB_candidate_CC.mp4，挑法和每段的数记在 TEST_CASES.json 的 selection 里。

写 fork_steps 时（2026-12-20 起，“改动清单（第三轮）”的例子动画）后面跟几个分叉的编号：每个分叉只放分叉以后的那几步，跟着每一步声阱
对准的团（各步样本里 clump = 0 的那一条）；没有按档次的那一行 e（这些分叉的动作不是同一种声阱保持一段，没有整段的档次预测）。
为了一眼看出团转没转，跟着的团的粒子按放的第一步开始时在团心的前面还是后面（沿竖通道的正方向为前）涂成深、浅两种颜色
（HALF_AHEAD、HALF_BEHIND），以后一直不变；这时别的粒子都画成灰色。动画叫 fork_case_run_<原来的种子>_steps_AA-BB_candidate_CC.mp4。

版面（上面一行 a、b，下面一行 c、d，两行之间留一条空白）：
    a  整幅相机画面的范围。底色 = 这一步的声压幅值（粒子起始那一层高度上，只画通道里面；和生成器用的是同一个算法），
       圆点 = 仿真器里的粒子（一个粒子 = 一组 16 个泡，画成它的接触半径那么大；蓝 = 这一步开始时在跟着的团里的，
       浅蓝 = 在这一步交给模型的三个近邻里的，灰 = 别的），细实线 = 这一拍相机画面里每个暗区的轮廓
       （不加噪声的画面只做跟踪程序的分割这一步，Run.outlines_at；刚裂出来、跟踪程序还没认的小块也描），
       灰色虚线 = 跟着的团这一步开始时的轮廓（跟踪程序描的；"猜它不动"的答案），深橙色椭圆 = 模型在这一步开始时答的"这一步结束时
       这个团变成的团"（算答案的格子：把握过半的，带“还在不在”出口的模型按 model.check 的新读法；粗 = 跟着的团的，细 = 这一步交给模型的
       别的团各自的答案）。为了一眼分得开"现在的"和"模型预测的"：现在的 = 实心圆点加黑色细实线；预测的 = 深橙色粗线、下面垫白边、
       里面淡淡地填同一种颜色（垫在粒子下面），d 里模型的点也是这个颜色。
       黑方框 = b 画的那一块。设计步的声阱对着哪里不画（这一步是哪一类动作见 c、d）。通道的两条侧壁画成紫色的线（WALL，不和外框同色）。图例、比例尺、时刻都在通道侧壁外面的两条空白里；模型答的椭圆伸到侧壁外面的部分在 a 里不画
       （b 里照画；哪几步有、伸出去多远记在 TEST_CASES.json 的 labels 里）
    b  方框里的画面放大。每一步有一个方框，放在跟着的团那里，装得下它这一步开始时和结束时的样子；平时一样大
       （各步需要的半边长的第 USUAL_PERCENTILE 百分位），团走得远的步按这一步需要的放大；比例尺在 b 框里的右上角（垫一块半透明的白底），长短跟着变。
       方框不跳：一步的最后 GLIDE、下一步的最初 GLIDE（占一步的几成）里匀着滑到下一步的方框，一步的中间不动。
       方框伸到通道外面、相机画面外面的部分没有底色
    c  这一步的旋钮：16 片的小表盘（指针长短 = 强弱，方向 = 先后），中间是音调和竖通道里最大的声压；上面是底色的色标，
       下面写第几步、这一步是哪一类动作（随机步的总音量小于 1 时写出来）
    d  四条曲线，竖线 = 现在放到哪里，浅灰竖线 = 每一步的开头；曲线上面两行图例（动作的类别、曲线）靠右边对齐，
       第一行和字母 d 一样高：
       音调，上沿的色条 = 每一步是哪一类动作；
       （PREDICTIONS.npz 里有 failure 时多一条，2026-12-20 起：这一步会不会失败。蓝线 = 标准答案，失败 = 1、没失败 = 0，
       model/data.py 的 failure_labels；橙点 = 模型在这一步开始时说的把握；五条曲线一共占的高度不变）
       位置差（对数纵轴）：这一步结束时，模型答的团（面积最大的那个）的中心、"猜它不动"（这一步开始时的中心）各自离
       相机看到的团（样本里的第 0 个，一般是面积最大的那个）的中心多远；这一步放完才点上；
       面积、长宽比：蓝线 = 相机看到的（由跟着的团变来的团里面积最大的那个，随着放映往前画），橙点 = 模型答的这一步结束时的值，
       这一步一开始就点上
    e  只有按档次挑的例子有（见 level_row）：左边 = 这一段整段长宽比变化落在五档里的概率，右边 = 抽样连推、模型连推一次、
       相机看到的整段变化，横轴和 d 对齐
放法：连着放，不停顿。存下来的画面一步只有 frames_per_step 张，相邻两张之间放 BETWEEN 拍，粒子的位置按直线补出来
（只用来显示；轮廓由补出来的位置重画相机画面再分割；d 里的曲线只用存下来的画面上的数）。每秒 FRAMES_PER_SECOND 拍。
底色、粒子的颜色、旋钮、模型的答案在一步开头换（旋钮本来就是一步一换；上一步的答案这时拿掉，画面里任何时候每个团只有
一个预测），这一步的答案在开头的 FADE 拍里淡入。最后一张画面多停 END_HOLD 拍。
"""

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Bbox, TransformedBbox
from scipy.stats import rankdata, spearmanr

from ..datagen import designed, helmet
from ..datagen.samples import device_units
from . import style
from .adjust import ACTION_COLOURS, ACTION_WORDS, ACTIONS, action_of
from .answer_movie import ellipse
from .architecture import DIAL_HAND, FRAME, INK, KNOB, MAIN, NEIGHBOUR
from .field import METHODS
from .objective import FIELD_MAP
from .pairs import GREY, pressure_map
from .runs import Run, walled_stem_um
from .sample_movie import DPI, STEP_LINE, TEXT_PT, WIDTH_IN, colours_of, follow, window
from .slope import MOVED_UM

HERE = Path(__file__).resolve().parents[2]
HEIGHT_IN = 5.4                  # 每英寸 DPI 个点时正好是 1920 × 1440 个像素
FRAMES_PER_SECOND = 30           # 动画每秒几拍
BETWEEN = 6                      # 相邻两张存下来的画面之间放几拍（粒子的位置按直线补）
FADE = 6                         # 一步开头这么多拍里，这一步的答案淡入
PREDICTION = "#E66100"           # 模型预测的东西的颜色（椭圆、d 里模型的点）：深橙色，和蓝色的粒子、粉红的底色都分得开
PREDICTION_FILL = 0.22           # 预测的椭圆里面填的同一种颜色有多不透明
GLIDE = 0.3                      # b 的方框在一步的最后这么多、下一步的最初这么多里滑到下一步的方框（占一步的几成）
END_HOLD = 30                    # 最后一张画面多停几拍
PROCESSES = 6                    # 最多几个进程同时画
RATIO_CLEAR = 0.05               # 一步里长宽比的对数变了这么多以上（约 5 %）算形状明显变了的一步
CLEAR_STEPS = 10                 # 按答得可靠不可靠挑时，形状明显变了的步不少于这么多（一条运行的三分之一）的运行才拿来挑
EACH = 3                         # 可靠的、不可靠的各挑几条
FORK_EACH = (2, 1)               # 分叉检验的例子：成了的、没成的各挑几段“变长”的、几段“变圆”的
RELIABLE, UNRELIABLE = "#009E73", "#CC79A7"   # fig_case_selection 里挑中的两类运行的颜色
DIRECTION_WORDS = "Move direction: cosine (mean over steps)"        # fig_case_selection 的横轴
SHAPE_WORDS = "Shape change: rank correlation\n(over steps)"       # fig_case_selection 的纵轴
SUMMARY_WORDS = "Median and interquartile range"                  # fig_case_selection 里中位数十字的图例
ROW_GAP_IN, ROW_PANEL_HEIGHT_IN = 0.22, 1.40   # fig_case_selection_methods 里相邻两个面板之间空多少、一个面板多高（英寸）
HALF_AHEAD, HALF_BEHIND = "#1D4E89", "#F0E442"   # fork_steps 的动画里跟着的团的两半：前一半深蓝，后一半黄
WALL = "#6A3D9A"                 # 通道侧壁的线：紫色，和外框、图上别的东西都不同色
PRESSURE_TOP_KPA = 30.0          # 声压底色的上端：生成器里竖通道最大声压的上限
FIELD_GRID = (321, 181)          # 声压底色算在多少个点上（沿 × 横）
USUAL_PERCENTILE = 75            # b 平时的半边长取各步需要的半边长的第几百分位
VIEW_BAR_UM = 200                # a 的比例尺
ZOOM_BARS_UM = (200, 100, 50, 20, 10, 5)  # b 的比例尺：取不超过半边长一半的最长的一个（半边长最小 10 微米，见 windows）
STEP_WORDS = dict(ACTION_WORDS, random="Random step")  # c 下面写的这一步是哪一类动作
HOLD_ROW_IN = 1.875              # 按档次挑的例子动画下面多出来的一行（e）有多高（英寸；正好 500 个像素，画面的高还是偶数个像素）
LEVEL_NAMES = ("Much rounder", "Rounder", "About the same", "Longer", "Much longer")   # 五档（档号 0–4）在图里的写法
FAN = ((5, 95, 0.16), (25, 75, 0.38))   # e 里抽样连推的两层带：下、上百分位，填色有多不透明
IN_RANGE, OUTSIDE_RANGE = 0.9, 0.3      # e 里五档的条：在档次范围里的、不在的有多不透明


def pick_cases(data, pred):
    """按本文件开头的规则挑六条测试运行。返回 [dict(seed, how, 这条规则用的数), ...]。"""
    steps = int(data["step"].max()) + 1
    table = {}
    for seed in np.unique(data["seed"][pred["rows"]]).tolist():
        track = follow(data, seed, steps, again=True)
        rows = track[track >= 0]
        there = rows[data["after_mask"][rows, 0]]
        aimed = (data["step_class"][rows] == designed.DESIGNED) & (data["high_tone_hold"][rows] > 0) & (data["target_slot"][rows] == 0)
        mine = np.isin(pred["still_sample"], np.flatnonzero(data["seed"][pred["rows"]] == seed))
        table[seed] = dict(
            whole=follow(data, seed, steps) is not None, random_only=bool((data["step_class"][data["seed"] == seed] == designed.RANDOM).all()),
            median_move_um=float(np.median(np.linalg.norm(data["after"][there, 0, :2] - data["before"][there, 0, :2], axis=1))),
            splits_and_joins=int(data["split"][rows].sum() + data["merge"][rows].sum()),
            median_no_change_error_um=float(np.median(pred["still_apart_um"][mine])),
            **{f"{kind}_trap_steps": int((aimed & (data["trap_kind"][rows] == k)).sum()) for k, kind in enumerate(designed.KINDS)})
    plain = lambda numbers: numbers["random_only"] and numbers["whole"]
    rules = (("random steps only, followed cluster moves farthest per step", plain, "median_move_um"),
             ("random steps only, followed cluster splits and takes in neighbours most often", plain, "splits_and_joins"),
             ("most steps of a high-frequency line trap aimed at the followed cluster", None, "line_trap_steps"),
             ("most steps of a high-frequency turned line trap aimed at the followed cluster", None, "cross_trap_steps"),
             ("most steps of a high-frequency point trap aimed at the followed cluster", None, "point_trap_steps"),
             ("clusters move farthest: largest median position error of the no-change guess over all test samples of the run", None,
              "median_no_change_error_um"))
    picked = []
    for how, allowed, score in rules:
        left = [seed for seed, numbers in table.items() if seed not in [one["seed"] for one in picked] and (allowed is None or allowed(numbers))]
        seed = max(left, key=lambda seed: table[seed][score])
        picked.append(dict(seed=seed, how=how, runs_to_choose_from=len(left), **{score: table[seed][score]}))
    return picked


def answer_reader(pred):
    """返回一个函数：样本在 data 里的行号 → 模型对它算答案的那些格子的 8 个数（几个 × 8）。
    哪些格子算答案：带"还在不在"出口的模型按 model.check 存的新读法（answered），没有这一项的旧文件按把握过半。"""
    where = {int(row): k for k, row in enumerate(pred["rows"])}
    counted = pred["answered"] if "answered" in pred else pred["sure"] > 0.5
    return lambda row: pred["numbers"][where[int(row)]][counted[where[int(row)]]]


def followed_numbers(data, said, track):
    """跟着的团每一步的数。返回 dict：
    answers  模型每一步算答案的那些格子（列表，每步一个 几个 × 8 的数组；画面里没有团的步是空的）
    model    其中面积最大的那个（步 × 8；没有答案的步是空值）
    start    这一步开始时的它（步 × 8；画面里没有团的步是空值）
    truth    这一步结束时相机看到的由它变来的团（样本里的第 0 个，一般是面积最大的那个；步 × 8；找不到了的步是空值）
    8 个数的顺序同 datagen.samples.NUMBERS。"""
    nothing = np.full(8, np.nan)
    answers = [said(row) if row >= 0 else np.zeros((0, 8)) for row in track]
    return dict(answers=answers, model=np.array([numbers[numbers[:, 2].argmax()] if len(numbers) else nothing for numbers in answers]),
                start=np.array([data["before"][row, 0, :8] if row >= 0 else nothing for row in track]),
                truth=np.array([data["after"][row, 0] if row >= 0 and data["after_mask"][row, 0] else nothing for row in track]))


def reliability(data, said, track):
    """一条运行里模型对跟着的团答得怎样：方向、变形两个数（算法见本文件开头），和算它们用了多少步。"""
    numbers = followed_numbers(data, said, track)
    start, truth, model = numbers["start"], numbers["truth"], numbers["model"]
    true_move, model_move = truth[:, :2] - start[:, :2], model[:, :2] - start[:, :2]
    far = np.hypot(*true_move.T)
    there = track >= 0
    only_moved = np.zeros(len(track), bool)
    only_moved[there] = ~(data["split"] | data["merge"] | data["merge_with_other"])[track[there]]
    use = only_moved & np.isfinite(model[:, 0]) & (np.nan_to_num(far) > MOVED_UM)
    cosine = (true_move[use] * model_move[use]).sum(1) / (far[use] * np.hypot(*model_move[use].T) + 1e-12)
    ratio = lambda values: values[:, 3] / values[:, 4]
    both = np.isfinite(truth[:, 0]) & np.isfinite(model[:, 0])
    true_change, model_change = np.log(ratio(truth[both]) / ratio(start[both])), np.log(ratio(model[both]) / ratio(start[both]))
    clear = np.abs(true_change) > RATIO_CLEAR
    return dict(direction_cosine=float(cosine.mean()), direction_steps=int(use.sum()), direction_steps_within_45_degrees=int((cosine > np.cos(np.pi / 4)).sum()),
                direction_steps_into_the_wrong_half=int((cosine < 0).sum()),
                shape_rank_correlation=float(spearmanr(true_change, model_change)[0]), shape_steps=int(both.sum()),
                steps_with_clear_shape_change=int(clear.sum()),
                clear_steps_with_the_change_on_the_right_side=int(((true_change > 0) == (model_change > 0))[clear].sum()),
                mean_shape_error_ln=dict(model=float(np.abs(model_change - true_change).mean()), no_change=float(np.abs(true_change).mean())))


def pick_by_reliability(data, pred):
    """看着模型的答案挑：答得可靠的、不可靠的各 EACH 条（规则见本文件开头）。
    返回（挑中的 [dict(seed, how, kind, 两个数……), ...]，可靠的在前；全部测试运行的两个数和名次 [dict, ...]）。"""
    steps, said = int(data["step"].max()) + 1, answer_reader(pred)
    table = [dict(seed=seed, **reliability(data, said, follow(data, seed, steps, again=True))) for seed in np.unique(data["seed"][pred["rows"]]).tolist()]
    pool = [one for one in table if one["steps_with_clear_shape_change"] >= CLEAR_STEPS]
    total = rankdata([-one["direction_cosine"] for one in pool]) + rankdata([-one["shape_rank_correlation"] for one in pool])
    for one, rank_sum in zip(pool, total):
        one["rank_sum"] = float(rank_sum)
    ordered = sorted(pool, key=lambda one: (one["rank_sum"], -one["direction_cosine"]))
    for place, one in enumerate(ordered):
        one["place"] = place + 1
    picked = [dict(one, kind=kind, how=f"{kind}: {how} sum of the two ranks among the {len(pool)} runs with at least {CLEAR_STEPS} steps of clear shape change")
              for kind, how, chosen in (("reliable", "smallest", ordered[:EACH]), ("unreliable", "largest", ordered[::-1][:EACH])) for one in chosen]
    return picked, table


def level_holds(data, model_dir):
    """带档次头的组合模型（MODEL_DIR）的测试保持段，一段一个 dict：hold（第几段）、run、steps（运行里的第几步，从 0 起）、rows（各步的样本）、
    probabilities、range、true_level、counted（三个种子合抽的，CHECK_LEVELS_SCOPE.npz）、true_path、model_path（这个模型连推一次的）、
    draws（三个种子抽样连推的，份 × 步；HOLD_PATHS_SCOPE.npz）、edges（档的界线，这个模型 CHECK_HOLDS_SCOPE.json 里记的）。"""
    folder = Path(model_dir)
    levels, paths = dict(np.load(folder.parent / "CHECK_LEVELS_SCOPE.npz")), dict(np.load(folder.parent / "HOLD_PATHS_SCOPE.npz"))
    mine = list(paths["seeds"]).index(json.loads((folder / "TRAINING.json").read_text())["config"]["training"]["seed"])
    edges = tuple(json.loads((folder / "CHECK_HOLDS_SCOPE.json").read_text())["levels"]["edges"])
    found = []
    for h, rows in enumerate(paths["rows"]):
        n = int((rows >= 0).sum())
        found.append(dict(hold=h, run=int(data["seed"][rows[0]]), steps=[int(step) for step in data["step"][rows[:n]]], rows=rows[:n],
                          probabilities=levels["probabilities"][h], range=levels["range"][h], true_level=int(levels["true_level"][h]),
                          counted=bool(levels["counted"][h]), true_path=paths["true_path"][h, :n], model_path=paths["model_path"][mine, h, :n],
                          draws=paths["draw_path"][:, h, :, :n].reshape(-1, n), edges=edges))
    return found


def pick_by_levels(holds):
    """按整段的档次挑保持段（规则见本文件开头）。返回（挑中的 [dict]，可靠的在前；三个种子都算进来的全部保持段的表 [dict]）。"""
    table = []
    for one in holds:
        if one["counted"]:
            spread = np.nanpercentile(one["draws"][:, -1], (FAN[0][0], 50, FAN[0][1]))
            table.append(dict(hold=one["hold"], seed=one["run"], first_step=one["steps"][0] + 1, last_step=one["steps"][-1] + 1,
                              true_level=one["true_level"], true_change_ln=float(one["true_path"][-1]),
                              sampled_change_ln=dict(zip(("low", "median", "high"), spread.tolist())),
                              probabilities=one["probabilities"].tolist(), probability_of_the_true_level=float(one["probabilities"][one["true_level"]]),
                              range=np.flatnonzero(one["range"]).tolist(), in_range=bool(one["range"][one["true_level"]])))
    pools = (("reliable", [t for t in table if t["in_range"] and t["true_level"] != 2], -1,
              "true level inside the calibrated 90% level range and not level 2; largest probability of the true level"),
             ("unreliable", [t for t in table if not t["in_range"]], 1, "true level outside the calibrated 90% level range; smallest probability of the true level"))
    picked, runs = [], set()
    for kind, pool, sign, how in pools:
        for one in sorted(pool, key=lambda t: sign * t["probability_of_the_true_level"]):
            if one["seed"] not in runs and sum(p["kind"] == kind for p in picked) < EACH:
                picked.append(dict(one, kind=kind, how=f"{kind}: {how} ({len(pool)} holds to choose from, one hold per run)"))
                runs.add(one["seed"])
    return picked, table


def fork_holds(data, model_dir, test_dir):
    """分叉检验里每个分叉的保持段，一段一个 dict，各项同 level_holds（true_level：没撑到最后一步的是 −1；rows 里没有真实样本的步是 −1），
    另有 state、candidate、origin（原来那条运行的种子）、survived、true_change_ln、model_change_ln（三个种子的平均）、
    move_first_um（第 1 步真实的位移：沿、横）、movie（动画的文件名）。没有保持段的分叉不在里面。"""
    test_dir = Path(test_dir)
    made, paths = np.load(test_dir / "FORK_TEST.npz"), np.load(test_dir / "FORK_PATHS.npz")
    record = json.loads((test_dir / "FORK_TEST.json").read_text())
    mine = list(paths["seeds"]).index(json.loads((Path(model_dir) / "TRAINING.json").read_text())["config"]["training"]["seed"])
    found = []
    for s, c in zip(*np.nonzero(paths["rows"][:, :, 0] >= 0)):
        rows = paths["rows"][s, c]
        first = int(data["step"][rows[0]])
        steps = list(range(first, first + len(rows)))
        candidate = int(made["candidates"][c])
        found.append(dict(hold=len(found), run=int(data["seed"][rows[0]]), steps=steps, rows=rows, probabilities=made["probabilities"][s, c],
                          range=made["in_range"][s, c], true_level=int(made["true_level"][s, c]) if made["survived"][s, c] else -1,
                          counted=bool(made["counted"][s, c]), true_path=paths["true_path"][s, c], model_path=paths["model_path"][mine, s, c],
                          draws=paths["draw_path"][:, s, c].reshape(-1, len(rows)), edges=tuple(record["level_edges"]), state=int(s), candidate=candidate,
                          origin=int(made["seed"][s]), survived=bool(made["survived"][s, c]), true_change_ln=float(made["true_change_ln"][s, c]),
                          model_change_ln=float(made["model_change_ln"][s, c]), move_first_um=made["true_move_first_um"][s, c],
                          movie=f"fork_case_run_{int(made['seed'][s]):06d}_steps_{first + 1:02d}-{first + len(rows):02d}_candidate_{candidate:02d}.mp4"))
    return found


def pick_by_forks(holds, test_dir):
    """分叉检验的例子怎么挑（规则见本文件开头）。返回（挑中的 [dict]：seed = 分叉的编号、hold、kind、how 和这一段的数；模型挑中的全部段的表 [dict]）。"""
    made = np.load(Path(test_dir) / "FORK_TEST.npz")
    record = json.loads((Path(test_dir) / "FORK_TEST.json").read_text())
    edge, test = record["level_edges"][0], record["config"]["test"]
    at = {(one["state"], one["candidate"]): one for one in holds}
    listed = lambda one: None if np.isnan(one) else float(one)
    table = []
    for goal, sign, picks in (("longer", 1.0, made["pick_longer"]), ("rounder", -1.0, made["pick_rounder"])):
        for s, candidate in enumerate(picks):
            one = at.get((s, int(candidate)))
            if one is None or (goal == "rounder" and not made["long"][s]):
                continue
            success = one["survived"] and sign * one["true_change_ln"] >= edge
            table.append(dict(hold=one["hold"], seed=one["run"], origin=one["origin"], state=s, candidate=one["candidate"], goal=goal, success=bool(success),
                              first_step=one["steps"][0] + 1, last_step=one["steps"][-1] + 1, survived=one["survived"],
                              true_change_ln=listed(one["true_change_ln"]), model_change_ln=listed(one["model_change_ln"]),
                              order=sign * (one["true_change_ln"] if success else one["model_change_ln"])))
    aims = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])        # 四个目标方向（沿、横），顺序同 planner/fork_test.py 的 AIMS
    for s, row in enumerate(made["pick_move"]):
        for direction, candidate in enumerate(row):
            one = at.get((s, int(candidate)))
            if one is not None and np.isfinite(one["move_first_um"]).all():
                table.append(dict(hold=one["hold"], seed=one["run"], origin=one["origin"], state=s, candidate=one["candidate"], goal="move",
                                  target_direction=("across +", "along +", "across -", "along -")[direction], first_step=one["steps"][0] + 1,
                                  last_step=one["steps"][-1] + 1, survived=one["survived"], toward_target_first_step_um=float(one["move_first_um"] @ aims[direction]),
                                  picked_the_candidate_aimed_that_way=bool(int(candidate) == test["move_candidates"][direction])))
    pools = [(f"picked to make the cluster {goal} and it worked", [t for t in table if t["goal"] == goal and t["success"]], count,
              f"model's pick for '{goal}' succeeded in the simulator; largest true change toward the goal")
             for goal, count in zip(("longer", "rounder"), FORK_EACH)]
    for goal, count in zip(("longer", "rounder"), FORK_EACH):
        missed = [t for t in table if t["goal"] == goal and not t["success"]]
        pools.append((f"picked to make the cluster {goal} and it did not work", [t for t in missed if t["survived"]] or missed, count,
                      f"model's pick for '{goal}' did not succeed in the simulator (holds kept all steps first); largest change toward the goal according to the model"))
    moves = [t for t in table if t["goal"] == "move" and t["survived"]]
    middle = float(np.median([t["toward_target_first_step_um"] for t in moves]))
    pools += [("picked to move the cluster: a typical first step", [dict(t, order=-abs(t["toward_target_first_step_um"] - middle)) for t in moves], 1,
               f"model's pick for a target direction, kept all steps; first-step move toward the target closest to the median ({middle:.1f} um)"),
              ("picked to move the cluster: least toward the target", [dict(t, order=-t["toward_target_first_step_um"]) for t in moves], 1,
               "model's pick for a target direction, kept all steps; smallest first-step move toward the target")]
    picked, origins = [], set()
    for kind, pool, count, how in pools:
        for one in sorted(pool, key=lambda t: -t["order"]):
            if one["origin"] not in origins and sum(p["kind"] == kind for p in picked) < count:
                picked.append(dict({key: value for key, value in one.items() if key != "order"}, kind=kind,
                                   how=f"{how} ({len(pool)} to choose from, one hold per start state)"))
                origins.add(one["origin"])
    return picked, [{key: value for key, value in one.items() if key != "order"} for one in table]


def level_figure(table, picked, edges, out_dir):
    """fig_level_holds：三个种子都算进来的测试保持段，一段一个点。横轴 = 真实的整段 ln(长/宽) 变化，纵轴 = 三个种子抽样连推的整段变化的
    中位数，竖线 = 5–95 %；虚线 = 档的界线，灰色斜线 = 说的等于真实的。实心灰 = 真实的档在校准过的 90 % 档次范围里，空心 = 不在；
    挑中的按可靠、不可靠上色，写上运行。存成 out_dir/fig_level_holds.png、.pdf。"""
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    fig.subplots_adjust(left=0.19, right=0.975, bottom=0.115, top=0.88)          # 正方形的坐标轴正好填满（宽、高都约 2.75 英寸）
    true = np.array([t["true_change_ln"] for t in table])
    said = np.array([[t["sampled_change_ln"][key] for key in ("low", "median", "high")] for t in table])
    inside = np.array([t["in_range"] for t in table])
    top = 1.08 * max(np.abs(true).max(), np.abs(said).max())
    for edge in (-edges[1], -edges[0], edges[0], edges[1]):
        ax.axhline(edge, color=STEP_LINE, lw=0.6, ls=(0, (3, 2)), zorder=0)
        ax.axvline(edge, color=STEP_LINE, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.plot([-top, top], [-top, top], color=GREY, lw=0.6, zorder=1)
    ax.vlines(true, said[:, 0], said[:, 2], color=GREY, lw=0.6, zorder=2)
    ax.plot(true[inside], said[inside, 1], "o", ms=3.0, mfc=GREY, mec="white", mew=0.3, zorder=3, label="True level in the 90% level range")
    ax.plot(true[~inside], said[~inside, 1], "o", ms=3.0, mfc="white", mec=GREY, mew=0.7, zorder=3, label="True level outside the range")
    for kind, colour, word in (("reliable", RELIABLE, "Picked as reliable"), ("unreliable", UNRELIABLE, "Picked as unreliable")):
        chosen = [one for one in picked if one["kind"] == kind]
        ax.plot([one["true_change_ln"] for one in chosen], [one["sampled_change_ln"]["median"] for one in chosen], "o", ms=4.4, mfc=colour, mec="white",
                mew=0.5, zorder=5, label=word)
    ax.set_xlim(-top, top)
    ax.set_ylim(-top, top)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("True whole-hold change of ln(length/width)")
    ax.set_ylabel("Predicted whole-hold change\n(sampled rollouts: median, 5–95%)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.995), ncol=2, fontsize=7, handletextpad=0.4, columnspacing=1.2,
               borderpad=0.0, borderaxespad=0.0, labelspacing=0.35)
    # 竖线上密密地取点（最长的竖线上相邻两点也不到 0.02），只拦字的框：字不压竖线，连到点上的细线可以跨过竖线
    heights = said[:, :1] + np.linspace(0.0, 1.0, 80) * (said[:, 2:] - said[:, :1])
    place_labels(fig, ax, [(f"run {one['seed']}", one["true_change_ln"], one["sampled_change_ln"]["median"]) for one in picked],
                 np.column_stack([true, said[:, 1]]), strokes=np.column_stack([np.repeat(true, heights.shape[1]), heights.ravel()]))
    style.save(fig, out_dir, "fig_level_holds")
    plt.close(fig)


# 挑中的运行的标签放在哪：从近到远（LABEL_DISTANCES，pt）、每个距离上按 LABEL_ANGLES 的方向（度，0 = 右，先左右、后上下、再斜着）
# 一个一个试，用第一个合适的：字不出框、不压点、不压已经摆好的字，连到点上的细线（离点远时才画）不贴着别的点、不穿过已经摆好的字，
# 已经摆好的细线也不穿过它；没有细线时，离字最近的得是它自己的点（别的点离字比它还近就看不出标的是哪个）。
# 都不行就用第一个（紧挨着点的左边）。从上往下一个一个摆。
LABEL_DISTANCES = (4.5, 12.0, 20.0, 30.0, 42.0, 56.0, 72.0, 90.0, 110.0)
LABEL_ANGLES = (180, 0, 90, 270, 135, 225, 45, 315, 158, 202, 22, 338, 112, 248, 68, 292)


def place_labels(fig, ax, labels, points, frame=None, strokes=None):
    """labels：[(字, x, y)]，points：图上所有的点（个数 × 2，数据坐标）。规则见 LABEL_DISTANCES 上面的说明。
    frame：字可以放在哪个范围里（像素的 Bbox）；不给就是坐标轴的框。
    strokes：图上的线上密密取的点（个数 × 2，数据坐标）：字的框不能压着，细线可以跨过，也不算"离字最近的点"。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame, marks = ax.get_window_extent(renderer) if frame is None else frame, ax.transData.transform(points)
    traced = ax.transData.transform(strokes) if strokes is not None else np.empty((0, 2))
    room, scale = 2.4 * fig.dpi / 72, fig.dpi / 72                  # 点的半径（像素）再留一点；1 pt 是几个像素
    boxes, lines = [], []
    for word, x, y in sorted(labels, key=lambda one: -one[2]):
        at = ax.transData.transform((x, y))
        first = None
        for distance in LABEL_DISTANCES:
            for angle in LABEL_ANGLES:
                along, up = np.cos(np.radians(angle)), np.sin(np.radians(angle))
                far = distance > 6
                label = ax.annotate(word, (x, y), xytext=(distance * along, distance * up), textcoords="offset points", fontsize=7, color=INK,
                                    ha="left" if along > 0.3 else "right" if along < -0.3 else "center",
                                    va="bottom" if up > 0.3 else "top" if up < -0.3 else "center",
                                    arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0.5, shrinkB=2.8) if far else None)
                label.update_positions(renderer)
                box = Text.get_window_extent(label, renderer)       # 只要字的框（细线另算）
                start = at + distance * scale * np.array([along, up])
                line = MplPath([start, at]) if far else None
                near = box.padded(room)
                covers = any(((every[:, 0] >= near.x0) & (every[:, 0] <= near.x1) & (every[:, 1] >= near.y0) & (every[:, 1] <= near.y1)).any()
                             for every in (marks, traced))
                own = np.hypot(*(marks - at).T) <= room            # 它自己的点
                if far:                                         # 细线离别的点有多近
                    share = np.clip(((marks - start) @ (at - start)) / ((at - start) @ (at - start)), 0.0, 1.0)
                    gap = np.hypot(*(start + share[:, None] * (at - start) - marks).T)
                    covers |= ((gap < room) & ~own).any()
                else:                                           # 各个点离字的框多远：别的点不能比它自己的点还近
                    gap = np.hypot(marks[:, 0] - np.clip(marks[:, 0], box.x0, box.x1), marks[:, 1] - np.clip(marks[:, 1], box.y0, box.y1))
                    covers |= (gap[~own] <= gap[own].min() + room).any()
                good = (frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1 and not covers
                        and not any(box.overlaps(other) for other in boxes) and not any(other.intersects_bbox(box) for other in lines)
                        and (line is None or not any(line.intersects_bbox(other) for other in boxes)))
                if good:
                    if first is not None:
                        first[0].remove()
                    first = (label, box, line)
                    break
                if first is None:
                    first = (label, box, line)                  # 留着备用
                else:
                    label.remove()
            else:
                continue
            break
        boxes.append(first[1])
        if first[2] is not None:
            lines.append(first[2])


def middle_of(table):
    """全部运行两个数各自的中位数和四分位：（中位数, 第 25 百分位, 第 75 百分位），每个都是 (方向, 变形)。"""
    both = np.array([(one["direction_cosine"], one["shape_rank_correlation"]) for one in table])
    return (np.median(both, axis=0), *np.percentile(both, (25, 75), axis=0))


def selection_panel(ax, table, picked):
    """一个模型在全部测试运行上的方向、变形两个数，一条运行一个点：实心灰 = 拿来挑的，空心灰 = 形状没怎么变、不挑；
    黑框白心的菱形加横竖两条线 = 全部运行两个数各自的中位数和四分位范围（大部分点在哪里）；picked 里的运行按可靠、不可靠上色
    （picked 是空的就没有）。轴的范围、刻度和名字由调用的一方定。"""
    both = np.array([(one["direction_cosine"], one["shape_rank_correlation"]) for one in table])
    ranked = np.array(["rank_sum" in one for one in table])
    ax.plot(*both[ranked].T, "o", ms=3.0, mfc=GREY, mec="white", mew=0.3, zorder=2, label="Ranked runs")
    ax.plot(*both[~ranked].T, "o", ms=3.0, mfc="white", mec=GREY, mew=0.6, zorder=2, label="Not ranked: shape hardly changes")
    middle, low, high = middle_of(table)
    ax.errorbar(*middle, xerr=[[middle[0] - low[0]], [high[0] - middle[0]]], yerr=[[middle[1] - low[1]], [high[1] - middle[1]]], fmt="D", ms=4.0,
                mfc="white", mec=INK, mew=0.9, ecolor=INK, elinewidth=0.9, capsize=2.0, capthick=0.9, zorder=4, label=SUMMARY_WORDS)
    for kind, colour, word in (("reliable", RELIABLE, "Picked as reliable"), ("unreliable", UNRELIABLE, "Picked as unreliable")):
        chosen = [one for one in picked if one["kind"] == kind]
        ax.plot([one["direction_cosine"] for one in chosen], [one["shape_rank_correlation"] for one in chosen], "o", ms=4.4, mfc=colour, mec="white",
                mew=0.5, zorder=5, label=word)
    ax.tick_params(labelsize=7)
    ax.grid(color=STEP_LINE, lw=0.4)
    ax.set_axisbelow(True)


def legend_entries(ax):
    """selection_panel 画的东西的图例，顺序固定：两种灰点、中位数十字、两种挑中的点。"""
    found = {label: handle for handle, label in zip(*ax.get_legend_handles_labels())}
    order = ("Ranked runs", "Not ranked: shape hardly changes", SUMMARY_WORDS, "Picked as reliable", "Picked as unreliable")
    return [found[label] for label in order], list(order)


def selection_labels(fig, ax, table, picked, frame=None):
    """挑中的运行旁边写上种子（标签的位置见 place_labels；frame 同 place_labels）。中位数十字的两条线也算标签不能压的地方。"""
    middle, low, high = middle_of(table)
    along = np.linspace(0.0, 1.0, 15)
    bars = np.concatenate([np.column_stack([low[0] + along * (high[0] - low[0]), np.full(15, middle[1])]),
                           np.column_stack([np.full(15, middle[0]), low[1] + along * (high[1] - low[1])])])
    place_labels(fig, ax, [(f"run {one['seed']}", one["direction_cosine"], one["shape_rank_correlation"]) for one in picked],
                 np.concatenate([np.array([(one["direction_cosine"], one["shape_rank_correlation"]) for one in table]), bars]), frame)


def selection_figure(table, picked, out_dir):
    """一个模型的 fig_case_selection（单张）：selection_panel 加上标签。存成 out_dir/fig_case_selection.png、.pdf。"""
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.135, top=0.83)
    selection_panel(ax, table, picked)
    ax.set_xlabel(DIRECTION_WORDS)
    ax.set_ylabel(SHAPE_WORDS)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.12 * (high - low))                     # 上面、右边各留出一条放标签的地方（右边那条不标刻度）
    ticks, (left, right) = ax.get_xticks(), ax.get_xlim()
    ax.set_xlim(left, right + 0.15 * (right - left))
    ax.set_xticks(ticks[(ticks >= left) & (ticks <= right)])
    fig.legend(*legend_entries(ax), loc="upper left", bbox_to_anchor=(0.02, 0.995), ncol=2, fontsize=7, handletextpad=0.4, columnspacing=1.2,
               borderpad=0.0, borderaxespad=0.0, labelspacing=0.35)
    selection_labels(fig, ax, table, picked)
    style.save(fig, out_dir, "fig_case_selection")
    plt.close(fig)


def method_word(folder):
    """模型文件夹 → figures.field 里这种方法的英文名（METHODS；文件夹名 = 开头 + 随机数种子）。"""
    name = Path(folder).name
    return next(word for stem, word, *_ in METHODS if name.startswith(stem) and name[len(stem):].isdigit())


def selection_row(cases_dir, data_dir, *model_dirs):
    """几个模型的 fig_case_selection 排成一行（用法见本文件开头）。
    各面板的轴范围、刻度一样：两个轴的下端比所有模型里最小的数再低 0.05 以上、往下凑到 0.05 的整数倍，上端都是 1.05（两个数最大都是 1）；
    主刻度每 0.5 一个，网格线每 0.25 一条；面板高 ROW_PANEL_HEIGHT_IN，宽 = 页宽减去两边和面板之间的空以后均分。
    最上面一行是图例（在几个面板的正上方居中），下面一行是字母和方法名（方法名只占一行，都在同一条基线上；最后一个面板的名字长，可以伸到右边距里），
    横轴的名字写在整行下面的中间，纵轴的名字只写在第一个面板。挑中的运行的标签可以放到图的右边距里（右上角的点旁边没有地方），
    所以画例子动画的那个模型要放在最后一个。"""
    style.use_arial()
    cases_dir = Path(cases_dir)
    record = json.loads((cases_dir / "TEST_CASES.json").read_text())
    data = dict(np.load(Path(data_dir) / "dataset_main_clump.npz"))
    tables = [pick_by_reliability(data, dict(np.load(Path(folder) / "PREDICTIONS.npz")))[1] for folder in model_dirs]
    picked = [one for one in record["runs"] if "kind" in one]
    shown = [Path(folder).resolve() == (HERE / record["model_dir"]).resolve() for folder in model_dirs]
    values = np.array([(one["direction_cosine"], one["shape_rank_correlation"]) for table in tables for one in table])
    low, high = np.floor((np.nanmin(values, axis=0) - 0.05) * 20) / 20, 1.05
    n = len(model_dirs)
    left_in, right_in, bottom_in = 0.52, 0.48, 0.42                    # 左边放纵轴的字，右边放标签，下边放横轴的字（英寸）
    title_in, legend_in, top_in = 0.13, 0.33, 0.49                     # 面板上沿以上：方法名的基线、图例的下沿、图的上沿
    width_in = (style.PAGE_WIDTH_IN - left_in - right_in - (n - 1) * ROW_GAP_IN) / n
    height_in = ROW_PANEL_HEIGHT_IN
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, bottom_in + height_in + top_in))
    w, h = fig.get_size_inches()
    top = bottom_in + height_in
    axes = []
    for k, (folder, table, mine) in enumerate(zip(model_dirs, tables, shown)):
        x0 = left_in + k * (width_in + ROW_GAP_IN)
        ax = fig.add_axes((x0 / w, bottom_in / h, width_in / w, height_in / h), sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        selection_panel(ax, table, picked if mine else [])
        ax.grid(which="minor", color=STEP_LINE, lw=0.4)
        ax.tick_params(which="minor", length=0)
        if k:
            ax.tick_params(labelleft=False)
        fig.text(x0 / w, (top + title_in) / h, "abcdefgh"[k], fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text((x0 + 0.13) / w, (top + title_in) / h, method_word(folder), fontsize=7, ha="left", va="baseline")
        axes.append(ax)
    axes[0].set_xlim(low[0], high)
    axes[0].set_ylim(low[1], high)
    for axis in (axes[0].xaxis, axes[0].yaxis):
        axis.set_major_locator(MultipleLocator(0.5))
        axis.set_minor_locator(MultipleLocator(0.25))
    axes[0].set_ylabel(SHAPE_WORDS)
    centre = (left_in + (n * width_in + (n - 1) * ROW_GAP_IN) / 2) / w
    fig.text(centre, 0.03 / h, DIRECTION_WORDS, fontsize=7, ha="center", va="bottom")
    marked = axes[shown.index(True)]
    fig.legend(*legend_entries(marked), loc="lower center", bbox_to_anchor=(centre, (top + legend_in) / h), ncol=5, fontsize=7,
               handletextpad=0.4, columnspacing=1.6, borderpad=0.0, borderaxespad=0.0)
    box = marked.get_window_extent()
    selection_labels(fig, marked, tables[shown.index(True)], picked, Bbox.from_extents(box.x0, box.y0, fig.bbox.x1 - 0.03 * fig.dpi, box.y1))
    style.save(fig, cases_dir, "fig_case_selection_methods")
    plt.close(fig)
    selection_figure(tables[shown.index(True)], picked, cases_dir)
    numbers = dict(cases_dir=str(cases_dir), data_dir=str(data_dir), clear_steps_needed=CLEAR_STEPS, axis_low=low.tolist(), axis_high=high, models=[])
    for folder, table, mine in zip(model_dirs, tables, shown):
        middle, first, third = middle_of(table)
        numbers["models"].append(dict(
            model_dir=str(folder), method=method_word(folder), picked_runs_shown=mine, test_runs=len(table), ranked_runs=sum("rank_sum" in one for one in table),
            median=dict(direction_cosine=middle[0], shape_rank_correlation=middle[1]),
            interquartile_range=dict(direction_cosine=[first[0], third[0]], shape_rank_correlation=[first[1], third[1]]),
            runs=[dict(seed=one["seed"], direction_cosine=one["direction_cosine"], shape_rank_correlation=one["shape_rank_correlation"], ranked="rank_sum" in one)
                  for one in table]))
    (cases_dir / "CASE_SELECTION_METHODS.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("saved", cases_dir / "CASE_SELECTION_METHODS.json")


def windows(data, track, view_centre_um):
    """每一步放大的那一块：（各步的中心 (沿, 横), 各步的半边长, 平时的半边长），微米。
    一步的方框装得下这一步开始时跟着的团和它这一步结束时变成的团（sample_movie.window 只给这一步）；半边长平时取各步需要的
    第 USUAL_PERCENTILE 百分位（往上凑到 10 微米的整数倍），需要得更多的步按这一步自己的。
    这一步以后团找不到了：方框放在它开始时的位置；画面里没有团的步：沿用上一步的方框（头一步就没有团时放在画面中间）。"""
    own = {n: window(data, track[n:n + 1]) for n, row in enumerate(track) if row >= 0 and data["after_mask"][row].any()}
    usual = float(np.ceil(np.percentile([half for _, half in own.values()], USUAL_PERCENTILE) / 10) * 10)
    centre, centres, halves = np.array([view_centre_um, 0.0]), [], []
    for n, row in enumerate(track):
        if n in own:
            centre = own[n][0]
        elif row >= 0:
            centre = data["before"][row, 0, :2]
        centres.append(centre)
        halves.append(max(usual, own[n][1]) if n in own else usual)
    return np.array(centres), np.array(halves), usual


def predicted(ax, numbers, weight, rim):
    """模型预测的一个团：深橙色椭圆（下面垫白边），里面淡淡地填同一种颜色（垫在粒子下面）。
    返回 [(画上去的东西, 它完全显出来时有多不透明), ...]；刚画上去时是全透明的，由调用的一方淡入。"""
    edge = ellipse(ax, numbers, weight, rim, colour=PREDICTION)
    edge.set_zorder(6)
    fill = ax.add_patch(Ellipse(numbers[:2], numbers[3], numbers[4], angle=numbers[5], facecolor=PREDICTION, edgecolor="none", zorder=3))
    return [(edge, 1.0), (fill, PREDICTION_FILL)]


def beyond_wall(numbers, wall_um):
    """模型答的一个团（椭圆）伸到侧壁外面多远，微米；负的 = 还差多少才到侧壁。numbers：答案的八个数（沿、横、面积、长、宽、长轴的方向……）。"""
    turn = np.deg2rad(numbers[5])
    return float(abs(numbers[1]) + np.hypot(numbers[3] / 2 * np.sin(turn), numbers[4] / 2 * np.cos(turn)) - wall_um)


def level_row(place, over, hold, times, per, curves, right):
    """e（按档次挑的例子下面多出来的一行，高 HOLD_ROW_IN）：这个保持段整段长宽比的变化。place、over 同 page。
    左边 = 三个种子合抽的五档概率，一档一根横条，五档一样高（从下到上是明显变圆到明显变长）；深橙色 = 在校准过的 90 % 档次范围里的档，
           浅的 = 不在；最后一步放完，真实落在的那一档框上蓝框。
    右边 = 横轴同 d（时刻）；纵轴 = 从这一段第一步之前起 ln(长/宽) 变了多少（线性；范围按这一段画出来的数取，至少到 ±0.5，四条档的界线
           都在里面）；虚线 = 档的界线。深橙色的两层带 = 三个种子抽样连推每一步以后的 5–95 %、25–75 %（每一步取百分位，步与步之间连直线），
           深橙色的点 = 这个模型连推一次的，蓝线和蓝点 = 相机看到的（样本里的数，每一步结束时一个），随着放映往前画。
    概率和两种连推都是这一段开始时定下的（模型从第一步之前出发，自己连推到段尾），动画从这一段的第一步开始放，所以一开始就全画上。
    返回 show(moment, finished)：moment = 放到的时刻，finished = 最后一步放完了没有。"""
    steps, edges = np.array(hold["steps"]), hold["edges"]
    at = np.concatenate([[times[steps[0] * per]], times[(steps + 1) * per]])       # 第一步之前、每一步结束时的时刻
    draws = np.column_stack([np.zeros(len(hold["draws"])), hold["draws"]])
    model, true = np.concatenate([[0.0], hold["model_path"]]), np.concatenate([[0.0], hold["true_path"]])
    bands = [(np.nanpercentile(draws, low, axis=0), np.nanpercentile(draws, high, axis=0), alpha) for low, high, alpha in FAN]
    shown = np.concatenate([bands[0][0], bands[0][1], model, true])
    lowest, highest = np.nanmin(shown), np.nanmax(shown)
    pad = 0.08 * (highest - lowest)
    lines = np.array([-edges[1], -edges[0], edges[0], edges[1]])                    # 四条档的界线
    bottom, height = 0.36, HOLD_ROW_IN - 0.30 - 0.36
    ax_fan, ax_bars = place(curves, bottom, right - curves, height), place(0.86, bottom, 0.62, height)
    ax_fan.set_ylim(min(-0.5, lowest - pad), max(0.5, highest + pad))
    for edge in lines:
        ax_fan.axhline(edge, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for low, high, alpha in bands:
        ax_fan.fill_between(at, low, high, color=PREDICTION, alpha=alpha, lw=0, zorder=2)
    ax_fan.plot(at, model, "-o", color=PREDICTION, lw=0.6, ms=2.6, mec="none", zorder=4, clip_on=False)
    camera, = ax_fan.plot(at, true, "-o", color=MAIN, lw=0.9, ms=2.6, mec="none", zorder=5)   # 放到哪里露到哪里（show 里换裁剪的框）
    for j in range(len(LEVEL_NAMES)):
        ax_bars.barh(j, hold["probabilities"][j], height=0.7, color=PREDICTION, alpha=IN_RANGE if hold["range"][j] else OUTSIDE_RANGE, lw=0, zorder=2)
    level = hold["true_level"]
    truth = ax_bars.add_patch(Rectangle((0, level - 0.46), 1.0, 0.92, fill=False, edgecolor=MAIN, lw=1.3, zorder=3, clip_on=False))   # level = −1（分叉没撑到最后一步）时不显示
    ax_bars.set_xlim(0, 1)
    ax_bars.set_ylim(-0.5, len(LEVEL_NAMES) - 0.5)
    ax_bars.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax_bars.set_yticks(range(len(LEVEL_NAMES)), LEVEL_NAMES)
    ax_bars.tick_params(axis="y", length=0)
    ax_bars.set_xlabel("Probability", labelpad=1)
    ax_fan.set_xlim(at[0], at[-1])
    ax_fan.set_yticks(lines, [f"{edge:+.1f}".replace("-", "−").replace("+", "") for edge in lines])
    ax_fan.set_ylabel("Δ ln(L/W)\nsince hold\nstart", labelpad=2, rotation=0, ha="right", va="center", linespacing=1.1)
    ax_fan.yaxis.set_label_coords(-0.36 / (right - curves), 0.5)
    ax_fan.set_xlabel("Time (s)", labelpad=1)
    for begin in at[:-1]:
        ax_fan.axvline(begin, color=STEP_LINE, lw=0.4, zorder=0)
    cursor = ax_fan.axvline(at[0], color=INK, lw=0.8, zorder=6)
    # 一行图例：左边是五档的条，右边是曲线（靠 right 右对齐），和字母 e 一样高
    line = HOLD_ROW_IN - 0.13
    over.text(0.08, line - 0.055, "e", fontsize=8, fontweight="bold", ha="left", va="bottom")
    key = dict(bbox_transform=over.transData, frameon=False, borderpad=0.0, borderaxespad=0.0, handletextpad=0.4, columnspacing=1.1, fontsize=TEXT_PT)
    over.add_artist(over.legend(handles=[Patch(facecolor=PREDICTION, alpha=IN_RANGE, edgecolor="none", label="In 90% level range"),
                                         Patch(facecolor=PREDICTION, alpha=OUTSIDE_RANGE, edgecolor="none", label="Outside"),
                                         Patch(facecolor="none", edgecolor=MAIN, lw=1.3, label="True level")],
                                loc="center left", bbox_to_anchor=(0.25, line), ncol=3, handlelength=1.2, **key))
    over.add_artist(over.legend(handles=[Patch(facecolor=PREDICTION, alpha=FAN[0][2], edgecolor="none", label="Sampled rollouts, 5–95%"),
                                         Patch(facecolor=PREDICTION, alpha=FAN[1][2], edgecolor="none", label="25–75%"),
                                         Line2D([], [], color=PREDICTION, lw=0.6, marker="o", ms=3, mec="none", label="Model, one rollout"),
                                         Line2D([], [], color=MAIN, lw=0.9, marker="o", ms=3, mec="none", label="Camera")],
                                loc="center right", bbox_to_anchor=(right, line), ncol=4, handlelength=1.2, **key))

    def show(moment, finished):
        reach = at[-1] + 0.05 * (at[-1] - at[0]) if finished else moment   # 放完了：最后一个点整个露出来
        camera.set_clip_box(TransformedBbox(Bbox([[at[0] - 1.0, -0.05], [reach, 1.05]]), ax_fan.get_xaxis_transform()))
        cursor.set_xdata([moment, moment])
        truth.set_visible(finished and level >= 0)

    return show


def page(run, stem, discs, data, pred, track, path, hold=None):
    """画这条运行的动画并存成 path；返回记进 TEST_CASES.json 的数。hold：按档次挑的一个保持段（level_holds 的一项）：只放这一段的几步，
    下面多一行 e（level_row）；不给就放整条运行。"""
    steps, per, knobs, times = run.steps, run.frames_per_step, run.knobs, run.times_s
    first, last = (hold["steps"][0], hold["steps"][-1]) if hold else (0, steps - 1)   # 放第几步到第几步
    levels = hold is not None and "probabilities" in hold                             # 有整段的档次预测：下面多一行 e
    two_tone = hold is not None and hold.get("halves", False)                         # 跟着的团的两半涂成两种颜色（fork_steps）
    lift = HOLD_ROW_IN if levels else 0.0                                               # 下面多出来的一行有多高：上面的都往上挪这么多
    height = HEIGHT_IN + lift
    beats = per * BETWEEN                                     # 一步放几拍
    left, right, bottom, top = run.extent_um()
    wall = stem["half_width"]
    table = device_units(run.objects, run.view_centre_y_m, run.camera)
    centres, halves, usual = windows(data, track, run.view_centre_y_m * 1e6)
    actions = [action_of(knobs["step_class"][n], knobs["trap_kind"][n]) for n in range(steps)]

    # 每一步的声压底色（千帕）：算在每个小格的中心，通道外面不画
    along = left + (np.arange(FIELD_GRID[0]) + 0.5) * (right - left) / FIELD_GRID[0]
    across = top + (np.arange(FIELD_GRID[1]) + 0.5) * (bottom - top) / FIELD_GRID[1]
    inside = (np.abs(across)[:, None] <= wall) & ((along >= stem["along_low"]) & (along <= stem["along_high"]))[None]
    height_m = float(np.nanmedian(run.positions_m[0, :, 2]))
    fields = [np.where(inside, pressure_map(discs, np.flatnonzero(knobs["amplitude_Pa_eq"][n] > 0), float(knobs["tone_Hz"][n]), knobs["amplitude_Pa_eq"][n],
                                             knobs["timing_rad"][n], along, across, height_m) / 1e3 if (knobs["amplitude_Pa_eq"][n] > 0).any() else 0.0, np.nan)
              for n in range(steps)]                               # 16 片全关的一步（大团靶子压实之前静置的那一步）声压是 0

    # 粒子：每张存下来的画面的位置（米；离了场的是空值），每一步的颜色
    positions = run.positions_m.astype(float)
    here = np.isfinite(positions[:, :, 0])
    radii_um = run.radii_m * 1e6
    paint, outline_then = [], []
    if two_tone:                                              # 放的第一步开始时：跟着的团里每个粒子在团心的前面还是后面
        opening = positions[first * per]
        ahead = opening[:, 1] >= np.nanmean(opening[run.owners_at(first * per) == data["before_id"][track[first], 0], 1])
    for step, row in enumerate(track):
        owner = run.owners_at(step * per)
        main, near = (data["before_id"][row, 0], data["before_id"][row, 1:][data["before_mask"][row, 1:]]) if row >= 0 else (-1, [])
        if two_tone:
            paint.append(np.where(owner == main, np.where(ahead, HALF_AHEAD, HALF_BEHIND), GREY))
            outline_then.append(next(((a, b) for ident, a, b in run.outlines(step * per) if ident == main), ([], [])))
            continue
        paint.append(np.where(owner == main, MAIN, np.where(np.isin(owner, near), NEIGHBOUR, GREY)))
        outline_then.append(next(((a, b) for ident, a, b in run.outlines(step * per) if ident == main), ([], [])))

    # 模型每一步的答案（算答案的格子）：跟着的团的，和这一步交给模型的别的团各自的
    said = answer_reader(pred)
    followed = followed_numbers(data, said, track)
    answers, largest = followed["answers"], followed["model"]
    others = [[said(row) for row in np.flatnonzero((data["seed"] == run.ident) & (data["step"] == step)) if row != track[step]] for step in range(steps)]
    said_area, said_ratio = largest[:, 2], largest[:, 3] / largest[:, 4]
    seen = np.isfinite(followed["truth"][:, 0])               # 这一步结束时相机还看得到由它变来的团
    error_model = np.linalg.norm(largest[:, :2] - followed["truth"][:, :2], axis=1)
    error_still = np.linalg.norm(followed["start"][:, :2] - followed["truth"][:, :2], axis=1)
    danger = "failure" in pred                                # 带“这一步会不会失败”出口的模型：d 里多一条曲线
    if danger:                                                # 每一步：模型说这一步失败的把握、标准答案（画面里没有团的步是空值）
        where = {int(row): k for k, row in enumerate(pred["rows"])}
        said_failure = np.array([pred["failure"][where[int(row)]] if row >= 0 else np.nan for row in track])
        truly_failed = np.array([pred["failure_true"][where[int(row)]] if row >= 0 else np.nan for row in track])

    # 相机看到的：每一步里每张画面，由跟着的团变来的团里面积最大的那个的面积和长宽比（步 ×（per + 1）张）
    area, ratio = np.full((steps, per + 1), np.nan), np.full((steps, per + 1), np.nan)
    for step, row in enumerate(track):
        if row < 0:
            continue
        owner, ids = run.owners_at(step * per), data["before_id"][row]
        for offset in range(per + 1):
            blob = colours_of(run, step * per + offset, owner, ids[0], ids[1:][data["before_mask"][row, 1:]])[1]
            if blob is not None:
                area[step, offset], ratio[step, offset] = table["area_um2"][blob], table["length_um"][blob] / table["width_um"][blob]
    # 曲线一步一段，段和段之间隔一个空值（换了跟着的团的地方线就断开）
    gapped = lambda values: np.column_stack([values, np.full(steps, np.nan)]).ravel()
    line_times = gapped(np.array([times[step * per:(step + 1) * per + 1] for step in range(steps)]))

    fig = plt.figure(figsize=(WIDTH_IN, height), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / height, w / WIDTH_IN, h / height])
    wide = 4.35
    tall = wide * (bottom - top) / (right - left)
    high = height - 0.20                                      # a、b 的上边；字母在它上面
    zoom_left = WIDTH_IN - 0.08 - tall
    ax_view, ax_zoom = place(0.08, high - tall, wide, tall), place(zoom_left, high - tall, tall, tall)
    ax_bar = place(0.22, 2.02 + lift, 1.05, 0.065)
    ax_dial = place(0.16, 0.52 + lift, 1.12, 1.12 * 2.8 / 2.6)
    curves, type_level, key_level = 2.45, 2.30 + lift, 2.11 + lift   # 四条曲线的左边（它左边写纵轴的名字）；曲线上面两行图例的高度：动作的类别（和字母 c、d 一样高）、曲线
    legend_right = WIDTH_IN - 0.14                            # d 的两行图例都靠这条线右对齐（也是四条曲线的右边）
    count = 5 if danger else 4
    pitch = 1.72 / count                                      # 几条曲线一共占 1.72 英寸高，每条之间留 0.09 英寸
    series = [place(curves, 0.36 + lift + k * pitch, legend_right - curves, pitch - 0.09) for k in reversed(range(count))]  # 从上到下：音调、（失败的把握、）位置差、面积、长宽比
    over = fig.add_axes([0, 0, 1, 1])                         # 盖在最上面的一层：字母、b 的比例尺、c 下面的字、d 的图例
    over.set_xlim(0, WIDTH_IN)
    over.set_ylim(0, height)
    over.axis("off")
    hold_row = level_row(place, over, hold, times, per, curves, legend_right) if levels else None
    for name, x, y in (("a", 0.08, high + 0.04), ("b", zoom_left, high + 0.04), ("c", 0.08, type_level - 0.055), ("d", 1.50, type_level - 0.055)):
        over.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="bottom")

    # a、b 里一直在的东西：底色、侧壁、粒子、这一拍的轮廓、跟着的团这一步开始时的轮廓
    drawn = {}
    for ax, weight in ((ax_view, 1.0), (ax_zoom, 1.8)):
        image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", extent=(left, right, bottom, top), zorder=0)
        for side in (-wall, wall):
            ax.plot([max(left, stem["along_low"]), min(right, stem["along_high"])], [side, side], color=WALL, lw=1.0, zorder=2)
        dots = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                 facecolors=GREY, edgecolors="white", linewidths=0.15 * weight, zorder=4)
        ax.add_collection(dots)
        now = ax.add_collection(LineCollection([], colors=INK, linewidths=0.5 * weight, zorder=5))
        then, = ax.plot([], [], color=GREY, lw=0.5 * weight, ls=(0, (3, 2)), zorder=5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        drawn[ax] = dict(image=image, dots=dots, now=now, then=then, weight=weight, said=[])
    ax_view.set_xlim(left, right)
    ax_view.set_ylim(bottom, top)
    channel = Rectangle((left, -wall), right - left, 2 * wall, transform=ax_view.transData)   # a 里通道里面的那一块：方框和模型答的椭圆只画这里面的部分
    box = ax_view.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=FRAME, zorder=8))
    box.set_clip_path(channel)

    # a 的图例、比例尺、时刻：都在侧壁外面的两条空白里（上面一条、下面一条）
    upper, lower = (top - wall) / 2, (bottom + wall) / 2
    row = dict(bbox_transform=ax_view.transData, frameon=False, borderpad=0.0, borderaxespad=0.0, handletextpad=0.4, columnspacing=1.1, fontsize=TEXT_PT)
    dot = lambda colour, label: Line2D([], [], ls="none", marker="o", ms=3.6, mfc=colour, mec="none", label=label)
    groups = ([dot(HALF_AHEAD, "Cluster front half"), dot(HALF_BEHIND, "rear half")] if two_tone else
              [dot(MAIN, "Main cluster"), dot(NEIGHBOUR, "Neighbours")])
    ax_view.add_artist(ax_view.legend(handles=groups + [dot(GREY, "Others"), Line2D([], [], color=WALL, lw=1.0, label="Channel wall")], loc="center left",
                                      bbox_to_anchor=(left + 30, upper), ncol=4, handlelength=0.8, **row))
    ax_view.legend(handles=[Line2D([], [], color=INK, lw=0.6, label="Outline now"), Line2D([], [], color=GREY, lw=0.6, ls=(0, (3, 2)), label="Outline at step start"),
                            Patch(facecolor=(*to_rgb(PREDICTION), PREDICTION_FILL), edgecolor=PREDICTION, lw=1.3, label="Predicted for step end"),
                            Line2D([], [], ls="none", marker="s", ms=4.5, mfc="none", mec=INK, mew=FRAME, label="Shown in b")],
                   loc="center left", bbox_to_anchor=(left + 30, lower), ncol=4, handlelength=1.5, **row)
    stamp = ax_view.text(right - 30, upper, "", ha="right", va="center", fontsize=TEXT_PT, color=INK)
    ax_view.plot([right - 740, right - 740 + VIEW_BAR_UM], [upper, upper], color=INK, lw=1.4, solid_capstyle="butt")
    ax_view.text(right - 740 + VIEW_BAR_UM + 20, upper, f"{VIEW_BAR_UM} µm", va="center", fontsize=TEXT_PT, color=INK)
    # b 的比例尺：框里的右上角，垫一块半透明的白底；横线和字在白底里居中，横线的长短跟着方框的大小变（最长是 b 的边长的四分之一）
    bar_box = (tall / 4 + 0.12, 0.27)                         # 白底的宽、高（英寸）
    bar_centre = WIDTH_IN - 0.08 - 0.05 - bar_box[0] / 2
    over.add_patch(Rectangle((bar_centre - bar_box[0] / 2, high - 0.05 - bar_box[1]), *bar_box, facecolor="white", edgecolor="none", alpha=0.65))
    zoom_bar, = over.plot([], [], color=INK, lw=1.4, solid_capstyle="butt")
    zoom_text = over.text(bar_centre, high - 0.13, "", ha="center", va="center", fontsize=TEXT_PT, color=INK)

    # c：色标，表盘下面的两行字
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=ax_bar, orientation="horizontal",
                 ticks=[0, 10, 20, 30]).set_label("Pressure amplitude (kPa)", labelpad=2)
    ax_bar.tick_params(length=2)
    step_text = over.text(0.72, 0.42 + lift, "", ha="center", va="center", fontsize=TEXT_PT, color=INK)
    action_text = over.text(0.72, 0.28 + lift, "", ha="center", va="center", fontsize=TEXT_PT, color=INK)

    # d：四条曲线（带“失败”出口的模型多一条，排在音调下面）
    ax_tone, *ax_failure, ax_error, ax_area, ax_ratio = series
    ends = times[per::per]                                    # 每一步结束的时刻：模型答的值点在这里
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, times[::per], color=KNOB, lw=0.9, baseline=None)
    for step, action in enumerate(actions):
        ax_tone.add_patch(Rectangle((times[step * per], 3.0), times[(step + 1) * per] - times[step * per], 0.4, facecolor=ACTION_COLOURS[action],
                                    edgecolor="white", lw=0.3))
    ax_tone.set_ylim(0, 3.4)
    ax_tone.set_yticks([0, 2] if danger else [0, 1, 2])       # 五条曲线时每条矮一些，刻度的数少标一个
    marks = dict(ms=2.6, mec="none", zorder=3, clip_on=False)   # 最后一步的点正好在右边框上，不裁
    still_line, = ax_error.plot([], [], "-o", color=GREY, lw=0.5, **marks)
    model_line, = ax_error.plot([], [], "-o", color=PREDICTION, lw=0.5, **marks)
    both = np.concatenate([error_model, error_still])
    ax_error.set_yscale("log")
    ax_error.set_ylim(np.nanmin(both[both > 0]) / 1.6, np.nanmax(both) * 1.6)
    low, top_value = ax_error.get_ylim()
    # 范围里有整十倍就只标整十倍；一个也没有（数都在两个整十倍之间）就标 2、5 这类位置。
    # 上下各留 1.6 倍，范围至少跨 2.56 倍，而 1、2、5 序列相邻两个最多差 2.5 倍，所以总能标上至少一个
    decades = [value for value in (0.1, 1, 10, 100, 1000) if low <= value <= top_value]
    ticks = decades or [value for value in (0.2, 0.5, 2, 5, 20, 50, 200, 500) if low <= value <= top_value]
    ax_error.set_yticks(ticks, [f"{value:g}" for value in ticks])
    ax_error.minorticks_off()
    camera_lines = [ax.plot(line_times, gapped(values), color=MAIN, lw=0.9)[0] for ax, values in ((ax_area, area), (ax_ratio, ratio))]  # 整条先画好，放到哪里露到哪里
    model_points = [ax.plot([], [], "o", color=PREDICTION, **marks)[0] for ax in (ax_area, ax_ratio)]
    model_values = [said_area, said_ratio]
    if danger:                                                # 蓝线 = 标准答案（失败 = 1，没失败 = 0），橙点 = 模型的把握
        camera_lines.append(ax_failure[0].plot(line_times, gapped(np.repeat(truly_failed[:, None], per + 1, axis=1)), color=MAIN, lw=0.9)[0])
        model_points.append(ax_failure[0].plot([], [], "o", color=PREDICTION, **marks)[0])
        model_values.append(said_failure)
        ax_failure[0].set_ylim(-0.12, 1.12)
        ax_failure[0].set_yticks([0, 1])
    for ax, values, answer in ((ax_area, area, said_area), (ax_ratio, ratio, said_ratio)):
        low, top_value = np.nanmin(np.append(values, answer)), np.nanmax(np.append(values, answer))
        ax.set_ylim(low - 0.12 * (top_value - low), top_value + 0.12 * (top_value - low))
    cursors = []
    for ax, label in zip(series, ("Frequency\n(MHz)", *(["Failure\n(1 = yes)"] if danger else []), "Centre error\n(µm)", "Area\n(µm²)", "Length /\nwidth")):
        for begin in times[::per]:
            ax.axvline(begin, color=STEP_LINE, lw=0.4, zorder=0)
        ax.set_xlim(times[first * per], times[(last + 1) * per])
        ax.set_ylabel(label, labelpad=2, rotation=0, ha="right", va="center", linespacing=1.1)
        ax.yaxis.set_label_coords(-0.36 / (legend_right - curves), 0.5)
        ax.tick_params(labelbottom=ax is ax_ratio)
        cursors.append(ax.axvline(0, color=INK, lw=0.8))
    ax_ratio.set_xlabel("Time (s)", labelpad=1)
    key = dict(bbox_transform=over.transData, frameon=False, borderpad=0.0, borderaxespad=0.0, handletextpad=0.4, columnspacing=1.1, fontsize=TEXT_PT)
    # 两行图例都靠 legend_right 右对齐；"Step type" 这两个词当成第一格（它前面的色块不画）
    over.add_artist(over.legend(handles=[Patch(facecolor="none", edgecolor="none", label="Step type")]
                                + [Patch(facecolor=ACTION_COLOURS[a], edgecolor="none", label=ACTION_WORDS[a]) for a in ACTIONS if a in actions[first:last + 1]],
                                loc="center right", bbox_to_anchor=(legend_right, type_level), ncol=len(ACTIONS) + 1, handlelength=0.9, **key))
    over.legend(handles=[Line2D([], [], color=MAIN, lw=0.9, label="Camera"), Line2D([], [], ls="none", marker="o", ms=3, mfc=PREDICTION, mec="none", label="Model"),
                         Line2D([], [], ls="none", marker="o", ms=3, mfc=GREY, mec="none", label="No change")],
                loc="center right", bbox_to_anchor=(legend_right, key_level), ncol=3, handlelength=1.2, **key)

    def box_of(step, part):
        """b 的方框在第 step 步放到 part（0–1）时的（中心, 半边长）：一步的中间不动，一步的最后 GLIDE、下一步的最初 GLIDE 里匀着滑过去。"""
        if part > 1 - GLIDE and step < last:
            earlier, x = step, (part - (1 - GLIDE)) / (2 * GLIDE)
        elif part < GLIDE and step > first:
            earlier, x = step - 1, 0.5 + part / (2 * GLIDE)
        else:
            return centres[step], halves[step]
        share = x * x * (3 - 2 * x)
        return (1 - share) * centres[earlier] + share * centres[earlier + 1], (1 - share) * halves[earlier] + share * halves[earlier + 1]

    def show(beat):
        """画第 beat 拍（从第 0 步开头数，一步 beats 拍；最后一拍是放的最后一步结束时存下来的画面）。"""
        step = min(beat // beats, last)
        within = beat - step * beats
        frame, part = divmod(beat, BETWEEN)                     # 这一拍在第 frame 张存下来的画面之后 part / BETWEEN 处，位置和时刻按直线补
        share = part / BETWEEN
        where_m = positions[frame] if part == 0 else (1 - share) * positions[frame] + share * positions[frame + 1]
        moment = times[frame] if part == 0 else (1 - share) * times[frame] + share * times[frame + 1]
        spots = np.where(np.isfinite(where_m[:, :1]), where_m[:, [1, 0]] * 1e6, right + 1e4)   # 离了场的挪到画面外面，不画
        outlines = [np.column_stack(outline) for outline in run.outlines_at(where_m)]
        fresh = 1.0 if step == first else min(1.0, (within + 1) / FADE)   # 这一步的答案淡入到几成了（放的第一步一开始就全显出来）
        for ax, parts in drawn.items():
            parts["dots"].set_offsets(spots)
            parts["now"].set_segments(outlines)
            if within == 0:                                     # 一步的开头：换底色、颜色、虚线轮廓、模型的答案
                for old, _ in parts["said"]:
                    old.remove()
                parts["said"] = [part for answer in others[step] for numbers in answer for part in predicted(ax, numbers, 0.6 * parts["weight"], 0.5 * parts["weight"])]
                parts["said"] += [part for numbers in answers[step] for part in predicted(ax, numbers, 1.3 * parts["weight"], 0.7 * parts["weight"])]
                if ax is ax_view:
                    for patch, _ in parts["said"]:
                        patch.set_clip_path(channel)
                parts["image"].set_data(fields[step])
                parts["dots"].set_facecolors(paint[step])
                parts["then"].set_data(*outline_then[step])
            for patch, full in parts["said"]:
                patch.set_alpha(full * fresh)
        stamp.set_text(f"t = {moment:.3f} s")
        for line in camera_lines:
            line.set_clip_box(TransformedBbox(Bbox([[times[0], 0], [moment, 1]]), line.axes.get_xaxis_transform()))
        for line, values in ((still_line, error_still), (model_line, error_model)):
            line.set_data(ends[:beat // beats], values[:beat // beats])
        for cursor in cursors:
            cursor.set_xdata([moment, moment])
        if hold_row is not None:
            hold_row(moment, beat >= (last + 1) * beats)
        centre, half = box_of(step, within / beats)
        box.set_bounds(centre[0] - half, centre[1] - half, 2 * half, 2 * half)
        ax_zoom.set_xlim(centre[0] - half, centre[0] + half)
        ax_zoom.set_ylim(centre[1] + half, centre[1] - half)
        length = next(bar for bar in ZOOM_BARS_UM if bar <= half / 2)
        bar_half = length * tall / (4 * half)                  # 横线的半长（英寸）
        zoom_bar.set_data([bar_centre - bar_half, bar_centre + bar_half], [high - 0.24] * 2)
        zoom_text.set_text(f"{length} µm")
        if within > 0:
            return                                              # 下面的只在一步开头换
        ax_dial.clear()
        style.dial_ring(ax_dial, discs, knobs["on"][step], knobs["strength"][step], knobs["timing_rad"][step], knobs["tone_Hz"][step], knobs["stem_peak_Pa"][step])
        for hand in ax_dial.lines:
            if hand.get_color() == DIAL_HAND:
                hand.set_color(KNOB)
        quiet = actions[step] == "random" and knobs["loudness"][step] < 1
        step_text.set_text(f"Step {step + 1} of {steps}")
        action_text.set_text(STEP_WORDS[actions[step]] + (f", loudness {knobs['loudness'][step]:.2f}" if quiet else ""))
        for points, values in zip(model_points, model_values):
            points.set_data(ends[:step + 1], values[:step + 1])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for beat in range(first * beats, (last + 1) * beats + 1):
            show(beat)
            writer.grab_frame()
        for _ in range(END_HOLD):
            writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)

    both = np.isfinite(error_model) & np.isfinite(error_still)
    # 模型答的椭圆伸到侧壁外面多远（负的 = 还差多少才到侧壁），每一步取最远的一个；没有答案的步是空值
    reach = np.array([max((beyond_wall(numbers, wall) for answer in [answers[step]] + others[step] for numbers in answer), default=np.nan) for step in range(steps)])
    listed = lambda values: [None if np.isnan(v) else float(v) for v in values]
    return dict(
        particles=len(radii_um), steps=steps, steps_by_type={ACTION_WORDS[a]: actions.count(a) for a in ACTIONS if a in actions},
        tones_MHz=[float(v) for v in knobs["tone_Hz"][:steps] / 1e6], step_types=[ACTION_WORDS[a] for a in actions],
        zoom=dict(usual_half_width_um=usual, steps_with_a_larger_area=[int(n) + 1 for n in np.flatnonzero(halves > usual)], largest_half_width_um=float(halves.max())),
        followed_cluster=dict(
            steps_with_no_cluster_in_view=[int(n) + 1 for n in np.flatnonzero(track < 0)],
            steps_after_which_it_is_not_found=[int(n) + 1 for n in np.flatnonzero((track >= 0) & ~seen)],
            steps_where_another_cluster_is_picked=[n + 1 for n in range(1, steps) if track[n] >= 0 and track[n - 1] >= 0
                                                   and data["before_id"][track[n], 0] != data["after_id"][track[n - 1], 0]],
            steps_with_no_prediction=[int(n) + 1 for n in np.flatnonzero([row >= 0 and len(answer) == 0 for row, answer in zip(track, answers)])]),
        centre_error_um=dict(model=listed(error_model), no_change=listed(error_still), steps_compared=int(both.sum()),
                             median_model=float(np.median(error_model[both])), median_no_change=float(np.median(error_still[both])),
                             steps_model_closer=int((error_model[both] < error_still[both]).sum())),
        area_um2=dict(camera_at_step_end=listed(area[:, per]), model=listed(said_area)),
        length_over_width=dict(camera_at_step_end=listed(ratio[:, per]), model=listed(said_ratio)),
        **(dict(failure=dict(truth=listed(truly_failed), model_confidence=listed(said_failure))) if danger else {}),
        labels=dict(largest_distance_of_a_particle_from_the_channel_axis_um=float(np.abs(run.positions_m[:, :, 0][here]).max() * 1e6),
                    channel_half_width_um=wall, farthest_reach_of_a_prediction_beyond_a_side_wall_um=float(np.nanmax(reach)),
                    steps_with_a_prediction_cut_at_a_side_wall_in_a=[int(n) + 1 for n in np.flatnonzero(reach > 0)]))


def whole_run(data, pred, seed):
    """这条运行全部测试样本上的位置差（同检验：两种答法都配上了的那些团，中位数，微米）。"""
    mine = np.flatnonzero(data["seed"][pred["rows"]] == seed)
    of = lambda name: pred[f"{name}_apart_um"][np.isin(pred[f"{name}_sample"], mine) & pred[f"{name}_shared"]]
    return dict(test_samples=len(mine), median_position_error_um=dict(model=float(np.median(of("model"))), no_change=float(np.median(of("still")))))


def draw(job):
    """画一条运行的动画（main 里一个进程画一条）。job = (SITE_JSON, DATA_DIR, MODEL_DIR, OUT_DIR, 种子, 保持段)；保持段 = level_holds 的
    一项（只放这一段，跟着这一段声阱对着的团）或 None（放整条运行，跟着的团按 sample_movie.follow）。
    返回这条运行记进 TEST_CASES.json 的数：page 给的，加上它全部测试样本上的位置差。"""
    site_json, data_dir, model_dir, out_dir, seed, hold = job
    data, pred = dict(np.load(Path(data_dir) / "dataset_main_clump.npz")), dict(np.load(Path(model_dir) / "PREDICTIONS.npz"))
    stem = walled_stem_um(json.loads(Path(site_json).read_text()), json.loads((HERE / "configs" / "generator.json").read_text()))
    run = Run(Path(data_dir) / "runs" / f"run_{seed:06d}")
    if hold is None:
        track, movie = follow(data, seed, run.steps, again=True), f"test_case_run_{seed:06d}.mp4"
    else:
        track = np.full(run.steps, -1)
        movie = hold.get("movie", f"test_case_run_{seed:06d}_steps_{hold['steps'][0] + 1:02d}-{hold['steps'][-1] + 1:02d}.mp4")
        track[hold["steps"]] = hold["rows"]
    shown = page(run, stem, helmet.load_discs(HERE / run.cfg["helmet"]["file"]), data, pred, track, Path(out_dir) / movie, hold)
    return dict(movie=movie, all_test_samples_of_the_run=whole_run(data, pred, seed), **shown)


def main(site_json, data_dir, model_dir, out_dir, *chosen):
    """chosen：没有 = 按规则挑六条（pick_cases）；只有 reliability 一个词 = 按答得可靠不可靠挑（pick_by_reliability）；
    只有 levels 一个词 = 按整段的档次挑保持段（pick_by_levels）；forks TEST_DIR = 分叉检验的例子（pick_by_forks）；别的 = 这几个种子。"""
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    data, pred = dict(np.load(data_dir / "dataset_main_clump.npz")), dict(np.load(Path(model_dir) / "PREDICTIONS.npz"))
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "TEST_CASES.json"
    by_seed = bool(chosen) and chosen not in (("reliability",), ("levels",)) and chosen[0] not in ("forks", "fork_steps")
    earlier = json.loads(record_path.read_text()) if by_seed and record_path.exists() else {}   # 只重做几条时，别的运行的记录和当初挑的记录留着
    selection, holds = earlier.get("selection"), None
    if by_seed:
        picked = [dict(seed=int(seed), how="given on the command line") for seed in chosen]
    elif chosen == ("levels",):
        holds = level_holds(data, model_dir)
        picked, table = pick_by_levels(holds)
        level_figure(table, picked, holds[0]["edges"], out_dir)
        selection = dict(level_edges=list(holds[0]["edges"]), sampled_percentiles=list(FAN[0][:2]), picked_of_each_kind=EACH, holds=table)
    elif chosen[:1] == ("forks",) and len(chosen) > 2:              # 指定的几个分叉：起点:候选
        holds = fork_holds(data, model_dir, chosen[1])
        wanted = [tuple(int(number) for number in word.split(":")) for word in chosen[2:]]
        picked = [dict(seed=one["run"], hold=one["hold"], origin=one["origin"], state=one["state"], candidate=one["candidate"], kind="given",
                       how="fork given on the command line (start state:candidate)") for want in wanted for one in holds
                  if (one["state"], one["candidate"]) == want]
        selection = dict(level_edges=list(holds[0]["edges"]), sampled_percentiles=list(FAN[0][:2]), given=[list(want) for want in wanted])
    elif chosen[:1] == ("fork_steps",):                             # 指定的几个分叉，只放分叉以后的几步，团的两半涂成两种颜色
        holds = []
        for ident in (int(word) for word in chosen[1:]):
            record = json.loads((data_dir / "runs" / f"run_{ident:06d}" / "RUN.json").read_text())
            steps = list(range(record["fork"]["step"], record["steps_done"]))
            rows = [next(iter(np.flatnonzero((data["seed"] == ident) & (data["step"] == step) & (data["clump"] == 0))), -1) for step in steps]
            holds.append(dict(hold=len(holds), run=ident, steps=steps, rows=np.array(rows), halves=True, origin=record["fork"]["seed"],
                              candidate=record["fork"]["candidate"],
                              movie=f"fork_case_run_{record['fork']['seed']:06d}_steps_{steps[0] + 1:02d}-{steps[-1] + 1:02d}_candidate_{record['fork']['candidate']:02d}.mp4"))
        picked = [dict(seed=one["run"], hold=one["hold"], origin=one["origin"], candidate=one["candidate"], kind="given",
                       how="fork given on the command line; only the steps after the fork are shown") for one in holds]
        selection = dict(given=[one["run"] for one in holds])
    elif chosen[:1] == ("forks",):
        holds = fork_holds(data, model_dir, chosen[1])
        picked, table = pick_by_forks(holds, chosen[1])
        selection = dict(level_edges=list(holds[0]["edges"]), sampled_percentiles=list(FAN[0][:2]), picked_of_each_goal=list(FORK_EACH), picks=table)
    elif chosen:
        picked, table = pick_by_reliability(data, pred)
        selection_figure(table, picked, out_dir)
        selection = dict(direction_moved_um=MOVED_UM, clear_shape_change_ln=RATIO_CLEAR, clear_steps_needed=CLEAR_STEPS, picked_of_each_kind=EACH, runs=table)
    else:
        picked = pick_cases(data, pred)
    with get_context("fork").Pool(min(len(picked), PROCESSES)) as pool:
        shown = pool.map(draw, [(site_json, str(data_dir), str(model_dir), str(out_dir), one["seed"], None if holds is None else holds[one["hold"]])
                                for one in picked])
    runs = {one["seed"]: one for one in earlier.get("runs", [])}
    for one, numbers in zip(picked, shown):
        runs[one["seed"]] = dict(runs.get(one["seed"], one), **numbers)   # 重做的运行：当初是怎么挑的照旧记着
    record = dict(data_dir=str(data_dir), model_dir=str(model_dir), test_runs=len(np.unique(data["seed"][pred["rows"]])), frames_per_second=FRAMES_PER_SECOND,
                  beats=dict(between_two_saved_pictures=BETWEEN, fade_of_the_predictions=FADE, hold_at_the_end=END_HOLD), zoom_glide_share_of_a_step=GLIDE,
                  pressure_colour_top_kPa=PRESSURE_TOP_KPA, zoom_usual_percentile=USUAL_PERCENTILE,
                  **({} if selection is None else dict(selection=selection)), runs=list(runs.values()))
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    print("saved", record_path)


if __name__ == "__main__":
    if sys.argv[1] == "selection":
        selection_row(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
