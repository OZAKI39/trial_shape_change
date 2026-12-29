"""大团上的最小闭环（2026-12-19，“改动清单（第二轮）：把模型和控制搬到 130 微米以上的大团”改动 4；README 第 49 节）。

分叉检验说明模型的排序基本可靠、幅度不可靠。闭环每一步都从相机看到的真实状态出发重新挑声阱，误差不会一步一步攒起来；再把“模型说的”
和“实际看到的”每步比一次，实时修正幅度。真机上也只能这样用模型。

用法（在本工程根目录；PYTHONPATH 里要有本工程、仿真器工程根目录、跟踪程序所在目录）：
    python -m worldmodel.planner.closed_loop tasks    CONFIG_JSON STATES_JSON OUT_DIR       列任务（仿真器的环境或带 PyTorch 的环境都行）
    python -m worldmodel.planner.closed_loop batch    SITE_JSON CONFIG_JSON OUT_DIR WORKERS [ONLY_JSON]   把没做完的任务做完，同时做 WORKERS 条
                                                                                             （ONLY_JSON：一列任务名，给了就只做这几条）
    python -m worldmodel.planner.closed_loop run      SITE_JSON CONFIG_JSON TASK_DIR         做一条任务（batch 调它）
    python -m worldmodel.planner.closed_loop simulate SITE_JSON TASK_DIR [CONFIG_JSON]       仿真器的环境：走一步，出下一步的候选
    python -m worldmodel.planner.closed_loop ahead    SITE_JSON TASK_DIR                     仿真器的环境：算第二个动作的旋钮（多看一个动作时）
    python -m worldmodel.planner.closed_loop knobs    SITE_JSON TASK_DIR                     仿真器的环境：规划器搜索时给它算旋钮（control 启动它）
    python -m worldmodel.planner.closed_loop control  CONFIG_JSON TASK_DIR [SITE_JSON]       带 PyTorch 的环境：看结果，挑下一步
    python -m worldmodel.planner.closed_loop collect  CONFIG_JSON OUT_DIR                    汇总、判据（带 PyTorch 的环境）
    python -m worldmodel.planner.closed_loop as_forks OUT_DIR DATA_DIR FIRST_NUMBER          把做完的任务当成读档分叉挂进一个样本文件夹（见本文件末尾）
    python -m worldmodel.planner.closed_loop retold   CONFIG_JSON OUT_DIR OUT_JSON [FREE_JSON [WALL]]   带 PyTorch 的环境：执行过的动作交给另一版模型重答一遍（见本文件末尾）
CONFIG_JSON = configs/closed_loop.json（每个数的来历写在那里）；STATES_JSON = planner/fork_states.py targets 写的大团靶子的清单；
SITE_JSON 里另要有 python（simulator、torch 两个解释器的路径）：run 轮流用它们启动 simulate 和 control，两个环境之间只用文件交接。

一条任务 = 一个起点（大团靶子留着存档的那个文件夹）× 一个任务 × 一种控制器，写在 OUT_DIR/tasks/<名字>/：
    TASK.json        任务的说明：起点、目标、最多几步、用哪种控制器
    run/             仿真的运行文件夹（同读档分叉的一个分叉：从起点的存档分出来，每走完一步照 finish_run 收尾一次，存档留着）
    SAMPLES.npz      到此刻为止每一步的“主要的团 + 近邻”样本（generate.retake_run 的各列，一行一条）
    OFFER.npz、OFFER.json   下一步的候选：14 种声阱按团此刻的位置和长轴算出来的旋钮（强弱、先后、音调）
    steps/choice_XX.json    控制器为第 XX 步挑的候选（candidate = 候选号；null = 全关）
    HISTORY.json     每一步：挑了什么、模型说的变化、实际看到的变化、那时的幅度系数
    RESULT.json      这条任务怎么结束的（做完才有）
    TIMES.json       run 每启动一次 simulate、ahead、control 用了多少秒（第几步、哪一个、秒数）
一步怎么走：simulate 把上一个选择写进存档里的动作表（designed.clean_hold，一步一段，对准那一刻画面里最大的团；全关 = 16 片全关的
    一步），仿真器从存档接着走一步，照分叉结尾的做法跟踪、取样本；再按团此刻的位置和长轴（样本里主要的团一步以后的朝向）出下一步
    14 个候选的旋钮（候选号的含义同分叉检验，planner/fork_states.py 的 candidates）。control 读样本：
    1. 上一步出没出事（model/data.py 的 step_flags，新定义：分裂、丢泡、散开；配置里有 split_max 时分裂带容差、并按累计算，见本文件
       末尾“小的掉块不算出事”）、团出没出画面：出了就结束，不成功；
       上一步没算完仿真的运行就结束了（团被甩到有壁那一段的尽头、粒子离了场）也结束，不成功（ended = simulation ended: …）；
    2. 更新幅度系数（见下）；主要的团进了目标范围就结束，成功；步数用完也结束，不成功；
    3. 挑下一步：手工规则，或者让模型（几个种子平均）对每个候选推一步，取代价最小的。
代价 = (位置差 ÷ cost.position_um)² + (长宽比之差 ÷ cost.ratio_ln)²；只管形状的任务没有位置那一项。“全关”不问模型，按不变算。有一个
    种子认为团会没了（答不出团）的候选不参加。
幅度系数（只有 model_gain 这种控制器用）：三个数，每条任务开始时都是 gain.start：线形声阱的形状变化一个、点形声阱的形状变化一个、位移
    一个。每走完一步，模型说的变化够大时（形状不小于 gain.shape_min_ln，位移不小于 gain.move_min_um）把对应的系数更新为
    (1 − gain.mix) × 原来的 + gain.mix ×（看到的 ÷ 模型说的），限制在 gain.min 到 gain.max 之间；位移的“看到的 ÷ 模型说的”取看到的位移
    在模型说的方向上的分量 ÷ 模型说的长度。打分时模型说的变化先乘上系数。
两个任务（数在配置的 tasks）：shape = 变到指定的形状（圆的起点 ln(长 ÷ 宽) 加 round_change_ln，长的起点加 long_change_ln；进到
    ± tolerance_ln 算成功，位置不要求）；move = 沿竖通道搬 along_um，到了以后长宽比和起点相差不超过 shape_tolerance_ln（位置进到
    ± tolerance_um 并且形状合格算成功）。
    tasks 里另有几项可以不写，只管 tasks 怎么写任务的目标，不写时列出来的任务和以前逐字相同（2026-12-23，“第十一轮：冻结配置的
    确认考试”，README 第 60 节）：move.across_um = 搬运任务的目标位置横跨通道比起点偏多少（不写 = 0）；move.round_change_ln、
    move.long_change_ln = 搬运任务的目标形状比起点的 ln(长 ÷ 宽) 多多少（圆的起点、长的起点；不写 = 0，目标形状就是起点的形状）；
    kinds = 只列这几种任务（不写 = 两种都列）；seeds = 只列这几个起点的任务（不写 = 这几档的全部起点）。
手工规则（配置的 hand）：形状离目标还差 strong_gap_ln 以上用三对的那一种（变长 longer[0]，变圆 rounder[0]），不到用弱的（longer[1]、
    rounder[1]）；过头了就是反方向的弱的。搬运：没到位时用对准点偏向目标的那一个搬运候选，到位以后照形状的规则把形状修回来。
汇总（collect；CLOSED_LOOP.json）：每条任务的结果；每种控制器成功几条、用了几步、结束时的位置差和形状差、出事和出画面的条数、结束时的
    幅度系数。判据（范围 = 按起点成对有放回地重抽 bootstraps 次的中间 95 %，随机数种子 0）：
    able     带幅度系数的模型成功的条数不少于手工规则：成功率之差（model_gain − hand）的范围不整个在 0 以下
    gain     幅度系数有用：结束时离目标的代价，带系数 − 不带系数，范围不整个在 0 以上（结束时团已经没了的任务，代价按全部任务里
             最大的那个算）

大团上换候选（2026-12-20，“改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 3；README 第 50 节；配置另写一份
configs/closed_loop_no_swirl.json，原来的那一份不动，上一轮的结果照原来的配置还能重算）。配置里多这几项时才起作用：
    candidates.allowed   控制器只在这几个候选号里挑（大团上点形的 6 种会甩团，不放进来）；不写 = 全部候选
    transport            用线形声阱搬运的动作，四个方向各一个候选（numbers：候选号，依次是横跨的正方向、沿竖通道的正方向、横跨的反方向、
                         沿竖通道的反方向，接在已有的编号后面）：把线形声阱的零线放在团心朝那个方向 ahead_um 远的地方，零线垂直于搬运
                         方向（沿通道搬用横跨通道的零线，横着搬用顺着通道的零线；用哪一对喇叭看 planner/pairs.py 的 channel_pairs，
                         最接近的两对按这条任务里已经做过几次搬运的动作轮流用）。pairs：三对合成还是只开一对。then_cross_trough 为真时
                         一个动作是两步：先这一步，再开垂直的那条线形声阱（零线过团心），控制器挑了它就连着走两步再重新挑；模型只对
                         头一步打分。move_by_measurement_um：给了数，这种动作的位移不问模型，按这个数（分叉里量到的每步净位移）朝搬运
                         方向算，形状仍然问模型；不给 = 位移也问模型。
    flung_um             任何一步里相机看到的团心挪动超过它，这条任务结束，不成功（ended = flung）
    criteria             这一轮的两条判据（collect）：move_successes_min = 三种控制器里最好的一种，搬运任务成功不少于几条；
                         thrown_max = 全部搬运任务里因为出事、被甩、或者团被甩到有壁那一段的尽头仿真结束而结束的不超过几条
OFFER.json 另有 numbers（各个候选的候选号）和 follow（各个候选头一步以后还要接着走的几步，没有就是空的）；选择里也带着 follow。
HISTORY.json 的每一项另有 steps（这个动作一共几步）；任务的步数上限按走过的步数算。

一条界线（2026-12-20，“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”改动 2、3 和 12-20 夜的修订；README 第 52 节；
配置另写 configs/closed_loop_expected.json 和带参数表的 configs/closed_loop_expected_params.json，原有的几份不动，照旧能重算）。配置里有
hazard_max 时，model 这种控制器照下面的办法挑，不再有人工的候选清单和兜底规则：
    失败的把握 p 超过 hazard_max 的候选不参加；其余候选里取 D 最小的。“全关”不问模型：p = 0，D = 此刻的距离²；没有候选的 D 比它小，
    或者全部候选都被挡掉，这一步就全关。
    D   没失败时离目标多远：三份模型各自答出“动作做完以后的状态”，各算一个离目标的距离²（cost_of），再取平均。三份平均答案的距离²
        加上三份答案散开的程度（spread_of），正好等于这个平均，所以三份说法不一的动作自动吃亏，不用另设罚项。
    p   这个动作失败的把握：每一步取三份模型 failure 出口的把握的平均；几步的动作 p = 1 −（1 − p₁）×（1 − p₂）…；
        哪一份答不出团，那一份在这一步（和它以后的各步）的把握按 1 算，它不参加 D 的平均。
    几步的动作（follow）连着推几步（rolled）：模型从自己头一步的答案出发接着推（check.own_main_start，和训练时连着推两步的做法相同），
    D 按最后一步以后的状态算。simulate 出候选时把 follow 各步的旋钮也写进 OFFER.npz（follow_strength、follow_timing_rad、follow_tone_Hz、
    follow_duration_s：候选 × 接着走的最多几步 × …），按团此刻的中心算：搬运的第二步零线顺着搬运方向，团沿这个方向挪了不影响它。
    HISTORY.json 的每一项另记每个候选的 failure（p）、failure_by_step、distance（D）、blocked（被 hazard_max 挡掉没有）、
    distance_of_staying（“全关”的 D），和三份模型各自的回答（models：每份每个候选动作做完以后的 ln(长 ÷ 宽)、位置，每一步的把握，
    答不答得出团）。
    清单原来写的是期望代价 =（1 − p）× D + p × 失败的代价（50），取最小的。12-20 夜改成一条界线，原因：那样安全的动作只要有 1 % 的
    失败把握，控制器就会停在离目标约 28 微米处（那里的距离² 是 0.49，抵不过 0.01 × 50 = 0.5），进不了 20 微米的容差。
    配置里同时写了 candidates.allowed 时（2026-12-21 起，“改动清单（第五轮）”改动 4 里“没过闸”的那一路；README 第 53 节）：不在这几个候选号里的
    候选不参加（模型照样把它们答一遍、记下来，HISTORY.json 的 not_allowed 标出是哪几个），其余照上面的办法挑。模型对大团上点形声阱的
    把握不可靠时用它把点形声阱挡在外面。
    任务剩下的步数装不下的动作也不参加挑选（2026-12-22 起；README 第 55 节）：搬运一个动作两步，任务只剩一步时不挑它（模型照样把它
    答一遍、记下来）。以前这种时候挑了搬运，simulate 把它的第二步写进存档的动作表时就越出了表。
配置里另可以有：
    parameters           带参数的两族动作里新加的候选（改动 3；planner/fork_states.py 的 parameter_offers）：press（压）每一行四个候选号 =
                         零线相对长轴的四个方向，开一对或三对，强弱 level；move（搬）每一行四个候选号 = 四个方向，提前量 ahead_um，
                         两步各自的强弱 levels。强弱经 designed.clean_hold 的 level 进旋钮。
    candidates.swirl_max 出候选以后核一次漩涡数：control 第一次读到一份候选时，用声场公式层（model/field.py 的 swirl）算每个候选每一步在团心
                         处（相机看到的团心）的漩涡数，记进 OFFER.json 的 swirl；candidates.line 里的候选（压、搬两族）有哪一步的绝对值超过
                         swirl_max 就报错（配置里另写了 candidates.swirl_blocks 时只挡掉这些候选，见本文件末尾“漩涡检查只挡候选”）。
    criteria             model_ended_badly_max、model_move_successes_min（collect 的判据 2-1、2-2）：model 的任务里因为出事、被甩或仿真提前
                         结束而结束的不多于几条；model 的搬运任务成功不少于几条。
两份闭环成对比较（versus；判据 3-1、3-2）：
    python -m worldmodel.planner.closed_loop versus CONFIG_JSON WITH_DIR WITHOUT_DIR OUT_JSON
    CONFIG_JSON = 带参数表的那一份配置；WITH_DIR、WITHOUT_DIR = 带参数、不带参数各跑一遍的文件夹（都 collect 过）。model 的每条任务结束时
    离目标的代价，带参数 − 不带参数，按起点成对有放回地重抽 bootstraps 次的中间 95 %（结束时团已经没了的任务，代价按两遍全部任务里
    最大的那个算，同 collect）：范围不整个在 0 以上算“不变坏”；带参数的那一遍里 model 挑的不是全关的动作中，参数表里新加的候选占几成：
    不少于 criteria.new_parameter_share_min 算“用得上”。

小的掉块不算出事，控制器多看一个动作（2026-12-22，“改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”改动 1、3；README 第 54 节）。
配置里多这两项时才起作用，不写 = 和以前逐位相同：
    split_max   分裂的容差。一步里掉出去的面积占比（model/data.py 的 split_share = 1 − 最大的一块 ÷ 各块之和）不超过它的分裂不算出事
                （变成的团没存全的那一步照旧算）。闭环里另按累计算：从任务的第一步起，把所控制的团（每一步开始时画面里最大的团，样本里
                clump = 0 的那一行）每一步的（1 − split_share）连乘，1 − 连乘积超过 split_max，这条任务结束，ended 仍是 event: split；
                掉出去的块后来并回来也不往回算。两种控制器都用这一条。HISTORY.json 的每一项另记这个动作的 split_share（它的几步合起来）
                和到它为止的累计值 split_cumulative；RESULT.json 另记 split_cumulative 和 split_exceeded_by（single step 单步就超了 /
                cumulative 单步都没超、累计超了 / null 没超）。
    plan.depth  model 这种控制器往前看几个动作（1 = 只看一个，和不写一样；2 = 看两个）。看两个时照“一条界线”先算每个候选 a 的 p 和 D，
                p 超过 hazard_max 的 a 不参加；对留下的每个 a，把每个候选 b 接在后面当第二个动作，模型从自己对 a 的回答出发接着推
                （rolled，和搬运第二步的连推相同）。一串的 p = 1 −（1 − 各步的把握）连乘，超过 hazard_max 的串丢掉，a 不因此吃亏。
                V(a) = a 自己的 D 和留下的各串的 D 里最小的；取 V 最小的 a，没有 V 比“全关”的 D 小就全关。只执行 a，下一步照相机看到的
                重新挑。D 的算法不变。
                第二个动作的旋钮不能沿用按团此刻的中心算出的那一份：control 先把留下的各个 a 做完以后预测的位移（答得出团的几份模型的
                平均）写进 steps/ahead_XX.json 就退出；run 接着启动 ahead（仿真器的环境），它对每个 a 按“团此刻的中心 + 这个位移”
                把全部候选的旋钮重算一遍（零线和对准点跟着预测的团心走；a 是搬运时“已经做过几次搬运”多算一次，和真走完 a 以后出的
                候选一样），写 steps/ahead_XX.npz；run 再启动 control 挑。候选相对长轴的方向仍按相机此刻看到的长轴定（模型答的朝向
                没有拿来换）。OFFER.json 为此另记团此刻的中心 centre_m（米，声阱对准用的那个：粒子位置按泡数加权）。
                HISTORY.json 的每一项另记 distance_ahead（每个候选的 V；不参加的是 null）、follow_up（每个候选最好的第二个动作的候选号；
                a 自己的 D 最小、或者不参加时是 null）、failure_ahead（V 取的那一串的 p）、ahead（留下的各个 a × 每个 b 的 D 和 p）；
                挑中的动作另记 said_ahead（模型说的“两个动作以后”相对此刻的变化：follow_up、shape_ln、move_um、failure）。
两遍闭环成对比较（deeper；判据 5-1、5-2）：
    python -m worldmodel.planner.closed_loop deeper CONFIG_JSON DEEP_DIR SHALLOW_DIR OUT_JSON
    DEEP_DIR、SHALLOW_DIR = plan.depth 是 2、是 1 各跑一遍的文件夹（都 collect 过）；界线在 CONFIG_JSON 的 criteria。
    5-1  看两个动作的那一遍里，criteria.long_move_tasks 点的几条搬运任务结束时离目标位置不超过 criteria.long_move_position_um；
    5-2  model 的任务：看两个动作比看一个动作，成功的条数不少，出事的条数不多（比条数，不比结束时的代价）。
    另报（不作判据）：两个动作的预测准不准 —— 下一次决策真的挑了 follow_up 的那些决策上，said_ahead 和实际看到的两个动作以后的变化
    差多少（位置、形状各取中位数），和同一遍里一个动作的预测（said 对 seen）并排；每次决策用了多少秒（TIMES.json 里 control 和 ahead
    的秒数按步相加）；每条任务怎么结束、几步、每一步挑了什么、累计掉出去的面积占比。

先全局规划，再局部修正（2026-12-22，“改动清单（第七轮）：先全局规划，再局部修正”；README 第 55 节）。配置里写了 plan.global 才起作用，
不写（或者写 none）= 和以前逐位相同。只有 model 这种控制器用，手工规则不用。
    架子    任务开始时先排一份规划 = 按次序排好的一列路标（路标 = 团应当先到的一个小目标：位置（沿、横）和形状 ln(长 ÷ 宽)，形状可以
            没有）。每次决策先定下“当前路标”，然后照“一条界线”挑：D 改成离当前路标的距离²（cost_of；路标没有形状时只有位置那一项），
            “全关”的 D 也对着当前路标算；别的都不变（p 超过 hazard_max 的不参加、取 D 最小的、没有比“全关”小的就全关、只看一个动作）。
            任务算不算到位、步数上限、出事的规则都不变。HISTORY.json 的每一项另记 waypoint（当前路标：index 它在这份规划里排第几个，
            从 0 数；along_um、across_um、ratio_ln，没有的是 null）、plan（它属于第几份规划，从 0 数）、replanned（这份规划是不是这一次
            决策排的）、replan_reason（排的原因的一列，没排是 null）；RESULT.json 另记 plans（这条任务一共排了几份规划）。
    plan.global = two_stage   第一版规划器。搬运任务两个路标：先到位置（目标的位置，不管形状；位置进到 tasks.move.tolerance_um 算到了）、
            再修形状（任务的目标）。修形状时位置又偏出去了，下一次决策回到第一个路标。变形状任务只有一个路标（任务的目标），和不规划
            一样。规划只在任务开始时排一份，不重新规划。2026-12-22 第八轮起这两个路标不再写死在程序里：它们是默认的路标表，当前路标
            照走表的规则定（见本文件末尾“规划只出状态”），每个决策点的当前路标和原来的写法相同。
    plan.global = search      第二版规划器：用模型做图搜索（searched）。从团此刻的状态出发，把 18 个候选各接一次得到新的状态：模型从
            自己的回答出发接着推，三份各推各的（rolled_on，和搬运第二步的连推相同）；候选的旋钮按那个状态预测的团心（三份的平均）和模型
            答的朝向重算（仿真器那一侧的 knobs；朝向 = 三份模型答的那两个方向数各自平均以后读出的角度，团越圆这两个数越接近 0，所以
            说“几乎是圆的”的那一份分量自然小；起点的候选就是 OFFER.npz，按相机看到的团心和朝向）。p 超过 hazard_max 的动作不展开
            （p 只算这一个动作自己的几步；有一份模型答不出团的也不展开）。三份平均的预测状态放进格子（位置 plan.cell_um 一格，
            ln(长 ÷ 宽) plan.cell_ln 一格，floor(数 ÷ 格子大小)），同一格只留步数最少的（步数相同留先到的）。每次把“已经用的步数 +
            至少还要几步”最小的那一批状态一起拿出来（至少还要几步 = 离目标位置的距离 ÷ plan.step_um，向上取整；变形状任务是 0）：
            里面有到达的（三份平均的预测状态满足任务的到位条件）搜索就结束，它是规划的终点（同一批里有几个到达的，取离目标的距离²
            最小的）；没有就把这一批一起展开，旋钮一批问一次。步数（仿真的步数，搬运一个动作两步）不超过任务剩下的步数。全部状态
            都展开了还没有到达的：取找到的全部状态（连起点）里离目标的距离² 最小的当终点，规划里记 arrived = false。一份规划用了
            超过 plan.seconds_max 秒就报错停下（不缩小搜索）。
            规划 = 起点到终点的一串动作和每个动作以后预测的状态 w₁…w_K（三份的平均，带位置也带形状），这些就是路标。第 i 次决策的
            当前路标是 w_i，动作做完路标往后挪一个。每次决策前查要不要重新规划（从团此刻的状态再排一份），满足一条就排：
            no plan yet 还没有规划；off the last waypoint 实际状态和上一个路标差得超过任务的容差（位置超过 tasks.move.tolerance_um，
            或者形状超过这种任务的形状容差）；waypoints used up 路标用完了而任务没到位；no candidate nearer than all off 没有候选比
            “全关”离当前路标更近（这一条要先给候选打了分才知道，排完再照新的路标打一次分；同一次决策最多排一份）。规划的终点就是起点
            （没有路标）时，这一次决策对着任务的目标挑。
            每份规划写进任务文件夹的 plans/plan_XX.json（XX = 排它的那次决策的步号）：step、index 第几份、why 排的原因、start 出发的
            状态和剩下的步数、expanded 展开了几个状态、merged 因为格子里已经有步数不多于它的状态而丢掉的几个、found 留下的状态数
            （连起点）、blocked 被 hazard_max 挡掉的动作数、too_long 步数超了的动作数、batches 分了几批、orientation（states 问过旋钮的
            状态数；models_disagree 其中三份模型各自的朝向定出的“0° 的那一对喇叭”和平均朝向定出的不全相同的状态数）、arrived、seconds、
            actions 一串动作的候选号、steps 规划的步数、waypoints（每个路标的 along_um、across_um、ratio_ln、到它为止的步数 steps、
            到它的那个动作的 p failure）。
三遍闭环比较（planners；判据 2-1、6-1、6-2、6-3）：
    python -m worldmodel.planner.closed_loop planners CONFIG_JSON NONE_DIR TWO_STAGE_DIR SEARCH_DIR OUT_JSON
    三个文件夹 = 不规划、第一版、第二版各跑一遍（都 collect 过）；界线在 CONFIG_JSON 的 criteria。每版规划器单独判，只看 model 的任务：
    2-1  因为出事、被甩或仿真提前结束而结束的不多于 model_ended_badly_max 条；
    6-1  到位的不少于 reached_min 条；
    6-2  round_move_tasks 点的几条搬运任务（两个圆的起点）都到位；
    6-3  long_move_tasks 点的几条搬运任务（两个长的起点）结束时离目标位置不超过 long_move_position_um。
    四条全过才算过。default_global = 照清单定的默认的 plan.global：两版都没过是 none，只过一版用那一版，两版都过用到位条数多的，
    一样多用 two_stage。另报（不作判据）：三遍里每条任务怎么结束、几步、离目标位置多远、形状差多少、每一步挑了什么；手工规则的任务
    和不规划的那一遍是不是完全相同；每次决策用了多少秒；第二版每条任务排了几份规划、每份的原因、展开了几个状态、几秒、规划的步数，
    和这条任务实际用的步数；路标准不准 —— 按“规划里的第 k 个路标”分组，路标和那次动作做完以后实际到达的状态差多少（位置、形状各取
    中位数），和那次决策挑的是不是规划里的那个动作；每次决策各自的数也存着（position_error_um、shape_error_ln、task_kind 三列）。

规划只出状态，连推放进控制（2026-12-22，“改动清单（第八轮）：规划只出状态，连推放进控制”；README 第 56 节）。两层的分工：规划层只回答
“团要到哪、变成什么样”，交出一张路标表，不排动作、不连推模型；控制层回答“现在按哪个声阱”，对着当前路标挑，模型的连推都在这一层。
第二版规划器（plan.global = search）不再往下做，程序和第 55 节的记录留着。
    路标表    按次序的一列路标，最后一个总是任务的目标（任务算不算到位的规则不变）。每个路标写三样：管哪几个量和它们的目标值（位置
              along_um、across_um，形状 ratio_ln，可以只管一样）；容差（tolerance_um、tolerance_ln；不写 = 任务的容差：位置是
              tasks.move.tolerance_um，形状是这种任务的形状容差）；保持不保持（hold）。配置的 plan.waypoints 可以按任务的种类直接写一张表
              （{"move": […], "shape": […]}，只写任务目标以前的各个路标；数写 "goal" = 任务目标的那个数），哪一种任务没写就用默认的表
              （WAYPOINTS）：搬运任务先到位置（只管位置，保持），再是任务的目标；变形状任务只有任务的目标。plan.global = two_stage
              就是照表走。
    走表      每次决策：指针从第一个路标起；指针指的路标到了（它管的量都在容差里）就往下挪到第一个还没到的，没有就指最后一个；指针只
              往下，不往回。当前路标 = 指针前面带保持、此刻不满足的头一个路标；没有这样的就是指针指的那个。不带保持的路标过了就不再看。
              HISTORY.json 的每一项另记 pointer（这次决策以后的指针，从 0 数；下一次决策从它接着走）。
    plan.score  看两个动作（plan.depth = 2）时怎么算分。end（不写也是它）= 只看终点，第六轮的算法，结果和以前逐位相同。running = 每个
              动作之后都算分：D0 = 此刻离当前路标的距离²，D1(a) = 做完 a 以后的，D2(a, b) = 再做完 b 以后的；V(a) 同第六轮（D1(a) 和留下的
              各串的 D2 里最小的）；a 的分 = D1(a) + V(a)，“全关”的分 = D0 +（D0 和各个参加的 a 的 D1 里最小的）；取分最小的 a，它的分
              不比“全关”的小就全关；只执行 a，下一步照相机看到的重新挑。留下的串：a 的 p、这一串的 p 都不超过 hazard_max（同第六轮），
              并且 a 和 b 的步数加起来不超过任务剩下的步数（装不下的 b 不参加；只有 running 查这一条）。一串之内路标不换。HISTORY.json
              的每一项另记 score（每个候选的分；不参加的是 null）、score_of_staying（“全关”的分），ahead 里另记每一串两个动作以后的
              预测位置 place_um 和 ln(长 ÷ 宽) ratio_ln（留下的各个 a × 每个 b；答得出团的几份模型的平均）。
    transport.ahead_min_um   搬运的提前量按剩余距离自动调（写了这一项才起作用；只有 model 这种控制器在不规划或者照路标表走时用，手工
              规则和第二版规划器仍是 transport.ahead_um）。每次出候选时四个搬运候选各算各的（leads_to）：d =（当前路标的位置 − 相机看到
              的团心）在这个候选的搬运方向上的分量；d 大于 0 时提前量 = d，限制在 ahead_min_um 到 ahead_um 之间；d 不大于 0、或者当前
              路标不管位置时提前量 = ahead_um。候选仍是那 18 个，编号不变。出候选的是 simulate，所以这时它要读闭环的配置（run 把
              CONFIG_JSON 交给它），照同一条走表的规则定当前路标；OFFER.json 和 HISTORY.json 的每一项另记 ahead_um（四个搬运候选这一步
              各自的提前量）。看两个动作时第二个动作的提前量按 a 做完以后预测的团心算：control 把它们写进 steps/ahead_XX.json 的
              ahead_um（留下的各个 a × 四个搬运候选），ahead 照着算旋钮；HISTORY.json 的 ahead 里也记着。
改动 1 的核对（replay；不算仿真）：
    python -m worldmodel.planner.closed_loop replay CONFIG_JSON LOOP_DIR OUT_JSON
    LOOP_DIR = 第 55 节第一版规划器的那一遍。把 model 的每条任务每个决策点的状态依次交给走表的规则（表照 CONFIG_JSON 定），当前路标
    （排第几个、位置、形状）和记录的 waypoint 都相同才算过；有不同时退出码是 1。
几遍闭环和基线比（compared；判据 8-1、8-2、8-3）：
    python -m worldmodel.planner.closed_loop compared CONFIG_JSON BASE_DIR OUT_JSON NAME=DIR [NAME=DIR ...]
    BASE_DIR = 基线（看一个动作、提前量固定）；后面各遍按“简单的在前”的次序写（都 collect 过）；界线在 CONFIG_JSON 的 criteria。每一遍
    单独判，只看 model 的任务：
    8-1  因为出事、被甩或仿真提前结束而结束的不多于 usable_ended_badly_max 条；
    8-2  基线里到位的任务仍然都到位；
    8-3  到位的不少于 usable_reached_min 条。
    三条全过算“可用”。default = 照清单定的默认：没有一遍可用就是基线（base）；有可用的取到位条数最多的，一样多取写在前面的。另报
    （不作判据）：每条任务怎么结束、几步、离目标位置多远、形状差多少、每一步挑了什么；long_move_tasks 点的搬运任务位置第一次进到容差
    里是走了几步以后、之后又走了几步；每种动作挑了几次；每次搬运用的提前量；每次决策用了多少秒；看两个动作的各遍里模型说的“两个
    动作以后”和实际比（只算挑中的那一串、并且下一次决策真的做了 b 的），和同一遍里一个动作的预测并排。

补偏离中心的闭环数据（2026-12-25，“第 12 轮改动清单：补偏离中心的闭环数据（固定显卡开关，成绩只看总数）”改动点 1–3；README 第 62 节）。
确认考试里，团离开芯片中心以后用强的线形声阱拉长会沿通道往外漂，模型不知道（训练数据里的变形几乎都在中心附近）。这一轮让几种控制器
在进训练的大团起点上朝随机的远近目标各跑一遍，把每一步都当训练样本。下面四样都是配置里写了、或者命令点到了才起作用，不写 = 和以前
逐位相同。
    tasks.goals   目标清单：by_start = {起点的编号: 一列目标}，每个目标三个数 —— along_um、across_um 目标位置相对起点沿通道、横着偏多少
                  （微米），ratio_ln 目标形状 ln(长 ÷ 宽)（这一个是数本身，不是相对起点的变化）。写了它，tasks 对每个起点照清单列搬运任务，
                  一个目标一条（步数上限、容差仍是 tasks.move 的；kinds 和 move 里说目标的那几项不再看），任务名 = move_<起点>_<第几个
                  目标，两位>_<控制器>，TASK.json 另记 goal_index。清单里别的项（seed、per_start 和三个范围）是抽这些目标用的设置，
                  只作记录（抽的程序在 data/20261225_run_scripts/round12/make_config.py）。这样列的一遍不要用 collect：它按“起点 × 任务
                  种类 × 控制器”认任务，一个起点有许多条搬运任务时认不开；成绩由那一轮的脚本直接读各条的 RESULT.json 数。
    model_explore 第三种控制器，只用来收数据，成绩不和另外两种比：每次决策照 model 原样算完（当前路标、p、D、挡掉谁、提前量自动调都相同），
                  再以 explore.probability 的概率改成从“没有被挡掉的候选”（p 不超过 hazard_max、任务剩下的步数装得下、不在
                  candidates.allowed 以外）里均匀随机挑一个，“全关”不在里面；一个都没有时照原样。每次决策的随机数发生器 =
                  numpy.random.default_rng([explore.seed, 起点的编号, 这个起点的第几条任务, 步号])，头三个数由 tasks 写进 TASK.json 的
                  explore.seed，所以断了重挑得到的还是同一个。HISTORY.json 的每一项另记 explored（这一步是不是随机挑的）；是的时候
                  另记 model_candidate（model 原样会挑的候选号，全关是 null），said 是模型对随机挑中的那个候选的回答。
    as_forks      把一遍闭环里做完的任务挂进样本文件夹 DATA_DIR/runs/，每条任务当成一个读档分叉（它本来就是从起点的存档分出来、每一步
                  换一个动作的一条运行，和“逐步的一串”的分叉相同）：run_<编号>/ 里 start.npz、knobs.npz、samples.npz、objects.npz、
                  trajectory.npz 是指向任务的 run/ 的链接，RUN.json 是它的一份拷贝、多一项 fork（seed 起点的编号、step 任务开始的那
                  一步、state 这一遍里第几个起点、candidate、id）。于是 generate collect、retake 只留任务开始以后的各步（前面压实的
                  几步是起点那条运行的重复），seed 一列是 id。candidate = FIRST_NUMBER + 这条任务是它的起点的第几条（照 TASKS.json 的
                  次序，没做完的也占一个号）；id = 起点的编号 + generate.FORK_STRIDE ×（candidate + 1），同分叉的编号规则。候选号的
                  总表（planner/fork_states.py 开头）给闭环任务留的是 123–182，模型的配置 data.fork_training.candidates 里要点到它们，
                  这些样本才进训练。一步都没走的任务（没有 run/）和没做完的不挂。挂了哪些写在 DATA_DIR/CLOSED_LOOP_RUNS.json；任务的
                  文件夹一个字都不改。
    retold        不算仿真：把 OUT_DIR 这一遍闭环里每条任务执行过的每个动作（全关的除外），照当时的状态交给 CONFIG_JSON 的 model_dirs
                  那几份模型各答一遍，写 OUT_JSON。输入和 control 当时给模型的相同（此刻的团、上一步挪了多少、上一步的旋钮都取自任务的
                  SAMPLES.npz），只有这个动作的旋钮取自运行实际用的那一份（run/knobs.npz 里这一步和它接着走的几步）：各个候选的旋钮
                  OFFER.npz 每一步都被下一步的盖掉，留不下来。一步的动作两者是同一份数，重答和当时的回答相同（确认考试两组里默认模型的
                  13 个一步的动作：最多差 0.00001）；搬运的第二步在 OFFER.npz 里是按第一步之前的团心算的，实际用的是按第一步之后的
                  团心算的，所以搬运的重答和当时的回答对不上（同两组的 58 次搬运：位置、形状里差得最多的那个数，中位数 6.5、最大 29），
                  只有一步的动作才能拿重答和当时比。每个动作记 step、candidate、steps、
                  state（动作之前）、measured（动作之后量到的；任务不是正常结束时最后一个动作没有）、told（每份模型答的 along_um、
                  across_um、ratio_ln、每一步的失败把握 failure、答不答得出团 answered）。

任务自带的改动、稳住的任务（2026-12-28，“对第 64 节三件待定事项的答复”的两个小试验；README 第 65 节）。都是配置里写了才起作用，
不写 = 和以前逐位相同。
    run_changes_by_start   {起点的编号: {节名: {数名: 值}}}（2026-12-29，README 第 70 节）：某个起点自己另有的改动，盖在 run_changes
                  上面（同一节里同名的数以它为准）。用到的一样：simulation.wall_strength——把每个团的通道壁修正的强弱改写成它在
                  血管里的减慢倍数对应的值（各个团不一样）。任务的样本里记的 wall_strength 就是改写后的（头一次决策、还没分出来时也是），模型拿到的也是它。
    run_changes   {节名: {数名: 值}}（同 generate.load 的 changes_json）：这一遍闭环的每条任务从起点分出来以后，运行的配置 = 起点那条
                  运行自己的配置盖上这些改动（run_config；tasks 把它抄进 TASK.json）。起点的存档只认配置没变的运行，所以分出来的那一刻
                  把存档里记的配置换成改过的这一份（起点自己的存档不改）；任务的 run/RUN.json 里记的也是改过的。用到的三样：
                  simulation.tilt_deg 芯片斜放（datagen/simulate.py）；helmet.file 换一份圆片清单——这时模型的声场公式层也换成同一份
                  清单（field_discs；权重不动：公式层算的是这一步旋钮在团所在位置产生的声场，要用真正出声的那个阵列）；
                  designed.setting 声阱的旋钮照哪一种开法出（datagen/designed.py 开头："copied_below" 下圈照抄上圈、"solved" 按需要
                  求解）。按需要求解时候选另带严格的方向（fork_states.py 开头“严格的方向”；团的长轴取相机此刻看到的朝向，通道方向
                  是竖通道 CHANNEL_RAD），OFFER.json 另记 exact；“下圈照抄上圈”时各对喇叭的连线只按上圈的各片算（recipe_axes）。
    tasks.goals 的一个目标里写 stay: true = 稳住的任务：到了目标不结束，一直做到步数上限；success = 结束时在不在目标范围里
                  （reached_by），ended 是 steps used up（出事、被甩、出画面的规则不变）。控制器每一步照原样挑。
    tasks.goals 的一个目标里写 steps = 这一条任务自己的步数上限（2026-12-28 起，README 第 67 节：逆着推力搬的任务放到 40 步）；
                  不写 = tasks.move.steps。

漂移量（2026-12-28，“对第 65 节的答复，和下一步”第二部分；README 第 66 节）。配置里写了 drift 一节才起作用，不写 = 和以前逐位相同。
只有 model 这种控制器用，并且要提前量自动调（transport.ahead_min_um）、只看一个动作（plan.depth = 1）、不规划或者照路标表走。
为什么：芯片斜放时浮力有一个沿通道的分量，模型的输入里没有它，位置预测每一步都朝同一侧差同样多；控制器在步与步之间又不留任何
修正量，同一个错每步犯一次。保持用的候选零线每步重新放在团心上，团漂到哪儿它跟到哪儿。改法：记住“模型每一步没算到的那一截”
b（沿、横两个数，微米/步），用两次。
    更新        每条任务开始时 b = drift.expected_um（规划给的“预计的漂移”，可以不写 = 0、0；tasks 把 drift 一节抄进 TASK.json）。每个
                动作做完、下一次决策开始时（drift_now、drift_after）：差 = 相机看到的位移 − 模型原本说的位移（三份模型的平均，不带 b：
                HISTORY.json 的 said.move_um；全关的步按 0），b ← b + drift.mix ×（差 ÷ 这个动作的步数 − b）。b 由 simulate 出候选时
                算（它要用 b 定声阱瞄哪里），写在 OFFER.json 的 drift_um；control 读它，记进 HISTORY.json 每一项的 drift_um（这一次决策
                用的 b）。
    用处一：预测  control 打分时每个候选的预测位置加上 b × 这个候选的步数，“全关”的预测位置 = 团心 + b。只动位置：形状、失败的把握、
                hazard_max、代价的算法都不动；记录里 models、said 仍是模型原本说的（不带 b），distance、distance_of_staying 是带 b 的。
    用处二：声阱瞄哪里  瞄的位置 = 当前路标的位置 − b × 这个候选的步数（aimed_at）。搬运的候选（两步）：leads_to 里用瞄的位置代替
                路标的位置，ahead_min_um、ahead_um 的限制照旧，第二步（零线过团心）不动。保持用的候选（0–9，一步）：瞄的位置离
                团心不超过 transport.ahead_um 时，零线／对准点过瞄的位置（held_at；用声阱现成的 aim_offset_um、aim_direction_rad
                表达），超过时照旧过团心。候选 10–13、当前路标不管位置时：照旧。OFFER.json 和 HISTORY.json 的每一项另记 held_at
                （[离团心多远, 朝哪边]；过团心时是 null）。drift.held（2026-12-28 起，README 第 67 节）：保持用的候选里哪几个号
                可以这样偏开，别的一律过团心；写 [5, 6, 7, 8] = 只有三对的长条坑偏开（一对的坑、两种圆坑都过团心），不写 =
                0–9 都可以（第 66 节的做法）。搬运的候选不受它管。
    为什么这样就够  声阱放在“路标 − b”，团停在“声阱 + 被推偏的那一段 e”；模型原本说团停在声阱处，差 = e，b 收敛到 e，团就停在
                路标上。不用知道推力多大、声阱多硬。前提是“模型说一个动作以后团就到了声阱处”：模型只说走到一部分（比例 f）时，
                团停的地方离路标还差 e ×（1 − f）。

积分控制（2026-12-28，“对第 66 节的答复，和下一步”第二部分的改动二；README 第 67 节）。drift 一节里写了 integral 才起作用（要同时写
drift.held：偏移量只管那几个候选，清单里是三对的长条坑 5–8）。为什么：上面“声阱瞄哪里”用的 b 来自“相机看到的 − 模型说的”，模型对
偏开的坑说不准时 b 被带偏；积分控制只用“团心离路标多远”，不经过模型，只要求“坑往哪边挪，团就往哪边去”。
    偏移量 c    两个数（沿、横，微米），每条任务开始时（0, 0）。每次决策开始时（integral_now），如果刚做完的动作是 drift.held 里的候选、
                当前路标管位置、团心离当前路标不超过 transport.ahead_um：c ← c + drift.integral.gain ×（（团心 − 路标的位置）· n）× n，
                n = 那个坑零线的法向（zero_line_normal；长条的坑只在这个方向上拉得动团）；其余情况 c 不变（全关、一对的坑、圆坑、
                搬运之后都不累加）。抗饱和：c 的长度不超过 transport.ahead_um，超过就缩回到它。
    用          drift.held 里的候选的零线过“路标的位置 − c”；这个点离团心超过 transport.ahead_um 时，零线放在从团心朝它
                transport.ahead_um 远的地方，不退回过团心（held_at 的 capped）。当前路标不管位置时照旧过团心。
    不动的      搬运的候选：提前量仍按“路标的位置 − b × 步数”定；b 的更新和“用处一：预测”都不动。
    记录        simulate 出候选时算 c，写在 OFFER.json 的 integral_um；control 记进 HISTORY.json 每一项的 integral_um（这一次决策用的 c）。
    稳下来时    设坑偏开团心 d（沿 n）时团一个动作朝它走 g × d − s（s = 被推力顶回来的那一截）：稳下来时团在路标上、c = s ÷ g，不要求
                g = 1；gain = 0.5 时 0 < g < 1.6 不会越荡越大（两个状态“团的偏差、c”的线性递推，特征方程 λ² −（2 − 1.5 g）λ +（1 − g）= 0）。

漩涡检查只挡候选（2026-12-28，“对第 67 节的答复，和下一步”第二部分的改动二；README 第 68 节）。配置里写了 candidates.swirl_blocks
（true）才起作用，不写 = 照旧报错停下，和以前逐位相同。为什么：第 67 节的排练里 153 步被这条检查拦停 3 次，每次整条任务都停了；
血管里一条任务名义上 610 步，照这个频率跑不完。安全检查该挡掉的是那个不安全的动作，不是整条任务。
    做法    control 挑候选之前照旧核漩涡数，线照旧是 candidates.swirl_max。过线的候选（candidates.line 里的，有哪一步的绝对值超过线）
            这一步不参加挑选，和被 hazard_max 挡掉的同样对待；任务继续。压、搬两族全被挡掉时，照现有的规矩在剩下的候选里挑
            （没有比“全关”近的就全关）。模型照样把被挡掉的候选答一遍、记下来。
    记录    HISTORY.json 的每一项另记 swirl（这一次决策里每个候选各步的漩涡数，次序同 numbers；OFFER.json 里的那一份每一步都被
            下一步的盖掉）和 swirl_blocked（被挡掉的各个候选的候选号 candidate 和它各步的漩涡数 swirl；没有被挡掉的是空的一列）。
    范围    只有照“一条界线”挑的控制器（配置里有 hazard_max，不是手工规则）有“不参加”这回事；别的控制器遇到过线的候选照旧报错。

自由漂移（2026-12-28，“对第 68 节末尾五件待定事项的答复”第二部分；README 第 67.7、69 节）。配置里写了 free_drift 一节才起作用
（tasks 把它抄进 TASK.json），不写 = 和以前逐位相同。只有 model 这种控制器、照“一条界线”挑（配置里有 hazard_max）时用。
为什么：模型多了一项输入“不开声场时这个团一步漂多少”（model/net.py 的 features.free_drift），闭环里要量出来交给它。
    怎么量      和训练数据同一种量法：关一步声，这一步团心挪了多少（沿、横，微米）= HISTORY.json 里那一步的 seen.move_um。
                任务的头一次决策不挑，直接全关一步（HISTORY.json 那一项的 free_drift.move_um 是 null）；以后每次挑到“全关”，
                做完都拿它的结果更新（free_drift_now：取最近一次做完的全关）。量的那一步算在任务的步数里。
    怎么用      交给模型：每个候选头一步和接着推的各步的输入里都带上它（first_inputs、rolled_on；没有这项输入的模型不读它）。
                “全关”的预测位置 = 团心 + 自由漂移（同时记着漂移量 b 时再加 b）。
    和 b 一起用  b 记的是“模型每一步没算到的那一截”：全关的步“模型原本说的位移”这时是当时用的自由漂移（不是 0）；量自由漂移的
                那一步 b 不更新（drift_now）。只想留着积分控制、不要 b 时，drift.mix 写 0：b 一直是初值。
    b 只当读数  drift.reading_only 写 true（2026-12-29，README 第 70 节）：b 照旧每次决策更新、照旧记进 OFFER.json、HISTORY.json 的
                drift_um，但是两处用处都不用它——预测里不加 b，声阱瞄路标本身（搬运的提前量也不减 b）；积分控制照旧。
                读数的意思是“模型每一步还差多少没算到”。不写 = 和以前逐位相同。
    记录        HISTORY.json 的每一项另记 free_drift = {move_um: 这一次决策交给模型的自由漂移（还没量到时是 null）,
                measured_at_step: 它是在哪一步量的, age_steps: 量完以后又走了几步（刚量完是 0）}。

helmet 跟着团走、连着走（2026-12-28，“对第 68 节末尾五件待定事项的答复”第三部分；README 第 68.7、69 节）。都是配置里写了才起作用，
不写 = 和以前逐位相同。
    run_changes.helmet.follows   helmet 每个控制步开始时整体平移到对着的团的中心（datagen/helmet.py 开头；仿真那一头在
                generate.in_parts：算声场用的圆片清单跟着平移，旋钮在 helmet 自己的坐标里算）。闭环这一头：交给模型的输入多一项
                aim_um（helmet 的对准点 = 团心；模型的声场公式层在“团的位置 − 对准点”处取声场，model/net.py 的 helmet_place），
                接着推的各步用模型自己说的团心当对准点（rolled_on）；漩涡数在对准点上核（offer_swirl）。第二版规划器
                （plan.global = search）没有接它。HISTORY.json 的每一项另记 helmet_at_m：这一次决策 helmet 对准的点（= 团心，
                芯片坐标，米；三个数里的高度就是侧视相机给的那一个：和俯视取团心同样的做法，取它的 z，不加噪声）。
    run_changes.camera.follows   画面跟着团走：每个控制步开始时把画面平移到团的中心在画面正中（generate.in_parts；挪整数个像素）。
                样本里团的位置仍在固定坐标里（samples.device_units 把画面挪开的量加回来），闭环这一头不用改；出画面、压在画面
                边上都是相对挪过的画面说的。
    tasks.routes  连着走的任务：先稳住、连着搬过几个路标、再稳住（planner/legs.py；路线和各段怎么写、换段的规则、b 和 c 在换段时
                怎么办、记录，都写在那里）。simulate、control 每次决策先问此刻在哪一段（legs.now），把这一段当成一条任务
                （legs.as_task）交给上面原来的做法。候选里“沿通道”的方向取这一段的前进方向（exact_of、leads_to、held_at 的
                channel_rad；搬运的四个方向 aims_of）；没有 routes 的任务照旧是芯片的竖通道 CHANNEL_RAD，走的是同一段程序。
    run_changes.chip.vessel  进血管的任务：通道换成一段血管（vessel/lumen.py：管壁的三角面是硬接触，切口处粒子离场）。配置里写
                {rig: 血管的配置文件, start_point_mm: 团心一开始放在场景里的哪一点}；起点还是芯片上压好的团，它的存档不动，
                每条任务把血管平移到这一点正好落在团心上（start_task 给任务自带的改动加上 scene_at_m）。要和上面三项一起用
                （helmet、画面跟着团走；路线上的点照旧相对起点写）。OFFER.json、HISTORY.json 的每一项另记 lumen_top_above_um：
                这一次决策时团心竖直往上离管壁多远。浮力沿 +z，坡度由血管自己的形状来，不再写 simulation.tilt_deg。
"""

import copy
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import legs

HERE = Path(__file__).resolve().parents[2]
AIMS = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])    # 搬运的四个候选的对准方向（沿、横），同 planner/fork_test.py
CHANNEL_RAD = np.pi / 2                                           # 芯片上通道的方向（竖通道 = +y）：水平面里从 +x 起逆时针的角度
SILENT = ("on", "strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa")   # 全关的一步里清零的几样旋钮
CARRIED = ("before_inside", "before_mask", "before_move", "before_has_move", "last_tone", "last_knobs", "has_history", "wall",
           "held_steps", "free_drift")                            # 模型接着往下推要带着的几项输入（下一步的旋钮以外的全部）
KNOBS_DONE = "KNOBS_DONE"                                         # knobs 算完一批以后往标准输出写的那一行
WAYPOINTS = dict(move=[dict(along_um="goal", across_um="goal", hold=True)], shape=[])   # 默认的路标表里任务目标以前的各个路标（见本文件末尾）
LIKE_MODEL = ("model", "model_explore")                           # 照模型挑的两种控制器：路标表、提前量自动调对它们都一样（见本文件末尾）
RUN_FILES = ("start.npz", "knobs.npz", "samples.npz", "objects.npz", "trajectory.npz")   # 一条运行里 generate collect、retake 要读的文件（RUN.json 以外）


def tasks(config_json, states_json, out_dir):
    """列任务：清单里 cfg.tiers_um 那几档的每个起点 × 两个任务 × 每种控制器，各建一个文件夹、写 TASK.json；全部任务的名字写进
    OUT_DIR/TASKS.json。已经有的文件夹不动。配置的 tasks 里那几项可以不写的（见本文件开头的两个任务）在这里起作用：只列哪几个起点、
    哪几种任务，搬运任务的目标位置横着偏多少、目标形状比起点变多少。配置的 tasks 里有 goals 时每个起点改成照它的目标清单列搬运任务，
    一个目标一条；controllers 里有 model_explore 时把它的随机数种子写进 TASK.json（都见本文件末尾“补偏离中心的闭环数据”）。目标里写了
    stay 的是稳住的任务，写了 steps 的用它自己的步数上限（见本文件末尾“任务自带的改动、稳住的任务”）。配置的 tasks 里有 routes 时每个
    起点改成照它的各条路线列连着走的任务，一条路线一条（planner/legs.py）；任务的步数上限 = 各次稳住的步数 + 搬的各段合起来的步数。"""
    cfg, listed = json.loads(Path(config_json).read_text()), json.loads(Path(states_json).read_text())
    out_dir, names = Path(out_dir), []
    shape, move = cfg["tasks"]["shape"], cfg["tasks"]["move"]
    for one in listed["states"]:
        if one["tier_um"] not in cfg["tiers_um"] or one["seed"] not in cfg["tasks"].get("seeds", [one["seed"]]):
            continue
        common = start_task(cfg, listed, one)
        start = common["start"]
        reshape = move.get("long_change_ln" if one["long"] else "round_change_ln", 0.0)   # 搬运任务的目标形状比起点变多少
        goals = dict(shape=dict(ratio_ln=start["ratio_ln"] + (shape["long_change_ln"] if one["long"] else shape["round_change_ln"]), steps=shape["steps"]),
                     move=dict(ratio_ln=start["ratio_ln"] + reshape, along_um=start["along_um"] + move["along_um"],
                               across_um=start["across_um"] + move.get("across_um", 0.0), steps=move["steps"]))
        wanted = [(kind, f"{kind}_{one['seed']}", goal, {}) for kind, goal in goals.items() if kind in cfg["tasks"].get("kinds", goals)]
        if "goals" in cfg["tasks"]:                               # 照目标清单列：一个目标一条搬运任务，位置相对起点，形状是数本身
            wanted = [("move", f"move_{one['seed']}_{index:02d}",
                       dict(ratio_ln=aim["ratio_ln"], along_um=start["along_um"] + aim["along_um"], across_um=start["across_um"] + aim["across_um"],
                            steps=aim.get("steps", move["steps"]), **({"stay": True} if aim.get("stay") else {})), dict(goal_index=index))
                      for index, aim in enumerate(cfg["tasks"]["goals"]["by_start"][str(one["seed"])])]
        if "routes" in cfg["tasks"]:                              # 连着走（planner/legs.py）：一条路线一条任务，目标 = 路线的最后一个点
            wanted = []
            for index, plan in enumerate(cfg["tasks"]["routes"]["by_start"][str(one["seed"])]):
                route = legs.of(start, plan, move["tolerance_um"])
                steps = route["move_steps"] + sum(leg.get("hold_steps", 0) for leg in route["legs"])
                wanted.append(("move", f"route_{one['seed']}_{index:02d}",
                               dict(ratio_ln=start["ratio_ln"], along_um=route["points_um"][-1][0], across_um=route["points_um"][-1][1], steps=steps),
                               dict(route=route)))
        for count, (kind, stem, goal, more) in enumerate(wanted):
            for controller in cfg["controllers"]:
                name = f"{stem}_{controller}"
                names.append(name)
                folder = out_dir / "tasks" / name
                if not (folder / "TASK.json").is_file():
                    (folder / "steps").mkdir(parents=True)
                    task = dict(name=name, kind=kind, controller=controller, **common, goal=goal, **more)
                    if controller == "model_explore":             # 随机数种子按任务固定：配置的种子、起点的编号、这个起点的第几条任务
                        task["explore"] = dict(probability=cfg["explore"]["probability"], seed=[cfg["explore"]["seed"], one["seed"], count])
                    (folder / "TASK.json").write_text(json.dumps(task, indent=1) + "\n")
    (out_dir / "TASKS.json").write_text(json.dumps(names, indent=1) + "\n")
    print(len(names), "tasks")


def start_task(cfg, listed, one):
    """一条任务里说起点和候选的那几项（simulate 只用这几项）：one = 清单 listed 里的一个起点。tasks 再加上名字、任务、控制器和目标；
    planner/pick.py 给每个起点出候选时也用它。配置里有 transport、parameters、run_changes、drift、free_drift 这几节时原样抄进任务；
    有 run_changes_by_start 时这个起点的那一份再盖到 run_changes 上（见本文件末尾“任务自带的改动”）；
    run_changes.chip.vessel（进血管的任务）另加上这个起点自己的 scene_at_m。"""
    seen = json.loads((Path(one["run_folder"]) / "PREFIX.json").read_text())["state"]
    task = dict(seed=one["seed"], tier_um=one["tier_um"], long=one["long"], run_folder=one["run_folder"], fork_step=one["step"],
                tone_Hz=listed["hold"]["tone_Hz"], aim_offset_um=listed["config"]["hold"]["aim_offset_um"],
                start=dict(ratio_ln=seen["ratio_ln"], along_um=seen["along_um"], across_um=seen["across_um"], diameter_um=seen["diameter_um"]))
    for name in ("transport", "parameters", "run_changes", "drift", "free_drift"):
        if name in cfg:
            task[name] = cfg[name]
    for section, values in cfg.get("run_changes_by_start", {}).get(str(one["seed"]), {}).items():   # 这个起点自己另有的改动，盖在上面
        task["run_changes"] = dict(task.get("run_changes", {}), **{section: dict(task.get("run_changes", {}).get(section, {}), **values)})
    vessel = cfg.get("run_changes", {}).get("chip", {}).get("vessel")
    if vessel is not None:                                        # 进血管的任务：把血管摆到这个起点的团心上（vessel/lumen.py 的 placed）
        from ..vessel import lumen

        task["run_changes"] = dict(task["run_changes"], chip=dict(cfg["run_changes"]["chip"], vessel=lumen.placed(vessel, task["start"], one["run_folder"])))
    return task


def run_config(task, record):
    """这条任务的运行用的配置：起点那条运行自己的配置（record = 它的 RUN.json），盖上任务自带的改动（TASK.json 的 run_changes；见本文件
    末尾“任务自带的改动”）。没有改动时就是起点的配置。"""
    cfg = copy.deepcopy(record["config"])
    for section, values in task.get("run_changes", {}).items():
        cfg[section].update(values)
    return cfg


def recipe_axes(discs, cfg):
    """配方里各对喇叭连线的方向（pairs.pair_axes 的第二项）：“下圈照抄上圈”的开法只把上圈的各片交给配方，别的开法是全部圆片。"""
    from . import pairs

    return pairs.pair_axes([discs[k] for k in pairs.columns(discs)[0]] if cfg["designed"].get("setting") == "copied_below" else discs)[1]


def exact_of(cfg, angle_deg, channel_rad=CHANNEL_RAD):
    """按需要求解时候选要带的两个方向（fork_states.offered 的 exact）：团的长轴朝哪（angle_deg = 相机看到的朝向，0 = 沿竖通道）、
    通道朝哪（channel_rad；不给 = 芯片的竖通道，连着走的任务给这一段的前进方向，planner/legs.py）。不是这种开法时是 None。"""
    if cfg["designed"].get("setting") != "solved":
        return None
    return dict(long_axis_rad=float(np.pi / 2 - np.radians(float(angle_deg))), channel_rad=channel_rad)


def helmet_follows(cfg):
    """闭环的配置 cfg 的 run_changes 里 helmet 是不是跟着团走（helmet.follows，datagen/helmet.py 开头）。"""
    return bool(cfg.get("run_changes", {}).get("helmet", {}).get("follows"))


def field_discs(cfg):
    """模型的声场公式层用哪一份圆片清单：闭环的配置 cfg 的 run_changes 换了 helmet.file 时是那一份，否则 None（模型自己存的那一份）。"""
    return cfg.get("run_changes", {}).get("helmet", {}).get("file")


def choices_of(task_dir):
    """这条任务已经写下的各个选择（steps/choice_XX.json 的内容，按步号排），和它们一共是几步（一个选择 = 它的头一步 + follow 里的几步）。"""
    files = sorted((Path(task_dir) / "steps").glob("choice_*.json"), key=lambda path: int(path.stem.split("_")[1]))   # 按步号的大小排（100 步以上名字的次序不是步号的次序）
    chosen = [json.loads(path.read_text()) for path in files]
    return chosen, sum(1 + len(one.get("follow") or []) for one in chosen)


def simulate(site_json, task_dir, config_json=None):
    """仿真器的环境：有新的选择就照它走一步（见本文件开头），然后写 SAMPLES.npz 和下一步的候选 OFFER.npz、OFFER.json。
    config_json：闭环的配置；只有搬运的提前量自动调时（任务的 transport 里有 ahead_min_um，见本文件末尾“规划只出状态”）才读它。"""
    from ..datagen import chip, designed, generate
    from . import fork_states

    begin = time.perf_counter()
    task_dir, site = Path(task_dir), json.loads(Path(site_json).read_text())
    task = json.loads((task_dir / "TASK.json").read_text())
    source, folder = Path(task["run_folder"]), task_dir / "run"
    record = json.loads((source / "RUN.json").read_text())
    cfg, seed = run_config(task, record), record["seed"]
    choices, taken = choices_of(task_dir)
    step = task["fork_step"] + taken                              # 下一步的步号；有选择时先把最后一个选择的那几步走完
    cavity, discs = generate.apparatus(site, cfg)
    stem = chip.walled_stem(cavity)
    start = dict(np.load(source / "start.npz"))
    run = source
    if choices:
        run = folder
        if (folder / generate.CHECKPOINT).is_file():
            with open(folder / generate.CHECKPOINT, "rb") as handle:
                saved = pickle.load(handle)
        else:                                                     # 第一步：从起点的存档分出来
            saved = generate.branch(source, folder)
            saved["config"] = generate.identity(cfg)              # 任务自带的改动：从这里起这条运行照改过的配置算
            generate.lengthen(saved, task["fork_step"] + task["goal"]["steps"])   # 起点只留了 steps_after_fork 步的位置：不够任务的步数上限时加长
        choice = choices[-1]
        if choice["candidate"] is None:                           # 全关的一步
            designed.unaimed(saved["plan"], step - 1)
            for name in SILENT:
                saved["knobs"][name][step - 1] = 0
        else:                                                     # 一步一段；带 follow 的动作连着走几步
            traps = [choice["trap"], *(choice.get("follow") or [])]
            for k, trap in enumerate(traps):
                designed.clean_hold(saved["plan"], step - len(traps) + k, 1, tone_Hz=task["tone_Hz"], **trap)
        generate.write_whole(folder / generate.CHECKPOINT, lambda handle: pickle.dump(saved, handle))
        made = generate.finish_run(site, cfg, cavity, discs, folder, seed, record["view_centre_y_m"], start, record["start"], saved["knobs"], begin,
                                   saved["plan"], until=step, keep=True)
        run_ended = made["simulation"]["ended"] if made["steps_done"] < step else None    # 这一步没算完运行就结束了（粒子走到尽头离了场等）
    how = json.loads((HERE / "configs" / "generator.json").read_text())["main_clump_samples"]
    rows = generate.retake_run((run, how))
    rows["wall_strength"][:] = cfg["simulation"].get("wall_strength", 0.0)   # 头一次决策时样本还是起点那条运行的：任务改写了这一项时也交改写后的
    np.savez_compressed(task_dir / "SAMPLES.npz", **rows)
    if choices and run_ended is not None:                         # 没有下一步了：只告诉控制器这条运行是怎么结束的
        np.savez_compressed(task_dir / "OFFER.npz", tone_Hz=np.zeros(0))
        (task_dir / "OFFER.json").write_text(json.dumps(dict(step=step, offers=[], zero_pair=None, run_ended=run_ended), indent=1) + "\n")
        return

    # 下一步的候选：按团此刻的位置和长轴出 14 种声阱的旋钮
    with open(run / generate.CHECKPOINT, "rb") as handle:
        saved = pickle.load(handle)
    with np.load(run / generate.CHECKPOINT_FRAMES / f"step_{step - 1:02d}.npz") as frames:
        picture = frames["pictures"][-1]
    view_m = saved["plan"]["view_at_m"][step - 1] if "view_at_m" in saved["plan"] else np.zeros(3)   # 这张画面拍的时候画面挪开了多少（画面跟着团走时）
    target = designed.pick_target(picture, saved["now_m"] - view_m, record["view_centre_y_m"], cfg, 0.0) & saved["here"]
    last = np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))
    offer = dict(step=step, offers=[], zero_pair=None)
    made = dict(strength=np.zeros((0, len(discs))), timing_rad=np.zeros((0, len(discs))), tone_Hz=np.zeros(0), duration_s=np.zeros(0))
    if target.any() and len(last) and rows["after_mask"][last[0], 0] and step < len(saved["plan"]["step_class"]):   # 动作表里还有位置
        bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
        centre_m = np.average(saved["now_m"][target], axis=0, weights=bubbles[target])
        axes = recipe_axes(discs, cfg)
        zero_pair = zero_pair_at(axes, rows["after"][last[0], 0, 5])
        seen = rows["after"][last[0] if choices else largest_now(rows, step), 0].astype(float)   # 控制器这一次决策看到的团（同 control；双精度，和它算的一致）
        history = json.loads((task_dir / "HISTORY.json").read_text()) if choices else []
        mine, past, since, channel_rad = task, history, history, CHANNEL_RAD   # 这一次决策当成哪条任务、它自己的各次决策；偏移量 c 接着哪些决策累加；通道朝哪
        if "route" in task:                                       # 连着走（planner/legs.py）：此刻在路线的哪一段
            at = legs.now(task, history, seen[:2])
            mine, past = legs.as_task(task, history, at)
            since, channel_rad = history if at["same_point"] else [], at["channel_rad"]
        exact = exact_of(cfg, rows["after"][last[0], 0, 5], channel_rad)
        if exact is not None:
            offer["exact"] = exact
        turn = transports_done(task, choices)[1]
        ahead_um = None                                           # 搬运的四个候选各自的提前量；None = 都是 transport.ahead_um
        held = None                                               # 保持用的候选的零线／对准点过哪里；None = 过团心
        if "ahead_min_um" in (task.get("transport") or {}) and task.get("controller") in LIKE_MODEL:   # 提前量自动调（见本文件末尾）
            loop = json.loads(Path(config_json).read_text())
            if loop.get("plan", {}).get("global", "none") != "search":
                aim = waypoint_at(loop, mine, past, ratio_of(seen), seen[:2])[0]
                if "drift" in task and task["controller"] == "model":   # 漂移量（见本文件末尾）：声阱瞄“路标的位置 − b × 候选的步数”
                    drift = drift_now(task["drift"], history, rows, step, seen[:2])
                    offer["drift_um"] = drift
                    if task["drift"].get("reading_only"):         # b 只算出来当读数（见本文件末尾）：声阱瞄路标本身
                        drift = [0.0, 0.0]
                    steady = "integral" in task["drift"]          # 积分控制（见本文件末尾）：三对的长条坑瞄“路标的位置 − 偏移量 c”
                    if steady:
                        integral = integral_now(task["drift"], task["transport"], since, choices[-1]["trap"] if choices else None, axes, aim, seen[:2])
                        offer["integral_um"] = integral
                    if "along_um" in aim:
                        held = held_at(task["transport"], aimed_at(aim, integral if steady else drift, 1), seen[:2], capped=steady, channel_rad=channel_rad)
                        aim = aimed_at(aim, drift, 1 + task["transport"]["then_cross_trough"])
                    offer["held_at"] = held
                ahead_um = leads_to(task["transport"], aim, seen[:2], channel_rad)
                offer["ahead_um"] = ahead_um
        numbers, each = fork_states.offered(zero_pair, axes, task["aim_offset_um"], task.get("transport"), task.get("parameters"), turn, ahead_um,
                                            exact, held, task.get("drift", {}).get("held"))
        offers, follow = [steps[0] for steps in each], [steps[1:] for steps in each]
        made = knobs_at(saved["plan"], step, task["tone_Hz"], each, centre_m, discs, stem, cfg, unit_sounds(discs, stem, cfg, site))
        offer.update(offers=[{name: (int(value) if name.startswith("trap") else float(value)) for name, value in trap.items()} for trap in offers],
                     zero_pair=zero_pair, numbers=numbers, follow=follow, centre_m=centre_m.tolist())
        if "vessel" in cfg["chip"]:                               # 进血管的任务：团心此刻离管顶多远（竖直往上到管壁）
            from ..vessel import lumen

            offer["lumen_top_above_um"] = lumen.top_above_um(cavity, centre_m)
    np.savez_compressed(task_dir / "OFFER.npz", **made)
    (task_dir / "OFFER.json").write_text(json.dumps(offer, indent=1) + "\n")


def transports_done(task, choices):
    """（搬运的候选号的集合, 这条任务里已经做过几次搬运的动作）。搬运的候选 = task 的 transport 和 parameters 里搬的那几行；
    choices：已经写下的各个选择（choices_of）。"""
    move, more = task.get("transport"), task.get("parameters")
    moving = set(move["numbers"] if move else []) | {number for row in (more["move"] if more else []) for number in row["numbers"]}
    return moving, sum(one["candidate"] in moving for one in choices)


def unit_sounds(discs, stem, cfg, site):
    """designed.command 要的那个函数：unit(音调) → helmet.unit_sound 给的这个音调的两样数，算过的留着。仿真器的环境。"""
    from ..datagen import helmet

    sounds = {}

    def unit(tone_Hz):
        if tone_Hz not in sounds:
            sounds[tone_Hz] = helmet.unit_sound(discs, tone_Hz, stem, cfg["helmet"], site["field"], site["device"])
        return sounds[tone_Hz]

    return unit


def knobs_at(plan, step, tone_Hz, each, centre_m, discs, stem, cfg, unit):
    """一列候选按团心 centre_m（米）算出的旋钮：dict，就是 OFFER.npz 的各项 —— strength、timing_rad（候选 × 片）、tone_Hz、duration_s
    （候选）是头一步的；follow_strength、follow_timing_rad（候选 × 接着走的最多几步 × 片）、follow_tone_Hz、follow_duration_s（候选 ×
    最多几步）是接着走的几步的，没有这一步的填 0。几步的动作各步都按这同一个团心算（搬运的第二步零线顺着搬运方向，团沿这个方向挪了
    不影响它）。each：每个候选的各步（[头一步, 接着走的几步 …]，各是交给 designed.clean_hold 的几个数；fork_states.offered 给的）；
    plan：存档里的动作表（不改它：每个声阱都在它的一份拷贝上把第 step 步换掉再算）；tone_Hz：声阱的音调；unit：unit_sounds 给的。
    仿真器的环境。"""
    from ..datagen import designed

    def knobs_of(trap):
        table = copy.deepcopy(plan)
        designed.clean_hold(table, step, 1, tone_Hz=tone_Hz, **trap)
        return designed.command(table, step, centre_m, discs, stem, cfg, unit)[0]

    knobs = [knobs_of(steps[0]) for steps in each]
    made = dict(strength=np.array([one["strength"] for one in knobs]), timing_rad=np.array([one["timing_rad"] for one in knobs]),
                tone_Hz=np.array([one["tone_Hz"] for one in knobs]), duration_s=np.full(len(knobs), cfg["knobs"]["step_s"]))
    longest = max(len(steps) - 1 for steps in each)
    later = dict(follow_strength=np.zeros((len(each), longest, len(discs))), follow_timing_rad=np.zeros((len(each), longest, len(discs))),
                 follow_tone_Hz=np.zeros((len(each), longest)), follow_duration_s=np.zeros((len(each), longest)))
    for c, steps in enumerate(each):
        for k, trap in enumerate(steps[1:]):
            one = knobs_of(trap)
            later["follow_strength"][c, k], later["follow_timing_rad"][c, k] = one["strength"], one["timing_rad"]
            later["follow_tone_Hz"][c, k], later["follow_duration_s"][c, k] = one["tone_Hz"], cfg["knobs"]["step_s"]
    made.update(later)
    return made


def zero_pair_at(axes, angle_deg):
    """团的朝向是 angle_deg（度；样本里一个团的 8 个数的第 6 个）时，候选里“0° 的那一对喇叭”（fork_states.candidates 的 zero_pair）的
    序号。axes：pairs.pair_axes 给的各对喇叭连线的方向。"""
    angle = np.radians(float(angle_deg))
    return int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())


def knob_maker(site_json, task_dir):
    """仿真器的环境：备好“给这条任务此刻的候选换一个团心重算旋钮”要用的东西（芯片、单位声音、存档里的动作表）。返回
    (task, offer, choices, axes, at)：TASK.json、OFFER.json、已经写下的各个选择、各对喇叭连线的方向，和函数
    at(move_um, zero_pair, turn, ahead_um, angle_deg) = 全部候选按“团此刻的中心 + move_um（沿、横，微米）”算的旋钮（knobs_at 的各项）；
    zero_pair：0° 的那一对喇叭；turn：到那时为止做过几次搬运的动作；ahead_um：搬运的四个候选各自的提前量，不给 = 都是
    transport.ahead_um；angle_deg：团的朝向（按需要求解时定各个候选的严格方向用）。ahead 和 knobs 用。"""
    from ..datagen import chip, generate
    from . import fork_states

    task_dir, site = Path(task_dir), json.loads(Path(site_json).read_text())
    task, offer = json.loads((task_dir / "TASK.json").read_text()), json.loads((task_dir / "OFFER.json").read_text())
    choices = choices_of(task_dir)[0]
    cfg = run_config(task, json.loads((Path(task["run_folder"]) / "RUN.json").read_text()))
    cavity, discs = generate.apparatus(site, cfg)
    stem, axes = chip.walled_stem(cavity), recipe_axes(discs, cfg)
    unit = unit_sounds(discs, stem, cfg, site)
    with open((task_dir / "run" if choices else Path(task["run_folder"])) / generate.CHECKPOINT, "rb") as handle:
        plan = pickle.load(handle)["plan"]

    def at(move_um, zero_pair, turn, ahead_um, angle_deg):
        centre_m = np.array(offer["centre_m"]) + 1e-6 * np.array([move_um[1], move_um[0], 0.0])   # 芯片上 x 横跨通道、y 沿竖通道
        each = fork_states.offered(zero_pair, axes, task["aim_offset_um"], task.get("transport"), task.get("parameters"), turn, ahead_um,
                                   exact_of(cfg, angle_deg))[1]
        return knobs_at(plan, offer["step"], task["tone_Hz"], each, centre_m, discs, stem, cfg, unit)

    return task, offer, choices, axes, at


def ahead(site_json, task_dir):
    """仿真器的环境：控制器多看一个动作时（见本文件末尾 plan.depth），按它给的团心算第二个动作的旋钮。读 steps/ahead_XX.json
    （first：留下的各个第一个动作在这份候选里的位置；move_um：模型说的它做完以后团心的位移，沿、横；提前量自动调时另有 ahead_um：
    每个第一个动作以后搬运的四个候选各自的提前量），写 steps/ahead_XX.npz：first，和 knobs_at 的各项前面多一维（第一个动作）——
    第二个动作的全部候选按“团此刻的中心 + 这个位移”算的旋钮。候选相对长轴的方向仍按相机此刻看到的长轴定。"""
    task, offer, choices, _, at = knob_maker(site_json, task_dir)
    asked = Path(task_dir) / "steps" / f"ahead_{offer['step']:02d}.json"
    ask = json.loads(asked.read_text())
    moving, turn = transports_done(task, choices)
    seen_deg = 90.0 - np.degrees(offer["exact"]["long_axis_rad"]) if "exact" in offer else None   # 相机此刻看到的朝向（exact_of 的反算）
    made = [at(move_um, offer["zero_pair"], turn + (offer["numbers"][first] in moving), ahead_um, seen_deg)
            for first, move_um, ahead_um in zip(ask["first"], ask["move_um"], ask.get("ahead_um") or [None] * len(ask["first"]))]
    np.savez_compressed(asked.with_suffix(".npz"), first=np.array(ask["first"]), **{name: np.array([one[name] for one in made]) for name in made[0]})


def knobs(site_json, task_dir):
    """仿真器的环境：规划器搜索时（见本文件末尾“先全局规划”）给它算旋钮，一直开着，标准输入关了才退出。标准输入每来一行（一个
    JSON：out = 结果写到哪个 .npz 文件；ask = 一批预测的状态，每个有 move_um 预测的团心相对此刻挪了多少（沿、横，微米）、angle_deg
    三份模型平均的朝向、angles_deg 三份各自的朝向、turn 到这个状态为止做过几次搬运的动作），就给每个状态按它的团心和平均朝向把全部
    候选的旋钮算一遍，写进 out：knobs_at 的各项前面多一维（状态），另有 zero_pair（状态）按平均朝向定的 0° 的那一对喇叭、
    zero_pair_models（状态 × 模型）按各份的朝向定的；写完往标准输出写一行 KNOBS_DONE。"""
    axes, at = knob_maker(site_json, task_dir)[3:]
    for line in sys.stdin:
        ask = json.loads(line)
        zero = [zero_pair_at(axes, one["angle_deg"]) for one in ask["ask"]]
        made = [at(one["move_um"], pair, one["turn"], None, one["angle_deg"]) for one, pair in zip(ask["ask"], zero)]
        np.savez(ask["out"], zero_pair=np.array(zero), zero_pair_models=np.array([[zero_pair_at(axes, angle) for angle in one["angles_deg"]] for one in ask["ask"]]),
                 **{name: np.array([one[name] for one in made]) for name in made[0]})
        print(KNOBS_DONE, flush=True)


def largest_now(rows, step):
    """第 step 步开始时画面里最大的团在样本 rows 里的行号（它是那条样本一步以后的第 0 个团）：还没走过一步时，下一步的声阱对着的就是它；
    画面里有碎块时，它不一定是上一步开始时最大的那个团变来的。"""
    mine = np.flatnonzero(rows["step"] == step - 1)
    return int(mine[np.where(rows["after_mask"][mine, 0], rows["after"][mine, 0, 2], 0.0).argmax()])


def ratio_of(numbers):
    """样本里一个团的 8 个数 → ln(长 ÷ 宽)。"""
    return float(np.log(numbers[3] / numbers[4]))


def gains_after(history, gain, used):
    """把走过的各步重放一遍，得到此刻的三个幅度系数 {line, point, move}（见本文件开头）。used 为假（不带幅度系数的控制器）时一直是
    gain.start。history：HISTORY.json 的各项，只用已经有结果（seen）、挑的不是全关的那几步。"""
    now = dict(line=gain["start"], point=gain["start"], move=gain["start"])
    for one in history if used else []:
        if "seen" not in one or one["candidate"] is None:
            continue
        said, seen = one["said"], one["seen"]
        if abs(said["shape_ln"]) >= gain["shape_min_ln"]:
            now[one["trap_family"]] = float(np.clip((1 - gain["mix"]) * now[one["trap_family"]] + gain["mix"] * seen["shape_ln"] / said["shape_ln"],
                                                    gain["min"], gain["max"]))
        length = float(np.hypot(*said["move_um"]))
        if length >= gain["move_min_um"]:
            along = float(np.dot(seen["move_um"], said["move_um"])) / length**2
            now["move"] = float(np.clip((1 - gain["mix"]) * now["move"] + gain["mix"] * along, gain["min"], gain["max"]))
    return now


def cost_of(ratio_ln, place_um, goal, cost):
    """离目标（或者路标）的代价（见本文件开头）：goal 里有形状时带形状那一项，有位置时带位置那一项。"""
    total = 0.0
    if "ratio_ln" in goal:
        total += ((ratio_ln - goal["ratio_ln"]) / cost["ratio_ln"]) ** 2
    if "along_um" in goal:
        total += (np.hypot(place_um[0] - goal["along_um"], place_um[1] - goal["across_um"]) / cost["position_um"]) ** 2
    return float(total)


def first_inputs(model_cfg, tones_Hz, rows, last, made, now, free_um=(0.0, 0.0), follows=False, wall=None):
    """一份模型对每个候选的头一步的那一批输入：主要的团是此刻的团（now，8 个数），没有近邻；“上一步挪了多少”和上一步的旋钮取自
    上一步的那条样本（rows 的第 last 行）；这一步的旋钮是 made（OFFER.npz）里各个候选的。free_um：自由漂移（沿、横，微米/步；
    见本文件末尾），不给 = 0；没有这项输入的模型不读它。follows：helmet 是不是跟着团走（helmet_follows）——跟着走时另带 aim_um
    （这一步 helmet 的对准点 = 团此刻的中心），模型的声场公式层算的是团相对 helmet 的位置上的声场（model/net.py 的 helmet_place）；
    规划器的搜索（searched）没有接这一项。wall：交给模型的通道壁修正的强弱（wall_strength）；不给 = 这条运行自己的（样本里记的）。"""
    import torch

    from ..model import clumps, data

    count = len(made["tone_Hz"])
    before = np.zeros((count, rows["before"].shape[1], 8), np.float32)
    before[:, 0] = now
    mask = np.zeros(before.shape[:2], bool)
    mask[:, 0] = True
    gone = np.zeros((count, rows["before"].shape[1], 2), np.float32)
    gone[:, 0] = now[:2] - rows["before"][last, 0, :2]                # 上一步挪了多少
    repeat = lambda values: np.repeat(np.asarray(values)[None], count, axis=0)
    return dict(
        **(dict(aim_um=torch.as_tensor(repeat(now[:2]).astype(np.float32))) if follows else {}),
        before_inside=clumps.to_inside(torch.as_tensor(before)), before_move=torch.as_tensor(gone), before_has_move=torch.as_tensor(mask),
        before_mask=torch.as_tensor(mask), tone=torch.as_tensor(data.tone_index(made["tone_Hz"], tones_Hz)),
        knobs=torch.as_tensor(data.knob_numbers(made["tone_Hz"], made["duration_s"], made["strength"], made["timing_rad"], model_cfg)),
        last_tone=torch.as_tensor(data.tone_index(repeat(rows["tone_Hz"][last]), tones_Hz)),
        last_knobs=torch.as_tensor(data.knob_numbers(repeat(rows["tone_Hz"][last]), repeat(rows["duration_s"][last]), repeat(rows["strength"][last]),
                                                     repeat(rows["timing_rad"][last]), model_cfg)),
        has_history=torch.ones(count, dtype=torch.bool), wall=torch.full((count,), float(rows["wall_strength"][last] if wall is None else wall)),
        held_steps=torch.zeros(count), free_drift=torch.tensor(free_um, dtype=torch.float32).expand(count, before.shape[1], 2).contiguous())


def predicted(cfg, rows, last, made, now):
    """模型对每个候选推一步（几个种子平均）：返回（每个候选的形状变化 Δln(长 ÷ 宽)（候选）, 位移（候选 × 2：沿、横，微米）,
    每个种子都答得出团的候选（真假））。rows：SAMPLES.npz；last：上一步的那条样本的行号；made：OFFER.npz；now：主要的团此刻的 8 个数。"""
    import torch

    from ..model.net import answered
    from ..model.shape_net import load_model

    count = len(made["tone_Hz"])
    shape, move, good = [], [], np.ones(count, bool)
    for model_dir in cfg["model_dirs"]:
        model, model_cfg, tones_Hz = load_model(HERE / model_dir, field_discs(cfg))
        torch.set_num_threads(model_cfg["training"]["threads"])
        x = first_inputs(model_cfg, np.asarray(tones_Hz, float), rows, last, made, now, follows=helmet_follows(cfg))
        with torch.no_grad():
            out = model(x)
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        said = out["inside"][torch.arange(count), best].numpy()
        good &= present.any(1).numpy()
        shape.append(said[:, 3] - said[:, 4] - ratio_of(now))
        move.append(said[:, :2] - now[:2])
    return np.mean(shape, axis=0), np.mean(move, axis=0), good


def rolled(cfg, rows, last, made, now, steps, free_um=(0.0, 0.0)):
    """每份模型把每个候选连着推完它的几步（见本文件开头“一条界线”）。steps（候选）：各个候选一共几步（1 + OFFER.json 里它的 follow 的
    长度）；free_um：自由漂移（同 first_inputs）；别的参数同 predicted。返回 dict（模型 = cfg.model_dirs 的顺序）：
    ratio_ln   （模型 × 候选）动作做完以后的 ln(长 ÷ 宽)
    place_um   （模型 × 候选 × 2：沿、横）动作做完以后的位置
    failure    （模型 × 候选 × 最多几步）每一步“会失败”的把握；这个候选没有的步是 0；答不出团的那一步和它以后的各步是 1
    answered   （模型 × 候选）每一步都答得出团"""
    import torch

    from ..model.shape_net import load_model

    steps = np.asarray(steps)
    made_all = dict(ratio_ln=[], place_um=[], failure=[], answered=[])
    for model_dir in cfg["model_dirs"]:
        model, model_cfg, tones_Hz = load_model(HERE / model_dir, field_discs(cfg))
        torch.set_num_threads(model_cfg["training"]["threads"])
        tones_Hz = np.asarray(tones_Hz, float)
        one = rolled_on(model, model_cfg, tones_Hz, first_inputs(model_cfg, tones_Hz, rows, last, made, now, free_um, helmet_follows(cfg)), made, steps)
        for name, value in zip(made_all, one):
            made_all[name].append(value)
    return {name: np.array(value) for name, value in made_all.items()}


def rolled_on(model, model_cfg, tones_Hz, x, made, steps, onward=False):
    """一份模型从头一步的输入 x 出发，把每个候选连着推完它的几步：头一步以后，模型从自己上一步的答案出发接着推（check.own_main_start）。
    rolled 对每份模型用它（x = first_inputs：从相机看到的此刻出发）；规划器的搜索也用它（x = 上一个预测状态带着的各项 CARRIED +
    这个候选头一步的 tone、knobs）。x 一行一个候选；made、steps 同 rolled。返回 (ratio_ln, place_um, failure, answered, left)：前四样 =
    rolled 的各项里这一份模型的；left：onward 为真时是每个候选做完以后接着往下推要带着的东西（dict，一行一个候选）—— CARRIED 的各项
    （主要的团 = 模型自己的答案，last_tone、last_knobs = 这个候选最后一步的旋钮）和 turn（模型答的朝向的那两个数，clumps.to_inside 的
    第 6、7 个），不要时是 None。"""
    import torch

    from ..model import check, data
    from ..model.net import answered

    count, longest = len(steps), int(steps.max())
    ratio, place = np.zeros(count), np.zeros((count, 2))
    failure, good = np.zeros((count, longest)), np.ones(count, bool)
    keep = np.arange(count)                                       # 还有这一步的候选
    left = {} if onward else None
    for k in range(longest):
        if k:
            more = steps[keep] > k
            tone, duration, strength, timing = (made["follow_" + name][keep[more], k - 1] for name in ("tone_Hz", "duration_s", "strength", "timing_rad"))
            start = check.own_main_start({name: out[name][more] for name in ("inside", "reference")}, present[more],
                                         {name: x[name][more] for name in ("before_inside", "before_mask", "before_move", "before_has_move")}, x)
            x = dict(start, tone=torch.as_tensor(data.tone_index(tone, tones_Hz)),
                     knobs=torch.as_tensor(data.knob_numbers(tone, duration, strength, timing, model_cfg)),
                     last_tone=x["tone"][more], last_knobs=x["knobs"][more], has_history=x["has_history"][more], wall=x["wall"][more],
                     held_steps=x["held_steps"][more], free_drift=x["free_drift"][more],
                     **(dict(aim_um=start["before_inside"][:, 0, :2].clone()) if "aim_um" in x else {}))   # helmet 跟着走：下一步对准模型自己答的位置
            keep = keep[more]
        with torch.no_grad():
            out = model(x)
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        said = out["inside"][torch.arange(len(keep)), best].numpy()
        good[keep] &= present.any(1).numpy()
        failure[keep, k] = np.where(good[keep], out["failure"].sigmoid().numpy(), 1.0)
        ratio[keep], place[keep] = said[:, 3] - said[:, 4], said[:, :2]
        if onward:                                                # 这一步是最后一步的候选：留下接着推要带着的东西
            over = steps[keep] == k + 1
            ends = dict(check.own_main_start({name: out[name][over] for name in ("inside", "reference")}, present[over],
                                             {name: x[name][over] for name in ("before_inside", "before_mask", "before_move", "before_has_move")}, x),
                        last_tone=x["tone"][over], last_knobs=x["knobs"][over], has_history=x["has_history"][over], wall=x["wall"][over],
                        held_steps=x["held_steps"][over], free_drift=x["free_drift"][over], turn=torch.as_tensor(said[over][:, 5:7]))
            for name, value in ends.items():
                left.setdefault(name, torch.zeros((count, *value.shape[1:]), dtype=value.dtype))[keep[over]] = value
    return ratio, place, failure, good, left


def offer_swirl(cfg, made, now, steps):
    """一份候选里每个候选每一步的声场在团此刻的中心（now 的头两个数：相机看到的团心；helmet 跟着团走时是 helmet 的对准点）处的
    漩涡数：一列，每个候选一列数（它的几步）。
    用 cfg.model_dirs 头一份模型的声场公式层（model/field.py 的 swirl）。"""
    import torch

    from ..model.shape_net import load_model

    field = load_model(HERE / cfg["model_dirs"][0], field_discs(cfg))[0].base.field
    tone, drive, owner = [made["tone_Hz"]], [made["strength"] * np.exp(1j * made["timing_rad"])], [np.arange(len(steps))]
    for c, count in enumerate(steps):                             # 头一步以后的各步，接在全部候选的头一步后面
        tone.append(made["follow_tone_Hz"][c, :count - 1])
        drive.append(made["follow_strength"][c, :count - 1] * np.exp(1j * made["follow_timing_rad"][c, :count - 1]))
        owner.append(np.full(count - 1, c))
    tone, drive, owner = np.concatenate(tone), np.concatenate(drive), np.concatenate(owner)
    here = np.repeat(np.asarray(now[None, :2], float), len(tone), axis=0) * (not helmet_follows(cfg))   # helmet 跟着团走时团心就在对准点上
    swirl = field.swirl(torch.as_tensor(tone), torch.as_tensor(drive), torch.as_tensor(here)).numpy()
    return [swirl[owner == c].tolist() for c in range(len(steps))]


def spread_of(ratio_ln, place_um, cost):
    """几份模型的答案散开的程度（候选）：各份答案到它们的平均的距离²（按 cost_of 的两个除数）的平均。ratio_ln（模型 × 候选）、
    place_um（模型 × 候选 × 2）。带位置的目标下，各份的距离²的平均 = 平均答案的距离² + 这个数。"""
    return ((((ratio_ln - ratio_ln.mean(0)) / cost["ratio_ln"]) ** 2).mean(0)
            + ((np.linalg.norm(place_um - place_um.mean(0), axis=-1) / cost["position_um"]) ** 2).mean(0))


def failure_of(answers):
    """每个候选失败的把握（见本文件开头的 p）：返回（p（候选）, 每一步三份模型的把握的平均（候选 × 步））。answers = rolled 的结果。"""
    by_step = answers["failure"].mean(0)
    return 1 - np.prod(1 - by_step, axis=1), by_step


def weighed(answers, goal, cost):
    """每个候选的 p 和 D（见本文件开头“一条界线”）：answers = rolled 的结果。返回 dict：failure（候选）p；failure_by_step（候选 × 步）
    每一步三份模型的把握的平均；distance（候选）D = 答得出团的几份模型各自的距离²的平均，没有一份答得出的是 None。"""
    p, by_step = failure_of(answers)
    distance = []
    for c in range(len(p)):
        mine = np.flatnonzero(answers["answered"][:, c])
        distance.append(float(np.mean([cost_of(answers["ratio_ln"][m, c], answers["place_um"][m, c], goal, cost) for m in mine])) if len(mine) else None)
    return dict(failure=p.tolist(), failure_by_step=by_step.tolist(), distance=distance)


def looked_ahead(cfg, rows, last, made, now, steps, first, later, goal, left_out, room=None):
    """多看一个动作（见本文件末尾 plan.depth）：first 里的每个候选 a 后面接上每个候选 b，每份模型把这一串连着推完（rolled）。
    made：OFFER.npz（各个候选按团此刻的中心算的旋钮；a 用它）；steps（候选）：各个候选一共几步；first：留下的各个 a 在候选里的位置；
    later：steps/ahead_XX.npz（b 的旋钮，按 a 做完以后预测的团心算的，第一维是 first 里的第几个）；left_out（候选）：不参加的候选，
    也不当第二个动作；room：任务还剩几步，给了数时 a 和 b 的步数加起来超过它的串不留（plan.score = running 时给），不给 = 不查。
    返回 dict，第一维都是 first 里的各个 a：
    distance   （a × b）每一串的 D（同 weighed：答得出团的几份模型各自的距离²的平均），没有一份答得出的是 None
    failure    （a × b）每一串的 p = 1 −（1 − 各步的把握）连乘
    best       （a）留下的串（p 不超过 hazard_max、b 参加、有 D、装得下）里 D 最小的那个 b 在候选里的位置；一串也没留下是 None
    ratio_ln、place_um   （a × b）两个动作以后的 ln(长 ÷ 宽)、位置：答得出团的几份模型的平均（没有一份答得出的是 None）"""
    steps = np.asarray(steps)
    count, plates = len(steps), made["strength"].shape[1]
    a, b = np.repeat(np.asarray(first), count), np.tile(np.arange(count), len(first))   # 每一串的第一个、第二个动作
    which = np.repeat(np.arange(len(first)), count)                                    # 这一串的 a 是 first 里的第几个
    longest = int((steps[a] + steps[b]).max()) - 1
    chain = dict({name: made[name][a] for name in ("tone_Hz", "duration_s", "strength", "timing_rad")},
                 follow_tone_Hz=np.zeros((len(a), longest)), follow_duration_s=np.zeros((len(a), longest)),
                 follow_strength=np.zeros((len(a), longest, plates)), follow_timing_rad=np.zeros((len(a), longest, plates)))
    for n in range(len(a)):
        own = steps[a[n]] - 1                                     # a 头一步以后还有几步；后面接 b 的头一步和它接着走的几步
        for name in ("tone_Hz", "duration_s", "strength", "timing_rad"):
            chain["follow_" + name][n, :own] = made["follow_" + name][a[n], :own]
            chain["follow_" + name][n, own] = later[name][which[n], b[n]]
            chain["follow_" + name][n, own + 1:own + steps[b[n]]] = later["follow_" + name][which[n], b[n], :steps[b[n]] - 1]
    answers = rolled(cfg, rows, last, chain, now, steps[a] + steps[b])
    scored = weighed(answers, goal, cfg["cost"])
    square = lambda values: [list(values[k * count:(k + 1) * count]) for k in range(len(first))]
    distance, failure = square(scored["distance"]), square(scored["failure"])
    best = []
    for k in range(len(first)):
        kept = [c for c in range(count) if not left_out[c] and failure[k][c] <= cfg["hazard_max"] and distance[k][c] is not None
                and (room is None or steps[first[k]] + steps[c] <= room)]
        best.append(min(kept, key=lambda c: distance[k][c], default=None))
    mean = lambda values: square([values[answers["answered"][:, n], n].mean(0).tolist() if answers["answered"][:, n].any() else None for n in range(len(a))])
    return dict(distance=distance, failure=failure, best=best, ratio_ln=mean(answers["ratio_ln"]), place_um=mean(answers["place_um"]))


def reached_by(kind, kinds, goal, ratio_ln, place_um):
    """一个状态算不算到了任务的目标（见本文件开头的两个任务）。kind：shape 或 move；kinds：配置的 tasks 里这种任务的那几个数。"""
    if kind == "shape":
        return abs(ratio_ln - goal["ratio_ln"]) <= kinds["tolerance_ln"]
    away = float(np.hypot(place_um[0] - goal["along_um"], place_um[1] - goal["across_um"]))
    return away <= kinds["tolerance_um"] and abs(ratio_ln - goal["ratio_ln"]) <= kinds["shape_tolerance_ln"]


def waypoints_of(cfg, task):
    """这条任务的路标表（见本文件末尾“规划只出状态”）：按次序的一列路标，最后一个总是任务的目标。每个路标是 dict：管位置时有 along_um、
    across_um，管形状时有 ratio_ln；另有两个容差 tolerance_um、tolerance_ln 和 hold（保持）。任务目标以前的各个路标取配置的
    plan.waypoints 里这种任务的那一列，没写就是默认的 WAYPOINTS；数写 "goal" = 任务目标的那个数，容差不写 = 任务的容差。"""
    goal, kinds = task["goal"], cfg["tasks"][task["kind"]]
    slack = dict(tolerance_um=cfg["tasks"]["move"]["tolerance_um"], tolerance_ln=kinds["tolerance_ln" if task["kind"] == "shape" else "shape_tolerance_ln"])
    final = dict({name: "goal" for name in ("along_um", "across_um", "ratio_ln") if name in goal}, hold=False)
    table = []
    for one in [*cfg["plan"].get("waypoints", {}).get(task["kind"], WAYPOINTS[task["kind"]]), final]:
        aimed = {name: goal[name] if one[name] == "goal" else one[name] for name in ("along_um", "across_um", "ratio_ln") if name in one}
        table.append(dict(aimed, **{name: one.get(name, slack[name]) for name in slack}, hold=one["hold"]))
    return table


def at_waypoint(one, ratio_ln, place_um):
    """一个状态算不算到了路标 one：它管的量都在容差里。"""
    near = "along_um" not in one or float(np.hypot(place_um[0] - one["along_um"], place_um[1] - one["across_um"])) <= one["tolerance_um"]
    return bool(near and ("ratio_ln" not in one or abs(ratio_ln - one["ratio_ln"]) <= one["tolerance_ln"]))


def walked_to(table, pointer, ratio_ln, place_um):
    """走表（见本文件末尾“规划只出状态”）：团此刻的状态下，返回（指针, 当前路标在表里排第几个），都从 0 数。pointer：上一次决策定下的
    指针（任务开始时是 0）。指针指的路标到了就往下挪到第一个还没到的，没有就指最后一个，只往下不往回；当前路标 = 指针前面带保持、
    此刻不满足的头一个路标，没有这样的就是指针指的那个。"""
    while pointer < len(table) - 1 and at_waypoint(table[pointer], ratio_ln, place_um):
        pointer += 1
    broken = [k for k in range(pointer) if table[k]["hold"] and not at_waypoint(table[k], ratio_ln, place_um)]
    return pointer, broken[0] if broken else pointer


def waypoint_at(cfg, task, history, ratio_ln, place_um):
    """model 这种控制器此刻的当前路标（不规划，或者照路标表走：plan.global = two_stage）：返回（当前路标, 它在表里排第几个, 指针）。
    不规划时当前路标就是任务的目标，后两样是 None。history：已经做过的各次决策（HISTORY.json 的各项，指针记在每一项的 pointer）。
    control 挑动作、simulate 定搬运的提前量都用它。"""
    if cfg.get("plan", {}).get("global", "none") == "none":
        return task["goal"], None, None
    table = waypoints_of(cfg, task)
    pointer, which = walked_to(table, history[-1]["pointer"] if history else 0, ratio_ln, place_um)
    return table[which], which, pointer


def aims_of(channel_rad):
    """通道朝 channel_rad 时搬运的四个候选的对准方向（4 × 2，沿、横；俯视的固定坐标）：AIMS 跟着通道从竖通道转过去。通道就是竖通道
    时是 AIMS 本身。"""
    turn = channel_rad - CHANNEL_RAD
    return AIMS @ np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])


def leads_to(transport, aim, place_um, channel_rad=CHANNEL_RAD):
    """搬运的四个候选各自的提前量（微米；见本文件末尾“规划只出状态”的 transport.ahead_min_um）。aim：当前路标；place_um：团心（沿、横）；
    channel_rad：通道朝哪（定四个候选的搬运方向，aims_of；不给 = 芯片的竖通道）。
    路标管位置时，d =（路标的位置 − 团心）在这个候选的搬运方向上的分量：d 大于 0，提前量 = d，限制在 transport.ahead_min_um 到
    transport.ahead_um 之间；d 不大于 0、或者路标不管位置，提前量 = transport.ahead_um。"""
    if "along_um" not in aim:
        return [transport["ahead_um"]] * len(AIMS)
    left = aims_of(channel_rad) @ np.array([aim["along_um"] - place_um[0], aim["across_um"] - place_um[1]])
    return [float(np.clip(d, transport["ahead_min_um"], transport["ahead_um"])) if d > 0 else transport["ahead_um"] for d in left]


def free_drift_now(history):
    """这一次决策交给模型的自由漂移（见本文件末尾“自由漂移”）：最近一次做完的“全关”那一步里团心挪了多少。history：HISTORY.json 的
    各项（上一个动作的结果 seen 已经填上）。返回 {move_um: [沿, 横]（微米/步）, measured_at_step: 那一步的步号, age_steps: 它做完以后
    又走了几步}；还没有做完的全关时 move_um、measured_at_step 是 None，age_steps 也是 None。"""
    walked = 0
    for one in reversed(history):
        if one["candidate"] is None and "seen" in one:
            return dict(move_um=one["seen"]["move_um"], measured_at_step=one["step"], age_steps=walked)
        walked += one["steps"]
    return dict(move_um=None, measured_at_step=None, age_steps=None)


def drift_after(drift_um, mix, moved_um, said_um, steps):
    """漂移量 b 在一个动作做完以后的新值（见本文件末尾“漂移量”）：差 = 相机看到的位移 moved_um − 模型原本说的位移 said_um（不带 b；
    全关的步是 0），b ← b + mix ×（差 ÷ 这个动作的步数 − b）。位移、b 都是（沿、横）两个数，微米；b 是每步多少微米。"""
    drift, gap = np.asarray(drift_um, float), np.asarray(moved_um, float) - np.asarray(said_um, float)
    return (drift + mix * (gap / steps - drift)).tolist()


def drift_now(drift, history, rows, step, place_um):
    """这一次决策用的漂移量 b（沿、横，微米/步；见本文件末尾“漂移量”）。任务的头一次决策是初值 drift.expected_um（不写 = 0、0）；
    以后是上一次决策的 b（history 最后一项的 drift_um）照上一个动作的结果更新一次（drift_after）：相机看到的位移 = 团此刻的位置
    place_um − 那个动作开始时的位置（样本 rows 里它头一步的那一行），模型原本说的位移 = 那一项的 said.move_um，全关的步是 0。
    任务量着自由漂移时（history 的各项有 free_drift，见本文件末尾）：全关的步“模型原本说的位移”是当时用的自由漂移；量自由漂移的
    那一步（free_drift.move_um 是 null）b 不变。drift：任务的 drift 一节；step：下一步的步号。"""
    if not history:
        return [float(value) for value in drift.get("expected_um", (0.0, 0.0))]
    last = history[-1]
    free = last.get("free_drift", dict(move_um=(0.0, 0.0)))["move_um"]
    if free is None:
        return last["drift_um"]
    first = int(np.flatnonzero((rows["step"] == step - last["steps"]) & (rows["clump"] == 0))[0])
    said = last["said"]["move_um"] if "said" in last else free
    return drift_after(last["drift_um"], drift["mix"], np.asarray(place_um) - rows["before"][first, 0, :2], said, last["steps"])


def aimed_at(aim, drift_um, steps):
    """声阱瞄的位置（见本文件末尾“漂移量”）：路标 aim 的一份拷贝，位置换成“路标的位置 − 漂移量 b × 这个候选的步数”。"""
    return dict(aim, along_um=aim["along_um"] - drift_um[0] * steps, across_um=aim["across_um"] - drift_um[1] * steps)


def held_at(transport, aim, place_um, capped=False, channel_rad=CHANNEL_RAD):
    """保持用的候选的零线／对准点过哪里（fork_states.candidates 的 held_at）：瞄的位置 aim（aimed_at 给的）离团心 place_um
    不超过 transport.ahead_um 时是 [离团心多远（微米）, 朝哪边（从“横跨往右”起逆时针的角度，弧度；π/2 = 沿通道往前）]；
    超过时：capped 为假是 None，照旧过团心；为真（积分控制）是从团心朝它 transport.ahead_um 远的地方，不退回过团心。
    channel_rad：通道朝哪（不给 = 芯片的竖通道）；“朝哪边”是相对它说的，aim、place_um 都在俯视的固定坐标里。"""
    away = np.array([aim["along_um"] - place_um[0], aim["across_um"] - place_um[1]])
    far = float(np.hypot(*away))
    if far > transport["ahead_um"] and not capped:
        return None
    return [min(far, transport["ahead_um"]), float(np.arctan2(away[0], away[1]) - (channel_rad - CHANNEL_RAD))]


def zero_line_normal(trap, axes):
    """线形声阱零线的法向（单位向量，沿、横）：长条的坑只在这个方向上拉得动团。trap：这个声阱交给 designed.clean_hold 的几个数——
    带 zero_line_rad（按需要求解时零线朝哪，水平面里从 +x 起逆时针的角度；x 横跨通道、y 沿通道）时垂直于它，否则是这一对喇叭的
    连线方向（axes：pairs.pair_axes 给的各对喇叭的连线，横、沿）。"""
    if "zero_line_rad" in trap:
        return np.array([np.cos(trap["zero_line_rad"]), -np.sin(trap["zero_line_rad"])])
    return np.array(axes[trap["trap_pair"]], float)[::-1]


def integral_now(drift, transport, history, trap, axes, aim, place_um):
    """这一次决策用的偏移量 c（沿、横，微米；见本文件末尾“积分控制”）。任务的头一次决策是（0, 0）；以后是上一次决策的 c（history
    最后一项的 integral_um），下面三条都成立时累加一次，否则不变：刚做完的动作是 drift.held 里的候选（三对的长条坑）、当前路标 aim
    管位置、团心 place_um 离它不超过 transport.ahead_um。累加：c ← c + drift.integral.gain ×（（团心 − 路标的位置）· n）× n，
    n = 那个坑零线的法向（zero_line_normal；trap：刚做完的那个声阱，axes 同它）；累加以后 c 的长度超过 transport.ahead_um 就缩回到
    它（抗饱和）。drift：任务的 drift 一节。"""
    if not history:
        return [0.0, 0.0]
    offset = np.array(history[-1]["integral_um"], float)
    if history[-1]["candidate"] in drift["held"] and "along_um" in aim:
        away = np.array([place_um[0] - aim["along_um"], place_um[1] - aim["across_um"]])
        if np.hypot(*away) <= transport["ahead_um"]:
            normal = zero_line_normal(trap, axes)
            offset = offset + drift["integral"]["gain"] * (away @ normal) * normal
            length = float(np.hypot(*offset))
            if length > transport["ahead_um"]:
                offset = offset * (transport["ahead_um"] / length)
    return offset.tolist()


def followed(task_dir, step, history, state, tolerance_um, tolerance_ln):
    """第二版规划器的规划走到哪儿了（见本文件末尾“先全局规划”）：返回（最新的一份规划，plans/plan_XX.json 的内容，还没有就是 None,
    这份规划下已经做过几次决策, 要重新规划的原因的一列（空 = 不用））。这里查三条：还没有规划、实际状态 state 和上一个路标差得超过
    容差（位置 tolerance_um、形状 tolerance_ln）、路标用完了；第四条（没有候选比“全关”更近）要打了分才知道，control 查。
    最新的一份就是这一步排的（上一次挑到一半断了）时不再查。"""
    routes = sorted((Path(task_dir) / "plans").glob("plan_*.json"))
    if not routes:
        return None, 0, ["no plan yet"]
    route = json.loads(routes[-1].read_text())
    done = sum(one.get("plan") == route["index"] for one in history)
    why = []
    if route["step"] != step:
        if 0 < done <= len(route["waypoints"]):
            before = route["waypoints"][done - 1]
            if (np.hypot(state["along_um"] - before["along_um"], state["across_um"] - before["across_um"]) > tolerance_um
                    or abs(state["ratio_ln"] - before["ratio_ln"]) > tolerance_ln):
                why.append("off the last waypoint")
        if done >= len(route["waypoints"]):
            why.append("waypoints used up")
    return route, done, why


def some_nearer(cfg, answers, aim, ratio_ln, place_um, left_out):
    """有没有候选比“全关”离路标 aim 更近：参加的候选（p 不超过 hazard_max、不在 left_out 里）里有 D 小于此刻的距离² 的。
    answers = rolled 的结果；ratio_ln、place_um：团此刻的形状和位置。"""
    scored = weighed(answers, aim, cfg["cost"])
    stay = cost_of(ratio_ln, place_um, aim, cfg["cost"])
    return any(p <= cfg["hazard_max"] and not out and distance < stay for p, out, distance in zip(scored["failure"], left_out, scored["distance"]))


def searched(cfg, site_json, task_dir, task, offer, rows, last, made, now, walked, left_out):
    """第二版规划器：用模型做图搜索，从团此刻的状态排一份规划（见本文件末尾“先全局规划”）。返回 plans/plan_XX.json 里 start 起的各项
    （step、index、why 由 control 加）。offer、made：这一步的候选（OFFER.json、OFFER.npz）；rows、last、now 同 rolled；walked：任务已经
    走了几步；left_out（候选）：不参加的候选（candidates.allowed 以外的），不展开。要用仿真器那一侧的 knobs，所以要 site_json。"""
    import torch

    from ..model import data
    from ..model.shape_net import load_model

    begin = time.perf_counter()
    task_dir, how, goal, kinds = Path(task_dir), cfg["plan"], task["goal"], cfg["tasks"][task["kind"]]
    numbers, lengths = offer["numbers"], np.array([1 + len(rest) for rest in offer["follow"]])
    count, left_steps = len(numbers), goal["steps"] - walked
    moving, turned = transports_done(task, choices_of(task_dir)[0])
    loaded = [load_model(HERE / model_dir, field_discs(cfg)) for model_dir in cfg["model_dirs"]]
    torch.set_num_threads(loaded[0][1]["training"]["threads"])

    # 每个找到的状态一项，第 0 个是起点：三份模型平均的形状和位置、从哪个状态经哪个候选来的、到它为止的步数、做过几次搬运、
    # 到它的那个动作的 p、平均的朝向和三份各自的朝向（度）；carried：每份模型接着往下推要带着的各项（状态 × …）
    ratio, place = [ratio_of(now)], [np.array(now[:2], float)]
    parent, action, steps, turns, chance, angle, angles = [0], [None], [0], [turned], [0.0], [None], [None]
    carried = []
    for _, model_cfg, tones_Hz in loaded:
        x = first_inputs(model_cfg, np.asarray(tones_Hz, float), rows, last, made, now)
        carried.append({name: x[name][:1] for name in CARRIED})
    cell_of = lambda shape, where: (int(np.floor(where[0] / how["cell_um"])), int(np.floor(where[1] / how["cell_um"])), int(np.floor(shape / how["cell_ln"])))
    cost = lambda k: cost_of(ratio[k], place[k], goal, cfg["cost"])
    least = lambda k: int(np.ceil(np.hypot(place[k][0] - goal["along_um"], place[k][1] - goal["across_um"]) / how["step_um"])) if "along_um" in goal else 0
    held, waiting, end = {cell_of(ratio[0], place[0]): 0}, {0: None}, None   # 每个格子里留着的状态；还没展开的状态（按找到的先后）；规划的终点
    counts = dict(expanded=0, merged=0, blocked=0, too_long=0, batches=0)
    asked, split, server, scratch = 0, 0, None, task_dir / "plans" / "knobs_batch.npz"
    while waiting:
        score = [steps[k] + least(k) for k in waiting]
        front = [k for k, value in zip(waiting, score) if value == min(score)]   # “已经用的步数 + 至少还要几步”最小的那一批
        there = [k for k in front if reached_by(task["kind"], kinds, goal, ratio[k], place[k])]
        if there:
            end = min(there, key=cost)
            break
        for k in front:
            del waiting[k]
        if front == [0]:                                          # 起点：候选就是这一步的 OFFER.npz
            knobs_now = made
        else:                                                     # 别的状态：请仿真器那一侧按预测的团心和朝向重算
            if server is None:
                python = json.loads(Path(site_json).read_text())["python"]["simulator"]
                server = subprocess.Popen([python, "-B", "-m", "worldmodel.planner.closed_loop", "knobs", site_json, str(task_dir)],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            ask = [dict(move_um=(place[k] - now[:2]).tolist(), angle_deg=angle[k], angles_deg=angles[k], turn=turns[k]) for k in front]
            server.stdin.write(json.dumps(dict(out=str(scratch), ask=ask)) + "\n")
            server.stdin.flush()
            for line in server.stdout:                            # 别的输出原样抄进日志，等到 KNOBS_DONE 那一行
                if line.strip() == KNOBS_DONE:
                    break
                print(line, end="")
            else:
                raise RuntimeError(f"{task['name']}：仿真器那一侧算旋钮的进程中途退出了")
            with np.load(scratch) as answer:
                knobs_now = {name: answer[name].reshape(len(front) * count, *answer[name].shape[2:]) for name in made}
                split += int((answer["zero_pair_models"] != answer["zero_pair"][:, None]).any(1).sum())
            asked += len(front)
        origin, each = np.repeat(front, count), np.tile(np.arange(count), len(front))   # 每一行：从哪个状态出发、接哪个候选
        answers, lefts = dict(ratio_ln=[], place_um=[], failure=[], answered=[]), []
        for (model, model_cfg, tones_Hz), kept in zip(loaded, carried):
            tones_Hz = np.asarray(tones_Hz, float)
            x = dict({name: kept[name][origin] for name in CARRIED}, tone=torch.as_tensor(data.tone_index(knobs_now["tone_Hz"], tones_Hz)),
                     knobs=torch.as_tensor(data.knob_numbers(knobs_now["tone_Hz"], knobs_now["duration_s"], knobs_now["strength"],
                                                             knobs_now["timing_rad"], model_cfg)))
            one = rolled_on(model, model_cfg, tones_Hz, x, knobs_now, lengths[each], onward=True)
            for name, value in zip(answers, one):
                answers[name].append(value)
            lefts.append(one[4])
        answers = {name: np.array(value) for name, value in answers.items()}
        p = failure_of(answers)[0]
        shape, where = answers["ratio_ln"].mean(0), answers["place_um"].mean(0)
        turn = np.array([left["turn"].numpy() for left in lefts])                       # 模型 × 行 × 2：答的朝向的那两个数
        degrees = lambda both: float(np.degrees(np.arctan2(both[1], both[0])) / 2 % 180)
        kept_rows = []
        for n in range(len(each)):
            b, c = int(origin[n]), int(each[n])
            if left_out[c] or p[n] > cfg["hazard_max"] or not answers["answered"][:, n].all():
                counts["blocked"] += 1
                continue
            if steps[b] + lengths[c] > left_steps:
                counts["too_long"] += 1
                continue
            cell = cell_of(shape[n], where[n])
            old = held.get(cell)
            if old is not None and steps[old] <= steps[b] + lengths[c]:
                counts["merged"] += 1
                continue
            if old in waiting:                                    # 格子里原来那个步数更多、还没展开：丢掉它
                del waiting[old]
                counts["merged"] += 1
            held[cell] = waiting[len(ratio)] = len(ratio)
            kept_rows.append(n)
            ratio.append(float(shape[n])), place.append(where[n]), parent.append(b), action.append(c), steps.append(int(steps[b] + lengths[c]))
            turns.append(turns[b] + (numbers[c] in moving)), chance.append(float(p[n]))
            angle.append(degrees(turn[:, n].mean(0))), angles.append([degrees(one) for one in turn[:, n]])
        for kept, left in zip(carried, lefts):
            for name in CARRIED:
                kept[name] = torch.cat([kept[name], left[name][torch.as_tensor(kept_rows, dtype=torch.long)]])
        counts["expanded"] += len(front)
        counts["batches"] += 1
        if time.perf_counter() - begin > how["seconds_max"]:
            raise RuntimeError(f"{task['name']} 第 {offer['step']} 步：一份规划用了超过 {how['seconds_max']} 秒，停下（已经展开 {counts['expanded']} 个状态，"
                               f"留着 {len(ratio)} 个，还没展开的 {len(waiting)} 个）")
    if server is not None:
        server.stdin.close()
        server.wait()
        scratch.unlink()
    arrived = end is not None
    if not arrived:                                               # 全部展开了还没有到达的：取找到的状态里离目标最近的
        end = min(range(len(ratio)), key=cost)
    chain = []
    while end:
        chain.insert(0, end)
        end = parent[end]
    return dict(start=dict(ratio_ln=ratio[0], along_um=float(place[0][0]), across_um=float(place[0][1]), steps_left=left_steps), **counts, found=len(ratio),
                orientation=dict(states=asked, models_disagree=split), arrived=arrived, seconds=time.perf_counter() - begin,
                actions=[numbers[action[k]] for k in chain], steps=steps[chain[-1]] if chain else 0,
                waypoints=[dict(along_um=float(place[k][0]), across_um=float(place[k][1]), ratio_ln=ratio[k], steps=steps[k], failure=chance[k]) for k in chain])


def by_hand(cfg, task, ratio_ln, place_um):
    """手工规则挑的候选号（见本文件开头）。"""
    hand, goal = cfg["hand"], task["goal"]

    def shape_rule():
        gap = goal["ratio_ln"] - ratio_ln
        weak = abs(gap) < hand["strong_gap_ln"]
        return (hand["longer"] if gap > 0 else hand["rounder"])[int(weak)]

    if task["kind"] == "shape":
        return shape_rule()
    away = np.array([goal["along_um"] - place_um[0], goal["across_um"] - place_um[1]])
    if np.hypot(*away) > cfg["tasks"]["move"]["tolerance_um"]:
        return cfg["candidates"]["move"][int((AIMS @ away).argmax())]
    return shape_rule()


def control(config_json, task_dir, site_json=None):
    """带 PyTorch 的环境：读样本，看上一步的结果，结束这条任务（写 RESULT.json）或者挑下一步（写 steps/choice_XX.json）。
    site_json：只有第二版规划器（plan.global = search）要，它排规划时要启动仿真器那一侧的 knobs。"""
    from ..model.data import step_flags

    cfg, task_dir = json.loads(Path(config_json).read_text()), Path(task_dir)
    task, offer = json.loads((task_dir / "TASK.json").read_text()), json.loads((task_dir / "OFFER.json").read_text())
    rows, made = dict(np.load(task_dir / "SAMPLES.npz")), dict(np.load(task_dir / "OFFER.npz"))
    history = json.loads((task_dir / "HISTORY.json").read_text()) if (task_dir / "HISTORY.json").is_file() else []
    step, goal, kinds = offer["step"], task["goal"], cfg["tasks"][task["kind"]]
    mode = cfg.get("plan", {}).get("global", "none") if task["controller"] in LIKE_MODEL else "none"   # 用哪一版全局规划（见本文件末尾）
    planned = {}                                                  # 有全局规划时 RESULT.json 里多记的一项：一共排了几份规划
    if mode != "none":
        planned = dict(plans=1 if mode == "two_stage" else len(list((task_dir / "plans").glob("plan_*.json"))))
    if history and history[-1]["step"] == step:                   # 上一次在这一步挑完还没写下选择就断了：重挑
        history.pop()
    if offer.get("run_ended"):                                    # 上一步没算完仿真的运行就结束了（团被甩到有壁那一段的尽头、粒子离了场等）
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=False, ended="simulation ended: " + offer["run_ended"], steps=sum(one.get("steps", 1) for one in history), state=None, goal=goal,
                      gains=gains_after(history, cfg["gain"], task["controller"] == "model_gain"), cost=None, **planned, history=history)
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    walked = sum(one.get("steps", 1) for one in history)          # 已经走了几步
    if not ((rows["step"] == step - 1) & (rows["clump"] == 0)).any():   # 连着几步的动作：头一步以后画面里就没有团了，后面的步没有对准的团
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=False, ended="event: no cluster in view during the action", steps=walked, state=None, goal=goal,
                      gains=gains_after(history, cfg["gain"], task["controller"] == "model_gain"), cost=None, **planned, history=history)
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    last = int(np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))[0])   # 上一步的声阱对着的团（那一步开始时画面里最大的）
    if not history:                                               # 还没走过一步
        last = largest_now(rows, step)
    every = step_flags(rows, cfg["unseen_max"], cfg.get("split_max"))
    flags = {name: bool(values[last]) for name, values in every.items()}
    now = rows["after"][last, 0]
    ended = None
    split = {}                                                    # 分裂的容差（见本文件末尾）：RESULT.json 里多记的两项
    if "split_max" in cfg:                                        # 所控制的团从任务第一步起累计掉出去的面积占比
        gone = lambda some: float(1 - np.prod(1 - every["split_share"][some]))
        split = dict(split_cumulative=gone(np.flatnonzero((rows["step"] >= task["fork_step"]) & (rows["clump"] == 0))), split_exceeded_by=None)
    if history:                                                   # 上一个动作的结果（一个动作可以是连着的几步）
        acted = [int(np.flatnonzero((rows["step"] == step - 1 - back) & (rows["clump"] == 0))[0]) for back in range(history[-1].get("steps", 1))][::-1]
        event = [name for name in ("split", "bubbles", "scattered") if any(every[name][row] for row in acted)]
        if split:
            history[-1].update(split_share=gone(acted), split_cumulative=split["split_cumulative"])
            if "split" in event:
                split["split_exceeded_by"] = "single step"
            elif split["split_cumulative"] > cfg["split_max"]:
                split["split_exceeded_by"] = "cumulative"
                event.insert(0, "split")
        jump = max((float(np.hypot(*(rows["after"][row, 0, :2] - rows["before"][row, 0, :2]))) for row in acted if every["still_there"][row]), default=0.0)
        if event:
            ended = "event: " + ", ".join(event)
        elif "flung_um" in cfg and jump > cfg["flung_um"]:
            ended = "flung"
        elif any(every["out"][row] for row in acted):
            ended = "out of view"
        if flags["still_there"]:
            before = rows["before"][acted[0], 0]
            history[-1]["seen"] = dict(shape_ln=ratio_of(now) - ratio_of(before), move_um=(now[:2] - before[:2]).tolist(),
                                       area_ratio=float(now[2] / before[2]))
    state = dict(ratio_ln=ratio_of(now), along_um=float(now[0]), across_um=float(now[1]), area_um2=float(now[2])) if flags["still_there"] else None
    place = None if state is None else (state["along_um"], state["across_um"])
    gains = gains_after(history, cfg["gain"], task["controller"] == "model_gain")
    reached = False
    mine, past, left, routed = task, history, goal["steps"] - walked, {}   # 这一次决策当成哪条任务、它自己的各次决策、它的步数上限里还剩几步
    if state is not None and "route" in task:                     # 连着走（planner/legs.py）：此刻在路线的哪一段，这一段当成一条任务
        at = legs.now(task, history, place)
        mine, past = legs.as_task(task, history, at)
        left, routed = at["goal"]["steps"] - at["walked"], dict(route=at["record"])
    if ended is None:
        reached = at["finished"] if routed else reached_by(task["kind"], kinds, goal, state["ratio_ln"], place)
        if reached and routed:
            ended = "route finished"
        elif reached and not goal.get("stay"):                    # 稳住的任务到了目标不结束（见本文件末尾）
            ended = "reached"
        elif left <= 0:
            ended = "steps used up"
        elif not offer["offers"]:
            ended = "no cluster to aim at"
    if ended is not None:
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=reached, ended=ended, steps=walked, state=state, goal=goal, gains=gains,
                      cost=None if state is None else cost_of(state["ratio_ln"], place, goal, cfg["cost"]), **split, **planned, **routed, history=history)
        (task_dir / "HISTORY.json").write_text(json.dumps(history, indent=1) + "\n")
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    family = lambda candidate: "line" if candidate in cfg["candidates"]["line"] else "point"
    numbers = offer.get("numbers") or list(range(len(offer["offers"])))          # 各个候选的候选号；pick 是它在这一列里的位置
    follow = offer.get("follow") or [[] for _ in numbers]
    permitted = cfg["candidates"].get("allowed")
    entry = dict(step=step, state=state, gains=gains, **routed)
    if helmet_follows(cfg):                                       # helmet 跟着团走（见本文件末尾）：这一次决策它对准的点
        entry["helmet_at_m"] = offer["centre_m"]
    if "lumen_top_above_um" in offer:                             # 进血管的任务：这一次决策时团心离管顶多远
        entry["lumen_top_above_um"] = offer["lumen_top_above_um"]
    swirling = {}                                                 # 压、搬两族里漩涡数过线的候选：候选号 → 它各步的漩涡数
    swirl_blocks = cfg["candidates"].get("swirl_blocks", False) and task["controller"] != "hand" and "hazard_max" in cfg   # 过线的只挡掉（见本文件末尾）
    if "swirl_max" in cfg["candidates"]:                          # 核一次这份候选的漩涡数（见本文件开头）
        offer["swirl"] = offer_swirl(cfg, made, now, [1 + len(rest) for rest in follow])
        (task_dir / "OFFER.json").write_text(json.dumps(offer, indent=1) + "\n")
        swirling = {number: values for number, values in zip(numbers, offer["swirl"])
                    if number in cfg["candidates"]["line"] and max(abs(value) for value in values) > cfg["candidates"]["swirl_max"]}
        if swirling and not swirl_blocks:
            raise ValueError(f"{task['name']} 第 {step} 步：压、搬两族的候选里有漩涡数超过 {cfg['candidates']['swirl_max']} 的：{swirling}")
    if task["controller"] == "hand":
        pick = numbers.index(by_hand(cfg, task, state["ratio_ln"], place))
    elif "hazard_max" in cfg:                                     # 一条界线（见本文件开头）
        lengths = [1 + len(rest) for rest in follow]
        free = free_drift_now(history) if "free_drift" in task else None          # 自由漂移（见本文件末尾）；None = 这条任务不量
        free_um = (0.0, 0.0) if free is None or free["move_um"] is None else free["move_um"]
        answers = rolled(cfg, rows, last, made, now, lengths, free_um)
        left_out = [permitted is not None and number not in permitted for number in numbers]   # 不在 candidates.allowed 里的不参加
        unfit = [out or length > left or number in swirling                                      # 再加上任务剩下的步数装不下的、漩涡数过线的：都不参加挑选
                 for out, length, number in zip(left_out, lengths, numbers)]
        aim, led = mine["goal"], {}                               # 当前路标（没有全局规划时就是任务的目标）；HISTORY.json 里多记的几项
        if mode == "two_stage":                                   # 照路标表走（见本文件末尾“规划只出状态”）
            aim, which, pointer = waypoint_at(cfg, mine, past, state["ratio_ln"], place)
            led = dict(waypoint=which, pointer=pointer, plan=0, replanned=False, replan_reason=None)
        elif mode == "search":
            spot = lambda one: {name: one[name] for name in ("along_um", "across_um", "ratio_ln")}
            route, which, why = followed(task_dir, step, history, state, cfg["tasks"]["move"]["tolerance_um"],
                                         kinds["tolerance_ln" if task["kind"] == "shape" else "shape_tolerance_ln"])
            if not why and route["step"] != step and not some_nearer(cfg, answers, spot(route["waypoints"][which]), state["ratio_ln"], place, unfit):
                why = ["no candidate nearer than all off"]
            if why:                                               # 从团此刻的状态重新排一份
                (task_dir / "plans").mkdir(exist_ok=True)
                route = dict(step=step, index=0 if route is None else route["index"] + 1, why=why,
                             **searched(cfg, site_json, task_dir, task, offer, rows, last, made, now, walked, left_out))
                (task_dir / "plans" / f"plan_{step:02d}.json").write_text(json.dumps(route, indent=1) + "\n")
                which = 0
            if route["waypoints"]:
                aim = spot(route["waypoints"][which])
            else:                                                 # 规划的终点就是起点：这一次对着任务的目标挑
                which = None
            led = dict(waypoint=which, plan=route["index"], replanned=route["step"] == step, replan_reason=route["why"] if route["step"] == step else None)
        if led:
            led["waypoint"] = dict(index=led["waypoint"], along_um=aim.get("along_um"), across_um=aim.get("across_um"), ratio_ln=aim.get("ratio_ln"))
        drift = offer.get("drift_um")                             # 漂移量 b（见本文件末尾）；simulate 出候选时算的，没有这一项 = 不用
        told, rested = answers, place                             # 打分用的各个候选的回答、“全关”以后的位置
        if free is not None:                                      # “全关”以后团自己漂多少：量到的自由漂移
            rested = (place[0] + free_um[0], place[1] + free_um[1])
            led["free_drift"] = free
        if drift is not None:                                     # 只动位置：每个候选的预测位置加上 b × 它的步数，“全关”再加 b
            used = (0.0, 0.0) if task["drift"].get("reading_only") else drift   # b 只当读数时预测里不加它（见本文件末尾）
            told = dict(answers, place_um=answers["place_um"] + np.array(lengths)[None, :, None] * np.array(used))
            rested = (rested[0] + used[0], rested[1] + used[1])
            led.update(drift_um=drift, held_at=offer["held_at"])
            if "integral_um" in offer:                            # 积分控制的偏移量 c（见本文件末尾）
                led["integral_um"] = offer["integral_um"]
        scored = weighed(told, aim, cfg["cost"])
        stay = cost_of(state["ratio_ln"], rested, aim, cfg["cost"])
        blocked = [p > cfg["hazard_max"] for p in scored["failure"]]
        open_ = [c for c in range(len(numbers)) if not blocked[c] and not unfit[c]]
        score, rest, looked = scored["distance"], stay, None      # 每个候选、“全关”各按什么数比：只看一个动作时是各自的 D
        if cfg.get("plan", {}).get("depth", 1) > 1 and open_:     # 看两个动作（见本文件末尾）
            running = cfg["plan"].get("score", "end") == "running"
            asked = task_dir / "steps" / f"ahead_{step:02d}.json"
            if not asked.with_suffix(".npz").is_file():           # 先请仿真器那一侧按预测的团心算第二个动作的旋钮，run 算完再回到这里
                move = [(answers["place_um"][answers["answered"][:, c], c].mean(0) - now[:2]).tolist() for c in open_]
                ask = dict(step=step, first=open_, move_um=move)
                if "ahead_um" in offer:                           # 提前量自动调：第二个动作的提前量按预测的团心算
                    ask["ahead_um"] = [leads_to(task["transport"], aim, (place[0] + one[0], place[1] + one[1])) for one in move]
                asked.write_text(json.dumps(ask, indent=1) + "\n")
                return
            looked = looked_ahead(cfg, rows, last, made, now, lengths, open_, dict(np.load(asked.with_suffix(".npz"))), aim, left_out,
                                  left if running else None)
            worth, then, chance = [None] * len(numbers), [None] * len(numbers), [None] * len(numbers)
            for k, c in enumerate(open_):
                b = looked["best"][k]
                further = b is not None and looked["distance"][k][b] < scored["distance"][c]   # 接上 b 比做完 a 就停更近
                worth[c], then[c] = (looked["distance"][k][b], numbers[b]) if further else (scored["distance"][c], None)
                chance[c] = looked["failure"][k][b] if further else scored["failure"][c]
            score = worth                                         # 只看终点：比 V
            if running:                                           # 每个动作之后都算分：a 的分 = D1 + V，“全关”的分 = D0 +（D0 和各个 D1 里最小的）
                score = [None if worth[c] is None else scored["distance"][c] + worth[c] for c in range(len(numbers))]
                rest = stay + min([stay] + [scored["distance"][c] for c in open_])
        best = min(open_, key=lambda c: score[c], default=None)
        pick = best if best is not None and score[best] < rest else None
        if free is not None and free["move_um"] is None:          # 还没量到自由漂移：这一步不挑，全关一步来量
            pick = None
        if task["controller"] == "model_explore":                 # 只用来收数据：偶尔改成从没有被挡掉的候选里随机挑一个（见本文件末尾）
            draw = np.random.default_rng([*task["explore"]["seed"], step])
            entry["explored"] = bool(open_) and bool(draw.random() < task["explore"]["probability"])
            if entry["explored"]:
                entry["model_candidate"] = None if pick is None else numbers[pick]
                pick = open_[int(draw.integers(len(open_)))]
        entry.update(numbers=numbers, **scored, blocked=blocked, distance_of_staying=stay, models={name: value.tolist() for name, value in answers.items()},
                     **led)
        if permitted is not None:
            entry["not_allowed"] = left_out
        if swirl_blocks:
            entry.update(swirl=offer["swirl"], swirl_blocked=[dict(candidate=number, swirl=values) for number, values in swirling.items()])
        if "ahead_um" in offer:
            entry["ahead_um"] = offer["ahead_um"]
        if looked is not None:
            entry.update(distance_ahead=worth, follow_up=then, failure_ahead=chance,
                         ahead=dict(first=[numbers[c] for c in open_], distance=looked["distance"], failure=looked["failure"]))
            if running:
                entry.update(score=score, score_of_staying=rest)
                entry["ahead"].update(place_um=looked["place_um"], ratio_ln=looked["ratio_ln"])
            if "ahead_um" in offer:
                entry["ahead"]["ahead_um"] = json.loads(asked.read_text())["ahead_um"]
        if pick is not None and answers["answered"][:, pick].any():
            mine = answers["answered"][:, pick]
            entry["said"] = dict(shape_ln=float(answers["ratio_ln"][mine, pick].mean() - state["ratio_ln"]),
                                 move_um=(answers["place_um"][mine, pick].mean(0) - np.array(place)).tolist(), failure=scored["failure"][pick])
            if looked is not None:                                # 模型说的“两个动作以后”；a 做完就停最近时，就是一个动作以后
                entry["said_ahead"] = dict(entry["said"], follow_up=then[pick])
                if then[pick] is not None:
                    k, b = open_.index(pick), numbers.index(then[pick])
                    entry["said_ahead"] = dict(follow_up=then[pick], shape_ln=looked["ratio_ln"][k][b] - state["ratio_ln"],
                                               move_um=(np.array(looked["place_um"][k][b]) - np.array(place)).tolist(), failure=chance[pick])
    else:
        shape, move, good = predicted(cfg, rows, last, made, now)
        measured = cfg.get("transport", {}).get("move_by_measurement_um")
        if measured is not None:                                  # 搬运的动作：位移按分叉里量到的算，不问模型
            for k, number in enumerate(cfg["transport"]["numbers"]):
                move[numbers.index(number)] = measured * AIMS[k]
        good &= np.array([permitted is None or number in permitted for number in numbers])
        scaled = [gains[family(numbers[c])] * shape[c] for c in range(len(shape))]
        costs = [cost_of(state["ratio_ln"] + scaled[c], (place[0] + gains["move"] * move[c, 0], place[1] + gains["move"] * move[c, 1]), goal, cfg["cost"])
                 if good[c] else None for c in range(len(shape))]
        stay = cost_of(state["ratio_ln"], place, goal, cfg["cost"])
        best = min((c for c in range(len(shape)) if good[c]), key=lambda c: costs[c], default=None)
        pick = best if best is not None and costs[best] < stay else None
        entry.update(numbers=numbers, model_shape_ln=shape.tolist(), model_move_um=move.tolist(), answered=good.tolist(), costs=costs, cost_of_staying=stay)
        if pick is not None:
            entry["said"] = dict(shape_ln=float(shape[pick]), move_um=move[pick].tolist())
    candidate = None if pick is None else numbers[pick]
    entry.update(candidate=candidate, trap_family=None if candidate is None else family(candidate), steps=1 if pick is None else 1 + len(follow[pick]))
    history.append(entry)
    (task_dir / "HISTORY.json").write_text(json.dumps(history, indent=1) + "\n")
    choice = dict(step=step, candidate=candidate, trap=None if pick is None else offer["offers"][pick], follow=[] if pick is None else follow[pick])
    (task_dir / "steps" / f"choice_{step:02d}.json").write_text(json.dumps(choice, indent=1) + "\n")


def run(site_json, config_json, task_dir):
    """做一条任务：轮流启动 simulate（仿真器的解释器）和 control（带 PyTorch 的解释器），到写出 RESULT.json 为止。被打断以后再跑一遍
    就从断的地方接着做（走到哪一步看文件夹里的文件）。子进程出错时报错停下。"""
    task_dir, python = Path(task_dir), json.loads(Path(site_json).read_text())["python"]
    task = json.loads((task_dir / "TASK.json").read_text())
    searching = json.loads(Path(config_json).read_text()).get("plan", {}).get("global") == "search"   # 第二版规划器：control 另要 SITE_JSON
    env = dict(os.environ, PYTHONFAULTHANDLER="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    spent = json.loads((task_dir / "TIMES.json").read_text()) if (task_dir / "TIMES.json").is_file() else []
    with open(task_dir / "log.txt", "ab") as log:
        while not (task_dir / "RESULT.json").is_file():
            taken = choices_of(task_dir)[1]
            offered = json.loads((task_dir / "OFFER.json").read_text())["step"] if (task_dir / "OFFER.json").is_file() else -1
            asked = task_dir / "steps" / f"ahead_{offered:02d}.json"
            if offered < task["fork_step"] + taken:               # 最新的选择还没走，或者还没有第一份候选
                words = [python["simulator"], "-B", "-m", "worldmodel.planner.closed_loop", "simulate", site_json, str(task_dir), config_json]
            elif asked.is_file() and not asked.with_suffix(".npz").is_file():   # 控制器要第二个动作的旋钮（多看一个动作）
                words = [python["simulator"], "-B", "-m", "worldmodel.planner.closed_loop", "ahead", site_json, str(task_dir)]
            else:
                words = [python["torch"], "-B", "-m", "worldmodel.planner.closed_loop", "control", config_json, str(task_dir)] + ([site_json] if searching else [])
            begin = time.perf_counter()
            subprocess.run(words, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            spent.append(dict(step=max(offered, task["fork_step"] + taken), call=words[4], seconds=time.perf_counter() - begin))
            (task_dir / "TIMES.json").write_text(json.dumps(spent, indent=1) + "\n")
    return task["name"]


def batch(site_json, config_json, out_dir, workers, only_json=None):
    """把 OUT_DIR/TASKS.json 里没做完的任务做完，同时做 workers 条；每条做完打印一行。only_json：给了就只做这个文件（一列任务名）点到的，
    先试跑一小部分时用。"""
    out_dir = Path(out_dir)
    names = [name for name in json.loads((out_dir / "TASKS.json").read_text()) if not (out_dir / "tasks" / name / "RESULT.json").is_file()]
    if only_json is not None:
        chosen = set(json.loads(Path(only_json).read_text()))
        names = [name for name in names if name in chosen]
    print(len(names), "tasks to do,", workers, "at a time", flush=True)
    begin = time.perf_counter()

    def one(name):
        try:
            run(site_json, config_json, out_dir / "tasks" / name)
            made = json.loads((out_dir / "tasks" / name / "RESULT.json").read_text())
            return f"{name}: {'success' if made['success'] else 'not reached'} ({made['ended']}), {made['steps']} steps"
        except subprocess.CalledProcessError as error:
            return f"{name}: ERROR, exit code {error.returncode}, see its log.txt"

    with ThreadPoolExecutor(int(workers)) as pool:
        for count, words in enumerate(pool.map(one, names), start=1):
            print(f"{count}/{len(names)} {words}; {time.perf_counter() - begin:.0f} s", flush=True)


def as_forks(out_dir, data_dir, first_number):
    """把一遍闭环（OUT_DIR）里做完的任务当成读档分叉挂进样本文件夹 DATA_DIR/runs/（见本文件末尾“补偏离中心的闭环数据”），写
    DATA_DIR/CLOSED_LOOP_RUNS.json（挂了哪些：任务名、运行的文件夹、编号、候选号、起点、任务里走了几步）。任务的文件夹不改。"""
    from ..datagen import generate

    out_dir, data_dir = Path(out_dir), Path(data_dir)
    listed, counts = [], {}                                       # 挂上的运行；每个起点已经数到第几条任务
    for name in json.loads((out_dir / "TASKS.json").read_text()):
        folder = out_dir / "tasks" / name
        task = json.loads((folder / "TASK.json").read_text())
        number = int(first_number) + counts.get(task["seed"], 0)
        counts[task["seed"]] = counts.get(task["seed"], 0) + 1
        if not ((folder / "RESULT.json").is_file() and (folder / "run" / "RUN.json").is_file()):   # 没做完，或者一步都没走
            continue
        record = json.loads((folder / "run" / "RUN.json").read_text())
        ident = task["seed"] + generate.FORK_STRIDE * (number + 1)
        run = data_dir / "runs" / f"run_{ident:06d}"
        run.mkdir(parents=True)
        for file in RUN_FILES:
            (run / file).symlink_to((folder / "run" / file).resolve())
        record["fork"] = dict(seed=task["seed"], step=task["fork_step"], state=list(counts).index(task["seed"]), candidate=number, id=ident)
        (run / "RUN.json").write_text(json.dumps(record, indent=1) + "\n")
        listed.append(dict(task=name, run=run.name, id=ident, candidate=number, start=task["seed"], steps=record["steps_done"] - task["fork_step"]))
    (data_dir / "CLOSED_LOOP_RUNS.json").write_text(json.dumps(dict(closed_loop=str(out_dir), first_number=int(first_number), runs=listed), indent=1) + "\n")
    print(len(listed), "runs,", sum(one["steps"] for one in listed), "steps")


def retold(config_json, out_dir, out_json, free_json=None, wall=None):
    """带 PyTorch 的环境，不算仿真：一遍闭环（OUT_DIR）里执行过的每个动作，照当时的状态交给 CONFIG_JSON 的 model_dirs 那几份模型各答
    一遍，写 OUT_JSON（见本文件末尾“补偏离中心的闭环数据”）。free_json：给了就是 {起点的编号: [沿, 横]}，每条任务的自由漂移
    （微米/步；见本文件末尾“自由漂移”），重答时交给模型，OUT_JSON 的每条任务另记 free_drift_um；不给（或者写 ""）= 0。
    wall：给了就把这个数当通道壁修正的强弱（wall_strength）交给模型、代替各条运行自己的，OUT_JSON 另记 wall_given
    （离线扫描“模型认不认这个数”用）；不给 = 各条运行自己的。"""
    import torch

    from ..model.shape_net import load_model

    cfg, out_dir = json.loads(Path(config_json).read_text()), Path(out_dir)
    loaded = [load_model(HERE / model_dir, field_discs(cfg)) for model_dir in cfg["model_dirs"]]
    torch.set_num_threads(loaded[0][1]["training"]["threads"])
    wall = None if wall is None else float(wall)
    record = dict(model_dirs=cfg["model_dirs"], closed_loop=str(out_dir), **({} if wall is None else dict(wall_given=wall)), tasks=[])
    free = json.loads(Path(free_json).read_text()) if free_json else {}
    for name in json.loads((out_dir / "TASKS.json").read_text()):
        folder = out_dir / "tasks" / name
        one = json.loads((folder / "RESULT.json").read_text())
        free_um = free.get(str(one["seed"]), (0.0, 0.0))
        acted = []
        if one["history"] and (folder / "run" / "knobs.npz").is_file():
            rows, knobs = dict(np.load(folder / "SAMPLES.npz")), np.load(folder / "run" / "knobs.npz")
            # 每个动作做完以后量到的状态：下一个决策点的；最后一个动作用任务结束时的（任务不是正常结束时是 None）
            after = [step["state"] for step in one["history"][1:]] + [one["state"]]
            for k, (entry, measured) in enumerate(zip(one["history"], after)):
                if entry["candidate"] is None:
                    continue
                step, steps = entry["step"], entry["steps"]
                last = largest_now(rows, step) if k == 0 else int(np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))[0])   # 同 control
                now = rows["after"][last, 0]
                made = {name_: knobs[name_][step:step + 1] for name_ in ("tone_Hz", "duration_s", "strength", "timing_rad")}
                made.update({"follow_" + name_: knobs[name_][None, step + 1:step + steps] for name_ in ("tone_Hz", "duration_s", "strength", "timing_rad")})
                told = dict(along_um=[], across_um=[], ratio_ln=[], failure=[], answered=[])
                for model, model_cfg, tones_Hz in loaded:
                    tones_Hz = np.asarray(tones_Hz, float)
                    ratio, place, failure, good, _ = rolled_on(model, model_cfg, tones_Hz,
                                                               first_inputs(model_cfg, tones_Hz, rows, last, made, now, free_um, helmet_follows(cfg), wall), made, np.array([steps]))
                    for key, value in zip(told, (place[0, 0], place[0, 1], ratio[0], failure[0].tolist(), good[0])):
                        told[key].append(value.item() if isinstance(value, np.generic) else value)
                acted.append(dict(step=step, candidate=entry["candidate"], steps=steps, state=entry["state"], measured=measured, told=told))
        record["tasks"].append(dict(name=name, controller=one["controller"], kind=one["kind"], seed=one["seed"], ended=one["ended"], goal=one["goal"],
                                    **({"free_drift_um": list(free_um)} if free_json else {}), actions=acted))
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(len(record["tasks"]), "tasks,", sum(len(one["actions"]) for one in record["tasks"]), "actions retold")


def decision_seconds(task_dir):
    """一条任务每次决策用了多少秒（一列，按步排）：TIMES.json 里这一步的 control 和 ahead 的秒数相加，只算写下了选择的那些步。
    没有 TIMES.json 的任务（2026-12-22 以前跑的）是空的一列。"""
    task_dir = Path(task_dir)
    spent = {}
    for one in json.loads((task_dir / "TIMES.json").read_text()) if (task_dir / "TIMES.json").is_file() else []:
        if one["call"] != "simulate" and (task_dir / "steps" / f"choice_{one['step']:02d}.json").is_file():
            spent[one["step"]] = spent.get(one["step"], 0.0) + one["seconds"]
    return [spent[step] for step in sorted(spent)]


def collect(config_json, out_dir):
    """汇总全部做完的任务、算两条判据（见本文件开头），写 OUT_DIR/CLOSED_LOOP.json。"""
    from ..model import check

    cfg, out_dir = json.loads(Path(config_json).read_text()), Path(out_dir)
    names = json.loads((out_dir / "TASKS.json").read_text())
    results = [json.loads((out_dir / "tasks" / name / "RESULT.json").read_text()) for name in names if (out_dir / "tasks" / name / "RESULT.json").is_file()]
    slim = [{key: value for key, value in one.items() if key != "history"} for one in results]
    table = {(one["kind"], one["seed"], one["controller"]): one for one in results}
    pairs = sorted({(kind, seed) for kind, seed, _ in table})       # 一个起点上的一个任务
    seeds = np.array([seed for _, seed in pairs])
    worst = max((one["cost"] for one in results if one["cost"] is not None), default=0.0)
    value = lambda key, controller, name: np.array([float(table[(kind, seed, controller)][name] if table[(kind, seed, controller)][name] is not None else worst)
                                                    for kind, seed in pairs])
    by_controller = {}
    for controller in cfg["controllers"]:
        mine = [one for one in results if one["controller"] == controller]
        by_kind = {}
        for kind in ("shape", "move"):
            some = [one for one in mine if one["kind"] == kind]
            done = [one for one in some if one["state"] is not None]
            by_kind[kind] = dict(
                tasks=len(some), successes=sum(one["success"] for one in some), steps_of_successes=[one["steps"] for one in some if one["success"]],
                events=sum(one["ended"].startswith("event") for one in some), flung=sum(one["ended"] == "flung" for one in some),
                out_of_view=sum(one["ended"] == "out of view" for one in some),
                picked={str(number): count for number, count in sorted(
                    {number: sum(step["candidate"] == number for one in some for step in one["history"])
                     for number in {step["candidate"] for one in some for step in one["history"]}}.items(), key=lambda item: str(item[0]))},
                simulation_ended=sum(one["ended"].startswith("simulation ended") for one in some),
                steps_used_up=sum(one["ended"] == "steps used up" for one in some),
                end_ratio_error_ln_median=float(np.median([abs(one["state"]["ratio_ln"] - one["goal"]["ratio_ln"]) for one in done])) if done else None,
                end_position_error_um_median=float(np.median([np.hypot(one["state"]["along_um"] - one["goal"]["along_um"],
                                                                        one["state"]["across_um"] - one["goal"]["across_um"]) for one in done]))
                if done and kind == "move" else None,
                gains_at_the_end={name: [one["gains"][name] for one in some] for name in ("line", "point", "move")})
        by_controller[controller] = by_kind

    def statistic(times):
        mean = lambda values: float(np.average(values, weights=times))
        success = {controller: mean(value(None, controller, "success")) for controller in cfg["controllers"]}
        cost = {controller: mean(value(None, controller, "cost")) for controller in cfg["controllers"]}
        made = {**{f"success.{name}": number for name, number in success.items()}, **{f"cost.{name}": number for name, number in cost.items()}}
        for name, numbers, a, b in (("success", success, "model_gain", "hand"), ("cost", cost, "model_gain", "model"), ("success", success, "model", "hand")):
            if a in numbers and b in numbers:                     # 只比这份配置里有的控制器
                made[f"{name}.{a}_minus_{b}"] = numbers[a] - numbers[b]
        return made

    complete = all((kind, seed, controller) in table for kind, seed in pairs for controller in cfg["controllers"])
    record = dict(config=cfg, tasks=len(names), finished=len(results), by_controller=by_controller, results=slim)
    spent = {controller: [seconds for one in results if one["controller"] == controller for seconds in decision_seconds(out_dir / "tasks" / one["name"])]
             for controller in cfg["controllers"]}
    if any(spent.values()):                                       # 每次决策用了多少秒（run 记的 TIMES.json）
        record["decision_seconds"] = {controller: dict(decisions=len(some), median=float(np.median(some)), largest=float(max(some)))
                                      for controller, some in spent.items() if some}
    if complete and pairs:
        made = check.resample(statistic, seeds, np.random.default_rng(0), cfg["bootstraps"])
        record.update(compared=made, cost_when_the_cluster_is_gone=worst)
        if "model_gain" in cfg["controllers"]:
            record["criteria"] = dict(
                able=dict(model_gain_minus_hand=made["success.model_gain_minus_hand"], passed=bool(made["success.model_gain_minus_hand"]["high"] >= 0)),
                gain=dict(model_gain_minus_model=made["cost.model_gain_minus_model"], passed=bool(made["cost.model_gain_minus_model"]["low"] <= 0)))
    if "model_ended_badly_max" in cfg.get("criteria", {}):        # 第四轮的判据 2-1、2-2（见本文件开头“一条界线”）
        mine = [one for one in results if one["controller"] == "model"]
        badly = [one["name"] for one in mine if one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"]
        moved = by_controller["model"]["move"]["successes"]
        record.setdefault("criteria", {}).update(
            model_not_failing=dict(model_tasks=len(mine), ended_by_event_flung_or_simulation_end=badly, allowed=cfg["criteria"]["model_ended_badly_max"],
                                   passed=bool(len(badly) <= cfg["criteria"]["model_ended_badly_max"])),
            model_moves=dict(successes=moved, needed=cfg["criteria"]["model_move_successes_min"],
                             passed=bool(moved >= cfg["criteria"]["model_move_successes_min"])))
    if "move_successes_min" in cfg.get("criteria", {}):           # 第三轮的两条判据（见本文件开头）
        moves = [one for one in results if one["kind"] == "move"]
        most = max(by_controller[controller]["move"]["successes"] for controller in cfg["controllers"])
        thrown = sum(one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung" for one in moves)
        record.setdefault("criteria", {}).update(
            move_done=dict(best_controller_successes=most, needed=cfg["criteria"]["move_successes_min"], passed=bool(most >= cfg["criteria"]["move_successes_min"])),
            not_thrown=dict(move_tasks=len(moves), ended_by_event_or_thrown=thrown, allowed=cfg["criteria"]["thrown_max"],
                            passed=bool(thrown <= cfg["criteria"]["thrown_max"])))
    (out_dir / "CLOSED_LOOP.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key not in ("config", "results")}, indent=1))


def versus(config_json, with_dir, without_dir, out_json):
    """带参数、不带参数两遍闭环成对比较（判据 3-1、3-2；见本文件开头）：写 OUT_JSON。"""
    from ..model import check

    cfg = json.loads(Path(config_json).read_text())
    both = [json.loads((Path(folder) / "CLOSED_LOOP.json").read_text()) for folder in (with_dir, without_dir)]
    worst = max(one["cost"] for made in both for one in made["results"] if one["cost"] is not None)
    table = [{(one["kind"], one["seed"]): (one["cost"] if one["cost"] is not None else worst) for one in made["results"] if one["controller"] == "model"}
             for made in both]
    pairs = sorted(table[0])                                      # 一个起点上的一个任务
    gap = np.array([table[0][pair] - table[1][pair] for pair in pairs])
    made = check.resample(lambda times: {"cost.with_minus_without": float(np.average(gap, weights=times))}, np.array([seed for _, seed in pairs]),
                          np.random.default_rng(0), cfg["bootstraps"])["cost.with_minus_without"]
    picked = {}
    for kind in both[0]["by_controller"]["model"].values():
        for number, count in kind["picked"].items():
            picked[number] = picked.get(number, 0) + count
    new = {str(number) for family in ("press", "move") for row in cfg["parameters"][family] for number in row["numbers"]}   # parameters 里另有一项说明文字 use
    acted = sum(count for number, count in picked.items() if number != "None")
    share = sum(count for number, count in picked.items() if number in new) / acted if acted else 0.0
    record = dict(
        with_dir=str(with_dir), without_dir=str(without_dir), cost_when_the_cluster_is_gone=worst,
        tasks=[dict(kind=kind, seed=seed, cost_with=table[0][(kind, seed)], cost_without=table[1][(kind, seed)]) for kind, seed in pairs],
        picked_with=picked,
        criteria=dict(not_worse=dict(cost_with_minus_without=made, passed=bool(made["low"] <= 0)),
                      used=dict(actions=acted, new_parameter_actions=sum(count for number, count in picked.items() if number in new), share=share,
                                needed=cfg["criteria"]["new_parameter_share_min"], passed=bool(share >= cfg["criteria"]["new_parameter_share_min"]))))
    record["criteria"]["both_passed"] = bool(record["criteria"]["not_worse"]["passed"] and record["criteria"]["used"]["passed"])
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


def away(one):
    """一条任务（RESULT.json 的内容）结束时离目标位置多远（微米）；只管形状的任务、团已经没了的是 None。"""
    if one["state"] is None or "along_um" not in one["goal"]:
        return None
    return float(np.hypot(one["state"]["along_um"] - one["goal"]["along_um"], one["state"]["across_um"] - one["goal"]["across_um"]))


def prediction_errors(table):
    """一遍看两个动作的闭环里模型的预测准不准。table：{任务名: RESULT.json 的内容}，只看 model 的任务。返回 dict：two_actions = 下一次决策
    真的挑了 follow_up 的那些决策上，said_ahead 和实际看到的两个动作以后的变化差多少；one_action = 同一遍里一个动作的预测（said 对 seen）。
    各有 predictions（几次）、position_error_um_median、shape_error_ln_median（位置、形状各取中位数，一次也没有是 None）。"""
    two, single = [], []
    for one in table.values():
        if one["controller"] != "model":
            continue
        states = [step["state"] for step in one["history"]] + [one["state"]]
        for k, step in enumerate(one["history"]):
            if "said" in step and "seen" in step:
                single.append((float(np.hypot(*(np.array(step["said"]["move_um"]) - step["seen"]["move_um"]))), abs(step["said"]["shape_ln"] - step["seen"]["shape_ln"])))
            wanted = step.get("said_ahead", {}).get("follow_up")
            if wanted is not None and k + 1 < len(one["history"]) and one["history"][k + 1]["candidate"] == wanted and states[k + 2] is not None:
                seen_move = np.array([states[k + 2]["along_um"] - states[k]["along_um"], states[k + 2]["across_um"] - states[k]["across_um"]])
                seen_shape = states[k + 2]["ratio_ln"] - states[k]["ratio_ln"]
                two.append((float(np.hypot(*(np.array(step["said_ahead"]["move_um"]) - seen_move))), abs(step["said_ahead"]["shape_ln"] - seen_shape)))
    errors = lambda some: dict(predictions=len(some), position_error_um_median=float(np.median([p for p, _ in some])) if some else None,
                               shape_error_ln_median=float(np.median([s for _, s in some])) if some else None)
    return dict(two_actions=errors(two), one_action=errors(single))


def deeper(config_json, deep_dir, shallow_dir, out_json):
    """看两个动作、看一个动作两遍闭环成对比较（判据 5-1、5-2 和几样只报告的数；见本文件末尾）：写 OUT_JSON。"""
    c = json.loads(Path(config_json).read_text())["criteria"]
    both, tables = {}, {}
    for depth, folder in (("two_actions", Path(deep_dir)), ("one_action", Path(shallow_dir))):
        both[depth] = json.loads((folder / "CLOSED_LOOP.json").read_text())
        tables[depth] = {name: json.loads((folder / "tasks" / name / "RESULT.json").read_text()) for name in json.loads((folder / "TASKS.json").read_text())}

    rows = {depth: [dict(name=one["name"], ended=one["ended"], success=one["success"], steps=one["steps"], cost=one["cost"], position_error_um=away(one),
                         ratio_error_ln=None if one["state"] is None else one["state"]["ratio_ln"] - one["goal"]["ratio_ln"],
                         split_cumulative=one.get("split_cumulative"), split_exceeded_by=one.get("split_exceeded_by"),
                         picked=[step["candidate"] for step in one["history"]], follow_up=[step.get("said_ahead", {}).get("follow_up") for step in one["history"]])
                    for one in table.values() if one["controller"] == "model"] for depth, table in tables.items()}
    count = lambda depth, test: sum(test(one) for one in rows[depth])
    reached = {depth: count(depth, lambda one: one["success"]) for depth in rows}
    events = {depth: count(depth, lambda one: one["ended"].startswith("event")) for depth in rows}
    badly = {depth: count(depth, lambda one: one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung") for depth in rows}
    long_moves = [dict(name=name, position_error_um=away(tables["two_actions"][name]),
                       one_action_position_error_um=away(tables["one_action"][name])) for name in c["long_move_tasks"]]
    within = [one["position_error_um"] is not None and one["position_error_um"] <= c["long_move_position_um"] for one in long_moves]

    deep = both["two_actions"]["criteria"]
    record = dict(
        deep_dir=str(deep_dir), shallow_dir=str(shallow_dir), model_tasks=rows, reached=reached, events=events,
        ended_by_event_flung_or_simulation_end=badly, decision_seconds={depth: made.get("decision_seconds") for depth, made in both.items()},
        prediction_errors=prediction_errors(tables["two_actions"]),
        criteria={"5-1": dict(tasks=long_moves, allowed_um=c["long_move_position_um"], passed=bool(all(within))),
                  "5-2": dict(reached=reached, events=events, passed=bool(reached["two_actions"] >= reached["one_action"] and events["two_actions"] <= events["one_action"])),
                  "2-1": deep["model_not_failing"], "2-2": deep["model_moves"]})
    record["criteria"]["all_passed"] = bool(all(record["criteria"][name]["passed"] for name in ("5-1", "5-2", "2-1", "2-2")))
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "model_tasks"}, indent=1))


def planners(config_json, none_dir, two_stage_dir, search_dir, out_json):
    """不规划、第一版规划器、第二版规划器三遍闭环比较（判据 2-1、6-1、6-2、6-3 和只报告的几样数；见本文件末尾“先全局规划”）：
    写 OUT_JSON。"""
    c = json.loads(Path(config_json).read_text())["criteria"]
    folders = dict(none=Path(none_dir), two_stage=Path(two_stage_dir), search=Path(search_dir))
    tables = {run: {name: json.loads((folder / "tasks" / name / "RESULT.json").read_text()) for name in json.loads((folder / "TASKS.json").read_text())}
              for run, folder in folders.items()}
    badly_ended = lambda one: one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"
    rows = {run: [dict(name=one["name"], ended=one["ended"], success=one["success"], steps=one["steps"], cost=one["cost"], position_error_um=away(one),
                       ratio_error_ln=None if one["state"] is None else one["state"]["ratio_ln"] - one["goal"]["ratio_ln"],
                       split_cumulative=one.get("split_cumulative"), plans=one.get("plans"), picked=[step["candidate"] for step in one["history"]],
                       waypoints=[step["waypoint"]["index"] for step in one["history"] if "waypoint" in step])
                  for one in table.values() if one["controller"] == "model"] for run, table in tables.items()}
    summary = {run: dict(model_tasks=len(some), reached=sum(one["success"] for one in some), steps_used_up=sum(one["ended"] == "steps used up" for one in some),
                         ended_by_event_flung_or_simulation_end=sum(badly_ended(one) for one in some)) for run, some in rows.items()}
    same_hand = {run: bool(all(tables[run][name] == one for name, one in tables["none"].items() if one["controller"] == "hand")) for run in ("two_stage", "search")}

    judged = {}
    for run in ("two_stage", "search"):
        mine = {one["name"]: one for one in rows[run]}
        badly = [name for name, one in mine.items() if badly_ended(one)]
        round_moves = {name: mine[name]["success"] for name in c["round_move_tasks"]}
        long_moves = {name: mine[name]["position_error_um"] for name in c["long_move_tasks"]}
        made = {"2-1": dict(ended_by_event_flung_or_simulation_end=badly, allowed=c["model_ended_badly_max"], passed=bool(len(badly) <= c["model_ended_badly_max"])),
                "6-1": dict(reached=summary[run]["reached"], needed=c["reached_min"], passed=bool(summary[run]["reached"] >= c["reached_min"])),
                "6-2": dict(reached=round_moves, passed=bool(all(round_moves.values()))),
                "6-3": dict(position_error_um=long_moves, allowed_um=c["long_move_position_um"],
                            passed=bool(all(value is not None and value <= c["long_move_position_um"] for value in long_moves.values())))}
        made["all_passed"] = bool(all(one["passed"] for one in made.values()))
        judged[run] = made
    passed = [run for run in judged if judged[run]["all_passed"]]
    default = "none" if not passed else passed[0]                 # 两版都过：到位条数多的，一样多用 two_stage
    if len(passed) == 2 and summary["search"]["reached"] > summary["two_stage"]["reached"]:
        default = "search"

    spread = lambda some: dict(decisions=len(some), median=float(np.median(some)), largest=float(max(some))) if some else None
    seconds = {run: spread([one for row in rows[run] for one in decision_seconds(folders[run] / "tasks" / row["name"])]) for run in folders}
    plans, by_k, with_plan, without_plan = {}, {}, [], []         # 第二版：每条任务的各份规划；路标准不准；排了规划、没排规划的决策各用了多少秒
    for one in tables["search"].values():
        if one["controller"] != "model":
            continue
        folder = folders["search"] / "tasks" / one["name"]
        routes = [json.loads(path.read_text()) for path in sorted((folder / "plans").glob("plan_*.json"))]
        plans[one["name"]] = dict(task_steps=one["steps"], task_ended=one["ended"],
                                  plans=[{name: route[name] for name in ("step", "why", "expanded", "merged", "found", "blocked", "too_long", "batches",
                                                                         "orientation", "arrived", "seconds", "steps", "actions")} for route in routes])
        states = [step["state"] for step in one["history"]] + [one["state"]]
        for step, spent in zip(one["history"], decision_seconds(folder)):
            (with_plan if step["replanned"] else without_plan).append(spent)
        for j, step in enumerate(one["history"]):
            mark, after = step["waypoint"], states[j + 1]
            if mark["index"] is None or after is None:
                continue
            by_k.setdefault(mark["index"] + 1, []).append((
                float(np.hypot(after["along_um"] - mark["along_um"], after["across_um"] - mark["across_um"])), abs(after["ratio_ln"] - mark["ratio_ln"]),
                step["candidate"] == routes[step["plan"]]["actions"][mark["index"]], one["kind"]))
    seconds["search_decisions_with_a_new_plan"], seconds["search_decisions_without_a_new_plan"] = spread(with_plan), spread(without_plan)
    errors = [dict(k=k, decisions=len(some), position_error_um_median=float(np.median([one[0] for one in some])),
                   shape_error_ln_median=float(np.median([one[1] for one in some])), picked_the_planned_action=sum(one[2] for one in some),
                   position_error_um=[one[0] for one in some], shape_error_ln=[one[1] for one in some], task_kind=[one[3] for one in some])
              for k, some in sorted(by_k.items())]
    record = dict(none_dir=str(none_dir), two_stage_dir=str(two_stage_dir), search_dir=str(search_dir), model_tasks=rows, summary=summary,
                  hand_tasks_same_as_without_planning=same_hand, criteria=judged, default_global=default, decision_seconds=seconds,
                  waypoint_errors=errors, search_plans=plans)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    brief = dict(record, waypoint_errors=[{name: value for name, value in one.items() if not isinstance(value, list)} for one in errors])
    print(json.dumps({name: value for name, value in brief.items() if name not in ("model_tasks", "search_plans")}, indent=1))


def replay(config_json, loop_dir, out_json):
    """改动 1 的核对（见本文件末尾“规划只出状态”）：不算仿真，把一遍闭环里 model 的每条任务每个决策点的状态依次交给走表的规则，看当前
    路标和记录的是不是相同。写 OUT_JSON；有不同时退出码是 1。"""
    cfg, loop_dir = json.loads(Path(config_json).read_text()), Path(loop_dir)
    rows = []
    for name in json.loads((loop_dir / "TASKS.json").read_text()):
        task, made = (json.loads((loop_dir / "tasks" / name / file).read_text()) for file in ("TASK.json", "RESULT.json"))
        if task["controller"] != "model":
            continue
        table, pointer = waypoints_of(cfg, task), 0
        for step in made["history"]:
            state = step["state"]
            pointer, which = walked_to(table, pointer, state["ratio_ln"], (state["along_um"], state["across_um"]))
            mine = dict(index=which, **{key: table[which].get(key) for key in ("along_um", "across_um", "ratio_ln")})
            rows.append(dict(task=name, step=step["step"], pointer=pointer, replayed=mine, recorded=step["waypoint"], same=mine == step["waypoint"]))
    by_task = {name: dict(decisions=sum(row["task"] == name for row in rows), same=sum(row["same"] for row in rows if row["task"] == name),
                          waypoints=[row["replayed"]["index"] for row in rows if row["task"] == name],
                          pointers=[row["pointer"] for row in rows if row["task"] == name]) for name in dict.fromkeys(row["task"] for row in rows)}
    record = dict(config_json=str(config_json), loop_dir=str(loop_dir), decisions=len(rows), same=sum(row["same"] for row in rows),
                  all_same=bool(all(row["same"] for row in rows)), different=[row for row in rows if not row["same"]], by_task=by_task)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    if not record["all_same"]:
        raise SystemExit("走表的规则定的当前路标和记录的不全相同，见 " + str(out_json))


def compared(config_json, base_dir, out_json, *named):
    """几遍闭环和基线比（判据 8-1、8-2、8-3，默认用哪一遍，和只报告的几样数；见本文件末尾“规划只出状态”）：写 OUT_JSON。
    named：NAME=DIR 的一列，简单的在前。"""
    cfg = json.loads(Path(config_json).read_text())
    c, moving = cfg["criteria"], cfg["transport"]["numbers"]
    folders = dict(base=Path(base_dir), **{word.split("=")[0]: Path(word.split("=")[1]) for word in named})
    tables = {run: {name: json.loads((folder / "tasks" / name / "RESULT.json").read_text()) for name in json.loads((folder / "TASKS.json").read_text())}
              for run, folder in folders.items()}
    badly_ended = lambda one: one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"

    def entered(one):
        """搬运任务：位置第一次进到容差里是走了几步以后、之后又走了几步；没进过是 None。"""
        states, walked = [step["state"] for step in one["history"]] + [one["state"]], 0
        for k, state in enumerate(states):
            if state is not None and np.hypot(state["along_um"] - one["goal"]["along_um"], state["across_um"] - one["goal"]["across_um"]) <= cfg["tasks"]["move"]["tolerance_um"]:
                return dict(steps_before=walked, steps_after=one["steps"] - walked)
            walked += one["history"][k]["steps"] if k < len(one["history"]) else 0
        return None

    rows = {run: [dict(name=one["name"], ended=one["ended"], success=one["success"], steps=one["steps"], cost=one["cost"], position_error_um=away(one),
                       ratio_error_ln=None if one["state"] is None else one["state"]["ratio_ln"] - one["goal"]["ratio_ln"],
                       split_cumulative=one.get("split_cumulative"), picked=[step["candidate"] for step in one["history"]],
                       waypoints=[step["waypoint"]["index"] for step in one["history"] if "waypoint" in step],
                       transport_ahead_um=[step["ahead_um"][moving.index(step["candidate"])] if "ahead_um" in step else cfg["transport"]["ahead_um"]
                                           for step in one["history"] if step["candidate"] in moving],
                       path_um=[[state["along_um"] - one["goal"]["along_um"], state["across_um"] - one["goal"]["across_um"]]
                                for state in [step["state"] for step in one["history"]] + [one["state"]] if state is not None] if one["kind"] == "move" else None,
                       position_first_within_tolerance=entered(one) if one["kind"] == "move" else None)
                  for one in table.values() if one["controller"] == "model"] for run, table in tables.items()}
    summary = {}
    for run, some in rows.items():
        picked = [number for one in some for number in one["picked"]]
        summary[run] = dict(model_tasks=len(some), reached=[one["name"] for one in some if one["success"]], reached_count=sum(one["success"] for one in some),
                            ended_by_event=[one["name"] for one in some if one["ended"].startswith("event")],
                            ended_by_event_flung_or_simulation_end=[one["name"] for one in some if badly_ended(one)],
                            steps_used_up=sum(one["ended"] == "steps used up" for one in some),
                            picked={str(number): picked.count(number) for number in sorted(set(picked), key=str)},
                            transports=sum(number in moving for number in picked))
    judged = {}
    for run in folders:
        if run == "base":
            continue
        mine, kept = summary[run], [name for name in summary["base"]["reached"] if name not in summary[run]["reached"]]
        made = {"8-1": dict(ended_by_event_flung_or_simulation_end=mine["ended_by_event_flung_or_simulation_end"], allowed=c["usable_ended_badly_max"],
                            passed=bool(len(mine["ended_by_event_flung_or_simulation_end"]) <= c["usable_ended_badly_max"])),
                "8-2": dict(reached_in_the_base_run=summary["base"]["reached"], no_longer_reached=kept, passed=not kept),
                "8-3": dict(reached=mine["reached_count"], needed=c["usable_reached_min"], passed=bool(mine["reached_count"] >= c["usable_reached_min"]))}
        made["usable"] = bool(all(one["passed"] for one in made.values()))
        judged[run] = made
    usable = [run for run in judged if judged[run]["usable"]]
    default = max(usable, key=lambda run: summary[run]["reached_count"], default="base")   # 一样多：max 取写在前面的
    spread = lambda some: dict(decisions=len(some), median=float(np.median(some)), largest=float(max(some))) if some else None
    seconds = {run: spread([one for row in rows[run] for one in decision_seconds(folders[run] / "tasks" / row["name"])]) for run in folders}
    same_hand = {run: bool(all(tables[run][name] == one for name, one in tables["base"].items() if one["controller"] == "hand")) for run in judged}
    record = dict(base_dir=str(base_dir), runs={run: str(folder) for run, folder in folders.items()}, model_tasks=rows, summary=summary,
                  hand_tasks_same_as_in_the_base_run=same_hand, criteria=judged, usable=usable, default=default,
                  long_moves={run: {one["name"]: dict(position_error_um=one["position_error_um"], ratio_error_ln=one["ratio_error_ln"], steps=one["steps"],
                                                      ended=one["ended"], **(one["position_first_within_tolerance"] or dict(steps_before=None, steps_after=None)))
                                    for one in rows[run] if one["name"] in c["long_move_tasks"]} for run in folders},
                  decision_seconds=seconds,
                  prediction_errors={run: prediction_errors(tables[run]) for run in folders})
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "model_tasks"}, indent=1))


if __name__ == "__main__":
    dict(tasks=tasks, simulate=simulate, ahead=ahead, knobs=knobs, control=control, run=run, batch=batch, collect=collect, versus=versus,
         deeper=deeper, planners=planners, replay=replay, compared=compared, as_forks=as_forks, retold=retold)[sys.argv[1]](*sys.argv[2:])
