# 微泡响应模型工程（new_microbubble_world_model）

这个工程放"预训练模型"这条线上的程序。现在有五部分：

- `worldmodel/datagen`：**造样本的程序**。在仿真器里生成带小团的起始状态，按随机旋钮跑仿真，换成相机看到的泡泡团，写成样本。设置 `configs/generator.json` 现在让仿真器按"整团阻力"算（第 31、32 节）；12-08 造好的那批样本是按以前的算法算的，按新设置重新生成的正式一批（512 条运行 × 30 步，15262 步样本）2026-12-15 算完（第 38 节）：先算完的 53 条以后原来的服务器断了，其余 459 条换到另一台机器上、按“加快预训练数据生成的改动清单”改过的设置算（改了六处，逐项对照过，第 39 节）。12-18 又按同样的设置多算了 256 条只进验证组、测试组的运行（`data/20261218_check_runs`，第 45 节），12-18、19 再多算了 384 条训练运行，算完 382 条（`data/20261218_train_runs`；两条卡住停掉了，一条的子程序突然没了，一条卡在接触计算的求解库 QPALM 里，第 46 节）。12-19 给成批跑加了看护（每条运行一个子进程，主程序盯着：子程序没了能发现，一步超过 1800 秒没算完就停下这条运行），加了“读档分叉”：从一条运行的存档出发，换一段动作再走几步（`generate.py` 的 `prefix`、`fork`、`forks`），用它算了分叉检验的 1368 个分叉（`data/20261219_fork_test`，第 48 节）。12-19、20 加了造大团靶子的命令（`generate.py` 的 `target`：单独一个 130 微米以上的大团，先压实，留着存档当起点），造了 130、160 微米两档的起点和它们的分叉（`data/20261219_large_targets*`），看护的时限改成 3600 秒（第 49 节）。12-20 读档分叉的候选可以写成“逐步的一串”（每一步一段声阱），声阱可以另给强弱，在 130 微米的起点上算了 8 种搬运做法的 40 个分叉（`data/20261220_transport_forks*`，第 50 节）；同一天把搬运的四个方向在第 48 节的 96 个起点、已有的大团起点和新造的 4 个检验用的大团起点上各走了一遍（`data/20261220_new_action_forks*`、`data/20261220_large_test_starts`，共 484 个分叉，第 51 节）。12-21 读档分叉加了“先压一步、再开点形”的两步做法，新造了 8 个进训练的 130 微米大团起点，算了 608 个这样的分叉和搬运的分叉，另算了模型自己挑的 64 个分叉（`data/20261220_large_train_starts`、`data/20261221_two_step_forks`、`data/20261221_picked_forks`，第 53 节）。12-24 做了一个只计时的小测试，量“把仿真器的计算搬到显卡上”值不值得：现在用的大团（289 个粒子、18,500 个泡）上，一个仿真小步 75.5 毫秒，近六成花在“每组泡组内联立解一次”上；把这一块写成了显卡版，接成一个默认不写的开关 `group_solve: "gpu"`（写在运行的 `simulation` 里或站点设置里），打开以后整个小步快 2.00 倍（12 份同时跑时 1.71 倍）；再把第 60 节的 36 条闭环任务打开开关重跑了一遍：模型仍是 17 条到位、没有出事，总用时 30 分 4 秒 → 17 分 52 秒；`configs/generator.json` 和 `configs/site_server.json` 都没有改，用不用等用户定（第 61 节）。12-25 把闭环自己走出来的运行也当成样本用：在 8 个进训练的大团起点上跑了 480 条搬运任务（每个起点 20 个随机目标 × 手工规则、模型、探索控制器三种；一律打开上面那个显卡开关），做完的 474 条运行的 6,511 步用新命令 `closed_loop as_forks` 当成“读档分叉”并进了训练集（`data/20261225_closed_loop_off_centre`、`data/20261225_train_runs_with_closed_loop`；原有的 148,041 行逐个数没变，考试用的四个起点一步都没有进，第 62 节）。
- `worldmodel/model`：**响应模型**和它的训练、检验程序。**对外是一个模型**：输入是这一步的旋钮、主要的团和离它最近的 3 个团，控制器要它回答四件事，前三件各有一个出口：
  1. **这一步会不会失败**（出事，或者团还在而团心一步挪动超过 100 微米；团只掉出去不到一成面积的小分裂从第 54 节起不算出事）：“失败”出口，一个 0–1 的把握（第 52 节加的；默认模型从第 53 节起带这个出口，大团上三对的点形声阱会把团甩出去，靠它在按下之前认出来）。
  2. **团走到哪**：主要的团一步以后变成的团（最多 4 个格子，每个 8 个数），连同“还在不在”“近邻的泡会不会混进来”两个出口（第 15、16、40 节）。
  3. **形状变到哪一档**：一整段的长宽比变化落在五档里的概率，和交给控制器的档次范围（第 43、44、47 节）。
  4. **它自己有多大把握**：三个随机种子各训一份，“失败”的把握和档次的概率用三份合起来的。位置和形状的预测“可能差多少”不看三份的分歧（分歧远小于实际的偏差），看**实测的误差范围**：从闭环记录里量出来、按动作的类别各一个，和模型放在一起（`models/20261222_unit_tolerance/ERROR_RANGE.json`；搬运的位置 22.5 微米，其余动作 7.9 微米；第 59 节）。

  里面是三块：模型 B（团所在位置的声场按旋钮用造样本的同一个公式算好交给它，第 40 节）、只管形状的小网络（模型 B 答出正好一个团时换上它答的形状，合起来叫“组合模型”，第 43 节）、接在小网络后面的档次头（第 44 节）。三块 × 三个种子用同一份数据、同一种分法一起重训、一起检验，整体换或者整体不换。**一条命令重训**：`PY=带 PyTorch 的解释器 bash tools/retrain_unit.sh models/<日期>_unit 训练用的那一批样本 [上一版的文件夹]`，依次做模型 B → 形状小网络 → 档次头 → 整段检验 → 三个种子合抽和档次范围的阈值 → 和默认模型成对比较 → 判据表；给了上一版的文件夹就是接着训；设置在 `configs/unit.json` 和 `configs/model_field_unit.json`（第 52 节）。**默认用的是 `models/20261222_unit_tolerance/seed0/combined`，交给控制器的档次范围的阈值是 0.719**（第 54 节；三个检验程序读模型都用 `shape_net.load_model`：文件夹里有 `shape_net.pt` 就是组合模型，再有 `level_head.pt` 就接上档次头，模型 B 在旁边的 `seed0/base`；档次的概率和档次范围要三个种子一起算，控制器用的“失败”把握也是三份的平均，`seed0`、`seed1`、`seed2` 三个文件夹都要在，合抽的结果和阈值在 `models/20261222_unit_tolerance/CHECK_LEVELS_SCOPE.*`）。它是用这条命令分四回得到的：整体重训的第一版（`models/20261220_unit/`，带“失败”出口，声场多给一个“漩涡数”）一步的位置误差比原来的默认模型（第 49 节的 `models/20261219_fork_trained/all_forks`，阈值 0.797）小两成多，但在 130 微米以上的大团上认不出“点形声阱会甩团”，四条判据过了三条，没有采用（第 52 节）；从它出发，“失败”一项按团的大小加权、补上“先压一步、再开点形”的分叉接着训，四条判据全过，再加上模型自己挑的 64 个分叉接着训一回，判据仍然全过，照“整体换或者整体不换”换成了默认（`models/20261221_unit_continued`，第 53 节）；“分裂”的标签加了 10 % 的容差以后，只把“失败”出口照新标签重训一回（别的出口逐位不变，形状小网络和档次头原样沿用），四条判据仍然全过，换成了现在的默认（第 54 节）。模型是怎么变成现在这样的，按节查：最早的两种模型和“混进来”的出口（第 13、15、16 节）；正式一批样本上的重训（第 38 节）；声场公式层、不再把每片喇叭的强弱和先后直接交给网络、“还在不在”的出口，模型 A、B 各三个种子（第 40、41 节）；想让同一个模型学会形状、挪动却退步（第 42 节）；形状小网络（第 43 节）；幅度按档次学、按档次评，档次范围稳不稳（第 44、45 节）；多读“声阱已开几步”没有采用、训练运行加到 766 条（第 46、47 节）；训练里加进分叉数据重训小网络和档次头（第 49、51 节）；漩涡数（第 50 节）；三块一起重训、“失败”出口、按团的大小加权（第 52、53 节）。12-25 把 480 条闭环任务的 6,511 步并进训练集，从默认模型接着训了三个种子（`models/20261225_unit_off_centre`）：四条判据全过，在 26 条闭环任务上到位 25 条、没有出事（和默认模型一样），可是这一轮要补的盲区没有补上——团离开芯片中心以后强拉长会把它往外推，13 个这样的步实测平均 +5.0 微米，新模型说的平均是 −0.2 微米（线是 2.5）；**默认模型没有换**，换不换等用户定（第 62 节）。12-29 给模型 B 加了一项输入“自由漂移”（不开声时这个团一步自己漂多少，量出来的 2 个数），把 3,780 条带推力的分叉并进训练集，从默认模型接着训了三个种子（`models/20261229_unit_free_drift`）：平放的四条判据全过，可是跑之前定的第一条线没过——带推力的大团样本上，模型说的位移对实际位移的斜率在长条的坑下是 0.61–0.76，圆的坑和全关只有 0.01–0.04（线是每格不低于 0.8）；**默认模型没有换**，下一步等用户定（第 70 节）。用户随后定了改结构：模型 B 的位置答案里直接加“份额 × 自由漂移”——作答的出口多写两个 0–1 之间的份额（坑最陡的方向漏过去几成、最平的方向漏过去几成），方向用公式层算好的（`features.free_drift_share`，`configs/model_field_unit_drift_share.json`），仍从默认模型接着训三个种子、24 遍（`models/20261229_unit_drift_share`）：开训前的两件核对通过，平放的四条判据全过，改过的第一条线过了（长条的坑和全关六格 0.81–0.98），平放的考试 18 条全到位；可是第二条线没过（检验分叉上位置预测落在范围里的比例，像血管那样滑的两个组合只有 60 %、56 %，线是 80 %），第三条线在 5° 那一组少一条（其中一条是程序出错没有算完）；**默认模型没有换**，下一步等用户定（第 71 节）。
- `worldmodel/planner`：**规划程序**和它的测试。给定此刻的泡泡团和想要的泡泡团，在模型里试很多组旋钮，挑出模型认为结果最接近目标的一组。第一次测试用答 4 个团的模型（第 14 节）；接上"主要的团 + 近邻"的模型、只给主要的团打分以后在同样的案例上重做了一遍（第 17 节）。这里还有一个不用模型的测试："只开一对相对的喇叭"，看泡泡团的变形跟不跟着喇叭的方向走（第 19 节）；和一个不走时间步的计算：每个团自己偏爱哪两个音调（"一起呼吸"和"跷跷板"），变形是不是按它排的（集体响应谱，第 20 节）。接着的"保持"测试把音调定在团自己跷跷板频率的 0.8、0.9、1.0 倍，同一组旋钮连着保持 10 步，看团能不能一直顺着连线被拉长（第 21 节）；再用它存下的粒子位置把变形以后的团的跷跷板频率重算一遍：团一被拉长这个频率就往下掉，音调落到它上面以后团就不再被拉长（第 22 节）。按这个结果做了"音调跟着团走"的测试：每一步开始前重新读团此刻的跷跷板频率，把音调定在它的 0.8 倍，和音调不变的做法比（第 23 节）。第 20–23 节这一段（声音怎么压在团上、整团怎么振、声力往哪边使、团怎么变、变了以后又怎样）用同一个团从头到尾走了一遍，画成一张流程图和两段动画（第 24 节）。流程图上声力是"顺着连线拉长、两边往里收"，按这个试了"拉 + 四面压"：拉的那一对之外再开垂直的那一对、让它的波峰压在团上，看团是不是被压长而不是被扯开（第 25 节）。再换一种做法，不拉，改成用外面的声阱压：只开一对喇叭时声阱是一条线，再开垂直的那一对时是一个点，按"线 → 点 → 线"切换，团原样（紧）和摊开（松）各走一遍（第 26 节）。这个办法缺一组把压实的团重新弄松的旋钮，先不算新的仿真，在已有的数据里找了一遍：有，是"波峰压在团上、音调按团的大小取"（第 27 节）。把这组旋钮和声阱接起来真算了一遍：弄松一步、压十步，依次换线形、点形、转过 90° 的线形声阱，压实的中团能先朝一个方向变窄、再朝垂直的方向变窄，不散；不弄松的一点不动（第 28 节）。再把别的配法全面扫了一遍（70 种配法 × 小、中、大的团 15 个起点）：声阱要开强，弄松的音调要按团的大小取，每一档大小都找到了比第 28 节更好的配法，可是最好的都落在扫的范围的边上（第 29 节）。第二轮扫描把声阱加强、把范围往边外延，又挑了 27 个没用过的起点，标准改成"一眼看得出"（长宽比变到 1.5 倍以上）：中团用"弄松一步 + 三对喇叭合成的声阱"做到了明显的形变（15 个起点里 11 个两个方向都明显，每片喇叭不超过单片的上限），大团还没有可靠的配法，小团还没算（第 30 节）。另有一个不在这条线上的验证测试：仿真器里一团粒子被拖着走时，阻力是全部泡泡的阻力加起来；换成把连在一起的一团当成一个实心球来算（"整团阻力"，仿真器里一个默认关着的开关），两种算法各算一遍，看团跟不跟得上挪动的声阱（第 31 节）。用户看完决定预训练改用整团阻力：样本生成器的设置改了，并把第 30 节里"三对喇叭合成的声阱"那一行在整团阻力下原样重算了一遍。结果是只用声阱压时形变和以前一样，弄松的那一步却把团整个甩走、扯散，第 30 节的配法基本不管用了（中团最好的那一种从 15 个起点里 11 个掉到 1 个）；整团阻力下的配法要重新找（第 32 节）。用户接着提出这是因为团不够大：单独长出 2000–16000 个泡（直径 59–155 µm）的团重算，团大了长宽比只多约 0.1，弄松照样把团甩走，大团还会沿零线漂出声阱，这个想法没有被证实；同时试了两种把大团算快的办法（解联立方程时留着旧分解每步只迭代修正；一组放 64 或 128 个泡），加速有限，不建议改正式的分组（第 33 节）。12-14 用户给了一份修改方案，照它把问题一到三做了：粒子的阻力半径换成接触半径、整团阻力换成"粒子间流体相互影响"（都是仿真器里默认关着的开关），摊开的团在声阱里变形快了 6–9 倍，压实的团照样压不动；方案原样的"粒子间流体相互影响"会让压实的团自己流开、自己漂，加了"粘在一起的一块当成不变形的一块"才能用；粒子离开团时速度的突变从 4.5–6.8 倍降到 1.2–1.35 倍；弄松时把团留在原地，"在零点上弄松"不行，"声阱稳着、同时弄松"在 6 个起点里最多 4 个通过，最大的两个团都没通过；样本生成器的设置没有动（第 34 节）。同一天用户又给了"预训练数据生成前的调整清单"，照它把大批生成之前的 14 件事做了：生成器的粘力设为 0、换成第 34 节的新算法，粘成的一块连转动也按整块算（团能带着形状跟着声阱转），样本里随机的动作和对着团的声阱交叉出现并带上标记；粘力一去掉，压实的团直接就能被压变形，"弄松"和第二个音调先放下；改完以后的 48 条小批试算没有达到清单建议的门槛（65 % 的运行提前停下，12.8 % 的样本有团找不到），原因是音调低的步里团一步走得太远，大批生成没有做（第 35 节）。接着照"小批试算之后的改动清单"又改了一轮：粒子走到通道尽头时只让它离场、整条运行接着算，加了通道壁的修正，设计步换了抽法；重跑的 48 条里 47 条走完，但样本里"被设计的动作压变形的团"还不够多，原因是一段设计步里夹着低音调的步，把压出来的形状毁掉（第 36 节）。再照"大批生成前的改动清单"改了第三轮：一段设计步先抽一类音调（六成的段全程在 2 MHz 及以上）、一条运行 30 步、被"粒子互相压进对方"停下的一步把仿真小步减半重算、随机步加一个总音量把声压往低处抽宽；重跑的 48 条全部走完 30 步，高音调的段把团压出了形状，清单定的五行验收里四行达到、一行差 0.01；大批生成等用户发话（第 37 节）。用户 12-15 发话以后，正式的一批开始在服务器上生成；算了 3 小时服务器登不上了，512 条里现在有 53 条，其余还没有算，用它重新训练模型和检验也还没有做（第 38 节）。12-19 加了分叉检验（`fork_states.py`、`fork_test.py`）：同一个状态下让仿真器分别试 14 种声阱、各保持 6 步，看默认模型挑的那一种在仿真器里是不是真的好；变形、搬运两条判据过了，安全那一条照当时的定义没过，每一步都重新挑的闭环那一轮没有做（第 48 节）。12-19、20 照“改动清单（第二轮）”把“出事”改成只认分裂、丢泡、散开（上一轮的安全判据随之通过），在 130、160 微米的大团靶子上做了外推检验和每一步重新挑的最小闭环（`closed_loop.py`）：线形声阱在大团上照样管用，三对的点形声阱把大团甩出去；闭环里变圆做成了，搬运全败（第 49 节）。12-20 照“改动清单（第三轮）”量了每一步团转了多少（`rotation.py`：点形声阱让团转、线形不转，约 8000 个泡以上的团转向相反并且被甩），在 130 微米的起点上试了 8 种用线形声阱搬运的做法（`transport.py`），两条线形声阱轮流开的 B40 胜出；闭环里大团不再用点形声阱、加上这种搬运的动作以后，搬运从 0 条做到 2 条（4 条里），没有一条被甩（第 50 节）。把搬运的四个方向在更多的起点上试了一遍：28–140 微米的团上都管用，160 微米一档不行；把全部候选重新放开时，模型在没见过的大团上照旧第一步就挑点形声阱、把团甩裂，所以大团上仍然要用第 50 节的候选清单（第 51 节）。照“改动清单（第四轮）”给闭环写了不靠候选清单的打分办法（模型说失败把握超过一条界线的候选不参加，`closed_loop.py`）、带参数的线形声阱和搬运的候选（`fork_states.py`）、让模型自己挑下一批分叉去算的程序（`pick.py`）；它们要用带“失败”出口的模型，整体重训的第一版在大团上认不出危险，那一轮没有跑（第 52 节）。照“改动清单（第五轮）”让模型认得出大团上的危险以后，这三样都在机器上跑了：一条界线、候选全部放开的闭环里，模型的 8 条任务 6 条到位，三对的点形声阱每一次都被界线挡掉，这份配置（`configs/closed_loop_expected.json`）是现在大团上能用的闭环配置，不再靠第 50 节的候选清单；模型自己挑的分叉里它事先答错的比随机抽的略多（36 % 对 31 %）；带参数的候选在闭环里占到三成的动作，结束时离目标的代价没有变差，但那一遍多出事 1 条，带参数的配置（`configs/closed_loop_expected_params.json`）没有设成默认（第 53 节）。照“改动清单（第六轮）”给闭环加了两条规则（`closed_loop.py`），带参数的候选照清单不用：一条是团掉出去的面积不超过 10 % 的分裂不算出事（闭环里另按累计算），用上了，闭环里不再因为掉 1 个粒子结束；另一条是控制器往前看两个动作（配置的 `plan.depth`），它把两个长的团的搬运推近了（离目标 98.6 → 57.5、88.7 → 30.6 微米），却把两个圆的团原来 6、7 步到位的搬运拖到步数用完，四条判据只过一条，控制器仍只看一个动作（第 54 节）。照“改动清单（第七轮）”在闭环上面加了一层全局规划（配置的 `plan.global`）：任务开始时先排一列路标（团应当先到的小目标），控制器每一步只管靠近下一个路标。第一版“先到位置、再修形状”四条判据全过，成了默认（`two_stage`）；第二版用模型做图搜索排路标，到位的任务从 6 条掉到 4 条，没有通过。两版都把两个长的团搬到了离目标 24–32 微米（不规划时 89–99 微米），可是没有一条到位；任务剩下的步数装不下的动作从这一轮起不参加挑选（第 55 节）。照“改动清单（第八轮）”把两层的分工定下来：规划层只交一张路标表（每个路标是一个状态，写明管哪些量、到了以后保持不保持），不排动作、不用模型；控制层照走表的规则定当前路标，模型的预测全部在这一层用。默认的表就是第一版规划器（`plan.global` = `two_stage`），在旧记录的 31 个决策点上和它全部相同。给控制层补的两样都没有成为默认：往前看两个动作、每个动作之后都算分（`plan.score` = `running`）的那一遍每一步挑的动作和只看一个动作时相同；搬运的提前量按离路标还差多远自动调（`transport.ahead_min_um`）要先量过才用，量出来提前量 10、20、30 微米的搬运都不出事、挪多远跟着提前量走，可是落点偏差只有 10 微米一档在清单定的 10 微米以内，照清单不成立。报给用户以后，把用自动调的两遍闭环当作只报告的试验补跑了（下限 10 微米）：到位的任务从 6 条变成 7 条，没有出事，一个长的团的搬运第一次到位，另一个的位置进到离目标 4.3 微米、可是步数用完。那一轮里默认的配置没有改（第 56 节）。用户随后定了三件事（“第九轮（小改动）”）：自动调提前量定为默认（`transport.ahead_min_um` = 10，依据只有上面那一遍闭环）；往前看两个动作不启用；搬运任务的步数上限从 12 步放宽到 20 步（`tasks.move.steps`），上限只当作喊停的规则，“用了几步”当成绩报告。光改配置时 20 步的上限起不了作用（四个检验起点的存档只给闭环留了 12 步的动作表），经用户同意改了一处程序，把从起点分出来的运行的动作表加长（`datagen/generate.py` 的 `lengthen`，起点不动）。用新的默认配置重跑的一遍：模型的 8 条任务全部到位、没有出事，那个长的团的搬运第 13 步到位；12 步以内到位的仍是 7 条，和上面那一遍逐步相同（第 57 节）。这 8 道题上的成绩有一个弱点：提前量、步数上限、路标表都是看着这 8 道题的结果定的。所以照“第十一轮”把模型、候选、控制器全部冻结，在同样四个起点上换了 5 组没有参与过任何选择的新目标做了一次确认考试：往回搬 150 微米、搬 300 微米、横着挪 100 微米、长的团变圆、搬过去再变形，一共 18 条任务。模型的 18 条到位 17 条、没有出事，跑之前定的两条线（出事 0 条、到位不少于 15 条）都过；手工规则 18 条都到位。模型没到位的一条是圆的团“搬过去再拉长”：拉长的动作顺带把团往前推，位置一出圈控制器就用搬运去修，搬运又把团压回圆的，步数就这样用完。这一条照原样记作这套方法现在的边界，没有为它改任何东西（第 60 节）。照“第 12 轮改动清单”定了两条规矩：130 微米一档的大团闭环一律打开显卡开关；成绩只按一批任务的总数读（到位条数和它的 95 % 区间、出事条数、总步数），不逐条比。同一轮加了只用来收数据的探索控制器（`model_explore`：每次决策有两成的机会从没被挡掉的候选里随机挑一个），任务可以照配置里的目标清单列（`tasks.goals`）。在 8 个进训练的起点上跑的 480 条任务：手工规则和模型都是 160 条到位 159 条（分不清），总步数 2,247 对 1,930；探索控制器到位 152 条；三种都没有出事。另外离线学了一个“还差几步”的函数（`planner/steps_to_go.py`，只在已有记录上检查，不接进闭环）：排序相关 0.73（手写打分 0.59），16 道搬运题的第一次决策 15 道挑搬运，跑之前定的两条线（16 道全对、相关不低于 0.85）都没到，照清单只记录（第 62 节）。
- `worldmodel/figures`：给一批样本、给模型的检验结果、给规划程序的测试画图、做动画。
- `worldmodel/vessel`：**“血管环境”这一阶段的程序**（2026-12-27 起）。以前的研究都在薄片芯片上做；这一阶段改成在块体里放一段真实形状的血管（BraVa 数据 BG001 号右大脑中动脉的一段，1:1；血管的数据在另一个工程 `new_human_vessel_flow` 里，只读），helmet 围着这一段重新设计，把研究搬到三维。第一步只做了两件：场景定义（`scene.py`：取哪一段、场景坐标、三个工作点，写成几份小文件）和 helmet 的声场设计研究（`helmet_design.py`：四种 16 片圆片的布置在三个工作点、三个方向上“管得住的程度”“够不够得着”“放不放得下”）。只算几何和声场，不跑仿真、不造数据、不训练；仿真器和默认模型都没有动（第 63 节）。第二步“把团放进这段血管里”先做了前一半：helmet 定成上下两圈各 8 片、整体平移跟着团走，新装置的圆片清单和各项定下的数在 `configs/vessel_rig.json`；`force_account.py` 算“力的账”——不推进时间，在冻结的团上直接求力，沿路线每一处比“需要的力”（浮力沿管顶的分量 + 搬运的阻力）和“候选的声阱能给的力”。闭环（团在三维的管腔里跑起来）还没有做（第 64 节）。用户看过这份账以后定了三件事（12-28）：新阵列上圆片的开法从固定的配方换成“按需要求解”（`worldmodel/planner/pits.py`：每个候选先翻译成“要一个什么样的坑”，再对手上的圆片清单解出每片的强弱和先后，对任何圆片清单都是同一段程序），“能给的力”只算声场直接给的那一部分，血管里的闭环推迟；先在薄片芯片上做了两个一次只换一样的小试验——“只加坡”（把芯片斜过来，没过线：团稳不住）和“只换阵列”（新开法过线）。照事先定好的读法，下一步是先改“坑停在哪”的规矩（第 65 节）。用户随后定了怎么改：控制器记一个“漂移量 b”——模型每一步没算到的那一截，用它修正预测、摆声阱（`worldmodel/planner/closed_loop.py`，闭环配置里写了 `drift` 一节才起作用）；求解里“竖直斜率为 0”也放宽成了可设项（`traps.vertical_max`）。带着 b 重做“只加坡”：只靠反馈时 5° 过线、10° 没过，团在目标两侧来回，卡在两种只开一对的坑上；平放的考试 18 条全到位（第 66 节）。用户看过以后定了：b 留着，只开一对的坑不再偏开团心；三对的长条坑“稳住时摆在哪儿”多一种积分控制的做法——把“团心离路标还差多远”一点一点攒成“坑要多偏开的量”（偏移量 c；闭环配置的 `drift.held`、`drift.integral`）。带积分控制的做法在芯片的 helmet 上 0°、5°、10° 都过线，平放的考试 18 条全到位；搬到新阵列再斜 10° 的排练 12 条里 9 条到位，另 3 条被“漩涡数超过 0.05 就停”的检查拦停，没过线——按需要求解迭代 50 轮时，零线离 45° 的整数倍 15° 以上的坑有一部分带漩涡；“让模型懂坡”的方案（只写）在同一节末尾（第 67 节）。用户定了轮数不动，改两处：求解里加“漩涡数的要求”（`traps.swirl_max`：长条的坑在坑底周围 17 个点上，沿零线方向的声压斜率不超过坑的陡度的 0.015 倍），闭环的漩涡检查从“整条任务停下”改成“只挡掉过线的候选”（闭环配置的 `candidates.swirl_blocks`）。离线核对两条线都过；排练重跑 12 条里 11 条到位、都跑到底，新阵列上平放的考试 18 条全到位，没有一个候选被挡掉。照事先说好的读法，带积分控制的做法定为有坡时的默认（`configs/vessel_rig.json` 的 `closed_loop.on_slopes`）；进血管前的清单和补数据方案的答复写在同一节，都没有开跑，先后等用户定（第 68 节）。用户定了两件事同时开始。补数据：模型多一项“自由漂移”的输入、带坡的分叉怎么造、四条线怎么算都写完并传到了租的机器，先试了 24 条分叉；其中 4 个团指错了起点的那一份（细颗粒的），改用粗的那一份重估约 8.7–10.1 小时，正式的没有开跑，等用户定。进血管的程序第 1–4 项在笔记本上写完：helmet 跟着团平移（`run_changes.helmet.follows`）、声压上限的点换成对准点周围的球（`helmet.cap_points`）、管壁（仿真器里壁改成每个粒子自己的一组平面，血管的三角面管壁由 `MeshCavity` 给；只在笔记本上，没有提交）、闭环这一头（`planner/legs.py` 连着走，`vessel/lumen.py` 把血管接进闭环）；每改完一处回归都是每一步相同，斜着的芯片上和血管里 W1 处各试走了一次都走到底。“连着走”的试验和血管里的闭环没有跑（第 69 节）。12-29 用户换了一个做法：不再为新环境逐个加修正，把“换环境”交给模型的两个输入——`wall_strength`（管壁把团减慢多少）和自由漂移——和一个从最近几步估这两样的办法（`planner/estimate.py`）。造数据时推力和 wall_strength 一起随机取：推力比 = 浮力沿壁面的分量 ÷ 三对长条坑的最大拉力（`planner/thrust.py`），芯片可以朝任意方向斜（`simulation.tilt_toward_deg`）。输入核对通过，4,640 条带推力的分叉跑完（进训练的 3,780 条，4 个考试起点的 860 条只检验），新模型训了三个种子，第一条线没过，照约定停下来报数；第二到第四条线、估计办法的离线检验、“连着走”都没有跑（第 70 节）。用户看过以后定了三件：默认模型的“连着走”现在就跑；模型改成把自由漂移直接加进位置的答案（见上面“模型”一段）；第一条线改三处。默认模型的“连着走”（芯片斜 10°、壁面像血管那样滑、默认模型 + 漂移量 b + 积分控制）8 条都在中途因为“一步挪动超过 100 微米”结束，两条过关线都没过：模型说长条的坑能把团留住，实际团顺着推力滑了 98–142 微米。新模型改过的第一条线和第四条线过了，第二、三条线没过，照约定停下，新模型的“连着走”没有跑（第 71 节）。

仿真器（`new_microbubble_aggregation`）和设备上用的跟踪程序（`new_microbubble_experiment/experiment/microbubble_tracking/bubble_tracker.py`）是外部依赖，靠 `PYTHONPATH` 找到，这里不复制它们的源码。

## 1. 一条样本是什么

一条**运行** = 一个起始状态 + 30 步旋钮（共 3.06 秒；2026-12-14 第 37 节起，这以前造的样本是 20 步、2.04 秒）。一步旋钮 = 一条**样本**：

| | 内容 |
|---|---|
| 旋钮 | 音调（54 个里取一个）、16 片各自的强弱（0 到 1，关着 = 0）、先后（相位）、时长（固定 0.102 秒）。强弱是按声压定的：强弱 = 1 指只开这一片时在对准点出 6 kPa，每个音调都一样（到真机上怎么换算见第 3 节）。随机步的强弱里已经乘进了这一步的**总音量**（一半的随机步是 1，另一半在 0.1–1 里取；2026-12-14 起，第 37 节） |
| 通道壁修正的强弱 | 这条运行抽到的一个数（0–1.5，整条运行不变；2026-12-14 起，第 36 节），样本文件里叫 `wall_strength`，更早的样本没有它，读进来按 0 算。模型配置里 `features.wall_strength` 为真时它和旋钮一起交给模型 |
| 之前的泡泡团 | 这一步开始那张画面里面积最大的 4 个；每个 8 个数（位置 2、面积、长、宽、方向、腰、实心度）+ 上一步挪了多少（2 个数） |
| 之后的泡泡团 | 这一步结束那张画面里，由这 4 个变来的团，最多 8 个格子，面积大的在前；每个 8 个数 |
| 另外存着、不喂给模型 | 圆度、等效直径、弯、是否碰到画面边、4 个之外的暗区面积、画面里一共几个团；这一步是哪一类动作的那些标记（第 35、36 节）；这一步的总音量（`loudness`，设计步和捞回来的一步记 1）、这一步所在的设计段是不是高音调的段（`high_tone_hold`）、这一步是把仿真小步减半几次以后算成的（`substep_halvings`；这三个见第 37 节）；每个团的泡在这一步里有几成从尽头离了场（`left_fraction`）、几成还在场但到了画面外面（`outside_fraction`）、这一步一共多少个泡离场（`left_bubbles`；第 36 节） |

位置都从 helmet 的对准点量起，单位微米：`along` 沿竖通道，`across` 横跨通道。

**谁由谁变来**按泡的去向定：仿真里知道每个粒子在每张画面里落在哪个团的轮廓里，之后的某个团里只要有泡原来在之前的某个团里，就算由它变来。泡泡团的位置和形状仍然是跟踪程序量的。不用跟踪程序记的"合并、分裂"事件，是因为两个团在一帧（20.4 毫秒）之内并到一起时，跟踪程序的编号接不上（例子见 `figures/20261208_first_batch/fig_lineage.png`）。

**第二种取法：主要的团 + 近邻**（第 15 节的模型用；从跑完的运行重新取，不重跑仿真）。每一步里面积最大的 4 个团各当一次"主要的团"，一个主要的团一条样本：

| | 内容 |
|---|---|
| 旋钮 | 同上 |
| 交给模型的团 | 4 个：第 0 个是主要的团，后面是离它最近的 3 个团，不论大小，从近到远；每个团的数同上。远近量边到边：中心距 − 两个团的等效半径 |
| 要答的团 | 这一步结束那张画面里由主要的团变来的团，最多 4 个格子，面积大的在前；每个 8 个数 |

## 2. 一条运行是怎么造出来的

1. **画面位置**：画面（4 倍物镜，1280 × 720 像素 = 2228 × 1253 微米，长边沿竖通道）的中心在通道中线上、离对准点 ±1.9 毫米内随机取，一条运行里不动。
2. **起始状态**（`starts.py`）：1–4 个大团（每个 64–2000 个泡，按对数均匀取：64–128、128–256……每翻一倍的那一段抽到的机会一样多；范围和抽法都是配置里的数）+ 2–64 个小团（面积是大团平均面积的 10–65 %），随机放在"相机看得到"和"仿真器有壁"两段重叠的那部分竖通道里，贴着通道顶。每个团自己分组（组数 = 泡数 / 16；"同拍 + 紧凑"，用 2.75 MHz 的试探声排），一组泡变成一个粒子。
3. **旋钮**（`helmet.py`、`designed.py`）：每一步全部重新随机抽；2026-12-14 起另按这条运行的动作表，把其中一些步换成对着某个团的声阱（设计步，第 36 节；一段设计步的音调先抽一类，“只在 2 MHz 及以上的 16 个里取”或“在全部 54 个里取”，段里每一步在这一类里各抽各的，第 37 节）。随机步另抽一个总音量，把这一步 16 片的强弱一起乘小（第 37 节）。每条运行另抽一个通道壁修正的强弱（0–1.5），整条运行不变。
4. **仿真**（`simulate.py`）：原样调用仿真器预训练档的积分循环（集体耦合带时延、编译的接触步、浮力、竖通道四面壁）。声源是 helmet 的 16 片圆片（每片的声束形状由仿真器的 `WaterDiscs` 算，在显卡上算）；每个成员泡的振动查一张一次建好的大表（`vibration.py`），再由仿真器的 `GroupedResponse` 合成每个粒子的振动（每组泡组内联立解一次；`simulation` 里或站点设置里写 `group_solve: "gpu"` 时这一块在显卡上算，默认不写，第 61 节）。
5. **相机画面和跟踪**（`camera.py`）：每 20.4 毫秒把粒子画成一张相机画面（模糊、噪声按 4 倍物镜实测），用设备上那个跟踪程序找出泡泡团。
6. **取样本**（`samples.py`）：每 5 张画面是一步，按第 1 节的定义取样本。

粒子走到有壁那段竖通道的尽头时离场（2026-12-14 起，第 36 节）：只把这个粒子拿掉，它之后的位置记成空值，这条运行接着算；这以前是整条运行停在那里（仿真器的保护规则 `PRETRAIN_WALL_GUARD`）。一条运行在四种情况下不到 30 步就结束：画面里连着 3 步一个团都没有；全部粒子都离了场；场里还有粒子但不到 4 个（仿真器算团的形状至少要 4 个粒子；2026-12-15 起，第 38 节）；仿真器喊停。仿真器喊停现在见到的一种是它的另一条保护 `PRETRAIN_OVERLAP`：一个小步算完以后有粒子互相压进了对方（第 36 节）。被这条保护停下的一步，生成器先回到这一步开头，把仿真小步减半重算，最多减半两次（0.255、0.1275 毫秒；2026-12-14 起，第 37 节）；两次以后还停，才结束这条运行。已经跑完的整步照常取样本，没跑完的那一步不要。

## 3. 用到的数

全部写在 `configs/generator.json`，每一块都有一句用途说明。想让某一批只改其中几个数，不用动这个文件：另写一个小的改动文件交给 `batch`（见第 4 节），格式是"哪一块 → 哪几个数"，例如 `{"start": {"bubbles_per_group": 16}}`；每条运行的 `RUN.json` 里记着它实际用的整份配置。

和泡泡团大小、分组有关的数都在 `start` 这一块：

| 数 | 现在的值 | 含义 |
|---|---|---|
| `large_clump_bubbles` | `[64, 4000]`（2026-12-14 起，照调整清单 C3 的建议先取，等用户确认；这以前是 `[64, 2000]`） | 每个大团的泡数范围；写 `null` = 用仿真器策略文件的 64–255 |
| `large_clump_draw` | `log_uniform` | 在这个范围里怎么取：`log_uniform` 按对数均匀取（每翻一倍的那一段抽到的机会一样多，大的团少一些）；`uniform` 均匀取 |
| `bubbles_per_group` | 16 | 一组几个泡（一组变成一个粒子） |
| `group_cap_m`、`group_scale_m` | 7.56 微米、7.56 微米 | 分组时一组最多伸多远、"紧凑"按多大的尺度算；一组的泡数变了，这两个数按泡数的立方根跟着变（8 个：6 微米；32 个：9.52 微米） |

这四个数原来是 8 个泡一组、6 微米、大团 64–255 个泡均匀取；第 7–10 节的样本和测试都是那时做的。第 11 节的对比之后改成现在的值，第 12 节是用它们跑的正式一批。早先两次测试（小步长对照、大团计时）的程序里写着当时的起始规则，重跑它们仍是当时的条件。

**用户定过的**：helmet 芯片的通道 = 现在的 T 形通道（`inputs/apparatus_t_channel_16x11x6.json`），对准点 = 竖通道中点，画面长边沿竖通道；helmet v7 的 A 方案（16 片，直径 10 毫米，`inputs/helmet_v7A.json`）；音调 100 kHz–2.75 MHz 每 50 kHz 一个；每一步旋钮全部重抽；大团 1–4 个、每个 64–2000 个泡按对数均匀取，小团 2–64 个、小团面积 10–65 %；分组 = 泡数 / 16、同拍 + 紧凑、2.75 MHz 试探声、每个成员泡都查表；4 倍物镜画面、画面中心 ±1.9 毫米；最多 4 个团交给模型、8 个格子作答；仿真小步 0.51 毫秒（一步旋钮 = 200 个小步，一条 30 步的运行 = 6000 个小步）；旋钮的两个声压数：`single_disc_pressure_at_aim_Pa` = 6 kPa（强弱 = 1 时，只开这一片在对准点产生的声压，每个音调都一样）、`largest_pressure_in_stem_Pa` = 30 kPa（一步里竖通道内声压最大处超过它时，这一步所有圆片的强弱一起按比例调小）。

**我定的假设值**（没有经过确认）：

| 数 | 取值 | 含义 |
|---|---|---|
| `on_probability` | 0.5 | 每片圆片这一步开着的概率 |
| `step_s`、`steps_per_run` | 0.102 秒、30 步（2026-12-14 第三轮改动清单定的；这以前是 20 步） | 一步多长、一条运行几步。30 步是为了让 6–12 步的长段不那么常被运行的最后一步截短（第 37 节） |
| `knobs.loudness` | `full_probability` 0.5、`range` [0.1, 1]（2026-12-14 起，照第三轮改动清单的建议先取，等用户确认） | 随机步的总音量：每一步有一半的机会是 1；否则在 0.1–1 里按倍数均匀取（0.1–0.22、0.22–0.46、0.46–1 三段机会一样多）。这一步 16 片的强弱都乘上它，再过 30 kPa 的上限。设计步和捞回来的一步不乘。配置里没有这一项 = 不乘，抽到的旋钮和以前逐位相同（第 37 节） |
| `save_every_steps` | 40 | 每 20.4 毫秒存一次位置（一步 5 张画面） |
| `radius_step_m` | 0.01 微米 | 泡的半径只取清单上的值（0.80–3.00 微米共 221 个），大表才能所有运行共用 |
| `top_pressure_Pa` | 35 kPa | 大表填到多高的声压 |
| `adhesion_per_bubble_pair_N` | 0（2026-12-14 起；这以前造的样本是 6 pN） | 每对相碰的泡之间的粘力；粒子之间的粘力按"每单位切开的面上拉力相同"换算。6 pN 没有量过，用户 12-14 决定预训练不考虑粘力、留到真机实验再定（第 35 节） |
| `stem_end_margin_m` 等 | 400 微米等（2026-12-14 起；这以前离两端是 50 微米） | 起始时泡泡团离有壁段两端、侧壁、彼此之间留的距离 |
| `simulation` 里的 `cluster_drag`、`particle_drag` | `rpy_bonded_turn`、`contact`（2026-12-14 起；12-08 那批两项都没有写，12-13 起是 `body`） | 团在水里受的阻力怎么算：粒子的阻力半径用接触半径，粒子之间算流体相互影响，粘在一起的一块连平移带转动都当成不变形的一块（第 34、35 节）。`rpy_bonded_turn` 是我照调整清单的话换的，等用户确认 |
| `designed` 一块 | 见第 36 节"生成器现在怎么抽动作"；音调的抽法见第 37 节"改动 1" | 一条运行里设计步占几成、三种声阱、一段保持几步、沿用同一个团、扰动、捞回来的一步（2026-12-14 起；这以前的样本全是随机步。同一天按"小批试算之后的改动清单"改过一次抽法，第 35 节记的是改之前的） |
| `simulation.overlap_halvings` | 2（2026-12-14 起） | 一步被仿真器的保护 `PRETRAIN_OVERLAP` 停下时，回到这一步开头把仿真小步减半重算，最多减半这么多次；不写 = 不重算，整条运行停在那一步（第 37 节） |
| `simulation.open_ends` | `true`（2026-12-14 起） | 粒子走到有壁那一段的尽头时只让它离场，整条运行接着算（第 36 节）；不写 = 以前那样整条运行停下 |
| `wall.strength_range` | `[0, 1.5]`（2026-12-14 起） | 通道壁修正的强弱，每条运行在这个范围里均匀取一个：0 = 没有修正，1 = 圆管公式的估计（第 36 节）。范围是清单建议的起点；配置里没有 `wall` 这一块 = 不修正 |
| `run_end.empty_view_steps` | 3（2026-12-14 起） | 画面里连着这么多步一个团都没有时，这条运行提前结束；配置里没有这一块 = 不提前结束 |

两个声压数的来由（都不是从真 helmet 上量出来的）：

- 和真实芯片挂钩的数只有一个：15–20 kPa，第一块 T 形通道芯片上（2.75 MHz，只开一片）条纹最强处的声压。它是这样得到的：仿真里取 15 kPa 时，散开的泡聚到条纹上的快慢和录像一致，录像落在 15 和 20 kPa 之间；不是用探头量的。
- 30 kPa 是 15 kPa 的两倍，给"比那块芯片更响"留的余量（两倍是我取的，没有更硬的依据）。12-06 的旋钮表对比取的是 7.5、15、30 kPa 三档，查表和现算也只对比到 30 kPa（7 个音调），所以 30 kPa 同时是对比过的范围的上沿；大表填到 35 kPa，声压超出大表时程序报错停下。上限管的是竖通道里声压最大的那一处，泡不管走到通道里哪里都在这个范围里。
- 6 kPa 是让"通道里最响的那一处"落在那块芯片的水平上、同时上限几乎不起作用的取值。16 片随机开关、强弱和先后随机时，最响处约是"一片的声压"的 3 倍（中位数，随音调 1.9–3.2 倍），最大的 1 % 才到约 5 倍（4.2–5.3 倍）。取 6 kPa：最响处中位数 17.8 kPa，1.3 % 的步被上限调小。取 3 kPa：中位数 8.9 kPa，98.7 % 的步比那块芯片轻；取 9 kPa：34 % 的步被调小；取 12 kPa：70 %（`fig_loudness_choice`）。5–7 kPa 都符合同样的理由，6 是取的整数。
- **强弱是按声压定的，不是按电压定的。** 强弱 = 1 的意思是“只开这一片时，对准点的声压是 6 kPa”，每个音调都一样。真的喇叭在不同音调上每伏出的声压不一样（没有量过），所以到真机上要换算：强弱 = 这一片的电压 × 这个音调下每伏在对准点出的声压 ÷ 6 kPa。“每个音调下每伏出多少声压”要在真机上标定；标定以前，样本里的强弱不能直接当成电压用（第 37 节）。
- 这两个数合起来决定泡实际处在多大的声压里：泡所在位置的声压是竖通道里最大声压的 0.44 倍（中位数；10 %–90 %：0.17–0.80 倍）。第一批样本里泡所在位置的声压中位数 7.4 kPa，90 % 在 14.0 kPa 以下，超过 15 kPa 的占 7.3 %（`fig_loudness`）。

仿真小步 0.51 毫秒的来由：仿真器每个小步做一件事——按粒子此刻的位置算出力，假设这一小步里力不变，把粒子挪过去，再重新算力。小步越细算得越准，用时和小步数成正比。0.51 毫秒是仿真器的普通步长。第一批样本用的是 63.75 微秒（它的 1/8，2026-11-10 为"每个泡单独算、要看清泡团怎么裂"的运行定的：规矩是有泡一步挪超过半径三成的小步不超过 5 %）。预训练要的是趋势和算得快，所以做了两次对照，之后改成 0.51 毫秒：

- 小对照（`data/20261208_step_size/`，图 `figures/20261208_step_size/fig_step_size`）：7 个起始状态 × 前 3 步旋钮 = 21 条样本，小步 31.875–510 微秒，以最细的为参照。样本说的事（有没有分裂、合并，用了几个格子）和参照一样的条数：63.75 微秒 17 条，127.5、255、510 微秒各 16 条；0.1 秒后粒子位置和参照相差（各起始状态的中位数）0.2 微米和 2.2–2.5 微米（相机一个像素 1.74 微米）。有粒子一步挪超过自身半径三成的小步，63.75 微秒时占 0–2.9 %，510 微秒时占 2.7–92 %。
- 整批对照（第 8 节）：同样的 512 个种子用 0.51 毫秒重跑，整批的规律和第一批一致，用时是第一批的 21 %。

## 4. 怎么跑

环境：仿真器的 Python 环境，另加 `opencv-python-headless==4.10.0.84`（跟踪程序要用；和实验工程跟踪环境同一个版本）。

```bash
cd /home/lzy/projects/new_microbubble_world_model
export PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation:/home/lzy/projects/new_microbubble_experiment/experiment/microbubble_tracking
PY=/home/lzy/projects/new_microbubble_aggregation/.venv/bin/python

$PY -m worldmodel.datagen.generate table   configs/site_laptop.json                    # 建振动大表（只需一次）
$PY -m worldmodel.datagen.generate run     configs/site_laptop.json OUT_DIR SEED [STEPS [CHANGES_JSON]]  # 跑一条（STEPS：只跑前几步）
$PY -m worldmodel.datagen.generate batch   configs/site_laptop.json OUT_DIR FIRST LAST WORKERS [CHANGES_JSON]  # 成批跑种子 FIRST … LAST−1
$PY -m worldmodel.datagen.generate collect OUT_DIR                                     # 汇总成 dataset.npz
$PY -m worldmodel.datagen.generate retake  OUT_DIR WORKERS                             # 从跑完的运行按"主要的团 + 近邻"重新取样本（写 dataset_main_clump.npz；不重跑仿真）
$PY -m worldmodel.datagen.generate prefix  configs/site_laptop.json RUN_FOLDER STEP OUT_DIR           # 读档分叉（第 48 节）：把一条算完的运行重算到第 STEP 步开始之前，留下存档（OUT_DIR/prefix/run_<种子>/）
$PY -m worldmodel.datagen.generate fork    configs/site_laptop.json STATES_JSON OUT_DIR STATE CANDIDATE   # 清单里第 STATE 个起点换成第 CANDIDATE 个候选动作再走几步（OUT_DIR/runs/run_<分叉的编号>/）
$PY -m worldmodel.datagen.generate forks   configs/site_laptop.json STATES_JSON OUT_DIR WORKERS       # 成批跑清单里全部的 prefix 和 fork；之后照常 collect、retake

$PY -m worldmodel.figures.batch configs/site_laptop.json DATA_DIR FIG_DIR              # 四张图
$PY -m worldmodel.figures.timing DATA_DIR FIG_DIR                                      # 计算时间花在哪里（fig_time）
$PY -m worldmodel.figures.loudness configs/site_laptop.json DATA_DIR FIG_DIR           # 两个声压数（fig_loudness、fig_loudness_choice）
$PY -m worldmodel.figures.movie configs/site_laptop.json DATA_DIR FIG_DIR SEED [SEED …]   # 每条运行一个 mp4
$PY -m worldmodel.figures.compare DATA_A DATA_B [DATA_C …] FIG_DIR                     # 几批样本（同样的种子、只有一个设置不同）的规律对比，都和第一批比（fig_compare）
$PY -m worldmodel.figures.groups  DATA_A DATA_B [DATA_C …] FIG_DIR                     # 一组几个泡不同的几批放在一起看（fig_group_size）
$PY -m worldmodel.figures.sizes DATA_DIR REAL_NPZ FIG_DIR                              # 泡泡团的大小和真实录像对比（fig_sizes）

$PY -m worldmodel.datagen.practice configs/model.json DATA_DIR PRACTICE_DIR             # 给响应模型出练习题（第 13 节；PRACTICE_DIR 必须是新文件夹；给哪个样本文件出题看配置的 data.file）
```

响应模型的训练和检验用带 PyTorch 的环境（实验工程里已有的 `experiment/.venv_baseline312`：Python 3.12、torch 2.5.1 CPU 版；没有新装任何包），只需要本工程在 `PYTHONPATH` 里；画图仍用仿真器的环境，要读模型现算的几个画图程序除外（下面命令里写着 `$TORCH_PY` 的）：

```bash
TORCH_PY=/home/lzy/projects/new_microbubble_experiment/experiment/.venv_baseline312/bin/python
PYTHONPATH=. $TORCH_PY -m worldmodel.model.train configs/model.json DATA_DIR MODEL_DIR     # 训练（MODEL_DIR 必须是新文件夹）；换成 configs/model_main_clump.json 就是"主要的团 + 近邻"的模型（第 15 节），configs/model_mix_in.json 是再加上"混进来"出口的（第 16 节），configs/model_field.json、configs/model_field_no_plates.json 是声场由公式算好交给模型的两个（第 40 节；PYTHONPATH 里不需要仿真器），configs/model_field_shape_loss.json、configs/model_field_shape_rollout.json、configs/model_field_shape_history.json 是在后一个上面一档一档加东西、让它学形状变化的三档（第 42 节）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.shape_net configs/shape_net.json DATA_DIR BASE_DIR OUT_DIR [--train-runs-fraction 数]   # 给训练好的模型 B（BASE_DIR）另训一个只管形状的小网络（第 43 节；OUT_DIR 必须是新文件夹，写 shape_net.pt、TRAINING.json、BASE.json）；OUT_DIR 之后和别的模型文件夹一样交给下面三个检验程序，读出来就是组合模型。换成 configs/shape_net_held.json 就多读一个输入“声阱已开几步”（16 个输入，第 46 节，没有采用；shape_net.pt 里存着读哪几个输入，以前存的没有这一项，按 15 个读）；--train-runs-fraction 只用这么多成的训练运行（384 条按固定的顺序取前面的，0.25、0.5 是 96、192 条，少的那份包在多的那份里；数据量—准确率曲线用，第 46 节），用了哪几条记在 TRAINING.json 的 train_runs 里
PYTHONPATH=. $TORCH_PY -m worldmodel.model.level_head configs/level_head.json DATA_DIR SHAPE_DIR OUT_DIR   # 给组合模型（SHAPE_DIR）的小网络接一个档次头，只训练这个头（第 44 节；OUT_DIR 必须是新文件夹，就是带档次头的组合模型：shape_net.pt、BASE.json 从 SHAPE_DIR 复制，写 level_head.pt、TRAINING.json）；换随机种子用只改了 training.seed 的拷贝（models/20261218_shape_levels/configs/level_head_seed<k>.json，种子 k 的头接种子 k 的组合模型）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.check MODEL_DIR DATA_DIR [--largest-fraction-min 0.5]   # 在测试运行上检验；加 --largest-fraction-min 就不用已经分散的步的样本，结果写进带 _SCOPE 的文件（CHECK_SCOPE.json、PREDICTIONS_SCOPE.npz），原来的不覆盖（第 43 节；下面两个程序同样）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.check_by_tag MODEL_DIR DATA_DIR [--largest-fraction-min 0.5]   # 把检验结果按样本里存下的标记分组再报一遍（第 38 节；先用同样的范围跑过 check；写 MODEL_DIR/CHECK_BY_TAG.json、CHECK_BY_TAG.npz）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.check_holds MODEL_DIR DATA_DIR [--largest-fraction-min 0.5]   # 整段检验（第 42 节）：在测试运行里高音调、对着主要的团的保持段上（一段从头到尾跟着同一个团，按团的编号往下接，第 44 节），让模型接着自己的答案一步步往下答，看整段压长了多少答得对不对，和保持段结束时的位置误差（第 43 节加的）、整段的五档答对率（第 44 节加的）；带档次头的模型再在测试段、验证段上各抽样连推 100 份，给出这个种子的五档概率（写 MODEL_DIR/CHECK_HOLDS.json、CHECK_HOLDS.npz）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.check_levels OUT_DIR SEED_DIR [SEED_DIR …] [--largest-fraction-min 0.5]   # 三个种子合抽（第 44 节；先给每个 SEED_DIR 用同样的范围跑过 check_holds）：五档概率的指标、校准过的 90 % 档次范围、可靠性表；写 OUT_DIR/CHECK_LEVELS.json、CHECK_LEVELS.npz（带范围时是 CHECK_LEVELS_SCOPE.*）；几秒
PYTHONPATH=. $TORCH_PY -m worldmodel.model.hold_paths OUT_NPZ DATA_DIR MODEL_DIR [MODEL_DIR …] [--largest-fraction-min 0.5]   # 测试保持段每一步以后真实的、连推一次的、抽样连推 100 份的长宽比变化（第 44 节；例子动画的 e 行用；MODEL_DIR 是各个种子的带档次头的组合模型）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.compare_holds OUT_JSON --old DIR [DIR …] --new DIR [DIR …]   # 新旧两组模型（一般各三个种子）在同一批测试保持段上成对比整段的结果（第 46 节；每个 DIR 先用同样的范围跑过 check_holds，两组的段必须相同，否则报错）：整段误差、五档答对率、平均差几档、排序相关，新 − 旧的差和 95 % 范围（按测试运行整条重抽 2000 次），按段长（4–6 步、7 步以上）分开的整段误差；两组都带档次头时（第 47 节）再比合抽的档次概率：五档对数损失、“至少变长”的 Brier 分数、最可能的一档答对、档次范围的覆盖和几档（每组的阈值在自己的验证段上定，两组的验证段必须相同）；写 OUT_JSON；几秒
PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation $TORCH_PY -m worldmodel.model.field_check CONFIG_JSON DATA_DIR OUT_DIR   # 声场公式层的三项核对（第 40 节；CONFIG_JSON 要有 features.local_field；要仿真器在 PYTHONPATH 里，拿它的算法对照；写 OUT_DIR/FIELD_CHECKS.json、FIELD_CHECKS.npz）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.speed MODEL_DIR DATA_DIR                        # 量模型算一步要多久（写 MODEL_DIR/SPEED.json）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.neighbours MODEL_DIR DATA_DIR                   # 把另外三个团换掉，模型给这个团的答案变多少（写 MODEL_DIR/NEIGHBOURS.npz）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.wiring MODEL_DIR DATA_DIR                       # 连线上传的话换成不带邻居内容的平均，答案差多少（写 MODEL_DIR/WIRING.json）
PYTHONPATH=. $TORCH_PY -m worldmodel.model.neighbour_use MODEL_DIR DATA_DIR                # "主要的团 + 近邻"的模型：把近邻换掉、把最近的近邻挪近挪远，答案（和"混进来"的把握）变多少（写 MODEL_DIR/NEIGHBOUR_USE.npz）

$PY -m worldmodel.figures.model configs/site_laptop.json DATA_DIR MODEL_DIR FIG_DIR      # 检验的图（fig_model_check、fig_model_examples）
$PY -m worldmodel.figures.slope DATA_DIR MODEL_DIR FIG_DIR                               # 挪动方向和所在位置声压斜率的关系（fig_slope）
$PY -m worldmodel.figures.practice DATA_DIR MODEL_DIR FIG_DIR                            # 练习题长什么样、模型答得怎样（fig_practice；模型要带练习题）
$PY -m worldmodel.figures.variants FIG_DIR "名字=MODEL_DIR[,MODEL_DIR…]" ["名字=…" …]    # 几种训练办法的模型放在一起比（fig_variants）
$PY -m worldmodel.figures.deformation DATA_DIR FIG_DIR MODEL_DIR [MODEL_DIR …]           # 各种变形抓住了多少（fig_deformation；同一种办法的一次或几次训练）
$PY -m worldmodel.figures.turning DATA_DIR FIG_DIR                                       # 扁的团往哪边转是不是由声场决定（fig_turning；不用模型）
$PY -m worldmodel.figures.performance configs/site_laptop.json DATA_DIR FIG_DIR DEFORMATION_JSON FIRST_DEFORMATION_JSON SLOPE_JSON
                                                                                         # 各种表现放在一起看（fig_performance_overview、fig_performance_examples）；
                                                                                         # 三个 JSON 是 deformation（现在的办法、第一版）和 slope 写的记录
$PY -m worldmodel.figures.model_movie configs/site_laptop.json DATA_DIR MODEL_DIR FIG_DIR [SEED …]   # 模型的答卷动画，每条测试运行一个 mp4（不给 SEED 时按规则挑两条）
```

规划程序的测试分四步，前三步写进同一个文件夹 `TEST_DIR`（第一步时必须是新文件夹）；第一、三步用带 PyTorch 的环境，第二、四步用仿真器的环境。`MODEL_DIR` 是哪一种模型，目标就是哪一种（第 13 节的模型：4 个团变成的全部的团；第 15、16 节的模型：主要的团该变成的团，第 16 节的另按把握加权）：

```bash
PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation $TORCH_PY -m worldmodel.planner.plan configs/planner.json configs/site_laptop.json MODEL_DIR DATA_DIR TEST_DIR   # 挑案例，给每个案例挑旋钮
$PY -m worldmodel.planner.execute configs/site_laptop.json DATA_DIR TEST_DIR WORKERS [GROUPS]                                    # 仿真器照每一组旋钮各算一步（GROUPS：只算这几组，逗号隔开，比如 planner）
PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation $TORCH_PY -m worldmodel.planner.judge MODEL_DIR DATA_DIR TEST_DIR [OUT_DIR]   # 算出来的结果和目标比（所有的团、只看主要的团两种比法；OUT_DIR：JUDGED.npz 写到别的文件夹）
$PY -m worldmodel.figures.planner configs/site_laptop.json DATA_DIR TEST_DIR FIG_DIR                                             # 第一次测试的图（fig_planner_test、fig_planner_case）
$PY -m worldmodel.figures.planner_main_clump configs/site_laptop.json DATA_DIR FIRST_DIR TEST_DIR FIG_DIR PLAIN[,PLAIN…] MIX[,MIX…]   # 接上"主要的团 + 近邻"的模型以后和第一次测试对比（fig_planner_main_clump；第 17 节；整套命令在 data/20261209_planner_main_clump/run_test.sh）
PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation $TORCH_PY -m worldmodel.planner.together configs/planner.json DATA_DIR FIRST_DIR TEST_DIR OUT_NPZ MODEL_DIR [MODEL_DIR …]   # 同一种模型的几次训练各给已经算过仿真的几组旋钮打一遍分（不再算仿真；第 17 节）
$PY -m worldmodel.figures.planner_together FIRST_DIR TEST_DIR FIG_DIR "名字=TOGETHER_NPZ" ["名字=TOGETHER_NPZ" …]                  # 几次训练一起打分，挑得会不会更好（fig_planner_together）
$PY -m worldmodel.figures.spacing configs/site_laptop.json DATA_DIR MODEL_DIR TEST_DIR FIG_DIR                                   # 四个团离得多远，和结果有没有关系（fig_clump_spacing；先跑 model.neighbours）
$PY -m worldmodel.figures.centre configs/site_laptop.json DATA_DIR TEST_DIR PLANNER_TEST_JSON FIG_DIR MODEL_DIR [MODEL_DIR …]    # 只看主要的团、中心节点的图：几项依据（fig_centre_node；每个 MODEL_DIR 先跑 model.neighbours）
$PY -m worldmodel.figures.nearby configs/site_laptop.json DATA_DIR FIG_DIR MODEL_DIR [MODEL_DIR …]                               # 近处的团有没有影响（fig_nearby_clumps）
$PY -m worldmodel.figures.main_clump configs/site_laptop.json DATA_DIR FIG_DIR OLD_DIR[,OLD_DIR…] NEW_DIR[,NEW_DIR…]             # "主要的团 + 近邻"的模型和原来的模型在同样的团上对比（fig_main_clump_model；第 15 节）
$PY -m worldmodel.figures.neighbour_use configs/site_laptop.json DATA_DIR FIG_DIR MODEL_DIR [MODEL_DIR …]                        # 新模型里图网络起没起作用（fig_neighbour_use、fig_neighbour_split；每个 MODEL_DIR 先跑 model.neighbour_use）
$PY -m worldmodel.figures.mix_in configs/site_laptop.json DATA_DIR FIG_DIR                                                          # "近邻的泡会不会混进来"这个标签长什么样（fig_mix_in；只读样本，不用模型）
$PY -m worldmodel.figures.mix_in_model configs/site_laptop.json DATA_DIR FIG_DIR BASE_DIR[,BASE_DIR…] NEW_DIR[,NEW_DIR…]         # 带"混进来"出口的模型（NEW）和没有出口的（BASE）在同样的测试样本上对比（fig_mix_in_model；第 16 节；NEW_DIR 先跑 model.neighbour_use）
$TORCH_PY -m worldmodel.figures.architecture configs/site_laptop.json DATA_DIR UNIT_DIR FIG_DIR                                  # 现在的默认模型的架构图（fig_model_architecture；第 58 节）。UNIT_DIR 是一套模型的文件夹（里面每个种子有 seedK/combined，如 models/20261222_unit_tolerance）；要带 PyTorch 的环境，PYTHONPATH 用本节开头 export 的那一条（要找得到仿真器）；图上的数是现算的，不读 PREDICTIONS.npz
$PY -m worldmodel.figures.sample_movie configs/site_laptop.json DATA_DIR FIG_DIR [SEED]                                               # 训练数据的动画：一条典型的变形运行，带局部放大（第 16 节；不给 SEED 时按规则挑）
$TORCH_PY -m worldmodel.figures.objective configs/site_laptop.json DATA_DIR FIG_DIR UNIT_DIR                                     # 现在的默认模型训练的目标（损失函数）画成图（fig_training_objective；第 58 节）。环境和 UNIT_DIR 同上面 architecture 那一条；各段训练顺着模型存的配置里的 training.start_from 自己找
$PY -m worldmodel.figures.results configs/site_laptop.json DATA_DIR FIG_DIR PLANNER_JSON TOGETHER_JSON PLANNER_TEST_DIR MODEL_DIR [MODEL_DIR …]  # 汇报用的两张图，第一行的画面会动（fig_prediction_results、fig_planning_results，各有 mp4、PNG、PDF；第 18 节；第一个 MODEL_DIR 要有 check 写的 PREDICTIONS.npz）
$PY -m worldmodel.figures.answer_movie configs/site_laptop.json DATA_DIR MODEL_DIR FIG_DIR [SEED …]                                # 模型的答卷动画（answer_run_XXXXXX.mp4；第 18 节；不给 SEED 时按规则挑两条测试运行）
$PY -m worldmodel.figures.test_cases configs/site_laptop.json DATA_DIR MODEL_DIR FIG_DIR [reliability | levels | forks TEST_DIR | SEED …]           # 模型在测试运行上的例子动画，连着放：粒子、这一步的声压底色、16 片的旋钮、模型预测的椭圆（test_case_run_XXXXXX.mp4；第 38、41 节）。不给 SEED 时按规则挑六条测试运行（不看模型答得好不好）；写 reliability 时挑模型答得可靠的、不可靠的各三条，另画 fig_case_selection（第 41 节）；写 levels 时按档次头对整段的预测挑可靠的、不可靠的保持段各三个，只放这一段的几步、下面多一行整段的档次，另画 fig_level_holds（第 44 节；MODEL_DIR 是带档次头的组合模型，它上一层文件夹要有 check_levels 写的 CHECK_LEVELS_SCOPE.npz 和 hold_paths 写的 HOLD_PATHS_SCOPE.npz）。几条运行同时画；写 forks TEST_DIR 是分叉检验的例子（第 48 节）：DATA_DIR = 分叉的那一批，MODEL_DIR 里是模型在分叉的样本上的一步检验，TEST_DIR 里是 fork_test score 的结果，挑模型挑中的候选里成了的、没成的各几段和搬运的两段（典型的一段、最差的一段）
$PY -m worldmodel.figures.test_cases selection FIG_DIR DATA_DIR MODEL_DIR [MODEL_DIR …]                    # 几个模型的 fig_case_selection 排成一行比较（第 43 节）：FIG_DIR 是按 reliability 画过例子动画的文件夹，每个 MODEL_DIR 要有 PREDICTIONS.npz；画动画的那个模型放在最后，只有它的面板标出挑中的运行；各面板的轴范围、刻度一样。写 FIG_DIR/fig_case_selection_methods（PNG + PDF）、CASE_SELECTION_METHODS.json，顺带重画单张的 fig_case_selection
$PY -m worldmodel.figures.shape_net_architecture MODEL_DIR FIG_DIR                                                                 # 形状小网络和组合模型的结构图（第 43 节）：MODEL_DIR 是一个组合模型的文件夹（有 TRAINING.json、BASE.json，图上的数从这里读）。写 FIG_DIR/fig_shape_net_architecture（a–d 四张小图）、fig_shape_net_overview（a 单独一张，排得窄一些），都是 PNG + PDF，和 SHAPE_NET_ARCHITECTURE.json
PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation:/home/lzy/projects/new_microbubble_experiment/experiment/microbubble_tracking $TORCH_PY -m worldmodel.planner.fork_states configs/fork_test.json STATES_JSON   # 分叉检验（第 48 节）的第一步：按 configs/fork_test.json 的规则定 96 个起点和每个起点的 14 个候选动作，写清单 STATES_JSON；不算仿真，几秒
$PY -m worldmodel.datagen.generate forks SITE_JSON STATES_JSON FORK_DIR WORKERS; $PY -m worldmodel.datagen.generate collect FORK_DIR; $PY -m worldmodel.datagen.generate retake FORK_DIR WORKERS   # 第二步：仿真器在每个起点上把每个候选各走 6 步（读档分叉），汇总成样本
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.fork_test same  configs/fork_test.json STATES_JSON FORK_DIR OUT_JSON   # 第三步：判据 1，头 24 个起点“原样”的分叉和原来那条运行比（粒子位置、主要的团、样本）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.fork_test score configs/fork_test.json STATES_JSON FORK_DIR TEST_DIR   # 第四步：默认模型三个种子对每个候选往后推 6 步，四种挑法，判据 2–4（写 TEST_DIR/FORK_TEST.json、FORK_TEST.npz、FORK_PATHS.npz）
$PY -m worldmodel.figures.fork_test results FIG_DIR TEST_DIR; $PY -m worldmodel.figures.fork_test cases FIG_DIR TEST_DIR STATES_JSON FORK_DIR; $PY -m worldmodel.figures.fork_test direction FIG_DIR STATES_JSON FORK_DIR [STATE]   # 分叉检验的图：fig_fork_test（四格）、fig_fork_case（长的、圆的起点各一个，14 个候选的画面：变形的 10 个画 6 步以后的，搬运的 4 个画第 1 步以后的）、fig_fork_direction（核对线形声阱的方向）
$PY -m worldmodel.datagen.generate target SITE_JSON configs/large_targets.json TARGET_DIR INDEX   # 大团靶子（第 49 节）：造清单里第 INDEX 个起点（长一个大团、压实、算到分叉那一步并留下存档）
$PY -m worldmodel.planner.fork_states targets configs/large_targets.json TARGET_DIR TARGET_DIR/FORK_STATES.json [ROLE]   # 造好的起点列成清单；之后的 forks、collect、retake 同上面第二步
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.fork_test again configs/fork_test.json STATES_JSON FORK_DIR TEST_DIR OLD_TEST_DIR   # 模型的数取 OLD_TEST_DIR 里上一次存的，真实的数、挑法、判据照现在的“出事”定义重算（不跑模型）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.fork_test one_step configs/fork_test.json STATES_JSON FORK_DIR OUT_JSON PATHS_NPZ   # 从真实状态出发只推一步的偏差（PATHS_NPZ = 上一次 score 存的 FORK_PATHS.npz）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.fork_test score configs/fork_test.json STATES_JSON FORK_DIR TEST_DIR MODEL_DIR_0 MODEL_DIR_1 MODEL_DIR_2 [--larger]   # 指定模型（一个种子一个文件夹）打分；--larger 只算 80 微米以上的起点
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.fork_test groups configs/fork_test.json OUT_JSON NAME=FORK_TEST_DIR,TARGET_TEST_DIR [NAME=…]   # 外推检验：几个模型在上一轮的大起点（A 组）和大团靶子（B 组）上并排比
$PY -m worldmodel.planner.closed_loop tasks configs/closed_loop.json STARTS_JSON LOOP_DIR; $PY -m worldmodel.planner.closed_loop batch SITE_JSON configs/closed_loop.json LOOP_DIR WORKERS; PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop collect configs/closed_loop.json LOOP_DIR   # 大团上的最小闭环（第 49 节）：列任务、成批做、汇总；SITE_JSON 里要有 python.simulator、python.torch 两个解释器的路径
$PY -m worldmodel.figures.large_targets targets FIG_DIR TARGET_TEST_DIR FORK_TEST_DIR; $PY -m worldmodel.figures.large_targets models FIG_DIR GROUPS_JSON ONE_STEP_JSON NAME=图上的名字 [NAME=…]; $PY -m worldmodel.figures.large_targets loop FIG_DIR LOOP_DIR   # 第 49 节的三张图
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.rotation measure configs/rotation.json ROTATION_DIR   # 第 50 节：从已有的粒子位置量每一步团转了多少（不算仿真）
$PY -m worldmodel.planner.fork_states moves configs/transport_forks.json coarse MOVES_DIR/FORK_STATES.json [CODE …]   # 用线形声阱搬运的几种做法列成清单（coarse / fine = 用哪一套起点）；之后的 forks、collect、retake 同上
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.transport score configs/transport_forks.json MOVES_DIR/FORK_STATES.json MOVES_DIR TRANSPORT_DIR [MODEL_DIR_0 MODEL_DIR_1 MODEL_DIR_2]   # 每种做法的数、判据、胜出的做法；给了模型另算模型说的第 1 步位移和真实的比
$PY -m worldmodel.planner.closed_loop tasks configs/closed_loop_no_swirl.json STARTS_JSON LOOP_DIR   # 大团上不用点形声阱、加上搬运候选的闭环（batch、collect 同上，换成这份配置）
$PY -m worldmodel.figures.no_swirl rotation FIG_DIR ROTATION_DIR; $PY -m worldmodel.figures.no_swirl transport FIG_DIR TRANSPORT_DIR [NAME]; $PY -m worldmodel.figures.no_swirl loop FIG_DIR LOOP_DIR EARLIER_LOOP_DIR   # 第 50 节的图
$PY -m worldmodel.figures.test_cases SITE_JSON CASES_DIR MODEL_DIR OUT_DIR fork_steps 分叉的编号 …   # 例子动画：只放分叉以后的几步，团的两半涂成两种颜色
$PY -m worldmodel.planner.fork_states moves configs/new_action_forks.json earlier NEW_DIR/FORK_STATES.json   # 第 51 节：搬运的四个方向在一套起点上各走 6 步（earlier / large_130 / large_160 / test_130）；之后的 forks、collect、retake 同上
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.transport first_step OUT_JSON FORK_DIR NAME=MODEL_DIR_0,MODEL_DIR_1,MODEL_DIR_2@SHAPE_NET_CONFIG [NAME=…]   # 几组模型说的第 1 步位移和真实的比（只在各组都没见过的分叉上）
$PY -m worldmodel.planner.closed_loop tasks configs/closed_loop_all_candidates.json STARTS_JSON LOOP_DIR   # 全部候选都放开的闭环（…_new_actions.json 换一组模型）
$PY -m worldmodel.figures.no_swirl new_actions FIG_DIR FIRST_STEP_JSON LOOP_DIR_BEFORE LOOP_DIR_AFTER   # 第 51 节的图
PY=$TORCH_PY bash tools/retrain_unit.sh models/<日期>_unit TRAIN_DATA [PREVIOUS_DIR]   # 第 52 节：一条命令整体重训（三块 × 三个种子，同时训练）；每一步做完在 OUT_DIR/DONE 里记一行，结果已经在的步跳过；最后写 CRITERIA.json（四条判据）；给了 PREVIOUS_DIR 就是接着训（第 53 节：“失败”一项按团的大小加权，12 遍，留最后一遍），前面再加 ONLY=failure 是只训失败出口
$PY -m worldmodel.planner.closed_loop tasks configs/closed_loop_expected.json STARTS_JSON LOOP_DIR   # 控制器只用一条界线（hazard_max）、候选全部放开的闭环（batch、collect 同上；…_expected_params.json 另加带参数的候选）；模型要带“失败”出口
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop versus configs/closed_loop_expected_params.json WITH_DIR WITHOUT_DIR OUT_JSON   # 带参数、不带参数两遍闭环成对比较
$PY -m worldmodel.planner.pick offers configs/pick_forks.json SITE_JSON PICK_DIR; PYTHONPATH=. $TORCH_PY -m worldmodel.planner.pick score configs/pick_forks.json PICK_DIR   # 模型自己挑下一批分叉（写 PICKED.json 和分叉的清单 FORKS_<k>.json，交给 generate forks）；算完、汇总以后 pick judged 看挑的是不是比随机抽的更容易答错
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model why FIG_DIR UNIT_DIR   # 第 52 节的图
$PY -m worldmodel.planner.fork_states moves configs/two_step_forks.json earlier_130 OUT_DIR/FORK_STATES.json   # 第 53 节：“先压一步、再开点形”的分叉列成清单（earlier_130 / new_130 = 用哪一套起点）；之后的 forks、collect、retake 同上；整套见 data/20261221_run_scripts/round5/README.txt
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.pick judged configs/pick_forks.json PICK_DIR   # 模型挑的分叉算完、汇总以后：它事先答错的比例，按分数挑的和随机抽的比
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model tries FIG_DIR "图上的名字=UNIT_DIR" [...]; PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model overview FIG_DIR UNIT_DIR LOOP_EARLIER LOOP_HAZARD LOOP_WITHOUT LOOP_WITH PICK_DIR   # 第 53 节的图：几版模型并排、“记住了没有”随遍数；四格总览
bash data/20261221_run_scripts/round5/model_cases.sh UNIT_DIR FIGURE_NAME; bash data/20261221_run_scripts/round5/loop_cases.sh UNIT_DIR LOOP_DIR FIGURE_NAME TASK [TASK …]   # 第 53 节的例子动画：没见过的大团起点上的六个分叉；闭环里的几条任务
PYTHONPATH=. $TORCH_PY -m worldmodel.model.unit relabelled configs/unit.json TRAIN_DATA PREVIOUS_DIR OUT_JSON   # 第 54 节：“分裂”加容差（configs/model_field_unit.json 的 failure.split_max）以后有多少步改判；上一版模型在新标签下的判据 1-1、1-2（不跑模型，用它存着的把握）
bash data/20261222_run_scripts/round6/closed_loop_depth.sh DEPTH MODEL_DIR LOOP_DIR WORKERS   # 第 54 节：同一份配置（configs/closed_loop_expected.json）只换 plan.depth（往前看几个动作）和模型，跑一遍闭环（列任务、成批做、汇总）；看两个动作时每一步多启动一次 closed_loop ahead（仿真器的环境，按预测的团心重算第二个动作的旋钮）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop deeper configs/closed_loop_expected.json DEEP_DIR SHALLOW_DIR OUT_JSON   # 看两个动作、看一个动作两遍闭环成对比较（判据 5-1、5-2，连同 2-1、2-2）
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model ahead FIG_DIR LOOP_BEFORE LOOP_ONE LOOP_TWO TASK [TASK …]   # 第 54 节的图
bash data/20261222_run_scripts/round7/closed_loop_global.sh GLOBAL LOOP_DIR WORKERS   # 第 55 节：同一份配置（configs/closed_loop_expected.json）只换 plan.global（two_stage = 第一版规划器：先到位置、再修形状；search = 第二版：用模型做图搜索），跑一遍闭环（列任务、成批做、汇总）
bash data/20261222_run_scripts/round7/first_plan.sh OUT_DIR TASK   # 第二版规划器在一条任务的起点上只排第一份规划（量一份规划要多久）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop planners configs/closed_loop_expected.json NONE_DIR TWO_STAGE_DIR SEARCH_DIR OUT_JSON   # 不规划、第一版、第二版三遍闭环的比较（判据 2-1、6-1、6-2、6-3，默认用哪一版）
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model planners FIG_DIR NONE_DIR TWO_STAGE_DIR SEARCH_DIR PLANNERS_JSON TASK [TASK …]   # 第 55 节的图
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop replay CONFIG_JSON LOOP_DIR OUT_JSON   # 第 56 节：把一遍闭环记录里 model 的每个决策点的状态交给走表的规则，当前路标和记录的比（不算仿真；有不同时退出码是 1）
bash data/20261222_run_scripts/round8/closed_loop_states.sh LOOP_DIR WORKERS DEPTH [AHEAD_MIN_UM]   # 同一份配置（configs/closed_loop_expected.json）只换往前看几个动作（2 时 plan.score = running：每个动作之后都算分）和搬运的提前量（给了下限 = 按离当前路标还差多远自动调，不给 = 固定 40 微米），跑一遍闭环（列任务、成批做、汇总）
bash data/20261222_run_scripts/round8/lead_forks.sh WORKERS   # 提前量 10、20、30 微米的 144 个搬运分叉（configs/lead_forks.json）：列清单、成批算、汇总，再出能力表
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.transport capability configs/lead_forks.json OUT_DIR   # 搬运各档提前量的能力表（步长、横向偏、落点偏差、形状变化、出事、模型答得怎样；判据 T1–T4、提前量的下限）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop compared configs/closed_loop_expected.json BASE_DIR OUT_JSON 名字=LOOP_DIR [名字=LOOP_DIR …]   # 几遍闭环和基线比（判据 8-1、8-2、8-3，默认用哪一遍；写在前面的算简单的）
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model capability FIG_DIR CAPABILITY_DIR; PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model paths FIG_DIR COMPARED_JSON CONFIG_JSON TASK [TASK …]   # 第 56 节的图：能力图；几遍闭环里几条搬运任务走的路线
PYTHONPATH=. $TORCH_PY data/20261222_run_scripts/round9/against_lead.py NEW_DIR OLD_DIR OUT_JSON   # 第 57 节：用新默认配置（搬运任务上限 20 步）跑的一遍闭环和第 56 节提前量自动调的那一遍比（model 的 7 条逐步相同、move_130071_model 的前 12 步相同，不同时退出码 1），并出要报的数（每条任务怎么结束、几步、离目标多远、形状差、累计掉块；20 步、12 步以内各到位几条；出事几条）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.error_range calibrate configs/error_range.json   # 第 59 节：给模型的预测标实测的误差范围（只读已有的闭环记录，不算仿真；写配置里 model_dir 下的 ERROR_RANGE.json；只要 numpy，仿真器的环境也行）
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.error_range inside RANGE_JSON LOOP_DIR [LOOP_DIR …]   # 一批闭环记录（collect 写过的文件夹）里落在范围内的占多少（只打印；RANGE_JSON 是上一条写的文件）
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.unit_model errors FIG_DIR RANGE_JSON   # 第 59 节的图：两类动作的位置偏差和各自的范围
$PY data/20261223_run_scripts/round11/make_configs.py   # 第 60 节（确认考试）：从 configs/closed_loop_expected.json 做出五组题的配置 configs/closed_loop_exam_<组名>.json（只换 tasks、criteria 两节）
$PY data/20261223_run_scripts/round11/first_decision.py ARCHIVE_DIR EXAM_DIR OUT_JSON   # 跑之前的核对：用一遍已有闭环（ARCHIVE_DIR）存下的预测算五组题每条 model 任务第一次决策该挑哪个候选（EXAM_DIR/<组名> 里先用 closed_loop tasks 列好任务；不算仿真）
bash data/20261223_run_scripts/round11/closed_loop_exam.sh WORKERS   # 五组题一组接一组地跑（列任务、成批做、汇总），结果在 data/20261223_closed_loop_exam/<组名>；脚本里的路径是租的机器上的
$PY data/20261223_run_scripts/round11/report.py EXAM_DIR RANGE_JSON OUT_JSON   # 五组合起来的表、每组的小结、model 的总判据、第一次决策和核对的比较、第 ④ 组里 4 号候选的情况、实测的误差范围盖住多少（只读记录）
$PY -m worldmodel.figures.unit_model exam FIG_DIR EXAM_DIR   # 第 60 节的图：五组题各一格
$PY -B data/20261224_run_scripts/gpu_small_test/time_substeps.py SITE_JSON configs/substep_timing.json OUT_DIR SET NAME   # 第 61 节（小测试）第 1 步：从大团起点的分叉那一步出发算 200 个小步，记一个小步各部分的毫秒数（SET = 设置里 variant_sets 的哪一套，NAME = 这一份的名字；先把四个线程数的环境变量设成 1）
$PY -B data/20261224_run_scripts/gpu_small_test/time_group_solve.py SITE_JSON configs/group_solve_timing.json OUT_DIR NAME START   # 第 2 步：“每组泡组内联立解一次”这一块，处理器版对显卡版，四档泡数；先比结果、再计时（START = 时间表从哪一刻开始，0 = 备好就开始；12 份同时跑时用同一个 START）
bash data/20261224_run_scripts/gpu_small_test/run.sh   # 上面两条在租的机器上的五段（单独一份、12 份同时），结果在 data/20261224_gpu_small_test；脚本里的路径是租的机器上的
$PY -B data/20261224_run_scripts/gpu_small_test/report.py OUT_DIR   # 第 3 步：两张表和三个推算的倍数（写 OUT_DIR/REPORT.json，并打印）
bash data/20261224_run_scripts/gpu_small_test/closed_loop_exam_group_gpu.sh WORKERS   # 第 61 节的后一半：第 60 节的五组题原样重跑，只在站点设置里多写 group_solve: "gpu"（脚本自己从 configs/site_server.json 抄出 site.json），结果在 data/20261224_closed_loop_exam_group_gpu/<组名>；脚本里的路径是租的机器上的
$PY -B data/20261224_run_scripts/gpu_small_test/compare_exam.py OLD_DIR NEW_DIR OUT_JSON   # 两遍闭环逐条比（到位、步数、挑的候选从第几次决策起不同、用时）；两个文件夹里先要有 round11/report.py 写的 EXAM.json（只读记录）
$PY data/20261225_run_scripts/round12/make_config.py   # 第 62 节（补偏离中心的闭环数据）：从 configs/closed_loop_expected.json 做出收数据的配置 configs/closed_loop_off_centre.json（8 个进训练的大团起点 × 20 个随机目标 × 三种控制器 = 480 条搬运任务；目标清单写在 tasks.goals 里）
bash data/20261225_run_scripts/round12/collect_data.sh WORKERS pilot|rest   # 480 条收数据的闭环（pilot = 先试跑 24 条，rest = 把其余的做完）；站点设置由脚本从 configs/site_server.json 抄出、加上 group_solve: "gpu"，存成结果文件夹里的 site.json；结果在 data/20261225_closed_loop_off_centre；脚本里的路径是租的机器上的
$PY data/20261225_run_scripts/round12/check_pilot.py LOOP_DIR OUT_JSON   # 试跑的 24 条跑完以后的五项核对（显卡开关、每步用时、目标的数、探索的比例、日志；有一项不对时退出码是 1；只读记录）
PYTHONPATH=. $PY -m worldmodel.planner.closed_loop as_forks LOOP_DIR DATA_DIR FIRST_NUMBER   # 把一遍闭环里做完的任务的运行当成“读档分叉”挂进样本文件夹 DATA_DIR（每条任务一个候选号，从 FIRST_NUMBER 起；写 DATA_DIR/CLOSED_LOOP_RUNS.json），之后照常 generate collect、generate retake 就得到训练样本
bash data/20261225_run_scripts/round12/train.sh   # 并进训练集（as_forks、collect、retake，核对原有的行逐个数没变、考试用的四个起点一条都没有）→ tools/retrain_unit.sh 从默认模型接着训三个种子，写 models/20261225_unit_off_centre → 新模型、默认模型各把第 60 节的记录重答一遍；脚本里的路径是租的机器上的
PYTHONPATH=. $TORCH_PY -m worldmodel.planner.closed_loop retold MODEL_DIRS_JSON LOOP_DIR OUT_JSON   # 一遍闭环里执行过的每个动作，让另一组模型（JSON 里只读 model_dirs）从同一个状态重答一遍，和量到的结果并排写出来（不算仿真）
bash data/20261225_run_scripts/round12/closed_loop_new_model.sh WORKERS   # 新模型打开显卡开关重跑 26 条模型任务（configs/closed_loop_expected.json 的 8 条 + 第 60 节五组的 18 条），结果在 data/20261225_closed_loop_off_centre_model/<组名>；跑完照第 59 节的方法给新模型标误差范围（configs/error_range_off_centre.json）；脚本里的路径是租的机器上的
PYTHONPATH=. $PY -m worldmodel.planner.steps_to_go configs/steps_to_go.json OUT_JSON   # “还差几步”的离线检查：用 480 条收数据的轨迹学（事后重标 + ExtraTrees），在确认考试的两遍记录上检验，出四个数（要 scikit-learn，仿真器的环境里有；不跑仿真、不跑模型）
$PY -B data/20261225_run_scripts/round12/report.py OUT_JSON   # 第 62 节要报的数：三种控制器的总数和 95 % 区间、强线形声阱的漂移斜率、过关线 12-1…12-4、四个阶段的起止时间（只读记录）
$PY -m worldmodel.figures.off_centre data OUT_DIR REPORT_JSON LOOP_DIR TRAIN_DATA; $PY -m worldmodel.figures.off_centre model OUT_DIR REPORT_JSON CHECKS_DIR; $PY -m worldmodel.figures.off_centre steps OUT_DIR STEPS_JSON   # 第 62 节的三张图：收到的数据、新模型的四条过关线、“还差几步”
```

"只开一对相对的喇叭"的测试（第 19 节）分四步，都用仿真器的环境，前三步写进同一个文件夹 `TEST_DIR`（第一步时必须是新文件夹）：

```bash
$PY -m worldmodel.planner.pairs plan configs/pair_test.json configs/site_laptop.json DATA_DIR TEST_DIR   # 出题：挑起点，定每一组旋钮（PLANS.npz、PLANS.json）
$PY -m worldmodel.planner.execute configs/site_laptop.json DATA_DIR TEST_DIR WORKERS                      # 仿真器照每一组旋钮各算一步（和规划程序的测试是同一个执行程序）
$PY -m worldmodel.planner.pairs measure DATA_DIR TEST_DIR                                                 # 量主要的团每一个时刻的位置和形状（MEASURED.npz）
$PY -m worldmodel.figures.pairs configs/site_laptop.json DATA_DIR TEST_DIR FIG_DIR [all]                  # 数据图、动画、PAIR_TEST.json（写 all = 小、中、大的团都做动画，不写只做中等的）
```

集体响应谱（第 20 节）分两步，都用仿真器的环境；`TEST_DIR` 是上面那个测试的文件夹（起点从那里取），`SPECTRUM_DIR` 是新文件夹：

```bash
$PY -m worldmodel.planner.spectrum configs/site_laptop.json DATA_DIR TEST_DIR SPECTRUM_DIR WORKERS      # 每个起点 × 54 个音调 × 8 对喇叭 × 两种先后各算一次力（SPECTRUM.npz、SPECTRUM.json）
$PY -m worldmodel.figures.spectrum configs/site_laptop.json DATA_DIR TEST_DIR SPECTRUM_DIR FIG_DIR      # 五张数据图、一段动画、COLLECTIVE_SPECTRUM.json
```

"保持"测试（第 21 节）分四步，都用仿真器的环境；`TEST_DIR`、`SPECTRUM_DIR` 是上面两个文件夹（起点和每个团的跷跷板频率从那里取），`HOLD_DIR` 是新文件夹。第二步这次在服务器上跑（`configs/site_server.json`），别的在笔记本上：

```bash
$PY -m worldmodel.planner.pairs hold configs/hold_test.json configs/site_laptop.json DATA_DIR TEST_DIR SPECTRUM_DIR HOLD_DIR   # 出题：每个起点 8 个方向 × 3 个音调 + 声音全关（PLANS.npz、PLANS.json）
$PY -m worldmodel.planner.execute SITE_JSON DATA_DIR HOLD_DIR WORKERS                                     # 仿真器照每一组旋钮连着保持 10 步
$PY -m worldmodel.planner.pairs measure DATA_DIR HOLD_DIR                                                 # 量主要的团每一个时刻的位置和形状（MEASURED.npz）
$PY -m worldmodel.figures.hold configs/site_laptop.json DATA_DIR HOLD_DIR FIG_DIR [no]                    # 四张数据图、九段动画、HOLD_TEST.json（写 no = 不做动画）
```

变形以后的团的跷跷板频率（第 22 节）分两步，都用仿真器的环境；`HOLD_DIR` 是上面"保持"测试的文件夹（粒子位置从那里取，不再算仿真），`DEFORMED_DIR` 是新文件夹。第一步这次在服务器上跑（`configs/site_server.json`），第二步在笔记本上：

```bash
$PY -m worldmodel.planner.spectrum deformed SITE_JSON DATA_DIR HOLD_DIR DEFORMED_DIR WORKERS               # 每一次、每一步结束那一刻把 54 个音调扫一遍，再用原样的旋钮算一次力（DEFORMED.npz、DEFORMED.json）
$PY -m worldmodel.figures.hold_modes DATA_DIR HOLD_DIR DEFORMED_DIR FIG_DIR [no]                           # 三张数据图、三段动画、HOLD_MODES.json（写 no = 不做动画）
```

"音调跟着团走"的测试（第 23 节）分四步，都用仿真器的环境；`HOLD_DIR` 是"保持"测试的文件夹（起点和方向从那里取），`FOLLOW_DIR` 是新文件夹。第二步这次在服务器上跑（`configs/site_server.json`），别的在笔记本上：

```bash
$PY -m worldmodel.planner.follow plan configs/follow_test.json HOLD_DIR FOLLOW_DIR                         # 出题：每个起点 8 个方向 × 两种做法（PLANS.npz、PLANS.json）
$PY -m worldmodel.planner.follow run SITE_JSON DATA_DIR FOLLOW_DIR WORKERS                                 # 算一步、读团此刻的跷跷板频率、定下一步的音调，连着 10 步（FOLLOWED.npz、FOLLOWED.json、EXECUTED.npz）
$PY -m worldmodel.planner.pairs measure DATA_DIR FOLLOW_DIR                                                # 量主要的团每一个时刻的位置和形状（MEASURED.npz）
$PY -m worldmodel.figures.follow DATA_DIR FOLLOW_DIR HOLD_DIR FIG_DIR [no]                                 # 五张数据图、四段动画、FOLLOW_TEST.json（写 no = 不做动画）
```

集体模态这一段的流程图和动画（第 24 节）分两步，都用仿真器的环境，这次都在笔记本上跑；`FOLLOW_DIR` 是上面"音调跟着团走"的文件夹（起点、方向和粒子位置从那里取，不再算仿真），`FLOW_DIR` 是新文件夹：

```bash
$PY -m worldmodel.planner.spectrum halves SITE_JSON DATA_DIR FOLLOW_DIR FLOW_DIR WORKERS                   # 每个起点 8 个方向 × 54 个音调各算一次力，把"沿连线变长"拆成"两半被推开"和"每一半自己变长"（HALVES.npz、HALVES.json）
$PY -m worldmodel.figures.modes_flow SITE_JSON DATA_DIR FOLLOW_DIR FLOW_DIR FIG_DIR [no]                   # 流程图、一张数据图、两段动画、MODES_FLOW.json（写 no = 不做动画）
```

"拉 + 四面压"的测试（第 25 节）分四步，都用仿真器的环境；`FOLLOW_DIR` 是上面"音调跟着团走"的文件夹（起点和方向从那里取），`SQUEEZE_DIR` 是新文件夹。第二步这次在服务器上跑（`configs/site_server.json`），别的在笔记本上：

```bash
$PY -m worldmodel.planner.follow squeeze configs/squeeze_test.json FOLLOW_DIR SQUEEZE_DIR                  # 出题：中等的团的每个起点 8 个方向 × 4 档强弱（PLANS.npz、PLANS.json）
$PY -m worldmodel.planner.follow run SITE_JSON DATA_DIR SQUEEZE_DIR WORKERS                                # 同"音调跟着团走"的第二步（FOLLOWED.npz、FOLLOWED.json、EXECUTED.npz）
$PY -m worldmodel.planner.pairs measure DATA_DIR SQUEEZE_DIR                                               # 量主要的团每一个时刻的位置和形状（MEASURED.npz）
$PY -m worldmodel.figures.squeeze DATA_DIR SQUEEZE_DIR FOLLOW_DIR FIG_DIR [no]                             # 一张数据图、三段动画、SQUEEZE_TEST.json（写 no = 不做动画）
```

"声阱的形状"测试（第 26 节）分四步，都用仿真器的环境；`FOLLOW_DIR` 是上面"音调跟着团走"的文件夹（起点从那里取），`TRAP_DIR` 是新文件夹。这次四步都在笔记本上跑（`configs/site_laptop.json`）；第二步又在服务器上重跑了一遍（`configs/site_server.json`），两边比过：

```bash
$PY -m worldmodel.planner.trap plan configs/trap_test.json SITE_JSON DATA_DIR FOLLOW_DIR TRAP_DIR          # 出题：中等的、大的团的每个起点 2 个方向 × 原样、摊开（PLANS.npz、PLANS.json）
$PY -m worldmodel.planner.trap run SITE_JSON DATA_DIR TRAP_DIR WORKERS                                     # 线形声阱 10 步、点形声阱 10 步、线形声阱 10 步，一步一步算（TRAPPED.npz、TRAPPED.json、EXECUTED.npz）
$PY -m worldmodel.planner.pairs measure DATA_DIR TRAP_DIR                                                  # 量主要的团每一个时刻的位置和形状（MEASURED.npz）
$PY -m worldmodel.figures.trap DATA_DIR TRAP_DIR FIG_DIR [no]                                              # 一张数据图、三段动画、TRAP_TEST.json（写 no = 不做动画）
```

在已有的数据里找"弄松的旋钮"（第 27 节）分三步，都用仿真器的环境，不算新的仿真；`SEARCH_DIR` 是新文件夹，后面跟的是上面那几个测试的文件夹（"只开一对喇叭""保持""音调跟着团走""拉 + 四面压""声阱的形状"）。头两步这次在服务器上跑，第三步在笔记本上：

```bash
$PY -m worldmodel.planner.loosen measure DATA_DIR SEARCH_DIR WORKERS PAIR_DIR HOLD_DIR FOLLOW_DIR SQUEEZE_DIR TRAP_DIR   # 量：每一步、每个够大的团有多紧、多大、相机看它还是不是一个团（LOOSEN.npz、LOOSEN.json）
$PY -m worldmodel.planner.loosen search SEARCH_DIR                                                         # 找：按音调、团的直径分格子，数"变松了又没散""散了"各占几成（FOUND.json）
$PY -m worldmodel.figures.loosen DATA_DIR SEARCH_DIR FIG_DIR [no]                                          # 一张数据图、一段动画、LOOSEN_FIGURES.json（写 no = 不做动画）
```

"弄松 → 压"的循环测试（第 28 节）和它的参数扫描（第 29 节）用同一个程序，都用仿真器的环境；`FOLLOW_DIR` 是上面"音调跟着团走"的文件夹（起点从那里取），`CYCLE_DIR` 是新文件夹。头两步这次在服务器上跑（`configs/site_server.json`），画图在笔记本上：

```bash
$PY -m worldmodel.planner.cycle plan configs/cycle_test.json DATA_DIR FOLLOW_DIR CYCLE_DIR                 # 出题：每个起点 × 每一种参数组合（PLANS.npz、PLANS.json）；扫描换成 configs/cycle_scan.json
$PY -m worldmodel.planner.cycle run SITE_JSON DATA_DIR CYCLE_DIR WORKERS                                   # 一次一次算，每张画面量一次（CYCLED.npz、CYCLED.json）；中途断了再跑一遍这一句就接着算
$PY -m worldmodel.figures.cycle case DATA_DIR CYCLE_DIR FIG_DIR [no]                                       # 循环测试：一张数据图、一段动画、CYCLE_TEST.json（写 no = 不做动画）
$PY -m worldmodel.figures.cycle scan DATA_DIR CYCLE_DIR FIG_DIR [no]                                       # 参数扫描：一张数据图、一段动画、CYCLE_SCAN.json（写 no = 不做动画）
$PY -m worldmodel.planner.cycle starts configs/cycle_extend.json SITE_JSON DATA_DIR FOLLOW_DIR STARTS_DIR  # 第二轮扫描（第 30 节）：再挑一批没用过的起点；之后 plan 的 FOLLOW_DIR 写这个 STARTS_DIR
$PY -m worldmodel.planner.cycle run SITE_JSON DATA_DIR CYCLE_DIR WORKERS 8:g0062,40:g0061                  # 只算写出来的那几次（起点:组）
$PY -m worldmodel.planner.cycle gather DATA_DIR CYCLE_DIR                                                  # 只汇总：中途停下、还有没算的时候，把已经量完的写成 CYCLED.npz
$PY -m worldmodel.figures.cycle extend DATA_DIR CYCLE_DIR FIG_DIR [no|yes [MOVIE_DIR]]                     # 第二轮扫描：两张数据图、一段动画、CYCLE_EXTEND.json；MOVIE_DIR = 另算了一遍的那些次（动画用它的数）
$PY -m worldmodel.planner.cycle plan configs/cycle_large.json DATA_DIR STARTS_DIR CYCLE_DIR                 # 大团"多弄松几步、每步轻一点"的试算：出题（49 种配法 × 12 个大团起点，data/20261213_cycle_large/；出了题，还没算）
$PY -m worldmodel.figures.cycle gentle DATA_DIR CYCLE_DIR FIG_DIR [no]                                     # 这个试算的图：一张数据图、一段动画、CYCLE_GENTLE.json
$PY -m worldmodel.planner.drag plan configs/drag_test.json SITE_JSON DATA_DIR CYCLE_DIR DRAG_DIR             # "整团阻力"的验证测试（第 31 节）：出题，并把不走时间步的那部分算完（PLANS.npz、PLANS.json）；CYCLE_DIR = 第二轮扫描的文件夹
$PY -m worldmodel.planner.drag run SITE_JSON DATA_DIR DRAG_DIR WORKERS                                     # 走时间步：声阱挪一下、声阱匀速走，两种阻力各算一遍（FOLLOWED.npz、FOLLOWED.json）；中途断了再跑一遍这一句就接着算
$PY -m worldmodel.figures.drag SITE_JSON DATA_DIR DRAG_DIR FIG_DIR [SPEED]                                 # 这个测试的图：一张数据图、一段动画（声阱以 SPEED 微米每秒走，不写 = 200）、DRAG.json
$PY -m worldmodel.planner.cycle plan configs/cycle_body.json DATA_DIR STARTS_DIR CYCLE_DIR                  # "弄松 → 压"在整团阻力下重算（第 32 节）：出题，第二轮扫描里三对喇叭的声阱那一行（8 种弄松 × 27 个中团、大团起点）；之后 run 同上
$PY -m worldmodel.figures.cycle body DATA_DIR CYCLE_DIR FIG_DIR yes|no SCAN_DIR [MOVIE_DIR]                # 这个对照的图：一张数据图、一段动画、CYCLE_BODY.json；SCAN_DIR = 第二轮扫描（以前的算法），MOVIE_DIR = 它另算了一遍、存着粒子位置的那些次
$PY -m worldmodel.planner.size starts configs/size_starts.json SITE_JSON STARTS_DIR WORKERS [BUBBLES] [CHANGES_JSON]   # "团的大小"测试（第 33 节）：单独长一个大团当起点；BUBBLES = 只造这几种泡数（逗号隔开）；CHANGES_JSON = configs/size_group_064.json 或 size_group_128.json（一组放 64、128 个泡）
$PY -m worldmodel.planner.size list configs/size_starts.json STARTS_DIR                                    # 把造好的起点列成清单（PLANS.npz、PLANS.json）；之后 planner.cycle plan configs/size_cycle.json STARTS_DIR STARTS_DIR TEST_DIR 出题，run 同上
$PY -m worldmodel.planner.size timing configs/size_timing.json SITE_JSON STARTS_DIR TIMING_DIR NAME        # 计时：同一个起点，"每步重新分解"和"旧分解 + 迭代修正"各算一小段，量一个仿真小步各部分用多久（TIMING_DIR/NAME.json）
$PY -m worldmodel.planner.size forces configs/size_forces.json SITE_JSON FORCES_DIR NUMBER [THREADS]       # 声力核对：NUMBER 号起点，每个泡单独算当标准，和几种分组算出来的声力比（FORCES_NUMBER.json）
$PY -m worldmodel.figures.size test STARTS_DIR TEST_DIR TIMING_DIR EARLIER_DIR FIG_DIR [no]                # 这个测试的图：一张数据图、三段动画、SIZE_TEST.json；EARLIER_DIR = data/20261213_cycle_body（以前那一轮，当背景）
$PY -m worldmodel.figures.size groups configs/size_forces.json FORCES_DIR FIG_DIR [no]                     # 一组放 16、64、128 个泡的对比：一张数据图、一段动画、SIZE_GROUPS.json
$PY -m worldmodel.planner.flow speeds configs/flow_test.json SITE_JSON FLOW_DIR                             # 修改方案的问题一到三（第 34 节）：不走时间步，同一份声力在几种阻力算法下让团平移多快、压扁多快（SPEEDS.npz、FIELDS.npz；FLOW_DIR 是新文件夹）
$PY -m worldmodel.planner.flow detach configs/flow_test.json SITE_JSON FLOW_DIR                             # 一个粒子、一小块粒子离开团的那一刻速度跳不跳（DETACH.npz）
$PY -m worldmodel.planner.flow switching configs/flow_test.json SITE_JSON FLOW_DIR                          # 换一次音调要多久（SWITCH.json）
$PY -m worldmodel.planner.drag plan configs/drag_rpy.json SITE_JSON DATA_DIR CYCLE_DIR DRAG_DIR             # 声阱挪一下（T2）：算法写在设置的 laws 里；新算法的那两种用 configs/drag_rpyb.json、另一个文件夹；之后 run 同上
$PY -m worldmodel.planner.trap plan configs/trap_rpy.json SITE_JSON DATA_DIR FOLLOW_DIR TRAP_ROOT/LAW LAW   # 第 26 节那套题换一种阻力算法重算：LAW = 设置的 laws 里的一个名字（contact_body、contact_rpy、contact_rpyb ……），一种算法一个文件夹；之后 run 同第 26 节
$PY -m worldmodel.planner.cycle plan configs/loosen_node.json DATA_DIR STARTS_DIR NODE_ROOT/LAW LAW         # 只算弄松的那一步（T3）：波峰、在零点上弄松、不出声；LAW 同上；之后 run 同上
$PY -m worldmodel.planner.cycle plan configs/loosen_hold.json DATA_DIR STARTS_DIR HOLD_ROOT/LAW LAW         # 弄松和点形声阱交替；configs/loosen_both.json（BOTH_ROOT/LAW）= 两个音调同时出
$PY -m worldmodel.figures.flow one DATA_DIR FLOW_DIR DRAG_DIR DRAG_BONDED_DIR TRAP_ROOT OLD_TRAP_DIR FIG_DIR [CASE]   # 问题一的图：一张数据图、两段动画、PROBLEM1.json；DRAG_BONDED_DIR = 照 drag_rpyb.json 算的文件夹，OLD_TRAP_DIR = 第 26 节的文件夹
$PY -m worldmodel.figures.flow two FLOW_DIR FIG_DIR                                                         # 问题二的图：一张数据图、一段动画、PROBLEM2.json
$PY -m worldmodel.figures.flow three DATA_DIR NODE_ROOT HOLD_ROOT BOTH_ROOT FIG_DIR [START] [LAW]           # 问题三的图：一张数据图、一段动画、PROBLEM3.json；START、LAW = 动画用第几个起点、哪种算法
$PY -m worldmodel.planner.flow turn configs/flow_test.json SITE_JSON TURN_DIR                               # 调整清单的 A3（第 35 节）：不走时间步，粘成的一块的转动按整块算了以后转得对不对（TURN.npz、TURN.json；TURN_DIR 是新文件夹）
$PY -m worldmodel.planner.trap plan configs/trap_turn.json SITE_JSON DATA_DIR FOLLOW_DIR TURN_ROOT/LAW LAW  # "声阱转向"测试：线形声阱先压 10 步，再每 5 步转 22.5°；LAW = contact_rpyb_adh0（转动不按整块算）、contact_rpybt_adh0（按整块算）；之后 run、measure 同第 26 节
$PY -m worldmodel.planner.size timing configs/size_timing_adjust.json SITE_JSON STARTS_DIR TIMING_DIR one_thread   # 125、250 个粒子的团在生成器现在的算法下一个仿真小步多久
$PY -m worldmodel.figures.adjust d1 SITE_JSON FIG_DIR [no]                                                  # 调整清单 D1 的图：一张数据图、两段动画、ADJUST_D1.json（读哪些文件夹写在程序开头）
$PY -m worldmodel.figures.adjust turn SITE_JSON FIG_DIR [no]                                                # A3 的图：一张数据图、两段动画、ADJUST_TURN.json
$PY -m worldmodel.figures.adjust batch SITE_JSON BATCH_DIR FIG_DIR [SEEDS]                                  # D2 的图：两张数据图（fig_adjust_batch、fig_adjust_batch_cause）、示例运行的动画、ADJUST_BATCH.json；SEEDS = 动画做哪几条运行（逗号隔开，no = 不做）
$PY -m worldmodel.planner.flow wall configs/flow_test.json SITE_JSON WALL_DIR                               # 改动清单的改动 2（第 36 节）：不走时间步，通道壁的修正接得对不对（WALL.npz、WALL.json；WALL_DIR 是新文件夹）
$PY -m worldmodel.planner.drag plan configs/drag_wall.json SITE_JSON DATA_DIR CYCLE_DIR DRAG_WALL_DIR       # "声阱挪一下"在壁的强弱 0、0.5、1、1.5 下各算一遍；之后 run 同第 31 节
$PY -m worldmodel.figures.adjust wall SITE_JSON DATA_DIR WALL_DIR DRAG_WALL_DIR FIG_DIR [START] [OFFSET]    # 改动 2 的图：一张数据图（fig_round2_wall）、一段动画、ROUND2_WALL.json；START、OFFSET = 动画用第几个起点、声阱挪开多少微米
$PY -m worldmodel.figures.adjust accept SITE_JSON BATCH_DIR BEFORE_DIR FIG_DIR [SEEDS] [CLEAN_DIR …]        # 改动 4 的验收表和图（fig_round2_accept、fig_round2_plan）、示例运行的动画、ROUND2_ACCEPT.json；BEFORE_DIR = 改动前的那一批；CLEAN_DIR = 另算的"全是不加扰动的长段"的几批
$PY -m worldmodel.figures.adjust movie SITE_JSON RUN_DIR OUT_MP4                                            # 任意一条跑完的运行的动画（整个画面；有粒子从尽头离场时右上角写已经走了几个）
$PY -m worldmodel.figures.adjust hold SITE_JSON OUT_MP4 RUN_DIR [RUN_DIR …]                                 # 几条运行并排的近景动画：画面跟着这一步声阱对着的团，下面是它沿声阱那条线的长 ÷ 横着的宽随时间
$PY -m worldmodel.figures.round3 substep SUBSTEP_DIR FIG_DIR [CASE]                                         # 第三轮改动清单（第 37 节）改动 3a 的图：仿真小步减半、减到四分之一和原来的比（fig_round3_substep）、一段动画、ROUND3_SUBSTEP.json；CASE = 动画做哪一步
$PY -m worldmodel.figures.round3 accept SITE_JSON BATCH_DIR BEFORE_DIR CHECKS_JSON BEFORE_ACCEPT_JSON FIG_DIR [SEEDS] [CLEAN_DIR …]   # 第三轮的验收表和图（fig_round3_accept、fig_round3_loudness、fig_round3_plan）、示例运行的动画、ROUND3_ACCEPT.json；CHECKS_JSON = r3_draw_checks.py 写的抽法核对，BEFORE_ACCEPT_JSON = 第二轮的 ROUND2_ACCEPT.json
$PY -m worldmodel.figures.round3 clean_hold SITE_JSON OUT_MP4 RUN_DIR [RUN_DIR …]                           # 另算的“高音调的干净长段”里几条运行并排的近景动画
$PY -m worldmodel.figures.pretrain MODEL_DIR FIG_DIR                                                        # 正式一批预训练数据上训练的模型（第 38 节）的检验结果：一张图（fig_pretrain_check）、PRETRAIN_CHECK.json；MODEL_DIR 要先跑过 model.check 和 model.check_by_tag
$PY -m worldmodel.figures.field layer SITE_JSON CHECK_DIR FIG_DIR                                           # 声场公式层的核对（第 40 节）：一张图（fig_field_layer）、FIELD_LAYER.json；CHECK_DIR = model.field_check 写的文件夹
$PY -m worldmodel.figures.field models FIG_DIR NOW_DIR A_DIR B_DIR                                          # 现在的模型和第 40 节随机种子 0 的两个模型的检验结果并排：一张图（fig_field_models）、FIELD_MODELS.json（图上的数、两条过关线过没过）；三个文件夹都要先跑过 model.check 和 model.check_by_tag
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.field seeds FIG_DIR DATA_DIR MODELS_DIR [MODELS_DIR …]         # 四种做法（第 38 节的旧模型、模型 A、模型 B、组合模型）各个随机种子并排的柱状图（第 43 节；要 PyTorch 的环境）：一张图（fig_field_seeds，PNG + PDF）、FIELD_SEEDS.json（图上的数、同一批团上的位置差、和种子 0 的模型 B 成对比的差、组合模型对配它的模型 B 的两条判据、一步的形状误差）、TABLE_SHAPE_COMPARISON.md（英文对照表，上一版清单的六个模型只进这张表）；各个 MODELS_DIR 里名字认得的模型文件夹都算进来，读的是带范围的结果，都要先带 --largest-fraction-min 0.5 跑过 check、check_by_tag、check_holds。第 44 节起 d 格是整段的五档答对率，表后面多四张档次的表；带档次头的模型（field_no_plates_shape_levels_seed<k>）和它们上一层的 CHECK_LEVELS_SCOPE.json 只进表、不进图
$PY -m worldmodel.figures.field seed_bars FIG_DIR NOW_DIR MODELS_DIR                                        # 同样这些模型画成机器学习论文常见的柱状图（第 40 节）：一张图（fig_field_seed_bars）、FIELD_SEED_BARS.json
$PY -m worldmodel.figures.accel CHECKS_DIR FIG_DIR [CASE]                                                   # 加快生成的改动清单（第 39 节）各处改动的对照：一张图（fig_accel_checks）、两段动画、ACCEL_CHECKS.json；CHECKS_DIR = data/20261215_accel_checks；CASE = 动画和 d 图用哪一个低音调的步
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.check_runs OUT_DIR CHECK_DIR OLD_DIR DATA_DIR FIRST_NEW         # 多算的一批检验运行（第 45 节）：带档次头的模型（三个种子合抽）在原来的运行、新运行、两者合起来的保持段上，档次范围包得住几成、概率偏向“变长”多少、比基础概率好多少。只读检验结果，不跑模型。第 45 节：CHECK_DIR = models/20261218_check_runs（data/20261218_run_scripts/check_batch.sh 写的），OLD_DIR = models/20261218_shape_levels（“原来的范围”取第 44 节定的阈值）；第 47 节的新默认模型：CHECK_DIR = models/20261219_766_train_runs，OLD_DIR 写 own（它没有只在原来的运行上检验过，“原来的范围”用它自己在原来运行的 52 个验证段上定的阈值）；DATA_DIR = data/20261218_check_runs_with_512，FIRST_NEW = 512；写 OUT_DIR/fig_check_runs（PNG + PDF）、CHECK_RUNS.json
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.held_steps OUT_DIR DATA_DIR OLD_DIR NEW_DIR                   # “声阱已开几步”这个输入有没有用（第 46 节）：a 一步的形状误差按声阱已开几步分开，旧、新小网络对比（小网络只往前算一遍）；b 整段误差的成对的差；c 五档答对率。DATA_DIR = data/20261218_check_runs_with_512，OLD_DIR = models/20261217_shape_net，NEW_DIR = models/20261218_held_steps（要有 compare_holds 写的 COMPARE_HOLDS.json）；写 OUT_DIR/fig_held_steps（PNG + PDF）、HELD_STEPS.json；几秒
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.learning_curve OUT_DIR CURVE_DIR KIND                       # 数据量—准确率曲线（第 46 节）：形状小网络用 96、192、384 条（原来训练运行的 25 %、50 %、100 %）和 766 条训练运行训出来，整段误差和五档答对率。CURVE_DIR = models/20261218_held_steps/learning_curve（要有 compare_holds 写的三个 COMPARE_HOLDS_runs*_to_*.json），KIND = field_no_plates_shape_net；只读训练记录、整段检验和 compare_holds 的结果，不跑模型；写 OUT_DIR/learning_curve（PNG + PDF）、LEARNING_CURVE.json
PYTHONPATH=. $TORCH_PY -m worldmodel.figures.level_compare OUT_DIR OLD_DIR NEW_DIR DATA_DIR                # 两组带档次头的模型（各自三个种子合抽）在同一批测试段上比档次概率和档次范围（第 47 节）：覆盖、范围几档、对数损失和 Brier 分数减基础概率、最可能的一档、偏向“变长”、可靠性、范围全在“变长”里的段，a–e 格写成对的差。OLD_DIR = models/20261218_check_runs（现在的默认模型），NEW_DIR = models/20261219_766_train_runs（要有 compare_holds 写的 COMPARE_HOLDS.json），两组都要有 check_levels 的 CHECK_LEVELS_SCOPE.* 和三个种子的 CHECK_HOLDS_SCOPE.npz；DATA_DIR = data/20261218_check_runs_with_512；只读检验结果，不跑模型；写 OUT_DIR/fig_level_compare（PNG + PDF）、LEVEL_COMPARE.json
$PY -m worldmodel.vessel.scene CONFIG_JSON VESSEL_DIR OUT_DIR                                               # “血管环境”第一版场景（第 63 节）：从血管工程 VESSEL_DIR（只读）里取出选定的一段放进场景坐标；OUT_DIR 要是新的文件夹，写 SCENE.json 和两种 z 的取法各一份 centreline.csv、wall.npz、work_points.json；CONFIG_JSON = configs/vessel_scene.json
$PY -m worldmodel.vessel.helmet_design CONFIG_JSON SCENE_DIR OUT_DIR                                        # helmet 的声场设计研究（第 63 节）：四个布置在三个工作点上的 Q1、Q2、Q3，写 HELMET_DESIGN.json（约 35 秒）；CONFIG_JSON = configs/helmet_design.json，SCENE_DIR = 上一条的 OUT_DIR
$PY -m worldmodel.figures.helmet_design scene OUT_DIR SCENE_DIR                                             # 场景的图（fig_vessel_scene）：两种 z 的取法各一行
$PY -m worldmodel.figures.helmet_design layouts OUT_DIR SCENE_DIR DESIGN_DIR ORIENTATION                    # 每个布置一张真实比例的图（fig_layout_<名字>）；ORIENTATION = branches_rise 或 branches_descend
$PY -m worldmodel.figures.helmet_design scores OUT_DIR DESIGN_DIR ORIENTATION                               # 成绩图（fig_layout_scores）和“片离多远”的图（fig_reach_vs_distance）
$PY -m worldmodel.figures.vessel whole|detail|turn OUT_DIR VESSEL_DIR                                       # 整个血管模型的三维图、选定区域的近景、转圈动画（读题用；figures/20261226_vessel_model）
$PY tools/make_helmet_input.py DESIGN_JSON OUT_JSON                                                          # 从 helmet 的设计文件抽出圆片清单（仿真器的格式，相对对准点）；两种设计文件都认：芯片用的 helmet（helmet_layout_v7.json，取 A 版）和血管段的新装置（GEOMETRY.json 的 helmet.discs，第 64 节）
$PY -m worldmodel.vessel.force_account check|route RIG_JSON OUT_DIR                                          # 第 64 节：check 核对新装置对准弯处时的 Q1、Q2 和第 63.4 节的数（CHECK.json）；route 写路线上的各个点（ROUTE.json）；RIG_JSON = configs/vessel_rig.json
$PY -m worldmodel.vessel.force_account slopes RIG_JSON SITE_JSON OUT_DIR                                     # 几种声阱在团心处的声压斜率，原来的写法直接用在 16 片上和“下圈照抄上圈”各算一遍（SLOPES.json）
$PY -m worldmodel.vessel.force_account pits RIG_JSON SITE_JSON OUT_DIR                                       # 第 65 节，按需要求解：核对新阵列上长条的坑、圆的坑能做到的最大陡度和理论极限（差超过容差就停下），迭代轮数的扫描，18 个候选各自翻译成了什么坑、在芯片的 helmet 和新阵列上各做到多少（PITS.json；约 2 分钟）；竖直斜率放宽多少照 traps.vertical_max（第 66 节）
$PY -m worldmodel.vessel.force_account forces RIG_JSON SITE_JSON OUT_DIR NUMBER [SETTING]                    # 一个起点的团在路线每个点上、离阱心各个距离时受的声力（FORCES_NUMBER.npz；笔记本上 4 个同时算，每个 25–42 分钟）；SETTING 不写 = 配置的 traps.setting（按需要求解），写 copied_below = 对照的“下圈照抄上圈”
$PY -m worldmodel.vessel.force_account collect RIG_JSON OUT_DIR                                              # 合成力的账：需要的力、能给的力、余量、抵住浮力要离阱心多远、各条过关线过没过（FORCE_ACCOUNT.json）
$PY -m worldmodel.figures.force_account setting|route OUT_DIR ACCOUNT_DIR [EARLIER_DIR]                      # 第 64、65 节的图：fig_trap_setting（新阵列上喇叭怎么设）、fig_force_account（沿路线的力的账；route 给了 EARLIER_DIR 就把另一种开法的那一份账用浅色画成对照）
$PY -m worldmodel.figures.force_account pits OUT_DIR ACCOUNT_DIR                                             # 第 65 节：fig_pits（求解的核对、轮数的扫描、18 个候选的表、解出来的坑的声压）
$PY data/20261228_run_scripts/small_tests/make_configs.py                                                    # 第 65 节两个小试验的 14 份闭环配置；在机器上跑的次序、回归的逐步比较、出表见同一个文件夹的 README.txt
$PY -m worldmodel.figures.small_tests OUT_DIR REPORT_JSON                                                    # 第 65 节：fig_small_tests（两个小试验的结果）；REPORT_JSON = 出表脚本 report.py 写的 SMALL_TESTS.json
$PY data/20261228_run_scripts/drift_tests/replay.py RANGE_JSON MIX OUT_JSON NAME=LOOP_DIR [...]              # 第 66 节，漂移量 b 的离线重放：读第 65 节三个坡度的闭环记录，不跑仿真、不跑模型（DRIFT_REPLAY.json）
$PY data/20261228_run_scripts/drift_tests/offset_readings.py RIG_JSON FORCES_DIR OUT_JSON                    # 第 66 节：“抵住浮力要离阱心多远”的两种算法（两边取大的、只看被推的那一边）各算一遍（OFFSET_READINGS.json）
$PY data/20261228_run_scripts/drift_tests/make_configs.py                                                    # 第 66 节三个闭环试验的 12 份配置；在机器上跑的次序、出表见同一个文件夹的 README.txt
$PY data/20261228_run_scripts/drift_tests/report.py TESTS_DIR RANGE_JSON OUT_JSON                            # 第 66 节三个闭环试验的汇总（DRIFT_TESTS.json）：到位几条、过没过线、b 的值、预测落在范围里的次数、挑的候选
$PY -m worldmodel.figures.drift_tests tests OUT_DIR REPORT_JSON                                              # 第 66 节：fig_drift_tests（三个闭环试验的结果）
$PY -m worldmodel.figures.drift_tests pits OUT_DIR PITS_JSON EARLIER_PITS_JSON                               # 第 66 节：fig_pits_vertical（竖直斜率放宽到 1 % 以后 18 个候选的坑，和严格为 0 的比）
$PY data/20261228_run_scripts/integral_hold/pull_readings.py STATES_JSON OUT_JSON NAME=LOOP_DIR [...]        # 第 67 节，离线核对：长条坑偏开团心多远、团朝它走多少（照清单的算法，和投影到零线法向上的算法；只读闭环的记录）
$PY data/20261228_run_scripts/integral_hold/make_configs.py                                                  # 第 67 节三个闭环试验的 18 份配置（两种做法）；在机器上跑的次序、出表见同一个文件夹的 README.txt
$PY data/20261228_run_scripts/integral_hold/report.py TESTS_DIR RANGE_JSON OUT_JSON                          # 第 67 节三个闭环试验的汇总（HOLD_TESTS.json；第 71 节的第三、四条线也用它，文件夹里没有回归的记录时不读）：到位几条、过没过线、稳住的读数、b 和 c 的值、挑的候选、预测落在范围里的次数
$PY data/20261228_run_scripts/integral_hold/swirl_scan.py RIG_JSON SITE_JSON EXAM_DIR REHEARSAL_DIR OUT_JSON # 第 67 节：排练里被漩涡数检查拦停的决策的离线复算（SWIRL_SCAN.json；仿真器的环境，不跑仿真；笔记本上约 7 分钟）
$PY -m worldmodel.figures.integral_hold tests OUT_DIR REPORT_JSON PULL_JSON                                  # 第 67 节：fig_integral_hold（三个闭环试验的结果）
$PY -m worldmodel.figures.integral_hold swirl OUT_DIR SCAN_JSON                                              # 第 67 节：fig_swirl_scan（按需要求解的长条坑在各个零线方向上的漩涡数，50 轮和 20 轮）
$PY data/20261228_run_scripts/swirl_bound/swirl_check.py RIG_JSON SITE_JSON REHEARSAL_DIR BEFORE_JSON OUT_JSON WORKERS  # 第 68 节，离线核对：长条的坑带不带“漩涡数的要求”各解一遍（SWIRL_CHECK.json；仿真器的环境，线性代数库各用一个线程）
$PY data/20261228_run_scripts/swirl_bound/make_configs.py                                                    # 第 68 节两个闭环试验的 11 份配置；在机器上跑的次序、出表见同一个文件夹的 README.txt
$PY data/20261228_run_scripts/swirl_bound/report.py TESTS_DIR RANGE_JSON OUT_JSON                            # 第 68 节两个闭环试验的汇总（SWIRL_TESTS.json）：到位几条、过没过线、漩涡检查的读数、零线的方向
$PY -m worldmodel.figures.swirl_bound check OUT_DIR CHECK_JSON                                               # 第 68 节：fig_swirl_bound_check（离线核对）
$PY -m worldmodel.figures.swirl_bound tests OUT_DIR REPORT_JSON                                              # 第 68 节：fig_swirl_bound_tests（两个闭环试验的结果）
$PY -m worldmodel.planner.fork_states slopes SLOPES_JSON SET COMBOS_JSON OUT_JSON                            # 第 69、70 节，补数据：带推力的分叉的清单（SLOPES_JSON = configs/slope_forks.json，SET = 它的四套起点之一，COMBOS_JSON = planner/thrust.py 的 combos 写的组合表；仿真器的环境）；第 69 节按坡度分档的出法已由第 70 节的取代，在机器上算分叉、训练、各条线见 data/20261229_run_scripts/thrust/README.txt
$PY data/20261228_run_scripts/free_drift/lines.py MODEL_DIR DATA_DIR PART OUT_JSON [RANGE_JSON]              # 第 69 节，补数据：只读样本就能算的两条线（五种动作各自的斜率；给了 RANGE_JSON 另算落在范围里的比例；带 PyTorch 的环境）
bash data/20261228_run_scripts/vessel_programs/laptop_regression.sh SITE_JSON NAME [BASELINE]                # 第 69 节：笔记本上的回归（第 65 节那条回归任务跑一遍，给了 BASELINE 就逐步比；SIM = 仿真器的解释器）
$PY data/20261228_run_scripts/vessel_programs/cap_points_scan.py RIG_JSON SITE_JSON BEFORE_JSON OUT_JSON WORKERS  # 第 69 节：声压上限的点换成球以后长条坑的离线扫描（CAP_POINTS_SCAN.json；仿真器的环境，线性代数库各用一个线程）
$PY data/20261228_run_scripts/legs_in_a_row/make_configs.py                                                  # 第 69 节：“连着走”试验的配置（configs/closed_loop_route_10deg.json）和笔记本上试走的配置（closed_loop_route_trial.json）
$PY data/20261228_run_scripts/vessel_programs/make_w1_trial.py                                               # 第 69 节：血管里 W1 处试走一条的配置（configs/closed_loop_route_w1_trial.json；仿真器的环境）
bash data/20261228_run_scripts/legs_in_a_row/laptop_trial.sh SITE_JSON NAME [CONFIG]                         # 第 69 节：笔记本上试走一份连着走的配置，写 data/20261228_vessel_programs/NAME/ 和它的 ROUTE_REPORT.json
$PY -m worldmodel.planner.legs report CONFIG_JSON OUT_DIR OUT_JSON                                           # 第 69 节：一遍连着走的闭环的两条过关线和读数（ROUTE_REPORT.json）
$PY -m worldmodel.figures.vessel_programs OUT_DIR CAP_JSON CHIP_TRIAL_DIR VESSEL_TRIAL_DIR                   # 第 69 节：fig_vessel_programs（上限点的扫描、芯片上和血管里的两次试走）
$PY -m worldmodel.planner.thrust draw THRUST_JSON OUT_DIR                                                    # 第 70 节：抽“推力比 × 减慢倍数 × 方向”的组合（THRUST_JSON = configs/slope_forks.json；DRAWN.json）
$PY -m worldmodel.planner.thrust pull THRUST_JSON SITE_JSON OUT_DIR SET [FIRST LAST]                         # 第 70 节：每个起点在冻结的团上求浮力和三对长条坑的最大拉力（不跑动力学；仿真器的环境）
$PY -m worldmodel.planner.thrust combos THRUST_JSON OUT_DIR                                                  # 第 70 节：组合换成倾角、推力朝向、wall_strength（COMBOS.json、STARTS.json）
$PY -m worldmodel.planner.thrust inputs THRUST_JSON OUT_DIR COUNTS_JSON                                      # 第 70 节：开跑前的输入核对（INPUT_CHECK.json；要先有 fork_states archives 写的 ARCHIVES.json）
$PY -m worldmodel.planner.fork_states first LIST_JSON STATE COUNT OUT_JSON                                   # 第 70 节：一份分叉清单里某个状态的头 COUNT 条（量速度用）
$PY -m worldmodel.planner.fork_states archives SLOPES_JSON OUT_JSON                                          # 第 70 节：各个起点存档里的粒子数（在放存档的机器上跑）
bash data/20261229_run_scripts/thrust/chain.sh WORKERS SET [SET …]                                            # 第 70 节：在租的机器上一套接一套算带推力的分叉（里面调 forks.sh）
bash data/20261229_run_scripts/thrust/train.sh                                                               # 第 70 节：分叉并进训练集、从默认模型接着训三个种子、算四条判据和第一条线（租的机器）
$PY data/20261229_run_scripts/thrust/lines.py MODEL_DIR DATA_DIR PART COMBOS_JSON OUT_JSON [RANGE_JSON]      # 第 70 节：第一、二条线（五种动作 × 减慢倍数两组的斜率；给了 RANGE_JSON 另算落在范围里的比例；带 PyTorch 的环境）
$PY -m worldmodel.planner.estimate offline ESTIMATE_JSON MODEL_DIR DATA_DIR COMBOS_JSON OUT_JSON             # 第 70 节：从头几步估 wall_strength 和自由漂移的离线检验（带 PyTorch 的环境；这一轮没有在正式数据上跑）
$PY data/20261229_run_scripts/thrust/make_configs.py                                                         # 第 70 节：第三、四条线、重标范围和“连着走”的闭环配置（configs/closed_loop_free_drift_*.json、closed_loop_route_thrust_*.json）
bash data/20261229_run_scripts/thrust/loops.sh regression | lines WORKERS | route NAME WORKERS               # 第 70 节：租的机器上的回归、第三和第四条线的闭环、“连着走”（后两样这一轮没有跑）
bash data/20261229_run_scripts/thrust/checks.sh                                                              # 第 70 节：第二条线和估计办法的离线检验（这一轮没有跑）
bash data/20261229_run_scripts/thrust/wall_scan.sh                                                           # 第 70 节：默认模型的位置预测对 wall_strength 的离线扫描（笔记本上；wall_scan.py 汇总成 WALL_SCAN.json）
$PY data/20261229_run_scripts/thrust/facet_angles.py RIG_JSON OUT_JSON                                       # 第 70 节：沿管顶路线相邻三角面法向夹角的分布（FACET_ANGLES.json）
$PY data/20261229_run_scripts/thrust/records.py COMBOS_JSON TRAIN_FORKS_DIR TRAIN_DATA_DIR EXAM_DIR OUT_JSON # 第 70 节：每一套分叉怎么结局、没正常跑完的逐条、每个组合的自由漂移（RECORDS.json）
bash data/20261229_run_scripts/thrust/cases.sh                                                               # 第 70 节：新模型在 6 条考试起点的分叉上的例子动画（笔记本上）
$PY -m worldmodel.figures.thrust inputs OUT_DIR FORKS_DIR THRUST_JSON                                        # 第 70 节：fig_thrust_inputs（组合的覆盖、每个起点的浮力和拉力、两个离线扫描、三角面的夹角）
$PY -m worldmodel.figures.thrust lines OUT_DIR NAME LINE_JSON [REFERENCE_JSON]                               # 第 70 节：fig_thrust_NAME（五种动作 × 减慢倍数两组：模型说的位移对实际位移）
$PY -m worldmodel.figures.thrust estimate OUT_DIR ESTIMATE_JSON                                              # 第 70、71 节：fig_thrust_estimate（估计办法的离线检验；正式的数据是第 71 节的）
bash data/20261229_run_scripts/drift_share/train.sh                                                          # 第 71 节：开训前的两件核对 → 从默认模型接着训（份额 × 自由漂移，24 遍）→ 四条判据 → 改过的第一条线（租的机器上）
$PY data/20261229_run_scripts/drift_share/start_checks.py MODEL_JSON PREVIOUS_DIR DATA_DIR OUT_JSON          # 第 71 节：开训前的两件核对（START_CHECKS.json）
$PY data/20261229_run_scripts/drift_share/lines.py MODEL_DIR DATA_DIR PART COMBOS_JSON OUT_JSON [RANGE_JSON] # 第 71 节：改过的第一条线（PART = train）、第二条线（all，给 RANGE_JSON 时另算落在范围里的比例）、只出失败出口的表（all_failure_only）
$PY data/20261229_run_scripts/drift_share/range_by_kind.py LINE_TWO_JSON OUT_JSON                            # 第 71 节：第二条线“落在范围里的比例”按组合 × 长条的坑、圆的坑分开（只报）
$PY data/20261229_run_scripts/drift_share/route_readings.py OUT_DIR OUT_JSON                                 # 第 71 节：“连着走”每一步挪了多少、离当前的点多远，每次决策的 b、c 和被挡掉的候选（ROUTE_READINGS.json）
$PY data/20261229_run_scripts/drift_share/make_configs.py                                                    # 第 71 节：新模型的第三、四条线、重标范围和“连着走”的闭环配置（configs/closed_loop_drift_share_*.json 等，从第 70 节那一套复制）
NAME=drift_share OUT=data/20261229_drift_share_loops bash data/20261229_run_scripts/thrust/loops.sh lines WORKERS # 第 71 节：新模型的第三、四条线的闭环和重标范围（NAME、OUT 不给时是第 70 节的那一套）
MODEL=… LINES=… RESULTS=… bash data/20261229_run_scripts/thrust/checks.sh                                    # 第 71 节：新模型的第二条线和估计办法的离线检验（三个环境变量的写法见 drift_share/README.txt）
MODEL=… FIGURES=… bash data/20261229_run_scripts/thrust/cases.sh                                             # 第 71 节：新模型在同样 6 条考试起点的分叉上的例子动画（笔记本上）
$PY -m worldmodel.figures.drift_share route OUT_DIR READINGS_JSON                                            # 第 71 节：fig_drift_share_route_steps、fig_drift_share_route_terms（默认模型的“连着走”）
$PY -m worldmodel.figures.drift_share lines OUT_DIR LINE_JSON [NAME=EARLIER_JSON …]                          # 第 71 节：fig_drift_share_line_one（改过的第一条线六格，和别的模型的斜率）
$PY -m worldmodel.figures.drift_share report OUT_DIR LINE_JSON EXAM_JSON                                     # 第 71 节：fig_drift_share_report（失败出口、误差按“量完以后第几步”、学出来的份额）
$PY -m worldmodel.figures.drift_share later OUT_DIR LINE_TWO_JSON LINE_TWO_DEFAULT_JSON COMBOS_JSON REPORT_JSON EARLIER_REPORT_JSON # 第 71 节：fig_drift_share_later（落在范围里的比例、闭环到位几条）
```

配置里有练习题（`practice` 一块）时，训练前要先出题：练习题文件的位置写在 `practice.file` 里（`configs/model.json` 的是 `data/20261208_practice/practice.npz`，`configs/model_main_clump.json` 和 `configs/model_mix_in.json` 的是 `data/20261209_practice_main_clump/practice.npz`）。`configs/model_field.json` 和 `configs/model_field_no_plates.json` 没有练习题，不用出题；它们第一次读一批样本时会把每条样本团所在位置的声场算好，存成样本文件夹里的 `field_<样本文件名>.npz`（第 40 节）。

`configs/site_*.json` 写这台机器上的路径和算力设置（仿真器在哪、大表放哪、声场用显卡还是 CPU）。`CHANGES_JSON` 是第 3 节说的改动文件，不给就全用 `configs/generator.json`。

服务器上（路径换成 `/workspace/...`，用 `configs/site_server.json`，Python 是 `/workspace/envs/microbubble/bin/python`）：

```bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
setsid nohup /workspace/envs/microbubble/bin/python -m worldmodel.datagen.generate batch \
  /workspace/new_microbubble_world_model/configs/site_server.json \
  /workspace/new_microbubble_world_model/data/<日期_名字> FIRST LAST 15 < /dev/null > <记录文件> 2>&1 &
```

同一个种子得到同一个起始状态和同一串旋钮（笔记本和服务器对比过种子 1：旋钮逐位相同，起始位置只差最后一位小数）。之后的运动在两台机器上不保证相同：种子 1 的前 1.04 秒两边一样，之后走岔了（原因没有查）。成批跑时已经有 `RUN.json` 的运行会跳过，没跑完的运行从它存下的最后一步接着算（每走完一步存一次档，2026-12-15 起，第 39 节；存档以后改过种子或 `configs/generator.json` 的，这条运行从头算），所以中断后用同一条命令接着跑；想要更多样本，把 `LAST` 改大再跑一次。每条运行只用一个线程，`WORKERS` 是同时跑几条（服务器配额 15.36 核，用 15）。

同步到 GitHub（仓库 `OZAKI39/trial_shape_change`，2026-12-13 用户要求）：只带运行要用的代码、关键数据和日志，带什么、不带什么写在 `tools/sync_to_github.py` 开头；仓库首页的说明取自 `tools/sync_to_github_README.md`。`GIT_DIR` 是一个只有 git 记录、没有工作文件的文件夹（`git clone --bare` 得到）；不复制源文件，仿真器和实验工程各自的 git 记录不动。第一次同步（1444 个文件，约 560 MB）整份一次推不上去（GitHub 返回 408），是把同一份内容分成 16 份、每份不到 40 MB 依次推的；以后只推改过的文件，一次就够。

```bash
python3 tools/sync_to_github.py list                       # 只列清单：各部分多少个文件、多少 MB
python3 tools/sync_to_github.py commit GIT_DIR MESSAGE     # 把清单里的文件做成一次提交，接在 main 分支后面
git --git-dir=GIT_DIR push origin main
```

## 5. 写出来的文件

```
OUT_DIR/
  runs/run_<种子>/
    RUN.json         这条运行的全部说明：画面位置、起始状态、是否跑完、停下的原因、用时、所用配置
    start.npz        起始状态（粒子，和它们代表的泡）
    knobs.npz        每一步的旋钮
    trajectory.npz   每 20.4 毫秒一次的粒子位置
    objects.npz      跟踪程序找到的泡泡团（每帧每个一行）、事件、轮廓
    samples.npz      按步取好的样本
    sim/             仿真器自己的输出（SUMMARY.json、trajectory.h5）
    resume.pkl、resume_frames/   只在没跑完的运行里有：走完的最后一步的存档，和到那一步为止的粒子位置、相机画面；跑完就删掉
    ERROR.txt、STOP  成批跑时看护的主程序留下的（第 48 节）：算这条运行的子进程出过什么事（每件事一行）；STOP = 这条运行卡住过，被停下了
  logs/run_<种子>.log    成批跑时每条运行的输出（摘要、出错信息、出事时的调用栈）
  prefix/run_<种子>/     读档分叉（第 48 节）时把原来的运行重算到分叉那一步留下的存档：start.npz、resume.pkl、resume_frames/、parts/、PREFIX.json；分叉都算完以后存档可以删（12-19 那一批已删，留着 start.npz 和 PREFIX.json）
                         大团靶子（第 49 节，generate target）的起点也写在这里：同一个文件夹既是一条算到分叉那一步的运行（RUN.json、samples.npz 等），又留着存档；PREFIX.json 里另有造起点的时间和内存、分叉那一刻相机看到的这个团
  dataset.npz        所有运行的样本拼在一起，一行一条样本
  DATASET.json       统计和每条运行的一行摘要
  dataset_main_clump.npz    "主要的团 + 近邻"的样本（generate retake 写的），一行 = 一步里的一个主要的团
  DATASET_MAIN_CLUMP.json   它的统计
```

`RUN.json` 的 `simulation` 里 2026-12-15 起多四项（第 39 节）：`resumes`（这条运行中断以后接着算了几次）、`checkpoint_s`（存档一共用了几秒）、`coupling_reuse`（联立求解沿用旧分解的记数：解了几次、迭代了几次、重新分解了几次）、`contact_rows`（接触步每个小步平均：宽名单里多少对、交给求解器多少对、真正顶着的多少对，另有补名单的总轮数）。`DATASET.json` 多两个数：`runs_resumed`（接着算过的运行数）和 `runs_stopped_by_step_budget`（有一步算满 4 小时被停下的运行数）。

一条运行怎么结束的记在 `RUN.json` 的 `simulation.ended`，`simulation.status` 是对应的大写写法：`all_steps`（走完，`PASS`）、`no_cluster_in_view`（画面里连着 3 步没有团，`ENDED_NO_CLUSTER_IN_VIEW`）、`all_particles_left`（粒子全部离场，`ENDED_ALL_PARTICLES_LEFT`）、`too_few_particles`（场里剩不到 4 个粒子，`ENDED_TOO_FEW_PARTICLES`；2026-12-15 起）、`stopped`（被仿真器停下，`status` 是仿真器给的；或者卡住了、被成批跑的看护停下，`status` 是 `STALLED`，`reason` 写第几步超时，第 48 节）。`DATASET.json` 的 `runs_by_end` 是每一种各有几条，`runs_stopped_by_the_supervisor` 是被看护停下的有几条。读档分叉的运行（第 48 节）`RUN.json` 多一项 `fork`（原来的种子、第几步分叉、第几个起点、第几个候选、分叉的编号），`steps_requested` 是要它算到的那一步；样本文件里它只有分叉那一步以后的样本，`seed` 一列是分叉的编号，另有 `fork_state`、`fork_candidate` 两列。候选号：0–13 是第 48 节的 14 种声阱，14 是“原样”，15–22 是第 50 节的 8 种搬运做法（A20、A40、A40s、B20、B40、B0、P50、P25）；闭环里搬运的四个候选是 23–26。

`dataset.npz` 里的数组（N = 样本数）：

| 数组 | 形状 | 内容 |
|---|---|---|
| `tone_Hz`, `duration_s`, `strength`, `timing_rad` | N, N, N×16, N×16 | 这一步的旋钮 |
| `last_tone_Hz` 等 | 同上 | 上一步的旋钮（第一步为 0，`has_history` 为假） |
| `before`, `before_mask` | N×4×10, N×4 | 之前的泡泡团（8 个数 + 上一步挪了多少），和哪几个位置真的有团 |
| `after`, `after_mask` | N×8×8, N×8 | 之后的泡泡团，和哪几个格子用上了 |
| `after_from` | N×8×4 | 之后的每个团里，来自 4 个之中每一个的泡占这个团的几成 |
| `split`, `merge`, `merge_with_other` | N | 这一步有没有分裂、4 个之间的合并、和 4 个之外的团合并 |
| `lost`, `unseen_fraction` | N×4 | 4 个之中哪个已经找不到由它变来的团；每个的泡有几成不在任何认出来的团里 |
| `before_extra`, `after_extra`, `outside_area_um2`, `objects_in_view` | | 只存不喂的数 |
| `seed`, `step`, `view_centre_y_um`, `stem_peak_Pa` | N | 哪条运行的第几步、画面位置、这一步竖通道里最大的声压 |

`dataset_main_clump.npz` 里和上面不一样的数组（M = 样本数；旋钮、`seed`、`step` 等同上）：

| 数组 | 形状 | 内容 |
|---|---|---|
| `row`, `clump` | M | 这条样本出自 `dataset.npz` 的第几行、主要的团是那一步里第几大的团（从 0 数） |
| `before`, `before_mask`, `before_id` | M×4×10, M×4, M×4 | 交给模型的团：第 0 个是主要的团，后面是离它最近的 3 个，从近到远；哪几个位置真的有团；跟踪程序的编号 |
| `before_gap_um` | M×4 | 每个团和主要的团边到边隔多远（主要的团自己记 0） |
| `after`, `after_mask`, `after_id` | M×4×8, M×4, M×4 | 主要的团变成的团，面积大的在前 |
| `after_from` | M×4×4 | 要答的每个团里，来自交给模型的每一个团的泡占这个团的几成 |
| `split`, `merge`, `merge_with_other` | M | 主要的团变成了不止一个团；要答的团里有来自近邻的泡；要答的团里有来自没交给模型的团的泡 |
| `lost`, `unseen_fraction` | M | 主要的团已经找不到由它变来的团；它的泡有几成不在任何认出来的团里 |

## 6. 仿真器那边为此改了什么

只改了一处，方程和算法没有动：`microbubble/forces.py` 里检查指令的地方原来写死"4 路"，现在按声源个数来（4 片的芯片仍是 4，helmet 是 16）；`microbubble/gpu.py` 的两个显卡声场类补了一个同名属性 `elements` 供它读。

## 7. 第一批样本（2026-12-08，服务器，小步 63.75 微秒）

`data/20261208_first_batch/`（种子 0–511，8 个泡一组、大团 64–255 个泡均匀取，服务器上 15 条同时跑），图和动画在 `figures/20261208_first_batch/`，全部数字在 `DATASET.json`。

| | |
|---|---|
| 运行 | 512 条；434 条跑满 20 步，78 条提前结束（全部是有粒子走到了有壁段的尽头） |
| 样本 | 9332 条（跑满时是 10240 条的 91 %） |
| 用时 | 服务器 108 分钟：每小时 285 条运行、约 5200 条样本；一条跑满的运行 45–1032 秒（中位数 150 秒），随粒子数增加 |
| 每个仿真小步 | 平均：声场 0.62 毫秒、查表 1.16、耦合求解 1.29、接触 1.42 |
| 计算时间的去向（整批 26.1 个核时，`fig_time`） | 一条运行 = 32000 个小步，一步接一步，只用一个核。接触步 22.6 %、查表 18.5 %、粒子两两之间的力 15.9 %、耦合求解 10.3 %、耦合的检查 10.2 %、声场（显卡）9.9 %、画面和跟踪 6.0 %、其余 6.7 %。粒子 200 个以上的运行占条数的 15 %、占时间的 37 % |
| 每个音调的样本数 | 148–192 条 |
| 竖通道里最大的声压 | 中位数 17.8 kPa（5 %–95 %：9.1–26.5 kPa）；1.1 % 的步被 30 kPa 上限调小 |
| 泡所在位置的声压（每一步开始时，`fig_loudness`） | 中位数 7.4 kPa（10 %–90 %：2.8–14.0 kPa），最大的 1 % 在 20.3 kPa 以上；各音调的中位数 6.2–8.5 kPa |
| 交给模型的泡泡团里这一步分裂的 | 37122 个里 7.5 %；1.0–1.5 MHz：所在位置声压 3 kPa 以下 3.5 %，12 kPa 以上约 32 %；0.65 MHz 及以下、2.5 MHz 及以上在各档声压下都不超过 3.3 % |
| 有分裂的样本 | 22.1 %（1.0–1.5 MHz 一段 52 %，1.15 MHz 最多：58 %；0.65 MHz 及以下 1.7 %，2.5 MHz 及以上 2.3 %） |
| 4 个之间合并 / 和 4 个之外的团合并 | 2.9 % / 18.2 % |
| 找不到去向的团 | 0.56 % 的样本里有 |
| 8 个格子不够用 | 23 条样本（0.25 %） |
| 泡泡团挪动的快慢（没有分裂合并的样本，中位数） | 0.1–0.2 MHz：21 微米/秒；0.55–0.65 MHz：191 微米/秒；2.65–2.75 MHz：18 微米/秒 |

提前结束的 78 条运行，画面中心都在 +0.3 毫米以上（222 条里的 68 条）或 −1.4 毫米以下（60 条里的 10 条）：这些画面里包含了有壁段的尽头。画面中心在两者之间的 230 条全部跑满。

图：`fig_run`（一条运行的全貌）、`fig_samples`（三条样本）、`fig_lineage`（一帧之内的合并）、`fig_dataset`（整批统计）、`fig_time`（计算时间的去向，数在 `TIME.json`）、`fig_loudness`、`fig_loudness_choice`（两个声压数，数在 `LOUDNESS.json`）；动画：`run_000012.mp4`、`run_000161.mp4`、`run_000487.mp4`。画图时挑了哪条运行、哪一步记在 `FIGURES.json`。

服务器上的原件在 `/workspace/new_microbubble_world_model/data/20261208_first_batch/`（含每条运行的 `sim/trajectory.h5`；本机这份没有取这个文件，其余相同）。

## 8. 同样的种子、小步 0.51 毫秒的一批（2026-12-08，服务器）

`data/20261208_step_0p51ms/`（种子 0–511，和第一批是同样的起始状态和旋钮，只有小步长不同；服务器上 15 条同时跑），图和动画在 `figures/20261208_step_0p51ms/`，两批对比的全部数字在那里的 `COMPARE.json`。对比图是 `fig_compare`，带状范围 = 把 512 个种子有放回地重抽 300 次的 2.5 %–97.5 % 范围。

| | 第一批（63.75 微秒） | 这一批（0.51 毫秒） |
|---|---|---|
| 运行 | 512 条；434 条跑满，78 条提前结束 | 512 条；435 条跑满，77 条提前结束（原因同样全部是有粒子走到了有壁段的尽头） |
| 样本 | 9332 条 | 9279 条 |
| 服务器用时 | 108 分钟（每小时约 5200 条样本） | 22.6 分钟（每小时约 24600 条样本） |
| 一条跑满的运行 | 中位数 150 秒 | 中位数 34 秒 |
| 计算量 | 26.1 个核时 | 5.4 个核时 |
| 有分裂的样本 | 22.1 % | 23.4 % |
| 　其中 0.65 MHz 及以下 / 0.7–0.95 / 1.0–1.5 / 1.55–2.45 / 2.5 MHz 及以上 | 1.7 / 30.9 / 52.0 / 22.0 / 2.3 % | 1.2 / 32.1 / 52.7 / 25.1 / 2.8 % |
| 4 个之间合并 / 和 4 个之外的团合并 | 2.9 % / 18.2 % | 2.9 % / 18.3 % |
| 找不到去向的团 | 0.56 % 的样本里有 | 0.61 % |
| 8 个格子不够用 | 23 条样本 | 25 条 |
| 挪动的快慢（中位数，0.1–0.2 / 0.55–0.65 / 1.0–1.1 / 1.9–2.0 / 2.65–2.75 MHz） | 21 / 191 / 89 / 30 / 18 微米/秒 | 21 / 199 / 88 / 31 / 19 微米/秒 |

两批之间看得出的差别只有一处：1.55–2.45 MHz 这一段有分裂的样本多了 3.2 个百分点（重抽范围 +1.5 到 +4.7），整批合计多 1.3 个百分点（+0.6 到 +2.2）。其余各项的差都落在重抽范围之内。第一步旋钮（两批起始状态相同）里同一个团挪的距离，1303 对里排序相关 0.994，这一批 ÷ 第一批的中位数 1.00（10 %–90 %：0.97–1.04）。每条运行跑完的步数，479 条相同，18 条这一批少，15 条这一批多。

小步放大以后，每个小步本身贵了约两成（中位数 4.3 → 5.1 毫秒，主要是接触步），而画相机画面和跟踪的用时不随小步数变，所以整批用时是第一批的 21 %，不是 1/8；现在占用时最多的是画面和跟踪（29 %，`fig_time`）。

图：`fig_compare`（两批对比）、`fig_run`、`fig_samples`、`fig_lineage`、`fig_dataset`、`fig_time`；动画：`run_000012.mp4`（和第一批的 `run_000012.mp4` 是同一个起始状态和旋钮）。

服务器上的原件在 `/workspace/new_microbubble_world_model/data/20261208_step_0p51ms/`（含每条运行的 `sim/trajectory.h5`；本机这份没有取这个文件，其余相同）。

## 9. 泡泡团的大小和真实录像对比

仿真样本里的泡泡团是设备上那个跟踪程序从仿真画面里找出来的。把同一个程序、同样的参数用到真实录像的画面上（实验工程 `experiment/validation/20261208_clump_sizes_tracker/`，录像只读），两边就是同一把尺子；画面的比例也相同（4 倍物镜，每像素 1.74 微米）。真实录像都来自现用芯片、2.75 MHz、0.35 Vpp，分三组：11-30 第一次充液（从散开的泡开始，响着的 10 秒里每 0.5 秒一张）、11-30 连响三次（共 30 秒，同样每 0.5 秒一张）、12-01 十次按计划的运行开声前 0.1 秒那一张（泡泡团已经聚好、停着）。仿真一侧是第 8 节那批的 9279 条样本。图 `figures/20261208_clump_sizes/fig_sizes`，数字在同一文件夹的 `SIZES.json`。

| | 画面 | 最大 4 个，每个的面积（平方微米；中位数，10 %–90 %） | 折成圆的直径（微米） | 中位数是仿真的几倍 | 不超过仿真最大那 1 %（1533 平方微米）的占 | 4 个之外的团的面积（平方微米） |
|---|---|---|---|---|---|---|
| 仿真样本（交给模型的团） | 9279 条样本 | 621（276–1030） | 28（19–36） | 1 | — | 194（85–403） |
| 11-30 第一次充液，响着 | 19 张 | 1236（915–1654） | 40（34–46） | 2.0 | 83 % | 100（45–467） |
| 11-30 连响三次，响着 | 57 张 | 2945（1826–5009） | 61（48–80） | 4.7 | 1.8 % | 94（45–945） |
| 12-01 聚好的团，开声前 | 10 张 | 5386（2023–13091） | 83（51–129） | 8.7 | 10 % | 112（45–363） |

- **交给模型的大团，仿真里的比真实的小。** 和刚开始聚的头 10 秒比，小一半；和聚了 10–30 秒的、以及已经聚好停着的比，面积小到 1/5–1/9（直径小到 1/2–1/3），两边的范围几乎不重叠。原因是那一批的起始状态里一个大团最多 255 个泡：这样的团在画面里约 1000 平方微米，样本里合并以后最大的 1 % 也只到 1533 平方微米。
- **4 个之外的小团，大小相当。** 真实画面里多出来的是比 85 平方微米还小的碎屑（单个泡、几个泡），碎屑按已定的做法不放进仿真；连响三次那段另有一成的"小团"比仿真里的大（到 945 平方微米）。
- **真实的大团相当于多少个泡（估计）。** 仿真起始状态里 9661 个团（3–255 个泡）的泡数和画面里的面积符合"面积 = 29.4 × 泡数^0.655"。把这条线往大处延伸，三组真实录像的"最大 4 个"相当于 301（190–470）、1134（547–2551）、2850（639–11058）个泡。这是延伸出去的估计：它假定真实的团和仿真的团一样越大越厚，真实的团有多厚没有量过；量过的只有面积。
- **大小在仿真样本里是管用的数。** 按面积分成 300 以下、300–600、600–900、900 以上四档：1.0–1.5 MHz 时一个团分裂的比例是 0.2 %、10.6 %、31.1 %、29.1 %；没有分裂合并时挪动的中位速度是 91、42、29、23 微米/秒。所以真实画面里那些更大的团，落在样本没有覆盖的范围里。

真实录像只有一块芯片、一组旋钮下的两天；12-01 的十张画面拍的是同一个位置上连着跑的同一批团，不是十批互不相干的团。

这一节量的是当时那一批（大团最多 255 个泡）。大团改成 64–2000 个泡以后，同一种对比见第 12 节。

## 10. 大团加大以后要算多久（计时测试，2026-12-08，服务器）

第 9 节说明交给模型的大团比真实的小，原因是一个大团最多 255 个泡。加大之前先量用时：把"每个大团多少个泡"定在 255、500、1000、2000、4000 五档，每档三种起始状态各跑一条，共 15 条，在服务器上 15 条同时跑（和成批造样本时一样，每条一个线程）。三种起始状态是 200 个种子按粒子数排在第 10、50、90 百分位的那三个：团少（2 个大团 + 3 个小团）、中等（4 + 4）、团多（4 + 45）；同一个种子在各档里团的个数相同，每个团的泡数按规则跟着变多。其余全部照造样本的规则（小团面积是大团的 10–65 %、8 个泡一个粒子、同样的旋钮、小步 0.51 毫秒）。每条运行的仿真最多算 1200 秒，到时停下，没跑完的用已经算完的小步推出整条的用时。程序和原始结果在 `data/20261208_large_clump_timing/`（`RESULTS.json`、`timing.log`），图 `figures/20261208_large_clump_timing/fig_large_clumps`，汇总和估算在同一文件夹的 `SUMMARY.json`。

一条完整运行（20 步旋钮）的用时，括号里是粒子数；带 * 的是推出来的：

| 每个大团的泡数 | 团少 | 中等 | 团多 | 起始时最大那个团在画面里的面积（平方微米） |
|---|---|---|---|---|
| 255（当时的上限） | 25 秒（71） | 55 秒（161） | 2.9 分（359） | 1033–1112 |
| 500 | 47 秒（136） | 2.9 分（314） | 8.8 分（703） | 1484–1645 |
| 1000 | 2.2 分（275） | 10 分（632） | 71 分*（1402） | 2199–2466 |
| 2000 | 9.2 分（549） | 41 分*（1264） | 3.0 小时*（2808） | 3405–3872 |
| 4000 | 43 分*（1102） | 3.3 小时*（2526） | 15 小时*（5618） | 6183–6262（团多那条只算出 4 张画面，没有量到） |

- **程序在每一档都能跑。** 15 条都没有出错，停下的原因全部是到了 1200 秒；耦合求解的检查值最小 0.042（警戒线 0.001）；内存最多 4.7 GB。造起始状态要 0.4–114 秒，画面和跟踪每条约 12 秒，都不随大小明显变贵。
- **用时跟着粒子数的平方走。** 15 条运行符合"一个小步的毫秒数 = 0.00051 × 粒子数^1.97"（偏得最多的一条差 1.6 倍）：粒子数翻一倍，用时约 4 倍。粒子多了以后时间花在耦合求解和它的检查上（5618 个粒子时一个小步 13.4 秒，其中 9.2 秒），其次是接触步（2.6 秒）；声场和查表可以不计（8 毫秒、60 毫秒）。
- **和真实录像比**（第 9 节，"最大 4 个"面积的中位数：第一次充液 1236、连响三次 2945、聚好的团 5386 平方微米）：500 个泡盖住第一次充液；1000 个泡还不到连响三次的中位数；2000 个泡超过连响三次的中位数；4000 个泡超过聚好的团的中位数（那一组最大的一成在 13000 以上，仍然够不着）。

**一批 512 条要多久（估算，没有跑）。** 用上面那条用时规律，按造样本的规则抽出 512 个种子各有多少粒子，每条运行 = 小步用时 × 4000 + 画面和跟踪 12 秒，服务器上平均 14.5 条同时算。两种抽法：当时的抽法是大团的泡数在 64 到上限之间均匀取；另一种是按对数均匀取（64–128、128–256……每翻一倍的那一段抽到的机会一样多，和小团个数的抽法一样），大的团少一些。

| 上限 | 均匀取：一批用时 | 每小时样本 | 按对数均匀取：一批用时 | 每小时样本 | 最长的一条运行 | 有超过 1000 个泡的团的运行占 |
|---|---|---|---|---|---|---|
| 255 | 0.43 小时 | 约 21600 | — | — | — | — |
| 500 | 1.1 小时 | 约 8400 | 0.70 小时 | 约 13200 | 0.2 小时 | 0 |
| 1000 | 3.6 小时 | 约 2570 | 1.7 小时 | 约 5500 | 0.7 小时 | 0 |
| 2000 | 13.1 小时 | 约 710 | 4.6 小时 | 约 2030 | 2.2 小时 | 46 % |
| 4000 | 49.7 小时 | 约 190 | 13.4 小时 | 约 690 | 7.5 小时 | 62 % |

后两列是按对数均匀取时的数。对这个估算的检查：上限 255 那一行就是第 8 节那批样本，估出来 0.43 小时，实际跑了 22.6 分钟（0.38 小时）；只算仿真的部分，估 3.7 个核时，实测 3.26 个核时。估算比实际高一成多。上限 1000 以上的行靠的是 15 条计时运行，其中 7 条没有跑完整条。"按对数均匀取"这一栏是把按均匀抽出的数换算过去算的。第 11 节用这种抽法、上限 2000 实际跑了 128 条（8 个泡一组）：15.1 个核时，折成 512 条是 4.2 小时的算力（这里估的是 4.6 小时）。

怎么跑（服务器；本机把路径和 `site_*.json` 换掉）：

```bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
/workspace/envs/microbubble/bin/python data/20261208_large_clump_timing/large_clump_timing.py configs/site_server.json SCRATCH_DIR data/20261208_large_clump_timing 15 [BUDGET_S]
/workspace/envs/microbubble/bin/python data/20261208_large_clump_timing/large_clump_figure.py configs/site_server.json data/20261208_large_clump_timing \
    data/20261208_step_0p51ms figures/20261208_clump_sizes/SIZES.json figures/20261208_large_clump_timing
```

15 条运行的仿真器原始输出在服务器的 `/workspace/scratch/large_clump_timing_20261208/`（16 MB，本机没有取）。

## 11. 一组放几个泡：8、16、32 的对比（2026-12-08，服务器）

第 10 节说明：大团加到 2000 个泡、仍然 8 个泡一组，一批 512 条要 4 小时以上。用时跟着粒子数的平方走，一组放的泡多一倍，粒子就少一半，所以这一节量两件事：省多少时间，整批的规律变了多少。

做法：同样的 128 个种子（0–127）跑三批，只有"一组几个泡"不同（8、16、32；分组时的两个长度按立方根跟着变，见第 3 节）。三批都是大团 64–2000 个泡、按对数均匀取，其余全部照造样本的规则，服务器上 15 条同时跑。同一个种子在三批里是同样的团、同样的泡、同样的位置（核对过：128 个种子的每团泡数、泡的半径都相同，团心位置相差 0.000 微米）和同一串旋钮。每批的改动文件是 `data/20261208_group_size/group_08.json`、`group_16.json`、`group_32.json`，启动脚本是同一文件夹的 `run_comparison.sh`。图 `figures/20261208_group_size/fig_group_size`（数在 `GROUP_SIZE.json`）和 `fig_compare`（数在 `COMPARE.json`）；图里的带状范围和竖线、下面方括号里的范围 = 把 128 个种子有放回地重抽 300 次的 2.5 %–97.5 % 范围。

**用时**

| | 8 个一组 | 16 个一组 | 32 个一组 |
|---|---|---|---|
| 128 条运行，服务器用时 | 81.5 分钟 | 19.3 分钟 | 12.6 分钟 |
| 计算量 | 15.1 个核时 | 4.1 个核时 | 2.9 个核时 |
| 每小时样本 | 约 1740 | 约 7710 | 约 11790 |
| 折成 512 条（用时乘 4；按核时算） | 5.4 小时；4.2 小时 | 1.3 小时；1.1 小时 | 0.84 小时；0.80 小时 |
| 一条跑满的运行（中位数；最长） | 218 秒；61 分钟 | 78 秒；12.8 分钟 | 69 秒；6.3 分钟 |
| 一条运行的粒子数（第 10、50、90 百分位） | 63、345、833 | 33、172、413 | 18、88、211 |
| 一个大团分成几个粒子（同上） | 10、46、165 | 5、23、82 | 3、12、41 |
| 粒子的直径（中位数） | 7.3 微米 | 9.2 微米 | 11.5 微米 |

16 个一组比 8 个一组快 4.2 倍；32 个一组只比 16 个一组再快 1.5 倍。粒子少到这个程度以后，时间不再花在粒子两两之间：16 个一组时，接触步 26 %、耦合求解 21 %、查表 19 %、两两之间的力 13 %、小步之外（造起始状态、画面、跟踪）16 %；32 个一组时，查表占 49 %，小步之外占 23 %。查表是每个泡查一次，和分成几组没有关系。32 个一组那批的查表用了 1.40 个核时，另两批是 0.78 和 0.71 个核时，原因没有查。

**整批的规律**（样本数 2363、2481、2482 条；三批都没有程序出错的运行；提前结束的 17、10、8 条，原因全部是有粒子走到了有壁段的尽头）

| | 8 个一组 | 16 个一组 | 32 个一组 | 16 − 8 | 32 − 8 |
|---|---|---|---|---|---|
| 有分裂的样本 | 23.9 % | 17.2 % | 11.4 % | −6.7 [−8.5, −4.8] | −12.5 [−14.6, −10.2] |
| 　0.65 MHz 及以下 | 14.1 % | 13.7 % | 11.3 % | −0.4 [−3.5, +2.5] | −2.9 [−5.7, +0.1] |
| 　0.7–0.95 MHz | 48.0 % | 47.5 % | 41.3 % | −0.5 [−8.0, +6.6] | −6.7 [−13.9, +0.8] |
| 　1.0–1.5 MHz | 47.9 % | 36.4 % | 21.2 % | −11.5 [−17.7, −5.9] | −26.7 [−33.6, −20.8] |
| 　1.55–2.45 MHz | 17.3 % | 5.5 % | 0.8 % | −11.8 [−14.8, −9.3] | −16.5 [−19.3, −13.9] |
| 　2.5 MHz 及以上 | 1.5 % | 1.1 % | 1.1 % | 在范围内 | 在范围内 |
| 4 个之间合并 | 2.67 % | 2.62 % | 2.34 % | 在范围内 | 在范围内 |
| 和 4 个之外的团合并 | 21.4 % | 18.4 % | 14.2 % | −3.0 [−5.2, −1.2] | −7.2 [−9.1, −5.3] |
| 找不到去向的团 | 0.51 % | 0.24 % | 0.16 % | | |
| 8 个格子不够用 | 10 条 | 13 条 | 1 条 | | |
| 挪动的快慢（中位数，微米/秒）：0.1–0.2 / 0.55–0.65 / 1.0–1.1 / 1.9–2.0 / 2.65–2.75 MHz | 21 / 76 / 42 / 16 / 12 | 是 8 个一组的 0.90 / 0.97 / 1.09 / 1.08 / 0.89 倍 | 0.99 / 1.14 / 0.88 / 0.99 / 0.88 倍 | | |
| 挪动的快慢按团的面积分：300 以下 / 600–1000 / 2500 平方微米以上 | 97 / 26 / 8.7 | 100 / 25 / 9.0 | 90 / 23 / 8.7 | | |

- **保住的**：泡泡团往哪挪、挪多快（各音调、各种大小的团，中位数相差一成左右），4 个之间的合并，0.95 MHz 及以下的分裂。
- **变少的**：1 MHz 以上的分裂。16 个一组时 1.0–1.5 MHz 一段从 48 % 降到 36 %，1.55–2.45 MHz 一段从 17 % 降到 5.5 %；32 个一组时是 21 % 和 0.8 %。和 4 个之外的团合并也少一些（21.4 → 18.4 → 14.2 %）。1.55–2.45 MHz 一段分裂的减少在各种大小的团上都有（按团算、按面积分六档，分裂的比例 8 个一组 1.5–9.0 %，16 个一组 0.5–3.2 %，32 个一组 0–0.6 %），不是只出在分得太少块的小团上。
- **参照**：第 8 节那次只改小步长的对照里（512 个种子），同样这些比例最多差 3.2 个百分点。这里 16 个一组差到 11–12 个百分点，是分组大小带来的差别，不是重跑一遍就有的起伏。
- **同一个团、同样的旋钮**，第一步挪的距离：16 个一组和 8 个一组比，336 对里排序相关 0.877，比值的中位数 0.99（10 %–90 %：0.53–1.91）；32 个一组 360 对，0.852，0.99（0.48–1.90）。合起来看一样多，单看一个团会差到两倍（只改小步长那次是 0.994 和 0.97–1.04）。
- **画面里的样子**：同一个起始的团，在画面里的面积是 8 个一组时的 0.95 倍（16 个一组，10 %–90 %：0.82–1.04；500 个泡以上的团 0.99 倍）和 0.87 倍（32 个一组，0.72–0.98；500 个泡以上 0.95 倍）；粒子大了，团的边缘更粗（`fig_group_size` a–c，同一个 1502 个泡的团：2763、2799、2654 平方微米）。

**大团加到 2000 个泡以后，和真实录像比到哪了**（16 个一组那批，量法同第 9 节；图和数在 `figures/20261208_group_size/sizes_group_16/`）

| | 最大 4 个，每个的面积（平方微米；中位数，10 %–90 %） | 中位数是仿真的几倍（原来，上限 255 时） | 不超过仿真最大那 1 %（4256 平方微米）的占（原来） |
|---|---|---|---|
| 仿真样本（交给模型的团） | 1157（385–2608） | 1 | — |
| 11-30 第一次充液，响着 | 1236（915–1654） | 1.07（2.0） | 100 %（83 %） |
| 11-30 连响三次，响着 | 2945（1826–5009） | 2.5（4.7） | 79 %（1.8 %） |
| 12-01 聚好的团，开声前 | 5386（2023–13091） | 4.7（8.7） | 25 %（10 %） |

4 个之外的团在这批里是 364（133–879）平方微米。这批起始状态里 2721 个团（3–1917 个泡）的泡数和面积符合"面积 = 28.2 × 泡数^0.645"。

三批的同一条运行（种子 71：四个大团 1561、352、232、414 个泡，两个小团）的动画在 `figures/20261208_group_size/movie_group_08/`、`movie_group_16/`、`movie_group_32/` 的 `run_000071.mp4`。

这次对比之后，`configs/generator.json` 的默认值改成了 16 个泡一组、大团 64–2000 个泡按对数均匀取，和这里 16 个一组那批是同一套设置。服务器上的原件在 `/workspace/new_microbubble_world_model/data/20261208_group_size/`（含每条运行的 `sim/trajectory.h5`；本机这份没有取这个文件，其余相同）。

## 12. 正式的一批：16 个泡一组、大团 64–2000 个泡（2026-12-08，服务器）

`data/20261208_group_16_clumps_2000/`（种子 0–511，全部用 `configs/generator.json` 现在的默认值，服务器上 15 条同时跑，启动脚本是同一文件夹的 `run_batch.sh`），图和动画在 `figures/20261208_group_16_clumps_2000/`，数字在 `DATASET.json` 和图文件夹里的 `TIME.json`、`SIZES.json`。

| | |
|---|---|
| 运行 | 512 条；471 条跑满 20 步，41 条提前结束（全部是有粒子走到了有壁段的尽头）；没有程序出错的运行 |
| 样本 | 9839 条（跑满时是 10240 条的 96 %） |
| 用时 | 服务器 81.1 分钟（18.5 个核时）：每小时约 7280 条样本。一条跑满的运行中位数 76 秒（5 %–95 %：23–435 秒）；最长的一条 64.5 分钟（种子 132：一个 1691 个泡的大团 + 61 个小团，共 22102 个泡、1382 个粒子） |
| 起始状态 | 大团的泡数中位数 354（10 %–90 %：90–1387，最大 1988）；41 % 的运行里有超过 1000 个泡的团；一条运行的粒子数 36、154、426（第 10、50、90 百分位） |
| 计算时间的去向（`fig_time`） | 接触步 29.4 %、查表 16.9 %、粒子两两之间的力 12.8 %、耦合求解 11.9 %、画面和跟踪 10.7 %、耦合的检查 9.0 %、声场 2.8 %、其余 6.6 %。粒子 300 个以上的运行占条数的 21 %、占时间的 60 % |
| 每个音调的样本数 | 156–207 条 |
| 竖通道里最大的声压 | 中位数 17.8 kPa（5 %–95 %：9.1–26.6 kPa）；1.2 % 的步被 30 kPa 上限调小 |
| 有分裂的样本 | 16.8 %（0.65 MHz 及以下 11.8 %，0.7–0.95 MHz 42.8 %，1.0–1.5 MHz 37.9 %，1.55–2.45 MHz 5.3 %，2.5 MHz 及以上 0.6 %；1.0 MHz 最多：51 %） |
| 4 个之间合并 / 和 4 个之外的团合并 | 2.4 % / 17.2 % |
| 找不到去向的团 | 0.35 % 的样本里有 |
| 8 个格子不够用 | 30 条样本（0.30 %） |
| 泡泡团挪动的快慢（没有分裂合并的样本，中位数） | 0.1–0.2 MHz：22 微米/秒；0.55–0.65 MHz：80；1.0–1.1 MHz：34；1.9–2.0 MHz：17；2.65–2.75 MHz：11 微米/秒 |

提前结束的 41 条运行，画面中心都在 +0.28 毫米以上（33 条）或 −1.4 毫米以下（8 条）：这些画面里包含了有壁段的尽头。

**重跑是否得到同样的结果。** 这一批的种子 0–127 和第 11 节里 16 个一组那批是同一台机器、同一套设置各跑了一遍。逐条比过：起始状态、旋钮、每张画面的粒子位置、样本，128 条全部逐位相同。所以在服务器上，同一个种子重跑得到完全一样的运行。

**大小和真实录像比**（量法同第 9 节，图 `fig_sizes`）

| | 最大 4 个，每个的面积（平方微米；中位数，10 %–90 %） | 折成圆的直径（微米） | 中位数是仿真的几倍（第 9 节那批） | 不超过仿真最大那 1 %（4190 平方微米）的占（第 9 节那批） | 4 个之外的团的面积（平方微米） |
|---|---|---|---|---|---|
| 仿真样本（交给模型的团） | 1115（397–2648） | 38（22–58） | 1 | — | 354（130–888） |
| 11-30 第一次充液，响着 | 1236（915–1654） | 40（34–46） | 1.1（2.0） | 100 %（83 %） | 100（45–467） |
| 11-30 连响三次，响着 | 2945（1826–5009） | 61（48–80） | 2.6（4.7） | 79 %（1.8 %） | 94（45–945） |
| 12-01 聚好的团，开声前 | 5386（2023–13091） | 83（51–129） | 4.8（8.7） | 25 %（10 %） | 112（45–363） |

- 刚开始聚的头 10 秒现在整段盖住了；聚了 10–30 秒的那一段盖住约八成；已经聚好停着的团盖住四分之一，它们的中位数仍是仿真的 4.8 倍。
- 4 个之外的小团，仿真里的中位数（354 平方微米）是真实画面的三倍多：小团的面积按大团平均面积的 10–65 % 取，大团加大以后它们跟着变大了。真实画面里的小团没有跟着大团变大（三组都在 100 平方微米上下）。
- 这批起始状态里 9803 个团（2–1988 个泡）的泡数和面积符合"面积 = 28.3 × 泡数^0.644"。按这条线，三组真实录像的"最大 4 个"相当于 354（222–557）、1365（650–3117）、3489（762–13865）个泡；前两组的中位数现在落在抽样范围（64–2000）之内，不再靠延伸。
- 按面积分成 300 以下、300–600、600–900、900 平方微米以上四档：1.0–1.5 MHz 时一个团分裂的比例是 0.0 %、3.0 %、18.8 %、14.2 %；没有分裂合并时挪动的中位速度是 98、39、26、14 微米/秒。

这一批和第 8 节那批（8 个泡一组、大团最多 255 个泡）相比，团变大了，分组也变粗了，两样同时变，所以两批的数不能直接比出哪一样的影响；只看分组的影响见第 11 节。

图：`fig_run`（一条运行的全貌，种子 106）、`fig_samples`（三条样本：挪动、分裂、合并）、`fig_lineage`（一帧之内的合并）、`fig_dataset`（整批统计）、`fig_time`（计算时间的去向）、`fig_sizes`（大小和真实录像对比）；动画：`run_000012.mp4`（两个 1100 个泡上下的大团，有分裂有合并）、`run_000487.mp4`（三个 500–600 个泡的团）、`run_000132.mp4`（最长的那条：一个大团 + 61 个小团）。画图时挑了哪条运行、哪一步记在 `FIGURES.json`。

服务器上的原件在 `/workspace/new_microbubble_world_model/data/20261208_group_16_clumps_2000/`（含每条运行的 `sim/trajectory.h5`；本机这份没有取这个文件，其余相同）。

## 13. 响应模型（2026-12-08 至 12-09，笔记本）

程序在 `worldmodel/model/`，全部设置在 `configs/model.json`（每一块有 `use` 说明）。样本用第 12 节那一批。

| | 模型 | 图 |
|---|---|---|
| 第一版 | `models/20261208_first_model/` | `figures/20261208_first_model/` |
| 现在的默认设置（练习题做 8 万次 + 挪动项） | `models/20261208_variants/practice80k_move_term_seed0/` | `figures/20261208_practice_model/` |
| 七种训练办法各训 3 次的对比 | `models/20261208_variants/` | `figures/20261208_variants/` |
| 各种变形抓住了多少（默认设置的 3 次训练；第一版的 3 次训练作对照） | `models/20261208_variants/practice80k_move_term_seed0`–`2`、`first_seed0`–`2` | `figures/20261209_deformation/`、`figures/20261209_deformation_first_version/` |
| 扁的团往哪边转是不是由声场决定（只用样本和声场公式） | 不用模型 | `figures/20261209_turning/` |
| 各种表现放在一起看：总览图、真实画面的例子图、两段动画 | 默认设置的 3 次训练（例子和动画用种子 0 那次）；第一版的 3 次训练作对照 | `figures/20261209_performance/` |
| "主要的团 + 近邻"的模型（第 15 节） | `models/20261209_main_clump/main_clump_seed0`–`2` | `figures/20261209_main_clump/` |
| 再加上"近邻的泡会不会混进来"的出口（第 16 节） | `models/20261209_mix_in/mix_in_seed0`–`2` | `figures/20261209_mix_in/` |

**结论。**

1. 训练和检验的程序都跑通了。
2. 第一版学到了"哪些音调容易把团打散"，没有学到"团往哪边挪"（方向对了几成：0.02；1 = 全对，0 = 瞎猜），合起来看不比"猜它不动"好。原因查过：团往哪边挪，由它所在位置的声压斜率决定；模型直接吃旋钮，没有从 7338 条训练样本里把这个斜率学出来。
3. 输入不变，训练时加一道"练习题"（这个位置的声音朝哪边变大）并把它做足（8 万次），再在误差里加一项只管挪动的"挪动项"：三次训练方向都是 0.65–0.66（只按斜率定方向的简单规则是 0.70），一步以后位置差的中位数 1.9 微米（猜它不动 2.8），连着两步 4.1 微米（不动 5.9）。练习题只做 2 万次时是 0.45–0.49；只加练习题、不加挪动项不稳（三次训练 0.40 / 0.24 / 0.06）；只换误差里的项、不加练习题没有用（0.01–0.04）。
4. 各种变形分开量（默认设置的 3 次训练）：
   - 随音调的规律抓住了：哪些音调下团会裂、会并、会压紧、会散开、腰会变细，模型说的曲线和相机看到的曲线同起同落。
   - 裂开、合并是按"几成把握"抓住的。按把握排序，裂开 0.87（1 = 全对，0.5 = 瞎猜；第一版 0.81–0.83，只查音调表 0.85），合并 0.86–0.87（只有 27 条）。模型说的把握和真实发生的比例大体对得上。用"把握过半才算说中"来量，裂开只有 23–33 %：裂开在最容易裂的音调下也只有四到六成的样本会发生，老实的把握很少过半，所以这把尺子把模型量低了。
   - 具体到一个团：大小、长、腰的变化抓住一半（和相机的排序相关 0.46–0.50，误差比"猜它不动"少 9–14 %）；宽、扁的程度抓得弱（0.24–0.29，少 1–3 %）；长轴往哪边转没有抓住（0.01–0.05）。
5. 长轴转向查过：转多少由团所在位置的声压决定（不到 1 kPa 时每步转 0.5°，16 kPa 以上转 16°），往哪边转基本不由声场决定（按声场的拉力猜，猜对 51–56 %，瞎猜是 50 %；同样的猜法用在挪动上是 94–95 %）。转得多的团同一步里面积也变得多，大的"转向"多半是团变了形、长轴换了方向。所以没有给转向出练习题；模型几乎不说转，是方向定不下来时误差最小的答法。
6. 还没解决的：模型说的挪动偏小（中位数 1.1–1.2 微米，真实 2.0），腰、宽、扁的程度的变化也说得偏小；个数答对的样本仍比"猜它不动"少 1–2 个百分点。

### 模型（`net.py`）

| | |
|---|---|
| 进 | 此刻最大的 4 个泡泡团（不足 4 个时空着）+ 这一步的旋钮 + 上一步的旋钮 |
| 出 | 8 个格子；每个格子 = "这一格有没有泡泡团"（0 到 1 的把握）+ 这个团一步以后的数。把握过半的格子算作模型的答案 |
| 泡泡团的数 | 样本里的 8 个数换成 9 个再用（`clumps.py`）：位置 2 个不变；面积、长、宽取对数（比"差了几倍"）；方向换成两个数（扁的程度 × cos 2θ、扁的程度 × sin 2θ，扁的程度 = (长 − 宽) / (长 + 宽)），这样 179° 和 1° 是挨着的，圆的团方向自动不起作用；腰、实心度不变。另有上一步挪了多少（2 个数）|
| 旋钮 | 音调查表变成 32 个数（54 个音调各一行，另有一行表示"没有上一步"）；再加音调、时长、16 片各自的强弱、强弱 × cos(先后)、强弱 × sin(先后)。这一步和上一步各一份 |
| "听声音"（配置里有练习题时才有） | 一小块网络（4 层、每层 256 个数）：看这一步的旋钮（不含时长）和一个团的位置，写出 64 个数（"声音笔记"），和这个团别的数一起写进它的笔记。训练时另接一个小出口回答练习题（见下面"训练"）；模型用的时候没有这个出口，也不用声场公式 |
| 第 1 段：图网络 | 每个团是一个点，两两有连线。每个点按"自己的数 + 旋钮（+ 声音笔记）"写一条笔记（128 个数），再互相传 2 轮消息（消息里带两个团的相对位置和间隙） |
| 第 2 段：读出 | 8 个格子各自把所有笔记看 2 遍（注意力，每遍 4 路），格子之间也互相看，免得两个格子写同一个团 |
| 第 3 段：作答 | 每个格子先指出"我写的是由哪个团变来的"（对 4 个团各指几成），答案 = 被指的团现在的数 + 网络写的改动量。训练开始时第 k 个格子指着第 k 个团（后 4 个格子再轮一遍），所以没训练时的答案就是"每个团都不动" |
| 大小 | 第一版 83.8 万个可调的数；带"听声音"108.1 万 |

泡泡团的数直接进、直接出，中间没有压成隐藏数的那一层；笔记只在这一步里用。

### 一对泡泡团差多少（`clumps.py`，训练、检验、以后给候选打分共用）

七项相加，每项的权重都取 1：

| 项 | 怎么算 |
|---|---|
| 位置 | 两个中心相距 ÷ 真实那个团的等效直径（差了几个团身） |
| 面积、长、宽 | 各自对数之差的绝对值（差了几倍） |
| 方向 | 那两个方向数相差多少 |
| 腰、实心度 | 各差多少 |

**配对**：8 个格子和真实的泡泡团一一配对，让配上的各对"差多少"加起来最小（匈牙利算法），配对时有把握的格子优先。**一步的误差** = 配上的各对"差多少"的平均 + 每个格子"有没有泡泡团"答得对不对（配上的格子该答有，其余该答没有）。

### 训练（`train.py`）

- **按运行划分**：种子除以 8 余 6 的运行用来挑模型（验证），余 7 的留到最后检验（测试），其余训练。有样本的运行 509 条：381 / 64 / 64 条，样本 7338 / 1243 / 1258 条。
- **连着算两步**：同一条运行里紧挨着的两条样本，如果后一条交给模型的团正好是前一条结束时最大的几个，就把模型第一步的答案当作第二步的起点再答一步，和真实的第二步结果比；两步的误差相加。能这样连上的占紧挨着的样本对的 70.6 %（训练 4886 条）。连不上的是有别的团挤进了最大的 4 个。
- **训练的数**：AdamW，每次改 0.0005（头 5 遍从小升上来，之后按余弦降到 0），收缩量 0.0001，每批 128 条，改动幅度封顶 1，过 60 遍，留下验证误差最小的那一遍。
- **训练用的误差里可以换的几项**（配置的 `loss` 一块；配对和"一对团差多少"的算式不变）：
  - `presence: "focal"`："有没有泡泡团"从普通交叉熵改成 focal loss（答对了而且有把握的格子少算，答错的多算）。
  - `move_term`：加一项只管挪动的，"位置差 ÷（这个团真实挪了多远 + 1 微米）"，也就是挪动答错了几成。"位置"那一项除的是团的大小，大团挪一两微米几乎不算数；这一项里每个团的挪动一样重要。
  - `spread`：每个格子多答一个数"位置我有多大把握"（一个范围 s，以团身为单位），"位置"这一项从 d 改成 d / s + 2 ln s。
  - 不管训练用的是哪几项，每一遍都另外按第一版的算法在验证运行上算一次误差，用它挑留下哪一遍；所以各种办法是用同一把尺子挑出来的。
- **练习题**（配置的 `practice` 一块，写成 `null` 就是不用）：
  - 题目：看到一步旋钮和一个位置，回答这个位置的声压平方 |p|² 朝哪边变大（方向，2 个数）、变大得多快（大小，取对数，1 个数）。
  - 标准答案由造样本时同一个声场公式算（`datagen/practice.py`），不用跑仿真。出了两种题：每条样本里交给模型的每个团所在的位置；另外 120 万道（每道一组按造样本的抽法新抽的旋钮 + 一个训练运行里泡泡团真实出现过的位置；笔记本 171 秒出完）。
  - 正式训练前先只做另外出的题 8 万次（每次 1024 道，只改"听声音"那一小块；下面的对比里也有只做 2 万次的）；正式训练时总误差里再加上"这一批样本自己的团的练习题误差 + 另外抽的 1024 道题的误差"。
  - 练习题的误差 = 方向（和标准答案那两个数差多少的平方）+ 大小（差多少）。
- **现在的默认设置** = 练习题（先做 8 万次）+ `move_term`，其余两项不开。

网络大小、七项的权重、划分办法、训练的数、练习题的几个数（120 万道、分量 1、"听声音"4 层 × 256、声音笔记 64 个数）、挪动项里的 1 微米、focal loss 的两个数（2 和 0.5）、把握范围的修正数 0.5，都是按这类模型的通常做法取的，没有经过用户确认。试跑时得到的两条经验已写进默认设置：不让格子一开始各指一个团时，验证误差在第 35 遍前后突然变大；验证误差在 30–40 遍以后不再下降，所以过 60 遍。

第一版在笔记本 CPU（12 线程）上训练用了 297 秒。线程多少对速度影响很小（默认设置下实测 2 / 4 / 6 / 12 线程每次改网络 121 / 94 / 87 / 90 毫秒），所以对比用的 21 次训练每次只用 2 线程、3–6 次一起跑：不带练习题的每次 12–15 分钟，练习题做 2 万次的 16–28 分钟，做 8 万次的 32 分钟（其中只做练习题那一段 15 分钟上下）。

### 写出来的文件

```
MODEL_DIR/
  model.pt          留下的那一遍的网络、所用配置、音调表
  TRAINING.json     每一遍的误差、用时、样本数；带练习题时还有"只做练习题"那一段的误差
  CHECK.json        测试运行上的各项总数（都带区间）
  PREDICTIONS.npz   每条测试样本的答案、配对，画图用；带"混进来"出口的模型另有：每个近邻的把握（mix_sure）和标准答案（mixed_true）、
                    知道真相时的答案（told_*）、每一种"哪几个近邻混进来了"各自的答案（if_flags 8 种 × 3 个近邻，if_sure、if_numbers）
  SPEED.json        算一次要多久（speed.py 写的；每种线程数、一次算几条样本各一行）
  NEIGHBOURS.npz    把另外三个团换掉以后，模型给这个团的答案变了多少、换之前和换之后答的位置（neighbours.py 写的；第 14 节用）
  WIRING.json       连线上传的话换成平均以后，各项总数差多少（wiring.py 写的；第 14 节用）
  NEIGHBOUR_USE.npz "主要的团 + 近邻"的模型：近邻换掉、最近的近邻挪到几个距离以后，模型给主要的团的答案（neighbour_use.py 写的；第 15 节用）；
                    带"混进来"出口的模型另有这几种情况下的把握（*_mix）和"假设最近的近邻混进来了"时的答案（*_if）、最近的近邻的面积和间隙（*_near），
                    以及连线上传的话换成平均时的把握和答案（blank_*）（第 16 节用）
PRACTICE_DIR/
  practice.npz      练习题：sample_slope（每条样本每个团所在位置的标准答案），另外出的题（tone、strength、timing_rad、place_um、slope）
  PRACTICE.json     出了多少道、用时、所用设置
```

`CHECK.json` 里除了下面表里的数，还有：方向对了几成按音调分三段（0.1–0.3、0.35–0.95、1.0–2.75 MHz）；带练习题的模型有 `sound`（练习题答得怎样）；带把握范围的模型有 `spread`。

### 第一个模型在测试运行上的检验（`check.py`；64 条运行，1258 条样本）

对照是"猜它不动"：把之前的那几个团原样当作答案，用同样的配对、同样的"差多少"。"差多少"和位置差只在两种答法都配上了的那些真实的团上比。括号里是把测试运行整条重抽 300 次得到的 95 % 范围。图：`fig_model_check`、`fig_model_examples`。

| | 模型 | 猜它不动 | 模型 − 不动 |
|---|---|---|---|
| 之后有几个团，答对的样本 | 78.4 %（76.1–80.5） | 81.0 %（78.7–83.1） | −2.6（−3.9 到 −1.5） |
| 一对团差多少（七项相加） | 0.844（0.765–0.923） | 0.781（0.718–0.852） | +0.063（0.014–0.113） |
| 其中位置这一项 | 0.418 | 0.325 | +0.093（0.044–0.138） |
| 其中腰这一项 | 0.104 | 0.125 | −0.021（−0.023 到 −0.019） |
| 位置差的中位数 | 2.80 微米（2.48–3.20） | 2.81 微米（2.46–3.15） | −0.01（−0.05 到 0.06） |
| 每条样本漏答 / 多答的团 | 0.19 / 0.14 | 0.25 / 0.02 | |
| 连着两步以后位置差的中位数（893 条能连上的样本） | 5.91 微米（5.20–6.97） | 5.84 微米（5.07–6.88） | +0.06（−0.05 到 0.19） |

**泡泡团变多了（之后比之前多）的样本。** 相机看到的占 16.9 %，模型答的占 9.3 %；真变多的那些，模型说中了 28.8 %（23.7–34.5）；没变多的，模型误报 5.4 %（4.0–6.7）。随音调的起伏模型跟上了（18 个音调档上两条曲线的相关 0.97），高度是真实的五到六成：

| 音调 | 0.1–0.65 MHz | 0.7–0.95 MHz | 1.0–1.5 MHz | 1.55–2.45 MHz | 2.5–2.75 MHz |
|---|---|---|---|---|---|
| 相机看到的 | 12.4 % | 49.1 % | 37.5 % | 4.2 % | 0.7 % |
| 模型答的 | 6.2 % | 31.9 % | 21.5 % | 1.2 % | 0 % |

**只是挪动的团（没有分裂合并的样本，3445 个团）。** 真实一步挪动的中位数是 2.04 微米，模型说的挪动中位数是 0.25 微米：模型基本上说"不动"。真实挪动超过 1 微米的 2401 个团里，模型说的方向和真实方向的夹角余弦平均 0.02（−0.01 到 0.05；1 = 全对，0 = 瞎猜）。

### 为什么没学到往哪边挪（`figures/slope.py`，图 `fig_slope`）

先看样本本身（整批 27228 个只是挪动的团）：挪动的方向和团在画面里的位置无关（相关 0.005、−0.01），和上一步的挪动无关（0.002、−0.008；每一步旋钮全部重抽），平均挪动向量是（−0.04, −0.10）微米。所以方向的全部信息都在这一步的旋钮里。

再按造样本时同一个声场公式（16 片圆片各自的声压，乘上旋钮的强弱和先后再相加），算每个团中心处（通道中面上）声压的平方 |p|² 朝哪边增大、增大得多快（下面叫"斜率"）：

| 音调 | 0.1–0.3 MHz | 0.35–0.95 MHz | 1.0–2.75 MHz |
|---|---|---|---|
| 挪动方向和斜率方向的夹角余弦，平均（挪动超过 1 微米的团） | +0.87 | −0.16 | −0.81 |

低音调的团朝声压大的地方去，1 MHz 以上朝声压小的地方去，0.45 MHz 上下是两种去向的交界。在测试运行上、和模型同一批团比：只按斜率定方向（每个音调只从训练运行定一个带正负号的数），方向的夹角余弦平均 0.70（0.65–0.74），模型是 0.02。这条简单规则说不准挪多远（只说中挪动平方和的 4.9 %，0.6–10.4），它只用来说明"知道了所在位置的斜率，方向就基本定了"，不是模型的一部分。

这个斜率是 16 路波在团所在位置叠加的结果，要由 16 个强弱、16 个先后、音调和团的位置一起算出。现在的模型直接吃旋钮，这一步要它自己从样本里学；第一版没有学出来。

**用户的决定（2026-12-08）。**

- 我建议过把"每个团所在位置的声压大小和斜率"（3 个数，由旋钮按理想 helmet 的公式算出）也交给模型；用户决定先不加（容易导致过拟合）。模型的输入保持现在这样。
- 用户同意训练时给模型加一道"练习题"（输入不变），并要求试一试改损失函数里的项（不只是改权重），参考别人有效的做法。

### 加样本、加大权重能不能让模型学会方向（`models/20261208_direction_test/`，图 `figures/20261208_direction_test/fig_direction_test`）

**加大"位置"这一项的权重：不能。** 把这一项的权重从 1 改成 10，其余不变，重新训练、同样检验：方向的夹角余弦 0.03（0.00–0.06），原来 0.02（−0.01–0.05）；"变多了"说中的反而从 28.8 % 掉到 5.2 %。下面的替身试验里损失全部压在方向上，样本和现在一样多时方向也只有 0.02。

**加样本：能，但要的量大。** 替身试验（`direction_test.py`）把"从旋钮学出声压斜率朝哪边"这一件事单拿出来：输入 = 一步旋钮 + 一个位置，要答的 = 那个位置 |p|² 斜率的方向。答案由造样本时同一个声场公式算出，所以想要多少条都有，不用跑仿真；位置取自正式那批样本里泡泡团真实出现过的位置，旋钮按造样本的抽法抽，每组旋钮配 4 个位置。网络读旋钮的办法和现在的模型一样（4 层、每层 256 个数）。在没见过的 5000 组旋钮上，方向的夹角余弦（1 = 全对，0 = 瞎猜）：

| 训练用的旋钮组数 | 全部音调 | 0.1–0.3 MHz | 0.35–0.95 MHz | 1.0–2.75 MHz | 造这么多条仿真样本要的服务器时间 |
|---|---|---|---|---|---|
| 7338（现在的训练样本数） | 0.02 | 0.08 | 0.05 | 0.00 | 1.0 小时 |
| 3 万 | 0.21 | 0.80 | 0.46 | 0.04 | 4.1 小时 |
| 10 万 | 0.49 | 0.95 | 0.82 | 0.31 | 13.7 小时 |
| 30 万 | 0.73 | 0.98 | 0.95 | 0.62 | 41.2 小时 |

（服务器时间按正式那批的速度折算：9839 条样本 81.1 分钟。每个数是一次训练的结果，各数的 95 % 范围在 ±0.05 以内，见 `DIRECTION_TEST.json`。替身样本 `standin_*.npz` 可以用 `direction_test.py make` 原样重新生成。）

7338 组时替身试验的 0.02 和真模型的 0.02 一致。样本越多学得越好，音调越低越先学会：低音调 3 万组就到 0.80，1 MHz 以上到 30 万组才 0.62。替身试验比真的任务容易（答案没有噪声，损失全部压在方向上，网络只干这一件事），所以真的模型要学到同样的程度，样本只会要得更多。

同一个试验里还试了另一种读旋钮的办法：先把 16 片两两配对（两片强弱相乘 × 先后之差的 cos、sin），再进网络。7338 组时它好一些（0.10 对 0.02），3 万组时有好有坏（0.1–0.3 MHz 0.66 对 0.80，0.35–0.95 MHz 0.60 对 0.46，1 MHz 以上 0.14 对 0.04），没有明显更省样本。

仿真样本里泡泡团受的力，本来就是按这同一个声场公式算的；所以多造仿真样本教给网络的，和替身试验里公式直接出的题，是同一个声场。


### 换误差里的项、加练习题：七种训练办法的对比（`models/20261208_variants/`，图 `figures/20261208_variants/fig_variants`）

七种办法各训练 3 次（随机数种子 0、1、2；别的全一样），都在同样的 64 条测试运行上检验。下面每格的三个数是三次训练各自的结果。

**从别人的做法里取了什么。**

| 办法 | 出处 | 针对什么 |
|---|---|---|
| "有没有团"改用 focal loss | 检测模型 DETR 一族的通常做法（[DN-DETR](https://arxiv.org/pdf/2203.01305)、[DINO](https://arxiv.org/pdf/2203.03605)）| "团变多了"是少数情况，想让它不被多数情况淹没 |
| 挪动项：位置差 ÷ 真实挪动的大小 | 思路取自学出来的仿真器把要答的量先按它自己的大小归一（[Sanchez-Gonzalez 等 2020](https://arxiv.org/pdf/2002.09405)）；按每个团自己的挪动来除是这里的写法 | "位置"那一项除的是团的大小，小挪动几乎不算数 |
| 位置带把握范围（似然损失，β-NLL） | [Seitzer 等 2022](https://arxiv.org/abs/2203.09168)；只答一个数的回归会答"各种可能的正中间"（[Makansi 等 2019](https://arxiv.org/pdf/1906.03631)）| 模型不知道往哪边时答"不动"；让它能说"我没把握" |
| 练习题（训练时多答一道有标准答案的题） | 辅助任务、只在训练时用的信息（[Jung 与 Johansson](https://arxiv.org/pdf/2209.07067)、[Kamienny 等](https://arxiv.org/pdf/2005.09220)、[学环境怎么变时加辅助任务的一项研究](https://arxiv.org/abs/2006.08831)）| 逼网络从旋钮里把"声音朝哪边变大"读出来 |

只查了、没有跑的：一个格子给几个候选答案、只罚最近的那个（[Makansi 等 2019](https://arxiv.org/pdf/1906.03631)，要改输出的格式）；读出的每一遍都算一次误差、给配对加带噪声的参考答案（DETR 一族，针对的是配对不稳，不是方向）；把大数压扁再比（symlog，[DreamerV3](https://arxiv.org/pdf/2301.04104)）。

第一次写挪动项时照"方向和远近分开"的做法（方向 = 1 − 夹角余弦，远近 = 差了几倍；例如 [这篇](https://arxiv.org/pdf/2604.14653)）拆成两项，训练不稳：第 2–12 遍验证误差在 5.8–12.9 之间（第一版同样遍数时约 3.0），停掉了，记录在 `models/20261208_variants/stopped_move_terms/`。夹角余弦这种项的梯度和答案本身的大小纠缠在一起，是有人专门写过的毛病（[The Hidden Pitfalls of the Cosine Similarity Loss](https://www.arxiv.org/pdf/2402.06104)）；所以改成上面那一项。

**只是挪动的团，模型说的方向对了几成**（夹角余弦的平均；真实挪动超过 1 微米的约 2400 个团；各数的 95 % 范围：全部音调 ±0.05 以内，分段的 ±0.13 以内）：

| 训练办法 | 全部音调 | 0.1–0.3 MHz | 0.35–0.95 MHz | 1.0–2.75 MHz | 模型说的挪动中位数（微米；真实 2.04） |
|---|---|---|---|---|---|
| 第一版的训练办法 | 0.03 / 0.02 / 0.02 | 0.06 / 0.05 / −0.01 | 0.03 / 0.02 / 0.04 | 0.02 / 0.02 / 0.02 | 0.26 / 0.23 / 0.27 |
| "有没有团"改用 focal loss | 0.02 / 0.02 / 0.01 | −0.02 / 0.00 / −0.01 | 0.06 / 0.03 / 0.04 | 0.01 / 0.02 / 0.00 | 0.27 / 0.30 / 0.25 |
| 加挪动项 | 0.02 / 0.02 / 0.04 | 0.06 / 0.10 / 0.03 | 0.04 / 0.03 / 0.08 | 0.01 / 0.00 / 0.04 | 0.09 / 0.08 / 0.10 |
| 位置带把握范围 | 0.03 / 0.04 / 0.02 | 0.01 / 0.03 / 0.07 | 0.08 / 0.07 / 0.04 | 0.01 / 0.03 / 0.00 | 0.23 / 0.18 / 0.20 |
| 加练习题（2 万次） | 0.40 / 0.24 / 0.06 | 0.81 / 0.47 / 0.13 | 0.30 / 0.16 / 0.10 | 0.35 / 0.22 / 0.03 | 1.13 / 0.77 / 0.40 |
| 练习题（2 万次）+ 挪动项 | 0.49 / 0.46 / 0.45 | 0.85 / 0.83 / 0.85 | 0.54 / 0.39 / 0.42 | 0.41 / 0.41 / 0.38 | 0.83 / 0.80 / 0.83 |
| **练习题做足（8 万次）+ 挪动项** | **0.65 / 0.66 / 0.66** | 0.86 / 0.85 / 0.86 | 0.63 / 0.62 / 0.60 | 0.62 / 0.63 / 0.64 | 1.18 / 1.24 / 1.11 |

**和"猜它不动"比**（模型 − 不动；负的 = 模型更准；位置差和"一对团差多少"只在两种答法都配上了的团上比）：

| 训练办法 | 一步以后位置差的中位数（微米） | 连着两步（微米） | 个数答对的样本（百分点） | 一对团差多少 | "变多了"说中的（%） | 没变多却说变多的（%） |
|---|---|---|---|---|---|---|
| 第一版的训练办法 | +0.01 / +0.01 / −0.01 | +0.12 / +0.05 / +0.05 | −1.9 / −2.5 / −3.7 | +0.026 / +0.090 / +0.039 | 17.0 / 30.2 / 23.6 | 3.1 / 5.8 / 6.3 |
| "有没有团"改用 focal loss | 0.00 / −0.02 / −0.01 | +0.07 / +0.10 / +0.05 | −3.7 / −1.9 / −2.1 | −0.006 / −0.021 / −0.025 | 9.9 / 9.9 / 9.4 | 5.4 / 3.1 / 3.3 |
| 加挪动项 | +0.01 / −0.01 / −0.01 | +0.05 / +0.05 / +0.02 | −1.4 / −1.3 / −1.9 | +0.011 / +0.052 / −0.020 | 21.7 / 25.9 / 9.9 | 3.1 / 3.3 / 2.8 |
| 位置带把握范围 | −0.02 / −0.01 / −0.01 | +0.13 / +0.06 / +0.11 | −2.2 / −2.3 / −2.1 | +0.001 / +0.051 / +0.035 | 16.5 / 29.2 / 22.2 | 4.3 / 4.8 / 4.2 |
| 加练习题（2 万次） | −0.27 / −0.14 / −0.01 | −0.58 / −0.17 / +0.19 | −4.9 / −1.7 / −2.2 | +0.089 / +0.048 / +0.043 | 38.2 / 27.4 / 33.0 | 9.0 / 4.0 / 5.0 |
| 练习题（2 万次）+ 挪动项 | −0.56 / −0.63 / −0.58 | −1.12 / −0.99 / −1.01 | −1.3 / −0.5 / −0.6 | −0.045 / +0.019 / −0.018 | 24.1 / 35.4 / 22.6 | 3.3 / 3.2 / 2.5 |
| **练习题做足（8 万次）+ 挪动项** | **−0.93 / −0.95 / −0.96** | **−1.78 / −1.79 / −1.74** | −1.1 / −2.1 / −1.7 | −0.039 / −0.049 / +0.013 | 32.1 / 23.1 / 33.0 | 3.6 / 4.3 / 5.2 |

（各数的 95 % 范围最宽：位置差 ±0.22 微米，两步 ±0.58 微米，个数 ±4.1 个百分点，一对团差多少 ±0.07，"变多了"说中的 ±7.3 个百分点；每一个都在 `VARIANTS.json` 和各自的 `CHECK.json` 里。）

读法：

- **只换误差里的项（三种）：方向没有变**（0.01–0.04，和第一版的 0.02–0.03 分不开）。它们各有一个副作用或用处：focal loss 让模型更少说"变多了"（说中的从 17–30 % 掉到 9–10 %）；单加挪动项，模型说的挪动反而更小（0.09 微米）；带把握范围的模型，别的数没有变，但它说的把握范围和实际位置差的排序相关是 0.69–0.72，以后给候选打分时可以用。
- **只加练习题：有时管用，有时不管用**（0.40 / 0.24 / 0.06）。练习题本身三次都学到了同样的程度（下一段），差别在模型用没用它。
- **练习题 + 挪动项：三次都管用**（练习题做 2 万次时 0.45–0.49）。位置差的中位数从 2.8 微米降到 2.2 微米，连着两步从 5.8 降到 4.7–4.9；"一对团差多少"和"猜它不动"打平（−0.045 到 +0.019；第一版每次训练都比不动差一点，+0.026 到 +0.090）。
- **练习题做足（8 万次）+ 挪动项：再好一截**（0.65–0.66，三段音调 0.85–0.86 / 0.60–0.63 / 0.62–0.64）。位置差的中位数 1.85–1.88 微米，连着两步 4.05–4.13 微米；模型说的挪动中位数 1.1–1.2 微米（真实 2.0）。
- **"团变多了"和个数，这几种办法都没有改善**：带练习题 + 挪动项的六次训练，"变多了"说中的 23–35 %，和第一版的 17–30 % 分不开，误报 2.5–5.2 %（第一版 3.1–6.3 %）；个数答对的样本比"猜它不动"少 0.5–2.1 个百分点（第一版少 1.9–3.7）。
- 同一种办法的三次训练之间，"变多了"说中的能差十几个百分点（第一版 17.0 / 30.2 / 23.6）。所以这个数只训练一次是比不出好坏的。

**练习题本身答得怎样**（测试样本里交给模型的 4979 个团，训练完的模型）：

| 练习题做多少次 | 方向对了几成 | 0.1–0.3 MHz | 0.35–0.95 MHz | 1.0–2.75 MHz | 大小差几个数量级（中位数） |
|---|---|---|---|---|---|
| 2 万次（六次训练） | 0.59–0.61 | 0.95–0.96 | 0.88–0.89 | 0.43–0.46 | 0.12–0.13 |
| 8 万次（三次训练） | 0.78–0.79 | 0.95–0.97 | 0.93–0.95 | 0.70–0.71 | 0.09 |

练习题答对几成，团的挪动方向就跟到几成：做 2 万次时 1 MHz 以上练习题只答对四成多，模型在这一段的方向是 0.38–0.41；做 8 万次时练习题到 0.70，模型到 0.62–0.64。

**默认设置的那个模型**（练习题做 8 万次 + 挪动项，种子 0；`models/20261208_variants/practice80k_move_term_seed0/`；图在 `figures/20261208_practice_model/`）：

| | 模型 | 猜它不动 | 模型 − 不动 |
|---|---|---|---|
| 之后有几个团，答对的样本 | 79.9 %（77.6–82.1） | 81.0 %（78.7–83.1） | −1.1（−3.2 到 0.4） |
| 一对团差多少（七项相加） | 0.743（0.666–0.817） | 0.781（0.718–0.854） | −0.039（−0.089 到 0.018） |
| 位置差的中位数 | 1.88 微米（1.71–2.05） | 2.81 微米（2.46–3.15） | −0.93（−1.12 到 −0.72） |
| 每条样本漏答 / 多答的团 | 0.18 / 0.08 | 0.25 / 0.02 | |
| 连着两步以后位置差的中位数（893 条能连上的样本） | 4.09 微米（3.54–4.67） | 5.86 微米（5.07–6.89） | −1.78（−2.30 到 −1.43） |
| 只是挪动的团：方向对了几成 | 0.65（0.62–0.68） | | 简单的"按斜率定方向"是 0.70（0.65–0.75） |
| 只是挪动的团：模型说的挪动中位数 | 1.18 微米（1.00–1.45） | | 真实 2.04 微米 |
| "变多了"的样本：把握过半才算，说中的 / 误报 | 32.1 %（25.8–37.6）/ 3.6 %（1.9–6.1） | | |
| "变多了"的样本：按把握排序的本事 | 0.87（0.84–0.90） | | 只查音调表 0.85（0.82–0.87）；见本节最后一小节 |

算得多快（实测，`speed.py`，结果在模型文件夹的 `SPEED.json`）：默认模型一次算 1024 条样本用 0.21 秒（笔记本，1 个线程；4 个线程 0.08 秒），平均每条 0.2 毫秒；只算 1 条是 1.3 毫秒。第 12 节那批样本里，仿真器算一步旋钮（0.102 秒的运动）的用时中位数是 2.9 秒，平均 5.8 秒（服务器，每条运行一个进程）。

图 `fig_practice`：a–c 是三段音调各一条最平常的测试样本里的一个团（底色是这一步旋钮在团周围的 |p|²，越深越大；黑箭头是练习题的标准答案，橙箭头是模型答的，绿箭头是相机看到这个团往哪边挪了）；d、e 是每个音调上练习题的方向、团挪动的方向各对了几成。`fig_model_check`、`fig_model_examples`、`fig_slope` 和第一版的同名图画法相同。

**只做练习题，做久一点有没有用**（`models/20261208_variants/practice_length_test.py`，结果在 `practice_length_test/`）。把"正式训练前只做练习题"那一段单独拿出来（同一段程序、同样的 120 万道题），做完不接着训练模型，直接看测试样本里那 4979 个团的练习题方向答对了几成：

| 做多少次（每次 1024 道） | 用时（笔记本，2 线程） | 全部音调 | 0.1–0.3 MHz | 0.35–0.95 MHz | 1.0–2.75 MHz | 大小差几个数量级（中位数） |
|---|---|---|---|---|---|---|
| 2 万 | 298 秒 | 0.63（0.59–0.66） | 0.97（0.96–0.98） | 0.93（0.91–0.94） | 0.47（0.43–0.52） | 0.11 |
| 8 万 | 924 秒 | 0.82（0.79–0.84） | 0.98（0.97–0.99） | 0.97（0.96–0.98） | 0.74（0.70–0.77） | 0.07 |

（每行是一次训练；括号里是把测试运行整条重抽得到的 95 % 范围。）做 8 万次时，1 MHz 以上从 0.47 升到 0.74。所以用 8 万次重新训练了 3 次（上面表里的最后一行），并把它设成了默认；训练多用约 10 分钟。再往上（更多次、更多道题）没有试。

**一个量法上的毛病。** `CHECK.json` 里"挪动被说中了几成"（1 − 说错的平方和 ÷ 挪动的平方和）会被一两个团带偏：3440 多个团里有 0–2 个，配对把它配给了一个指着别的团的格子，算出来"模型说它挪了五六百微米"。练习题（2 万次）+ 挪动项的三次训练，这个数是 0.13 / −0.14 / −0.19，去掉那 0–2 个团是 0.13 / 0.09 / 0.10。第一版也有这样的团（种子 1 那次有 4 个）。上面的表都用中位数和方向，不受它影响。

### 各种变形抓住了多少（`figures/deformation.py`，图 `figures/20261209_deformation/fig_deformation`）

上面的检验主要看位置。这里把每一种变形分开量，用的是默认设置的 3 次训练（`practice80k_move_term_seed0`–`2`）在同一批测试运行（64 条运行，1258 条样本）上的答案，不重新训练。第一版的 3 次训练用同一个程序量了一遍作对照（`figures/20261209_deformation_first_version/`）。图上的数在各自文件夹的 `DEFORMATION.json`。

**怎么量。**

- 裂开、合并按个数算：之后的团比之前多 = 裂开，比之前少 = 合并。模型对"变多了"的把握 = 把握第（之前的个数 + 1）高的那个格子的把握（这个格子的把握过半，模型答的个数才比之前多）；对"变少了"的把握 = 1 − 把握第（之前的个数）高的那个格子的把握。
- 排序的本事：任取一条真变多的和一条没变多的样本，模型给真变多的那条更高把握的机会。1 = 全对，0.5 = 瞎猜。
- 一个团怎么变：只看没有分裂合并、模型配上了答案的团（3444–3450 个），每个量的变化 = 之后 − 之前。面积、长、宽取对数之差（× 100 ≈ 变了百分之几）；扁的程度 = (长 − 宽) / (长 + 宽)；长轴转了几度只看之前扁的程度超过 0.2 的团（402 个；圆的团方向没有意义）；腰 = 中间一半里最窄处的宽 ÷ 最宽处的宽。
- 相关：模型说的变化和相机看到的变化的排序相关（1 = 谁变得多、往哪边变都说对，0 = 没有关系）。
- 只查音调表：测试运行以外的样本里，同一个音调下这个量的平均变化（裂开：变多了的样本占几成）。它只知道音调，用来看模型是不是比一张音调表知道得多。

**随音调的规律**（图 a–d）。相机看到的：0.6–1.45 MHz 四成样本会裂开，0.3 MHz 以下和 2 MHz 以上约 1 %；合并集中在 0.1–0.55 MHz（5–7 %）；没有分裂合并的团，0.1–0.55 MHz 每步面积缩 5 % 左右，0.6–1.45 MHz 涨 3–4 %，2 MHz 以上缩 4 % 左右；腰的变化方向和面积相反。模型说的四条曲线都和相机的同起同落。分六段音调看面积的平均变化（%）：

| | 0.10–0.30 | 0.35–0.55 | 0.60–0.95 | 1.00–1.45 | 1.50–1.95 | 2.00–2.75 MHz |
|---|---|---|---|---|---|---|
| 相机 | −5.5 | −4.6 | +2.6 | +4.5 | −0.4 | −3.7 |
| 模型（3 次训练） | −4.6 / −4.7 / −5.0 | −4.1 / −2.9 / −4.4 | +2.6 / +4.3 / +2.8 | +1.8 / +5.0 / +3.6 | −2.1 / −0.1 / −0.7 | −3.7 / −1.5 / −2.5 |

裂开那条曲线，模型把握的平均在 0.6–1.5 MHz 比相机数到的比例矮一截（最高处 40–45 % 对 60 %）；全部测试样本平均，模型的把握是 12–14 %，相机数到 16.9 %。

**裂开和合并**（图 a、b、e；3 次训练）。

| | 默认设置 | 第一版 | 只查音调表 |
|---|---|---|---|
| 裂开（1258 条里 212 条）：按把握排序的本事 | 0.874 / 0.876 / 0.869（范围 0.84–0.90） | 0.809 / 0.825 / 0.817 | 0.848（0.82–0.87） |
| 裂开：没裂的样本里只许误报 10 % 时，说中的 | 62 % / 60 % / 57 %（范围 44–71 %） | 50 % / 44 % / 41 % | |
| 裂开：把握过半才算，说中的 / 误报 | 32 / 23 / 33 %，3.6 / 4.3 / 5.2 % | 17 / 30 / 24 %，3.1 / 5.8 / 6.3 % | |
| 合并（27 条）：按把握排序的本事 | 0.866 / 0.869 / 0.861（范围 0.81–0.92） | 0.851 / 0.835 / 0.825 | 0.766（0.66–0.86） |
| 合并：把握过半才算，说中的 | 27 条里 2 / 1 / 1 条 | 2 / 2 / 0 条 | |

把握说得准不准（图 e；默认设置的 3 次训练）：模型说不到 5 % 把握的样本里真裂开的占 3–4 %；说 5–15 % 的占 13–21 %；说 15–30 % 的占 31–43 %；说 30–50 % 的占 50–56 %；说 50–70 % 的占 43–71 %；说 70 % 以上的占 48–68 %。中间几档模型说得偏低。真裂开的那 212 条里，模型把握过半的占 23–33 %，把握在 15–50 % 的占 42–50 %，5–15 % 的占 9–17 %，不到 5 % 的占 9–13 %。所以"把握过半才算说中"量出来的两到三成，主要是因为裂开本身在最容易裂的音调下也只有四到六成的样本会发生，老实的把握很少过半；真正被模型当成"几乎不会裂"的只有一成左右。

**一个团怎么变**（图 f–h；默认设置的 3 次训练；括号里是单次检验的 95 % 范围里最宽的）。

| 量 | 相机看到的变化（中位数） | 模型说的（中位数） | 相关，模型 | 相关，只查音调表 | 误差比"猜它不动" |
|---|---|---|---|---|---|
| 沿通道挪动 | 1.15 微米 | 0.61–0.67 微米 | 0.65–0.67（±0.04） | 0.01 | −22 到 −26 % |
| 横跨通道挪动 | 1.06 微米 | 0.61–0.70 微米 | 0.66（±0.05） | −0.01 | −21 到 −26 % |
| 面积 | 2.0 % | 1.9–2.1 % | 0.48–0.50（±0.05） | 0.22 | −10 到 −11 % |
| 长 | 1.7 % | 1.2–1.6 % | 0.46–0.47（±0.06） | 0.17 | −9 到 −11 % |
| 宽 | 1.6 % | 0.7–1.0 % | 0.28–0.29（±0.05） | 0.14 | −3 % |
| 扁的程度 | 0.012 | 0.003–0.005 | 0.24–0.25（±0.04） | 0.05 | −1 到 −2 % |
| 长轴转向（402 个扁的团） | 3.0° | 0.2–0.5° | 0.01–0.05（±0.11） | −0.02 | 0 % |
| 腰 | 0.071 | 0.030–0.032 | 0.49–0.50（±0.03） | 0.12 | −13 到 −14 % |
| 实心度 | 0.000 | 0.001–0.005 | 0.42–0.45（±0.04） | 0.19 | −5 / −5 / +20 % |

- 面积说得准：模型说缩 12–14 % 的那一档，相机看到平均缩 14 %；说涨 8–10 % 的那一档，相机看到涨 10 %（图 f）。
- 模型比一张音调表知道得多：每个量的相关都明显高于"只查音调表"。
- 宽、扁的程度、腰的变化，模型说得偏小；长轴往哪边转，模型几乎不说转，和相机看到的没有关系。
- 和第一版比，形状这几项基本没变（第一版：面积 0.44–0.48、腰 0.52–0.53、长轴 −0.03 到 0.01）；练习题和挪动项改善的是挪动（0.01–0.02 → 0.65–0.67）和裂开的排序（0.81–0.83 → 0.87–0.88）。

### 扁的团往哪边转，是不是由声场决定（`figures/turning.py`，图 `figures/20261209_turning/fig_turning`）

上一小节里模型没有抓住长轴转向。挪动方向当初也是这样，查出来它由团所在位置的声压斜率决定，才有了练习题。这里用同样的办法查转向：只用样本和造样本时的声场公式，不用模型，不训练。

**看哪些团。** 整批样本里没有分裂合并的团 27228 个，其中之前扁的程度超过 0.2 的 3649 个（长的中位数 55 微米）。转了几度 = 之后的长轴方向 − 之前的，折到 −90°…90°；这些团一步转的角度（绝对值）中位数是 3.2°。

**声场的"拧劲"。** 泡在低音调下被拉向声音大的地方，高音调下被拉向声音小的地方，所以声场对团上每一点的拉力方向 = ± |p|² 的斜率。沿长轴从一头到另一头取 9 个点，每个点的拉力对团中心的力矩加起来，就是声场要把这个团往哪边拧、拧得多重。如果转向由声场决定，低音调下团应当顺着拧劲转，高音调下应当逆着转（和挪动的规律同一个正负号）。

**结果。**

1. 转多少由声压决定（图 b）。团所在位置的声压越大，转得越多；几乎没有声音时只有 0.5°，所以转向不是相机量出来的抖动。

| 团所在位置的声压（kPa） | 0–1 | 1–2 | 2–4 | 4–8 | 8–16 | 16–40 |
|---|---|---|---|---|---|---|
| 团数 | 60 | 191 | 582 | 1405 | 1302 | 109 |
| 一步转的角度，中位数（°） | 0.5（0.3–0.7） | 0.9（0.7–1.5） | 1.6（1.3–1.9） | 2.5（2.2–3.0） | 5.7（5.0–6.7） | 15.8（10.9–20.9） |

2. 往哪边转，声场只解释很小一部分（图 c、d）。转的角度和拧劲的排序相关（1 = 完全由它定，0 = 没有关系）：

| 音调（MHz） | 0.10–0.30 | 0.35–0.55 | 0.60–0.95 | 1.00–1.45 | 1.50–1.95 | 2.00–2.75 |
|---|---|---|---|---|---|---|
| 团数 | 426 | 252 | 278 | 449 | 794 | 1450 |
| 排序相关 | +0.08（−0.02 到 0.21） | +0.03（−0.08 到 0.17） | −0.01（−0.12 到 0.10） | −0.05（−0.14 到 0.05） | −0.05（−0.11 到 0.04） | −0.17（−0.22 到 −0.12） |

正负号和预想的一样（低音调正、高音调负），但只有 2 MHz 以上那一段明显不是 0。按声场猜"往哪边去"，猜对的占几成：

| | 0.1–0.3 MHz | 1.0–2.75 MHz |
|---|---|---|
| 挪动（挪了超过 1 微米的团） | 95 %（94–96；2433 个） | 94 %（93–94；12620 个） |
| 转向（扁的团里转了超过 1° 的） | 51 %（45–57；273 个） | 56 %（54–59；2003 个） |

3. 高音调那一段（1.0–2.75 MHz）里，声音弱的时候看得出声场的作用，声音强、转得多的时候看不出（图 f）：声压 0–4 kPa 时排序相关 −0.32（−0.39 到 −0.26；603 个，转的中位数 1.2°），4–8 kPa 时 −0.19（−0.24 到 −0.14；1047 个，2.6°），8 kPa 以上是 0.00（−0.06 到 0.05；1043 个，7.6°）。

4. 转得多的团，同一步里面积也变得多（图 e）：

| 转了几度 | 0–3 | 3–10 | 10–30 | 30–90 |
|---|---|---|---|---|
| 团数 | 1763 | 881 | 541 | 464 |
| 同一步面积变化，中位数（%） | 2.2（1.9–2.4） | 9.1（7.8–10.0） | 12.9（11.5–15.0） | 11.6（9.2–13.9） |
| 之后变得接近圆（扁的程度不到 0.1）的占 | 2 % | 8 % | 23 % | 34 % |

所以量出来转了十几度、几十度的团，多半是团自己变了形（缩了、变圆了），长轴跟着换了方向，不是整个团像一根杆那样转过去。

**结论。** 扁的团往哪边转，基本不由它所在位置的声场决定：声场只在高音调、声音弱、转得很少的时候留下一点痕迹。照"往哪边挪"的办法给转向出一道练习题，最多能教会模型这一点痕迹，所以没有出。方向定不下来的时候，误差最小的答法就是说它几乎不转，模型现在正是这样答的（说 0.2–0.5°）。

图 a 是高音调那一段里最平常的一个扁团（种子 357 第 5 步，2.35 MHz；黑椭圆 = 之前，绿椭圆 = 之后，箭头 = 声场对两头的拉力减去对中心的拉力）：它这一步转了 3.7°，方向和声场说的相反。

没有查的：转向会不会由团里面泡的排布、或者旁边别的团决定。前一样模型看不到（每个团只有 9 个数）。

### 各种表现放在一起看（`figures/performance.py`、`figures/model_movie.py`，图和动画在 `figures/20261209_performance/`）

这一小节不量新的数，把前面各小节量过的表现画到一处：一张总览图、一张真实画面的例子图、两段动画。图上的数和挑了哪几条样本在 `PERFORMANCE.json`、`MODEL_MOVIE.json`。颜色到处一样：绿 = 相机看到的，橙 = 模型，灰或深灰虚线 = "猜它不动"（也就是这一步开始时的样子），黑菱形 = 简单规则，黑方块 = 仿真器。

**总览图 `fig_performance_overview`。** 实心橙点 = 现在的默认设置，空心橙点 = 第一版，每次训练一个点；误差线是把测试运行整条重抽得到的 95 % 范围。

| 图 | 量的是什么 | 现在的模型（3 次训练） | 对照 |
|---|---|---|---|
| a | 只是挪动的团，方向对了几成（1 = 全对，0 = 瞎猜） | 0.65–0.66 | 第一版 0.02–0.03；按声压斜率定方向的简单规则 0.70 |
| b | 位置差的中位数：答一步 / 拿自己的答案再答一步 | 1.9 / 4.0–4.1 微米 | 猜它不动 2.8 / 5.8–5.9；第一版 2.8 / 5.9 |
| c | 一步里挪多远（中位数） | 1.1–1.2 微米 | 相机看到 2.0 微米；第一版 0.2–0.3 |
| d | 泡泡团的个数答对的样本 | 78.9–79.9 % | 猜它不动 81.0 %；第一版 77.3–79.1 % |
| e | 裂开 / 合并：按把握排序的本事（1 = 全对，0.5 = 瞎猜） | 0.87–0.88 / 0.86–0.87 | 只查音调表 0.85 / 0.77；第一版 0.81–0.83 / 0.83–0.85 |
| f | 一个团的每个量：模型说的变化和相机看到的变化的排序相关 | 挪动 0.65–0.67；面积、长、腰 0.46–0.50；实心度 0.42–0.45；宽、扁 0.24–0.29；长轴方向 0.01–0.05 | 只查音调表 −0.02 到 0.22；第一版除挪动（0.01–0.02）外和现在差不多 |
| g | 算一步旋钮要多久（纵轴每格差 10 倍） | 一次答一条 1.2 毫秒；一次答 1024 条时每条 0.2 毫秒（笔记本，1 个线程） | 仿真器：中位数 2.9 秒，第 10–90 百分位 0.5–13.9 秒（509 条运行，服务器） |

g 图两边不在同一台机器上量，只能看数量级：模型比仿真器快三到四个数量级。

**例子图 `fig_performance_examples`**（种子 0 那次训练；每一格是这一步结束时相机画面的一小块）。五列是五种变形。每一列里先圈出"看得清"的例子，按"模型差多少"从小到大排，取排在第 10、50、90 百分位的那一条，分别放在三行（模型答得近、平常、模型答得远）。例子是按这条规则取的，不是挑好看的。

| 列 | "看得清"的例子 | 按什么排 | 第 10 百分位 | 第 50 百分位 | 第 90 百分位 |
|---|---|---|---|---|---|
| a 挪动 | 没有分裂合并、挪了 10–40 微米的团，387 个 | 模型答的中心离真实中心多远 | 种子 279 第 18 步，0.35 MHz：挪 21 微米，差 3 微米 | 种子 287 第 7 步，0.35 MHz：挪 29，差 8 | 种子 487 第 19 步，0.50 MHz：挪 21，差 23 |
| b 大小变化 | 同样的团里面积变了 8 % 以上的，858 个 | 模型说的面积变化和真实的差 | 种子 391 第 13 步，2.75 MHz：相机 −16 %，模型 −14 % | 种子 183 第 1 步，1.95 MHz：−16 % 对 −6 % | 种子 327 第 9 步，0.10 MHz：−34 % 对 −11 % |
| c 裂开 | 之后比之前多的样本，212 条 | 1 − 模型对"变多了"的把握 | 种子 47 第 15 步，0.85 MHz：把握 69 %（4 个变 6 个） | 种子 407 第 10 步，0.65 MHz：36 %（4 变 7） | 种子 231 第 14 步，1.70 MHz：6 %（4 变 5） |
| d 合并 | 之后比之前少、且记着"合并"的样本，22 条 | 1 − 模型对"变少了"的把握 | 种子 431 第 13 步，0.35 MHz：把握 36 % | 种子 263 第 11 步，1.75 MHz：4 % | 种子 279 第 15 步，2.30 MHz：1 % |
| e 转向 | 扁的团（扁的程度超过 0.2）里长轴转了 5° 以上的，159 个 | 模型说的转角和真实的差 | 种子 271 第 3 步，0.15 MHz：相机 −6°，模型 0° | 种子 287 第 7 步，0.35 MHz：−17° 对 −1° | 种子 263 第 1 步，1.35 MHz：−67° 对 0° |

每一格里：深灰虚线 = 这一步开始时相机描的轮廓，绿 = 这一步结束时相机描的轮廓，橙色椭圆 = 模型答的团（把握过半；c、d 两列里把握在 15–50 % 的也画，虚线，上方写把握），黑实线 = 通道侧壁，左上角是这一步的音调。a 列的箭头从团原来的中心出发，绿 = 真实的挪动，橙 = 模型说的挪动。e 列的直线是团的长轴（深灰虚线 = 之前，绿 = 之后，橙 = 模型说的）。画面取得刚好装下牵涉到的团和模型给它们的答案，半边长最小 35 微米；答案离得太远时最多放大到 2 倍。a 列和 e 列第二行碰巧是同一个团。

这十五格里看到的，和前面的数是一回事：挪动的方向在近的和平常的两格里都对，远的那一格方向偏了；面积三格都说对了是缩，缩多少说得偏少；裂开有把握的那一格，模型多答了一个团，但把它画在大团身上，没有画在真正裂出去的那一小块那里；合并的三格把握都不过半；转向三格模型都说几乎不转。

**两段动画**（`model_movie.py`；种子 0 那次训练）。模型每一步都从相机看到的真实状态出发，只往后答一步（和检验时一样），不是让它自己一路接着往下答。64 条测试运行里按规则挑两条"事情多"的，不代表平常的运行：

| 文件 | 怎么挑的 | 这条运行里 |
|---|---|---|
| `model_run_000495.mp4` | 挪了 5 微米以上的团最多（43 个团次） | 20 步里 19 步模型的位置差比"猜它不动"小；每步位置差的中位数 3.5 对 8.1 微米 |
| `model_run_000415.mp4` | 泡泡团变多了的步数最多（20 步里 8 步） | 这 8 步模型的把握是 63、11、66、66、44、8、12、73 %；没变多的 12 步里最高 30 %。20 步里 15 步位置差比不动小，中位数 2.4 对 3.0 微米 |

版面：a 是整幅相机画面，编了号的方框是下面四个小窗看的地方；b 是四个小窗，各跟着交给模型的一个泡泡团（同一个团一直留在同一个小窗），深灰虚线 = 这一步开始时的轮廓，绿 = 相机此刻描的轮廓，橙色椭圆 = 模型在这一步开始时答的"这一步结束时"的团；c 是每一步的音调；d 是每一步结束时位置差的中位数（橙 = 模型，灰 = 猜它不动）；e 是每一步模型对"变多了"的把握，浅绿的竖条 = 这一步相机数到的泡泡团真的变多了。每一步约 2.4 秒：开头那张画面停 0.4 秒，中间 4 张各 0.2 秒，结尾那张停 1.2 秒，这时看绿色的轮廓是不是落在橙色椭圆上。

## 14. 规划程序和它的第一次测试（2026-12-09，笔记本）

程序在 `worldmodel/planner/`，全部设置在 `configs/planner.json`（每一块有 `use` 说明）。模型用第 13 节现在的默认设置（种子 0 那次训练），样本用第 12 节那一批的测试运行。测试的数据在 `data/20261209_planner_first_test/`，图在 `figures/20261209_planner_first_test/`。

### 规划程序做什么（`search.py`）

给它两样东西：**此刻**的泡泡团，和**目标**（想要一步以后变成什么样的泡泡团）。它交出一组旋钮。模型是哪一种，此刻和目标就是哪一种：第 13 节的模型是画面里最大的 4 个团和它们变成的全部的团（这一节的测试）；第 15、16 节的模型是主要的团加它的近邻、和主要的团该变成的团，带出口的模型另把"哪几个近邻混进来了"的每一种假设各答一遍，按把握加权打分（第 17 节）。做法是在模型里试：

1. 抽一批**候选**（一个候选 = 一组旋钮：音调、16 片各自的开关、强弱、先后）。每组先按 30 kPa 的上限调小，用的是造样本时的同一个算法（`helmet.within_cap`），所以模型看到的就是真正会发出去的旋钮。
2. 模型给每个候选答出"照这组旋钮一步以后的泡泡团"。
3. 每个答案和目标比，打一个分：**离目标多远**（越小越近，算法见下）。
4. 留下分最好的一小部分，照它们的样子再抽下一批：音调按它们各占几成抽，每片开不开按它们开的比例抽，开着的那片的强弱和先后按它们的平均和散开程度抽。
5. 重复几轮，交出所有轮里分最好的一组。

这套做法叫交叉熵方法（CEM），是用学出来的模型挑动作时常用的办法。第一轮的抽法就是造样本时的抽法（音调 54 个里等概率取一个，每片各以一半的概率打开，强弱 0–1 均匀，先后 0–360° 均匀），所以候选都落在模型见过的旋钮范围里。

| 设置（`configs/planner.json` 的 `search`） | 取值 | 来历 |
|---|---|---|
| 每轮候选 | 512 组 | PETS（Chua 等 2018）一类做法里的常见取值；凭记忆取的，没有联网核对 |
| 每轮留下 | 51 组（一成） | 同上 |
| 轮数 | 5 | 同上 |
| 新抽法里保留上一轮抽法的份额 | 0.1 | 同上 |

**离目标多远**（`search.goal_distance`）：这边的团和目标的团一一配对，用的是训练时的同一个配对（`clumps.match`）；配上的各对"差多少"（第 13 节的七项乘权重相加：位置差一个团身算 1）加起来；没配上的每个算 3（目标里有而这边没有的、这边有而目标里没有的都算；3 是我定的数：少一个团或多一个团，按位置差了三个团身算）。给候选打分时"这边"是模型答的团（把握过半的格子）；检验时"这边"是仿真器算出来的团。

规划程序给一个案例挑一组旋钮约 1.1 秒（5 轮 × 512 组候选，笔记本 4 个线程）。头一回用到某个音调时要先算这个音调下各片在竖通道里的声压（54 个音调一共约 75 秒，在 CPU 上），算过就记着。

为了让规划程序和造样本用同一个上限算法，`helmet.py` 里原来写在 `draw_knobs` 里面的两段拆成了两个函数：`unit_sound`（每片每单位幅值的声压）和 `within_cap`（按上限调小）。造样本抽出来的旋钮没有变（8 个种子逐位核对过，其中一个种子有被上限调小的步）。

### 第一次测试怎么做

**案例**（`plan.py`）。目标取真实出现过的状态：测试运行里的一条样本，此刻 = 它的"之前"，目标 = 它真实的"之后"。这样每个目标都确实有一组旋钮能做到（就是这条样本原来的旋钮）。这一次只用"只是挪动"的样本（没有分裂、合并，4 个团都还在，个数没变），并且至少有一个团真实挪了 5 微米以上（目标和此刻差得太少就没有什么可挑的；5 是我定的数）。

**每个案例四组旋钮，都交给仿真器各算一步**：

| 名字 | 是什么 | 用来回答 |
|---|---|---|
| original | 这条样本原来的旋钮 | "重算一步"这件事本身对不对（应当回到目标）；也是能做到的最好结果 |
| planner | 规划程序交出的那一组 | 规划程序行不行 |
| round 1 | 只抽第一轮那一批候选，模型打分最好的一组 | 后面几轮有没有用 |
| random | 第一轮的第 0 个候选，也就是随便抽的一组 | 不挑、随便给一组旋钮是什么结果 |

另有一个不用算的对照：**猜它不动**（什么都不做，团留在起点）。

**从起点重算一步**（`execute.py`）。仿真器里一条运行的状态只有粒子的位置（泡的振动是查表，没有记忆），所以把原来那条运行在这一步开始时存下的粒子位置当作新的起始状态，别的都照原来那条运行，换上要试的旋钮算一步（0.102 秒）。算完按造样本的同一套做法换成泡泡团：画成相机画面、跑跟踪程序、按泡的去向定"谁由谁变来"。跟踪程序要连续看到一个团 5 张画面才认它，而一步只有 6 张画面，所以交给跟踪程序的是三段接起来的画面：原来那条运行在这一步之前的全部画面（照存下的粒子位置重画）+ 新算出来的 6 张 + 最后一张再停 4 张（粒子不动，只有相机噪声在变，相当于声音关掉以后相机又看了 80 毫秒）。

**和目标比**（`judge.py`）。好坏只看仿真器照这组旋钮实际算出来的团离目标多远，不看挑出的旋钮和原来的旋钮像不像。量三样：

- **主要的团还差多少**：这个案例里要挪得最远的那个目标团，和配给它的那个团中心相距几微米；再除以它要挪多远（1 = 和不动一样，0 = 正好到）。
- **所有的团一起**：上面说的"离目标多远"那个分，多出来或少掉的团都要扣分。
- **团的个数**和目标一样不一样。

仿真器没算完的那一步（有粒子走到有壁那一段的外面，仿真器停下）不算数。重画以后量出来的起点和原来的样本不一样的也不算数。这次出了一个，在一条运行的第 1 步：原来那条运行里有两个大团在开头的轨迹不满 5 张画面，跟踪程序没认它们；换一组旋钮以后它们的轨迹够长，被认了出来，"最大的 4 个"于是换了人。

**写出来的文件**（`TEST_DIR`）：

```
PLANS.npz, PLANS.json    案例是哪些样本，每个案例四组旋钮，模型给每组打的分、认为会得到的团，每一轮最好的分
                         （"主要的团 + 近邻"的模型另记主要的团是哪一个；带出口的模型另记每种假设的分量、每个近邻的把握）
EXECUTED.npz             仿真器照每组旋钮算出来的团
JUDGED.npz               每个案例、每组旋钮：离目标多远、每个目标团还差多少、走了该挪的几成、配给它的是哪个团；
                         所有的团、只看主要的团两种比法各一套（后一种是第 17 节用的，名字里带 main_）
executions/case_XXX_<组>/  每一次计算的原始输出：sim/（仿真器自己的输出）、outcome.npz（粒子位置、一步结束时的轮廓）
LOG.txt                  这次运行的屏幕输出（用时、内存）
```

### 结果（123 个案例，来自 63 条测试运行；图 `figures/20261209_planner_first_test/fig_planner_test`、`fig_planner_case`，数在 `PLANNER_TEST.json`）

括号里是 95 % 范围：这些数是从 63 条测试运行上数出来的，换一批运行会有些出入。把这 63 条运行整条有放回地重抽 300 次，每次重数一遍，中间 95 % 的结果落在的那一段就是括号里的范围。两组旋钮的范围不搭界，差别才算数；搭界就分不出高低。主要的团要挪的距离，中位数 9.9 微米（最小 5.1，最大 259）。

**"重算一步"靠得住**（original 那一组）。123 个案例的起点全部和原来的样本一模一样。照原来的旋钮重算，主要的团离目标不到 1 微米的占 95 %（90–98 %），其余 6 个差 1.8–6.9 微米。团的个数和目标一样的占 90 %（85–95 %）；另外 12 个案例多出一个团。试跑时查过一个这样的案例：一小块在原来那条运行里只分开了一张画面就并回去了，跟踪程序没认它；重算时最后一张画面停了 4 张，它就被认成了一个团。其余 11 个没有逐个查。所以下面"个数比目标多"的数里，约 10 个百分点是这套量法自己带来的。

**主要的团：规划程序的旋钮把它往目标那边推了。**

| 旋钮 | 比"猜它不动"更接近目标的案例 | 还差多少 ÷ 要挪多少（中位数） | 在该挪的方向上走了该挪的几成（中位数） |
|---|---|---|---|
| random（随便抽一组） | 47 %（39–55 %） | 1.01（0.99–1.03） | 0.02（0.00–0.06） |
| round 1（只抽一批） | 65 %（57–74 %） | 0.82（0.76–0.95） | 0.36（0.23–0.48） |
| planner（规划程序） | 73 %（66–81 %） | 0.73（0.58–0.85） | 0.68（0.50–0.78） |
| original（原来的旋钮） | 100 % | 0.00 | 1.00 |

按要挪多远分三档看规划程序：不到 10 微米的 63 个案例，还差 0.71（0.56–0.89），74 % 比不动近；10–30 微米的 32 个，0.59（0.51–0.91），81 %；30 微米以上的 28 个，0.85（0.66–1.00），61 %（45–74 %）。要挪得远的最难。

**所有的团一起：规划程序的旋钮不比什么都不做好。**

| 旋钮 | 比"猜它不动"更接近目标的案例（按打分） | 分 − 不动的分（同一个案例上相减，中位数） | 主要的团之外的团（一般是另外三个）比不动更近的占 | 个数比目标多的案例 |
|---|---|---|---|---|
| random | 28 %（20–36 %） | +0.81（0.38–1.77） | 28 %（23–33 %） | 24 %（16–33 %） |
| round 1 | 42 %（34–50 %） | +0.27（0.01–0.51） | 38 %（32–43 %） | 21 %（15–28 %） |
| planner | 47 %（40–57 %） | +0.09（−0.25–0.37） | 38 %（33–44 %） | 20 %（14–27 %） |
| original | 94 %（89–97 %） | −2.27 | 100 % | 10 %（5–15 %） |

两处吃亏都量出来了：

- 主要的团之外的团该挪的很少（中位数 3.3 微米），规划程序的旋钮算完以后它们离各自的目标 4.0 微米（3.1–5.5），比留在原地还远。模型答一步的位置差中位数是 1.9 微米（第 13 节），和这些团该挪的距离是同一个量级。对规划程序挑出的旋钮，模型认为这些团算完离目标 2.2 微米（2.1–2.8），仿真器算出来是 4.0 微米；随便抽的那一组没有经过挑选，模型认为 4.9 微米，仿真器 5.5 微米，相差不大。
- 团的个数比目标多的案例占 20 %，原来的旋钮是 10 %，随便抽是 24 %：规划程序没有避开会把团打散的旋钮。原因在打分的办法：给候选打分时只数模型把握过半的格子，而模型对"多出一个团"的把握很少过半（第 13 节）。规划程序的旋钮在仿真器里多出团的 25 个案例，模型数出来的个数没有一个比目标多；可是模型 8 个格子的把握加起来，这 25 个案例比目标的个数多 0.45（中位数），个数没变的 91 个案例是 0.00。把 random、round 1、planner 三组放在一起，按"把握加起来"排序，把仿真器多了团的排在前面的本事是 0.87（1 = 全排在前面，0.5 = 瞎猜；364 次里 80 次多了团）。也就是模型事先有数，只是打分没有用上。个数和目标一样的 91 个案例里，规划程序的旋钮所有的团一起比不动更近的占 63 %（53–73 %）。

和随便抽一组比，规划程序是好的：同一个案例上，所有的团一起更近的占 61 %（51–70 %），主要的团更近的占 68 %（61–77 %）。

**模型对自己挑出来的旋钮偏乐观。** 规划程序挑的那组旋钮，模型认为主要的团还差 4.6 微米（3.5–5.9），仿真器算出来差 7.8 微米（6.4–10.1）；每个案例上"仿真器的 ÷ 模型认为的"中位数是 1.32（1.06–1.61），两者的排序相关 0.63。对原来的旋钮，模型认为还差 6.5 微米（实际是 0）；94 %（90–98 %）的案例里模型给规划程序那组旋钮的分比给原来的旋钮的分还好。在几百组候选里专拣模型打分最好的，模型看错、看得偏好的那些也一起被拣了出来，这是用学出来的模型挑动作时常见的情况。

**模型的打分认得原来的旋钮。** 把原来的旋钮和第一轮那 512 组随便抽的候选放在一起按模型的分排，原来的旋钮排在前 1.75 %（中位数；1.0–3.0 %），排进前 10 % 的案例占 75 %（68–82 %）。规划程序挑的音调和原来的音调一样的案例占 15 %（8–21 %），相差不超过 100 kHz 的占 47 %（37–57 %）；随便抽是 2 % 和 8 %。

**后面四轮的好处很小。** 在模型自己的打分里，第 2–5 轮最好的分是第 1 轮的 0.97、0.95、0.93、0.91；交出的那一组出自第 1–5 轮的案例数是 10、11、22、31、49。到了仿真器里，同一个案例上 planner 减 round 1：主要的团多走了该挪的 0.09（0.02–0.24），还差多少 ÷ 要挪多少少了 0.06（−0.19–0）；planner 比 round 1 更近的案例 55 %（46–64 %）。

**三个例子**（a 图）。主要的团要挪 10–40 微米、规划程序那一组算数并且配上了的 38 个案例，按"规划程序的旋钮算完还差多少 ÷ 要挪多少"从小到大排，取第 10、50、90 百分位。例子是按这条规则取的，不是挑好看的。

| | 案例 | 要挪 | 规划程序的旋钮算完还差（模型认为还差） | 原来的旋钮 | 规划程序的旋钮 |
|---|---|---|---|---|---|
| planner close | 种子 399 第 13 步 | 11 微米 | 3 微米（1.4） | 1.80 MHz，24 kPa | 2.10 MHz，30 kPa |
| typical | 种子 167 第 4 步 | 12 微米 | 7 微米（4.3） | 2.35 MHz，21 kPa | 2.20 MHz，21 kPa |
| planner far | 种子 335 第 20 步 | 38 微米 | 39 微米（38.7） | 0.40 MHz，9 kPa | 1.65 MHz，30 kPa |

每个例子上面两格是这一步结束时相机画面的一小块：左 = 原来的旋钮（目标就是这样来的），右 = 规划程序的旋钮交给仿真器算出来的。深灰虚线 = 这一步开始时的轮廓，绿 = 目标，蓝 = 仿真器照规划程序的旋钮算出来的团，橙色椭圆 = 模型认为会得到的团；箭头从团原来的中心出发，绿 = 该挪的，蓝 = 实际挪的。下面两格是这两组旋钮。第三个例子里，规划程序交出的那一组，模型自己也认为这个团几乎不会动（认为还差 38.7 微米）。

**其余几格。** b：主要的团还差多少 ÷ 要挪多少，每组旋钮的中位数、中间一半的案例（粗条）、第 10–90 百分位（细线）。c：比不动更近的案例占几成（实心 = 主要的团，空心方块 = 所有的团）。d：个数比目标多（朝上三角）、比目标少（朝下三角）的案例。e：规划程序的旋钮，模型认为还差多少对仿真器算出来还差多少。f：规划程序的旋钮，主要的团走了该挪的几成，按要挪多远排开。g：原来的旋钮在随便抽的候选里排在前百分之几。

**一个案例上的四组旋钮，和一个多出团的案例**（`fig_planner_case`）。a：上面 typical 那个案例（种子 167 第 4 步）。四行是四组旋钮，四列是四个团（第一列是主要的团），每格是这一步结束时相机画面的一小块，颜色同上；格子上面写这个团要挪多远，下面写照这一行的旋钮算完还差多少。

| 旋钮 | 主要的团（要挪 11.8 微米）还差 | 另外三个团（要挪 4.3、5.4、4.1 微米）还差 | 所有的团一起的分 |
|---|---|---|---|
| 不动 | 11.8 | 4.3、5.4、4.1 | 2.21 |
| random | 10.8 | 4.0、5.0、9.4 | 2.85 |
| round 1 | 10.1 | 3.1、4.6、4.3 | 2.05 |
| planner | 6.8 | 3.2、6.5、0.6 | 1.69 |
| original | 0.0 | 0.0、0.0、0.0 | 0.00 |

b：规划程序的旋钮在仿真器里多出团的 25 个案例，按模型 8 个格子的把握加起来排，取正中间的一个（种子 407 第 6 步）。目标是 4 个团，仿真器算出来 5 个：大团掉下来一小块。模型 8 个格子的把握从大到小是 1.00、1.00、0.99、0.99、0.29、0.09、0.05、0.04：第五个格子有 29 % 的把握，不到一半，打分时没有数它，这个候选就没有因为"多一个团"被扣分。

**不算数的案例。** planner 1 个，round 1 和 random 各 2 个：种子 487 的第 1 步在三组里起点都对不上；另有一个案例 round 1 和 random 那两组没算完。

**用时**（笔记本）。挑旋钮：123 个案例 205 秒。仿真器：492 次，一次同时算 5 个，共 25 分 45 秒；每次约 16 秒的计算量，其中仿真这一步 3.5 秒（中位数，5 个同时算时），其余是重画这一步之前的画面（最多 95 张）和跟踪。每个进程最多占 1.0 GB 内存。

### 四个团离得远，是不是"所有的团一起"不好的原因（`model/neighbours.py`、`figures/spacing.py`；图 `fig_clump_spacing`，数在 `CLUMP_SPACING.json`）

"最近的邻居" = 交给模型的 4 个团里离这个团最近的另一个，量中心到中心。在 1258 条测试样本上：

- **团确实离得远。** 到最近邻居的距离中位数 412 微米（第 5–95 百分位 114–944），团自己的长中位数 45 微米，折下来是自己的长的 9.3 倍（2.6–26.7 倍）；不到 3 倍的只占 6 %（b 图）。a 图是"4 个团各自到最近邻居的距离的平均"排在正中间的那条样本的真实画面（种子 135 第 17 步，画面里一共 17 个团，蓝色轮廓是交给模型的 4 个）。
- **模型答一个团的时候几乎不看别的团。** 留下一个团和这一步的旋钮不动，把另外三个团换成另一条测试样本里的三个团（换来的团离留下的团至少 100 微米），看模型给留下的这个团的答案变多少。14147 次里，答案的位置变了 0.34 微米（中位数；中间一半 0.15–0.93，76 % 不到 1 微米），而模型说这个团一步挪 1.48 微米（中间一半 0.48–4.6）（d 图）。
- **离得近的团模型并没有答得更好。** 只是挪动的团按到最近邻居的距离分成个数相同的三组（33–323、323–527、527–1446 微米），模型说的挪动方向对了几成是 0.65（0.60–0.70）、0.67（0.62–0.73）、0.62（0.58–0.66）（c 图；1 = 全对，0 = 瞎猜）。
- **规划程序的结果也不随离得远近变差。** 123 个案例按"4 个团各自到最近邻居的距离的平均"分三组（161–386、386–512、512–785 微米），规划程序的旋钮所有的团一起比不动更近的案例占 46 %（33–60 %）、35 %（21–51 %）、61 %（42–76 %）（e 图）。三组的范围互相搭界，分不出高低；离得最远的那组没有更差。
- **量出来和结果有关的是该挪多少。** 只是挪动的团按真实挪了多远分五档（f 图），模型答的位置比"猜它不动"更接近真实位置的团占：

| 真实挪了 | 占全部的团 | 模型比不动更近的占 |
|---|---|---|
| 不到 2 微米 | 50 % | 55 %（52–58 %） |
| 2–5 微米 | 24 % | 80 %（77–83 %） |
| 5–10 微米 | 12 % | 87 %（83–90 %） |
| 10–30 微米 | 10 % | 89 %（85–93 %） |
| 30 微米以上 | 4 % | 76 %（69–82 %） |

所以：团离得远是事实，模型的图网络那一层（团和团之间传话）也确实没起多少作用；但是"所有的团一起不比不动好"没有随离得远近变化。量出来的是另外两件事：主要的团之外的团只该挪 3.3 微米，在模型勉强分得清的那一档上；规划程序挑出来的旋钮又被模型看得偏好（上一小节）。

没有做的：团和团之间在仿真器里到底有多大影响（把别的团拿掉重算同一步）没有量。第 13 节量过的是：只按团自己所在位置的声场猜它往哪边挪，0.1–0.3 MHz 那一段猜对 95 %，1.0–2.75 MHz 那一段猜对 94 %。

### 目标只看主要的团、图网络改成一个中心节点：几项依据（`figures/centre.py`、`model/wiring.py`；图 `figures/20261209_centre_node/fig_centre_node`，数在 `CENTRE_NODE.json`）

想法是：同一个声场里同时管几个不同的团很难，所以目标只看主要的团，图网络也改成以主要的团为中心节点。a、b 两格把两种连法画在 typical 那个案例（种子 167 第 4 步）这一步开始时的真实画面上：a 是现在的连法，交给模型的 4 个团两两相连（6 条）；b 是中心节点的连法，只有主要的团和另外三个团相连（3 条，是 a 里那 6 条的一部分）。

- **同一步里几个团往哪边走**（d 图；整批样本里只是挪动、都挪了超过 1 微米的两个团，真实挪动方向的夹角余弦的平均，1 = 总是同一个方向，0 = 互不相干）。0.1–0.3 MHz：0.55（0.52–0.59），两个团往同一边走的占 81 %（79–83 %；3334 对）。0.35–0.95 MHz：0.05（0.03–0.07），同一边的占 53 %（5820 对）。1.0–2.75 MHz：0.00（−0.01–0.02），同一边的占 50 %（13525 对）。低音调下几个团一起走，没法让它们各去各的地方；往上各走各的，互不相干。
- **第一次测试里主要的团和其余的团**（e 图）。规划程序的旋钮，主要的团比"猜它不动"更接近目标的案例占 73 %（66–81 %），主要的团之外的团占 38 %（33–43 %）；随便抽的一组是 47 % 和 28 %。
- **模型答一个团的时候，邻居是真是假几乎不影响**（c 图；默认设置的 3 次训练）。同样那些团、同样的旋钮，把另外三个团换成别的测试样本里的团（约 6700 次，都是只是挪动、真实挪了超过 1 微米的团）：模型说的挪动方向对了几成从 0.644、0.650、0.652 变成 0.631、0.643、0.638，差 −0.013、−0.007、−0.014（三次各自的范围合起来 −0.023 到 +0.001）；位置差的中位数从 1.32–1.35 微米变成 1.39–1.41 微米。
- **中心节点的连法给不了主要的团更多东西。** 主要的团从另外三个团听到的话，第一轮和现在一模一样；第二轮只少了"另外三个团互相听到的"。按上一条，现在这些话里关于邻居的内容只值 0.01。
- **连线那一层网络本身是在用的**（`wiring.py`）。把每条连线上传的话换成全部测试样本、全部连线上的话的平均（这样连团自己和旋钮的内容也一起抹掉了），方向对了几成从 0.650、0.656、0.657 掉到 0.565、0.593、0.576（差 −0.085、−0.062、−0.081，范围 −0.110 到 −0.046），位置差的中位数从 1.37–1.40 变成 1.51–1.55 微米。和上一条放在一起，我的读法是：这一层被网络拿来把"团自己 + 旋钮"多算了一遍，用的不是邻居的内容。这里没有直接把话换成 0：训练时每个团几乎总有邻居（9839 条样本里 9633 条是 4 个团，没有只有 1 个团的），"什么都没听到"是网络没见过的输入，量出来的就不只是连线的用处。

上面几条说的是"同样这 4 个离得很远的团，线怎么连"：怎么连都拿不到东西。邻居该选谁是另一回事，下面量的是这一件。

**邻居该是近处的团，不是画面里最大的那几个**（`figures/nearby.py`；图 `fig_nearby_clumps`，数在 `NEARBY_CLUMPS.json`；整批 509 条运行里 39121 个"交给模型的团 × 一步"）。"隔多远"量边到边：中心距减去两个团的等效半径。

- **近处有团，只是没交给模型**（b 图）。到最近的另一个交给模型的团，中心距中位数 404 微米（自己的长的 9.3 倍）；到最近的没交给模型的团是 191 微米（4.3 倍），边到边隔 160 微米（中位数）。边到边 80 微米以内有一个没交给模型的团的占 25 %，40 微米以内的占 11 %。
- **近处的团会并进来，而且很常见**（a、c 图）。一步里并进来了没交给模型的团的占 5.6 %（5.2–5.9 %）；按样本算是 17 %，交给模型的 4 个团之间互相合并的样本只有 2.4 %。隔得越近越容易并：不到 10 微米的一步里并进来的占 52 %（48–56 %），10–20 微米 39 %，20–40 微米 21 %，40–80 微米 9 %，80–160 微米 3 %，160 微米以上 0.6 %。并进来的事里，82 % 开始时那个小团就在 80 微米以内，95 % 在 160 微米以内。只按"隔得近"排，把会并进来的排在前面的本事是 0.88（1 = 全排在前面，0.5 = 瞎猜）。a 图是按规则取的一个例子（种子 135 第 19 步，1.0 MHz）：开始时隔 22 微米，最近的另一个交给模型的团在 593 微米外；一步以后并成一个，面积从 1072 变成 1387 平方微米。
- **近的两个团互相有作用，远的没有**（d 图；一步头尾都在的两个团，中心距变小的占几成，0.5 = 互不相干）。0.1–0.3 MHz：隔不到 40 微米的 81–84 % 互相靠拢，40–80 微米 73 %，80–160 微米 60 %，160–400 微米 52 %。1.0–2.75 MHz：10–80 微米 68–74 %，80–160 微米 62 %，160–400 微米 54 %（不到 10 微米的是 50 %，355 对）。0.35–0.95 MHz 是互相推开：不到 10 微米的只有 16 % 靠拢，10–20 微米 27 %，20–40 微米 44 %，40 微米以上回到 49–52 %。所以作用的范围大约到 160 微米；交给模型的 4 个团互相隔 404 微米，在这个范围之外。
- **模型看不到近处的小团，这种时候答不出来**（e 图；3 次训练）。并进来了没交给模型的团的那些团（230 个），模型答的面积差 0.21–0.23（|ln(答的 ÷ 真实的)| 的平均），"猜它不动"是 0.23，模型没有比不动好；其余的团（约 4700 个）模型 0.080–0.083，不动 0.087。
- **取多少个邻居、留多少个格子。** 一个团边到边 160 微米以内别的团的个数：中位数 1 个，第 95 百分位 3 个，不超过 3 个的占 96 %。一个团一步以后变成的团数：不超过 3 个的占 99.9 %，不超过 4 个的占 99.99 %。

按这几条，把交给模型的团改成"主要的团 + 离它最近的几个团（不论大小）"、按中心节点的连法重新取样本、重新训练，做了，见第 15 节。规划程序的打分只看主要的团，还没有试。

### 这次测试的范围

- 只测了"只是挪动"的目标，只走一步，挑完就照做，不看结果再改。
- 模型只用了种子 0 那一次训练；规划程序的设置没有调过，随机数种子只用了一个。
- 目标离此刻只有随机的一步那么远：主要的团 9.9 微米，其余的团 3.3 微米，和模型答一步的位置差是同一个量级。
- 同一批案例上接"主要的团 + 近邻"的模型、只给主要的团打分的重做，在第 17 节。

## 15. "主要的团 + 近邻"的模型（2026-12-09，笔记本）

第 14 节量出来：画面里最大的 4 个团互相隔 404 微米，谁也影响不到谁；会并进来、会互相拉扯的是近处的团（多半是没交给模型的小团），作用的范围大约 160 微米。这一版换了交给模型的团和图网络的连法，别的都照第 13 节的默认设置（网络各段的大小、"一对团差多少"的算法、训练的数、练习题做 8 万次、挪动项）。设置在 `configs/model_main_clump.json`；`configs/model.json` 和第 13 节的模型没有动，两种模型用同一套程序，由配置的 `data` 一块区分。

**结论。**

1. 程序跑通了：重新取样本、训练 3 次、检验、和原来的模型在同样的团上对比。
2. 挪动没有变差：方向对了几成 0.64 / 0.65 / 0.66（原来 0.65 / 0.65 / 0.65），位置差的中位数 1.8–1.9 微米（原来 1.8–1.9，猜它不动 2.8）。
3. "近处的小团并进来"仍然没有答出来。新模型看得到那个小团了，但它答的面积没有跟着变大：按"答的面积变大了多少"排，把真并进来的排在前面的本事是 0.48–0.50（瞎猜是 0.5；只按"离最近的团多远"排是 0.89）。面积差比"猜它不动"小了 0.013–0.027，可是在没有并的题上也小了这么多（0.014–0.016），所以这点好处不是因为看出了要并。
4. 原因（我的判断，依据在下面）：并进来是"也许"的事，隔得最近的那一档也只有不到一半的时候会并；模型给面积只答一个数，误差算的是差多少的绝对值，这时误差最小的答法就是答最常见的结果——没并。裂开有"把握"这个出口（每个格子有没有团），所以裂开按把握排得出来（0.89–0.90）；并进来没有这样的出口。第 16 节加了这个出口，并进来就答出来了。
5. 别的没有变差：裂开按把握排 0.89–0.90（原来 0.89–0.90）；没有并进四个最大之外的团的那些题，面积差 0.076–0.080（原来 0.081–0.084，猜它不动 0.090–0.094）。
6. 图网络的连线是通的，但几乎没起作用：把三个近邻换成别的样本里的，模型给主要的团的答案只挪开 0.2 微米（它自己说一步挪 1.5 微米），面积只变 0.4–0.5 %；把最近的近邻从 320 微米挪到 5 微米，答的面积只大 0.4–0.6 %（相机看到的是大 14 %）。模型的答案几乎全由主要的团自己和旋钮决定。第 16 节加了出口以后连线用起来了。
7. 裂开和近邻。主要的团裂开占 5.6 %，分两种：自己裂开（变成的团里只有它自己的泡）4.6 %，跟最近的近邻隔多远没有关系；裂开并且有一块和别的团混在一起 1.0 %，只在近邻近的时候出现。两种裂开模型按把握都排得出来（0.88–0.90、0.92–0.94），把近邻换掉以后一样排得出来，所以它不是靠近邻看出来的。裂开有出口，连线也没有因此用起来。

### 和第 13 节的模型哪里不一样

| | 第 13 节的模型 | 这一版 |
|---|---|---|
| 一条样本 | 一步 | 一步里的一个主要的团（面积最大的 4 个各当一次） |
| 交给模型的团 | 画面里最大的 4 个 | 主要的团 + 离它最近的 3 个团，不论大小 |
| 图网络的连线 | 4 个团两两相连（6 条） | 只有主要的团和每个近邻之间有连线（3 条；主要的团是中心节点） |
| 要答的 | 这 4 个团变成的团，8 个格子 | 主要的团变成的团，4 个格子 |
| 每个格子的答案 | 先指出由哪个团变来，答案 = 被指的团的数 + 改动量 | 答案 = 主要的团的数 + 改动量（不用指） |
| "猜它不动" | 4 个团都原样 | 主要的团原样 |
| 连着算两步 | 后一条样本的 4 个团正好是前一条结束时最大的几个 | 前一条的主要的团变成的最大的那个团，下一步又被取作主要的团（训练样本里连得上的 25447 条，占 87 %）。第二步的起点 = 模型答的主要的团 + 下一步真实的近邻（近邻里有这一步从主要的团裂出来的团时，也用模型答的） |

格子读笔记那一段没有变：4 个格子把 4 个团的笔记都看 2 遍。可调的数 104.8 万个。

**取的三个数**（`configs/generator.json` 的 `main_clump_samples`；依据是第 14 节量的）：每一步取面积最大的 4 个团各当一次主要的团（和原来交给模型的是同样那些团，两种模型才能在同样的团上比）；近邻取 3 个（一个团边到边 160 微米以内别的团不超过 3 个的占 96 %）；留 4 个格子（一个团一步以后变成不超过 4 个团的占 99.99 %）。

### 样本（`generate retake`；`data/20261208_group_16_clumps_2000/dataset_main_clump.npz`）

从第 12 节那一批跑完的运行重新取，不重跑仿真（3.9 秒）：每张画面里每个粒子落在哪个团的轮廓里，用存下来的粒子位置和轮廓重新定。509 条运行 39121 条样本；按运行的划分和第 13 节相同：训练 29172、验证 4970、测试 4979 条。

- 交给模型的团：4 个都有的 38532 条，只有 3 个的 531 条，只有 2 个的 58 条。
- 近邻有多近（边到边）：最近的那个 143 微米（中位数；5–95 %：20–540 微米），在 160 微米以内的占 55 %；第二近 260 微米，第三近 349 微米。交给模型的近邻里，71 % 是原来没交给模型的团。
- 一步里发生的事：主要的团裂开 5.5 %；并进了近邻 6.2 %；并进了没交给模型的团 0.2 %（原来的取法是 5.6 %）；主要的团找不到了 34 条。
- 主要的团变成 1、2、3、4 个团的样本 36919、1795、315、58 条；多于 4 个、格子装不下的 12 条。

**核对。** 取 15 条运行，用同一套"重新定粒子落在哪个团里"的办法按原来的取法再取一遍，和当时存下的样本逐个数相同。整批里每条新样本的主要的团和原样本里的那个团逐个数相同，旋钮也相同。程序改完以后，对默认设置种子 0 那个模型重跑检验，`CHECK.json` 和 `PREDICTIONS.npz` 和原来存的完全一样：第 13 节的模型没有被这次改动碰到。

### 训练

练习题按新样本重新出（`data/20261209_practice_main_clump/`，202 秒）。3 次训练（种子 0、1、2；`models/20261209_main_clump/main_clump_seed0`–`2`）同时跑，每次 4 线程：各 85 分钟，其中只做练习题那一段 52 分钟，过 60 遍 32 分钟（样本是原来的 4 倍）。留下的是第 28、18、18 遍。

### 和原来的模型在同样的团上比（`figures/main_clump.py`；图 `figures/20261209_main_clump/fig_main_clump_model`，数在 `MAIN_CLUMP_MODEL.json`）

**怎么比。** 一道题 = 测试运行里一个主要的团在一步以后变成的一个团。只比两种模型都配上了答案的题（4911–4916 道，来自 64 条测试运行）；"猜它不动" = 主要的团原样。原来的模型用默认设置的 3 次训练（`models/20261208_variants/practice80k_move_term_seed0`–`2`），第 k 次和第 k 次比。括号里是把测试运行整条重抽得到的 95 % 范围。下表每格三个数是三次训练。

| | 原来的模型 | 主要的团 + 近邻 | 猜它不动 |
|---|---|---|---|
| 只是挪动、真实挪了超过 1 微米的团（约 3180 道）：方向对了几成 | 0.649 / 0.652 / 0.650 | 0.637 / 0.646 / 0.662 | — |
| 位置差的中位数（微米） | 1.86 / 1.84 / 1.83 | 1.89 / 1.82 / 1.87 | 2.76 |
| 面积差，并进来了四个最大之外的团的题（216–223 道） | 0.211 / 0.213 / 0.241 | 0.206 / 0.214 / 0.209 | 0.225 / 0.227 / 0.237 |
| 面积差，其余的题（约 4690 道） | 0.083 / 0.081 / 0.084 | 0.080 / 0.076 / 0.078 | 0.094 / 0.090 / 0.094 |
| "会并进别的团"排得出来吗（主要的团没有裂开的约 4630 道，其中并了的 229–236 道） | 0.50 / 0.45 / 0.49 | 0.48 / 0.48 / 0.50 | 只按离最近的团多远排：0.89 |
| "会裂开"排得出来吗（4979 条测试样本，裂开的 270 条） | 0.890 / 0.895 / 0.885 | 0.902 / 0.894 / 0.891 | — |

面积差 = |ln(答的 ÷ 真实的)| 的平均。排得出来吗 = 排序的本事（1 = 真发生的全排在前面，0.5 = 瞎猜）："会并"按模型答的面积比原来大了多少排；"会裂开"按模型说的由这个团变来的团数排（新模型是 4 个格子的把握相加，原来的模型是每个格子的把握 × 它指着这个团的成数再相加）。

- **方向没有变差**（c 图）。同一道题上新的减原来的：−0.012（−0.028 到 0.005）、−0.006（−0.021 到 0.011）、+0.012（0.001 到 0.028）；两次的范围包含 0，一次是新模型略高。
- **并进来了四个最大之外的团的题，面积差比"猜它不动"小，但小得和别的题一样多**（d 图）。同一道题上新模型减不动：−0.019（−0.036 到 −0.007）、−0.013（−0.026 到 −0.002）、−0.027（−0.043 到 −0.011）；其余的题上是 −0.014、−0.014、−0.016。新模型减原来的模型：−0.005、+0.001、−0.031（只有第三次的范围不包含 0）。
- **面积会不会变大，模型没有跟着"离得近"答**（e 图；主要的团没有裂开的题，按开始时离最近的团多远分档，面积比原来大了 10 % 以上的题占几成）。相机看到的：隔不到 10 微米的 46–47 %（46–47 道题；范围 32–64 %），10–20 微米 29 %，20–40 微米 14 %，40–80 微米 15 %，80 微米以上 10 %。新模型答的：不到 10 微米的 9 %、9 %、15 %，10–20 微米 2–5 %，别的档 5–7 %；原来的模型 9–15 %、6–7 %、4–9 %。相机看到的随着离得近升到四成多，模型答"变大了"的在哪一档都只有一成上下。
- **一个例子**（a、b 图；按规则取的，不是挑的：并进来了四个最大之外的一个小团、主要的团没有裂开、开始时隔 10–40 微米的 105 道题，按隔多远排，取正中间那道）。种子 215 第 20 步，1.5 MHz：主要的团是画面里最大的那个，旁边 21 微米处有一个小团，另外两个近邻在 264 和 549 微米外（连线伸出画面）。一步以后小团并了进来，面积从 1845 变成 2054 平方微米；原来的模型答 1836，新模型答 1787。

**为什么看得到还是答不出**（查的是现有的答卷，没有另外训练）。主要的团没有裂开的题里，并进来的占几成：开始时隔不到 10 微米的 48–49 %（46–47 道），10–20 微米 40 %，20–40 微米 17 %，40–80 微米 8 %，80–160 微米 2 %，160 微米以上 0.4 %。哪一档都不到一半，所以每一档里最常见的结果都是"没并"：真实面积变化的中位数（ln 比值），不到 10 微米那一档是 +0.03 到 +0.05，10–20 微米 +0.004，再远是 −0.009 到 −0.003；新模型答的中位数各档都在 −0.015 到 +0.009 之间。"一对团差多少"里面积那一项是对数之差的绝对值，让它最小的答法是答中位数；模型答的正是中位数。我的判断是：缺的不是输入，是一个能说"几成把握会并"的出口。

### 图网络起没起作用（`model/neighbour_use.py`、`figures/neighbour_use.py`；图 `figures/20261209_main_clump/fig_neighbour_use`、`fig_neighbour_split`，数在 `NEIGHBOUR_USE.json`）

不重新训练，主要的团和旋钮都不动，只改交给模型的近邻，看它给主要的团的答案（4 个格子里把握最高的那个）变不变。前三条用的是 4 个团都在、主要的团一步以后还是一个团的测试样本（4590 条）；第四条说裂开，主要的团裂没裂开都算（4864 条）。3 次训练各做一遍。

- **把三个近邻换掉**（d、e、f 图）。换成另一条测试样本里的三个近邻，摆在主要的团周围同样的相对位置上（4584 条换成了）。模型答的位置挪开 0.24、0.20、0.23 微米（中位数），它自己说这个团一步挪 1.5、1.4、1.5 微米；答的面积变了 0.4–0.5 %。最近的近邻原来隔不到 40 微米的样本，答案挪开 0.18–0.23 微米，和隔 160 微米以上的（0.21–0.26 微米）差不多。方向对了几成从 0.626、0.636、0.654 变成 0.623、0.629、0.653：差 −0.003（−0.010 到 0.004）、−0.007（−0.012 到 −0.001）、−0.002（−0.008 到 0.004）。并进了近邻的那些样本（247 条），面积差从 0.294、0.302、0.295 变成 0.303、0.307、0.298：差 +0.008（0.004 到 0.013）、+0.005（0.001 到 0.009）、+0.003（−0.001 到 0.007）；其余的样本没有变（0.063–0.067）。
- **把最近的近邻挪近、挪远**（a、b、c 图）。沿它原来的方向挪到和主要的团边到边隔 5、15、30、60、120、320 微米（各落在六档里），另外两个近邻不动。模型答"面积大了 10 % 以上"的样本，六个距离上都是 5–6 %；相机看到的是从隔不到 10 微米的 47 % 降到 160 微米以上的 10 %。模型答的面积的平均值，近邻在 5 微米时比在 320 微米时大 0.4–0.6 %，方向是对的；相机看到的是大 14 %。模型答的"朝最近的近邻那边挪了多少"在六个距离上都在 −0.08 到 +0.17 微米之间；相机看到的是隔不到 10 微米时 5.1 微米（3.4–8.3），10–20 微米 3.3 微米，再远 0.5–2.2 微米。a 图把这几个位置画在一条真实样本上（种子 7 第 19 步，1.45 MHz；主要的团是画面里最大的、最近的近邻原来隔 10–40 微米的 99 条样本里，按隔多远排在正中间的一条）。
- **没有并的时候，近邻对挪动的真实影响本来就小。** 没有并的样本里，主要的团朝最近的近邻那边挪的占 61–71 %（隔 80 微米以内的四档；160 微米以上是 51 %），挪的量中位数 0.2–0.4 微米。模型答的是 46–63 %，中位数 −0.05 到 +0.08 微米。
- **裂开和近邻**（`fig_neighbour_split`）。裂开有出口：4 个格子各有一个把握，加起来就是模型说的"会变成几个团"。先看相机看到的（整批 4 个团都在的样本，38532 条）。主要的团裂开占 5.6 %（2149 条），分两种：**自己裂开**，变成的团里只有它自己的泡，4.6 %（1776 条）；**裂开并且有一块和别的团混在一起**，变成的某个团里还有别的团的泡，1.0 %（373 条）。作个对比，泡和别的团混在一起的样本一共 6.3 %（2436 条），其余的 5.4 % 是没裂、整个并在一起。
  - 在容易裂的音调里（0.6–1.45 MHz，12456 条；a 图），最近的近邻隔不到 10 微米时裂开占 22 %（17–29 %，182 条），隔 160 微米以上是 12 %（11–14 %）。多出来的全是第二种：它从 15 %（10–22 %）降到 12 %、7 %、5 %、1.6 %、0.2 %。第一种在近的三档里反而少（7 %，远处 12 %），这是因为近处有一半的样本和近邻混在一起、归到了别处；只看没有和别的团混在一起的样本，自己裂开的在六档里是 14 %、12 %、9 %、12 %、12 %、12 %，不随远近变。
  - 模型这边（c 图；测试样本，自己裂开 228 条，裂开并混在一起 39 条，各自和没裂开的样本比）。按模型说的团数排：自己裂开 0.898、0.885、0.884，近邻换掉以后 0.888、0.886、0.883；裂开并混在一起 0.916、0.939、0.924，近邻换掉以后 0.918、0.931、0.937。只按"离最近的近邻多远"排：自己裂开 0.43（0.40–0.48），裂开并混在一起 0.79（0.73–0.85）。近邻换掉，模型说的团数只变 0.002–0.003（中位数）。把最近的近邻从 320 微米挪到 5 微米（b 图），模型说的"多变出几个团"从 0.078、0.064、0.088 变成 0.068、0.060、0.079，几乎是平的。
  - 所以：自己裂开由音调和团自己决定，近邻帮不上忙，模型不看近邻就排得出来，这是对的。裂开并混在一起要有近的近邻才会出现，模型也排得出来，但它靠的是"这个团在这个音调下容易裂"，不是靠看到了近邻。
  - 没有分清的：近邻近的时候裂得多（22 % 对 12 %）是一起出现，不能说成是近邻造成的。最近的近邻隔不到 10 微米的主要的团里，36 %（32–41 %）是上一步刚裂出来的碎块（10–20 微米 30 %，160 微米以上 0.2 %），旁边那个近邻多半就是同一次裂出来的另一块。把近邻拿掉重新模拟一遍才分得清，没有做。

**结论。** 连线是通的：换邻居、挪邻居，答案确实跟着变，面积变的方向也对。但作用很小：位置上 0.2 微米，面积上不到 1 %，面积的反应是真实影响的二十几分之一，挪动上看不出反应。模型给主要的团的答案几乎全由它自己和旋钮决定。我的判断是原因有三头。一，近邻带来的大变化是泡混到一起：整个并进来（5.4 % 的样本），或者裂开时有一块并过去（1.0 %）；哪一块收了近邻的泡、面积大了多少，没有出口可答（上一小节）。二，裂开有出口，但占大头的"自己裂开"和近邻无关，"裂开并混在一起"只有 1 %，模型不看近邻已经排到 0.92–0.94，这个出口没有逼它去用连线。三，不混的时候近邻的真实影响只有零点几微米，比模型答位置的误差（1.8–1.9 微米）小得多。训练的误差里没有哪一项逼它去用连线。

### 新模型在自己那套样本上的检验（`check.py`；64 条测试运行，4979 条样本；每格三个数是三次训练）

这里的尺子和第 13 节的表不一样：一条样本只有一个主要的团，"猜它不动"只把它原样当答案，个数也只数它变成的团。

| | 模型 | 猜它不动 |
|---|---|---|
| 个数答对的样本 | 92.9 % / 93.3 % / 92.9 % | 94.4 % |
| 位置差的中位数（微米） | 1.88 / 1.82 / 1.86 | 2.74 / 2.76 / 2.73 |
| 一对团差多少（七项相加） | 0.608 / 0.615 / 0.621 | 0.723 / 0.732 / 0.736 |
| 连着两步以后位置差的中位数（微米） | 4.05 / 4.00 / 3.86 | 5.68 / 5.73 / 5.66 |

- 方向按音调分三段（0.1–0.3、0.35–0.95、1.0–2.75 MHz）：0.83 / 0.64 / 0.60、0.84 / 0.60 / 0.63、0.85 / 0.64 / 0.64。模型说的挪动中位数 1.3–1.5 微米，真实 2.3 微米。
- 个数答对的样本比"猜它不动"少 1.1–1.6 个百分点（三次的范围都不包含 0），和第 13 节的模型一样。
- 裂开：真裂开的样本占 5.4 %；用"把握过半才算说中"来量只说中 6 %、1.5 %、6 %（误报 0.1–0.4 %），这把尺子把模型量低了（第 13 节说过原因）；按把握排是上表的 0.89–0.90。
- 练习题：测试样本里每个团所在位置，方向答对 0.79 / 0.79 / 0.80。

### "近邻的泡混进来"的标签长什么样（`figures/mix_in.py`；图 `figures/20261209_main_clump/fig_mix_in`，数在 `MIX_IN.json`）

第 16 节加的出口是每个近邻一个把握："它的泡会不会混进主要的团变成的团里"。这里量的是它的标准答案（标签）在已有样本里长什么样，不用模型。标签不用重新模拟：一步以后，由主要的团变来的团里有原来在这个近邻里的泡（`after_from` > 0）就记"混进来了"。整个并进来、裂开时有一块并过去都算。

- **多不多。** 39121 条样本里有 116716 个近邻，混进来的 2873 个（2.5 %）：最近的近邻 5.8 %，第二近的 1.2 %，第三近的 0.4 %。一步里没有近邻混进来的样本 36689 条，一个的 2062 条，两个的 299 条，三个的 71 条。
- **随远近和音调怎么变**（d 图）。按近邻和主要的团边到边隔多远分六档：50 %（46–54 %）、39 %、20 %、7.6 %、2.2 %、0.2 %。同一档里音调不同差得多：隔 40–80 微米时，0.1–0.55 MHz 是 17 %（15–19 %），0.6–1.45 MHz 是 9.7 %，1.5–2.75 MHz 是 2.6 %（2.1–3.2 %）；隔 20–40 微米时是 32 %、24 %、13 %。只按"隔多远"排，把混进来的近邻排在前面的本事是 0.927（0.921–0.934）；测试运行里是 0.931（14800 个近邻，混进来的 322 个）。出口要比这个数高，才算用上了旋钮（第 16 节：0.955–0.963）。
- **混进来以后面积变成多少**（e 图）。只有一个近邻混进来、主要的团变成一个团的样本 1729 条：一步以后的面积是主要的团原来的 1.18 倍（中位数；中间一半在 1.02–1.45 倍），是两个团原来面积之和的 0.89 倍（0.79–1.01 倍）。没有近邻混进来的样本（34850 条）是 0.995 倍（0.957–1.012 倍）。所以混进来以后的面积不是简单相加，要看那个近邻有多大才答得出来。
- a、b 图是一条真实样本（种子 496 第 6 步，0.55 MHz；最近的近邻隔 35 微米、面积 506 平方微米，主要的团从 888 变成 988 平方微米；27 条候选里按面积变大了多少排在正中间的一条）。c 图是出口加在网络里的位置。

### 还没有做的

- 并进来在这一版里没有答出来（上面的结论 3、4）；给每个近邻加出口的做法和结果在第 16 节。
- 近邻是不是让主要的团更容易裂开，没有分清（上面"裂开和近邻"的最后一条）：把近邻拿掉重新模拟，没有做。
- 规划程序接上这一版、打分只看主要的团的测试在第 17 节。
- 默认设置没有换：`configs/model.json` 仍是第 13 节的模型。

## 16. 给每个近邻加"会不会混进来"的出口（2026-12-09，笔记本）

第 15 节的模型看得到近邻，却答不出"近邻并进来以后主要的团变大"：并进来是"也许"的事，而面积只让它答一个数。这一版给每个近邻加一个出口，让模型先说"几成把握这个近邻的泡会混进主要的团变成的团里"，再让"混进来了没有"回过头来影响给主要的团的答案。设置在 `configs/model_mix_in.json`，和 `configs/model_main_clump.json` 只差 `mix_in` 一块；样本、练习题、别的设置都和第 15 节相同。第 15 节的 3 个模型没有动，在这里当对照（下面叫"没有出口的模型"）。

**结论。**

1. 程序跑通了：训练 3 次、检验、换近邻挪近邻、和没有出口的模型在同样的测试样本上对比。训练前定的五条验收都过了（把握比"只看隔多远"排得好；知道真相时面积答得出来；近邻换掉、挪动以后把握和面积跟着变；方向和裂开没有变差；不知道真相时按把握加权也比没有出口的模型好）。
2. **把握是准的，而且比"只看隔多远"强。** 测试运行里有 14800 个近邻，混进来的 322 个。按模型的把握排，把真混进来的排在前面的本事是 0.963 / 0.961 / 0.955；只按"隔多远"排是 0.931。三次训练都高出 0.02–0.03，范围不包含 0。把握随远近、随音调的起落和相机看到的一致。
3. **知道近邻混进来了，面积就答得出来；不知道时也比原来好。** 有近邻混进来的题（247 道）面积差：没有出口的模型 0.29–0.30（猜它不动 0.31）；带出口的模型，告诉它真相时 0.13–0.14，不告诉它、按把握加权 0.19–0.22，不告诉它、自己判断 0.22–0.25。三种答法都比没有出口的模型好，范围都不包含 0。
4. **图网络的连线用起来了。** 把握是靠连线得来的：把连线上传的话换成不带任何近邻内容的平均，把握的排序从 0.96 掉到 0.72–0.76，而且不再随远近变。把最近的近邻从 320 微米挪到 5 微米，模型说的把握从 0.1–0.2 % 升到 41–52 %（相机看到的是 0.4 % 到 50 %），它答的面积大了 13 %、19 %、13 %（相机看到的是 14 %；没有出口的模型只大 0.4–0.6 %）。把近邻换成别的样本里的，把握跟着换来的近邻走。
5. 别的没有变差：方向对了几成 0.66 / 0.65 / 0.66（没有出口 0.64 / 0.65 / 0.66），裂开按把握排 0.89 / 0.90 / 0.89（没有出口 0.90 / 0.89 / 0.89）。
6. 不足有三处。隔不到 20 微米的近邻，把握比相机看到的低（36–44 % 对 50 %，24–32 % 对 38 %）。让模型自己判断（把握过半才算混进来）时，没有近邻混进来的题面积差大了 0.001–0.004（两次训练的范围不包含 0），因为把握过半的近邻里只有一半真混进来了；按把握加权没有这个代价，所以用的时候应当按把握加权。知道真相时，有近邻混进来的题面积差（0.13–0.14）仍是其余题（0.062–0.064）的两倍。

### 加了什么

| | |
|---|---|
| 标准答案 | 不用重新模拟。一步以后，由主要的团变来的团里有原来在这个近邻里的泡（样本里的 `after_from` > 0），这个近邻就记"混进来了"。整个并进来、裂开时有一块并过去都算（第 15 节最后一小节量过它长什么样） |
| 出口（`net.py`） | 消息传完两轮以后，每个近邻的笔记和主要的团的笔记拼在一起，交给一个两层的小网络，写出一个 0 到 1 的把握。每个近邻一个，一共 3 个 |
| 误差（`train.py`） | 把握和标准答案比，普通的交叉熵（和"这一格有没有团"同一种算法），分量取 1；连着算的两步各算一次 |
| 回到答案里 | 格子读笔记之前，"混进来了"的近邻的笔记上加一串学出来的数（128 个；一开始是 0，等于没加）。训练时按相机看到的加（第二步按第二步的真实情况加）；用的时候没有真相，按下面三种答法之一加 |

带出口的模型有三种答法：

- **自己判断**：把握过半的近邻算混进来了，答一份。`check.py` 的常规检验用的是这一种。
- **按把握加权**："哪几个近邻混进来了"一共 8 种情况，每一种各答一份，每份的分量 = 这种情况的把握（3 个近邻各自的把握相乘，当作互不相干）。
- **知道真相**：告诉它哪些近邻真的混进来了，答一份。只用来看"前提给对了以后答得怎样"，实际用的时候没有。

可调的数 108.1 万个（比没有出口的模型多 3.3 万个）。分量 1 是我按"和有没有团那一项一样重"取的，没有经过用户确认。留下哪一遍：按验证运行上"原来那套误差 + 这个出口的误差"最小来挑（没有出口的模型不受影响）。

### 整个模型的架构图（`figures/architecture.py`；图 `figures/20261210_architecture_zoom_bottom/fig_model_architecture`，数在 `MODEL_ARCHITECTURE.json`）

组会上用的一张图，把带出口的模型从输入到答案画成流程图。这一小节说的是 12-10 的模型的图，图留在上面那个文件夹里；`figures/architecture.py` 现在画的是现在的默认模型（第 58 节），画框、箭头、引线、图例的小工具和这里说的画法没有变。图上的字是英文，只有各部分的名字和记号：名字用 Arial，公式和变量用 Times New Roman。颜色取自用户给的参考配色（`figures/20261210_architecture/640.png` 下面的十个色）：主要的团 `#4489CA`，近邻 `#89AFD6`，旋钮 `#DB5F5F`，"会不会混进来" `#A38CC0`，格子和模型答的团 `#F2AB7D`，仿真器 `#35A483`；框的底色用参考配色里对应的浅色（`#FBD5D4`、`#CAE0EE`、`#F9D6AE`），"会不会混进来"的浅紫和各段的浅粉底是照着配的，参考配色里没有。这套颜色偏浅，相机画面上的彩色线下面垫了一圈白边。

版面：图例在最上面；a 在它下面，a 的主线（画面 → 每个团的数 → 笔记 → 格子 → 画面）在下半边，旋钮、连线上带的数和两个出口的把握在上半边；b、c、d 在 a 的下面排成一排，白底。b 是训练，虚线框（只在训练时用），没有引线。c、d 各是 a 里一个框的局部放大：框是黑色实线，各有两条黑色虚线的引线，从 a 里那个框的两个下角连到小图的框的两个上角，c 正对着它那个框的下面。引线的两头都接在框线上：a 里那个框这一头，引线正对着圆角出来；小图这一头，引线贴着圆角的弯线接进框线，贴上去的最后一小段画成实的；虚线上实的、空的一小段的长短略微伸缩，让两头都以实的一小段收尾（`zoom`）。

以前的几版都留着：`figures/20261210_architecture/`（第一版，换颜色以前，全用 Arial）；`figures/20261210_architecture_palette/`（换了颜色，b、c、d 排在 a 的下面一排，没有引线）；`figures/20261210_architecture_zoom/`（b、c 在 a 的上面、d 在 a 的下面，引线之间铺浅色）；`figures/20261210_architecture_zoom_bottom/superseded_coloured_frames/`（小图回到下面一排，框线和引线用各自模块的颜色，图例在最下面，小图的字母还是旧的排法）。第一版和 `figures/20261210_architecture_palette/superseded_knob_arrow/` 里的那一张，旋钮的箭头画得不对（上一步的旋钮也连到了"听声音"的小网络），不要用。`figures/20261210_architecture_zoom_bottom/` 里的是 12-10 的模型的图的最后一版。这几个文件夹里的图都不再重画：现在的程序画的是第 58 节那一张，写在新的文件夹里。

| 图 | 画的是什么 |
|---|---|
| a | 整个模型从左到右。输入：这一步开始时的相机画面（蓝 = 主要的团，浅蓝 = 三个近邻）和上一步、这一步的旋钮。编码（Encoder）：每个团的一串数 s（9 个数，加上一步挪了多少）；旋钮编码 u（Actuation encoder），上一步和这一步的旋钮都给它；"听声音"的小网络（Field encoder）只拿这一步的旋钮（声音长什么样只由这一步的旋钮定），按每个团的位置 x 给出声音笔记 e，虚线框是训练时才用的练习题；三样合成每个团的笔记。图网络（Star-graph processor）：主要的团和每个近邻之间传两轮消息，连线上带的数 r 用到的东西（从主要的团的中心指到近邻中心的箭头 x_j − x_0、各自的等效半径）画在框上面；"会不会混进来"的出口（Mix-in head）给每个近邻一个把握 p，"混进来了"的近邻的笔记上加一串数 m。格子（Slot decoder）：四个格子读两遍笔记，每个格子写出"有没有团"的把握 ô 和改动量 Δs，改动量加上主要的团原样就是答的团；把握过半的格子画到一步以后的画面上（橙 = 模型答的，绿 = 仿真器） |
| b | 训练（b 里的 f 就是 a 里的三段合起来）：连着算两步，第二步从模型自己的答案出发；每一步的误差（配对以后的差、有没有团、会不会混进来）和练习题的误差相加 |
| c | a 里 Message passing 那个框的局部放大。图网络传一轮消息：自己的笔记、对方的笔记、连线上的数进一个小网络，几条连线的结果相加，再和自己的笔记一起进第二个小网络，加回自己的笔记 |
| d | a 里 Attention block 那个框的局部放大。格子读一遍笔记：格子之间互相看、格子去看笔记、各自想一想，三小块前面都有一次 LayerNorm，后面都把原来的加回去 |

图上的画面、旋钮、把握、答的团都来自同一条测试样本，样本按规则取：主要的团是画面里最大的团，三个近邻都在 150 微米以内，只有最近的近邻混进来，主要的团一步以后还是一个团。这样的测试样本有 9 条，取其中"最远的近邻最近"的一条（种子 439 的第 2 步，音调 1.10 MHz，主干里最大声压 20.9 kPa）。第一次训练在这条样本上答的是：三个近邻的把握 0.96 / 0.37 / 0.00（仿真器里只有最近的那个混进来了），四个格子的把握 0.01 / 0.01 / 0.02 / 1.00，答的团面积 3503 平方微米（原来 2657，仿真器 2990）。这只是一条样本，模型整体答得怎样看下面的"结果"。

为了看得清，图上省了三样：消息传完以后给每个团的笔记加的"第几个团"的一串数；格子读完笔记以后、Linear 前面的一次 LayerNorm；每个团的 9 个数进网络前的减和除。

### 训练数据的动画（`figures/sample_movie.py`；动画 `figures/20261210_training_sample_movie/sample_run_000007.mp4`，数在 `SAMPLE_MOVIE.json`）

组会上用的一段动画，让人看到训练数据长什么样：一个泡泡团在每一步都重新随机抽的旋钮下怎么变形。图上的字是英文，画法同论文里的图（Arial，183 毫米宽，没有标题和说明文字），颜色和架构图一致（蓝 = 主要的团，浅蓝 = 近邻，红 = 旋钮）。1920 × 1240 像素，101 张画面，每秒 10 张，共 10 秒（真实时间 2.04 秒，放慢约 5 倍）。图例在 a 的左上角里面，三行一列，下面垫六成半不透明的白底（这条运行里没有团从它下面经过，最近的离它 256 微米）；时刻在 a 的右上角；a、b 里的字（图例、时刻、比例尺的长度）和 d 里坐标轴的名字一样大（7 磅）。前两版留在同一个文件夹里：`superseded_legend_on_top/`（图例在整张图最上面、时刻在左上角）、`superseded_small_text/`（图例已在 a 里面，字 6 磅、白底八成不透明）。

放的是整条运行，不是单独一步：一条运行 = 连着的 20 步旋钮 = 20 条训练样本，一步里只有 6 张画面。动画一路跟着起始画面里最大的那个团，每一步结束时它变成的团里取面积最大的接着跟（就是"主要的团 + 近邻"的样本里记的）。

| 图 | 画的是什么 |
|---|---|
| a | 整幅相机画面（2228 × 1253 微米）。描边：蓝 = 跟着的团和这一步里由它变来的团，浅蓝 = 这一步交给模型的三个近邻，灰 = 别的团；黑实线 = 通道侧壁；黑方框 = 放大的那一块。时刻（右上）和比例尺（左下）写在侧壁外面的两条窄条里 |
| b | 方框里的画面放大（相机画面原样，一个像素画成一个方块，不做平滑）。两条黑色虚线从方框右边的两个角连到 b 左边的两个角 |
| c | 这一步的旋钮：16 片的小表盘（指针长短 = 强弱，方向 = 先后），中间是音调和竖通道里最大的声压 |
| d | 整条运行的三条曲线：音调（图上写 Frequency；每一步 16 片共用一个音调，各片不同的只是开关、强弱、先后）、跟着的团的面积、它的长宽比；黑竖线 = 现在放到哪里，浅灰竖线 = 每一步的开头 |

运行按规则挑，不是看着挑的：（1）运行跑完了，这个团 20 步都跟得上（461 条）；（2）起始画面里团的个数（7 到 28 个）和这个团起始时的面积（1281 到 2814 平方微米）都在全部运行的中间一半；（3）这个团正好裂开一次、正好有近邻的泡混进来一次，没有和没交给模型的团合并；（4）放大的那一块不碰通道侧壁、不出画面；（5）符合的 10 条里取"形状明显变了的步数"最多的一条（一步里面积或长宽比变了 8 % 以上就算），并列取长宽比最大值大的。挑出来的是种子 7：20 步里 12 步形状明显变了，面积在 1448 到 3193 平方微米之间，长宽比在 1.00 到 2.22 之间；放大的那一块边长 152 微米。它是按"变形多"挑的，所以比一般的运行热闹：全部运行里"形状明显变了的步数"的中位数是 8 步。

刚裂出来的小块有几张画面没有描边：跟踪程序要连续看到一个团几张画面才认它，这几张画面里样本里也还没有它。

### 训练的目标画成图（`figures/objective.py`；图 `figures/20261210_training_objective/fig_training_objective`，数在 `TRAINING_OBJECTIVE.json`）

组会上用的一张图，把训练时要压小的那个数（总误差）拆开来看：它由哪几项加起来、每一项比的是什么、三次训练里各项有多大。图上的字是英文，画法和颜色同架构图；每一项一个色块，颜色全图通用。算法在 `train.py` 的 `two_steps`、`one_step`，这张图不改任何算法，只是照着它画。这一小节说的是 12-10 的模型（五项误差，带练习题），图留在上面那个文件夹里；现在的默认模型训练的目标和它的图见第 58 节。

**总误差** = 第一步的误差 + 第二步的误差 + 练习题的误差（各个权重都是 1）。一步的误差又是四项相加：

| 图上的名字 | 比的是什么 | 怎么算 |
|---|---|---|
| L_pair（配上的一对差多少） | 模型答的团和真实的团长得像不像 | 4 个格子的答案先和真实的团一一配对；配上的每一对算七项差别再相加：位置差了几个团身、面积 / 长 / 宽各差了几倍（对数之差）、方向、腰、实心度；各对取平均 |
| L_move（挪动项） | 挪动答错了几成 | 配上的每一对：答的位置离真实位置多远 ÷（这个团真实挪了多远 + 1 微米）。L_pair 里的位置是除以团的大小的，大团挪一点点几乎不算数；这一项里每个团的挪动一样重要 |
| L_pres（有没有团） | 每个格子"这一格有没有团"的把握对不对 | 配上的格子标准答案是 1，其余是 0；交叉熵（把握离标准答案越远罚得越重的一种算法） |
| L_mix（会不会混进来） | 每个近邻"它的泡会不会混进主要的团变成的团里"的把握对不对 | 标准答案在样本里；交叉熵 |
| L_field（练习题） | "听声音"的小网络知不知道声音朝哪边变大 | 团所在的位置、另外抽的 1024 个位置：方向差的平方 + "变大得多快"差多少；标准答案由声场公式算 |

**连着算两步**：第一步从真实的起点答；第二步的起点是模型自己第一步答的主要的团 + 那时真实的近邻，旋钮和标准答案取下一条样本的。两步各算一遍上面四项。练习题只在第一步那一批样本的位置上答（再加另外抽的题）。

**分两段训练**：先只做练习题 8 万次（只改"听声音"的小网络和音调表），再正式训练 60 遍（每遍 227 次，一次 128 条样本），所有的项一起压。

**留哪一遍**：每一遍在验证运行上算"L_pair + L_pres + L_mix（两步）"，留这个数最小的一遍（三次训练是第 17、22、21 遍）。挪动项和练习题不在这个数里。

| 图 | 画的是什么 |
|---|---|
| a | 连着算两步。上排 = 仿真器给的真实结果（绿 = 主要的团变成的团），下排 = 模型的答案（橙色椭圆 = 把握过半的格子）；每一步结束时上下比一次。下排中间那一块里的浅蓝 = 第二步真实的近邻，和橙色椭圆合起来就是第二步的起点。模型下面的虚线框 = 练习题的出口。最下面一行 = 总误差的式子 |
| b | L_pair：左边四个格子，把握过半的那个和真实的团配成一对；中间是这一对叠在一起（绿 = 真实的轮廓，橙 = 答的椭圆，黑线连着两个中心）；右边是七项各差多少 |
| c | L_move：从主要的团原来的位置出发，绿箭头 = 真实的挪动，橙箭头 = 模型说的挪动，虚线 = 位置差（放大画，线上写着长度） |
| d | L_pres：四个格子的把握（橙条），绿色短竖线 = 标准答案 |
| e | L_mix：三个近邻的把握（紫条），绿色短竖线 = 标准答案 |
| f | L_field：底色 = 这一步旋钮的 \|p\|²（声场公式算的），四个团的位置上绿箭头 = 标准答案的方向，橙箭头 = 模型答的方向（箭头只表示方向，长短粗细不同只是为了重合时都看得见） |
| g | 三次训练里各项的大小（训练样本上；线 = 三次的平均，色带 = 最小到最大）。左 = 只做练习题的那一段，右 = 正式训练的每一遍；纵轴是对数刻度。黑色虚线 = 留哪一遍看的那个数（验证运行上），黑点 = 每次训练留下的那一遍 |
| h | 留下的那一遍里总误差由哪几项组成（三次训练的平均；上 = 验证运行，下 = 训练样本），百分数 = 占总误差的几成，带斜线的 = 第二步的 L_pair；上面的括号 = 留哪一遍看的那几项 |

图上的画面、旋钮、答案都来自架构图用的那条测试样本（种子 439 的第 2 步，1.10 MHz）和它连着的下一步（2.70 MHz）。这条样本第一步各项的数：L_pair 0.75（位置 0.13、面积 0.16、长 0.13、宽 0.09、方向 0.15、腰 0.04、实心度 0.04），L_move 0.76（位置差 8.2 微米，真实挪了 9.8 微米），L_pres 0.012，L_mix 0.17（最近的近邻真的混进来了，模型的把握 0.96；第二个近邻没有混进来，模型给了 0.37），L_field 0.078；第二步：L_pair 0.47，L_move 0.80。

留下的那一遍里各项的大小（三次训练的平均）：

| | L_pair 第一步 | L_pair 第二步 | L_pres | L_mix | L_move | L_field | 总误差 |
|---|---|---|---|---|---|---|---|
| 训练样本 | 0.72（20 %） | 0.89（24 %） | 0.14（4 %） | 0.06（2 %） | 1.00（27 %） | 0.83（23 %） | 3.64 |
| 验证运行 | 0.81（19 %） | 1.00（23 %） | 0.17（4 %） | 0.15（3 %） | 1.26（29 %） | 0.93（22 %） | 4.31 |

读这张图要知道的几件事：架构图 b 图的式子里写的 L_set 就是这里的 L_pair + L_move，L_presence 就是这里的 L_pres；挪动项在 `TRAINING.json` 里没有单独记，是用总误差减去其余各项得到的（两步合在一起）；图上那条样本第二步的答案是检验程序算的（不告诉它哪个近邻真的混进来了，按它自己的把握过半算），训练时是告诉它真实的；g 图里正式训练一开始 L_field 比左边那一段的末尾高，是因为正式训练时它是两组题加在一起（团所在的位置 + 另外抽的位置），左边那一段只有另外抽的题。

### 训练

3 次（种子 0、1、2；`models/20261209_mix_in/mix_in_seed0`–`2`，用 `models/20261209_mix_in/run_training.sh` 启动）同时跑，每次 4 线程：各 61 分钟，其中只做练习题那一段 26 分钟，过 60 遍 35 分钟。留下的是第 17、22、21 遍。第 15 节那次是 85 分钟，多出来的全在只做练习题那一段（52 分钟），原因没有查。

程序改完以后，对第 15 节种子 0 的模型重跑检验（写在别处，没有覆盖原来的结果）：`CHECK.json` 有两个数在小数点后第 8 位不同，`PREDICTIONS.npz` 里有二十来个数差在第 7 位有效数字上（最大差 0.0012，在一个 2545 平方微米的面积上）；同样的程序连跑两次结果完全相同。连"猜它不动"那几列（不经过模型）也有这样的差别，所以是数值计算的末位差别，不是这次改动带来的。

### 怎么比（`figures/mix_in_model.py`；图 `figures/20261209_mix_in/fig_mix_in_model`，数在 `MIX_IN_MODEL.json`）

- 对照是第 15 节的 3 次训练，第 k 次和第 k 次比。括号里是把测试运行整条重抽得到的 95 % 范围；每格三个数是三次训练。
- 一道题 = 一条测试样本（一个主要的团走一步），4979 道，来自 64 条测试运行。讲面积的各项只用主要的团一步以后还是一个团的题：4701 道，其中有近邻混进来的 247 道，其余 4454 道。模型的答案 = 4 个格子里把握最高的那个；面积差 = |ln(答的 ÷ 真实的)| 的平均。
- 这把尺子和第 15 节的表不是同一把。那里一道题是主要的团变成的一个团，"并进来"指并进了四个最大之外的团（0.21 对 0.23 是那把尺子上的数）。这里两种模型都按新尺子重新量，所以没有出口的模型是 0.29–0.30，猜它不动是 0.31。
- 按把握加权的答案有 8 份，它的面积差按评概率预报的标准算法算（CRPS）：各份的面积差按分量平均，再减去各份答案两两之差按分量平均的一半；只有一份答案时就是普通的面积差。不直接用"各份的面积差按分量平均"，是因为那样算，只答最常见的一种情况总是最划算，对分开答的模型不公平。

### 结果

面积差（g 图）：

| | 没有出口的模型 | 自己判断 | 按把握加权 | 知道真相 | 猜它不动 |
|---|---|---|---|---|---|
| 有近邻混进来的题（247 道） | 0.293 / 0.300 / 0.294 | 0.230 / 0.218 / 0.254 | 0.201 / 0.190 / 0.223 | 0.132 / 0.133 / 0.138 | 0.306 |
| 其余的题（4454 道） | 0.066 / 0.063 / 0.065 | 0.067 / 0.068 / 0.068 | 0.065 / 0.065 / 0.066 | 0.062 / 0.062 / 0.064 | 0.075 |
| 全部（4701 道） | 0.078 / 0.076 / 0.077 | 0.076 / 0.076 / 0.078 | 0.072 / 0.072 / 0.075 | 0.066 / 0.066 / 0.068 | 0.087 |

- **有近邻混进来的题**，同一道题上减去没有出口的模型：自己判断 −0.063（−0.087 到 −0.036）、−0.082（−0.124 到 −0.046）、−0.040（−0.067 到 −0.017）；按把握加权 −0.092（−0.121 到 −0.067）、−0.110（−0.138 到 −0.080）、−0.071（−0.101 到 −0.048）；知道真相 −0.161（−0.200 到 −0.124）、−0.167（−0.202 到 −0.132）、−0.156（−0.190 到 −0.125）。
- **其余的题**：自己判断 +0.001（−0.002 到 0.003）、+0.004（0.002 到 0.007）、+0.004（0.002 到 0.006），两次略差；按把握加权 −0.002、+0.002、+0.002（范围都碰到 0）；知道真相 −0.004、−0.001、−0.001。
- **全部的题**：按把握加权 −0.006（−0.008 到 −0.004）、−0.004（−0.006 到 −0.002）、−0.002（−0.004 到 0.000）；自己判断 −0.003、0.000、+0.001（范围都包含或碰到 0）。有近邻混进来的题只占 5 %，所以总数上的好处小。

把握（c、d、e 图）：

- **排得出来。** 每个近邻会不会混进来，按把握排：0.963（0.955–0.971）、0.961（0.950–0.971）、0.955（0.945–0.965）；只按隔多远排 0.931（0.911–0.948）；同样的重抽里把握高出 0.032（0.018–0.050）、0.030（0.012–0.047）、0.024（0.007–0.041）。每道题会不会有近邻混进来（4701 道里 247 道有）：按把握排 0.939 / 0.937 / 0.928，只按最近的近邻隔多远排 0.881，高出 0.058（0.034–0.081）、0.056（0.031–0.083）、0.047（0.013–0.079）；没有出口的模型按"答的面积变大了多少"排是 0.50 / 0.49 / 0.51。
- **随远近。** 按近邻和主要的团边到边隔多远分六档，相机看到的混进来的占 50 %（37–65 %；只有 50 个近邻）、38 %（31–46 %）、18 %、8.4 %、2.0 %、0.2 %；模型说的把握的平均值是 36 / 44 / 38 %、31 / 32 / 24 %、23 / 23 / 19 %、10 / 9.0 / 9.4 %、2.8 / 1.7 / 1.9 %、0.3 / 0.1 / 0.2 %。最近的两档偏低；第三次训练在 10–20 微米那一档是 24 %（20–29 %），和相机的范围不相交。
- **随音调。** 隔 20–160 微米的近邻按三段音调（0.1–0.55、0.6–1.45、1.5–2.75 MHz）：相机看到的 9.6 %（7.0–12.2 %）、7.1 %、2.5 %；模型 14.5 / 10.7 / 11.2 %、8.5 / 7.1 / 7.4 %、2.6 / 3.0 / 2.3 %。音调低容易混进来，模型学到了；第一次训练在低音调那一段偏高（14.5 %，11.2–18.2 %），范围和相机的只搭上一点。
- **把握很少过半。** 把握过半的近邻有 299 / 265 / 236 个，其中真混进来的 140 / 133 / 118 个，一半上下；真混进来的 322 个里把握过半的占 37–43 %。所以"自己判断"既有误报也有漏报。把它的面积差按"这道题里有没有把握过半的近邻"分开看（每格三个数是三次训练，后面是没有出口的模型在同样的题上）：
  - 有近邻混进来，也有把握过半的近邻（说中，118 / 115 / 98 道）：0.169 / 0.155 / 0.146，没有出口 0.317 / 0.343 / 0.280。
  - 有近邻混进来，没有把握过半的近邻（漏报，129 / 132 / 149 道）：0.286 / 0.273 / 0.326，没有出口 0.271 / 0.262 / 0.303。
  - 没有近邻混进来，却有把握过半的近邻（误报，115 / 105 / 92 道）：0.288 / 0.325 / 0.324，没有出口 0.097 / 0.085 / 0.109。
  - 没有近邻混进来，也没有把握过半的近邻（4339 / 4349 / 4362 道）：0.061 / 0.061 / 0.063，没有出口 0.066 / 0.063 / 0.064。
  - 自己判断的好处全在说中的题上，代价全在误报的题上。按把握加权在有近邻混进来的题上更好，在其余的题上和没有出口的模型持平（上面的表）。

面积跟不跟着"离得近"答（f 图；面积比原来大了 10 % 以上的题占几成，按最近的近邻隔多远分六档）：相机看到的 47 %（34–63 %；47 道题）、29 %、14 %、15 %、10 %、10 %；没有出口的模型 11 / 8.5 / 15 %、3.5 / 2.3 / 5.2 %，再远 4.5–7.6 %；带出口的模型按把握加权 26 / 32 / 28 %、15 / 17 / 16 %、15 / 16 / 13 %、11 / 8.7 / 11 %、7.1 / 5.4 / 6.1 %、5.2 / 4.6 / 5.0 %。现在随着离得近升上去了，但最近的两档只说到相机的五到七成；80 微米以外说的是相机的一半上下，和第 15 节一样（那里的变大不是混进来造成的）。

别的有没有变差（j 图）：只是挪动、真实挪了超过 1 微米的团（约 3170 个）方向对了几成，没有出口 0.636 / 0.648 / 0.663，带出口（自己判断）0.662 / 0.651 / 0.658，同一个团上的差 +0.026（0.008–0.044）、+0.003（−0.014 到 0.022）、−0.005（−0.020 到 0.009）。"会裂开"按模型说的团数排（4979 条测试样本，裂开的 270 条）：0.902 / 0.894 / 0.891 对 0.892 / 0.899 / 0.892，差 −0.010（−0.021 到 0.001）、+0.006（−0.005 到 0.018）、+0.001（−0.010 到 0.011），范围都包含 0。

一个例子（a、b 图；按规则取的：主要的团是画面里最大的、只有最近的近邻混进来、它原来隔 10–40 微米、主要的团变成一个团的 33 道题里，按面积变大了多少排在正中间的一道）。种子 15 第 11 步，0.2 MHz：主要的团 2763 平方微米，16 微米外有一个 721 平方微米的近邻，一步以后混在一起，变成 2848 平方微米。"假设它混进来了"时三次训练答 2924、2839、3020；"假设没有近邻混进来"时答 2532、2394、2549。这道题上三次训练给这个近邻的把握是 1 %、42 %、1 %：两次训练没有看出它会混进来。

### 图网络的连线用起来了没有（`model/neighbour_use.py`；`fig_mix_in_model` 的 e、h、i 图；同一文件夹里的 `fig_neighbour_use`、`NEIGHBOUR_USE.json` 是第 15 节那张图在新模型上重画的）

主要的团和旋钮都不动，只改交给模型的近邻或者连线（4 个团都在的测试样本 4864 条，3 次训练各做一遍）。

- **把连线上传的话换成平均**（e 图的三角；`wiring.py` 的办法：每条连线上传的话都换成全部样本、全部连线上的话的平均，里面没有任何"近邻是谁、在哪"的内容；近邻自己的笔记还在，格子仍然读得到）。把握的排序从 0.962 / 0.961 / 0.955 掉到 0.760 / 0.723 / 0.729，差 −0.203（−0.234 到 −0.175）、−0.237（−0.271 到 −0.207）、−0.226（−0.261 到 −0.198）。给最近的近邻的把握原来随远近从 36–44 % 降到 0.2–0.5 %，换了以后六档都一样（三次训练各是 10–12 %、3–5 %、5–7 %）。所以"隔多远"是从连线上读来的，把握靠的是连线。
- **把最近的近邻挪近、挪远**（h 图）。挪到边到边隔 5、15、30、60、120、320 微米，模型给它的把握的平均值：43 / 52 / 41 %、34 / 39 / 31 %、22 / 24 / 20 %、10 / 8.5 / 8.4 %、2.8 / 1.7 / 2.1 %、0.2 / 0.1 / 0.1 %。相机看到的（整批样本里最近的近邻，按隔多远分的六档）：50 %、39 %、20 %、8.0 %、2.4 %、0.4 %。自己判断时模型答的面积，近邻在 5 微米时比在 320 微米时大 13 %、19 %、13 %（相机 14 %；没有出口的模型 0.4–0.6 %）；答"面积大了 10 % 以上"的样本从 320 微米的 5–6 % 升到 5 微米的 30 / 37 / 29 %（相机 10 % 到 47 %；没有出口的模型六个距离上都是 5–6 %）。
- **把三个近邻换成别的样本里的**（4858 条换成了）。模型给最近的近邻的把握，和换来的近邻隔多远的排名相关是 0.71 / 0.70 / 0.64，和原来那个近邻隔多远的排名相关是 0.02 / 0.02 / 0.00：把握跟着换来的近邻走。换来的近邻隔不到 20 微米的 307 条，把握从换之前的 5–6 % 变成 38 / 39 / 33 %。把握变化的平均值 0.10 / 0.09 / 0.08；中位数只有 0.0003–0.0009，因为换来的最近的近邻有三分之二在 80 微米以外，那里的把握不到 4 %，换之前换之后都接近 0。
- **"假设最近的近邻混进来了"时答的面积**（i 图；是主要的团原来的几倍，中位数），按换来的近邻的面积是主要的团的几分之几分四档（不到 0.1、0.1–0.3、0.3–1、大于 1）：1.04 / 1.03 / 1.05、1.10 / 1.09 / 1.14、1.28 / 1.29 / 1.36、1.80 / 2.00 / 1.90。相机看到的（整批样本里只有一个近邻混进来、主要的团变成一个团的 1729 条）：1.00、1.10、1.34、2.18。近邻越大答的面积越大，最大的一档答得偏小。这一条不全靠连线：连线上的话换成平均以后（近邻原样），前三档仍然随近邻变大（1.06–1.16、1.14–1.26、1.29–1.44），因为格子直接读得到近邻的笔记；比主要的团还大的那一档掉到 1.26 / 1.30 / 1.60（原样时 1.74 / 2.09 / 2.00），这一档要靠连线。
- **自己判断时，近邻换掉以后答案变差了**（`fig_neighbour_use` 的 d、f 图；主要的团还是一个团的 4590 条）。有近邻混进来的样本，面积差从 0.230 / 0.220 / 0.256 变成 0.305 / 0.308 / 0.318，差 +0.075（0.046–0.107）、+0.088（0.055–0.123）、+0.062（0.032–0.087）；没有出口的模型只差 +0.003 到 +0.008。方向对了几成差 −0.025（−0.032 到 −0.015）、−0.036（−0.047 到 −0.024）、−0.018（−0.027 到 −0.010）；没有出口的模型是 −0.002 到 −0.007。
- **朝近邻那边挪，仍然答得少。** 近邻放在 5 微米时模型答的"朝它挪了多少"是 0.25、1.86、0.69 微米（放在 320 微米时 0.16、0.39、0.20 微米），三次训练差得多；相机看到的隔不到 10 微米时是 5.1 微米（3.4–8.3）。

### 常规检验（`check.py`，自己判断；64 条测试运行，4979 条样本；每格三个数是三次训练）

| | 带出口的模型 | 没有出口的模型（第 15 节） | 猜它不动 |
|---|---|---|---|
| 个数答对的样本 | 93.8 % / 93.5 % / 93.5 % | 92.9 % / 93.3 % / 92.9 % | 94.4 % |
| 位置差的中位数（微米） | 1.87 / 1.88 / 1.84 | 1.88 / 1.82 / 1.86 | 2.73–2.80 |
| 一对团差多少，比猜它不动小了多少 | 0.118 / 0.117 / 0.115 | 0.115 / 0.116 / 0.116 | — |
| 连着两步以后位置差的中位数（微米） | 3.97 / 3.99 / 3.95 | 4.05 / 4.00 / 3.86 | 5.66–5.80 |

个数答对的样本仍比"猜它不动"少 0.6–0.9 个百分点（三次的范围都不包含 0；没有出口时少 1.1–1.6）。方向按 `check.py` 自己的算法是 0.66 / 0.65 / 0.66。

### 还没有做的

- 用的时候该怎么答，只在一步上比过（上面的三种答法）。连着走很多步时，训练里第二步用的是真实的"混进来了没有"，用的时候只有模型自己的把握；这个差别会不会一步步放大，没有测。
- 最近两档把握偏低、最大的近邻混进来时面积答得偏小、朝近邻挪答得少，都没有处理。分量 1 没有试别的数；focal loss、按把握开关连线上的消息没有试。
- 规划程序接上这一版、打分只看主要的团的测试在第 17 节。
- 近邻是不是让主要的团更容易裂开，没有分清（第 15 节"裂开和近邻"的最后一条）。
- 默认设置没有换：`configs/model.json` 仍是第 13 节的模型。

## 17. 规划程序接上"主要的团 + 近邻"的模型，重做第一次测试（2026-12-09 至 12-10，笔记本）

第 14 节的规划程序是照第 13 节的模型写的：4 个团、8 个格子，所有的团一起打分。这一节把它接到第 15 节（没有出口）和第 16 节（带"会不会混进来"出口）的模型上：目标只有主要的团该变成的团，打分只看主要的团，带出口的模型按把握加权。然后在第一次测试的同一批案例上重做一遍，和第一次测试比。没有重新训练：用的是第 15、16 节各自的 3 次训练，一共 6 个模型。`configs/planner.json` 里的数没有动。数据在 `data/20261209_planner_main_clump/`（整套命令在里面的 `run_test.sh`），图和数在 `figures/20261209_planner_main_clump/`。

**结论。**

1. 程序接上了。三种模型共用同一份规划程序，模型是哪一种，目标和打分就是哪一种。改完以后用第 13 节的模型把第一次测试重挑一遍、重比一遍，和原来的文件逐个数相同。
2. **主要的团没有比第一次测试更好。** 比"猜它不动"更接近目标的案例：第一次测试的规划程序 73 %（66–80 %）；没有出口的模型 66 / 62 / 66 %（三次训练放在一起 64 %，59–71 %）；带出口的模型 60 / 69 / 70 %（放在一起 66 %，60–72 %）；随便抽一组旋钮 47 %。还差多少 ÷ 要挪多少（中位数）：第一次测试 0.73，没有出口 0.75 / 0.69 / 0.65，带出口 0.85 / 0.67 / 0.64。同一个案例上和第一次测试的规划程序比，新的更近的占 43 %（37–49 %，没有出口）和 48 %（42–55 %，带出口）：没有出口的略差，带出口的分不出高低。
3. **出口在规划里没有带来看得出的差别。** 带出口减没有出口：比不动更近的案例 +1.9 个百分点（−4.8 到 +7.7）；主要的团混进了别处的泡的案例 12 % 对 11 %（+0.8 个百分点，−2.5 到 +4.7）。出口本身仍然认得出来（规划程序挑的旋钮下，按把握排 0.86–0.89）。这批案例里近邻大多离得远（最近的近邻边到边隔 167 微米，中位数；隔不到 40 微米的只有 13 个案例），混不混进来很少是决定好坏的事。
4. **只给主要的团打分，别的团就没人管了。** 按第一次测试"所有的团一起"的分，比不动更近的案例从 48 %（38–56 %）掉到 18 / 15 / 17 %（没有出口）和 14 / 28 / 21 %（带出口）；随便抽是 28 %。
5. **没有变好，量出来两条原因。** 一是每个模型对自己挑的旋钮太乐观：它认为主要的团算完离目标只差 1.3–1.6 微米，仿真器算出来差 7.5–8.5 微米（第一次测试是 4.6 对 7.8）。二是模型说的挪动偏小而且不稳：规划程序挑的旋钮，仿真器里挪的距离是模型说的 1.30–1.33 倍（中位数），中间一半的案例在 0.9–2.1 倍之间。只给主要的团打分以后，规划程序挑的是"模型认为正好挪到"的旋钮（模型认为挪了该挪的 0.96–0.97），到了仿真器里一半挪多了、一半挪少了，还往旁边偏。第一次测试的规划程序挑的旋钮，模型认为只挪该挪的 0.71，偏保守，反倒少吃这个亏。
6. **三次训练一起打分，挑得更好（不再算仿真的核对）。** 一个模型给自己挑的旋钮打 0.37–0.43 分，另外两次训练给同一组旋钮打 0.69–0.79 分，仿真器算出来是 0.85–1.04 分：乐观是每次训练各自的，换一次训练就不那么乐观。在三次训练各自挑的三组旋钮里重新挑一组（三组都已经有仿真器的结果）：按一次训练的分挑，比不动更近的案例 66 / 62 / 67 %（没有出口）、58 / 69 / 70 %（带出口）；按三次训练的平均分挑，76 %（67–84 %）和 72 %（62–79 %），比按一次训练挑高 10.4 个百分点（4.4–16.0）和 5.9 个百分点（−0.1 到 11.2）。这只是在三组里重挑；让规划程序从头就用平均分在几百组候选里挑，没有做。

### 改了什么

| 程序 | 改动 |
|---|---|
| `planner/search.py` | 新的 `answers`：模型对一批候选的答案。带出口的模型把"哪几个近邻混进来了"的每一种假设各答一遍（3 个近邻一共 8 种），每种假设的分量 = 这种假设的把握（3 个近邻各自的把握或"1 − 把握"相乘；不在场的近邻把握算 0）。新的 `believed_distance`：每种假设的答案各自和目标比，按分量加起来，就是给这个候选打的分。交叉熵方法本身、`goal_distance`、候选的抽法没有动 |
| `planner/plan.py` | 案例一律照"4 个团"的样本（`dataset.npz`）挑，所以哪一种模型挑出来的都是同一批。"主要的团 + 近邻"的模型：每个案例取要挪得最远的那个目标团，它由之变来的那个团当主要的团，案例换成 `dataset_main_clump.npz` 里的那一条。`PLANS.npz` 多了 `clump`、`example`，带出口的模型多了每种假设的分量和每个近邻的把握 |
| `planner/execute.py` | 多一个可以不写的参数 `GROUPS`：只算这几组旋钮 |
| `planner/judge.py` | 仿真器算出来的结果有两种比法，和挑旋钮的模型是哪一种无关，两种都算：所有的团（原来的）、只看主要的团（名字里带 `main_`）。另记由主要的团变来的团里，不是从主要的团来的泡最多占几成（`_main_others`）。模型认为会得到的团，按模型是哪一种只比一种。多一个可以不写的参数 `OUT_DIR` |
| `planner/together.py`（新） | 同一种模型的几次训练，各给已经算过仿真的几组旋钮打一遍分（结论 6 的核对） |
| `figures/planner_main_clump.py`、`figures/planner_together.py`（新） | 这一节的两张图 |

`configs/planner.json` 只改了说明文字（`purpose`、`score.use`、`test.use`），数没有变。这次的 `PLANS.json` 里记的是改文字之前的那一份（挑旋钮在改文字之前就启动了）。

核对：用第 13 节的模型和改完的程序把第一次测试重挑一遍，`PLANS.npz` 的 39 个数组全部和原来的相同；把第一次测试重比一遍，原来 `JUDGED.npz` 里的 56 个数组全部相同。6 个新模型挑出来的案例、随便抽的那一组旋钮，和第一次测试的逐位相同。`together.py` 给各组旋钮打的分，和规划程序当时记下的分最多差 0.000003。

### 怎么比

- **案例**还是第一次测试的 123 个（63 条测试运行），**主要的团**还是那个要挪得最远的团（要挪的距离中位数 9.9 微米）。目标 = 主要的团真实变成的团。123 个目标里有 3 个本身就混进了别处的泡。
- **随便抽的旋钮、原来的旋钮**和第一次测试是同一批（随机数只管抽候选，和模型打的分无关），所以直接用第一次测试里仿真器算过的结果。仿真器只算了 6 个模型的规划程序各自挑的那一组：6 × 123 = 738 次。
- **尺子**：全部按"只看主要的团"的比法。目标 = 主要的团该变成的团；这边 = 仿真器算出来由主要的团变来的团。第一次测试的结果也按这把尺子重比了一遍（写在 `first_test/JUDGED.npz`，原来的文件夹没有动）。第一次测试的规划程序在这把尺子上还是 73 % 和 0.73，和第 14 节的数一样。
- **不算数的**（没算完，或重画以后起点对不上）：没有出口的三次训练各 4 / 3 / 5 个，带出口的各 3 / 4 / 3 个；第一次测试的规划程序 1 个，随便抽 2 个。算数、但找不到由主要的团变来的团的（1 / 0 / 1 和 1 / 0 / 0 个）当作差得无穷远，不比不动近。
- 括号里的范围同第 14 节（把 63 条测试运行整条重抽 300 次）。"三次训练放在一起"是把三次训练的案例合起来数，重抽时三次用同样的运行。

### 结果（图 `fig_planner_main_clump`，数在 `PLANNER_MAIN_CLUMP.json`）

每格三个数是三次训练。

| 旋钮 | 比"猜它不动"更接近目标的案例 | 还差多少 ÷ 要挪多少（中位数） | 在该挪的方向上走了该挪的几成（中位数） | 主要的团裂成了比目标多的团 | 混进了比目标多的别处的泡 | 所有的团一起比不动更近 |
|---|---|---|---|---|---|---|
| 随便抽一组 | 47 %（39–55 %） | 1.01 | 0.02 | 13 % | 6 %（2–10 %） | 28 % |
| 第一次测试的规划程序 | 73 %（66–80 %） | 0.73（0.60–0.85） | 0.67（0.49–0.78） | 10 % | 11 %（6–17 %） | 48 %（38–56 %） |
| 规划程序 + 没有出口的模型 | 66 / 62 / 66 % | 0.75 / 0.69 / 0.65 | 1.12 / 1.02 / 0.99 | 13 / 13 / 9 % | 9 / 12 / 13 % | 18 / 15 / 17 % |
| 规划程序 + 带出口的模型 | 60 / 69 / 70 % | 0.85 / 0.67 / 0.64 | 1.13 / 0.88 / 0.87 | 12 / 11 / 15 % | 12 / 13 / 11 % | 14 / 28 / 21 % |
| 原来的旋钮 | 100 % | 0.00 | 1.00 | 6 % | 0 % | 93 % |

- **每次训练的范围。** 比不动更近：没有出口 66 %（56–73 %）、62 %（54–69 %）、66 %（57–74 %）；带出口 60 %（51–68 %）、69 %（59–78 %）、70 %（61–78 %）。还差多少 ÷ 要挪多少：没有出口 0.75（0.63–0.85）、0.69（0.55–0.96）、0.65（0.58–0.75）；带出口 0.85（0.58–1.00）、0.67（0.58–0.83）、0.64（0.56–0.79）。三次训练之间的出入（60 % 到 70 %）和两种模型之间的出入一样大。
- **按规划程序打分用的那个分算**（位置、大小、形状一起），比不动更近的案例：随便抽 43 %，第一次测试 64 %（56–72 %），没有出口 61 / 60 / 61 %，带出口 57 / 59 / 66 %，原来的旋钮 93 %。
- **按要挪多远分三档**（比不动更近的案例；随便抽 / 第一次测试 / 没有出口三次放在一起 / 带出口三次放在一起）：不到 10 微米的 63 个案例 34 / 74 / 62 / 66 %；10–30 微米的 32 个 71 / 81 / 70 / 80 %；30 微米以上的 28 个 50 / 61 / 63 / 52 %。哪一档都没有比第一次测试好出范围。
- **主要的团裂开**（9–15 %）和随便抽（13 %）分不出高低（同一批案例上相减 −1.5 和 −0.4 个百分点，范围都包含 0），规划程序没有避开。打分时仍然只数把握过半的格子，第 14 节量出来的这个缺口没有补。
- **混进别处的泡**：三种规划程序都在 9–13 %，随便抽是 6 %。同一批案例上减去随便抽：第一次测试 +4.9 个百分点（−1.6 到 +11.1），没有出口 +5.4（+0.1 到 +10.9），带出口 +6.2（+0.4 到 +12.6）。有"规划程序挑的旋钮更容易混进别处的泡"的苗头，范围刚碰到 0，没有坐实。带出口的模型没有让它变少。原来的旋钮按定义是 0 %（比目标多才算，而目标就是原来的旋钮得来的）。

### 挪得够了，但是不准

| | 第一次测试的规划程序 | 没有出口 | 带出口 | 原来的旋钮 |
|---|---|---|---|---|
| 主要的团挪了多远（微米，中位数，不管方向） | 8.1 | 14.4 / 15.5 / 14.1 | 15.2 / 13.2 / 12.5 | 10.0 |
| 挪了多远 ÷ 要挪多远 | 0.79 | 1.27 / 1.13 / 1.15 | 1.42 / 1.09 / 1.07 | 1.00 |
| 在该挪的方向上走了该挪的几成，中间一半的案例 | 0.21–1.03 | 0.64–1.65 / 0.53–1.67 / 0.64–1.56 | 0.75–1.81 / 0.45–1.42 / 0.57–1.37 | 1.00 |
| 沿该挪的方向还差（走少了或走过了，微米） | 6.1 | 6.0 / 5.5 / 6.7 | 6.5 / 5.8 / 5.2 | 0 |
| 横着偏出去（微米） | 2.2 | 4.9 / 4.0 / 3.5 | 3.8 / 3.4 / 3.3 | 0 |

第一次测试的规划程序让主要的团挪得不够（走了该挪的 0.67）。新的规划程序让它挪得够了（中位数 0.87–1.13），可是每个案例各不相同：四分之一的案例走了不到该挪的 0.45–0.75，四分之一走过了 1.4–1.8 倍。沿该挪的方向还差的距离没有变小，横着偏出去的变大了，合起来离目标还是那么远（7.7–9.1 微米对 7.8 微米）。

**模型说的挪动偏小**（g 图）。同一组旋钮，仿真器里主要的团挪的距离 ÷ 模型说的距离（中位数）：

| | 第一次测试的模型 | 没有出口（三次放在一起） | 带出口（三次放在一起） |
|---|---|---|---|
| 随便抽的旋钮 | 1.64（1.38–2.21） | 1.71（1.48–2.16） | 1.68（1.44–2.12） |
| 规划程序挑的旋钮 | 1.30（1.09–1.49） | 1.30（1.23–1.46） | 1.33（1.23–1.47） |
| 规划程序挑的旋钮，中间一半的案例 | 0.81–2.52 | 0.89–2.10 | 0.88–2.11 |
| 规划程序挑的旋钮，模型说的挪动 ÷ 要挪多远 | 0.71（0.57–0.80） | 0.97（0.96–0.98） | 0.96（0.94–0.97） |

三种模型都把挪动说小了，小的程度差不多（第 13 节已经记过这一条）。差别在最后一行：只给主要的团打分时，规划程序挑的是模型认为"正好挪到"的旋钮；模型说 1，仿真器里是 0.9–2.1，所以有的挪过头、有的不够。第一次测试里模型认为只挪了该挪的 0.71，仿真器里是 0.79。为什么那时候挑得保守，没有单独查；我的判断是另外三个团也在分里，动作大的旋钮会让它们的分变差。

**模型对自己挑的旋钮太乐观**（h 图）。规划程序挑的那组旋钮，模型认为主要的团算完还差 1.33 / 1.26 / 1.30 微米（没有出口）、1.63 / 1.60 / 1.54 微米（带出口）；仿真器算出来是 8.5 / 8.4 / 8.4 和 8.2 / 7.5 / 7.5 微米，是模型认为的 6–7 倍和 5–6 倍（第一次测试是 4.6 对 7.8 微米，1.3 倍）。按打分用的那个分：模型认为 0.37–0.43，仿真器 0.85–1.04。模型给自己挑的旋钮的分比给原来的旋钮的分还好的案例占 97–100 %。原来的旋钮在第一轮 512 组随便抽的候选里排在前 3.9–5.5 %（中位数；第一次测试的模型是前 1.75 %）。只给一个团打分，几百组候选里总能挑到一组让模型认为"几乎正好"的，模型看错的那些也就更容易被挑出来。

### 出口在规划里起了什么作用（i 图）

带出口的三次训练放在一起，"至少有一个近邻的泡会混进来"的把握和仿真器的结果对照：

| | 算数的 | 仿真器里真混进了别处的泡 | 按把握排，把真混进来的排在前面的本事（三次训练） | 真混进来的案例的平均把握 | 没混进来的案例的平均把握 |
|---|---|---|---|---|---|
| 随便抽的旋钮 | 363 | 21 | 0.94 / 0.96 / 0.97 | 0.51（0.38–0.65） | 0.04（0.02–0.07） |
| 规划程序挑的旋钮 | 359 | 43（15 / 15 / 13） | 0.88 / 0.89 / 0.86 | 0.38（0.23–0.50） | 0.06（0.03–0.09） |

出口在规划程序挑的旋钮上还是认得出来，只是比在随便抽的旋钮上差一些。可是带出口的规划程序挑的旋钮，混进别处的泡的案例并不比没有出口的少（上一小节）。几种规划程序挑的音调都比随便抽的低：落在 1 MHz 以下的占 46 %（第一次测试）、56–64 %（没有出口）、55–67 %（带出口），随便抽是 28 %；这一节的两种挑的声音也更强，竖通道里最大的声压 19.7–21.2 kPa（随便抽 18.9，第一次测试 18.4）。音调低容易混进来（第 16 节）。按把握加权只是把"可能混进来"的那一份答案按几成算进分里，没有专门罚它；我的判断是，这批案例里主要的团要挪的那一段在分里占大头，所以规划程序仍然挑了这些旋钮。这一条没有单独验证。

挑出来的音调和原来的音调一样的案例占 7–10 %（第一次测试 15 %），相差不超过 100 kHz 的占 32–33 %。交出的那一组出自第 1–5 轮的案例数，以带出口的第一次训练为例是 8、10、16、30、59。

### 三次训练一起打分（`planner/together.py`、`figures/planner_together.py`；图 `fig_planner_together`，数在 `PLANNER_TOGETHER.json`）

这是一个不再算仿真的核对：每个案例已经有几组算过仿真的旋钮，只是换一种挑法在里面重新挑一组，再看挑出的那一组仿真器算出来怎样。

**乐观是每次训练各自的**（a 图；规划程序打分用的那个分，中位数）：

| 谁挑的旋钮 | 挑它的那次训练认为 | 另外两次训练认为 | 仿真器 |
|---|---|---|---|
| 没有出口，第 1 / 2 / 3 次训练 | 0.37 / 0.37 / 0.41 | 0.72、0.73 / 0.79、0.76 / 0.71、0.71 | 0.96 / 0.87 / 1.04 |
| 带出口，第 1 / 2 / 3 次训练 | 0.43 / 0.39 / 0.41 | 0.72、0.76 / 0.72、0.73 / 0.69、0.73 | 0.99 / 1.02 / 0.85 |

同一组旋钮，换一次训练来打分，分就从 0.4 上下变成 0.7 上下，离仿真器的结果近了一大半。所以一次训练挑出来的旋钮里，有一部分只是碰上了这次训练自己看错的地方。

**在三次训练各自挑的三组旋钮里重新挑**（b、c 图）：

| 按谁的分挑 | 没有出口：比不动更近 | 没有出口：还差多少 ÷ 要挪多少 | 带出口：比不动更近 | 带出口：还差多少 ÷ 要挪多少 |
|---|---|---|---|---|
| 一次训练（三次各算） | 66 / 62 / 67 % | 0.71 / 0.67 / 0.65 | 58 / 69 / 70 % | 0.88 / 0.67 / 0.64 |
| 三次训练的平均分 | 76 %（67–84 %） | 0.52（0.46–0.60） | 72 %（62–79 %） | 0.65（0.54–0.81） |
| 每组取三次里最差的分 | 74 %（66–81 %） | 0.53（0.46–0.60） | 70 %（61–78 %） | 0.64（0.49–0.82） |
| 仿真器算出来真正最近的一组（事先做不到） | 88 %（82–94 %） | 0.42（0.33–0.47） | 92 %（86–96 %） | 0.36（0.30–0.43） |

- 按平均分挑，减去按一次训练挑（三次各算一遍取平均；同一批案例上相减）：没有出口 +10.4 个百分点（4.4–16.0），带出口 +5.9 个百分点（−0.1 到 11.2）。没有出口的好处是清楚的，带出口的范围碰到 0。
- 按一次训练的分挑，它几乎总是挑回自己那一组（123 个案例里 116–121 个），所以这一行和上面"结果"表里的数几乎一样。按平均分挑时三组各占三分之一上下（35–48 个）。
- 把随便抽的一组、第一次测试的规划程序挑的一组、原来的旋钮也放进去一起挑：按平均分挑 78 %（69–87 %，没有出口）和 74 %（67–82 %，带出口），还差多少 ÷ 要挪多少 0.49 和 0.60；原来的旋钮只被挑中 4、5 次，模型认不出它是最好的。
- 这只是在三组（或六组）里重挑。让规划程序从头用三次训练的平均分在每轮 512 组候选里挑，需要重新挑旋钮、重新算 123 次仿真，没有做；到那时候是不是还有这么多好处，现在不知道。几个模型一起打分是用学出来的模型挑动作时的通常做法（PETS 就是这样做的）。

### 三个例子（`fig_planner_main_clump` 的 a 图）

主要的团要挪 10–40 微米、两种规划程序的旋钮都算数的 38 个案例，按"带出口的模型（第一次训练）的规划程序算完还差多少 ÷ 要挪多少"减去"第一次测试的规划程序的同一个数"从小到大排，取第 10、50、90 百分位。例子是按这条规则取的，不是挑好看的。

| | 案例 | 要挪 | 第一次测试的规划程序算完还差 | 带出口的模型的规划程序算完还差 | 音调（原来的 / 第一次测试 / 带出口） |
|---|---|---|---|---|---|
| outlet model closer | 种子 335 第 20 步 | 38 微米 | 39 微米 | 10 微米 | 0.40 / 1.65 / 0.45 MHz |
| typical difference | 种子 135 第 7 步 | 28 微米 | 15 微米 | 15 微米 | 0.65 / 0.45 / 1.10 MHz |
| first model closer | 种子 23 第 13 步 | 11 微米 | 6 微米 | 19 微米 | 1.50 / 1.45 / 1.60 MHz |

每个例子上面三格是这一步结束时相机画面的一小块：原来的旋钮（目标就是这样来的）、第一次测试的规划程序的旋钮、带出口的模型的规划程序的旋钮。深灰虚线 = 这一步开始时主要的团的轮廓，绿 = 目标，蓝 = 仿真器算出来由主要的团变来的团，橙色椭圆 = 模型认为会得到的团（带出口的模型取最可能的那种假设）；箭头从主要的团原来的中心出发，绿 = 该挪的，蓝 = 实际挪的。下面三格是这三组旋钮。第一个例子就是第 14 节里规划程序几乎没挪动的那个案例，这一回挪过去了大半。第三个例子里，带出口的模型事先说"有近邻会混进来"的把握是 0.80，规划程序仍然交出了这组旋钮。

**其余几格。** b：主要的团还差多少 ÷ 要挪多少（记号 = 中位数，浅灰粗条 = 中间一半的案例）。c：比不动更近的案例占几成。d：在该挪的方向上走了该挪的几成。e：主要的团裂成了比目标多的团的案例。f：混进了比目标多的别处的泡的案例。g：主要的团挪了多远，模型认为的对仿真器算出来的（蓝实心 = 规划程序挑的旋钮，黑空心菱形 = 随便抽的旋钮）。h：规划程序挑的旋钮，模型认为还差多少对仿真器算出来还差多少。i：出口事先的把握，仿真器里真混进来的案例和没有的案例各是多少。j：按要挪多远分三档，比不动更近的案例占几成。同一种模型的三次训练在 b–f 图里并排各一个记号。

### 用时（笔记本）

- 挑旋钮：没有出口的模型每个 357–375 秒，带出口的每个 783–806 秒（8 种假设各答一遍）；每种模型的三次训练同时挑，各用 4 个线程。事先单独量的是带出口的模型每个案例 1.7 秒，按这个估每个模型约 3.5 分钟；三个同时挑时实际是 13 分钟，因为每个进程实际占了约 7 个核，三个一起就抢不过来了。
- 仿真器：738 次，一次同时算 5 个，共 3146 秒（52 分钟；每个模型 464–603 秒）。事先估的是 40 分钟。
- 和目标比：每个模型几秒。`together.py`：每种模型 8–14 秒。
- 文件夹 430 MB，其中 `executions/`（每次计算的原始输出）425 MB。

### 这次测试的范围，和还没有做的

- 和第 14 节一样：只测了"只是挪动"的目标，只走一步，挑完就照做，不看结果再改；规划程序的设置没有调过，随机数种子只用了一个。
- 这批案例里近邻大多离得远（最近的近邻边到边隔 167 微米，中位数；隔不到 40 微米的 13 个案例，隔不到 80 微米的 26 个），目标里混进别处的泡的只有 3 个。出口是为近处的团准备的，这批案例测不出它在规划里的用处；"旁边有个很近的团"或者"目标就是并进来"的案例没有测。
- 带出口的模型只测了按把握加权这一种答法；"自己判断"在规划里是什么结果，没有比。
- 模型说的挪动偏小（1.3–1.7 倍）没有处理。
- 三次训练一起打分只做了"在已有的几组里重挑"的核对，没有让规划程序从头这样挑。
- 打分时只数把握过半的格子（第 14 节）没有改，主要的团裂开的案例没有因此减少。
- 默认设置没有换：`configs/model.json` 仍是第 13 节的模型。

## 18. 汇报用的图和动画：模型答得怎样、拿来挑旋钮有什么用（2026-12-10，笔记本）

组会上用的四份东西，都在 `figures/20261210_model_results/`。画的是第 16 节带"会不会混进来"出口的模型（三次训练，例子和动画用第一次训练 `mix_in_seed0`），在 64 条没参加训练的测试运行（4979 条样本）上；规划那张图用第 17 节那次测试已经算好的结果。**没有训练，没有新做仿真。** 图上的字是英文，画法和配色同架构图（蓝 = 主要的团，浅蓝 = 近邻，绿 = 仿真器，橙 = 模型答的，红 = 旋钮，紫 = 出口的把握）；泡泡团在图上写 cluster。

| 文件 | 是什么 | 程序 |
|---|---|---|
| `fig_prediction_results.mp4`（另有 `.png`、`.pdf`，停在这一步结束时） | 模型答得怎样：四类样本各一个例子（会动）+ 一张数据图 | `figures/results.py` |
| `fig_planning_results.mp4`（另有 `.png`、`.pdf`） | 拿模型挑旋钮：三个案例（会动）+ 一张数据图 | `figures/results.py` |
| `answer_run_000007.mp4`、`answer_run_000391.mp4` | 模型的答卷：一条测试运行一步一步放 | `figures/answer_movie.py` |
| `RESULTS.json`、`ANSWER_MOVIE.json` | 图上的数，例子和运行是哪几条、按什么规则挑的 | |

数据图按要求减到最少：每张图只留一张。别的比较（七项差别、近邻会不会混进来的曲线、有近邻混进来时的面积、一步挪了多远、算完还差多少、算一步要多久）没有画进图里，数仍在第 16、17 节和各自的记录里；先前画过的静止版本留在 `superseded_still_figures/`；`fig_planning_results` 的 b 图横轴原先写的是 Cases closer to the goal than with no change，容易读成"不改旋钮"，改成了现在的写法，数没有变，原先那一版留在 `superseded_axis_label/`。

### 两张会动的图（1920 × 1000 像素，9.6 秒）

第一行的每一格放的是一步旋钮里相机拍的 6 张画面（隔 20.4 毫秒一张，左上角写这一步开始以后过了多久）：开头那张停 0.8 秒，中间每张 0.3 秒，结尾那张停 1.2 秒，整段放 3 遍。虚线的轮廓（这一步开始时）和橙色椭圆（模型在这一步开始时答的"这一步结束时"的团）从头到尾都在，实线的轮廓跟着画面走。

**`fig_prediction_results`**

| 图 | 画的是什么 |
|---|---|
| a | 四类样本各一个例子：Move（只是挪动）、Deformation（形状变了）、Neighbour joins（有近邻的泡混进来）、Split（裂开）。绿色轮廓 = 画面此刻由主要的团变来的团；Move 那一格的箭头：橙 = 模型说的挪动，绿 = 真实的挪动（放到结束时才画） |
| b | 只是挪动的团，模型说的挪动方向和真实方向的夹角余弦的平均（1 = 全对，0 = 瞎猜），按音调分三段和全部；一次训练一个点，短竖线 = 三次的平均，横线 = 95 % 范围 |

例子按规则取，不是看着挑的：每一类里"看得清"的样本按"模型差多少"从小到大排，取正中间的那一条。

| 类 | 看得清的样本 | 有几条 | 取的是哪一条 | 这一条的音调 |
|---|---|---|---|---|
| Move | 主要的团变成一个团、没有近邻混进来，真实挪了 10–40 微米 | 573 | 运行 263 第 9 步 | 1.85 MHz |
| Deformation | 同样的样本里长宽比变了 0.15 以上（对数之差） | 645 | 运行 175 第 3 步 | 1.50 MHz |
| Neighbour joins | 有近邻的泡混进来、主要的团变成一个团 | 235 | 运行 159 第 9 步 | 1.90 MHz |
| Split | 主要的团裂成几块，第二大的那块至少是最大那块面积的 0.2 倍 | 86 | 运行 79 第 8 步 | 1.10 MHz |

b 图的数（三次训练）：0.1–0.3 MHz 0.84 / 0.84 / 0.84；0.35–0.95 MHz 0.63 / 0.62 / 0.66；1.0–2.75 MHz 0.64 / 0.63 / 0.62；全部 0.66 / 0.65 / 0.66。

图上看得到的两处短处，没有藏：Move 那一格模型说的挪动比真实的短（三次训练说的挪动中位数 1.2–1.6 微米，真实 2.3 微米）；Split 那一格模型只答了一个团（主要的团变多了的样本占 5.4 %，模型几乎不答"变多了"）。

**`fig_planning_results`**（第 17 节那次测试：只走一步、不看反馈，123 个案例，目标 = 测试运行里真出现过的状态）

| 图 | 画的是什么 |
|---|---|
| a | 三个案例。画面 = 仿真器照规划程序挑的旋钮算这一步时的相机画面；蓝虚线 = 开始时主要的团，绿 = 目标，橙色椭圆 = 模型以为会到的，蓝实线 = 实际到达的（放到结束时才画）；箭头：绿 = 该挪的，蓝 = 实际挪的。右边 = 挑出来的旋钮 |
| b | 算完这一步以后，主要的团比这一步开始时离目标更近的案例占几成（也就是比"猜它不动"更近；只看中心的位置，横轴写 Cases ending closer to the goal than at the start）：随便拧的旋钮、第一版模型（四个团一起答，图上写 4-cluster model）挑的、这个模型挑的（三次训练各一个点）、三次训练一起打分 |

三个案例也按规则取：主要的团要挪 10–40 微米的 38 个案例，按"算完以后还差多少 ÷ 要挪多少"排，取第 25、50、75 百分位——案例 67（要挪 18.5 微米，还差 5.6，挑的音调 0.35 MHz）、案例 58（21.9，还差 10.8，0.80 MHz）、案例 39（11.8，还差 14.4，0.95 MHz：挪过头了）。

b 图的数：随便拧 47 %；第一版模型 73 %；这个模型 60 / 69 / 70 %；三次训练一起打分 72 %。最后一项是事后在已经算过仿真的几组旋钮里重挑的（第 17 节），不是让规划程序从头这样挑；这个模型没有超过第一版模型，图上照实画着。

### 模型的答卷动画（1920 × 1240 像素，各 30 秒）

版面和训练数据的动画（第 16 节）一样，多了模型的答案。模型每一步都从相机看到的真实状态出发、只往后答一步（就是 `PREDICTIONS.npz` 里存的答案），不是让它自己一路接着往下答。每一步放 1.5 秒：开头那张停 0.5 秒（模型刚答完），中间四张各 0.1 秒，结尾那张停 0.6 秒（对照椭圆和团）。

| 图 | 画的是什么 |
|---|---|
| a | 整幅相机画面；蓝 = 跟着的团，浅蓝 = 这一步交给模型的近邻，灰 = 别的团，橙色椭圆 = 模型在这一步开始时答的"这一步结束时"的团，黑方框 = 放大的那一块 |
| b | 方框里的画面放大 |
| c | 这一步的旋钮 |
| d | 四条曲线：音调；跟着的团的面积；它的长宽比（蓝线 = 相机看到的，随着放映往前画；橙点 = 模型答的这一步结束时的值，这一步一开始就点上）；"有近邻会混进来"的把握（紫，三个近邻里最高的；浅绿竖条 = 这一步真有近邻的泡混进来了） |

两条运行按规则挑，挑的时候不看模型答得好不好：

- **运行 7**：训练数据的动画挑运行的那套规则，只在测试运行里挑（符合的 3 条）。它正好就是训练数据的动画放的那一条，本来就是测试运行，模型没见过。这个团裂开一次，第 19 步有近邻的泡混进来，那一步模型的把握是 0.99，其余各步不超过 0.04。
- **运行 391**：20 步都跟得上、一路上没有近邻混进来、没有裂开、放大的那一块不碰侧壁也不出画面的测试运行（7 条）里，形状明显变了的步数最多的一条（13 步）。只有挪动和变形；"会混进来"的把握一路不超过 0.08。

方框离 b 远的时候（运行 391），上面那条引线会穿过 a 右上角写时刻的窄条，程序把时刻往左让到引线前面。

### 另外量了一个数

模型算一步要多久（`model/speed.py`，写在 `models/20261209_mix_in/mix_in_seed0/SPEED.json`；笔记本，一个线程）：一次答一条 1.7 毫秒，一次答 1024 条时平均每条 0.18 毫秒。仿真器这批样本每条运行的 仿真用时 ÷ 步数：中位数 2.9 秒（第 10–90 百分位 0.54–13.9 秒，509 条运行，在服务器上）。这一项没有画进图里。

### 还没有做的

- 架构图、训练目标的图、训练数据的动画上写的还是 clump，没有跟着改成 cluster。
- 没有做"模型自己连着答很多步"的动画：要让模型新作答，而且模型只练过连答两步。

## 19. 只开一对相对的喇叭：变形跟不跟着喇叭的方向走（2026-12-11，笔记本）

**要回答的问题。** 造样本时 16 片喇叭随机开，声音地图每一步都不一样，从这些样本里只看得出"换一组旋钮，团变成的样子不一样"，看不出"旋钮往哪边拧，团就往哪边变"。这个测试把旋钮拧得很规矩：每次只开一对相对的喇叭，看主要的团的变形是不是跟着这一对喇叭的方向走。**没有训练，不用模型；新做了 975 次一步的仿真。**

结果在 `data/20261211_pair_direction_test/`，图和动画在 `figures/20261211_pair_direction_test/`，设置在 `configs/pair_test.json`，程序是 `planner/pairs.py`（出题、量形状）、`planner/execute.py`（算一步，原来就有）、`figures/pairs.py`（图和动画）。

### 怎么出题

- **起点（15 个）。** 从正式那一批样本（第 12 节）里按规则挑：某条运行某一步开始时的状态，主要的团 = 那张画面里最大的团。要求它接近圆（长 ÷ 宽 ≤ 1.25、实心度 ≥ 0.95）、离最近的别的团边到边 ≥ 100 微米、离侧壁 ≥ 100 微米、离有壁那一段的两端 ≥ 200 微米，这条运行的粒子 ≤ 300 个。按长轴分三档：小（30–40 微米，9–23 个粒子，141–370 个泡）、中（50–62 微米，45–77 个粒子）、大（78–100 微米，102–122 个粒子，1625–1944 个泡），每档随机取 5 个，一条运行最多一个。合格的状态各有 439、735、9 个。
- **旋钮（每个起点 65 组）。** 第 k 片和第 k + 8 片是正对着的一对，一共 8 对，连线方向每隔 22.5° 一个。每组旋钮只开一对，两片的强弱都是 1（一片喇叭能开到的最大；两片在波峰处加起来约 12 kPa，低于 30 kPa 的上限）。两片的声音迎面相遇，在通道里排成一排条纹，条纹垂直于连线；相邻两条波峰隔多远是从算出来的声压图上量的：0.5 MHz 是 1663 微米，1 MHz 831，2 MHz 415，2.75 MHz 300（= 半个波长 ÷ cos 25°，喇叭比通道平面高 25°）。两片的先后有两种：
    - **波峰压在团上（crest）**：两片的声音同时到团的中心，团所在的地方声压最大（实际 6.9–12 kPa，中位数 10.9–12.0），整个团里声压几乎一样大（2.75 MHz 时离中心 25 微米处是 11.6 kPa，中心 12.0 kPa；音调越低越平）；
    - **波谷压在团上（trough）**：正好差半拍，团的中心声压约为 0（0–0.5 kPa），从中心往连线的两头声压越来越大（2.75 MHz 时离中心 25 微米处 3.1 kPa，50 微米处 6.0 kPa）。

    这两种情况下团受到的整体推力都接近 0，剩下的只有"沿连线挤它或者拉它"。8 个方向 × 4 个音调（0.5、1、2、2.75 MHz）× 2 种先后 = 64 组，另加一组声音全关。
- **算一步。** 15 × 65 = 975 次，每次 0.102 秒（200 个仿真小步），从同一个起点出发（做法同第 14 节的"从起点重算一步"）。这次让仿真器每 4 个小步（2.04 毫秒）存一次粒子位置，一步里有 51 个时刻，做动画用（`execute.py` 新加的可以不写的设置 `save_every_steps`；只是多存，核对过算出来的位置和原来每 40 小步存一次时逐位相同）。975 次全部算完。

### 怎么量

主要的团 = 起点那一刻在它的轮廓里的那些粒子，一路跟着这些粒子（不重新认团）。每个时刻量这群粒子沿某个方向的"大小"= 粒子位置在这个方向上的标准差（按每个粒子代表几个泡加权）。

- **沿连线比垂直方向多变了多少** = 沿连线方向的大小变了百分之几 − 垂直方向变了百分之几（都取 ln × 100）。正 = 顺着连线被拉长，负 = 顺着连线被压扁。
- **被拉得最长的方向**：把起点的形状先"归圆"，再找一步以后哪个方向被拉得最长，看它和连线差多少度。
- **跟不跟着转**：同一个起点换 8 个方向，被拉得最长的方向减去连线方向以后是不是都一样（"跟着连线转"，0–1）；不减时是不是都一样（"不管开哪一对都朝同一个方向"，0–1）。8 个随便的方向大约得 0.31。
- 声音全关时也沿同样 8 个方向量一遍，当作"团自己会变多少"：沿连线比垂直方向最多差 0.26 %，团没有挪。

这套量法用编出来的形状核对过（沿某一对的连线拉长 10 %、压扁 5 %，量出来的方向差 0.3° 以内，量差在 1 % 以内）。

### 结果

**波谷压在团上：变形跟着喇叭的方向走，但一步的量小。**

| 音调 | 跟着连线转 / 朝同一个方向 | 小的团 | 中等的团 | 大的团 |
|---|---|---|---|---|
| 0.5 MHz | 0.69 / 0.43 | +0.25 %（82 % 为正） | **+1.33 %**（100 % 为正；88 % 的拉长方向在连线 ±22.5° 以内） | +2.81 %（70 % 为正；第 10–90 百分位 −7.3…+17.6） |
| 1 MHz | 0.55 / 0.51 | **+3.25 %**（95 % 为正） | +0.01 % | −1.29 %（28 % 为正） |
| 2 MHz | 0.69 / 0.38 | −0.30 %（23 % 为正） | −0.05 % | **−2.30 %**（0 % 为正；第 10–90 百分位 −3.0…−1.25；40 次全部在垂直方向 ±22.5° 以内） |
| 2.75 MHz | 0.89 / 0.14 | −0.33 %（20 % 为正） | −0.07 %（7 % 为正） | **−2.05 %**（0 % 为正；−3.2…−1.1；40 次全部在垂直方向 ±22.5° 以内） |

表里的百分数是"沿连线比垂直方向多变了多少"的中位数，每格 40 个数（5 个起点 × 8 个方向）。读法：2 MHz 和 2.75 MHz 时团顺着连线被压扁（泡往波谷那条线上靠），0.5 MHz 时顺着连线被拉长（泡离开波谷），1 MHz 时小的团被拉长、大的团被压扁。拉还是压随音调和团的大小这样变，是因为每个团有自己的"跷跷板"频率，团越大越低（第 20 节）。团的中心几乎不动（中位数 0.0–0.7 微米），相机画面里团的面积（中位数）变化不超过 5 %，几乎不裂（只有 0.5 MHz 的大团有 8 % 裂开）。

- **随时间均匀地长。** 变形超过 0.5 % 的那些次里，前一半时间（51 毫秒）完成了全程的 0.50（2 MHz、2.75 MHz 各档的中位数 0.49–0.52，四分位 0.46–0.54），一步结束时还没有慢下来。
- **团越大越明显**（2 MHz、2.75 MHz）：5 个大团全部有反应（每个起点 8 个方向的平均 −1.1…−3.3 %）；2.75 MHz 时 10 个小的和中等的团里 5 个有反应（−0.2…−4.9 %），5 个几乎不动（不到 0.1 %）。为什么这 5 个不动没有查。
- 超出"声音全关时团自己的变化"（0.26 %）的占 61–77 %。

**波峰压在团上：变形大得多，但方向不听喇叭的。**

| 音调 | 跟着连线转 / 朝同一个方向 | 变形有多大（中位数；第 90 百分位） | 相机画面里 |
|---|---|---|---|
| 0.5 MHz | 0.08 / 0.99 | 9.3 %；69 % | 大的团面积 × 1.22，68 % 裂开；小的团挪 16 微米（中位数） |
| 1 MHz | 0.19 / 0.94 | 15.9 %；36 % | 中等的团面积 × 1.25，32 % 裂开；大的团 50 % 裂开 |
| 2 MHz | 0.12 / 0.96 | 5.0 %；34 % | 大的团面积 × 0.78（缩紧），不裂 |
| 2.75 MHz | 0.13 / 0.97 | 1.9 %；9.3 % | 大的团面积 × 0.84（缩紧），不裂 |

"变形有多大"= 被拉得最长的方向比被压得最短的方向多变了多少（波谷时这个数的中位数是 0.9–2.2 %）。同一个起点换 8 个方向，被拉得最长的方向几乎一样（0.94–0.99），"沿连线比垂直方向多变了多少"正负各半。也就是说波峰时团怎么变由团自己定，开哪一对喇叭都一样；音调管的是"胀开、裂开"（0.5、1 MHz）还是"缩紧"（2、2.75 MHz）；裂开的都出在音调是团自己"一起呼吸"频率的 1.5–4.5 倍时（第 20 节）。这个固定的方向查过两样，都对不上：和起点时团自己的长轴差 57°（中位数），和别的团所在的方向差 52°（没有关系时是 45°）。它由什么定没有查出来。

0.5 MHz 波峰时小的团会挪 16 微米左右，8 个方向挪的都是同一个方向；5 个小团里 3 个朝别的团挪、1 个背着别的团挪、1 个几乎不挪（旁边 29 微米处还有一个粒子）。

### 图和动画（`figures/20261211_pair_direction_test/`）

| 文件 | 是什么 |
|---|---|
| `fig_pair_direction.png`、`.pdf` | 一张数据图：每个点 = 一个起点 × 一个方向的"沿连线比垂直方向多变了多少"；横向按音调、先后分开，最左边是声音全关；颜色由浅到深 = 小、中、大的团；黑横线 = 中位数。纵轴 ±1 % 以内按线性画，之外按对数画 |
| `pair_<档>_f<音调 kHz>_<crest 或 trough>.mp4`（24 段，各另有最后一刻的 `.png`、`.pdf`） | 同一个起点、同一个音调和先后：8 个方向各一格，中间一格是声音全关；1920 × 1080 像素，5.9 秒（一步 102 毫秒放慢约 50 倍，最后停 0.8 秒） |
| `PAIR_TEST.json` | 图上和上面两张表的全部数，每个起点是哪条运行的哪一步，每段动画用的是哪个起点 |

动画的每一格：底色 = 这一组旋钮的声压幅值（团所在的那一层高度上，白 = 0，红 = 12 kPa）；圆点 = 仿真器里的粒子（一个粒子 = 一组 16 个泡，画成它的接触半径那么大；蓝 = 起点时在主要的团里的，灰 = 别的）；虚线 = 起点那张相机画面里主要的团的轮廓；细实线 = 这一对喇叭的连线方向；角上的小图 = 同一张声压图缩小到看得见整个通道宽度（黑线 = 通道侧壁，小方框 = 这一格画的那一块）。右边的曲线 = 团沿连线方向的大小 ÷ 垂直方向的大小（起点时算 1），红 = 8 个方向各一条，灰 = 声音全关时沿同样 8 个方向量的。圆点、虚线各是什么写在第一排几格的左上角（一格说一样，字不压到团上）。

每一档用哪个起点：这一档 5 个起点里，各个音调、先后下的结果都最接近这一档中位数的那一个（小 = 种子 437 第 3 步，中 = 种子 468 第 4 步，大 = 种子 103 第 7 步）。中等的那个起点正好是"几乎不动"的一个。

### 用时，在哪里跑的

975 次仿真在笔记本上跑，一次同时算 5 个，共 37 分 58 秒；仿真这一步每次的中位数是 2.5 秒。原来打算在服务器上跑，当天服务器拒绝密钥，改在了笔记本上。服务器当天 14:11 能连上以后，在服务器上照同样的题重算了其中 45 次（3 组旋钮 × 15 个起点，66 秒）：34 次的粒子位置和笔记本完全相同，43 次相差不到 0.001 µm，最大相差 0.27 µm（出在 0.5 MHz 波峰、团被吹散的一次，那一次粒子一步最多走 76 µm）。出题 5 秒，量形状不到 1 分钟，数据图和 24 段动画一共约 6 分钟（一段约 14 秒）。

### 读这些数要知道的几件事

- 只开了一对喇叭、强弱只用了 1、只走了一步。两片在波峰处约 12 kPa；16 片随机开时竖通道里最大到过 30 kPa。更强、更久会怎样没有试。
- 一档只有 5 个起点，同一档里各个起点差别很大（见上），表里的中位数是 40 个数的，但只来自 5 个团。
- 量的是粒子（一组 16 个泡）的位置，没有重新认团；相机画面里的长宽比变化和它同一个量级（波谷：中位数 0.9–1.9 %；波峰：1.0–3.8 %），没有逐个对过。
- 起点都挑的是接近圆、周围空的团；贴着别的团或者侧壁的团没有试。

## 20. 每个团自己的"一起呼吸"和"跷跷板"频率：集体响应谱（2026-12-11，笔记本）

**要回答的问题。** 第 19 节的 4 个音调是照喇叭常用的挑的，没有管团自己。一个团里的泡挨得很近，一个泡振动会带着旁边的泡一起振，所以整个团有它自己偏爱的音调（模态）。最低的两个：

- **一起呼吸**（breathing mode）：全团的泡同时胀、同时缩；
- **跷跷板**（dipole mode）：团的一半胀的时候另一半缩，两半反着来。

用户整理的《微泡簇一阶声辐射力》的说法是，变形要从这两个频率出发来看：音调在一起呼吸的频率以下，团往波峰去、被压紧；在两个频率之间，团停在波谷、顺着声波的方向被拉长，越靠近跷跷板频率拉得越猛。这一节把第 19 节那 15 个起点各自的这两个频率从仿真器里读出来，再回头看第 19 节真算出来的一步是不是按它排的。**没有训练，不用模型，没有走时间步；只算力，12 960 次。**

结果在 `data/20261211_collective_spectrum/`（`SPECTRUM.npz`、`SPECTRUM.json`），图和动画在 `figures/20261211_collective_spectrum/`，程序是 `planner/spectrum.py`（算）、`figures/spectrum.py`（读出两个频率、画图、做动画）。为了能单独算力，`datagen/simulate.py` 里把"搭起仿真器的力程序"单独写成了 `force_model`（`run` 里原来那几行挪了过去；重跑两次存下的一步，粒子位置逐位相同），`planner/pairs.py` 里把"一对喇叭的旋钮怎么定"单独写成了 `pair_commands`（重新出题，401 项全部和原来相同）。

### 怎么算

- **起点和喇叭的开法**同第 19 节：15 个起点，只开一对相对的喇叭，强弱 1，8 个方向，波峰或者波谷压在团上。**音调**换成表里全部 54 个（100 kHz–2.75 MHz，每 50 kHz 一个）。15 × 54 × 8 × 2 = 12 960 组旋钮，每组在起点的粒子位置上用仿真器自己的力程序算一次（和造样本、第 19 节用的是同一个：所有粒子的振动联立求解，带传播延迟）。粒子不动，所以不是仿真，只是"此刻受什么力"。
- **整团振得有多齐。** 每组记两样：全团粒子的体积振动加起来（一起呼吸的那一份）；沿连线方向"这一头减那一头"的那一份（跷跷板的那一份）。两样都除以"同一批泡各振各的、互不影响"时的值：大于 1 = 被整团放大，小于 1 = 被整团压住。
- **两个频率怎么读。** 波峰压在团上时，"一起呼吸的那一份 ÷ 各振各的"最大的那个音调 = 这个团的一起呼吸频率；波谷压在团上时，"跷跷板的那一份 ÷ 各振各的"最大的那个音调 = 跷跷板频率（8 个方向各读一个，取中位数）。
- **这一刻的力想让团怎么变（下面叫"趋势"）。** 每个粒子的速度按 声力 ÷ 水的阻力 估（不管粒子互相顶着、粘着），算出团沿连线、垂直方向各自伸缩得多快，换成"一步（0.102 秒）多少 %"；另算团里有多大一份（按泡数）正被往外推。它比真算的一步大得多（见下），只看方向和相对大小。

核对：重新联立求解得到的振动和力程序内部用的那一份对过（用它重算主声力，和力程序自己给的相对差 0）；联立方程离"解不出来"最近的一次，检查值 0.060（仿真器的警戒线 0.001）。

### 每个团的两个频率

| 档 | 起点（种子 / 第几步） | 泡数 | 团的半径（微米） | 一起呼吸（MHz；放大几倍） | 跷跷板（MHz；8 个方向的范围；放大几倍） | 公式给的（MHz） |
|---|---|---|---|---|---|---|
| 小 | 192 / 5 | 199 | 11.2 | 0.50（10.5×） | 1.05（1.05–1.30；5.5×） | 0.47 / 0.90 |
| 小 | 307 / 10 | 195 | 13.0 | 0.50（9.3×） | 1.02（1.00–1.05；4.8×） | 0.51 / 0.97 |
| 小 | 316 / 12 | 370 | 14.8 | 0.40（13.0×） | 0.85（0.85–0.90；6.6×） | 0.39 / 0.77 |
| 小 | 5 / 10 | 141 | 10.1 | 0.55（8.8×） | 1.20（1.20–1.40；4.0×） | 0.52 / 1.00 |
| 小 | 437 / 3 | 155 | 10.8 | 0.55（10.9×） | 1.18（1.15–1.25；4.6×） | 0.52 / 0.99 |
| 中 | 169 / 15 | 1131 | 22.4 | 0.30（6.5×） | 0.60（0.60–0.60；9.0×） | 0.28 / 0.55 |
| 中 | 423 / 14 | 1230 | 21.8 | 0.30（5.9×） | 0.57（0.55–0.60；9.1×） | 0.26 / 0.52 |
| 中 | 7 / 0 | 714 | 21.0 | 0.35（11.8×） | 0.65（0.65–0.75；6.6×） | 0.34 / 0.66 |
| 中 | 468 / 4 | 1050 | 21.3 | 0.30（10.3×） | 0.60（0.60–0.65；9.3×） | 0.28 / 0.56 |
| 中 | 48 / 11 | 1007 | 21.2 | 0.30（11.3×） | 0.60（0.60–0.60；10.4×） | 0.29 / 0.57 |
| 大 | 65 / 13 | 1839 | 39.0 | 0.25（6.2×） | 0.45（0.45–0.50；9.8×） | 0.29 / 0.57 |
| 大 | 480 / 17 | 1868 | 32.4 | 0.25（17.1×） | 0.45（0.45–0.50；11.7×） | 0.26 / 0.52 |
| 大 | 470 / 8 | 1944 | 33.4 | 0.25（14.6×） | 0.50（0.50–0.55；9.6×） | 0.26 / 0.51 |
| 大 | 304 / 2 | 1640 | 34.4 | 0.25（5.5×） | 0.53（0.45–0.60；6.5×） | 0.29 / 0.57 |
| 大 | 103 / 7 | 1625 | 32.8 | 0.25（6.8×） | 0.47（0.45–0.50；8.8×） | 0.28 / 0.56 |

"放大几倍" = 在这个频率上整团的振动是同一批泡各振各的时的几倍。"公式给的"两个数是一起呼吸 / 跷跷板。

- **团越大，两个频率越低。** 小的团：一起呼吸 0.40–0.55 MHz，跷跷板 0.85–1.20 MHz；中等的团：0.30–0.35 和 0.57–0.65 MHz；大的团：0.25 和 0.45–0.53 MHz。跷跷板频率是一起呼吸的 1.8–2.2 倍。
- **远高于这两个频率时，团里的泡几乎振不起来。** 2.75 MHz 时全团的体积振动只有各振各的时的 1.3–1.9 %（小）、0.4–0.9 %（中）、0.5–0.6 %（大）；跷跷板的那一份剩 6–11 %、2–5 %、1.8–2.6 %。泡互相拖着，每个粒子都被压住，靠里的压得更狠：典型的中团、大团在 2.75 MHz 波峰时，靠里的一半粒子剩 0.7 %、0.6 %，靠外的一半剩 1.6 %、1.4 %（中位数）。第 19 节用的 2 和 2.75 MHz 都在这一段。
- 第 19 节的 4 个音调里，0.5 MHz 落在小团的一起呼吸、中团和大团的跷跷板附近，1 MHz 落在小团的跷跷板附近。

**和那份 PDF 里的公式对照。** 公式把团当成一团均匀的泡水混合物：频率 = f0 ÷ √(1 + 3β/x²)，β = 泡数 × 泡的半径 ÷ 团的半径，一起呼吸 x = π/2，跷跷板 x = π。f0 取仿真器里中位大小的泡（半径 1.78 微米）自己的共振频率 2.93 MHz（带壳、小振幅、不计阻尼，按仿真器里壳的参数算的）。仿真器读出的 ÷ 公式给的：一起呼吸 0.87–1.14，跷跷板 0.79–1.20。也就是公式用我们的参数算，和仿真器差不超过约 20 %；跷跷板这一项小团是仿真器偏高（6–20 %），大团是仿真器偏低（2–21 %）。公式的系数没有对过原始文献。

### 波谷压在团上：拉还是压，看音调在团自己的跷跷板频率的哪一边

- **趋势里拉得最猛的音调就是团自己的跷跷板频率**：15 个起点里 11 个在它的 ±5 % 以内，全部在 0.86–1.17 倍之间。
- **低于跷跷板频率，几乎都是顺着连线拉长**：13 个起点在它以下的音调 100 % 是拉，另外两个是 96 %、88 %。
- **高于跷跷板频率 2 倍，多数是顺着连线压扁**：小团 100 %，大团 84–97 %，中团只有 56–66 %。中团在跷跷板频率的 2–3 倍（1.2–1.85 MHz）还有一段拉，原因没有查，第 19 节的 4 个音调也没有落在这一段里。
- 还有拉的最高音调：小团 1.20–2.25 MHz，中团 1.70–1.85 MHz，大团 1.05–1.55 MHz；再高全是压。
- 这些都是起点那一刻的趋势。同一组旋钮连着保持 1 秒以后还是不是这样，第 21 节真算了：0.8 倍时一直顺着连线拉长，0.9 倍和 1.0 倍时头一步最猛、保持下去方向就丢了。

**回头看第 19 节真算出来的一步**（波谷，480 次），按"音调 ÷ 这个团自己的跷跷板频率"重排：

| 音调 ÷ 跷跷板频率 | 次数 | 顺着连线被拉长的占 | 沿连线比垂直方向多变了多少（中位数；四分位） |
|---|---|---|---|
| 0.7 以下 | 40 | 82 % | +0.25 %（+0.05…+0.63） |
| 0.7–1.3 | 120 | 88 % | **+2.34 %**（+0.37…+7.58） |
| 1.3–2 | 80 | 41 % | −0.05 %（−1.01…+0.04） |
| 2–3 | 72 | 25 % | −0.50 %（−1.57…0.00） |
| 3–4.5 | 96 | 9 % | −1.37 %（−2.64…−0.04） |
| 4.5 以上 | 72 | 4 % | −1.10 %（−2.10…−0.07） |

- 趋势和真算的一步：方向相同的占 81 %，排序的相关 +0.62（480 次）。大小差得多：趋势的中位数 4.6 %，真算的 1.0 %，因为粒子互相顶着、粘着，力不能全变成位移。
- 把 8 个方向取平均，60 个"起点 × 音调"的排序相关：和音调本身 −0.71，和"音调 ÷ 跷跷板频率"−0.76，和趋势 +0.78。三个数差得不多：这 15 个起点里团越大跷跷板频率越低，光凭这 4 个音调分不清"是音调高低在管"还是"是离跷跷板频率多远在管"。分得清的是第 19 节表里 1 MHz 那一行：同一个音调，小团被拉长（+3.25 %，1 MHz 是它跷跷板频率的 0.8–1.2 倍），大团被压扁（−1.29 %，1 MHz 是它的 1.9–2.2 倍）。

### 波峰压在团上：整体往里压；音调是呼吸频率的 1.5–4.5 倍时，一部分被往外推

- 团的半径的趋势在 99.3 % 的计算里是"缩"（6480 次里 47 次是胀），越靠近一起呼吸的频率越猛。
- 团里正被往外推的那一份（按泡数）：音调低于呼吸频率的 1.5 倍时是 0；2.5–4.5 倍时中位数 0.31（82 % 的"起点 × 音调"超过一成）；4.5 倍以上回到 0.01。每个起点被往外推得最多的音调是它呼吸频率的 2.4–4.0 倍（小团 1.4–2.0 MHz，中团 0.9–1.2 MHz，大团 0.60–0.75 MHz）。
- **第 19 节真算出来的裂开（波峰，480 次）全部出在这一段**：音调是呼吸频率的 1.5–2.5 倍时 104 次里 26 % 裂开，2.5–4.5 倍时 120 次里 28 %；1.5 倍以下 48 次、4.5 倍以上 208 次，一次都没有裂。
- 中团和大团"一起呼吸的那一份"在呼吸频率的 2.6–3.4 倍处还有第二个小峰。自己的判断：这是更高一阶的振法（团里一部分和另一部分反着振，反着振的泡互相推开），所以这一段会裂；没有专门查。

### 图和动画（`figures/20261211_collective_spectrum/`）

| 文件 | 是什么 |
|---|---|
| `fig_collective_response.png`、`.pdf` | 小、中、大各一个典型起点（同第 19 节动画用的三个）：整团的振动 ÷ 各振各的，随音调怎么变。实线 = 一起呼吸的那一份（波峰压在团上），虚线 = 跷跷板的那一份（波谷压在团上，8 个方向平均） |
| `fig_mode_frequency` | 15 个起点的两个频率和团的半径。实心 = 一起呼吸，空心 = 跷跷板（竖线 = 8 个方向的范围），灰短横 = 公式给的，横虚线 = 第 19 节的 4 个音调 |
| `fig_stretch_tendency` | 波谷：趋势（沿连线 − 垂直方向，% 每步）随"音调 ÷ 跷跷板频率"怎么变，每个起点一条线。纵轴 ±1 % 以内按线性画，之外按对数画 |
| `fig_measured_by_mode` | 第 19 节真算的一步按同一个横轴重排：点 = 一个起点 × 一个音调（8 个方向的中位数，竖线 = 四分位） |
| `fig_crest_outward` | 波峰：团里正被往外推的那一份随"音调 ÷ 呼吸频率"怎么变，每个起点一条线 |
| `collective_modes.mp4`（另有 `.png`、`.pdf`） | 三个典型起点的两种振法，1920 × 1080 像素，6 秒（3 个声音周期）。上排 = 各自的一起呼吸频率（0.55、0.30、0.25 MHz）、波峰压在团上；下排 = 各自的跷跷板频率（1.15、0.60、0.50 MHz）、波谷压在团上，用放大最多的那个方向，细线 = 连线。每个圆 = 一个粒子（一组 16 个泡）；红 = 这一刻在胀，蓝 = 在缩，深浅 = 相对这个团里振得最大的那个粒子。圆的大小跟着变是为了看得清（最多 ±18 %），不是真实的幅度 |
| `COLLECTIVE_SPECTRUM.json` | 上面全部的数 |

### 用时，在哪里跑的

全部在笔记本上。12 960 次力计算，同时算 5 个起点，共 7 分 25 秒（一个起点 116–175 秒，内存最多用到 745 MB）；图和动画 15 秒。服务器没有用，这一节的程序和结果也没有传上去。

### 读这些数要知道的几件事

- 音调每 50 kHz 一个：5 个大团的一起呼吸都读成 0.25 MHz，分不出彼此（读数的粗细 ±25 kHz，相当于 ±10 %）。
- 仿真器在一起呼吸频率附近的近似：每个泡"1 Pa 声压振多少"是按喇叭送来的声压（这里最多 12 kPa）查表得到的，再假定"推得大几倍就振得大几倍"联立求解。波峰压在团上、音调正好在这个频率上时，整团把振动放大了 5.5–17 倍，每个泡振得和它单独在 67–204 kPa 下一样大。这么大的振动泡还按不按比例振，仿真器没有算过：表只到 35 kPa（这几个低音调上到 35 kPa 都还按比例，中位大小的泡变化不到 0.3 %）；2.75 MHz 时中位大小的泡从 22 kPa 起不再按比例，同样大的振动折到低音调约是 64 kPa（自己估的）。所以这个频率上"有多猛"的数（放大几倍、趋势有多大）不可靠；"在哪个音调最强"读出来的是声音小时的位置，声音开大以后会不会挪也没有算。第 19 节里碰到这一条的只有"小团、0.5 MHz、波峰"（每个泡相当于单独在 22–126 kPa 下振，由 `SPECTRUM.npz` 里的放大倍数 × 团中心的声压得到）；其余各格都在 10 kPa 以内。波谷压在团上、音调在跷跷板频率附近时，团边上的声压不到 1 kPa（按条纹的间距估的），放大以后也不到 20 kPa，在按比例的范围里。
- 趋势不管接触和粘力，数值比真算的一步大（在跷跷板频率上是 +36…+399 % 每步），只看方向和相对大小。
- 团整体往波峰还是波谷去（那份 PDF 说在一起呼吸的频率处翻转）这次没有算：团正好放在波峰或者波谷上，整体受力本来就接近 0。
- 这两个频率（0.25–1.2 MHz）都在造样本用的音调范围（100 kHz–2.75 MHz）里，样本不用重造；但都低于喇叭常用的 1.5–2.75 MHz，真实喇叭在 1.5 MHz 以下能开多大还没有限值表。
- 只有 15 个起点，都是接近圆、周围空的团。泡挨得多紧（公式里的 β）决定这两个频率，仿真里长出来的团和真实的团不一定一样紧。

## 21. 音调取团自己跷跷板频率的 0.8、0.9、1.0 倍，同一组旋钮保持 10 步（"保持"测试；2026-12-11，仿真在服务器上跑）

**要回答的问题。** 第 20 节说：波谷压在团上时，音调越靠近团自己的跷跷板频率，声力越想把团顺着连线拉长。但第 19 节只真算了一步（0.1 秒），第 20 节只算了起点那一刻的力。这一节把同一组旋钮连着保持 10 步（1.02 秒），看团是不是一直顺着连线被拉下去、能不能拉成一条。

**结论先说。** 音调取 0.8 倍时，团一直顺着连线被拉长，保持得越久拉得越多；取 0.9 倍和 1.0 倍时，头一步拉得最猛，但保持下去方向就丢了：团还是不圆，可是长的方向不再跟着连线。0.8 倍拉出来的也不是一条匀称的带子：中团和大团多半是顺着连线被扯成两坨。

结果在 `data/20261211_hold_test/`（`PLANS`、`EXECUTED.npz`、`MEASURED.npz`、每一次的 `executions/case_XXX_<组>/outcome.npz`），图和动画在 `figures/20261211_hold_test/`。程序：

- `planner/pairs.py` 新加了出题的入口 `hold`（设置在 `configs/hold_test.json`）；`measure` 改成没算完的那些次也量到它停下为止（在第 19 节的结果上重量一遍，原有的每一项都相同）。
- `planner/execute.py` 能让同一组旋钮连着保持几步（`PLANS.npz` 里的 `steps`），整个当成一长步；没算完的那些次留下停下之前存的粒子位置。只算一步时和原来一样（重跑第 19 节存下的 15 次，粒子位置逐位相同）。
- `figures/pairs.py` 的动画程序改成也能放这次的结果（旋钮组的名字、标题、每隔几个时刻画一张都交给调用的一方；没算完的那一格停在最后一刻并写明时刻；团走到左上角的字上时字仍然看得见）。重画第 19 节的一段动画：数相同；最后一刻的画面只有每一格左上角那几个字的边缘略深了一点（0.2 % 的像素，因为字在泡泡上面又画了一遍），别处逐像素相同。
- `figures/hold.py`：这一节的数据图、动画和 `HOLD_TEST.json`。

### 怎么出题

- **起点**同第 19 节：15 个（小、中、大的团各 5 个）。
- **喇叭**：只开一对相对的，强弱 1，8 个方向，波谷压在团的中心（团中心的声压最多 545 Pa，中位数 120 Pa；有壁那一段里波峰处 11.8–12.0 kPa）。
- **音调**：每个起点自己的跷跷板频率（第 20 节读出来的，0.45–1.2 MHz）乘 0.8、0.9、1.0，取表里最近的音调。表里每 50 kHz 一个音调，所以实际是 0.77–0.83、0.88–0.92、1.00 倍。
- **保持**：同一组旋钮连着 10 步 = 1.02 秒（2000 个仿真小步），每 8 个小步存一次粒子位置（251 个时刻）。
- **对照**：声音全关，同样 1.02 秒。
- 一共 15 × (8 × 3 + 1) = 375 次仿真。

### 怎么量

同第 19 节，量的是主要的团里那些粒子（起点时在主要的团里的，裂开以后也都算）：

- **沿连线比垂直方向多变了多少**：团沿连线方向的大小变了百分之几，减去垂直方向变了百分之几（都按 ln 算再乘 100）。正 = 顺着连线被拉长，负 = 顺着连线被压扁。
- **被拉得最长的方向和连线差多少度**（0–90°）。差不到 22.5° 算"顺着连线"，超过 67.5° 算"横着"；方向和连线没有关系时，这两种各占 25 %。
- **变形有多大**：被拉得最长的方向比被压得最短的方向多变了多少。
- **相机画面里**由主要的团变来的最大的团：长 ÷ 宽、腰（沿长轴看，中间一半里最窄处的宽 ÷ 全长上最宽处的宽；越小越像哑铃）、裂成了几个。只对算完的那些次量。

### 结果

**沿连线比垂直方向多变了多少（中位数；括号里 = 顺着连线被拉长的那些次占几成）。** 每格 40 个数（5 个起点 × 8 个方向），"全部"那一行 120 个；没算完的那些次用到它停下为止。

| 音调 ÷ 跷跷板频率 | 团 | 1 步以后 | 2 步 | 5 步 | 10 步 |
|---|---|---|---|---|---|
| 0.8 | 小 | +1.9 %（98 %） | +3.6 % | +8.1 % | +13.8 %（100 %） |
| 0.8 | 中 | +1.3 %（100 %） | +3.8 % | +31.9 % | +57.9 %（94 %） |
| 0.8 | 大 | +6.2 %（82 %） | +9.8 % | +21.9 % | +51.0 %（85 %） |
| 0.8 | 全部 | +2.5 %（93 %） | +4.9 % | +13.9 % | **+29.8 %（93 %）** |
| 0.9 | 小 | +4.6 %（98 %） | +7.9 % | +11.4 % | +15.3 %（90 %） |
| 0.9 | 中 | +32.6 %（100 %） | +27.0 % | −0.5 % | −6.5 %（45 %） |
| 0.9 | 大 | +14.8 %（82 %） | +20.9 % | +18.3 % | −9.2 %（40 %） |
| 0.9 | 全部 | **+14.2 %（93 %）** | +16.4 % | +10.1 % | +5.9 %（58 %） |
| 1.0 | 小 | +1.7 %（68 %） | +2.7 % | −0.0 % | −17.5 %（32 %） |
| 1.0 | 中 | +19.4 %（98 %） | +21.4 % | +17.2 % | +14.0 %（76 %） |
| 1.0 | 大 | +3.1 %（70 %） | +5.4 % | +4.8 % | −5.5 %（46 %） |
| 1.0 | 全部 | +10.0 %（78 %） | +12.5 % | +6.4 % | −1.3 %（50 %） |
| 声音全关 | 全部 | 0.0 % | 0.0 % | 0.0 % | 0.0 %（最大的一次 ±6.7 %） |

- **0.8 倍：一直顺着连线拉长。** 保持 10 步以后中位数 +29.8 %（中间一半的那些次 +6.3…+65.7 %），是一步时（+2.5 %）的 12 倍。15 个起点每一个的中位数都是正的（+2.2…+109.7 %），其中 9 个起点 8 个方向全部被拉长。被拉得最长的方向顺着连线的，从头到尾占 69–78 %，横着的只有 1–3 %。小团拉得少（+13.8 %），中团和大团多（+57.9 %、+51.0 %）。
- **0.9 倍：头一步最猛，保持下去方向丢了。** 一步以后中位数 +14.2 %（中团 +32.6 %），是三个倍数里最大的；到 10 步只剩 +5.9 %，中团和大团反而变成负的（−6.5 %、−9.2 %）。变形并没有消失（"变形有多大"的中位数 1 步时 28 %，10 步时 39 %），变的是方向：顺着连线的从 68 % 掉到 44 %，横着的从 2 % 涨到 26 %。小团是例外，10 步以后还是 +15.3 %、70 % 顺着连线。
- **1.0 倍：和 0.9 倍同一个走势，更散。** 一步以后 +10.0 %，10 步以后 −1.3 %（中间一半的那些次 −30.9…+18.1 %），拉长和压扁各占一半；顺着连线的从 52 % 掉到 32 %。小团 10 步以后反过来顺着连线被压扁（−17.5 %，52 % 是横着拉的）；中团还留着 +14.0 %。
- **团留在原地。** 主要的团的中心 10 步一共挪了 4.5–5.5 µm（中位数），和第 19 节"波谷压在团上时团不走"一致。

**相机画面里看到的（只算算完的那些次；起点时长 ÷ 宽是 1.16、1.08、1.18，腰是 0.75、0.76、0.77）：**

| 音调 ÷ 跷跷板频率 | 团 | 长 ÷ 宽（中位数） | 长 ÷ 宽超过 1.5 的 | 腰（中位数） | 裂成两个以上的 |
|---|---|---|---|---|---|
| 0.8 | 小 | 1.14 | 2 % | 0.76 | 0 % |
| 0.8 | 中 | **1.73** | 71 % | 0.63 | 9 % |
| 0.8 | 大 | 1.41 | 40 % | 0.66 | **42 %** |
| 0.9 | 小 | 1.17 | 5 % | 0.76 | 0 % |
| 0.9 | 中 | 1.28 | 13 % | 0.72 | 0 % |
| 0.9 | 大 | 1.74 | 70 % | 0.66 | 18 % |
| 1.0 | 小 | 1.31 | 8 % | 0.75 | 0 % |
| 1.0 | 中 | 1.25 | 15 % | 0.75 | 0 % |
| 1.0 | 大 | 1.34 | 21 % | 0.61 | 15 % |
| 声音全关 | 全部 | 1.14 | 0 % | 0.76 | 0 % |

- **0.8 倍拉出来的不是匀称的一条。** 中团在相机里确实变长了（长 ÷ 宽 1.08 → 1.73），但腰也细了（0.76 → 0.63），动画里看是顺着连线被扯成两坨、中间还连着或者刚分开。大团 42 % 在相机里已经是两个以上的团。小团在相机里看不出变化（1.14，和声音全关一样）。
- **0.9 倍的大团也变长了（1.74），但长的方向不听连线的**（顺着连线和横着各 28 %）。

### 和第 20 节的"趋势"对照

第 20 节按起点那一刻的力算，越靠近跷跷板频率，顺着连线拉的趋势越大。头一步确实是这样排的：0.9 倍（+14.2 %）和 1.0 倍（+10.0 %）比 0.8 倍（+2.5 %）大好几倍。但起点那一刻的力只管得了头一两步：团一变形，0.9 倍和 1.0 倍下它接着怎么变就不再按起点时的趋势走了。

为什么 0.8 倍稳、0.9 倍和 1.0 倍不稳，第 22 节用这次存下的粒子位置查了：团被拉长以后，它自己的跷跷板频率往下掉。0.9 倍和 1.0 倍贴得近，中团和大团多数在头一两步里就让这个频率掉到了保持的音调下面，从那以后声音沿连线方向的力变成往里推，团往回缩。0.8 倍离得远，团要被拉长 65–85 % 才掉到那里，1 秒里多数还没有到。

### 图和动画（`figures/20261211_hold_test/`）

| 文件 | 是什么 |
|---|---|
| `fig_hold_time.png`、`.pdf` | 沿连线比垂直方向多变了多少，随保持的时间怎么变。三条红线 = 三个倍数（各是 15 个起点 × 8 个方向的中位数），灰线 = 声音全关 |
| `fig_hold_direction` | 被拉得最长的方向顺着连线（差不到 22.5°）的那些次占几成，随时间怎么变。虚线 = 方向和连线没有关系时的 25 % |
| `fig_hold_end` | 保持完以后沿连线比垂直方向多变了多少：每个点 = 一个起点 × 一个方向，按倍数分组，组里小、中、大的团各一条，短横 = 中位数，最左边是声音全关 |
| `fig_hold_aspect` | 保持完以后相机画面里最大的那个团的长 ÷ 宽，排法同上 |
| `hold_<small、medium、large>_x<080、090、100>.mp4`（各另有 `.png`、`.pdf` = 最后一刻） | 9 段动画，1920 × 1080 像素，13.4 秒。同一个起点、同一个倍数，8 个方向各一格，中间一格是声音全关。底色 = 这一对喇叭的声压幅值（白 = 波谷），蓝圆 = 主要的团的粒子（一个粒子 = 一组 16 个泡），虚线 = 起点时的轮廓，细线 = 连线，角上的小图 = 通道整个宽度上的声压；右边的曲线 = 沿连线方向的大小 ÷ 垂直方向的大小（相对起点） |
| `HOLD_TEST.json` | 上面全部的数，和没算完的那些次的清单 |

动画用的起点：每一档里 25 次都算完的起点中，10 步以后的结果在三个倍数下都最接近这一档中位数的那个：小团 = 运行 307 第 10 步（195 个泡，跷跷板 1.0 MHz），中团 = 运行 48 第 11 步（1007 个泡，0.6 MHz），大团 = 运行 103 第 7 步（1625 个泡，0.5 MHz）。中团和小团和前两节动画用的不是同一个起点（前两节的中团起点这次有 11 次没算完）。

### 没算完的 16 次

375 次里 359 次算完。16 次被仿真器提前停下（停在 0.43–0.96 秒）：有粒子走到了有壁那一段通道的尽头，仿真器按自己的规则不再往下算。这 16 次里走到尽头的粒子都不属于主要的团，是画面里另外的小团；它们为什么在这几个音调下往通道一头漂，没有查。16 次分在 4 个起点：运行 468 第 4 步 11 次，运行 169、423 各 2 次，运行 470 1 次（3 个中团、1 个大团）。仿真器的停止规则、物理和起点都没有改；这些次停下之前的部分照常量，"10 步以后"和相机画面的统计不算它们（所以中团那几格是 33–38 个数、大团 1.0 倍那一格是 39 个数，不是 40 个）。

### 用时，在哪里跑的

- **仿真在服务器上**（用户 12-11 同意在服务器跑这个测试）：375 次，同时算 15 个，共 17 分 0 秒（1020 秒）。仿真这一步每次的中位数：小团 5.6 秒，中团 14 秒，大团 52 秒（最长 104 秒）。
- 传上服务器的：`worldmodel/planner/execute.py`（服务器上原来的那一份先备份在 `/workspace/scratch/backup_20261211_before_hold_test/`）、`data/20261211_hold_test/PLANS.npz`、`PLANS.json`。取回笔记本的：`EXECUTED.npz`、`execute.log`、375 个 `outcome.npz`（共 154 MB）。每一次仿真器自己的原始输出（`executions/*/sim/`，共约 340 MB）只留在服务器上。
- 出题、量形状、画图、做动画在笔记本上：量形状 2 秒，4 张数据图和 9 段动画共 4 分 17 秒。
- **笔记本和服务器算同一道题**（笔记本先试跑了两组：连线 11° 那个方向的 1.0 倍，和声音全关）：声音全关的 15 次，粒子位置相差不到 0.001 µm。开声音的 13 次里 10 次相差不到 0.3 µm；另外 3 次（运行 5、480、304）有粒子差到 8–192 µm，量出来的"沿连线比垂直方向多变了多少"是 −14.0 % 对 −13.2 %、+29.4 % 对 +29.5 %、−82.6 % 对 −91.0 %。保持 1 秒、团被扯开以后，单独一次的结果对极小的数值差别是敏感的，要看的是很多次的统计。

### 读这些数要知道的几件事

- 只试了三个倍数。0.77 倍以下没有试，不知道更低的音调是更稳还是拉不动；强弱只用了 1，保持只到 1 秒。
- "沿连线比垂直方向多变了多少"是按主要的团的全部粒子算的：团被扯成两坨、两坨顺着连线分开，这个数也是正的。所以它大不等于拉成了一条，要和相机画面里的长 ÷ 宽、腰、裂开的比例一起看。
- 0.9 倍和 1.0 倍"方向丢了"是量出来的；团是转了身还是换了一个方向重新变形，没有分开量。
- 音调每 50 kHz 一个，"0.8 倍"实际是 0.77–0.83 倍，"0.9 倍"是 0.88–0.92 倍。
- 15 个起点都是接近圆、周围空的团；起点、物理、粘力都照造样本时的设置，没有改。
- 这三个倍数对应的音调（0.35–1.2 MHz）都低于喇叭常用的 1.5–2.75 MHz，真实喇叭在这一段能开多大还没有限值表（同第 20 节）。

## 22. 保持测试里变形以后的团：它自己的跷跷板频率挪到了哪里（2026-12-11，在服务器上重算）

**要回答的问题。** 第 21 节量出来：音调取团自己跷跷板频率的 0.8 倍时团一直顺着连线被拉长，取 0.9 倍和 1.0 倍时头一步拉得最猛、保持下去方向就丢了。当时的猜测是：团被拉长以后它自己的跷跷板频率变了，原来贴着这个频率的音调落到了它的另一边。这一节不再算仿真，只用第 21 节存下的粒子位置，把每一步结束那一刻的团各自的跷跷板频率重算一遍，核对这个猜测。

**结论先说。** 猜测的主体成立，有两处要改。

- 成立的：团顺着连线被拉长，它在这个方向上的跷跷板频率就往下掉（拉长 10–30 % 掉到起点的 0.92，拉长 60 % 以上掉到 0.79）。0.9 倍下，中团全部、大团过半（57 %）在头一步（0.1 秒）里就掉到了保持的音调下面；1.0 倍下起点时就有三分之一在上面，头一步以后是 68 %。音调一落到团此刻的跷跷板频率上面，声音沿连线方向的力就从"多数朝外拉"变成"几乎全是往里推"（朝外的从 66 % 变成 2 %），团在下一步里多半往回缩（还在变长的从 82 % 变成 27 %）。
- 要改的第一处：0.8 倍不是"不会丢"，只是离得远、走得慢。频率要掉 20 % 才到保持的音调，团要被拉长 65–85 % 才掉这么多；1 秒里中团有 68 % 已经到了（到了以后同样往回缩），小团一个也没到。
- 要改的第二处：猜测里说"高过跷跷板频率，力多半变成压"。按第 20 节那样"沿连线比垂直方向"算的趋势并没有变成压：音调在上面的那些步里它仍有 68 % 是正的（沿连线 −26.0、垂直 −41.9 % 每步，两个方向都往里推，垂直方向推得更狠），可团真的变长的只有 27 %。变了号的是沿连线方向那一份力本身，看它才对得上。

所以这是一个自己会停的过程：音调固定不动，团被拉长到它的跷跷板频率掉到这个音调为止，然后不再被拉长。

结果在 `data/20261211_deformed_spectrum/`（`DEFORMED.npz`、`DEFORMED.json`、`deformed.log`），图和动画在 `figures/20261211_deformed_spectrum/`。程序：

- `planner/spectrum.py` 新加了入口 `deformed`：读保持测试每一次存下的粒子位置，在每一步结束那一刻把音调扫一遍。原来算集体响应谱的那一段改成和它共用同一段读数的代码（重算第 20 节的一个起点，11 项结果逐位相同）。
- `figures/hold_modes.py`：这一节的读数、数据图、动画和 `HOLD_MODES.json`。

### 怎么算

15 个起点 × 24 组开着声音的旋钮（8 个方向 × 3 个倍数）× 每一步结束那一刻（起点和 10 步，共 11 个时刻；没算完的那 16 次算到它停下之前的最后一步为止），一共 3896 个"状态"。每个状态做两件事：

1. **把音调扫一遍**（表里全部 54 个音调，100 kHz–2.75 MHz）：只开这一组自己那一对喇叭，波谷压在团此刻的中心，读出整团"两半反着振"的那一份比"各振各的"大多少倍（读法同第 20 节）。最大的那个音调就是团**此刻**在这个方向上的跷跷板频率。表里每 50 kHz 才有一个音调，所以另用最大的一点和左右两点配一条抛物线读它的顶点。
2. **用保持测试原样的旋钮再算一次力**（音调、强弱、先后都不动，波谷仍压在起点时的中心）。这是仿真里那一刻真正作用在团上的力。从它读两样：声音想让团沿连线、垂直连线各变大多少（正 = 朝外，不管接触和粘力）；整团"两半反着振"的节拍比"各振各的"慢了多少。

**"音调在团此刻的跷跷板频率的哪一边"按节拍慢了多少来定**：慢不到四分之一拍，音调在下面；慢过四分之一拍，在上面。道理和推秋千一样：推得比秋千自己的节拍慢，秋千跟得上；推得快，秋千就落在后面。这样定不受"每 50 kHz 一个音调"的限制。它和"保持的音调是不是高过抛物线读出的频率"在 93 % 的状态里答案相同。

一共 214 280 次力的计算（3896 × 55）。

### 结果

**团被拉长，跷跷板频率往下掉**（起点以后的 3536 个状态，按到那一刻为止"沿连线比垂直方向多变了多少"分段）：

| 到那一刻为止多变了多少 | 状态数 | 此刻的跷跷板频率 ÷ 起点时的（中位数，括号里是中间一半的范围） |
|---|---|---|
| −2…+2 % | 344 | 0.998（0.994–1.000） |
| +2…+10 % | 606 | 0.992（0.961–1.001） |
| +10…+30 % | 959 | 0.915（0.855–0.990） |
| +30…+60 % | 541 | 0.852（0.802–0.916） |
| +60 % 以上 | 297 | 0.786（0.755–0.828） |
| −10…−2 % | 205 | 0.976（0.837–1.041） |
| −30…−10 % | 298 | 0.989（0.859–1.093） |
| −30 % 以下 | 286 | 1.080（0.915–1.224） |

拉长的那一边排得整齐；顺着连线被压短的那一边散得很开（0.84–1.22），不是简单地"压短就升高"。小团是例外：0.8 倍和 0.9 倍下被拉长了 14–15 %，频率几乎没动（起点的 0.995–1.001）。

**保持的音调什么时候落到团此刻的跷跷板频率上面**（占这一格里算到那一刻的那些次的几成）：

| 倍数 | 哪些团 | 起点 | 1 步以后 | 2 步 | 5 步 | 10 步 |
|---|---|---|---|---|---|---|
| 0.8 | 全部 | 3 % | 3 % | 3 % | 16 % | 30 % |
| 0.8 | 小 | 0 % | 0 % | 0 % | 0 % | 0 % |
| 0.8 | 中 | 0 % | 0 % | 2 % | 36 % | 68 % |
| 0.8 | 大 | 10 % | 10 % | 8 % | 12 % | 28 % |
| 0.9 | 全部 | 3 % | 54 % | 58 % | 45 % | 42 % |
| 0.9 | 小 | 0 % | 5 % | 10 % | 0 % | 2 % |
| 0.9 | 中 | 0 % | **100 %** | 100 % | 56 % | 53 % |
| 0.9 | 大 | 10 % | 57 % | 65 % | 80 % | 70 % |
| 1.0 | 全部 | 32 % | 68 % | 72 % | 65 % | 61 % |
| 1.0 | 小 | 5 % | 42 % | 38 % | 28 % | 18 % |
| 1.0 | 中 | 45 % | 85 % | 95 % | 87 % | 88 % |
| 1.0 | 大 | 45 % | 78 % | 85 % | 82 % | 82 % |

0.9 倍下 40 次中团在头一步里全部越了过去：这一步里它们的跷跷板频率掉到起点的 0.83（中位数），而保持的音调是起点的 0.92。头一次落到上面那一刻，团已经被拉长了多少：0.8 倍 +75.7 %（中间一半 65.0–84.8 %，42 次），0.9 倍 +32.8 %（22.5–45.3 %，81 次），1.0 倍 +24.8 %（12.5–35.0 %，71 次）。音调离得越远，要拉得越长才到。

**音调在哪一边，决定下一步是接着拉长还是往回缩**（一步 = 一次仿真的一步，按这一步开始那一刻音调在哪一边分；3536 步）：

| | 音调在下面 | 音调在上面 |
|---|---|---|
| 步数 | 2108 | 1428 |
| 声音沿连线方向的力朝外的 | 66 % | 2 % |
| 这一步里团真的顺着连线变长的（沿连线比垂直方向多变的那个数是正的） | 82 % | 27 % |
| 这一步里多变了多少（中位数） | +1.45 % | −4.30 % |

三个倍数各自分开看都是这样：变长的占比，0.8 倍 91 % 对 28 %，0.9 倍 80 % 对 17 %，1.0 倍 65 % 对 34 %。按团的大小分开看也是：小团 83 % 对 8 %，中团 83 % 对 29 %，大团 80 % 对 28 %。

大团有一点不同：音调还在下面时，它沿连线方向的力多数也是往里的（朝外的只有 27 %），只是比垂直方向弱得多（中位数 −10.8 对 −25.0 % 每步）。团从两侧被挤得更狠，照样顺着连线变长。

**所以三个倍数各是这样的：**

- **0.8 倍**：音调比跷跷板频率低两成，起点时力不大，团慢慢被拉长，频率慢慢往下掉。中团在 0.4–0.8 秒之间越拉越快（沿连线比垂直方向多变的中位数：0.2 秒 +3.8 %，0.4 秒 +24.0 %，0.6 秒 +52.2 %，0.8 秒 +70.5 %），1.0 秒时回落到 +57.9 %；这段时间里音调落到上面的中团从 28 % 升到 68 %。一直没有越过去的 69 次，最后 99 % 是顺着连线变长的（中位数 +15.5 %）。
- **0.9 倍**：起点时离得近，力大。中团 20 毫秒拉长 8.4 %，33 毫秒 25.9 %，0.1 秒 32.6 %，频率跟着掉到了音调下面，然后往回缩：0.2 秒 +27.0 %，0.4 秒 +6.7 %，0.6 秒 −3.2 %，1.0 秒 −6.5 %。头两步里音调就在上面的那些次（含起点时已经在上面的 4 次；算完的有 74 次），最后只有 38 % 是顺着连线变长的（中位数 −9.7 %）；一直没越过去的 35 次（全是小团）100 % 变长（中位数 +21.0 %）。
- **1.0 倍**：起点时音调就压在峰上，三分之一的方向起点时已经在上面，头一步以后是 68 %。最后顺着连线变长的只有一半。

另外量了保持的音调下团的响应有多强（"两半反着振" ÷ "各振各的"，中位数）：1.0 倍起点时是 6.64，一步以后掉到 2.95，10 步以后 2.49；0.9 倍的中团 5.21 → 3.15 → 2.45（2 步）→ 1.71（4 步）；0.8 倍 2.38 → 2.61。三个倍数最后都落在 2.5–3.0：音调压在峰上时，团一步之内就变了形，响应掉了一半以上，不会一直停在峰上。

### 图和动画（`figures/20261211_deformed_spectrum/`）

| 文件 | 是什么 |
|---|---|
| `fig_modes_shift.png`、`.pdf` | 团被顺着连线拉长了多少（横）和它此刻的跷跷板频率是起点时的几成（纵）。每个点 = 一次仿真的一步结束那一刻，颜色 = 倍数，黑线 = 每一段的中位数。3536 个点里有 55 个落在图的范围外，没有画 |
| `fig_modes_side` | 随保持的时间：保持的音调已经落到团此刻的跷跷板频率上面的那些次占几成，每个倍数一条线 |
| `fig_modes_next` | 音调在下面 / 在上面的那些步：声音沿连线方向的力朝外的占几成（灰），这一步里团真的顺着连线变长的占几成（蓝） |
| `modes_small.mp4`、`modes_medium.mp4`、`modes_large.mp4`（各另有 `.png`、`.pdf` = 最后一刻） | 3 段动画，1920 × 1080 像素，13.4 秒。同一个起点、同一个方向，三个倍数各一列。上排 = 粒子在这一对喇叭的声压底色上怎么动（虚线 = 起点时的轮廓，细线 = 连线）；下排 = 这一步开始时整团"两半反着振"的响应随音调怎么变（蓝 = 此刻，灰 = 起点时，圆圈 = 此刻的跷跷板频率，竖线 = 保持的音调）；右上 = 保持的音调 ÷ 此刻的跷跷板频率随时间怎么变 |
| `HOLD_MODES.json` | 上面全部的数（按倍数、团的大小、每一步分开列） |

动画用的起点和第 21 节相同（运行 307 第 10 步、运行 48 第 11 步、运行 103 第 7 步）；方向是这个起点三个倍数都算完的方向里、10 步以后的结果最接近这个起点 8 个方向中位数的那个（连线 56°、56°、34°）。格子里写的倍数是按这一对喇叭算的（小团 0.81、0.91、1.01，中团 0.84、0.92、1.00，大团 0.88、0.99、1.10）；第 21 节出题时用的是 8 个方向平均的跷跷板频率，所以具体到一对喇叭不正好是 0.8、0.9、1.0。

### 核对

- 起点那一刻的结果和第 20 节在笔记本上存的谱对照（15 个起点 × 24 组 × 54 个音调，9 项）：相差最大的一项是每条曲线最大值的 4 × 10⁻¹¹。
- 起点那一刻，"用保持测试原样的旋钮算的"和"扫音调时同一个音调算的"相同（相差不到 5 × 10⁻¹³；这一刻两种算法的波谷都压在起点时的中心）。
- 算到的 3896 个状态和 `MEASURED.npz` 里每一次算到的时刻逐个对上；算到最后一刻的 344 次 = 开着声音、算完的 344 次。
- 服务器上的仿真器程序和笔记本上的逐个文件相同（开算前核对）。

### 用时，在哪里跑的

- **重算在服务器上**（用户 12-11 同意在服务器上重算）：45 份活（一个起点 × 一个倍数的 8 个方向是一份），同时算 15 份，共 10 分 52 秒（652 秒）；每份 94–338 秒，大团的最长。
- 传上服务器的：`worldmodel/planner/spectrum.py`（服务器上原来没有）、`worldmodel/planner/pairs.py`、`worldmodel/datagen/simulate.py`（这两个服务器上原来是旧的，先备份在 `/workspace/scratch/backup_20261211_before_deformed_spectrum/`）。开算前先用一个起点、一组旋钮、两个时刻试了一次（20 秒，试算的文件在 `/workspace/scratch/deformed_smoke_20261211.*`），起点那一刻和笔记本上存的谱相同。取回笔记本的：`DEFORMED.npz`（21 MB）、`DEFORMED.json` 和日志，校验值和服务器上的相同。
- 读数、画图、做动画在笔记本上：3 张数据图和 3 段动画共 65 秒。

### 读这些数要知道的几件事

- 力只在每一步结束那一刻算了一次，而且不管接触和粘力。0.9 倍下中团 33 毫秒就拉长了 26 %，一步（102 毫秒）里可以发生很多事，所以"这一刻的力"只能说明方向，不能拿来算下一步变多少。
- "团此刻的跷跷板频率"是把起点时属于主要的团的全部粒子当成一个整体算的。团被扯成两坨以后，响应曲线有时变成两个峰、保持的音调夹在中间（中团和小团 1.0 倍的动画里能看到）；这时"最高的峰"会在两个峰之间跳，动画右上角的曲线跟着跳。"在哪一边"按节拍算，不受这个影响。
- 往回缩以后会不会再被拉长、来回摆，没有查：保持只到 1 秒。0.9 倍的中团里，音调在上面的从头一步以后的 100 % 降到 0.5 秒以后的一半左右，说明有一部分已经回到了下面。
- 小团在 1.0 倍下没有被这一条完全说清：音调还在下面的那些步里，顺着连线变长的也只有 61 %。音调压在峰上时，"哪一边"本身就分不清。
- 顺着连线被压短的团，频率为什么散得那么开，没有查。
- 只有三个倍数、强弱 1、15 个起点、保持 1 秒，同第 21 节；起点、物理、粘力都没有改。

**自己的判断（没有验证）。** 管用的不是"音调是起点时跷跷板频率的几倍"，而是"音调在团此刻的跷跷板频率的哪一边"，而这个频率会随着团变形自己挪动。想让团一直被拉长，音调得跟着往下调，始终留在团此刻的跷跷板频率下面；这一条在第 23 节试了。

## 23. 音调跟着团走：每一步重新读团此刻的跷跷板频率，把音调定在它的 0.8 倍（2026-12-11，仿真在服务器上跑）

**要回答的问题。** 第 22 节量出来：团被拉长，它自己的跷跷板频率就往下掉；音调不动的话，迟早落到这个频率上面，团就往回缩。这一节试当时没有试的那一条：每一步开始前重新读团此刻的跷跷板频率，把音调定在它的 0.8 倍（"跟着走"），和"只在起点读一次、之后音调不变"比，看团能不能一直被拉长。

**结论先说。**

- **音调确实一直留在了下面。** 音调不变时，音调落到团此刻的跷跷板频率上面的那些次，从头一步以后的 4 % 一路涨到 10 步以后的 21 %（中团 34 %，大团 32 %）；跟着走，整个 1 秒里没有超过 2 %（中团一直是 0）。
- **团几乎不再往回缩。** 10 步以后顺着连线变长的：跟着走 98 %，音调不变 87 %（大团 98 % 对 75 %）。走完时比途中最长的时候少了 10 个点以上的：跟着走 4 %，音调不变 24 %。音调不变时最后反而顺着连线变短的 15 个（起点, 方向）里，跟着走有 13 个是变长的（中位数 −35.5 % 对 +70.8 %）。
- **但没有拉得更长。** 全部放在一起，10 步以后多变的中位数是 +15.4 % 对 +13.7 %，几乎一样。分开看差别很大：小团一样（+13.9 对 +13.4 %）；大团跟着走稳得多（+53.3 对 +20.8 %，但音调不变里拉得最长的那四分之一超过 +95 %，跟着走的那四分之一只过 +70 %）；**中团跟着走反而拉得少得多**（+5.5 对 +16.1 %；跟着走换过音调的那 17 对里是 +9.9 对 +56.0 %）。
- **新看到的一条：拉得快不快，看音调离团此刻的跷跷板频率有多近。** 音调是这个频率的 0.70–0.86 倍时，一步只拉长 0.2–1.7 %；0.86–1.0 倍时一步拉长 8–21 %（中团 25–64 %）；超过 1.0 倍，往回缩（−7 到 −17 %）。跟着走把音调一直按在 0.74–0.86 倍这一段慢的里面；音调不变时，团的频率往下掉，音调自己"漂"进了快的那一段，拉得猛，再过一两步就越了过去、往回缩。
- **"多变了多少"这个数分不出"均匀变长"和"被扯成两坨"，快的那一段多半是后一种。** 沿连线从中心把团分成两半再量（见"怎么量"）：一步里沿连线只变长 1–6 % 的步，两半相隔的距离和每一半自己的长短变得一样多，是均匀变长；一步变长 25 % 以上的 45 步，两半相隔的距离 +46 %，每一半自己只 +16 %，中间那一段的泡少了四分之一（中团的 20 步：+63 % 对 +16 %，少了三分之一以上），是从中间被扯开。`follow_medium.mp4` 左边那一格就是这样：第 4 步两半被拉开 65 个点，每一半自己只长了 20 个点，中间那一段的泡从 32 % 掉到 17 %，再一步掉到 7.5 %，团成了两坨。走完时被扯开的（中间那一段的泡不到起点时的一半）：音调不变 16 %（中团 25 %），跟着走 7 %。
- **又变长了不少、又是均匀变长的，这次只有"大团 + 跟着走"。** 10 步以后沿连线 +28.5 %，每一半自己 +24.7 %，被扯开的占 5 %。大团音调不变是 +36.0 %，但每一半自己只 +4.7 %（主要是两半被拉开）。

所以"跟着走"换来的是不往回缩、少被扯开，不是拉得快：0.8 倍这个倍数本身就在拉得慢的那一段，而快的那一段里团多半是被扯开，不是被拉长。

结果在 `data/20261211_follow_test/`（`PLANS.npz`、`PLANS.json`、`FOLLOWED.npz`、`FOLLOWED.json`、`EXECUTED.npz`、`MEASURED.npz`、`follow.log`、`executions/`），图和动画在 `figures/20261211_follow_test/`。程序：

- `planner/follow.py`（新）：出题（入口 `plan`，设置在 `configs/follow_test.json`）和"算一步、读频率、换音调"（入口 `run`）。
- `planner/execute.py`：`one_step` 的旋钮可以给成一个函数（每一步开始前拿这一刻的粒子位置现定旋钮）。这时每一步单独交给仿真器算，接着上一步结束时的粒子位置往下算。存 `EXECUTED.npz` 的那一段拿出来成了 `save`，这个测试和原来的入口共用。
- `planner/spectrum.py`：`Start` 加了 `scan`（把音调扫一遍）和 `as_is`（照给定的旋钮原样算一次力），第 22 节的重算和这个测试共用；从谱上读跷跷板频率的那几行拿出来成了 `dipole_peak`（原来在 `figures/hold_modes.py` 里），这个测试定音调、第 22 节读数用的是同一段。
- `planner/pairs.py`：`pair_commands` 可以收一份已经算好的"每片喇叭单独开时的声音"，同一个音调不用重算。
- `figures/follow.py`（新）：这一节的读数、数据图、动画和 `FOLLOW_TEST.json`。

### 怎么出题

起点和方向同第 21 节：15 个起点（小、中、大的团各 5 个）× 8 个方向，每一次只开一对相对的喇叭，两片的强弱都是 1，先后调成波谷压在主要的团起点时的中心。每个（起点, 方向）跑两种做法，各 10 步（一步 0.102 秒，共 1.02 秒），一共 240 次：

- **音调不变**（对照）：起点时读一次团的跷跷板频率，音调定在它的 0.8 倍，10 步不变。
- **跟着走**：每一步开始前重新读、重新定。

两种做法的起点读数是同一次，头一步的旋钮完全一样；波谷都留在起点时的中心不挪。两种做法只差"音调换不换"这一件事。

**怎么读、怎么定。** 读法同第 22 节：只开这一对喇叭，波谷压在团此刻的中心，把表里 54 个音调扫一遍，整团"两半反着振"的那一份比"各振各的"最大的地方（用最大的一点和左右两点配抛物线读顶点）就是团此刻在这个方向上的跷跷板频率。乘以 0.8，取表里最近的一个音调（一样近时取低的）。表里每 50 kHz 才有一个音调，所以实际用的倍数不正好是 0.8：跟着走的全部步里是 0.74–0.86（中位数 0.79）。

对照组没有直接拿第 21 节 0.8 倍那一组来用：那一组的音调是按 8 个方向平均的跷跷板频率定的，这里按这一对喇叭自己的读数定，120 次里有 46 次头一步的音调不一样。所以对照组重新跑了一遍。

每一个时刻另外用下一步要用的旋钮原样算一次力，读整团"两半反着振"的节拍比"各振各的"慢了多少：慢过四分之一拍 = 音调在团此刻的跷跷板频率上面（同第 22 节）。两种做法在每一步结束那一刻都扫了音调：一共 2576 个状态 × 54 个音调 = 139 104 次力的计算。

### 怎么量

同第 21 节：每 4.08 毫秒一个时刻（251 个），量主要的团沿连线、垂直连线各变大了多少，说"沿连线比垂直方向多变了多少"（ln × 100，正 = 顺着连线被拉长）。"一步里多变了多少"= 这一步结束时的这个数减去开始时的。

这个数只看团沿连线、垂直连线各有多大，一个团被均匀拉长和被扯成两坨，它都是正的。所以另外量三样（`planner/pairs.py` 的 `two_halves`，在每一步结束那一刻量）：沿连线方向从团的中心把团分成两半，**两半相隔的距离**（两半各自的中心之间）、**每一半自己的长短**（每一半里的粒子沿连线散开多远，两半合起来算）、**中间那一段的泡占几成**（离中心不到"整团沿连线大小的一半"的泡；一个实心的团大约三成，扯成两坨以后接近 0）。均匀拉长时前两样变得一样多、第三样不变；从中间扯开时两半相隔的距离变得多、每一半自己变得少、中间那一段空掉。"走完时被扯开"= 中间那一段的泡不到起点时的一半。

### 结果

240 次里 224 次算完；没算完的 16 次是 8 个（起点, 方向），两种做法都没算完（见下面）。两种做法都算完的有 112 对。跟着走的 120 次里真的换过音调的有 64 次（53 %；小团 32 %、中团 48 %、大团 80 %）；两种做法都算完、没换过音调的那 50 对，两种做法的结果逐位相同。

**音调落到团此刻的跷跷板频率上面的那些次占几成：**

| 做法 | 哪些团 | 起点 | 1 步以后 | 2 步 | 5 步 | 10 步 |
|---|---|---|---|---|---|---|
| 音调不变 | 全部 | 0 % | 4 % | 5 % | 13 % | 21 % |
| 音调不变 | 小 | 0 % | 0 % | 0 % | 0 % | 0 % |
| 音调不变 | 中 | 0 % | 8 % | 8 % | 15 % | 34 % |
| 音调不变 | 大 | 0 % | 5 % | 8 % | 25 % | 32 % |
| 跟着走 | 全部 | 0 % | 1 % | 0 % | 2 % | 2 % |
| 跟着走 | 小 | 0 % | 0 % | 0 % | 0 % | 0 % |
| 跟着走 | 中 | 0 % | 0 % | 0 % | 0 % | 0 % |
| 跟着走 | 大 | 0 % | 2 % | 0 % | 5 % | 5 % |

音调不变的 120 次里有 37 次落到过上面（小团 1 次、中团 14 次、大团 22 次），头一次是在 4 步以后（中位数；中间一半 3–7 步）。跟着走的大团还有零星几步在上面：那是团被扯成两坨以后的事（见"读这些数要知道的几件事"）。

**音调在哪一边，决定下一步是接着拉长还是往回缩**（按这一步开始那一刻音调在哪一边分），和第 22 节一样：

| | 音调不变，在下面 | 音调不变，在上面 | 跟着走，在下面 | 跟着走，在上面 |
|---|---|---|---|---|
| 步数 | 1036 | 132 | 1158 | 10 |
| 声音沿连线方向的力朝外的 | 58 % | 0 % | 57 % | 0 % |
| 这一步里团真的顺着连线变长的 | 90 % | 16 % | 91 % | 30 % |
| 这一步里多变了多少（中位数） | +1.03 % | −7.41 % | +1.11 % | −1.59 % |

跟着走没有改变"在下面就拉长、在上面就往回缩"这条规矩，只是把"在上面"的步数从 132 步减到了 10 步。

**10 步以后**（算完的那些次；多变了多少 = 中位数，括号里是中间一半的范围）：

| 哪些团 | 做法 | 次数 | 多变了多少 | 顺着连线变长的 | 多变 30 % 以上的 | 途中最大值（中位数） | 走完时比途中最大值少了 10 个点以上的 | 最后不止一坨的 |
|---|---|---|---|---|---|---|---|---|
| 全部 | 音调不变 | 112 | +13.7 %（2.1–50.1） | 87 % | 37 % | 28.9 % | 24 % | 14 % |
| 全部 | 跟着走 | 112 | +15.4 %（4.4–41.7） | 98 % | 36 % | 17.2 % | 4 % | 8 % |
| 小 | 音调不变 | 40 | +13.4 %（3.5–26.6） | 98 % | 20 % | 13.7 % | 2 %（1 次） | 0 % |
| 小 | 跟着走 | 40 | +13.9 %（4.4–28.6） | 100 % | 22 % | 13.9 % | 0 % | 0 % |
| 中 | 音调不变 | 32 | +16.1 %（0.3–60.7） | 88 % | 44 % | 41.0 % | 25 % | 6 % |
| 中 | 跟着走 | 32 | +5.5 %（1.1–24.9） | 97 % | 22 % | 5.5 % | 0 % | 9 % |
| 大 | 音调不变 | 40 | +20.8 %（−0.1–95.6） | 75 % | 48 % | 56.6 % | 45 % | 35 % |
| 大 | 跟着走 | 40 | +53.3 %（17.1–69.8） | 98 % | 60 % | 54.4 % | 10 % | 15 % |

**随时间**（多变了多少的中位数；中团后几步只剩还在算的那些次）：

| 哪些团 | 做法 | 0.2 秒 | 0.4 秒 | 0.6 秒 | 0.8 秒 | 1.0 秒 |
|---|---|---|---|---|---|---|
| 小 | 音调不变 | +4.7 % | +7.9 % | +9.3 % | +11.3 % | +13.4 % |
| 小 | 跟着走 | +4.9 % | +8.4 % | +10.4 % | +11.9 % | +13.9 % |
| 中 | 音调不变 | +1.0 % | +2.0 % | +4.6 % | +6.0 % | +16.1 % |
| 中 | 跟着走 | +1.0 % | +2.1 % | +4.8 % | +5.1 % | +5.5 % |
| 大 | 音调不变 | +14.6 % | +21.2 % | +20.8 % | +27.8 % | +20.8 % |
| 大 | 跟着走 | +12.3 % | +22.5 % | +29.4 % | +43.9 % | +53.3 % |

大团：音调不变的在 0.4 秒以后停在 +19 到 +28 % 之间来回，跟着走的一直往上走。中团：两种做法前 0.8 秒一样慢，音调不变的在最后两步突然跳上去（一部分漂进了快的那一段）。

**同一个（起点, 方向）两种做法比**（跟着走减音调不变，只看跟着走换过音调、两种做法都算完的 62 对）：

| 哪些团 | 对数 | 音调不变 | 跟着走 | 差的中位数（中间一半） | 跟着走多 10 个点以上的 | 少 10 个点以上的 |
|---|---|---|---|---|---|---|
| 小 | 13 | +13.2 % | +13.8 % | −1.2（−6.9 – −0.2） | 8 % | 23 % |
| 中 | 17 | +56.0 % | +9.9 % | −50.3（−77.2 – −1.8） | 18 % | 71 % |
| 大 | 32 | +61.3 % | +56.6 % | −1.0（−49.5 – +78.9） | 38 % | 47 % |

大团一对一比并不是跟着走更长：它把结果收拢了，没有往回缩的，也少了拉得特别长的。112 对全算上，跟着走多 10 个点以上的占 14 %，少 10 个点以上的占 27 %。

**一步里拉长多少，看音调离团此刻的跷跷板频率有多近**（两种做法的每一步放在一起，按这一步开始时"音调 ÷ 团此刻的跷跷板频率"分段）：

| 音调 ÷ 此刻的跷跷板频率 | 步数（其中跟着走的） | 这一步里多变了多少（中位数） | 这一步里顺着连线变长的 | 小团 | 中团 | 大团 |
|---|---|---|---|---|---|---|
| 0.70–0.78 | 584（370） | +0.24 % | 81 % | +0.83 % | +0.08 % | +0.96 % |
| 0.78–0.82 | 1100（619） | +1.14 % | 94 % | +1.02 % | +0.34 % | +5.8 % |
| 0.82–0.86 | 389（178） | +1.71 % | 94 % | +1.23 % | +1.08 % | +7.7 % |
| 0.86–0.90 | 60（1） | +18.1 % | 97 % | +6.4 % | +64 %（7 步） | +17.9 % |
| 0.90–0.95 | 39（0） | +7.8 % | 97 % | +6.0 % | +60 %（6 步） | +12.0 % |
| 0.95–1.00 | 11（0） | +21.2 % | 82 % | — | +24.6 %（5 步） | — |
| 1.00–1.10 | 46（0） | −17.3 % | 28 % | — | +1.8 %（9 步） | −18.9 % |
| 1.10 以上 | 103（0） | −6.9 % | 14 % | −1.25 %（5 步） | −5.4 % | −9.0 % |

（不到 5 步的格子不列。）0.86 以上的步几乎全是音调不变那一种做法的：音调没动，是团的频率掉下来把这个比值抬上去的。音调不变、后来落到上面的那 37 次，起点时的比值本来就偏高（中位数 0.821，一直没落到上面的是 0.790），越过去的前一步是 0.897。

中团的这一列最能说明问题：起点时它们的跷跷板频率在 0.6 MHz 上下，0.8 倍是 0.48 MHz，夹在表里 0.45 和 0.50 两个音调中间。40 次里有 13 次起点时取到 0.50（比值高过 0.82）；其中 11 次，团的频率只掉了 1 % 上下，跟着走就把音调换成了 0.45（0.76 倍），落进一步只变 0.08 % 的那一段，团几乎不动了。音调不变的留在 0.50，比值慢慢涨过 0.86，一步拉长几十个点。

**均匀变长，还是被扯成两坨**（两种做法的每一步放在一起，按这一步里沿连线变长了多少分段；中位数）：

| 这一步里沿连线变长了多少 | 步数 | 沿连线 | 两半相隔的距离 | 每一半自己的长短 | 中间那一段的泡（变了起点时的几成） |
|---|---|---|---|---|---|
| 1–3 % | 430 | +1.8 % | +1.7 % | +1.8 % | 0 |
| 3–6 % | 233 | +4.2 % | +4.6 % | +3.7 % | 0 |
| 6–12 % | 156 | +8.2 % | +8.7 % | +6.7 % | −0.01 |
| 12–25 % | 102 | +15.5 % | +17.4 % | +10.9 % | −0.02 |
| 25 % 以上 | 45 | +38.9 % | +46.3 % | +16.4 % | −0.26 |
| 其中中团 | 20 | +54.4 % | +63.4 % | +15.6 % | −0.37 |
| 其中大团 | 25 | +33.5 % | +40.9 % | +18.5 % | −0.13 |

小团没有一步变长 12 % 以上的。一步变得越多，"两半相隔的距离"比"每一半自己的长短"多得越多；到 25 % 以上，中间那一段明显空掉。

按"音调 ÷ 团此刻的跷跷板频率"分段看同样三样（中位数；括号里是步数）：

| 音调 ÷ 此刻的跷跷板频率 | 全部：两半相隔 / 每一半自己 | 中团 | 大团 |
|---|---|---|---|
| 0.70–0.78 | +0.07 / +0.04 %（584） | +0.04 / +0.03 %（258） | +0.09 / +0.05 %（299） |
| 0.78–0.82 | +0.86 / +0.45 %（1100） | +0.34 / +0.18 %（197） | +4.6 / +3.3 %（208） |
| 0.82–0.86 | +1.39 / +1.03 %（389） | +0.90 / +0.66 %（203） | +6.5 / +5.0 %（140） |
| 0.86–0.90 | +17.8 / +7.2 %（60） | +65.1 / +15.1 %（7），中间那一段 −0.44 | +17.1 / +6.0 %（48） |
| 0.90–0.95 | +7.2 / +6.0 %（39） | +64.2 / +15.6 %（6），中间那一段 −0.44 | +23.6 / +6.2 %（14） |
| 0.95–1.00 | +19.3 / +0.2 %（11） | +26.4 / +0.2 %（5） | — |
| 1.00–1.10 | −7.6 / −4.0 %（46） | +4.4 / −4.2 %（9） | −7.6 / −3.3 %（36） |

所以上一张表里"0.86–1.0 倍一步拉长 8–21 %（中团 25–64 %）"的那一段，中团是被扯开（两半相隔的距离变的是每一半自己的 4 倍，中间那一段少了四成多），大团也偏向扯开（3–4 倍）；0.86 以下的慢的那一段才是两样差不多的均匀变长。

**走完 10 步以后**（两种做法都算完的 112 对；中位数）：

| 哪些团 | 做法 | 沿连线 | 两半相隔的距离 | 每一半自己的长短 | 中间那一段的泡 ÷ 起点时的 | 被扯开的 |
|---|---|---|---|---|---|---|
| 全部 | 音调不变 | +10.1 % | +11.1 % | +4.9 % | 0.94 | 16 % |
| 全部 | 跟着走 | +9.7 % | +10.3 % | +6.1 % | 1.00 | 7 % |
| 小 | 音调不变 | +10.0 % | +10.5 % | +6.1 % | 1.00 | 10 % |
| 小 | 跟着走 | +10.9 % | +11.0 % | +5.5 % | 1.02 | 10 % |
| 中 | 音调不变 | +8.9 % | +8.5 % | +10.3 % | 0.89 | 25 % |
| 中 | 跟着走 | +3.7 % | +4.7 % | +3.5 % | 0.95 | 6 % |
| 大 | 音调不变 | +36.0 % | +38.7 % | +4.7 % | 0.93 | 15 % |
| 大 | 跟着走 | +28.5 % | +29.1 % | +24.7 % | 0.99 | 5 % |

（"沿连线"只看沿连线这一个方向变长了多少，和前面"沿连线比垂直方向多变了多少"不是同一个数。）

### 图和动画（`figures/20261211_follow_test/`）

| 文件 | 是什么 |
|---|---|
| `fig_follow_time.png`、`.pdf` | 随时间：团沿连线比垂直方向多变了多少（中位数）。颜色 = 做法（红 = 音调不变，蓝 = 跟着走），线型 = 团的大小 |
| `fig_follow_side` | 随时间：这一步用的音调落在团此刻的跷跷板频率上面的那些次占几成，两种做法各一条线 |
| `fig_follow_end` | 每个（起点, 方向）一个点（112 个）：横 = 音调不变走完以后多变了多少，纵 = 跟着走的。斜线 = 两种做法一样 |
| `fig_follow_ratio` | 一步里多变了多少（纵）和这一步开始时"音调 ÷ 团此刻的跷跷板频率"（横），按横轴分段取中位数，小、中、大的团各一条线。灰底 = 跟着走用到的范围 |
| `fig_follow_halves` | 均匀变长还是被扯开：横 = 这一步里沿连线变长了多少，纵 = 同一步里两半相隔的距离（红）、每一半自己的长短（蓝）各变了多少（按横轴分段取中位数，两根轴都是对数）。虚线 = 均匀变长时两样该在的地方 |
| `follow_small.mp4`、`follow_medium.mp4`、`follow_large.mp4`、`follow_reversed.mp4`（各另有 `.png`、`.pdf` = 最后一刻） | 4 段动画，1920 × 1080 像素，13.4 秒。同一个起点、同一个方向，左 = 音调不变，右 = 跟着走。上 = 粒子在这一对喇叭的声压底色上怎么动（跟着走的底色每一步跟着音调换；虚线 = 起点时的轮廓，细线 = 连线；右下角写这一步用的音调和它是团此刻跷跷板频率的几倍）；下 = 这一步开始时整团"两半反着振"的响应随音调怎么变，竖线 = 这一步用的音调；右 = 两种做法的音调和团此刻的跷跷板频率随时间、团被拉长了多少随时间 |
| `FOLLOW_TEST.json` | 上面全部的数（按团的大小、做法、每一步分开列） |

动画用的（起点, 方向）：前三段是每一档里"跟着走换过音调"的那些对中，两种做法 10 步以后的结果最接近这些对的中位数的一个；第四段是"音调不变最后反而顺着连线变短"的 15 对里最典型的一个。

| 动画 | 起点 | 连线 | 音调不变 | 跟着走 |
|---|---|---|---|---|
| `follow_small` | 运行 437 第 3 步 | 11° | 0.90 MHz，+13.5 % | 0.90 → 0.95 MHz（第 4 步起），+13.8 % |
| `follow_medium` | 运行 48 第 11 步 | 124° | 0.50 MHz，+56.0 %；第 4 步（比值 0.88）一步多变了 64 个点，这一步是从中间被扯开，不是拉长（两半相隔的距离 +65 个点，每一半自己 +20 个点，中间那一段的泡从 32 % 掉到 17 %，下一步 7.5 %）；团的频率从 0.60 掉到 0.45 MHz，之后音调在上面，从 +86 % 缩回来 | 0.50 → 0.45 MHz（第 3 步起，比值 0.76），+5.7 %；团的频率停在 0.59 MHz，后 7 步没有再变 |
| `follow_large` | 运行 304 第 2 步 | 124° | 0.50 MHz，+62.1 %；第 7 步（比值 0.90）一步拉长 22 个点，之后音调落到上面，最后三步缩了 8 个点 | 0.50 → 0.45 → 0.35 → 0.25 MHz，+37.9 %；第 5 步（比值 0.78，音调在下面）缩了 17 个点，原因没有查，之后每步又拉长 2–7 个点 |
| `follow_reversed` | 运行 65 第 13 步 | 124° | 0.40 MHz，−35.5 % | 0.40 → 0.35 → 0.30 MHz，+70.8 %（途中到过 +108 %） |

### 核对

- 没换过音调的 50 对：跟着走和音调不变的 10 步结果逐位相同。
- "一步一步分开算、接着上一步的位置往下算"和第 21 节"一次算 10 步"比（笔记本上两个例子，头一步的音调相同）：粒子位置最多差 1.2 × 10⁻⁴ 微米，轮廓相同。
- 服务器上开算前先算了一个（起点, 方向）（54.5 秒）：读出的频率、定的音调和笔记本上算的相同，粒子位置逐位相同。
- 对照组和第 21 节 0.8 倍那一组比（头一步音调相同的 74 次里两边都算完的 69 次）：团的中心相差不到 0.001 微米的 53 次，不到 1 微米的 68 次，最大 2.59 微米（拉长了 191 % 的一个大团）。一步一步分开算，时间的最后一位小数和一次算 10 步的不一样（差 2 × 10⁻¹⁶ 秒），变形剧烈的那些次会把这点差别放大。
- 第 22 节的重算改成共用 `scan`、`as_is` 以后，在笔记本上重算了一个起点的一个倍数（88 个状态）：15 项结果和服务器上存的相差不到 10⁻¹³。读频率的那几行挪进 `dipole_peak` 以后重出了 `HOLD_MODES.json`：全部的数相同。

### 没算完的 16 次

8 个（起点, 方向），全是中团（运行 169 第 15 步 1 个方向、运行 423 第 14 步 2 个、运行 468 第 4 步 5 个），两种做法都没算完：有粒子到了直段的头，仿真器的墙规则把这一次停了，和第 21 节没算完的是同一类。算到它停下之前的那些步照常计入"每一步"的表，"10 步以后"的表里没有它们，所以中团是 32 对。

### 用时，在哪里跑的

- **仿真在服务器上**（用户 12-11 同意在服务器上跑）：120 份活（一个（起点, 方向）的两种做法是一份），同时算 15 份，共 37 分 6 秒（2225.7 秒）；每份 84–568 秒，大团的最长。
- 传上服务器的：`worldmodel/planner/follow.py` 和 `configs/follow_test.json`（新）、`worldmodel/planner/execute.py`、`pairs.py`、`spectrum.py`（换成新的，原来的先备份在 `/workspace/scratch/backup_20261211_before_follow_test/`）、出好的题（`PLANS.npz`、`PLANS.json`）。试算的文件在 `/workspace/scratch/follow_smoke_20261211*`。取回笔记本的：`FOLLOWED.npz`（14 MB）、`FOLLOWED.json`、`EXECUTED.npz`、日志和 240 次各自的 `outcome.npz`（98 MB），校验值和服务器上的相同；仿真器每一步自己的输出（`step_XX/sim`）留在服务器上。服务器上的 `spectrum.py` 是这次算的时候用的那一份，笔记本上的后来多了一段说明文字，程序本身相同。
- 出题、量形状、画图、做动画在笔记本上：5 张数据图和 4 段动画共 102 秒。"两半"那三样是后来加的：加了以后原来的 4 张数据图和 4 段动画逐字节不变，`FOLLOW_TEST.json` 里原有的数一个没变。

### 读这些数要知道的几件事

- **表里每 50 kHz 才有一个音调。** 团的跷跷板频率在 0.45–0.6 MHz 时，相邻两个音调在"音调 ÷ 跷跷板频率"上差 0.08–0.11，"0.8 倍"只能取到 0.74–0.86 倍之间的某一个，而这一段里一步拉长多少差了七倍（+0.24 % 对 +1.71 %）。中团"跟着走拉得少"主要是这件事，不是"跟着走"这个做法本身的毛病。
- **"越近越快"那张表是把两种做法的步放在一起数出来的，不是专门安排的对照。** 落在 0.86 以上的步，都是已经在变形、频率正在往下掉的团。专门安排的对照在第 21 节：同样的起点，0.9 倍头一步的拉长比 0.8 倍大得多（中团 0.1 秒 +32.6 %）。两处说的是同一件事，但 0.86–1.0 这一段里每一格只有 5–60 步。
- **团被扯成两坨以后，这个读法不够用。** 这时响应曲线有两个峰，读法只取最高的那个，按它定的音调可能正好夹在两个峰中间。`follow_reversed` 里跟着走的那一边就是这样：拉到 +108 % 以后扯成两坨，音调落在 0.30 MHz，之后回到 +71 %。跟着走走完时比途中最大值少了 10 个点以上的有 4 次，全是大团。
- **一步只读一次。** 一步是 0.102 秒，第 22 节看到中团 33 毫秒就能拉长 26 %。这次倍数取 0.8、走得慢，一步读一次够用；倍数取得更近，就不够了。
- **波谷没有跟着团挪**，一直留在起点时的中心（两种做法都是）。团的中心在 1 秒里挪了多少、对结果有多大影响，没有查。
- 只有倍数 0.8、强弱 1、15 个起点、1 秒；起点、物理、粘力都没有改。中团只有 32 对。

**自己的判断（没有验证）。** "不往回缩"和"拉得快"是两件事，这次只做到了前一件；而且不往回缩不等于一直在变长：大团是一直在变长，中团是停在 +5 % 上下不动。"拉得快"本身也要打折扣：音调贴到团此刻跷跷板频率的 0.86–1.0 倍时变得快，但那一段里中团、大团多半是从中间被扯开；第 24 节算了声力本身的样子，越靠近这个频率，力越是"把两半推开、把每一半往里压"。所以把音调贴得更近、读得更勤（例如倍数取 0.9、每 20 毫秒读一次），换来的更可能是扯开得更快，不是拉得更长，这一条不再当作下一步的首选。想要"长而不裂"，这次的数里只有大团 + 0.8 倍跟着走做到了。

## 24. 集体模态这一段从头到尾走一遍：流程图和动画（2026-12-11，笔记本）

**这一节做什么。** 第 20–23 节一节只看一件事。这一节不做新的仿真，把这一段的整个过程用同一个团串起来看：声音怎么压在团上 → 整团怎么振 → 声力往哪边使 → 团真的怎么变 → 变了以后又怎样。另外补上第 23 节留下的一问：音调靠近团自己的跷跷板频率时，团为什么是被扯开而不是被拉长。办法是把声力本身拆开看：它是在把整团均匀拉长，还是只在把两半推开。

**结论先说。**

- **过程是一个圈。** 声压为零的线压在团上，团的两半受的声压一正一负 → 两半的泡一边胀一边缩（跷跷板）→ 胀缩得多厉害、跟不跟得上声压，看音调在团自己的跷跷板频率的哪一边、离它多近 → 这决定声力是把两半往外推还是往里压 → 团一变形，它自己的跷跷板频率就挪走，音调换到了另一边，力也跟着反过来。
- **音调在下面时，声力的样子是"把两半推开"，不是"把整团均匀拉长"。** 全部 15 个起点 × 8 个方向，音调在团自己跷跷板频率的 0.78–0.86 倍时，声力想让两半相隔的距离一步 +13.8 %，每一半自己的长短只 +0.7 %；0.86–0.94 倍是 +54.7 % 对 −9.8 %；0.94–1.02 倍是 +214 % 对 −159 %（中位数）。越靠近这个频率，力越是"推开两半、同时把每一半往里压"：这样的占 17 %、43 %、68 %。
- **所以变得快的那一段是扯开。** 这回答了第 23 节的那一问：把音调贴近跷跷板频率，力确实大了很多，但大的是"扯腰"的那一份。小团是例外（每一半自己也被拉长，到 1.0 倍为止）；中团最明显（0.86 倍以上，"推开两半、压每一半"的占 80–97 %）。
- **力想让团变多少，和团真的变了多少，差得很远。** 团是挤紧又互相粘着的。走全程的这个中团：音调 0.84 倍时力想让它沿连线一步 +22 %，真的只变了 +1.7 %；音调换到 0.76 倍，力想 +12 %，真的是 0.0 %（顶住了）；留在 0.50 MHz、比值涨到 0.88 倍的那一步，力想 +28.5 %，真的变了 +55.5 %（从中间断开了）。

图和动画在 `figures/20261211_modes_flow/`，算出来的力在 `data/20261211_modes_flow/`（`HALVES.npz`、`HALVES.json`）。程序：

- `planner/spectrum.py`：新入口 `halves`（每个起点 8 个方向 × 54 个音调各算一次力）；`Start` 加了 `relative_velocity`（声力想让每个粒子相对整团怎么动，从 `read` 里拿出来的）和 `halves`（把"沿连线变大"拆成两样）。
- `planner/pairs.py`：`two_halves`（量粒子位置的"两半"三样，第 23 节用）。
- `figures/pairs.py`：`pressure_map` 分出了 `pressure_wave`（带节拍的声压，画"这一刻的声压"用）。
- `figures/modes_flow.py`（新）：流程图、数据图、两段动画和 `MODES_FLOW.json`。

### 用的团，怎么算

走全程的团是运行 48 第 11 步的主要的团（中团，63 个粒子 = 1007 个泡），连线 124°，就是 `follow_medium.mp4` 的那一个；粒子位置用第 23 节存下的，不再算仿真。图上每个粒子的振动和受的力是现算的：用仿真器在一条运行里算力的同一个对象（`spectrum.Start.solve`），给定旋钮和粒子位置算一次，不推进时间。

"**声力想让团一步变多少**"= 每个粒子受的声力 ÷ 它在水里的阻力（去掉整团一起挪的那一份），按一步 0.102 秒折成百分数。它不管粒子互相顶着、粘着，是这一刻的力想让团怎么变，不是团真的会怎么变。分四样：沿连线的大小、横着连线的大小、两半相隔的距离、每一半自己的长短（后两样的分法同第 23 节：沿连线从团的中心分成两半）。整团被均匀拉长时后两样一样大；只是两半被推开时，"每一半自己的长短"是 0 或者负的。

"全部起点"的那一份：15 个起点 × 8 个方向 × 54 个音调，波谷压在团上，各算一次力（6480 次），只在起点那一刻。横轴用"音调 ÷ 这个团在这个方向上自己的跷跷板频率"（第 23 节起点时读的那个数）。

### 过程，一步一步（`fig_modes_flow`）

图分两行，每行 4 格，从左到右看。上一行是起点，下一行是音调不变、走了 4 步（408 毫秒）以后的同一个团。

| 格 | 看什么 | 起点（上一行） | 408 毫秒以后（下一行） |
|---|---|---|---|
| a、e | 这一刻的声压（底色）：声压为零的线正好压在团上，团的两半受的声压相反，每半个周期对调一次 | 底色范围 ±2 kPa | 同一对喇叭、同一个音调；团已经成了两坨（虚线 = 起点时的轮廓） |
| b、f | 同一刻每个粒子是胀还是缩：两半反着来，就是跷跷板 | 声压高的那一半是缩的（整团的节拍只比"各振各的"慢 8°，跟得上） | 声压高的那一半反而是胀的（慢了 153°，差不多反过来了） |
| c、g | 跷得多厉害随音调怎么变（整团"两半反着振"÷ 同一批泡各振各的）。圈 = 团此刻自己的跷跷板频率，竖线 = 用的音调 | 最高处在 0.597 MHz（12.5 倍）；用的 0.50 MHz 是它的 0.84 倍，在下面，这里是 3.0 倍 | 最高处掉到 0.462 MHz；音调没动，变成了它的 1.08 倍，在上面 |
| d、h | 声力想让团一步变多少（粗箭头只表示方向：红 = 变长，蓝 = 变短；数字是大小） | 沿连线 +22 %，横着 −11 %：顺着连线拉长、两边往里收。拆开看：两半相隔 +31 %，每一半自己 +0.7 % | 沿连线 −22 %，横着 −324 %（图上写"< −100 %"）：四面往里压。拆开看：每一半自己 −424 %，两半相隔还有 +46 % |

两行之间的那一步：音调留在 0.50 MHz，头三步团沿连线每步只变长 1.7、2.2、7.1 %，第 4 步一下变了 55.5 %（两半相隔 +65.1 %，每一半自己 +19.8 %，中间那一段的泡从 32 % 掉到 17 %）：从中间断开，成了两坨。

之后音调在上面，声力是往里压的，但两坨各自已经挤紧了，压不动：后面 6 步沿连线每步只变 +11.4、+2.7、+0.1、+0.7、−1.5、−2.8 %，团停在"裂成两坨"。

### 沿着真实的 10 步：力想让它变多少，它真的变了多少

同一个团、同一个方向，两种做法各自每一步开始那一刻，用这一步的旋钮、在那一刻的粒子位置上算一次力（`MODES_FLOW.json` 的 `along_the_run`）。

音调不变（一直 0.50 MHz）：

| 步 | 音调 ÷ 团此刻的跷跷板频率 | 力想：沿连线 / 横着 | 力想：两半相隔 / 每一半自己 | 真的：沿连线 | 真的：两半相隔 / 每一半自己 |
|---|---|---|---|---|---|
| 1 | 0.84 | +22 / −11 % | +31 / +1 % | +1.7 % | +1.7 / +1.9 % |
| 2 | 0.84 | +23 / −13 % | +34 / −1 % | +2.2 % | +2.1 / +2.4 % |
| 3 | 0.85 | +24.5 / −15 % | +36 / −3 % | +7.1 % | +7.5 / +6.0 % |
| 4 | 0.88 | +28.5 / −23 % | +44.5 / −10 % | +55.5 % | +65.1 / +19.8 % |
| 5 | 1.08 | −22 / −324 % | +46 / −424 % | +11.4 % | +13.2 / −1.2 % |
| 6 | 1.11 | −20 / −173 % | +8 / −241 % | +2.7 % | +3.0 / +0.1 % |
| 7–10 | 1.11–1.12 | −19 / −146 到 −76 % | +4 到 −0.4 / −216 到 −186 % | +0.1、+0.7、−1.5、−2.8 % | 同样接近 0 |

跟着走：头两步和上面一样；第 3 步起音调换成 0.45 MHz（0.76 倍），之后 8 步力想让它沿连线每步 +12 %、横着 −5 %（两半相隔 +15 %，每一半自己 +3.5 %），真的每步变了 0.3、0.0、0.0…… %：一动不动。

### 全部 15 个起点 × 8 个方向：声力本身的样子（`fig_modes_flow_force`）

起点那一刻的力，按"音调 ÷ 团自己的跷跷板频率"分段（中位数，% 每步；最后一列 = "两半被推开、同时每一半被往里压"的占几成）：

| 音调 ÷ 跷跷板频率 | 次数 | 沿连线 | 横着 | 两半相隔的距离 | 每一半自己的长短 | 推开两半、压每一半的 |
|---|---|---|---|---|---|---|
| 0.50–0.60 | 188 | −22.0 | −29.5 | −21.8 | −19.7 | 2 % |
| 0.60–0.70 | 177 | −7.5 | −18.0 | −8.6 | −6.7 | 6 % |
| 0.70–0.78 | 139 | −0.1 | −21.9 | +1.0 | −4.4 | 14 % |
| 0.78–0.86 | 135 | +8.5 | −23.2 | +13.8 | +0.7 | 17 % |
| 0.86–0.94 | 150 | +41.9 | −43.3 | +54.7 | −9.8 | 43 % |
| 0.94–1.02 | 140 | +114.3 | −147.8 | +214.0 | −158.6 | 68 % |
| 1.02–1.10 | 130 | +38.9 | −107.1 | +117.1 | −139.3 | 71 % |
| 1.10–1.25 | 265 | −10.4 | −34.3 | +5.8 | −52.4 | 47 % |
| 1.25–1.50 | 433 | −8.9 | −15.5 | −2.2 | −21.8 | 37 % |

按团的大小分开（两半相隔的距离 / 每一半自己的长短，% 每步；括号里是"推开两半、压每一半"的占比）：

| 音调 ÷ 跷跷板频率 | 小团 | 中团 | 大团 |
|---|---|---|---|
| 0.70–0.78 | +3.1 / −8.4（13 %） | +6.2 / 0.0（21 %） | −26.6 / −6.3（10 %） |
| 0.78–0.86 | +43.8 / +16.8（7 %） | +9.1 / −3.6（28 %） | −12.2 / −5.2（27 %） |
| 0.86–0.94 | +118.6 / +41.1（24 %） | +45.5 / −30.9（80 %） | −7.6 / −33.9（39 %） |
| 0.94–1.02 | +274.9 / +50.4（43 %） | +231.4 / −220.3（97 %） | +81.8 / −252.9（85 %） |
| 1.02–1.10 | +141.2 / −77.8（67 %） | +139.4 / −183.5（81 %） | +44.8 / −174.9（65 %） |
| 1.10–1.25 | +35.1 / −70.1（62 %） | +4.6 / −54.0（58 %） | −17.7 / −32.5（6 %） |

- **小团**：到 1.0 倍为止，每一半自己也是被拉长的（+17 到 +50 %），是三档里最接近"均匀拉长"的。
- **中团**：0.86 倍以上，每一半自己都是被往里压的，同时两半被推开，0.94–1.02 倍时 97 % 是这样。
- **大团**：0.94 倍以下，沿连线、横着都是往里压的（0.78–0.86 倍：沿连线 −8.6 %，横着 −18.8 %），只是横着压得更狠。真实的步里大团在这一段沿连线是变长的（第 23 节：0.78–0.82 倍每步 +4.4 %，两半相隔 +4.6 %，每一半自己 +3.3 %）。

### 图和动画（`figures/20261211_modes_flow/`）

| 文件 | 是什么 |
|---|---|
| `fig_modes_flow.png`、`.pdf` | 流程图，两行 8 格（上面那张表） |
| `fig_modes_flow_force` | 全部起点 × 方向：声力想让两半相隔的距离（红）、每一半自己的长短（蓝）一步各变多少，随"音调 ÷ 团自己的跷跷板频率"怎么变。线 = 每一段的中位数，带 = 中间一半，竖虚线 = 跷跷板频率 |
| `modes_flow_sweep.mp4`（另有 `.png`、`.pdf` = 0.50 MHz 那一刻） | 1920 × 1080 像素，12 秒。起点那一刻不动，把音调从 0.30 扫到 0.85 MHz（团自己跷跷板频率的 0.5–1.4 倍，12 个音调，每个音调放一个声音周期）。左：底色 = 这一刻的声压，粒子的颜色和大小 = 这一刻胀还是缩，箭头 = 声力想让每个粒子相对整团怎么动（每个音调各自缩放到一样长，只看方向）；右下角写这个音调下力想让两半相隔、每一半自己各变多少。右上：跷得多厉害随音调怎么变；右下：力想让两半相隔的距离、每一半自己的长短各变多少（纵轴 ±1 % 以内按线性画，之外按对数画） |
| `modes_flow_run.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，13.4 秒。真实的 10 步，左 = 音调不变，右 = 跟着走。粒子在这一对喇叭声压幅值的底色上怎么动；箭头 = 这一刻声力想让每个粒子相对整团怎么动（每张画面现算，长短按速度的平方根画，两格用同一把尺）。右上：两种做法的音调和团此刻的跷跷板频率随时间；右下：两半相隔的距离（实线）、每一半自己的长短（点线）比起点变了多少 |
| `MODES_FLOW.json` | 上面全部的数 |

扫音调的动画里能看到的：音调在跷跷板频率下面时，上半边的箭头朝一头、下半边的朝另一头（两半被推开），声压高的那一半是缩的；扫过跷跷板频率以后，声压高的那一半变成胀的，箭头变成各自朝自己那一半的中心收。真实 10 步的动画里：左边那一格 0.3–0.4 秒从中间断开，断开以后两坨各自的箭头都朝自己的中心（被压紧）；右边那一格箭头一直朝外，但团不动。

### 核对

- 改过的 `planner/spectrum.py` 算出的力和第 20 节存的集体响应谱比（同样 15 个起点 × 8 个方向 × 54 个音调，波谷压在团上）：沿连线、横着连线的两个数和整团"两半反着振"的两个数，逐位相同。
- `HALVES.npz` 里每个（起点, 方向）的跷跷板频率和第 23 节起点时读的相差不到 10⁻¹⁴ MHz。
- 流程图起点那一行的四个数和 `HALVES.npz` 里同一个（起点, 方向, 音调）的相同；`along_the_run` 的第 1 步、第 5 步就是流程图上、下两行的数。
- `figures/pairs.py` 分出 `pressure_wave`、`figures/follow.py` 加了"两半"三样以后重出了第 23 节的图：原来的 4 张数据图和 4 段动画逐字节不变。
- 图和动画都看过画面；加了 `along_the_run` 和"沿连线、横着"两列以后重出了两次，6 个图和动画文件逐字节不变。

### 用时，在哪里跑的

全部在笔记本上，没有用服务器。`spectrum halves`：6480 次力的计算，同时算 5 个起点，共 6 分 57 秒（416.6 秒），每个起点 128–144 秒。`figures.modes_flow`：流程图、数据图和两段动画共 55 秒。

### 读这些数要知道的几件事

- **"力想让团变多少"不是团会变多少。** 它不管粒子互相顶着、粘着。超过 ±100 % 的数只说明力很大，不是团真能缩没。团是挤紧的，沿连线、横着都是负的不等于团会缩（缩不动），要看几样之间差多少：横着压得比沿连线狠，团就可能顺着连线被挤长（大团在 0.8 倍就是这样）；两半相隔的数比每一半自己的大得多，就是往腰上扯。
- **走全程的只有一个团、一个方向。** "全部起点"的那一份只有起点那一刻的力，没有往下走。
- **分两半是从团的中心沿连线切的。** 团要是在别的地方更细、从别的地方断，这个量法看不全。
- **团扯成两坨以后，"整团一个跷跷板频率"的读法不够用**（同第 23 节）。下一行的"1.08 倍"是按两坨合在一起读的；这时每一坨有它自己的频率。
- **横轴离 1 远的地方不只是跷跷板在起作用。** 0.7 倍以下三档都是往里压的，这一段离团"一起呼吸"的频率近（第 20 节）。
- 扫音调的动画里箭头每个音调各自缩放过，不同音调之间箭头的长短不能比，大小看右下的曲线。

**自己的判断（没有验证）。** 泡泡团像一把挤紧、互相粘着的小珠子。音调在跷跷板频率下面时，声力是"抓住两半往两边拽"。拽得轻，粘力顶得住，团不动（这个中团 0.76 倍：力想让两半相隔 +15 %，真的 0）；拽得重，团从腰上断开（0.88 倍：力想让两半相隔 +44.5 %，真的 +65 %）。这个中团在两者之间没有看到"慢慢均匀拉长"的一档，但这只是一个团的 20 步，不能当成规律。大团能在 0.8 倍被均匀拉长，靠的不是"拽两半"，是"横着压得比沿连线狠"把它挤长。所以想把团拉长而不断，要找的是"横着压、沿连线不压"的力，不是把音调往跷跷板频率上贴；这一条是从上面几张表推出来的。第 25 节试了手上最接近的一种旋钮（垂直那一对的波峰压在团上，是四面一起压，不是只压横着的两边）。

## 25. 拉的那一对之外，再开垂直的那一对，让它的波峰压在团上（"拉 + 四面压"；2026-12-11，仿真在服务器上跑）

**这一节做什么。** 第 24 节流程图的 d 格里，声力是"顺着连线拉长（红箭头）、两边往里收（蓝箭头）"，而团真的走下去是从腰上被扯开。这一节试一个想法：把"两边往里收"的那一份加大，团是不是就被压长，而不是被扯开。先只算力，看手上的旋钮里有没有"只压两边"的；再把最接近的一种真的走 10 步，和不加的比。

**结论先说。**

- **没有"只压两边"的旋钮。** 蓝箭头不是另外一股能单独加大的力，它和"把两半推开"是同一股力（泡和泡之间的力）的两面：把拉的那一对开大一倍，四样一起变成 4 倍，样子不变。垂直那一对的波谷压在团上，是把两边往外拉，方向反了；它的波峰压在团上，是四面一起往里压，不分方向。能用的只有最后这一种：四面压，轻轻加一点。
- **只看力，轻轻加一点四面压就把"推开两半"抹掉了。** 全部 15 个起点 × 8 个方向里，声力是"两半被推开"的从 57 % 降到 27 %（垂直那一对的强弱是拉的那一对的 10 %）、10 %（15 %）、6 %（20 %）。
- **真的走 10 步（中团，5 个起点 × 8 个方向 × 4 档）：被扯开的少了，但主要是因为团不动了，不是变成了均匀变长。** 路上被扯开过的：不加 44 %（算完的 32 次里 14 次）→ 27 % → 15 % → 12 %。同时沿连线变长的中位数 +8.9 % → +3.6 % → +1.9 % → +0.1 %。"变长 10 % 以上、路上又没被扯开"的没有变多：4 → 1 → 4 → 1 次。
- **不加时被扯开的 14 个（起点, 方向），加了以后是三种样子。** 加到 15 % 时：6 个停住不动；4 个慢慢变长、1 秒内没被扯开（+11 到 +12 %，最后几步越走越快）；4 个照样被扯开，其中一个扯开得更早，扯开以后两坨又被压回去一些。
- **不加时本来没被扯开、在变长的 4 次（+13 到 +24 %），加了以后全停了**（加 10 % 时只剩 +3.7 到 +8.8 %）。

图和动画在 `figures/20261211_squeeze_test/`，数据在 `data/20261211_squeeze_test/`。程序：

- `planner/pairs.py`：`pair_commands` 多了 `squeeze`（垂直那一对的强弱是拉的那一对的几成；它的两片的先后定成和拉的那一对的第一片同时到团的中心）。
- `planner/spectrum.py`：`Start.commands` 把 `squeeze` 传下去。
- `planner/follow.py`：新入口 `squeeze`（出题）；`one_pair`、`run` 改成按题目里的组走（一组 = 一个方向 + 跟不跟着走 + 加几成），第 23 节的测试照旧能跑。
- `configs/squeeze_test.json`（新）：用哪一档的团、倍数、几档强弱、几步。
- `figures/follow.py`：`read` 可以按给定的分组取数。
- `figures/squeeze.py`（新）：一张数据图、三段动画和 `SQUEEZE_TEST.json`。

### 先只算力：手上有没有"只压两边"的旋钮

用流程图上的那个团（运行 48 第 11 步，连线 124°，0.50 MHz），起点那一刻，各种旋钮下"声力想让团一步变多少"（% 每步，量法同第 24 节）：

| 旋钮 | 沿连线 | 横着 | 两半相隔的距离 | 每一半自己的长短 |
|---|---|---|---|---|
| 流程图 d 格：拉的那一对，强弱 1 | +22.3 | −11.3 | +31.3 | +0.7 |
| 　其中声压直接推泡的那一份 | +16.2 | 0.0 | +16.7 | +14.9 |
| 　其中泡和泡之间的那一份 | +6.1 | −11.3 | +14.6 | −14.3 |
| 拉的那一对开到 2 倍 | +89.0 | −45.3 | +125.3 | +2.7 |
| 只开垂直那一对，波谷压在团上，强弱 1 | −10.2 | +20.5 | −12.0 | −6.0 |
| 只开垂直那一对，波峰压在团上，强弱 1 | −1820 | −1929 | −2131 | −1082 |
| 拉 + 垂直那一对的波峰，强弱是拉的 10 % | −1.1 | −35.7 | +4.3 | −13.8 |
| 拉 + 15 % | −26.3 | −62.4 | −25.2 | −29.1 |
| 拉 + 20 % | −60.7 | −98.7 | −65.3 | −49.9 |

- **声力分两份。** 一份是声压一边高一边低、直接把泡往低的那边推；另一份是泡自己一胀一缩也在发声，推它旁边的泡（泡和泡之间的力）。d 格里"两边往里收"的 −11.3 全部来自后一份，而这一份同时在"推开两半（+14.6）、把每一半往里压（−14.3）"。所以蓝箭头加大，扯腰的那一份跟着加大。直接推泡的那一份自己倒是均匀拉长的（两半相隔 +16.7，每一半自己 +14.9）。
- **垂直那一对的波谷压在团上**：横着是 +20.5，把两边往外拉。
- **垂直那一对的波峰压在团上**：四面一起往里压，很猛（强弱 1 时每步上千 %，所以只能加一点点）。全部 15 个起点 × 8 个方向，沿连线 −2805、横着 −2772（中位数），横着压得更狠的占 53 %：不分方向。
- **拉 + 一点四面压。** 两对用同一个音调，垂直那一对的声压和拉的那一对的错开四分之一个周期（这样整团不被推走：按力算一步最多挪 0.4 µm，别的先后会挪到 4 µm）。全部 15 个起点 × 8 个方向，"两半被推开"的占 57 % → 27 % → 10 % → 6 %（中团 68 % → 28 % → 7 % → 5 %）；横着压得比沿连线狠的占 98、98、98、93 %。

这一小节的数是临时脚本算的，没有收进程序。收进程序的是最后这一种旋钮；用程序里的新旋钮在这个团上重算，d 格和加 10、15、20 % 这四行和上表一样。

### 怎么出题

- **起点**：第 23 节的 5 个中团起点（运行 169 第 15 步、423 第 14 步、7 第 0 步、468 第 4 步、48 第 11 步），每个 8 个方向。
- **拉的那一对**：和第 23 节"音调不变"的做法是同一组旋钮。波谷压在团起点时的中心；音调取表里最接近团自己跷跷板频率 0.8 倍的那个（实际是它的 0.79 倍，中间一半 0.77–0.83）；强弱 1；10 步不变。
- **垂直那一对**（和拉的那一对的连线成 90° 的那一对）：强弱是拉的那一对的 0、10、15、20 %，波峰压在团上。压在团上的声压 0.08、1.2、1.8、2.4 kPa（中位数）。直段里最大的声压 12.0–12.2 kPa，离 30 kPa 的上限远，不用缩。
- 40 个（起点, 方向）× 4 档 = 160 次仿真，每次 10 步（1.02 秒）。

### 怎么量，怎么分

量法同第 23 节：沿连线、横着连线的大小，和"两半"三样（两半相隔的距离、每一半自己的长短、中间那一段的泡占几成）。

每一次按**全过程**分成三种：

- **路上被扯开过**：有一步里沿连线变长了 25 % 以上，或者某一步走完时中间那一段的泡不到起点时的一半（这两条线是第 23 节原有的）。后来两坨又被压回去的也算。
- **没被扯开、变长了**：走完时沿连线变长 10 % 以上。
- **没被扯开、没怎么变长**：不到 10 %。

10 % 这条线和"按全过程分"是看过这次的结果以后定的，不是事先定的。只看走完那一刻不行：运行 169 第 15 步的团加 15 %、20 % 时先被扯成两坨，两坨又被压回去，走完时中间的泡又多了，会被算成"均匀变长"（那样数是 5、3、7、3 次；按全过程是 4、1、4、1 次）。

### 结果

走完 10 步那一刻比起点变了多少（中位数，方括号里是中间一半；%）：

| | 不加 | 加 10 % | 加 15 % | 加 20 % |
|---|---|---|---|---|
| 算完的次数（各 40 次） | 32 | 33 | 33 | 34 |
| 沿连线的大小 | +8.9 [0.2, 63.2] | +3.6 [0.1, 8.9] | +1.9 [0.0, 8.4] | +0.1 [−0.6, 1.9] |
| 横着连线的大小 | −0.2 | −0.3 | −0.2 | −0.2 |
| 两半相隔的距离 | +8.5 [0.0, 73.7] | +4.7 [−0.1, 8.4] | +2.5 [−0.3, 8.2] | +0.9 [−0.7, 3.1] |
| 每一半自己的长短 | +10.3 [0.4, 23.2] | +1.8 [0.1, 13.3] | +1.8 [−0.8, 9.6] | +0.3 [−3.6, 1.5] |
| 一步里变长最多的那一步 | 7.7 [0.3, 54.5] | 1.2 [0.2, 30.1] | 0.9 [0.1, 3.0] | 0.6 [0.1, 1.0] |
| 走完时中间那一段的泡不到起点的一半 | 25 %（8 次） | 9 %（3 次） | 3 %（1 次） | 0 |
| 走完时音调在团此刻的跷跷板频率上面 | 34 % | 18 % | 9 % | 3 % |
| 起点那一刻力想：沿连线 / 横着（% 每步） | +5.7 / −14.8 | −19.4 / −41.6 | −52.2 / −88.1 | −100.3 / −136.4 |
| 团的中心挪了多远（µm） | 3.0 | 3.5 | 3.6 | 4.0 |

按全过程分（次数）：

| | 不加 | 加 10 % | 加 15 % | 加 20 % |
|---|---|---|---|---|
| 路上被扯开过 | 14（44 %） | 9（27 %） | 5（15 %） | 4（12 %） |
| 没被扯开、变长了（10 % 以上） | 4 | 1 | 4 | 1 |
| 　它们变长了多少 | +12.7 到 +23.8 % | +23.5 % | +10.9 到 +12.2 % | +13.7 % |
| 　它们最后 3 步又变长了多少 | +2.5 %（中位数） | +16.1 % | +6.0 %（中位数） | +9.7 % |
| 没被扯开、没怎么变长 | 14 | 23 | 24 | 29 |

不加时被扯开的 14 个（起点, 方向），加了以后（两边都算完的 32 对里）：

| 加到 | 没被扯开 | 更晚被扯开 | 同一步被扯开 | 更早被扯开 |
|---|---|---|---|---|
| 10 % | 5（4 个停住，1 个变长了） | 5 | 3 | 1 |
| 15 % | 10（6 个停住，4 个变长了） | 3 | 0 | 1 |
| 20 % | 11（10 个停住，1 个变长了） | 2 | 0 | 1 |

不加时没被扯开的 18 个里，加了以后新被扯开的：0、1、1 个（都是运行 7 第 0 步的方向 7）。

### 一个一个看

每格：路上第几步被扯开、走完时沿连线变了多少；没被扯开的，括号里是最后 3 步又变长了多少。

| 起点，方向 | 不加 | 加 10 % | 加 15 % | 加 20 % |
|---|---|---|---|---|
| 运行 48 第 11 步，方向 0 | 第 4 步扯开，+41.8 % | 没扯开，+2.2 %（+0.4） | 没扯开，+2.3 %（+0.5） | 没扯开，+2.0 %（+0.4） |
| 运行 48 第 11 步，方向 6（流程图的团） | 第 4 步扯开，+77.1 % | 没扯开，+3.6 %（+0.1） | 没扯开，+2.4 %（0.0） | 没扯开，+1.1 %（+0.1） |
| 运行 48 第 11 步，方向 7 | 第 4 步扯开，+83.8 % | 没扯开，+3.5 %（+0.1） | 没扯开，+3.2 %（+0.1） | 没扯开，+0.9 %（+0.1） |
| 运行 48 第 11 步，方向 5 | 第 4 步扯开，+56.0 % | 第 6 步扯开，+66.3 % | 没扯开，+1.7 %（+0.2） | 没扯开，+1.7 %（+0.2） |
| 运行 48 第 11 步，方向 4 | 第 6 步扯开，+68.8 % | 第 9 步扯开，+80.2 % | 没扯开，+10.9 %（+3.8） | 没扯开，+3.2 %（+0.5） |
| 运行 468 第 4 步，方向 0 | 第 8 步扯开，+85.4 % | 没扯开，+23.5 %（+16.1） | 没扯开，+12.2 %（+6.7） | 没扯开，+1.4 %（+0.2） |
| 运行 468 第 4 步，方向 1 | 第 7 步扯开，+83.2 % | 第 10 步扯开，+77.2 % | 没扯开，+11.8 %（+6.6） | 没扯开，+4.1 %（+1.2） |
| 运行 468 第 4 步，方向 7 | 第 9 步扯开，+87.2 % | 第 10 步扯开，+80.7 % | 没扯开，+11.7 %（+5.5） | 没扯开，+0.8 %（−0.1） |
| 运行 169 第 15 步，方向 0 | 第 6 步扯开，+54.7 % | 第 6 步扯开，+46.7 % | 第 7 步扯开，+72.2 % | 没扯开，+13.7 %（+9.7） |
| 运行 169 第 15 步，方向 1 | 第 8 步扯开，+79.6 % | 第 5 步扯开，+57.3 % | 第 4 步扯开，+33.3 % | 第 4 步扯开，+35.7 % |
| 运行 169 第 15 步，方向 7 | 第 4 步扯开，+61.4 % | 第 9 步扯开，+73.6 % | 第 7 步扯开，+60.7 % | 第 9 步扯开，+52.0 % |
| 运行 7 第 0 步，方向 0 | 第 5 步扯开，+284.2 % | 没扯开，+6.1 %（+0.9） | 没扯开，−0.7 %（+1.5） | 没扯开，−2.4 %（+0.7） |
| 运行 7 第 0 步，方向 5 | 第 1 步扯开，−17.5 % | 第 1 步扯开，−12.9 % | 没扯开，−17.1 %（+1.3） | 没扯开，−26.4 %（+1.9） |
| 运行 7 第 0 步，方向 6 | 第 1 步扯开，−10.2 % | 第 1 步扯开，+8.9 % | 第 2 步扯开，+8.4 % | 第 3 步扯开，−23.4 % |
| 运行 7 第 0 步，方向 7 | 没扯开，−7.8 %（+1.6） | 没扯开，−5.5 %（+0.2） | 第 8 步扯开，+77.2 % | 第 1 步扯开，−8.5 % |
| 运行 7 第 0 步，方向 1 | 没扯开，+22.8 %（+2.9） | 没扯开，+3.7 %（+1.6） | 没扯开，+1.3 %（+1.4） | 没扯开，−0.8 %（+1.3） |
| 运行 7 第 0 步，方向 2 | 没扯开，+12.7 %（+2.1） | 没扯开，+6.5 %（+0.8） | 没扯开，−0.2 %（+0.8） | 没扯开，−5.4 %（+0.1） |
| 运行 7 第 0 步，方向 3 | 没扯开，+23.8 %（+8.6） | 没扯开，+6.5 %（+0.7） | 没扯开，+1.9 %（+0.4） | 没扯开，0.0 %（+0.2） |
| 运行 7 第 0 步，方向 4 | 没扯开，+18.4 %（+1.6） | 没扯开，+8.8 %（+0.7） | 没扯开，+7.4 %（+1.1） | 没扯开，+1.4 %（+0.8） |

表里没有的：运行 423 第 14 步的团哪一档、哪个方向都不动（沿连线的变化不到 0.3 %）；其余 7 个（起点, 方向）不加时就不怎么动（−0.5 到 +5.1 %），加了以后也都在 −3 到 +4 % 之内。

三种样子，各有一段动画：

- **停住**（运行 48 第 11 步，`squeeze_example.mp4`）。不加：第 4 步从腰上断开，两半相隔 +89 %，每一半自己 +26 %，中间的泡剩起点时的 0.28 倍。加 10 % 就停住了：两样都只有 +3.6、+3.5 %，头 0.2 秒变完，之后是平的。
- **放慢**（运行 468 第 4 步，`squeeze_slow.mp4`）。不加：慢慢变长，第 7 步被扯开。加 10 %：同样的走法晚了 3 步，第 10 步被扯开。加 15 %：1 秒里两半相隔 +11.8 %、每一半自己 +10.7 %，两样一样大（是均匀变长的样子），没被扯开，但最后几步是越走越快的（每步 +1.2、+2.1、+1.5、+3.0 %）。加 20 %：+4 %。
- **照样扯开，再被压回去**（运行 169 第 15 步，`squeeze_apart.mp4`）。这个团每一档都被扯开，而且加了以后扯开得更早（第 8 步 → 第 5 步 → 第 4 步 → 第 4 步）。扯开以后四面压把两坨又推回去：两半相隔的距离加 15 % 时从 +84 % 回到 +39 %，加 20 % 时从 +102 % 回到 +36 %，两坨重新挨在一起，样子是弯的。

### 图和动画（`figures/20261211_squeeze_test/`）

| 文件 | 是什么 |
|---|---|
| `fig_squeeze_halves.png`、`.pdf` | a：走完以后两半相隔的距离（红）、每一半自己的长短（蓝）各比起点变了多少，按垂直那一对的强弱分 4 档；每个（起点, 方向）一个点，横杠 = 中位数；纵轴画到 115 %，一个 313 % 的点画在上沿并写出数。b：每一档算完的那些次按全过程分的三种各占几成，柱子里的数是次数 |
| `squeeze_example.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，13.4 秒。流程图上的那个团（运行 48 第 11 步，连线 124°，0.50 MHz）。上面 4 格从左到右是不加、加 10、15、20 %：粒子在声压幅值的底色上怎么动，实线 = 拉的那一对的连线，点线 = 垂直那一对的连线，虚线 = 起点时的轮廓，右下角写压在团上的声压。下面两张：两半相隔的距离、每一半自己的长短随时间，4 档各一条线 |
| `squeeze_slow.mp4` | 同样的画法。"不加时被扯开、加 15 % 时没被扯开又变长了"的 4 个（起点, 方向）里，加 15 % 时变长的多少最接近它们的中位数的一个：运行 468 第 4 步，连线 56°，0.50 MHz |
| `squeeze_apart.mp4` | 同样的画法。"每一档都被扯开"的 3 个（起点, 方向）里，加 20 % 时变长的多少最接近它们的中位数的一个：运行 169 第 15 步，连线 56°，0.50 MHz |
| `SQUEEZE_TEST.json` | 上面全部的数，每个（起点, 方向）每一档一行 |

### 核对

- 不加的那一档和第 23 节"音调不变"的做法是同一组旋钮：40 次存下来的粒子位置和第 23 节的逐位相同（相差 0.0 µm）。
- 开算前在笔记本上、服务器上各试算了一个（起点, 方向）的头 2 步：开的喇叭和强弱对（拉的那一对强弱 1，垂直那一对 0.1、0.15、0.2）；服务器上不加的那一档，旋钮（音调、幅值、先后）和粒子位置与第 23 节存的逐位相同。
- `one_pair` 改过以后，在笔记本上把第 23 节的一个（起点, 方向）重算了 3 步：音调不变的那一边粒子位置相差 0.0 µm，跟着走的那一边最多差 10⁻⁵ µm，读出的跷跷板频率到小数点后 4 位相同。
- 传上服务器的 4 个文件、取回的 `FOLLOWED.npz` 和 `EXECUTED.npz`，两边的校验值相同。
- 图和三段动画都看过画面；b 图上的次数和"一个一个看"的表逐个对过。正式文件夹里的图、动画和核对时看的那一份逐字节相同。

### 没算完的

160 次里 28 次没算完（不加 8 次，加 10、15 % 各 7 次，加 20 % 6 次），都是第 23 节没算完的那 8 个（起点, 方向）：运行 169 第 15 步 1 个方向、运行 423 第 14 步 2 个、运行 468 第 4 步 5 个，有粒子到了直段的头，仿真器的墙规则把这一次停了。运行 423 第 14 步的两个方向加了以后有的档算完了，所以每一档算完的次数不一样。

### 用时，在哪里跑的

- **仿真在服务器上**（用户 12-11 同意在服务器上跑这个测试）：40 份活（一个（起点, 方向）的 4 档是一份），同时算 15 份，共 15 分 28 秒（927.6 秒）；每份 153–518 秒。
- 传上服务器的：`worldmodel/planner/pairs.py`、`spectrum.py`、`follow.py`（换成新的，原来的先备份在 `/workspace/scratch/backup_20261211_before_squeeze_test/`）、`configs/squeeze_test.json`（新）、出好的题（`PLANS.npz`、`PLANS.json`）。试算的文件在 `/workspace/scratch/squeeze_smoke_20261211/`，日志在 `/workspace/scratch/squeeze_test_20261211.log`。取回笔记本的：`FOLLOWED.npz`、`FOLLOWED.json`、`EXECUTED.npz`、日志和 160 次各自的 `outcome.npz`（共 57 MB，取回用了 46 秒）；仿真器每一步自己的输出（`step_XX/sim`）留在服务器上（那边这个文件夹 365 MB）。服务器上没有删任何东西。
- 出题、量形状、画图、做动画在笔记本上：一张数据图和三段动画共 60 秒。"先只算力"也在笔记本上。

### 读这些数要知道的几件事

- **真正在说话的是 3 个团。** 只试了中团的 5 个起点。运行 423 第 14 步的团怎么都不动；运行 7 第 0 步是一条运行刚开始时的团，头一步就有很大的跳动（不加时方向 5、6 头一步 +34、+54 %，之后又缩回去），它的"被扯开"和别的团不是一回事；剩下 3 个团，其中运行 468 第 4 步的 8 个方向只算完 3 个。
- **"没被扯开、变长了"的不等于"能一直均匀变长"。** 加 15 % 的那 4 次只变长了 11–12 %，而且最后几步越走越快；同样的团在不加、加 10 % 时，也是先这样慢慢变长、然后被扯开的。1 秒以后它们会不会被扯开，这次不知道。
- **只有一种加法**：同一个音调、垂直的那一对、波峰压在团上、和拉的那一对错开四分之一个周期。只有一个倍数（0.8）、1 秒。
- **分类的线有一条是事后定的**（10 %）。换成 5 % 或 20 %，"没被扯开、变长了"的次数会变，"路上被扯开过"的不变。
- **波谷、波峰都没有跟着团挪**，一直留在团起点时的中心。团的中心 1 秒里挪了 3–4 µm（全部的中位数）；运行 169 第 15 步的团挪了 12–17 µm（`squeeze_apart.mp4` 的那个方向：不加 9 µm，加 10、15、20 % 是 15、18、22 µm），对它来说波谷和波峰后来已经不在团的中心了。这个团"加了以后扯开得更早"和这件事有没有关系，没有查。
- **"力想"两个数都是负的不等于团会缩**（同第 24 节）：团是挤紧的。

**自己的判断（没有验证）。** 四面压没有把"扯开"换成"均匀拉长"，它是把整件事放慢或者停住：轻了不够（加 10 % 还有 27 % 被扯开），重了团就不动（加 20 % 时中位数 +0.1 %）。中间那一档（15 %）有 4 次看起来是均匀变长，但更像是"扯开被推迟了"，因为它们越走越快。我猜的原因：团是挤紧又粘着的，要变长，里面的泡得互相错开；四面往里压的时候泡被压得更紧，错不开，所以要么不动，要么攒到某一步从腰上断开。所以靠"加压"得到"长而不裂"，按这次的结果希望不大；到现在为止做到"长而不裂"的仍然只有第 23 节的大团 + 0.8 倍跟着走。"先只算力"的表里有一条还没试过的线索：声压直接推泡的那一份本身是均匀拉长的，扯腰的是泡和泡之间的那一份。

## 26. 声阱的形状：一对喇叭是一条线，两对垂直的喇叭是一个点；团原样（紧）和摊开（松）各走一遍（2026-12-12，仿真在笔记本上跑，又在服务器上重跑了一遍）

**这一节做什么。** 第 21–25 节都是靠"拉"让团变形（音调贴着团自己的跷跷板频率），变得快的时候多半是从腰上扯开。这一节换一种做法：不拉，用外面的声阱"压"。**声阱** = 声压为零、泡泡团被推过去停住的地方。只开一对相对的喇叭、让它的波谷压在团上，声压为零的地方是一条线（**线形声阱**），团被往这条线上压；再开垂直的那一对，波谷也压在团上，两对错开四分之一个周期，声压为零的地方就只剩一个点（**点形声阱**），团被四面往这个点压。测试用 2.75 MHz，线形 10 步 → 点形 10 步 → 线形 10 步，看团是不是在长条和圆盘之间变。同时把两件事分开看：团**宽不宽**，团**松不松**。

**结论先说。**

- **声阱的力和设想的一样，真的走下来也一样。** 线形声阱只往线上压（松的中团 1 秒里宽 −48.8 %，长只 −8.9 %）；点形声阱四面一起压（还松着的大团 1 秒里宽 −27.6 %，长 −27.8 %）。
- **40 次里没有一次被扯开。** 走完时相机里都是一个团；团的中心 3 秒里最多挪了 2.3 µm。"压"不扯腰，这一点成立。
- **团必须先是松的。** 压实的中团 3 秒里宽只变了 1 % 上下；同样这些团摊开到 1.6 倍，头 1 秒宽就从 68 µm 压回到 42 µm，长宽比变成起点时的 1.49 倍。头一步里"真的变了多少 ÷ 力想让它变多少"：压实的中团 0.02，摊开的 0.89。
- **管用的是松，不是宽。** 一样宽（都是 69 µm 上下）：摊开的中团（每个粒子挨着 0.2 个邻居）宽 −48.8 %，原样的大团（挨着 5.5 个）只有 −12.9 %。一样松：139 µm 的大团 −39.7 %，不比 69 µm 的中团（−48.8 %）变得快。宽的好处在别处：摊得越宽，要压的路越长，3 秒里一直还能压。
- **"线 → 点 → 线"只走得通半圈。** 线形把松团压成长条，点形把长条往回压圆了一部分（长宽比 ÷ 起点时的：中团摊开 1.49 → 1.33，大团原样 1.13 → 1.07），但没压回圆就压实了（挨着 5.7–6.0 个邻居）。再换回线形，压实的团就不动了（长宽比 +2.0 %、+1.4 %）。每压一下，"松"就用掉一些，这个测试里没有把它弄松回去的旋钮（后来在已有的数据里找到一种，见第 27 节；和声阱接起来真算见第 28 节）。

图和动画在 `figures/20261212_trap_test/`，数据在 `data/20261212_trap_test/`（笔记本上算的那一批，下面的数都出自它）；服务器上重跑的那一批在 `data/20261212_trap_test_server/`，两批的结果一样（见"核对"）。程序：

- `planner/pairs.py`：`pair_commands` 多了 `point`（垂直那一对的强弱是头一对的几倍；它的波谷也压在团的中心，声压和头一对的错开四分之一个周期，这样声压为零的地方只剩一个点）。
- `planner/spectrum.py`：`Start.commands` 把 `point` 传下去。
- `planner/execute.py`：`one_step` 多了 `start_m`（从给定的粒子位置出发，不从这条运行存下的位置出发；摊开的团用）。
- `planner/trap.py`（新）：`plan`（出题：取起点、把团摊开、量宽度和离别的粒子、离侧壁多远）、`run`（按"线形 → 点形 → 线形"一步一步算）。
- `configs/trap_test.json`（新）：用哪两档的团、各摊开到几倍、哪两个方向、音调、强弱、每一段几步。
- `figures/trap.py`（新）：一张数据图、三段动画和 `TRAP_TEST.json`。

### 怎么出题

- **起点**：第 23 节的 5 个中团起点（运行 169 第 15 步、423 第 14 步、7 第 0 步、468 第 4 步、48 第 11 步）和 5 个大团起点（运行 65 第 13 步、480 第 17 步、470 第 8 步、304 第 2 步、103 第 7 步）。
- **原样、摊开各一份。** 摊开 = 主要的团里每个粒子（16 个泡一团）到团中心的水平距离乘一个倍数，高度不动，团外面的粒子不动。中团乘 1.6（宽 41–45 µm → 66–72 µm，和原样的大团一样宽），大团乘 2（60–81 µm → 119–162 µm）。这里的"宽"= 从上往下看的直径（水平位置的标准差 × 2√5）。摊开以后粒子互相不挨着（每个粒子挨着 0.19、0.04 个邻居，中位数），离别的粒子最近 131 µm，离侧壁最近 85 µm。
- **方向**：每个起点 2 个方向，方向 0（那一对喇叭的连线 79°）和方向 2（连线 34°）。往线上压的方向就是连线的方向，声阱那条线和它垂直。
- **旋钮**：音调 2.75 MHz（水里半个波长 269 µm），强弱 1。线形声阱 = 这一对的两片，波谷压在团起点时的中心。点形声阱 = 再加垂直的那一对（方向 4、方向 6），强弱也是 1，波谷同样压在团起点时的中心，和头一对错开四分之一个周期。三段各 10 步（各 1.02 秒），声阱一直留在团起点时的中心，不跟着团挪。
- **声压**：直段里最大的声压线形 11.9–12.0 kPa，点形 16.7–21.0 kPa（上限 30 kPa，不用缩）；团中心的声压线形最多 0.27 kPa，点形最多 0.43 kPa。开算前在一个中团上查过声阱的样子（离中心 40 µm 处）：线形是横着线 4.7 kPa、顺着线 0.09 kPa；点形是 8 个方向 4.4–4.8 kPa。
- 10 个起点 × 2 个方向 × 2 份 = 40 次仿真，每次 30 步（3.06 秒），每 8 个小步存一次粒子位置（751 个时刻）。

### 怎么量

- **宽** = 往线上压的方向（连线方向）上的大小；**长** = 顺着声阱那条线的方向上的大小。都是主要的团的粒子位置在这个方向上的标准差（按每个粒子代表几个泡加权）；写成微米时乘 2√5（均匀的球这样算出来就是直径）。"变了多少"= 100 × ln（后 ÷ 前），−48.8 就是变成原来的 0.61 倍。
- **长宽比** = 长 ÷ 宽。起点时各个团的长宽比不一样（0.80–1.24），所以图和表里用的是"长宽比 ÷ 它起点时的值"（1 = 和起点一样）。
- **每个粒子挨着几个邻居**（团有多紧）：两个粒子表面相隔不到 0.5 µm 算挨着（粘力的作用范围是 0.2 µm），取团里各粒子的平均。压实的中团是 6.4–6.7 个。
- **最大的一块**：挨着的粒子连成一块，最大的一块里的泡占全团的几成（1 = 整团连在一起）。
- **力想让团变多少**：这一步开始那一刻的声力 ÷ 水的阻力，折成一步的百分数，不管接触和粘力（同第 24 节）。

### 结果

每一栏 10 次（5 个起点 × 2 个方向），40 次全部算完。数是中位数，方括号里是中间一半；"变了多少"是这一段里变的（%）。

| | 中团，原样 | 中团，摊开 ×1.6 | 大团，原样 | 大团，摊开 ×2 |
|---|---|---|---|---|
| 起点：宽（µm） | 42.5 | 68.0 | 71.7 | 143.5 |
| 起点：每个粒子挨着几个邻居 | 6.49 | 0.19 | 5.50 | 0.04 |
| 头一步，力想让宽变 | −6.0 | −7.9 | −4.6 | −5.5 |
| 头一步，宽真的变了 | −0.2 | −7.1 | −2.1 | −5.0 |
| 　真的 ÷ 力想的 | 0.02 [0.00, 0.06] | 0.89 [0.87, 0.92] | 0.58 [0.49, 0.67] | 0.93 [0.89, 0.93] |
| **线形 10 步**：宽 | −0.9 [−1.8, −0.1] | −48.8 [−53.0, −41.8] | −12.9 [−14.2, −9.1] | −39.7 [−42.5, −23.9] |
| 　长 | +0.1 | −8.9 | −0.1 | −6.7 |
| 　走完时宽、长（µm） | 42.0、44.1 | 41.9、64.1 | 64.1、68.6 | 102.4、126.8 |
| 　长宽比 ÷ 起点时的 | 1.01 [1.00, 1.03] | 1.49 [1.40, 1.55] | 1.13 [1.09, 1.15] | 1.36 [1.21, 1.38] |
| 　挨着几个邻居 | 6.47 | 3.71 | 5.75 | 2.21 |
| **点形 10 步**：宽 | −0.1 | −5.0 | −0.7 | −27.6 [−31.0, −23.4] |
| 　长 | −0.6 | −13.7 [−17.3, −11.0] | −8.3 [−9.7, −5.6] | −27.8 [−31.9, −22.8] |
| 　走完时宽、长（µm） | 42.0、43.2 | 41.1、54.6 | 63.2、66.5 | 75.3、97.0 |
| 　长宽比 ÷ 起点时的 | 1.01 [1.00, 1.03] | 1.33 [1.25, 1.37] | 1.07 [1.03, 1.11] | 1.31 [1.23, 1.38] |
| 　挨着几个邻居 | 6.49 | 5.71 | 5.97 | 4.70 |
| **再线形 10 步**：宽 | −0.2 | −0.7 | −0.5 | −11.2 [−13.7, −10.2] |
| 　长 | +0.1 | +1.2 | +1.1 | +1.1 |
| 　走完时宽、长（µm） | 41.7、43.2 | 40.9、54.8 | 61.4、67.0 | 66.1、97.9 |
| 　长宽比 ÷ 起点时的 | 1.01 [1.00, 1.03] | 1.36 [1.29, 1.41] | 1.11 [1.06, 1.12] | 1.44 [1.38, 1.63] |
| 　挨着几个邻居 | 6.47 | 5.85 | 5.99 | 5.52 |
| 走完时相机里是一个团 | 10 次 | 10 次 | 10 次 | 10 次 |
| 走完时团的中心挪了多远（µm） | 0.76 | 0.79 | 0.76 | 0.80 |

"走完时宽、长"是各自的中位数，不是同一次的。

**松不松。** 力想让四种团的宽每步变 −4.6 到 −7.9 %，差不多；真的变了多少差了几十倍。摊开的两种头一步几乎全照着力走（0.89、0.93），原样的大团走了一半多（0.58），压实的中团几乎不动（0.02）。中团原样的 10 次里，有 2 次属于一个自己就松的团（运行 7 第 0 步，下面单说）；去掉它，剩下 8 次的宽头 1 秒 −0.4 %，3 秒 −1.0 %，最多的一次 3.1 %。

**宽不宽。** 两组对比把宽和松分开：

- 一样宽、不一样松：摊开的中团（68 µm，挨着 0.19 个）和原样的大团（72 µm，挨着 5.50 个），线形 10 步宽 −48.8 % 对 −12.9 %。
- 一样松、不一样宽：摊开的中团（68 µm）和摊开的大团（144 µm），头一步 −7.1 % 对 −5.0 %，线形 10 步 −48.8 % 对 −39.7 %。按比例，宽的不更快；按微米，宽的挪得多（1 秒里宽少了 41 µm 对 26 µm）。
- 全部 40 次放在一起，线形头 10 步宽变窄了多少：和起点时挨着几个邻居的秩相关是 −0.79，和起点时的宽是 +0.50（这个设计里宽的多半也是松的，两者自己的秩相关是 −0.72）。
- 宽的团"还能压"的时间更长：摊开的中团线形 10 步后宽已经回到 42 µm（它压实时的宽），之后不再变；摊开的大团线形 10 步后还有 102 µm，点形、再线形时还在变（−27.6 %、−11.2 %）。

**线 → 点 → 线。** 按每一次自己的长宽比数：

| | 中团，原样 | 中团，摊开 | 大团，原样 | 大团，摊开 |
|---|---|---|---|---|
| 线形那 10 步长宽比涨了 5 % 以上 | 2 | 10 | 10 | 10 |
| 其中点形那 10 步又掉了 3 % 以上 | 1 | 10 | 7 | 3 |
| 其中再线形那 10 步又涨了 3 % 以上 | 1 | 4 | 2 | 3 |

- 线形让长宽比涨了 5 % 以上的：摊开的 20 次都是，原样的大团 10 次也都是；压实的中团里只有那个自己就松的团的 2 次。
- 点形把长条往圆里压：中团摊开 10 次都是（长宽比 −10.9 %）。原因不是点形声阱"认得"长条，是宽的方向已经压实了（宽只再变 −5.0 %），只有长的方向还能压（−13.7 %）。还松着的大团摊开，点形是宽、长一起压（−27.6 %、−27.8 %），长宽比不变（0.0 %）。
- 再换回线形：压实了的就不动了（中团摊开 +2.0 %，大团原样 +1.4 %）；只有还没压实的大团摊开接着变长条（+12.5 %，10 次都涨了 3 % 以上）。
- 所以 3 秒里看到的不是"长条 ↔ 圆盘来回变"，是"一路越压越紧，压紧以前往哪边压就往哪边变"。

**自己就松的团**（运行 7 第 0 步，一条运行刚开始时的团，原样时每个粒子只挨着 2.8 个邻居；`trap_loose_start.mp4`）。不摊开它也捏得动：线形 10 步宽 −17.5 %（方向 0，41.3 → 34.7 µm）、−14.5 %（方向 2），长宽比是起点时的 1.28、1.20 倍，挨着的邻居 2.8 → 5.0、5.5 个。点形 10 步：方向 0 回到 1.09，方向 2 没回（1.29）。再线形：1.13、1.30。它夹在"压实的中团"和"摊开的中团"之间。

**最大的一块。** 走完时 40 次里 39 次整团连成一块（最大的一块占 0.98 以上）。剩下的一次（运行 65 第 13 步，方向 0，摊开）是 0.55：摊开的粒子收拢成了两坨，两坨紧靠着（相隔 1–2 µm），还没粘上，相机里是一个团。这不是扯开，是还没并拢；样子是带弯钩的，不是整齐的长条。

### 图和动画（`figures/20261212_trap_test/`）

| 文件 | 是什么 |
|---|---|
| `fig_trap_shape.png`、`.pdf` | a：长宽比 ÷ 起点时的长宽比随时间；b：每个粒子挨着几个邻居随时间。四种起点各一条线 = 这一种 10 次的中位数，色带 = 中间一半；浅灰的那一段是点形声阱，两边是线形声阱 |
| `trap_medium.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，15.9 秒。一个中团起点（运行 169 第 15 步；中团里摊开的那两次走完时的长宽比最接近中位数的一个）。上面 4 格从左到右：方向 0 的原样、摊开，方向 2 的原样、摊开；粒子在声压幅值的底色上怎么动，底色随声阱换；细线 = 声压为零的线（线形时一条，点形时两条，交点就是声阱），虚线 = 起点时的轮廓，右上角写这一刻是哪种声阱和时间。下面两张：长宽比 ÷ 起点时的、每个粒子挨着几个邻居随时间，4 格各一条线 |
| `trap_large.mp4` | 同样的画法。一个大团起点（运行 470 第 8 步，挑法同上） |
| `trap_loose_start.mp4` | 同样的画法。原样时每个粒子挨着的邻居最少的那个起点（运行 7 第 0 步，自己就松的团） |
| `TRAP_TEST.json` | 上面全部的数，每一次一行 |

色标的上端是 12 kPa（一对喇叭的波峰处）；点形声阱两对都开，离声阱远的地方比这更高，画成最深的颜色。

### 核对

- `pair_commands` 改过以后，不加 `point` 时和改之前逐位相同：第 25 节的 10 组旋钮（强弱、先后、幅值、直段里最大的声压、团中心的声压）一样。
- 摊开以后 10 个起点的粒子都在侧壁以内，离别的粒子最近 131 µm。
- 试算：一个起点（运行 169 第 15 步，方向 0）走 3 步（线形、点形、线形各 1 步），三步走完时宽比起点变了：原样的 −0.2、−0.6、−0.6 %，摊开的 −7.7、−16.2、−21.6 %（头一步力想的是 −7.0、−9.1 %）；同一个试算在服务器上的百分数相同，粒子位置的校验值摊开的那次逐位相同，原样的那次前 9 位相同。
- 全部 40 次先各走了 3 步（每段 1 步）的小样，40 次都算完；正式那一批的头一步和小样的头一步，40 次的粒子位置都逐位相同（相差 0.0 µm）。
- 正式 40 次共 1200 步，仿真器每一步自己的检查全部通过。线形时开 2 片、点形时开 4 片，强弱都是 1。
- 图和三段动画都看过画面（每段 4 张）：画的声压为零的线和底色里的白带重合。"最大的一块只占 0.55"的那一次单独按块上色画出来看过。正式文件夹里的数据图和头两段动画，和核对时看的那一份校验值相同。
- **笔记本和服务器各算了一遍，比过。** 旋钮：强弱、幅值相同，先后最多差 10⁻¹³ 弧度。粒子位置（每一次里的全部粒子）：头一步走完时 40 次里 36 次逐位相同，40 次都差不到 0.001 µm；10 步走完时最多差 0.010 µm；20 步走完时最多差 0.47 µm；30 步走完时 38 次差不到 0.1 µm，另外两次（运行 470 第 8 步、运行 480 第 17 步，方向 0，原样）各有一个粒子差 1.8、1.3 µm，其余粒子差不到 0.002 µm（这些运行里粒子最多走了 179 µm）。用同样的程序把服务器那一批量了一遍：上面表里四栏的数，除了"大团，原样"一栏里三个本来就很小的数（点形那一段的宽 −0.7 对 −0.8 %，再线形那一段的长 +1.1 对 +1.4 %、长宽比 +1.4 对 +2.0 %），都和笔记本的一样；走完时相机里同样 40 次都是一个团。

### 用时，在哪里跑的

- **仿真在笔记本上**：同时算 6 次，40 次共 19 分 48 秒（1187.8 秒），每次 81–281 秒。出题、量形状、画图、做动画也在笔记本上：一张数据图和三段动画约 2 分钟。
- **服务器上重跑的一遍**：同时算 15 次，40 次共 5 分 9 秒（309.3 秒），每次 54–180 秒，1200 步仿真器自己的检查全部通过。取回笔记本的：`TRAPPED.npz`、`TRAPPED.json`、`EXECUTED.npz`、日志和 40 次各自的 `outcome.npz`（共 64 MB，取回用了 41 秒），放在 `data/20261212_trap_test_server/`（题目 `PLANS.npz`、`PLANS.json` 是从笔记本那一批抄过去的，两边本来就相同）。
- **为什么先在笔记本上跑**：用户 12-12 先同意在服务器上跑。正式那一批在服务器上开算约 6 分钟（当时 40 次里算完 4 次）以后，服务器的登录端口连不上了（主机能 ping 通），用户让改在笔记本上跑，等服务器恢复再在服务器上跑一遍。1 小时 23 分钟后服务器重新连上，主机是刚重启的，算了一半的那一批已经停了。
- **服务器上现在有什么**：传上去的 `worldmodel/planner/pairs.py`、`spectrum.py`、`execute.py`（换成新的，原来的先备份在 `/workspace/scratch/backup_20261212_before_trap_test/`）、`planner/trap.py`、`configs/trap_test.json`（新）、出好的题；试算的文件在 `/workspace/scratch/trap_smoke_20261212/`；重跑的结果在 `data/20261212_trap_test/`（其中 `executions/` 360 MB，含没有取回的仿真器每一步自己的输出 `step_XX/sim`）；重启前算了一半的那一批改名留在 `data/20261212_trap_test/executions_interrupted_20261212/`（136 MB）；日志 `/workspace/scratch/trap_test_20261212.log`（中断的那一批）和 `trap_test_20261212_rerun.log`（重跑的）。服务器上没有删任何东西。

### 读这些数要知道的几件事

- **"摊开"是人为挪出来的。** 把粒子在水平方向上挪开，高度不动，所以是一片扁的、互相不挨着的粒子。真实里怎么得到这样的松团没有试；压实的团怎么重新变松，这个测试没有试（第 27 节在已有的数据里找到了一种旋钮，能把每个粒子挨着的邻居从 6 个降到 4 个上下，降不到这里摊开的 0–0.2 个）。
- **粒子是 16 个泡一团，摊开时它不会散。** 单个散着的泡在 2.75 MHz 下怎么走，这个测试里没有。
- **宽和松在这个设计里没有完全分开**：摊开的既更宽又更松。分开看只能靠上面那两组对比（一样宽、一样松），每组是 10 次对 10 次。
- **只有一个音调（2.75 MHz）、一个强弱、两个方向、10 个起点、3 秒。** 没有叠加低音调（仿真器一次只算一个音调）。
- **声阱没有跟着团挪**，这次不碍事：团的中心 3 秒里最多挪了 2.3 µm。
- **点形声阱离瞄准点远了不那么匀**：开算前查过一个离瞄准点 1.3 毫米的大团，离中心 40 µm 处 8 个方向的声压是 3.0–4.3 kPa（瞄准点附近是 4.4–4.8 kPa）。
- **摊开的大团收拢以后样子不规整**（`trap_large.mp4`）：先压成带尾巴的长条，再被点形声阱收成一团，不是整齐的长条或圆盘。
- **"力想"的数不等于团会怎么变**（同第 24 节）：对松的团几乎就是它，对压实的团差几十倍。

**自己的判断（没有验证）。** 这个办法的力是对的："压"不扯腰，40 次没有一次被扯开。它真正的限制是"松"只能用一次：每压一下粒子就挨得更近，挨到 5.7–6 个邻居就捏不动了。所以它做得到的是"从一团松的泡出发，一次压成想要的样子"，更像成形，不是来回变形；想来回变，缺的是一个把团重新弄松又不吹散的旋钮（第 27 节找到了一种，"压 → 弄松 → 再压"连起来还没有试）。"团越宽越好捏"这句话，宽不是原因：同样多的泡，摊得越宽就越松，能压的路越长，这才是宽的好处。我的猜测：长条能压多长，取决于开始时摊得多宽（线形声阱只压宽、几乎不压长，长留在摊开时的大小），这一条没有试。

## 27. 在已有的数据里找"把压实的团重新弄松、又不把它吹散"的旋钮（2026-12-12，在服务器上算，没有新的仿真）

**这一节做什么。** 第 26 节的结论是：线形、点形声阱每压一下，团里的粒子就挨得更近，每个粒子挨到 5.7–6 个邻居以后团就捏不动了；想来回变形，缺一组能把压实的团重新弄松的旋钮，而且弄松的时候不能把团吹散。这一节不算新的仿真，只把已经存下来的粒子位置重新量一遍，看这样的事在已有的数据里出现过没有、出现在什么旋钮下。用到的数据：正式的那一批样本（第 12 节，512 条运行，每一步 16 片喇叭的旋钮都是随机抽的），和从这批样本的起点出发的五个测试（第 19、21、23、25、26 节，共 1790 次计算）。

**结论先说。**

- **有这样的旋钮：波峰压在团上，音调按团的大小来取。** 把"音调（MHz）× 团的直径（µm）"当成一个数。这个数在 39–45 之间、团上的声压不小于 6 kPa 时，压实的团 632 步里有 517 步（82 %）一步（0.102 秒）之内每个粒子少挨了 1 个以上的邻居，相机看它还是一个团；散了的 24 步（3.8 %）。这 517 步出自 256 条不同的运行。
- **团越大，音调越低。** 直径 20–28 µm 的团最合适的是 1.6–1.7 MHz，28–36 µm 的是 1.3–1.4 MHz，36–46 µm 的是 1.0–1.1 MHz，46–58 µm 的是 0.7–0.8 MHz。记成一句话：音调（MHz）≈ 42 ÷ 直径（µm）。
- **合适的一段很窄，紧挨在"会吹散"的那一段上面。** 这个数再小一点（27–33）时 37 % 的步团散了；小于 20 或者大于 60 时团不变松（原样，或者更紧）。
- **松到什么程度**：每个粒子挨着的邻居从 6.0 个降到 4.1 个（中位数），直径变成原来的 1.21 倍。没有松到第 26 节摊开的团那样（0–0.2 个）。
- **松了以后还压得回去**：下一步如果换成高音调（这个数不小于 60），134 步里邻居回到 5.5 个、直径缩回 0.89 倍，没有一步散；团上几乎没有声音的 33 步里它就保持松着（4.3 → 4.4 个）。
- **直径 58 µm 以上的大团没有找到这样的旋钮**（第 26 节那 5 个大团是 60–81 µm）：同一段里只有 18 步，变松又没散的 4 步，散了的 7 步。
- **波谷压在团上的旋钮不会弄松**：五个测试里这一类的 1220 次计算（"拉 + 四面压"里另加了一对弱的波峰，也算在内），整次下来每个粒子少挨 1 个以上的只有 5 次。专门只开一对喇叭、波峰压在团上的测试（第 19 节）和上面一致：4 个压实的中团在 1.0 MHz（这个数是 41–45）32 次里 26 次变松，其中 17 次相机看还是一个团。

图和动画在 `figures/20261212_loosen_search/`，数据在 `data/20261212_loosen_search/`。程序：

- `planner/loosen.py`（新）：`measure`（把正式那批的每一步、每个够大的团，和五个测试的每一次计算，都量一遍）、`search`（分格子、数占比、找合适的一段、看下一步）。"每个粒子挨着几个""最大的一块"的算法原来在 `figures/trap.py` 里，挪到这里，两处用同一份。
- `figures/loosen.py`（新）：一张数据图、一段动画和 `LOOSEN_FIGURES.json`。
- `figures/trap.py`：改成从 `planner/loosen.py` 取那两样算法，画出来的数和改之前一样（见"核对"）。

### 怎么量

- **粒子、挨着**（同第 26 节）：一个粒子 = 一组 16 个泡。两个粒子表面相隔不到 0.5 µm 算挨着（粘力的作用范围是 0.2 µm）。"每个粒子挨着几个邻居" = 团里各粒子的平均，越小越松。
- **一行 = 正式那批里一步里的一个团。** 一步开始那一刻，粒子中心落在相机画面里同一个团的轮廓里的那些粒子算一群；少于 10 个粒子的团不量。同一群粒子在这一步开始、结束两个时刻各量一次：每个粒子挨着几个、直径、挨着的粒子连成的最大的一块占几成。一共 52,509 行，出自 475 条运行（其余 37 条里，3 条一步都没有走完，34 条的画面里没有粒子数够 10 个的团）。
- **直径** = 这群粒子的中心在水平方向上的标准差 × 2√5（均匀的球这样算出来就是它的直径；和第 26 节的"宽度"是同一种算法）。它是按粒子位置算的，不是相机量的。**厚度** = 上下方向的标准差 × 2√5。直径、厚度"变了多少" = 100 × ln（后 ÷ 前），和第 26 节一样：+19.4 就是变成原来的 1.21 倍，+53.9 是 1.71 倍，−12.2 是 0.89 倍。
- **只看干净的行**（47,201 行）：团没有碰到画面的边；这一步开始、结束时都没有别的粒子挨上它；结束时相机里装着它的那个团没有混进别的泡。这样量到的变化是这个团自己的，不是和别的团并到一起造成的。
- **压实的** = 这一步开始时每个粒子挨着不少于 5.5 个（16,059 行）。
- **波峰压在团上** = 这一步的旋钮下，这群粒子所在处的声压幅值按泡数平均不小于 6 kPa（10,059 行）。声压是用存下来的旋钮（16 片各自的强弱、先后）重新算的；一片喇叭开到最大时对准点处是 6 kPa，一对喇叭的波峰处是 12 kPa。
- **变松了** = 这一步里每个粒子少挨了不少于 1 个。**没散** = 这一步结束时，相机画面里装着这群粒子最多的那个团，还装着它们不少于 95 % 的泡。
- **合适的一段** = 把"压实的、波峰压在团上"的步按"音调 × 直径"每 3 MHz·µm 分一格，"变松了又没散"不少于 70 %、"散了"不多于 5 % 的那些格子。
- **五个测试**：每一次计算里主要的团（起点那一刻在它里面的粒子），在每一步开始和走完那一刻各量一次；看整次计算从头到尾变了多少。

### 结果

**先看总数。** 压实的团的 16,059 步里，变松了又没散的占 12.2 %，散了的占 3.2 %。波峰压在团上的 10,059 步里是 16.5 % 和 4.7 %，团上声压不到 6 kPa 的 6,000 步里是 5.0 % 和 0.6 %。所以"变松"这件事本来就不少见，问题是它出在哪些旋钮下。

**按"音调 × 直径"排**（压实的、波峰压在团上；`fig_loosen_tone` 的 b）：

| 音调 × 直径（MHz·µm） | 步数 | 变松了又没散 | 散了 | 直径的中位数变了 |
|---|---|---|---|---|
| 小于 21 | 1768 | 0 % | 不到 1 % | 0 % |
| 21–24 | 322 | 1.9 % | 6.2 % | 0 % |
| 24–27 | 323 | 11.1 % | 27.6 % | +15.6 % |
| 27–30 | 335 | 18.5 % | 36.7 % | +40.2 % |
| 30–33 | 314 | 36.6 % | 37.6 % | +53.9 % |
| 33–36 | 321 | 64.8 % | 17.1 % | +44.3 % |
| 36–39 | 302 | 75.5 % | 10.9 % | +35.4 % |
| **39–42** | 284 | **84.5 %** | 4.2 % | +24.9 % |
| **42–45** | 348 | **79.6 %** | 3.4 % | +14.2 % |
| 45–48 | 294 | 59.2 % | 0.7 % | +7.7 % |
| 48–51 | 324 | 36.4 % | 0.9 % | +3.3 % |
| 51–54 | 352 | 23.9 % | 0 % | +0.8 % |
| 54–60 | 597 | 10.2 % | 0.3 % | 0 % |
| 60–63 | 321 | 5.9 % | 0 % | 0 % |
| 63–90 | 2236 | 每格不到 3.2 % | 0 % | 0 % |

合适的一段是 39–45。从低往高走，先是"散"（24–33，团被扯开、直径猛涨），再是"松而不散"（36–48），再往上什么都不发生。

**按团的大小看**（`fig_loosen_tone` 的 a；每个直径档里"变松了又没散"最多的音调）：

| 团的直径 | 最合适的音调 | 那一格里变松了又没散 | 散了 | 在合适的一段（39–45）里：步数、变松了又没散、散了、每个粒子少挨几个（中位数） |
|---|---|---|---|---|
| 20–28 µm | 1.60–1.70 MHz | 78.3 % | 0 % | 103 步，87.4 %，0 %，2.1 个 |
| 28–36 µm | 1.30–1.40 MHz（1.15–1.25 MHz 是 78.4 %，但散了的有 14.7 %） | 73.5 % | 3.2 % | 257 步，86.0 %，2.7 %，2.1 个 |
| 36–46 µm | 1.00–1.10 MHz（0.85–0.95 MHz 是 75.5 %，散了的 16.6 %） | 74.9 % | 1.7 % | 176 步，83.5 %，4.0 %，1.6 个 |
| 46–58 µm | 0.70–0.80 MHz | 65.9 % | 5.7 % | 78 步，70.5 %，3.8 %，1.4 个 |
| 58 µm 以上 | 没有哪一格超过 30 % | — | — | 18 步，22.2 %（4 步），38.9 %（7 步），0.6 个 |

20–58 µm 的四档，把音调换成"音调 × 直径"以后曲线叠在一起；58 µm 以上的不跟着这条规律走，而且数据少（每格 8–14 步）。

**要多大的声压**（压实的团、音调 × 直径在 39–45）：团上的声压 0–2 kPa 时 51 步里变松了又没散的占 2.0 %；2–4 kPa 23.6 %；4–6 kPa 49.1 %；6–8 kPa 78.6 %（散了 1.0 %）；8–10 kPa 82.6 %（4.9 %）；10–12 kPa 86.8 %（2.6 %）；12–15 kPa 86.8 %（5.3 %）；15 kPa 以上 71.9 %（9.4 %）。6–15 kPa 之间差不多，再高散的变多。

**变松的那 517 步是什么样。** 每个粒子挨着的邻居：之前 6.0 个（一成到九成的范围 5.6–6.6），之后 4.1 个（2.7–5.2）。从上往下看的直径 +19.4 %（+8.6…+38.7 %），上下方向的厚度 +20.7 %：是整团往四面胀开，不是只往一个方向。挨着的粒子连成的最大的一块占 0.96（一成的步低到 0.67）：团里有小块松脱开，但离得近，相机看还是一个团。团的中心挪了 2.7 µm（中位数）。这些步的音调 0.9–1.6 MHz，团上的声压 6.8–14.8 kPa。

**变松以后的下一步**（`fig_loosen_tone` 的 c）。517 步里有 442 步后面还有一步，相机给的编号、粒子数都没变。按下一步的旋钮分：

| 下一步 | 步数 | 每个粒子挨着几个：变松之前 → 变松之后 → 下一步之后（中位数） | 下一步里散了 | 下一步里直径变了 |
|---|---|---|---|---|
| 团上几乎没有声音（不到 3 kPa） | 33 | 6.0 → 4.3 → 4.4 | 0 % | −1.6 % |
| 波峰压在团上，音调 × 直径小于 20（低音调） | 50 | 5.9 → 4.0 → 5.9 | 2.0 % | −14.6 % |
| 20–36（会吹散的那一段） | 25 | 5.9 → 3.9 → 5.1 | 20.0 % | +34.6 % |
| 36–48（接着弄松） | 27 | 5.7 → 3.6 → 3.4 | 22.2 % | +27.3 % |
| 48–60 | 49 | 5.9 → 3.9 → 4.3 | 6.1 % | −2.9 % |
| 不小于 60（高音调） | 134 | 6.0 → 4.3 → 5.5 | 0 % | −12.2 % |

没有声音时团保持松着；高音调、低音调都把它压回去，高音调的 134 步里没有一步散。接着再弄松一步（27 步）邻居只从 3.6 降到 3.4 个，却有 22 % 散了。下一步的"音调 × 直径"是按变松以后的直径算的。442 步里其余的 124 步，下一步团上的声压在 3–6 kPa 之间，没有分进表里。

**五个测试里。**

- **波谷压在团上的旋钮都不弄松。** "只开一对喇叭"的波谷 480 次（一步），整次下来每个粒子少挨 1 个以上的 1 次；"保持"（音调是团自己跷跷板频率的 0.8、0.9、1.0 倍，10 步）344 次里 4 次；"音调跟着团走"（10 步）224 次、"声阱的形状"（30 步）40 次里都是 0 次；"拉 + 四面压"（拉的那一对波谷压在团上，其中 100 次再加垂直那一对弱的波峰；10 步）132 次里也是 0 次。合起来 1220 次里 5 次。
- **只开一对喇叭、波峰压在团上**（一步；波峰处 12 kPa）：0.5 MHz 120 次里 1 次变松，1.0 MHz 31 次，2.0 MHz 12 次，2.75 MHz 0 次。
- **1.0 MHz 的那 31 次里 26 次出自 4 个压实的中团**（41–45 µm，音调 × 直径 = 41–45，正好在合适的一段里；每个 8 个方向，共 32 次）：每个粒子少挨 1.3 个（中位数；0.7–2.9 个），32 次里 26 次少挨 1 个以上；相机走完时看见一个团的 23 次，两样都占的 17 次。4 个起点分别是：少挨 0.8 个（8 个方向都是一个团）、2.0 个（7 个方向是一个团）、1.3 个（8 个方向相机都看见不止一个团：有一小块、占 14–18 % 的泡松脱开）、1.3 个（8 个方向都是一个团）。和方向没有关系，是哪个团的事。
- **小团要更高的音调**：最小的那个起点（23 µm）在 2.0 MHz（音调 × 直径 = 46）8 个方向都变松（少挨 1.7–3.5 个），都还是一个团；它在 1.0 MHz、2.75 MHz 下不变。那 4 个中团在 2.0、2.75 MHz 下也不变（最多差 0.2 个）。
- **大团（60–81 µm）没有弄松**：0.5 MHz（音调 × 直径 = 30–40）时邻居不减（+0.1…+0.6 个），直径却大了 28–65 %，40 次里相机看还是一个团的 13 次：是被扯成几坨，不是变松。1.0 MHz 时少挨 0.1–0.9 个。
- **松是头几毫秒里的事。** 那 4 个中团的 32 次里，每个粒子挨着的邻居在开声音以后 7 毫秒（中位数）就降到最低（4.4 个），之后声音还开着，又慢慢挨回去一些，0.102 秒走完时是 5.2 个。

### 图和动画（`figures/20261212_loosen_search/`）

| 文件 | 内容 |
|---|---|
| `fig_loosen_tone.png`、`.pdf` | a：压实的团、波峰压在团上的那些步里，"变松了又没散"的占百分之几随音调怎么变，每个直径档一条线（58 µm 以上是灰色虚线）；b：同样的步按"音调 × 团的直径"排，蓝 = 变松了又没散，红 = 散了，灰色的一段 = 39–45；c：变松了又没散的团，变松之前、之后、再下一步之后每个粒子挨着几个邻居（点 = 中位数，竖线 = 上下四分位），按下一步的旋钮分三种（括号里 = 步数） |
| `loosen_one_pair.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，5.9 秒 = 一步（0.102 秒）。"只开一对喇叭"的测试、波峰压在团上，四格：小团（23 µm）在 2.0 MHz；中团（43 µm）在 1.0 MHz；大团（81 µm）在 0.5 MHz；同一个中团在 2.75 MHz（对照）。上 = 粒子在声压幅值的底色上怎么动（波峰压在团上，所以整格都是最深的颜色），虚线 = 起点时相机里的轮廓；下 = 每个粒子挨着几个邻居、直径 ÷ 起点时的直径随时间 |
| `LOOSEN_FIGURES.json` | 动画四格各是哪个起点、哪个方向、为什么挑它、它的数 |

动画四格按规则挑（不挑好看的）：中团 = 音调 × 直径落在合适的一段里的那些"起点 × 音调"里，变化排在正中的那个；小团、大团 = 换一个音调、音调 × 直径在合适的一段里或者紧挨着它的那些里，最小的和最大的；对照 = 同一个中团在测试里最高的音调。每一格的方向取 8 个方向里变化排在正中的那个。四格的数：小团 5.3 → 2.8 个邻居，相机里一个团；中团 6.6 → 5.3 个（头 6 毫秒先掉到 4.1 个），直径 +11.8 %，一个团；大团 5.5 → 5.7 个，直径 +24.4 %，最大的一块只占 0.47（裂成三坨，挨得近，相机还看成一个团）；对照 6.6 → 6.5 个，直径不变。

### 核对

- **服务器上的数据和笔记本的一样**：正式那批（512 条运行，每条的五个文件都在）和"保持""音调跟着团走""拉 + 四面压""声阱的形状"四个测试在服务器上都有，抽查的文件校验值和笔记本上的相同。"只开一对喇叭"的测试原来只在笔记本上，这次传了上去（题目、汇总和 975 次各自的 `outcome.npz`，83 MB），传完校验值相同。
- **团上的声压是照存下来的旋钮重算的**：同样的算法在竖通道的点网上算最大的声压，和造样本时记下的一样（抽了 3 步：20530.72、15010.06、22612.27 Pa，都相同）。
- **正式开算之前先在服务器上试了 3 条运行和每个测试的 1 个起点**，数合情理以后才量全部。
- **和第 26 节的数对得上**："声阱的形状"10 个起点起点时每个粒子挨着 6.49、6.65、2.80、6.36、6.57、5.50、5.54、5.20、5.24、5.57 个，和第 26 节的一样。`figures/trap.py` 改成共用算法以后重画了一遍，`TRAP_TEST.json` 里的数和改之前完全相同。
- **"压实的"换一个门槛，结果不变**：改成不少于 5.0 个，39–42、42–45 这两格变松了又没散的是 76.7 %、74.8 %，散了的 5.9 %、3.7 %（临时脚本算的，没有写进 `FOUND.json`）。
- **取回笔记本的文件和服务器上的校验值相同**（`LOOSEN.npz`、`LOOSEN.json`、`FOUND.json`）。
- 数据图和动画开头、结尾的画面都看过。

### 用时，在哪里跑的

- **量和找都在服务器上**（用户 12-12 同意做这件事，并要求在服务器上跑）：量全部数据同时算 15 份，13 秒；找几秒。画图、做动画在笔记本上，约 1 分钟。
- **服务器上现在多了什么**：`worldmodel/planner/loosen.py`（新）；`data/20261211_pair_direction_test/`（新传上去的，83 MB）；`data/20261212_loosen_search/`（结果，4 MB）；试算和临时脚本在 `/workspace/scratch/loosen_20261212/`。没有改动、删除服务器上原有的文件。

### 读这些数要知道的几件事

- **这是从随机旋钮的数据里数出来的，不是专门设计的测试。** 正式那批里团上的声压是 16 片随机的喇叭叠出来的；专门"只开一对喇叭、波峰压在团上"的只有 4 个音调、15 个起点，落在合适的一段里的只有 4 个中团。
- **量的是一步结束那一刻。** 一步里松得最厉害是在头几毫秒，之后又挨回去一些；步长如果不是 0.102 秒，数会不一样。
- **"变松"是每个粒子少挨 1 个以上，不是松到能随便捏。** 变松以后是 4.1 个邻居；第 26 节里捏得动的是 0–0.2 个（摊开的）和 2.8 个（自己就松的），5.5 个的大团肯动一半，6.5 个的中团不动。4 个邻居的团在声阱下肯不肯动，这一节的数据里没有，第 28 节试了。
- **连着弄松两步的数据很少**（27 步），而且第二步散的多。
- **直径是按粒子位置算的**，和相机量的大小差多少没有算；团被压成长条以后"直径"该怎么取也没有看（这里的团各种形状都有，没有按形状分开）。
- **58 µm 以上的团没有结论**，数据少，看到的更像被扯开。
- **合适的一段只有三四个音调宽**（音调每 50 kHz 一个；43 µm 的团是 0.95、1.0、1.05 MHz），偏低一格就进了会吹散的那一段。

**自己的判断（没有验证）。** 这组旋钮是真的：正式那批里 256 条不同的运行都出现了，专门只开一对喇叭的测试里也出现了，"压实的"换一个门槛也不变。它在的位置和第 20 节对得上：第 20 节只算力的时候看到，波峰压在团上、音调是团自己呼吸频率的 1.5–4.5 倍时，团里有一部分被往外推，推得最多的音调是小团 1.4–2.0 MHz、中团 0.9–1.2 MHz；这里弄松小团、中团最合适的音调（1.6–1.7、1.0–1.1 MHz）正落在里面，第 19 节波峰下裂开的也全在那一段。我的猜测是同一件事：团里相邻的部分反着振、互相推开；这一段的低音调那一头推得重，把团扯开（直径涨到 1.5–1.7 倍），高音调那一头推得轻，只把挨着的地方推开一点。这个猜测没有逐个团核对（没有把每一步的音调除以那个团自己的呼吸频率、跷跷板频率；只知道那 4 个中团的 1.0 MHz 是它们跷跷板频率 0.6 MHz 的 1.67 倍，最小的团的 2.0 MHz 是它的 1.9 倍）。它能不能补上第 26 节缺的那一环，这一节的数据答不了，差两件事：4 个邻居够不够松；"压 → 弄松 → 再压"连起来走不走得通。这两件事在第 28 节真算了一遍。

## 28. "弄松 → 压"连起来走一遍：弄松一步 → 线形声阱 → 弄松一步 → 点形声阱 → 弄松一步 → 转过 90° 的线形声阱（2026-12-12，仿真在服务器上跑）

**这一节做什么。** 第 26 节看到：声阱压团不会把它扯断，可是压实的中团（每个粒子挨着 6.4–6.7 个邻居）在声阱下不动。第 27 节在已有的数据里找到一组能把压实的团弄松又不吹散的旋钮（波峰压在团上，音调（MHz）× 团的直径（µm）在 39–45 之间），留下两件没有验证的事：弄松以后够不够松；"弄松 → 压 → 再弄松 → 再压"连起来走不走得通。这一节把两样接起来真算一遍，另算一份不弄松的对照。

**结论先说。**

- **弄松以后声阱压得动，不弄松一点不动。** 弄松的 30 次里，头一个线形声阱的 10 步把团沿头一对连线的方向压窄了 8.6 %（上下四分位 5.9–10.4 %）；最后转过 90° 的线形声阱把垂直的那个方向压窄了 21.3 %（17.1–28.6 %）。不弄松的 30 次里，每一段、每个方向的变化都不到 1 %。
- **团先朝一个方向变窄，再朝垂直的方向变窄。** 长宽比（沿垂直方向的大小 ÷ 沿头一对连线的大小，再除以起点时的值）：头一个线形声阱以后 1.09（1.05–1.15），点形声阱以后 0.96（0.89–1.06），转过 90° 的线形声阱以后 0.81（0.69–0.90）。来回的幅度（两次合起来变了多少）32 %（19–44 %），对照 0.7 %。30 次里头一次明显变窄（长宽比大于 1.1）的 13 次，第二次明显变窄（小于 1 ÷ 1.1）的 24 次，两次都明显的 10 次。
- **没有散。** 30 次里 29 次走完时相机看还是一个团（装着它最多的那个团里有它不少于 95 % 的泡），剩下的 1 次是 93.5 %。
- **每弄松一步，每个粒子少挨 1.0–1.2 个邻居；每压 10 步，又挨回去 0.4–1.1 个。** 依次是 6.57 → 5.27 → 5.77 → 4.62 → 5.69 → 4.61 → 5.29 个。
- **弄松的那一步会把上一次压出来的形状抹掉。** 头一个线形声阱把长宽比压到 1.09，接着弄松一步它就回到 0.99：刚被压窄的那个方向胀回去得多（+26.7 %），另一个方向胀得少（+13.3 %）。所以形状不是一圈一圈攒起来的，每一次压都从一个差不多圆的松团开始。
- **点形声阱把松团往中间收**：两个方向各缩 18–19 %，长宽比几乎不变（0.99 → 0.96）。
- **团一圈比一圈大、一圈比一圈松。** 走完时直径是起点的 1.22 倍（1.16–1.28），每个粒子挨着 5.29 个邻居（起点 6.57 个）。
- **压主要是头几步的事。** 头一个线形声阱里，被压的方向每一步缩 1.6、1.1、1.5、0.9、0.6、0.5、0.3、0.4、0.5、0.2 %；转过 90° 的那一个里是 3.2、3.5、3.6、1.7、1.5、1.4、1.4、1.2、0.7、0.5 %。

图和动画在 `figures/20261212_cycle_test/`，数据在 `data/20261212_cycle_test/`。程序：

- `planner/cycle.py`（新）：`plan` 出题，`run` 算。一份设置里可以列很多种参数组合（第 29 节的扫描用同一个程序）。
- `planner/execute.py`：`one_step` 的"一步一定旋钮"原来每次只定一步，现在那个函数可以一次给出后面几步的旋钮（几步的音调可以不同），这几步连成一串交给仿真器；`outcome.npz` 里多存一项 `frame_owner`（每张画面里每个粒子落在相机画面里哪个团的轮廓里）。原来的用法和结果不变。
- `planner/pairs.py`：加了 `focus_command`（16 片一起开、声音同时到团的中心；第 29 节用）。
- `figures/cycle.py`（新）：数据图、动画和 `CYCLE_TEST.json`。
- 设置：`configs/cycle_test.json`。

### 怎么出题

- **起点**："音调跟着团走"测试（第 23 节）的 5 个中团里，起点时每个粒子挨着不少于 5.5 个邻居的 4 个（直径 44.0、44.8、41.3、43.2 µm；挨着 6.49、6.65、6.36、6.57 个）。它们就是第 26 节里原样放进声阱不动的那 4 个。
- **方向**：头一对喇叭取 8 对里的每一对（8 个方向）。每个起点、每个方向算两次：弄松的、不弄松的。一共 4 × 8 × 2 = 64 次，每次 33 步（3.37 秒）。
- **一次计算依次做六件事**（一步 0.102 秒）：

| 第几步 | 做什么 | 开哪几片 | 音调 | 每片的强弱 | 团的中心处的声压 | 竖通道里最大的声压 |
|---|---|---|---|---|---|---|
| 1 | 弄松 | 头一对的两片，波峰压在团上 | 表里"音调 × 团此刻的直径不小于 42"的最低的一个：0.95–1.05 MHz | 1 | 11.6–12.0 kPa | 12.0 kPa |
| 2–11 | 线形声阱 | 头一对的两片，波谷压在团上 | 2.75 MHz | 1 | 0–0.2 kPa | 11.9–12.0 kPa |
| 12 | 弄松 | 同第 1 步，团的直径重新量 | 0.85–0.95 MHz | 1 | 同第 1 步 | 12.0 kPa |
| 13–22 | 点形声阱 | 头一对和垂直的那一对，四片都是波谷，两对错开四分之一拍 | 2.75 MHz | 1 | 0–0.2 kPa | 16.6–18.2 kPa |
| 23 | 弄松 | 同第 1 步，团的直径重新量 | 0.70–1.10 MHz | 1 | 同第 1 步 | 12.0 kPa |
| 24–33 | 线形声阱，转过 90° | 垂直的那一对的两片，波谷压在团上 | 2.75 MHz | 1 | 0–0.2 kPa | 11.9–12.0 kPa |

- 声压都低于 30 kPa 的上限，没有被调小。声阱的音调和强弱同第 26 节。
- **对照**：弄松的那三步不出声，别的完全一样。
- **弄松的音调怎么定**：每个弄松的步开始前量一次团的直径，取表里（100 kHz–2.75 MHz，每 50 kHz 一个）"音调 × 直径"不小于 42 的最低的那个音调。42 是第 27 节那一段（39–45）的正中；往高取是因为偏低会吹散、偏高只是松得少。实际用到的"音调 × 直径"是 42.0–44.5。
- **量直径时只算团的主体**：主要的团的粒子里，表面相隔不到 8.7 µm（相机分不开的距离）的连成一块，取最大的一块。甩出去的小块不算进来，不然直径会被它撑大、音调跟着掉进会吹散的那一段（在笔记本上试算时出过这样的事）。三次弄松之前量到的直径是 41.3–44.8、44.8–52.0、39.5–62.6 µm。
- **波峰、波谷都对准起点时团的中心**，不跟着团挪。走完时团的中心离起点 1.3 µm（中位数），最多 7.9 µm。
- **弄松为什么只开一对**：第 27 节的数据里，同样落在 39–45 这一段的 632 步，按开着的喇叭片数分，4–6 片时变松了又没散的占 84 %，7–9 片 81 %，10–12 片 81 %，和开几片关系不大。开 4 片、16 片来弄松放在第 29 节里比。声阱用到两对：点形声阱四片一起开，最后一个线形声阱换成垂直的那一对。

### 怎么量

- 每张画面量一次（一步 5 张，20.4 毫秒一张；一次计算 166 张）。先看相机：起点时主要的团的那些粒子，现在落在相机画面里的哪几个团里。装着它们最多泡的那个团里的粒子叫**主体**，下面的数都只量主体。
- **每个粒子挨着几个邻居、最大的一块、直径、厚度**：同第 27 节。
- **沿头一对连线的大小、沿垂直方向的大小** = 主体的粒子在这个方向上位置的标准差 × 2√5（和直径是同一种算法）。两个方向在整次计算里不变。
- **长宽比** = 沿垂直方向的大小 ÷ 沿头一对连线的大小，再除以起点时的值。头一个线形声阱把团往它那条线上压（沿头一对连线的方向变窄），这个数该大于 1；转过 90° 以后该小于 1。
- **来回的幅度** = 100 × [ln（头一个线形声阱结束时的长宽比）− ln（转过 90° 的线形声阱结束时的长宽比）]。不动的团是 0。
- **没散** = 最后一张画面里主体装着主要的团不少于 95 % 的泡（同第 27 节）。
- 大小"变了百分之几" = 100 × ln（后 ÷ 前），同第 26、27 节。

### 结果

**弄松的 30 次，每一段结束那一刻**（中位数；方括号 = 上下四分位）：

| | 起点 | 弄松以后 | 线形声阱以后 | 弄松以后 | 点形声阱以后 | 弄松以后 | 转过 90° 的线形声阱以后 |
|---|---|---|---|---|---|---|---|
| 第几秒 | 0 | 0.10 | 1.12 | 1.22 | 2.24 | 2.35 | 3.37 |
| 每个粒子挨着几个邻居 | 6.57 | 5.27 [5.22–5.42] | 5.77 [5.69–5.89] | 4.62 [4.46–4.80] | 5.69 [5.63–5.77] | 4.61 [4.50–4.80] | 5.29 [5.11–5.48] |
| 长宽比 | 1.00 | 1.00 [0.95–1.04] | 1.09 [1.05–1.15] | 0.99 [0.92–1.10] | 0.96 [0.89–1.06] | 0.98 [0.91–1.11] | 0.81 [0.69–0.90] |
| 沿头一对连线的大小 ÷ 起点时的 | 1.00 | 1.15 | 1.05 | 1.31 | 1.13 | 1.34 | 1.37 |
| 沿垂直方向的大小 ÷ 起点时的 | 1.00 | 1.13 | 1.15 | 1.32 | 1.07 | 1.27 | 1.06 |
| 直径 ÷ 起点时的 | 1.00 | 1.13 [1.11–1.14] | 1.10 [1.07–1.11] | 1.32 [1.26–1.36] | 1.11 [1.05–1.15] | 1.31 [1.26–1.42] | 1.22 [1.16–1.28] |
| 挨着的粒子连成的最大的一块占几成 | 1.00 | 1.00 | 1.00 | 0.89 | 1.00 | 0.81 | 0.98 |
| 相机看还是一个团（30 次里） | 30 | 30 | 30 | 30 | 30 | 28 | 29 |
| 团的中心离起点（µm） | 0 | 0.33 | 0.44 | 0.78 | 0.85 | 1.41 | 1.32 |

**不弄松的 30 次**：每个粒子挨着的邻居从头到尾 6.57 个，长宽比 1.00，两个方向的大小、直径都是起点时的 0.99–1.00 倍，30 次相机看都是一个团。来回的幅度 0.7 %（−0.4…+1.5 %），没有一次长宽比大于 1.1 或者小于 1 ÷ 1.1。

**每一段里各变了多少**（弄松的 30 次；每一次自己的 100 × ln（后 ÷ 前），再取中位数；方括号 = 上下四分位）：

| 段 | 沿头一对连线的大小 | 沿垂直方向的大小 | 长宽比 | 厚度 |
|---|---|---|---|---|
| 弄松（第 1 步） | +13.6 % [+10.0, +15.0] | +11.9 % [+9.4, +13.9] | −0.3 % | +13.5 % |
| 线形声阱 | **−8.6 %** [−10.4, −5.9] | +1.2 % [+0.4, +2.5] | +10.0 % [+7.1, +11.6] | −3.6 % |
| 弄松（第 12 步） | +26.7 % [+18.7, +30.8] | +13.3 % [+7.6, +23.3] | −10.0 % [−18.5, −3.2] | +12.2 % |
| 点形声阱 | −18.8 % [−23.0, −15.4] | −18.1 % [−22.2, −13.2] | −1.4 % [−4.9, +3.6] | −10.8 % |
| 弄松（第 23 步） | +16.6 % [+12.8, +25.3] | +19.2 % [+13.9, +23.8] | +4.2 % [−4.0, +8.8] | +12.3 % |
| 线形声阱，转过 90° | −0.1 % [−2.1, +2.6] | **−21.3 %** [−28.6, −17.1] | −21.5 % [−27.6, −18.7] | −11.6 % |

线形声阱只压它该压的那个方向，另一个方向几乎不变（+1.2 %、−0.1 %）：团是被压窄了，不是被拉长了。第三次压得比第一次多（21.3 % 对 8.6 %），那时团更松（每个粒子挨着 4.61 个，第一次是 5.27 个）、更大（直径是起点的 1.31 倍，第一次是 1.13 倍）。

**弄松的那一步里**：每个粒子挨着的邻居在开声音以后 20 毫秒（第一张画面）就降到 4.72 个，之后声音还开着，又挨回去一些，一步走完时是 5.27 个。和第 27 节看到的一样。

**4 个起点分开看**（弄松的；每个 8 个方向）：

| 起点 | 直径 | 起点时每个粒子挨着 | 算完 | 长宽比：线形声阱以后 / 点形声阱以后 / 转过 90° 的线形声阱以后 | 走完时相机看还是一个团 |
|---|---|---|---|---|---|
| 第 169 条运行的第 15 步 | 44.0 µm | 6.49 个 | 8 次 | 1.06 / 0.95 / 0.79 | 8 次 |
| 第 423 条运行的第 14 步 | 44.8 µm | 6.65 个 | 8 次 | 1.14 / 0.98 / 0.84 | 7 次 |
| 第 468 条运行的第 4 步 | 41.3 µm | 6.36 个 | 6 次 | 1.10 / 0.91 / 0.86 | 6 次 |
| 第 48 条运行的第 11 步 | 43.2 µm | 6.57 个 | 8 次 | 1.06 / 0.98 / 0.70 | 8 次 |

4 个起点方向都一样（先大于 1，后小于 1），大小差一些。

### 图和动画（`figures/20261212_cycle_test/`）

| 文件 | 内容 |
|---|---|
| `fig_cycle_case.png`、`.pdf` | 蓝 = 弄松的，灰 = 不弄松的对照；线 = 中位数，色带 = 上下四分位；红色的竖条 = 弄松的那一步。a：每个粒子挨着几个邻居随时间；b：长宽比随时间；c：每一次计算一个点，横 = 头一个线形声阱结束时的长宽比，纵 = 转过 90° 的线形声阱结束时的长宽比（右下角那一块 = 先朝一个方向变窄、又朝垂直的方向变窄） |
| `cycle_case.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，23.4 秒 = 一次计算的 3.37 秒（弄松的步放慢：每 4 毫秒一张；别的步每 20 毫秒一张）。三格同一个放大倍数：弄松的、典型的一次；弄松的、变化最大的一次；第一格同一个起点、同一个方向的对照。上 = 粒子在这一步声压幅值的底色上怎么动（弄松时整格是深色 = 波峰压在团上；声阱时团在浅色的线上或者点上），虚线 = 起点时相机里的轮廓；下 = 每个粒子挨着几个邻居、长宽比随时间，竖线 = 此刻；长宽比的线在相机看团散着的时刻断开 |
| `CYCLE_TEST.json` | 上面两张表的数、每个起点的数、没算完的是哪几次、动画三格各是哪一次和它的数 |

动画三格按规则挑（不挑好看的）：弄松的、走完时相机看还是一个团的那些次，按来回的幅度排，取排在正中的一次（第 468 条运行的起点，头一对的连线在 33.75°：长宽比 1.14 → 1.21 → 0.83，每个粒子挨着 6.36 → 5.21 个）和最大的一次（第 423 条运行的起点，78.75°：1.15 → 0.99 → 0.56，6.65 → 5.06 个）；对照 = 第一格同一个起点、同一个方向不弄松的那一次（长宽比一直是 1.00–1.03）。

### 核对

- **同一份题目算了两遍，结果逐个数字相同。** 第一遍算完以后给程序加了"把每一步每片喇叭的旋钮存下来"（画动画的底色用），又用最终的程序重算了一遍；两遍的 `CYCLED.npz` 里每一项都相同（差 0）。第一遍的结果留在服务器的 `data/20261212_cycle_test_first_attempt/`。
- **声压和设计的一样**：弄松时团的中心处 11.6–12.0 kPa，声阱时 0–0.2 kPa（波谷）；竖通道里最大的声压，线形 11.9–12.0 kPa，点形 16.6–18.2 kPa，都低于 30 kPa。
- **对照不动**，所以弄松的那些次里看到的变化是弄松带来的，不是声阱自己能做到的。
- **正式开算之前在笔记本上试算了三回**（10 次、4 次、5 次短的计算），第一回发现直径被甩出去的小块撑大的问题，改成只量主体以后才上服务器。
- **取回笔记本的文件和服务器上的校验值相同**（`CYCLED.npz`、`PLANS.npz`）。
- 数据图和动画开头、中间、结尾的画面都看过。

### 没算完的 4 次

第 468 条运行的那个起点，头一对是第 4 对、第 8 对的两个方向，弄松的和对照各一次。4 次都是仿真器自己喊停（`PRETRAIN_WALL_GUARD`，第 1 节说过的那条规则）：那一幕里另外一个粒子，沿通道离主要的团 0.77–0.84 mm，漂到了有壁那一段竖通道的尽头。和主要的团没有关系：其中两次是对照，主要的团根本没动。这 4 次不算在上面的数里。

### 用时，在哪里跑的

- **仿真在服务器上跑**（用户 12-12 同意）：64 次同时算 15 份，379 秒；一次计算 78 秒（中位数；19–109 秒）。出题、画图、做动画在笔记本上，画图和动画约 2 分钟。
- **笔记本上有什么**：`data/20261212_cycle_test/` 里是题目（`PLANS.npz`、`PLANS.json`）、汇总（`CYCLED.npz`、`CYCLED.json`）和动画用到的 3 次计算的 `outcome.npz`、`measured.npz`。64 次各自的原始输出只在服务器上。

### 读这些数要知道的几件事

- **只有 4 个压实的中团（41–45 µm），声阱只有 2.75 MHz、强弱 1 一种。** 别的大小、别的弄松和声阱的取法在第 29 节。
- **大小、长宽比都是按粒子位置算的**，不是相机量的；算法和第 26 节的一样（那里算主要的团的全部粒子，这里只算主体）。两个方向是固定的（头一对的连线和它的垂直方向），团如果转了，这个数会跟着变。
- **只量主体。** 有小块暂时离开主体时（弄松以后最大的一块只占 0.81–0.89），它不算在大小里。
- **弄松只做一步、一步 0.102 秒。** 松得最厉害是在头 20 毫秒，步长不一样结果会不一样。
- **波峰、波谷不跟着团挪。** 这里团只挪了 1 µm 左右，没有影响；挪得远的时候要重新对准。
- **第三次弄松的音调各次差得多**（0.70–1.10 MHz），因为那时各次团的直径差得多（39.5–62.6 µm）。

**自己的判断。** 第 27 节留下的两件事有了答案。一是够不够松：弄松一步以后每个粒子挨着 5.3 个邻居，声阱就压得动了（被压的方向缩 9 %）；松到 4.6 个时压得更多（21 %）。二是连不连得起来：连得起来，三圈下来 30 次里 29 次还是一个团。不过幅度不大：长宽比在 1.09 和 0.81 之间，第 26 节人为摊开的中团一次能压到 1.49。而且形状攒不起来：每弄松一步，上一次压出来的形状就被抹掉大半，所以多转几圈并不会让条更长；要变得更多，得让每一次压得更多（弄得更松、声阱换个音调或者强弱、压之前多弄松一步），或者换一种弄松时不抹形状的开法。这些在第 29 节里扫。

## 29. "弄松 → 压"的参数扫描：70 种配法，小、中、大的团各 5 个（2026-12-12，仿真在服务器上跑）

**这一节做什么。** 第 28 节只试了一种配法：4 个压实的中团，弄松的"音调 × 直径"取 42、强弱 1，声阱 2.75 MHz、强弱 1。这一节把别的配法扫一遍。第一块把四样参数互相配：弄松的"音调 × 直径"、弄松的强弱、声阱的音调、声阱的强弱（54 种，另加 6 种不弄松的对照）。后面几块在第 28 节那一种配法旁边各换一样（10 种）：弄松时开几片、团上的声压更大、音调不跟着团变、连着弄松两步、不用点形声阱、别的方向。小、中、大的团都算：70 种配法 × 15 个起点 = 1050 次，算完 1010 次。

**结论先说。**

- **最要紧的一样是声阱的强弱。** 声阱开到一对喇叭的波峰 12 kPa，比 6 kPa：来回的幅度（中位数）小团 17 % 对 7 %，中团 25 % 对 3 %，大团 29 % 对 11 %；量形状的时候没散的占 96 % 对 87 %、95 % 对 78 %、77 % 对 47 %。6 kPa 的声阱压不动，也收不拢被弄松的团。12 kPa 是这次扫的最大的一档。
- **弄松的"音调 × 直径"要按团的大小取。** 小团、中团取 36（这次扫的最小的一档，弄得最松）变得最多：中团 36、42、48 三档的来回的幅度是 41 %、18 %、4 %，可是取 36 时量的时候没散的只有 66 %（42 是 95 %，48 是 99 %）。大团取 36 会散（没散的只有 33 %），取 48（最大的一档，弄得最轻）最稳（86 %）。
- **声阱的音调（1.5、2.0、2.75 MHz）看不出一致的差别**：小团 9、13、11 %，中团 5、20、11 %，大团 29、19、19 %。
- **弄松的强弱**：小团、中团越强变得越多，也越容易散；大团团上 6–9 kPa 比 12 kPa 好。
- **每一档大小都找到了比第 28 节更好的配法**（声阱 12 kPa；声阱的三种音调合在一起，每种 13–15 次）：

| | 挑出来的弄松 | 来回的幅度 | 量的时候没散 | 两个方向都明显变窄 | 第 28 节的弄松（42、12 kPa）：幅度 / 没散 / 两个方向 | 不弄松：幅度 / 两个方向 |
|---|---|---|---|---|---|---|
| 小团 | 36、12 kPa | 56 %（14–121 %） | 15 次里 15 次 | 60 % | 16 % / 14 次 / 33 % | 0 % / 13 % |
| 中团 | 36、6 kPa | 55 %（39–71 %） | 13 次里 13 次 | 62 % | 47 % / 13 次 / 31 % | 1 % / 0 % |
| 中团 | 36、12 kPa | 84 %（59–92 %） | 13 次里 11 次 | 77 % | 同上 | 同上 |
| 大团 | 48、6 kPa | 35 %（18–42 %） | 15 次里 15 次 | 53 % | 35 % / 12 次 / 20 % | 11 % / 7 % |

- **弄松时多开几片没有用。** 开 4 片、16 片、一对加垂直那一对兜着，中团来回的幅度是 37 %、38 %、34 %；只开一对、换四个方向是 31–52 %。差别在各个方向本来的起伏之内。团上的声压加到 18 kPa（4 片）也一样（中团 38 %，大团 57 %，四个方向 30–61 %）。
- **弄松的音调要跟着团变。** 三次弄松都按起点时的直径取，中团掉到 10 %（跟着变是 31–52 %）。
- **点形声阱那一段不能省。** 去掉它、只在两个垂直的方向之间来回压，中团走完时直径是起点的 1.56 倍（有点形声阱时 1.25 倍），大团不再来回变（6 %）。
- **连着弄松两步太多了**：中团 5 次里只有 2 次量的时候没散，大团 5 次里 1 次。
- **同一种配法在不同的起点上差得很多**（小团挑出来的那一格，5 个起点是 −17、56、102、126、136 %）。一格只有 5 个起点，单看一格不可靠，所以上面的数都是把几格合起来算的。
- **第 28 节的两个弱点还在。** 弄松会抹掉上一次压出来的形状；变得最多的配法也是最容易散的。中团"36、12 kPa"那一种，13 次里只有 4 次从头到尾每一段结束时都是一个团，其余的中途散开过、又被声阱收回来。
- **挑出来的配法都落在扫的范围的边上**：小团、中团的"音调 × 直径"是最小的一档，大团是最大的一档，声阱的强弱是最大的一档。真正最好的可能在范围外面。

图和动画在 `figures/20261212_cycle_scan/`，数据在 `data/20261212_cycle_scan/`。程序同第 28 节（`planner/cycle.py` 出题和算，`figures/cycle.py` 的 `scan` 画图、做动画、写 `CYCLE_SCAN.json`），设置是 `configs/cycle_scan.json`。

### 扫了什么

- **起点**："音调跟着团走"测试（第 23 节）的全部 15 个起点，不管起点时紧不紧。

| 档 | 直径 | 主要的团有几个粒子 | 起点时每个粒子挨着几个邻居 |
|---|---|---|---|
| 小团（5 个） | 20.4–30.1 µm | 9、9、12、12、23 | 4.44–6.09 |
| 中团（5 个） | 41.3–44.8 µm | 45–77 | 4 个压实的 6.36–6.65（就是第 28 节那 4 个），1 个本来就松的 2.80 |
| 大团（5 个） | 59.5–81.0 µm | 102–122 | 5.20–5.57 |

- **70 种配法**（每种在 15 个起点上各算一次）：

| 块 | 换的是什么 | 取值 | 几种 |
|---|---|---|---|
| 1 | 四样互相配 | 弄松的"音调 × 直径"36、42、48 × 弄松的强弱 0.5、0.75、1（对准点处的波峰 6、9、12 kPa）× 声阱的音调 1.5、2.0、2.75 MHz × 声阱的强弱 0.5、1（一对喇叭的波峰 6、12 kPa） | 54 |
| 1 | 不弄松的对照 | 每一种声阱（3 种音调 × 2 种强弱）一组 | 6 |
| 2 | 弄松时开哪几片 | 4 片（头一对和垂直那一对同时到）；16 片（同时到团的中心）；头一对的波峰加垂直那一对的波谷（一边弄松一边兜着）。团上的声压都还是 12 kPa | 3 |
| 3 | 团上的声压更大 | 4 片，18 kPa | 1 |
| 4 | 弄松的音调不跟着团变 | 三次弄松都按起点时的直径取 | 1 |
| 5 | 顺序 | 每次压之前连着弄松两步（36 步）；不用点形声阱，"弄松 1 步 + 线形声阱 7 步"在两个垂直的方向之间来回换两遍（32 步） | 2 |
| 6 | 头一对的方向 | 第 3、5、7 对（33.75°、168.75°、123.75°）；别的组都用第 1 对（78.75°） | 3 |

- 第 2–6 块除了换的那一样，别的都是第 28 节的配法：42、强弱 1、只开头一对、音调跟着团变、声阱 2.75 MHz、强弱 1、"弄松 → 线 → 弄松 → 点 → 弄松 → 转过 90° 的线"。
- **弄松实际用到的音调**（表里每 50 kHz 一个，取"音调 × 团此刻的直径"不小于设定值的最低的那个；第一块里）：小团 0.70–2.60 MHz，中团 0.50–1.30 MHz，大团 0.40–1.05 MHz。
- **声压**：竖通道里最大的声压，弄松时 6.0–18.0 kPa；线形声阱 6.0 或 11.9–12.0 kPa；点形声阱 8.4–10.5 或 16.7–21.0 kPa。都低于 30 kPa 的上限，没有被调小。声阱时起点时团的中心处是 0–0.4 kPa（波谷）。

### 怎么量

同第 28 节（每张画面量主体；长宽比；来回的幅度；没散）。这一节多了三样：

- **量的时候没散**：量长宽比的两个时刻（头一个线形声阱结束、最后一个转过 90° 的线形声阱结束），相机看都是一个团。散着的时候主体只是最大的那一块，量到的不是整个团的形状。大团常这样：动画里那个大团弄松以后有 0.2 秒在相机里是两块，那时算出来的长宽比是 1.75，合回一块以后是 0.91。所以这一节里"来回的幅度"只算量的时候没散的那些次，"两个方向都明显变窄""朝对的方向"也要求量的时候没散。
- **两个方向都明显变窄**：头一个线形声阱以后长宽比大于 1.1，最后小于 1 ÷ 1.1（同第 28 节），并且量的时候没散。占算完的次数的百分之几。
- **朝对的方向 / 朝反的方向**：量的时候没散，并且来回的幅度大于 +10 %（先沿头一对的方向变窄、后沿垂直的方向变窄，是声阱要它变的方向）/ 小于 −10 %（反过来）。
- **合起来看**：一格（一种配法 × 一档大小）只有 5 个起点，所以把几格合起来算中位数和四分位。

### 结果

**每样参数单看**（第一块里弄松的那些次；别的三样各种取法都合在一起。每格 = 来回的幅度的中位数；量的时候没散的占算完的几成；两个方向都明显变窄的占几成）：

| 参数 | 取值 | 小团 | 中团 | 大团 |
|---|---|---|---|---|
| 弄松的"音调 × 直径" | 不弄松 | 0 %；100 %；10 % | 1 %；100 %；0 % | 9 %；100 %；3 % |
| | 36 | 26 %；88 %；27 % | 41 %；66 %；28 % | 17 %；33 %；3 % |
| | 42 | 9 %；90 %；14 % | 18 %；95 %；18 % | 29 %；67 %；13 % |
| | 48 | 8 %；97 %；11 % | 4 %；99 %；6 % | 17 %；86 %；24 % |
| 弄松的强弱（对准点处的波峰） | 0.5（6 kPa） | 7 %；97 %；13 % | 4 %；92 %；21 % | 17 %；69 %；16 % |
| | 0.75（9 kPa） | 10 %；91 %；19 % | 13 %；86 %；13 % | 28 %；62 %；18 % |
| | 1（12 kPa） | 15 %；87 %；20 % | 18 %；81 %；19 % | 20 %；54 %；8 % |
| 声阱的音调 | 1.5 MHz | 9 %；83 %；18 % | 5 %；85 %；13 % | 29 %；60 %；16 % |
| | 2.0 MHz | 13 %；96 %；17 % | 20 %；88 %；19 % | 19 %；67 %；17 % |
| | 2.75 MHz | 11 %；96 %；18 % | 11 %；87 %；19 % | 19 %；59 %；9 % |
| 声阱的强弱（一对喇叭的波峰） | 0.5（6 kPa） | 7 %；87 %；10 % | 3 %；78 %；4 % | 11 %；47 %；6 % |
| | 1（12 kPa） | 17 %；96 %；25 % | 25 %；95 %；31 % | 29 %；77 %；21 % |

每一行合了 72–135 次（不弄松的那一行 24–30 次）。这张表把好的和差的配法混在一起，所以数都不大；它只用来看每一样参数往哪边好。

**声阱 12 kPa 时，每一种弄松**（声阱的三种音调合在一起。每格 = 来回的幅度的中位数（上下四分位）；量的时候没散的次数 / 算完的次数；两个方向都明显变窄的占算完的几成；朝对的方向 / 朝反的方向各占算完的几成。粗体 = 这一档大小挑出来的）：

| 弄松："音调 × 直径"、对准点处的波峰 | 小团 | 中团 | 大团 |
|---|---|---|---|
| 36、6 kPa | 26 %（−14…73）；15 / 15；13 %；60 / 33 | **55 %（39…71）；13 / 13；62 %；92 / 8** | 35 %（3…48）；8 / 15；0 %；33 / 0 |
| 36、9 kPa | 42 %（8…56）；13 / 15；33 %；60 / 7 | 51 %（39…74）；9 / 13；31 %；62 / 0 | 11 %（0…58）；8 / 15；13 %；27 / 7 |
| 36、12 kPa | **56 %（14…121）；15 / 15；60 %；80 / 7** | **84 %（59…92）；11 / 13；77 %；85 / 0** | 3 %（1…37）；6 / 15；0 %；13 / 7 |
| 42、6 kPa | 6 %（−14…55）；15 / 15；13 %；47 / 40 | 30 %（17…37）；13 / 13；38 %；77 / 0 | 16 %（8…28）；14 / 15；7 %；60 / 7 |
| 42、9 kPa | 17 %（3…50）；15 / 15；33 %；73 / 20 | 18 %（14…41）；13 / 13；15 %；77 / 8 | 41 %（33…59）；11 / 15；33 %；73 / 0 |
| 42、12 kPa（第 28 节的） | 16 %（−7…82）；14 / 15；33 %；53 / 20 | 47 %（25…58）；13 / 13；31 %；85 / 0 | 35 %（22…44）；12 / 15；20 %；73 / 7 |
| 48、6 kPa | 16 %（−13…34）；15 / 15；20 %；53 / 33 | 2 %（−1…5）；13 / 13；15 %；23 / 0 | **35 %（18…42）；15 / 15；53 %；93 / 0** |
| 48、9 kPa | 2 %（−12…21）；14 / 15；7 %；40 / 27 | 8 %（2…18）；13 / 13；8 %；38 / 0 | 22 %（5…45）；15 / 15；40 %；67 / 7 |
| 48、12 kPa | 12 %（−10…27）；14 / 15；13 %；47 / 27 | 14 %（1…18）；13 / 13；0 %；54 / 0 | 28 %（10…38）；15 / 15；27 %；73 / 7 |
| 不弄松 | 0 %（−8…33）；15 / 15；13 %；40 / 27 | 1 %（1…4）；12 / 12；0 %；25 / 8 | 11 %（9…19）；15 / 15；7 %；67 / 0 |

- **中团**最清楚：不弄松一点不动；"音调 × 直径"越小变得越多；取 36 时团上 6 kPa 就够了，而且 13 次都没散。
- **大团**不弄松也会被 12 kPa 的声阱压动一点（11 %，三分之二朝对的方向），和第 26 节看到的一样。弄松以后多出来 20 个百分点左右；弄得重了（36）就散。
- **小团**不弄松时长宽比自己也乱变（朝对的 40 %、朝反的 27 %；个别起点 −50 %、+157 %）：5 个小团里 4 个本来就没压实（挨着 4.4–5.3 个邻居），而且只有 9–12 个粒子，声阱一压就换了排法。弄松以后朝对的方向的多了（"36、12 kPa"是 80 % 对 7 %），可是小团的数要打折扣看。
- 不弄松的中团里朝对的方向的那 25 %（12 次里 3 次），都是本来就松的那一个起点（来回的幅度 11–18 %）。

**声阱 6 kPa 时**哪一种弄松都不行：中团 9 种弄松的来回的幅度是 −9…18 %，两个方向都明显变窄的 0–15 %，"音调 × 直径"取 36 时量的时候没散的只有 36–54 %。弄松了却收不回来。

**各换一样的那 10 种**（每档大小 5 个起点；每格 = 来回的幅度的中位数；量的时候没散的次数 / 算完的次数；两个方向都明显变窄的次数）：

| 配法 | 小团 | 中团 | 大团 |
|---|---|---|---|
| 第 28 节的配法（第 1 对，78.75°） | 22 %；5 / 5；2 | 52 %；5 / 5；2 | 35 %；4 / 5；1 |
| 换方向：第 3 对（33.75°） | 67 %；5 / 5；5 | 31 %；5 / 5；1 | 30 %；1 / 5；1 |
| 换方向：第 5 对（168.75°） | 65 %；5 / 5；3 | 37 %；5 / 5；1 | 61 %；4 / 5；2 |
| 换方向：第 7 对（123.75°） | 41 %；5 / 5；1 | 46 %；5 / 5；3 | 50 %；4 / 5；2 |
| 弄松开 4 片 | 51 %；5 / 5；2 | 37 %；5 / 5；3 | 46 %；3 / 5；1 |
| 弄松开 16 片 | 62 %；5 / 5；3 | 38 %；5 / 5；3 | 33 %；3 / 5；1 |
| 弄松时垂直那一对兜着 | 45 %；5 / 5；2 | 34 %；4 / 4；2 | 19 %；3 / 5；1 |
| 4 片，团上 18 kPa | 65 %；5 / 5；4 | 38 %；4 / 5；2 | 57 %；4 / 5；0 |
| 弄松的音调不跟着团变 | 34 %；5 / 5；2 | **10 %**；5 / 5；2 | 42 %；4 / 5；2 |
| 连着弄松两步 | 49 %；5 / 5；3 | 105 %；**2 / 5**；2 | 8 %；**1 / 5**；0 |
| 不用点形声阱，来回压两遍 | 40 %；5 / 5；2 | 50 %；4 / 5；1 | **6 %**；4 / 5；1 |

- 头四行是同一种配法换四个方向，它们之间的差（中团 31–52 %，小团 22–67 %，大团 30–61 %）就是"5 个起点的中位数"本身的起伏。后面几行要比这个起伏大，才算真有差别。
- 这样看，**开 4 片、16 片、兜着、18 kPa 都没有看得出的好处**。
- 比起伏差得多的有三处：音调不跟着团变时的中团（10 %）；连着弄松两步时散的多（中团、大团）；不用点形声阱时的大团（6 %）。
- 不用点形声阱时团越走越大：走完时直径是起点的 1.14、1.56、1.28 倍（小、中、大），第 28 节的配法是 1.05、1.25、1.18 倍。

### 图和动画（`figures/20261212_cycle_scan/`）

| 文件 | 内容 |
|---|---|
| `fig_cycle_scan.png`、`.pdf` | 第一块的全部 60 种配法。左、中、右 = 小、中、大的团。纵 = 弄松的"音调 × 直径"和对准点处的波峰，最下一行 = 不弄松；横 = 声阱的音调和一对喇叭的波峰。颜色 = 来回的幅度（量的时候没散的那几次的中位数，不到 3 次的格子不上色）；红色的斜线 = 这一格里有量的时候散着的；黑框 = 画进动画的那一种 |
| `cycle_scan.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，17.4 秒 = 一次计算的 3.37 秒（每 20 毫秒一张）。三格 = 小、中、大的团各一次，每格自己的放大倍数（各有比例尺）。上 = 粒子在这一步声压幅值的底色上怎么动，虚线 = 起点时相机里的轮廓；下 = 每个粒子挨着几个邻居、长宽比随时间，竖线 = 此刻。长宽比的线在相机看团散着的时刻断开 |
| `CYCLE_SCAN.json` | 70 种配法 × 三档大小每一格的数；每样参数单看、声阱的三种音调合起来、弄松的 9 种合起来的数；第 28 节的配法四个方向合起来的数；动画三格各是哪一次 |

动画三格按规则挑：每一档大小，在第一块里"算完不少于 4 次、量的时候都没散"的那些格子中，取来回的幅度（中位数）最大的一格，再取这一格里幅度排在正中的那个起点（个数是双数时取靠下的）。

| 格 | 起点 | 配法 | 弄松用的音调 | 长宽比：弄松 / 线 / 弄松 / 点 / 弄松 / 转过 90° 的线以后 | 每个粒子挨着几个邻居（起点 → 最后） |
|---|---|---|---|---|---|
| 小团 | 第 5 条运行的第 10 步，20.4 µm，9 个粒子 | 36、12 kPa；声阱 2.75 MHz、12 kPa | 1.80、1.75、1.90 MHz | 1.07 / 2.36 / 2.01 / 0.95 / 1.03 / 0.86 | 4.67 → 4.89 |
| 中团 | 第 423 条运行的第 14 步，44.8 µm | 36、12 kPa；声阱 2.0 MHz、12 kPa | 0.85、0.70、0.70 MHz | 1.24 / 1.43 / 1.63 / 1.54 / 1.12 / 0.77 | 6.65 → 5.35 |
| 大团 | 第 65 条运行的第 13 步，81.0 µm | 48、6 kPa；声阱 1.5 MHz、12 kPa | 0.60、0.55、0.60 MHz | 1.73（这一刻散着）/ 1.18 / 1.42（散着）/ 0.93 / 0.94 / 0.81 | 5.50 → 5.77 |

这三格各自那一格的来回的幅度是 102 %、77 %、38 %。它们是 60 格里最高的，带着运气：同一种弄松把声阱的三种音调合起来是 56 %、84 %、35 %（上面的表）。

### 核对

- **扫描里和第 28 节一样的那一种配法，在那 4 个中团上的结果和第 28 节逐个数字相同**（每一步结束时的长宽比、每个粒子挨着几个邻居，差 0；弄松用的音调相同）。两次是分开算的。
- **声压和设计的一样**（上面"扫了什么"里的范围），没有一步碰到 30 kPa 的上限。
- **发现并改掉了一处量法的问题**：大团有时在量长宽比的那一刻是散着的，量到的只是最大的那一块。改成只认量的时候没散的那些次以后，"4 片、团上 18 kPa"在大团上原来看着突出的 73 % 变成 57 %，落回四个方向的起伏之内。第 28 节不受影响：那里 30 次在头一个线形声阱结束时都没散，重算以后数字不变。
- **取回笔记本的文件和服务器上的校验值相同**（`CYCLED.npz`、`CYCLED.json`、`PLANS.npz`、`PLANS.json`，动画用的 3 次计算的 `outcome.npz`、`measured.npz`）。
- 数据图和动画开头、中间、结尾的画面都看过。

### 没算完的 40 次

都在两个中团的起点上：第 423 条运行的那个 17 次，第 468 条运行的那个 23 次（第 28 节没算完的 4 次也是它）。第一块里 39 次（弄松的、对照的都有），后面几块里 1 次。40 次都是仿真器自己喊停（`PRETRAIN_WALL_GUARD`）。其中 37 次看得到是哪个粒子：那一幕里另外一个团的粒子，起点时离主要的团 0.49–0.73 mm，漂到了有壁那一段竖通道的尽头。另外 3 次最后存下来的那张画面里还没有粒子到尽头（喊停发生在两张画面之间），最靠近尽头的也是那几个远处的粒子。停在第一段 2 次、第二段 31 次、第三段 7 次。这 40 次不算在上面的数里；所以中团每格是 3–5 个起点。

### 用时，在哪里跑的

- **仿真在服务器上跑**（用户 12-12 同意）：1050 次同时算 15 份，7251 秒（2 小时 1 分）；一次计算 83 秒（中位数；4–221 秒，大团最慢）。画图、做动画在笔记本上，约半分钟。
- **笔记本上有什么**：`data/20261212_cycle_scan/` 里是题目（`PLANS.npz`、`PLANS.json`）、汇总（`CYCLED.npz`、`CYCLED.json`）和动画用到的 3 次计算的 `outcome.npz`、`measured.npz`。1050 次各自的原始输出只在服务器上（1.3 GB）。

### 读这些数要知道的几件事

- **一格只有 5 个起点，起点之间差得很多。** 图里单看一格不可靠；黑框那一格是 60 格里挑的最高的，会偏高。结论按合起来的数说。
- **挑配法和量结果用的是同样的 15 个起点。** 挑出来的那几种在没用过的起点上会怎样，没有试。
- **小团只有 9–23 个粒子**，长宽比是按粒子位置算的，几个粒子换个位置就变很多；不弄松时它也乱变。小团的数只能看方向。
- **第一块只用了一个方向（第 1 对）。** 同一种配法换方向，来回的幅度能差 20–45 个百分点。
- **"量的时候没散"只管两个时刻。** 中途散开、后来又被声阱收回来的也算没散。每一段结束时都没散的要少得多：第一块里弄松的那些次，小团 81 %，中团 74 %，大团 40 %。
- **小团弄松用的音调高，对准点处的声压比设的低**：强弱 1 时是 7.2–12.0 kPa（中位数 11.0 kPa；低于 10 kPa 的都在 1.3–2.2 MHz），中团、大团是 10.6–12.0 kPa。
- **来回的幅度只比两个时刻**（头一个线形声阱以后、最后）。形状是在哪一段变出来的，要看长宽比那几个数：大团头一次压常常没压动（"4 片、18 kPa"那一种，5 次里没有一次头一次压到 1.1 以上），变化都在最后一次压。
- **声阱最强只扫到 12 kPa，"音调 × 直径"只扫了 36–48。**
- 别的同第 28 节：大小按粒子位置算；只量主体；波峰、波谷不跟着团挪（走完时团的中心离起点，中位数 1.4–2.9 µm，最多 41 µm）。

**自己的判断。** 这次扫描有三处往前走了。一是每一档大小都有了比第 28 节好的配法：中团"两个方向都明显变窄"的从 31 % 到 62–77 %，小团从 33 % 到 60 %，大团从 20 % 到 53 %。二是知道了哪几样要紧、哪几样不要紧：声阱要强；"音调 × 直径"要按团的大小取（小、中团往小取，大团往大取）；声阱的音调、弄松时开几片、头一对的方向不要紧。三是知道了顺序里哪一段不能动：点形声阱不能省，弄松的音调要跟着团变，弄松一步就够。没有往前走的也有两处：形状还是攒不起来；变得多和不散还是互相顶着。还有一件事没有做完：挑出来的配法都在扫的范围的边上，而且只在挑它们用的那 15 个起点上看过。下一步该做的是把这三种配法放到没用过的起点上验证，同时把范围往边外延：小团、中团的"音调 × 直径"往 36 以下取，大团往 48 以上取，声阱的强弱加到 1.5（点形声阱到 25–32 kPa，贴着 30 kPa 的上限；再大就会被调小）。

## 30. "弄松 → 压"的第二轮扫描：把声阱加强，要一眼看得出的形变；中团、大团的结果（2026-12-12 夜至 12-13，仿真在服务器上跑；小团还没算）

**这一节做什么。** 第 29 节挑出来的配法都落在扫的范围的边上，而且只在挑它们用的那 15 个起点上看过。用户 12-12 夜同意再算一轮，并且说"我需要的是明显的形变"。所以这一轮做三件事：把范围往边外延（声阱的强弱从一对喇叭波峰 12 kPa 加到 18、24、30 kPa，"音调 × 直径"从 36–48 延到 24–60）；再挑 27 个没用过的起点，新起点的头一对喇叭在 8 个方向里轮着取；判断的标准从"变了一成"改成"一眼看得出"。一共 42 个起点 × 80 种配法 = 3360 次。**中团（1200 次）和大团（960 次）已全部算过，这一节报告的就是它们；小团的 1200 次只算了 45 次，按用户 12-13 的要求先停着，这一节不报告小团。**

**"一眼看得出"是这样定的**（自己定的标准，用户可以改；改它不用重算）：头一个线形声阱结束时，长宽比变到起点的 1.5 倍以上；最后那个转过 90° 的线形声阱结束时，变到起点的 1.5 分之一以下；这两个时刻相机看都是一个团。下面说"两个方向都明显"就是这三条都满足。

**结论先说。**

- **中团做到了明显的形变。** 先弄松一步（"音调 × 直径"取 36、团上 12 kPa），再用加强了的声阱压：15 个起点里 11 个（73 %）两个方向都明显。头一个方向压完，长宽比的中位数是 1.91–1.95；转过 90° 压完是 0.51–0.56。也就是先变成约 2 倍长，再变成另一个方向约 2 倍长。只看头一个方向，15 个里 14–15 个明显。
- **要紧的是声阱够强。** 同一种弄松，一对喇叭的声阱 12、18、24、30 kPa："两个方向都明显"的占 7 %、33 %、60 %、73 %。第 29 节的声阱（12 kPa）达不到"一眼看得出"。
- **三对喇叭合成的声阱，和一对喇叭开到通道的上限一样好，而且每片喇叭都不超过单片的上限。** 一对喇叭开到 30 kPa 是每片 15 kPa，超过了造样本时定的单片上限 6 kPa（用户 12-08 确认的）。三对喇叭（头一对加两边紧挨着的两对）每片最多 6 kPa，合起来在团的位置一样陡：中团 73 % 对 73 %，大团 33 % 对 33 %。
- **不弄松就压不动。** 压实的中团，声阱开到 30 kPa 或者用三对喇叭，长宽比还是 1.03 → 1.00，15 个起点里没有一个明显。弄松和强声阱两样都要有。
- **弄松的取法范围很窄。** 中团"音调 × 直径"取 30、36、42、48（团上 12 kPa、声阱开到上限）：53 %、73 %、7–20 %、0 %。取 24 会散（量的时候没散的只有 60–67 %），取 48 以上弄不松。团上 6 kPa 的弄松最多 60 %。
- **大团还没有可靠的配法。** 最好的两格都只有 33 %（12 个起点里 4 个），新挑的 7 个起点里只有 1 个。只看一个方向好一些：头一个方向明显的最多 58 %，垂直方向最多 75 %。
- **头一个方向的结果是确定的，第二个方向的结果带着运气。** 挑出来的配法在笔记本上又算了一遍（同样的起点、同样的旋钮，一共 33 次）。头一个线形声阱结束时的长宽比和服务器上的一样（差的中位数是 0.000001）；可是从第二次弄松起两边就走岔了，最后的长宽比差 0.16（中位数），最多差 1.27。中团挑出来的那一种：服务器上 15 个起点里 11 个两个方向都明显，笔记本上 12 个，可是两边结论一样的起点只有 8 个。所以"73 %"说的是做到的机会有多大，不是哪几个起点做得到。
- **挑配法和量结果用的是同一批起点，数会偏高一点。** 每次留出一个起点、在剩下的起点上挑配法、再看留出的那个：中团 60–73 %，大团 8–17 %。服务器上中团以前的 5 个起点 5 个都行、新挑的 10 个 6 个行；笔记本上再算是 4 个、8 个。所以新起点并不更难，那个差别是运气。
- **另外试的几样都没有更好**：弄松时团上加到 18 kPa、声阱的音调换成 1.5 MHz、不用点形声阱。朝同一个方向连着做 5 遍，形变不会一遍遍攒起来，中团反而越来越容易散。

| | 挑出来的配法 | 头一个方向压完的长宽比 | 转过 90° 压完的长宽比 | 头一个方向明显 | 垂直方向明显 | 两个方向都明显 | 量的时候没散 | 留出一个起点再挑 |
|---|---|---|---|---|---|---|---|---|
| 中团，每片不超过单片上限 | 弄松 36、12 kPa；三对喇叭的声阱 | 1.91（1.62–2.38） | 0.55（0.52–0.63） | 100 % | 73 % | 73 % | 93 % | 73 % |
| 中团，不管单片上限 | 弄松 36、12 kPa；一对喇叭 30 kPa | 1.95（1.67–2.33） | 0.51（0.42–0.62） | 93 % | 80 % | 73 % | 93 % | 60 % |
| 大团，每片不超过单片上限 | 弄松 30、12 kPa；三对喇叭的声阱 | 1.97（1.81–2.28） | 0.66（0.37–1.13） | 58 % | 33 % | 33 % | 42 % | 8 % |
| 大团，不管单片上限 | 弄松 42、12 kPa；一对喇叭 30 kPa | 1.41（1.33–2.08） | 0.63（0.56–0.67） | 42 % | 67 % | 33 % | 92 % | 17 % |

（长宽比是中位数和上下四分位，只算那一刻没散的；百分数是占算完的次数，中团 15 次、大团 12 次。）

图在 `figures/20261212_cycle_extend/`，数据在 `data/20261212_cycle_extend/`。程序同第 28、29 节：`planner/cycle.py`（这一轮加了 `starts` 再挑一批起点、三对喇叭的声阱、`gather` 把已经量完的汇成表、`run` 最后可以写只算哪几次），`figures/cycle.py` 的 `extend` 画图、做动画、写 `CYCLE_EXTEND.json`（最后可以写另算了一遍的那些次在哪个文件夹，动画用它的数）。设置是 `configs/cycle_extend.json`。在笔记本上重算的那些次在 `data/20261212_cycle_extend_movie/`。

### 扫了什么

- **起点**（中团、大团；小团的见 `data/20261212_cycle_extend_starts/PLANS.json`）：

| 档 | 以前的（第 29 节用过的） | 新挑的 | 直径 | 起点时每个粒子挨着几个邻居 |
|---|---|---|---|---|
| 中团 | 5 个 | 10 个 | 40.6–49.7 µm | 14 个压实的 5.83–6.80，1 个本来就松的 2.80 |
| 大团 | 5 个 | 7 个 | 57.6–81.0 µm | 4.87–6.80 |

  新起点按以前的规则从没用过的运行里挑，另加一条：那一幕里所有的粒子离有壁那一段竖通道的两头都不少于 300 µm（大团 250 µm）。第 29 节没算完的 40 次，都是因为远处另一个团的粒子漂到了通道的尽头。按以前的规则，没用过的运行里只够挑出 2 个大团，所以大团的规则放宽了一点（最长的方向 76–100 µm，粒子不多于 400 个），挑到 7 个。

- **头一对喇叭的方向**：以前的起点都用第 1 对（78.75°），和第 29 节一样，好直接对比。新挑的起点在每一档里依次用第 1、2、3 …… 对（8 对的连线各差 22.5°），把 8 个方向都走到。
- **80 种配法**（每种在每个起点上各算一次；没写的都是：只开头一对弄松、音调跟着团变、声阱 2.75 MHz、"弄松 1 步 → 线形声阱 10 步 → 弄松 1 步 → 点形声阱 10 步 → 弄松 1 步 → 转过 90° 的线形声阱 10 步"，33 步 = 3.37 秒）：

| 块 | 换的是什么 | 取值 | 几种 |
|---|---|---|---|
| 1 | 三样互相配 | 弄松的"音调 × 直径"24、30、36、42、48、54、60 × 弄松时团上的声压 6、12 kPa × 一对喇叭的声阱 12、18、24、30 kPa | 56 |
| 1 | 不弄松的对照 | 声阱四档各一组 | 4 |
| 2 | 三对喇叭合成的声阱（每片的强弱 1） | 弄松 12 kPa，"音调 × 直径"七档，加一组不弄松 | 8 |
| 3 | 弄松时团上的声压更大 | 18 kPa；"音调 × 直径"30、36、48、54；声阱 24 kPa | 4 |
| 4 | 声阱的音调 | 1.5 MHz；弄松 36、48 和不弄松；声阱 24 kPa | 3 |
| 5 | 朝同一个方向连着做 | "弄松 1 步 + 线形声阱 5 步"做 5 遍（30 步）；弄松 36、48 和不弄松；声阱 24 kPa | 3 |
| 6 | 不用点形声阱 | "弄松 1 步 + 线形声阱 7 步"在两个垂直的方向之间来回换两遍（32 步）；弄松 36、48；声阱 24 kPa | 2 |

- **三对喇叭合成的声阱是什么。** 线形声阱原来只开一对相对的喇叭，团的位置上有一条声压为零的线，团被往这条线上压。压得多用力，看横着离开这条线时声压涨得多快。把这一对两边紧挨着的两对也打开（连线各偏 22.5°），三对的波谷都对准团的中心：零线的位置不变，声压涨得快到约 2.85 倍，每片喇叭的强弱不用加。强弱 1 时竖通道里最大的声压就到了 30 kPa 的上限，整组旋钮被按比例调小一点（每片 0.85–1.0）。算出来它在离零线 20 µm 处的声压是 4.1–5.9 kPa，和一对喇叭开到 30 kPa 时的 4.2–6.2 kPa 差不多。线形时开 6 片，点形时开 12 片（每片最多 0.79）。
- **单片的上限。** 造样本时定的是每片喇叭在对准点处最多 6 kPa（强弱 1），一对相对的喇叭波峰处就是 12 kPa。一对喇叭的声阱 18、24、30 kPa 是每片 9、12、15 kPa，超过了这个上限；这三档是为了看"声阱再强会怎样"才扫的。上一节末尾提出"声阱的强弱加到 1.5"时没有说明这一点，这里补上。
- **弄松实际用到的音调**：中团 0.35–1.60 MHz，大团 0.20–1.30 MHz。
- **声压**（竖通道里最大的）：弄松时 6.0、11.9–12.0、17.9–18.0 kPa；一对喇叭的线形声阱 11.9–12.0、17.9–18.0、23.9–24.0、29.8–30.0 kPa；点形声阱在 12 kPa 那一档是 16.7–21.0 kPa，18 kPa 那一档是 25.1–30.0 kPa，24、30 kPa 两档都被调小到 30.0 kPa；三对喇叭的线形声阱 28.0–30.0 kPa。

### 怎么量

同第 28、29 节（每张画面量主体；长宽比 = 沿垂直方向的大小 ÷ 沿头一对连线的大小，再除以起点时的值；量的时候没散）。这一节多了两样：

- **一眼看得出**：见上面。头一个方向、垂直方向各自算，也算两个方向都满足的。
- **留出一个起点再挑**：挑配法和量结果用同一批起点会偏高。所以每次留出一个起点，在剩下的起点上挑"两个方向都明显"占得最多的配法，再看留出的那个起点在这种配法上是不是两个方向都明显。每个起点轮一遍。

### 结果

**1. 声阱一档一档看**（每一档下 14 种弄松合在一起，三对喇叭那一档是 7 种；"最好的弄松"是这一档里"两个方向都明显"占得最多的那一种）：

| 团 | 声阱 | 头一个方向压完的长宽比 | 转过 90° 压完的长宽比 | 两个方向都明显（各种弄松合在一起） | 不弄松 | 这一档里最好的弄松 | 它：两个方向都明显 / 量的时候没散 |
|---|---|---|---|---|---|---|---|
| 中团 | 一对 12 kPa | 1.04（1.00–1.22） | 0.99（0.92–1.03） | 1 % | 0 % | 42、12 kPa | 7 % / 93 % |
| 中团 | 一对 18 kPa | 1.07（1.01–1.35） | 0.96（0.81–1.02） | 6 % | 0 % | 36、12 kPa | 33 % / 93 % |
| 中团 | 一对 24 kPa | 1.10（1.02–1.48） | 0.93（0.71–1.01） | 12 % | 0 % | 36、12 kPa | 60 % / 100 % |
| 中团 | 一对 30 kPa | 1.19（1.05–1.59） | 0.89（0.64–1.00） | 18 % | 0 % | 36、12 kPa | 73 % / 93 % |
| 中团 | 三对 | 1.22（1.08–1.72） | 0.83（0.56–0.97） | 21 % | 0 % | 36、12 kPa | 73 % / 93 % |
| 大团 | 一对 12 kPa | 1.07（0.98–1.20） | 0.94（0.83–1.07） | 0 % | 0 % | — | 0 % |
| 大团 | 一对 18 kPa | 1.17（1.02–1.33） | 0.92（0.75–1.03） | 0 % | 0 % | — | 0 % |
| 大团 | 一对 24 kPa | 1.28（1.10–1.46） | 0.86（0.72–0.96） | 6 % | 0 % | 54、12 kPa | 17 % / 100 % |
| 大团 | 一对 30 kPa | 1.39（1.18–1.66） | 0.80（0.65–0.90） | 10 % | 0 % | 42、12 kPa | 33 % / 92 % |
| 大团 | 三对 | 1.46（1.28–1.74） | 0.74（0.63–0.86） | 13 % | 0 % | 30、12 kPa | 33 % / 42 % |

**2. 弄松的"音调 × 直径"一档一档看**（团上 12 kPa；每格 = 两个方向都明显 / 量的时候没散）：

| 团 | 声阱 | 24 | 30 | 36 | 42 | 48 | 54 | 60 | 不弄松 |
|---|---|---|---|---|---|---|---|---|---|
| 中团 | 三对 | 13 % / 60 % | 53 % / 73 % | 73 % / 93 % | 7 % / 100 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % |
| 中团 | 一对 30 kPa | 20 % / 67 % | 53 % / 67 % | 73 % / 93 % | 20 % / 100 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % |
| 中团 | 一对 12 kPa | 0 % / 40 % | 0 % / 40 % | 7 % / 73 % | 7 % / 93 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % |
| 大团 | 三对 | 0 % / 67 % | 33 % / 42 % | 25 % / 67 % | 17 % / 92 % | 17 % / 100 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % |
| 大团 | 一对 30 kPa | 0 % / 75 % | 33 % / 50 % | 17 % / 67 % | 33 % / 92 % | 8 % / 100 % | 17 % / 100 % | 8 % / 100 % | 0 % / 100 % |
| 大团 | 一对 12 kPa | 0 % / 58 % | 0 % / 17 % | 0 % / 33 % | 0 % / 83 % | 0 % / 92 % | 0 % / 100 % | 0 % / 100 % | 0 % / 100 % |

团上 6 kPa 的弄松：中团最好的是"36、6 kPa"配一对 30 kPa 的声阱，60 %；大团都不超过 8 %。全部 60 格在 `fig_cycle_extend`。

**3. 中团挑出来的那一种（弄松 36、12 kPa；三对喇叭的声阱），一段一段看**（15 次的中位数）：

| | 起点 | 弄松 | 线形声阱 | 弄松 | 点形声阱 | 弄松 | 转过 90° 的线形声阱 |
|---|---|---|---|---|---|---|---|
| 长宽比 | 1 | 1.10 | 1.91 | 1.18 | 1.20 | 1.11 | 0.56 |
| 不弄松的对照 | 1 | 1.00 | 1.03 | 1.03 | 1.02 | 1.02 | 1.00 |

- 每个粒子挨着几个邻居：头一次弄松以后 4.56（4.24–4.87），走完时 5.84；不弄松的一直是 6.43。
- 走完时直径是起点的 1.12 倍（1.04–1.17）；团的中心离起点 1.5 µm（最多 5 µm）。
- 15 次里 9 次从头到尾每一段结束时都是一个团；另外 5 次中途散开过、又被声阱收回来；1 次最后量的时候散着。
- **15 个起点一个一个看**：头一个方向压完的长宽比是 1.56–3.17，15 个都明显。转过 90° 以后 11 个到了 1.5 分之一以下（0.41–0.63）；没到的 4 个是 0.76、0.78、0.88 和一个量的时候散着的（0.73）。这 4 个的长宽比也都从 1.5 以上降到了 1 以下（已经朝另一个方向变了），只是没到标准。在笔记本上再算一遍，这 4 个都到了标准（0.53–0.65），另外 3 个没到（0.69、0.71、1.13）：见下面"同一次计算换一台机器再算"。

**4. 大团为什么不行**（看到的现象；原因没有另外验证）：

- **头一次弄松以后，每个粒子挨着的邻居数几乎没变。** 大团起点时每个粒子挨着 5.5 个邻居，"音调 × 直径"取 36–42 弄松一步以后还是 5.5–5.6 个（中团是 6.4 → 4.6）。往小取（24–30）团就散：量的时候没散的只剩 42–75 %。
- **头一次压得少，最后一次压得多。** "36、12 kPa；一对 30 kPa"这一种：头一个方向明显的 17 %，垂直方向明显的 75 %。到最后一次压的时候团已经被弄松过三次。
- **不弄松的大团也被强声阱慢慢压扁了一点**：30 kPa 或三对喇叭时，头一个方向压完长宽比是 1.24–1.26（25–42 % 的起点到了 1.5），可是转过去压不回来（0.87–0.90），走完时直径缩到起点的 0.87–0.88 倍。

**5. 第 29 节挑出来的几种配法，放到新起点上**（一对喇叭的声阱 12 kPa、2.75 MHz；"变了一成以上"是第 29 节的标准）：

| 团 | 弄松 | 两个方向都变了一成以上：以前的起点 / 新挑的起点 | 两个方向都明显（1.5 倍）：以前的 / 新挑的 |
|---|---|---|---|
| 中团 | 36、12 kPa | 60 % / 50 % | 0 % / 10 % |
| 中团 | 36、6 kPa | 60 % / 20 % | 0 % / 0 % |
| 中团 | 42、12 kPa（第 28 节的） | 40 % / 40 % | 20 % / 0 % |
| 大团 | 48、6 kPa | 40 % / 0 % | 0 % / 0 % |
| 中团、大团 | 不弄松 | 0 % / 0 % | 0 % / 0 % |

中团的"36、12 kPa"在新起点上大体站得住（60 % 对 50 %）；中团的"36、6 kPa"和大团的"48、6 kPa"站不住。按"一眼看得出"的标准，12 kPa 的声阱下哪一种都不行。

**6. 各换一样**（参照：同一种"音调 × 直径"、弄松 12 kPa、一对喇叭的声阱 24 kPa；每格 = 两个方向都明显）：

| 换了什么 | 中团 36 | 中团的参照 | 大团 36 / 48 | 大团的参照 |
|---|---|---|---|---|
| 弄松时团上 18 kPa | 47 % | 60 % | 8 % / 25 % | 17 % / 8 % |
| 声阱的音调 1.5 MHz | 31 % | 60 % | 20 % / 0 % | 17 % / 8 % |
| 不用点形声阱 | 27 % | 60 % | 0 % / 0 % | 17 % / 8 % |

弄松时团上 18 kPa 配"音调 × 直径"30：中团量的时候没散的只有 20 %。

**7. 朝同一个方向连着做 5 遍**（一对喇叭的声阱 24 kPa；每一遍线形声阱结束时）：

| 团 | 弄松 | 长宽比（中位数） | 那一刻没散的 | 那一刻明显的 |
|---|---|---|---|---|
| 中团 | 36、12 kPa | 1.63、1.93、1.77、2.41、1.85 | 100、93、73、53、60 % | 73、73、40、40、47 % |
| 中团 | 48、12 kPa | 1.07、1.10、1.08、1.10、1.16 | 都是 100 % | 0、0、7、7、20 % |
| 中团 | 不弄松 | 1.01、1.02、1.03、1.03、1.03 | 都是 100 % | 都是 0 % |
| 大团 | 36、12 kPa | 1.11、1.47、1.84、1.83、1.74 | 67、75、67、50、17 % | 0、33、42、42、8 % |
| 大团 | 48、12 kPa | 1.26、1.34、1.43、1.35、1.35 | 100、100、92、83、75 % | 8、33、33、33、33 % |
| 大团 | 不弄松 | 1.12、1.16、1.19、1.23、1.24 | 都是 100 % | 0、17、25、25、42 % |

中团第一遍就到了头，再做只是更容易散。大团弄松的那两种到第三遍以后不再长；不弄松的大团每一遍多压扁一点，一直是一个团。

**8. 同一次计算换一台机器再算**（笔记本上重算的 33 次，和服务器上的同一次比；起点、排好的旋钮都一样）：

| | 两边的差别 |
|---|---|
| 头一个线形声阱结束时的长宽比 | 差的中位数 0.000001；最多 0.076（一个弄松时就散开的大团） |
| 头一个方向明显不明显 | 33 次里 33 次结论一样 |
| 最后的长宽比 | 差的中位数 0.16（四分位 0.11–0.36），最多 1.27 |
| 两个方向都明显不明显 | 33 次里 23 次结论一样 |
| 不弄松的 2 次 | 从头到尾一样（团的大小差不到 0.006 µm） |
| 弄松用的音调（31 次弄松的计算，每次弄松 3 回） | 头两回 31 次全都一样；第三回有 13 次不一样（音调是按当时量的直径取的，团这时两边已经不一样大） |

| 挑出来的配法 | 头一个方向明显：服务器 / 笔记本 | 两个方向都明显：服务器 / 笔记本 | 两边结论一样的起点 |
|---|---|---|---|
| 中团（弄松 36、12 kPa；三对喇叭），15 个起点 | 15 / 15 | 11 / 12 | 8 个 |
| 大团（弄松 30、12 kPa；三对喇叭），12 个起点 | 7 / 7 | 4 / 5 | 11 个 |

两台机器算出来的数本来只差在小数点后十几位。中团在头一个线形声阱结束以前，两边的团的大小在 15 个起点里有 13 个差不到 0.0003 µm（另两个差 0.005 和 0.18 µm）。第二次弄松（团这时已经被压长了）只有一步、0.1 秒，15 个起点里有 11 个就在这一步里差到 1 µm 以上，其余 4 个晚 0.3–1.1 秒，以后各走各的。也就是说：弄松一个已经变了形的团，结果对极小的差别非常敏感。两边做到的比例差不多（中团 11 对 12，大团 4 对 5），所以比例是可信的，具体哪一次做到不可信。

### 图和动画（`figures/20261212_cycle_extend/`）

| 文件 | 内容 |
|---|---|
| `fig_cycle_extend.png`、`.pdf` | 左 = 中团，右 = 大团。纵 = 弄松的"音调 × 直径"和团上的声压，最下一行 = 不弄松；横 = 声阱：一对喇叭波峰处 12、18、24、30 kPa，最右一列 = 三对喇叭合成的声阱。颜色和格子里的数 = 算完的那些次里两个方向都明显的占百分之几。黑框 = 这一档里挑出来的那一种；虚线框 = 只在每片不超过单片上限的那些配法里挑出来的那一种 |
| `fig_cycle_extend_course.png`、`.pdf` | 虚线框那一种配法下，长宽比随时间。细蓝线 = 一个起点一条，相机看团散着的时刻断开；粗蓝线 = 中位数（没散的不到一半的时刻不画）；灰线 = 同一种声阱、不弄松的中位数；红色的竖条 = 弄松的那一步；两条虚线 = 1.5 倍和 1.5 分之一 |
| `CYCLE_EXTEND.json` | 80 种配法 × 两档大小每一格的数（全部起点、以前的、新挑的分开）；挑出来的配法和留出一个起点的结果；声阱一档一档、第 29 节的配法、三对和一对、各换一样、连着做 5 遍的数；每一档算过、算完几次 |

| `cycle_extend.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，17.4 秒 = 一次计算的 3.37 秒。三格：一个中团用挑出来的配法；同一个中团、同一种声阱、不弄松；一个大团用挑出来的配法。每格自己的放大倍数（各有比例尺）。上 = 粒子在这一步声压幅值的底色上怎么动（底色的上端是 30 kPa），虚线 = 起点时相机里的轮廓；下 = 每个粒子挨着几个邻居、长宽比随时间，竖线 = 此刻。长宽比的线在相机看团散着的时刻断开 |

**动画是在笔记本上重算的**（用户 12-13 同意）。每一次计算存下来的粒子位置只在服务器上，服务器连不上，所以把虚线框那两种配法在全部 27 个中团、大团起点上重算了一遍（`data/20261212_cycle_extend_movie/`），动画里的点和曲线都用重算的数。挑哪个起点按规则：这一种配法算完的起点，按"两个方向里变得少的那一个"从小到大排（量的时候散着的排在最前），取正中的那一个。所以多数做到的中团画出来的是做到的一次，多数没做到的大团画出来的是没做到的一次。

| 格 | 起点 | 配法 | 弄松用的音调 | 长宽比：弄松 / 线 / 弄松 / 点 / 弄松 / 转过 90° 的线以后 | 每个粒子挨着几个邻居（起点 → 最后） |
|---|---|---|---|---|---|
| 中团 | 第 422 条运行的第 17 步，45.5 µm，头一对是第 2 对 | 弄松 36、12 kPa；三对喇叭的声阱 | 0.80、0.70、0.75 MHz | 0.84 / 1.62 / 1.05（这一刻相机里是两块）/ 1.31 / 1.16 / 0.50 | 6.44 → 5.78 |
| 同一个中团，不弄松 | 同上 | 三对喇叭的声阱 | — | 1.00 / 1.01 / 1.01 / 1.04 / 1.05 / 0.99 | 6.44 → 6.52 |
| 大团 | 第 101 条运行的第 6 步，73.5 µm，头一对是第 7 对 | 弄松 30、12 kPa；三对喇叭的声阱 | 0.45、0.60、0.45 MHz | 0.91 / 1.22 / 1.06 / 1.93 / 1.31 / 0.66；六个时刻里只有点形声阱结束时（1.93）相机里是一个团，别的时刻都是 2–4 块 | 4.87 → 6.57；最后相机里是两块，主体占 85 % |

### 核对

- **和第 29 节重复的 7 种配法，在以前的 10 个中团、大团起点上逐个数字相同**（70 次；每张画面的大小、相机里占的份额、每个粒子挨着几个邻居，差 0；弄松用的音调相同）。两轮是分开算的。
- **声压和设计的一样**（上面"扫了什么"里的范围），没有一步超过 30 kPa。三对喇叭的声阱每片的强弱最大 1.0（线形，6 片）、0.79（点形，12 片）。
- **改过的程序没有改动以前的算法**：加三对喇叭之前和之后，以前那几种旋钮（一对、点形、四周挤）算出来的 490 组数逐个相同。
- **上传之前在笔记本上试算了 4 次**：新起点用的确实是转过去的那一对喇叭；30 kPa 那一档的点形声阱被调小到上限；三对喇叭开的是该开的那 6 片、12 片；和第 29 节重复的那一次，结果和服务器上一轮的相同（大小差 0.00002 µm）。
- **2205 份结果文件都读得出来**，从临时目录拷进工程以后逐个校验值相同。服务器换了实例，没法再和服务器上的原件对校验值。
- **笔记本上重算的 33 次和服务器上的同一次比过**（上面第 8 条）：头一个方向一样，后面走岔。
- 两张图和动画开头、中间、结尾的画面都看过。

### 没算完的、没算的

- **被仿真器中途喊停的 13 次**：中团 7 次（第 423、468、121 条运行的起点），大团 6 次（第 65、470、392、56 条运行的起点）。全部在"声阱 1.5 MHz"那一块，别的 77 种配法在中团、大团上 2079 次都算完了。喊停的原因写在服务器上的原始记录里，现在读不到；第 29 节那 40 次是粒子漂到了通道的尽头。这 13 次不算在上面的数里。
- **小团**：1200 次里算了 45 次（一个起点的一部分），不够报告。其余 1155 次没有算。

### 用时，在哪里跑的

- **仿真在服务器上跑**（用户 12-12 夜同意），同时算 15 份。22:06（UTC，下同）开始；23:53 服务器的登录端口断了，03:32 恢复时主机重启过、任务被杀，已算完的 430 次还在；03:33 从断点接着算；08:33 第三次断线，这时中团、大团已全部算过。之后一度开了一台新实例（上面没有这些文件）；用户 12-13 定了还用原来那台，写这一节时它还连不上。
- **一次计算**（各抽了一百多次看）：中团 81 秒（中位数；32–216 秒），大团 164 秒（73–378 秒）。
- **笔记本上有什么**：`data/20261212_cycle_extend/` 里是题目（`PLANS.npz`、`PLANS.json`）、2205 次各自量出来的数（`executions/case_XXX_gYYYY/measured.npz`，一共 42 MB）和从它们汇出来的 `CYCLED.npz`、`CYCLED.json`。第二次接着算的时候，笔记本每 10 分钟把服务器上已经量完的 `measured.npz` 拉回一份，所以断线以后这些数还在。每一次的原始输出（粒子位置）没有拉回来。
- **笔记本上重算的 33 次**（同时算 6 份）：7 次 494 秒，25 次 1212 秒，1 次 202 秒。结果在 `data/20261212_cycle_extend_movie/`（含每一次的粒子位置）。
- 画图、做动画在笔记本上，约 1 分钟。

### 读这些数要知道的几件事

- **"一眼看得出"是自己定的标准**（1.5 倍）。换成别的倍数，百分数会变，哪几样要紧不会变。
- **一档只有 15 个（中团）、12 个（大团）起点**，一个起点就是 7、8 个百分点。
- **挑配法和量结果用的是同一批起点**，黑框、虚线框那两格会偏高。"留出一个起点再挑"的数更可信：中团 60–73 %，大团 8–17 %。
- **同一个起点、同一种配法，换一台机器算，第二个方向的结果就可能不一样**（上面第 8 条）。所以表里"两个方向都明显"的百分数是机会，一个起点一次的成败不说明这个起点好不好；以前的起点和新挑的起点之间的差别也在这个运气之内。
- **头一对喇叭的方向有没有影响，这一轮看不出来**：以前的 5 个起点都用第 1 对喇叭，新挑的轮着用 8 对，每个方向只有 1–2 个起点。
- **"量的时候没散"只管两个时刻。** 中团挑出来的那两种，从头到尾每一段结束时都是一个团的只有 60 %、47 %。
- **一对喇叭的声阱 18 kPa 以上超过了单片的上限**；在单片上限之内能用的强声阱是三对喇叭那一种。
- **点形声阱在强的几档被调小了**（24、30 kPa 两档和三对喇叭都顶在 30 kPa），所以这几档之间点形声阱那一段其实一样强。
- **波峰、波谷不跟着团挪**，声阱一直对着起点时团的中心。挑出来的那几种配法，走完时团的中心离起点：中团 1–3 µm，大团 2–5 µm（最多 31 µm）。
- 别的同第 28、29 节：大小按粒子位置算；只量主体；散着的时候量到的只是最大的一块。

**自己的判断。** 对中团，"明显的形变"有了：弄松一步，再用三对喇叭合成的声阱压，1 秒里变成约 2 倍长，15 个起点 15 个都做到，换一台机器算也一样；再过 2 秒变成另一个方向约 2 倍长，这一步是七八成的机会（两台机器上 15 个里 11 个、12 个），而且每片喇叭都在单片的上限之内。这一轮也说清了它靠什么：不弄松压不动；声阱不够强压不出明显的形变；两样都有才行。要紧的是声阱在团的位置上够陡，开一对还是三对不要紧。弱点有三处。一是弄松的取法范围窄（"音调 × 直径"30–36），偏到 42 就掉到一两成，所以团的直径要量得准。二是第二个方向的结果算不准：弄松一个已经变了形的团，极小的差别就让结果不一样，真的实验里扰动只会更大。所以这样的操控不能靠事先把一长串旋钮排好，得每弄松一次就看一眼团成了什么样，再定下一步。三是大团不行：一步弄不松它，往狠里弄又散。大团该试的是"多弄松几步、每步轻一点"，这一轮没有这样的配法。还有一件事没做：小团没算。

## 31. "整团阻力"的验证测试：把连在一起的一团当成一个实心球算阻力，团跟不跟得上挪动的声阱（2026-12-13，仿真在笔记本上跑）

**这一节做什么。** 用户 12-13 要验证另一处讨论里提出的"整团阻力"这个做法。先说两种算法是什么。水对一个在水里走的东西有阻力，东西越大阻力越大；这里把阻力的大小写成"阻力半径"：同样阻力的实心球的半径。

- **每个粒子各受各的（仿真器现在的算法）**：一个粒子代表 16 个泡泡，它的阻力是这 16 个泡泡各自的阻力加起来，相当于半径约 28 µm 的球（不是粒子互相挨着用的 4.6 µm）。一团粒子被声阱拖着走，阻力就是团里全部泡泡的阻力加起来，好像水能从泡泡之间随便穿过去。
- **整团阻力**：连在一起的一团在水里走的时候，里面的水是跟着团一起走的，外面的水只看得见团的外形。所以把这一团当成一个差不多大的实心球，整团平移只受这一个球的阻力；团里粒子之间的相对运动（变形）还照原来算。

这一节做三件事：不走时间步，把两种阻力和第三种独立的算法比一比，并算出声阱拉团的力；在仿真器里加一个默认关着的开关，能按整团阻力算；走时间步，让声阱挪一下、或者匀速走，两种算法各算一遍，看团跟得怎么样。

**结论先说。**

- **仿真器现在算出来的整团阻力，是同样大的实心球的 59–159 倍**（中团中位数 87 倍，大团 105 倍）。另一处讨论里粗算的"10–20 倍"偏小：那是按粒子半径 4.6 µm 算的，仿真器里粒子的阻力半径其实约 28 µm。
- **"当成一个实心球"这个算法本身站得住。** 换一种独立的算法（把团当成一堆粘死的球，算上球和球之间隔着水的相互影响）：它 ÷ 实心球 = 0.96–1.01（中团）、0.87–1.02（大团）。这是在没有壁面的水里比的。
- **现在的算法下团跟不上声阱，整团阻力下跟得上。** 声阱一共走 163 µm：现在的算法 30 次里没有一次跟到九成（50 µm/s 时中团走到 73–80 %、大团 29–46 %；200 µm/s 时中团 27–62 %、大团 4–15 %）；整团阻力 30 次都跟上了（99.0–100.5 %，50–800 µm/s 都是）。
- **声阱一下子挪开 20–80 µm**：现在的算法下，中团走完 63 % 要 0.8–1.5 秒，大团 2 秒还没走到（38–56 %）；整团阻力下 10–38 毫秒。快了约两个量级，不是一个量级。
- **用"阻力 ÷ 声阱的硬度"就能事先估出这个时间**：估的和仿真量到的差 −11 % 到 +60 %（中位数 +5 %）。所以以后要知道团跟不跟得上，不用走时间步，算一下就行。
- **仿真的小步够细**：小步减半，整团阻力下的结果只差 0.2–2.4 %。
- **整团阻力让别的事也一起变快了**：浮力把团顶到通道顶只要约 0.1 秒（现在的算法约 7 µm/s，要好几秒）；团会沿着声压为零的那条线横向滑（3.5 秒里最多 71 µm，现在的算法最多 12 µm）。114 次里没有一次把团扯开。
- **开关在仿真器里默认关着**，关着时结果和以前逐个数字相同。这一节说的"现在的算法"指每个粒子各受各的阻力：第 30 节及以前的结果、12-08 造好的那批样本都是按它算的，没有动。样本生成器的设置里这个开关后来打开了（第 32 节）。

图和动画在 `figures/20261213_drag_test/`，数据在 `data/20261213_drag_test/`。程序：`planner/drag.py`（`plan` 出题并算不走时间步的那部分，`run` 走时间步，`gather` 汇成表），`figures/drag.py` 画图、做动画、写 `DRAG.json`。设置是 `configs/drag_test.json`。仿真器里的开关见下面"仿真器里改了什么"。

### 测了什么

- **起点**：第 30 节的中团、大团起点，团都是原样（压实的，不弄松），头一对喇叭的方向同第 30 节。不走时间步的那部分 27 个都算（15 个中团 40.6–49.7 µm、45–98 个粒子；12 个大团 57.6–81.0 µm、102–170 个粒子）。走时间步的那部分每一档按直径取最小、中间、最大的各一个，共 6 个：中团 40.6、43.2、49.7 µm（46、63、98 个粒子），大团 57.6、69.4、81.0 µm（114、117、115 个粒子）。
- **声阱**：三对喇叭合成的线形声阱（第 30 节的那一种），2.75 MHz，每片的强弱 1，竖通道里最大的声压顶在 30 kPa。声压为零的那条线垂直于头一对的连线；下面说"声阱在哪儿"，指这条线离团起点时的中心沿连线方向多远。2.75 MHz 相邻两条零线相隔 273 µm，所以声阱离团超过 136 µm 时，团就归下一条零线管了。
- **不走时间步**：声阱依次放在离团 −120 到 120 µm（每 10 µm 一个）的地方，各算一次力，把团里各粒子受的力加起来，取沿连线方向的那一份。从它得到两个数：**声阱的硬度**（团每离开零线 1 µm，往回拉的力多出多少）和**最大的拉力**。
- **声阱挪一下**：声阱一开始就放在离团 20、40、80 µm 的地方，然后不动。现在的算法算 20 步（2.04 秒），整团阻力算 3 步（0.306 秒），另有一组整团阻力、仿真小步减半（0.255 毫秒）的。
- **声阱匀速走**：50、100、200、400、800 µm/s。旋钮每一步（0.102 秒）换一次，所以声阱是一步一跳（每跳 5.1–81.6 µm）；各个速度都一共走 163.2 µm，再停 2 步。两种算法各算一遍。
- 一共 114 次、1332 步；每 2.04 毫秒存一次粒子位置。

### 怎么量

- **三种阻力半径**（不走时间步）：
  - 每个粒子各受各的：团里全部泡泡的半径加起来。
  - 整团当一个实心球：把团里各粒子的中心看成一个椭球，取它三个方向大小的几何平均（√5 × 三个方向标准差的几何平均）；不小于"把全部粒子的体积并成一个球"的半径。
  - 一堆粘死的球（独立的算法）：每个粒子是一个半径 4.6 µm 的球，球和球之间隔着水的相互影响按 Rotne–Prager–Yamakawa 公式（流体力学里算多个球互相影响的常用近似）写成一张表，解出整团一起走时各球受的力，加起来。三个方向各算一次，取平均。
- **估出来的两个数**：走完 63 % 要多久 = 阻力 ÷ 声阱的硬度；最快能跟多快 = 最大的拉力 ÷ 阻力。
- **走时间步时每个存下来的时刻量**：团的中心（按泡泡数加权）沿连线方向、沿零线方向、往上各走了多少；团沿这两个方向的大小；连在一起的最大一块占团的多少（看有没有被扯开）。
- **声阱挪一下**：头一次走到 63 % 的时刻。**声阱匀速走**：最后团走的距离 ÷ 声阱走的距离；声阱走到头的那一刻团还差多少。

### 结果

**1. 三种阻力半径和声阱的力**（27 个起点；阻力半径是最小–最大和中位数，别的是下四分位 / 中位数 / 上四分位）：

| | 中团（15 个） | 大团（12 个） |
|---|---|---|
| 每个粒子各受各的 | 1250–2840 µm（1890） | 2820–4780 µm（3390） |
| 整团当一个实心球 | 18.5–24.7 µm（21.7） | 28.5–38.8 µm（32.3） |
| 一堆粘死的球 | 18.6–24.2 µm（21.1） | 28.3–33.7 µm（30.1） |
| 各受各的 ÷ 实心球 | 59–115（87） | 83–159（105） |
| 粘死的球 ÷ 实心球 | 0.96–1.01（0.99） | 0.87–1.02（0.96） |
| 声阱的硬度（µN/m） | 29.9 / 34.1 / 36.4 | 29.8 / 43.1 / 47.3 |
| 最大的拉力（pN） | 1650 / 2140 / 4640 | 1940 / 4400 / 9420 |
| 估的：走完 63 % 要多久，现在的算法 | 0.93 / 1.02 / 1.36 秒 | 1.24 / 1.78 / 2.12 秒 |
| 估的：走完 63 % 要多久，整团阻力 | 11.0 / 11.6 / 13.7 毫秒 | 12.1 / 13.6 / 19.9 毫秒 |
| 估的：最快能跟多快，现在的算法 | 44 / 75 / 108 µm/s | 32 / 68 / 130 µm/s |
| 估的：最快能跟多快，整团阻力 | 4.0 / 5.6 / 10.3 mm/s | 3.5 / 6.9 / 15.1 mm/s |

27 个起点的声阱硬度都是正的（团确实被往零线上拉）。

**2. 声阱挪一下**（每个起点三个距离 20、40、80 µm；"估的"见上）：

| 起点 | 现在的算法：估的 | 量到的（三个距离） | 整团阻力：估的 | 量到的 | 小步减半 |
|---|---|---|---|---|---|
| 中团 40.6 µm | 0.79 秒 | 0.79、0.82、0.80 秒 | 11.0 毫秒 | 10.9、10.9、10.3 毫秒 | 11.0、11.1、10.5 毫秒 |
| 中团 43.2 µm | 0.94 秒 | 0.99、1.00、1.12 秒 | 11.0 毫秒 | 11.3、11.3、12.7 毫秒 | 11.5、11.4、12.8 毫秒 |
| 中团 49.7 µm | 1.32 秒 | 1.46、1.41、1.22 秒 | 11.4 毫秒 | 12.0、11.7、10.2 毫秒 | 12.1、11.8、10.4 毫秒 |
| 大团 57.6 µm | 1.91 秒 | 2.04 秒时只走到 53、56、53 %（按估的该到 66 %） | 17.0 毫秒 | 27.3、22.6、21.6 毫秒 | 27.4、22.7、21.7 毫秒 |
| 大团 69.4 µm | 3.15 秒 | 只走到 46、44、38 %（该到 48 %） | 29.7 毫秒 | 31.2、31.0、36.2 毫秒 | 31.3、31.1、36.2 毫秒 |
| 大团 81.0 µm | 2.59 秒 | 只走到 52、48、39 %（该到 54 %） | 31.3 毫秒 | 33.0、34.3、38.3 毫秒 | 33.1、34.5、39.1 毫秒 |

- 量到的 ÷ 估的：现在的算法 0.92–1.18（走到了 63 % 的 9 次，中位数 1.05）；整团阻力 0.89–1.60（18 次，中位数 1.05）。
- 小步减半 ÷ 原来的小步：1.002–1.024（18 对，中位数 1.010）。
- 整团阻力下 0.306 秒结束时团走了声阱挪开距离的 95–101 %。

**3. 声阱匀速走**（一共走 163.2 µm；"走到"= 停 2 步以后团走的距离 ÷ 163.2 µm；"还差"= 声阱走到头的那一刻团离它多远）：

| 声阱的速度 | 现在的算法：中团走到 | 大团走到 | 中团还差 | 大团还差 | 整团阻力：6 个起点走到 | 还差 |
|---|---|---|---|---|---|---|
| 50 µm/s | 73–80 % | 29–46 % | 41–53 µm | 95–120 µm | 99.6–100.5 % | −0.8 到 0.7 µm |
| 100 µm/s | 55–66 % | 15–27 % | 68–86 µm | 126–142 µm | 99.3–100.3 % | −0.4 到 1.3 µm |
| 200 µm/s | 27–62 % | 4–15 % | 83–126 µm | 143–157 µm | 99.2–100.3 % | −0.1 到 1.6 µm |
| 400 µm/s | 7–55 % | −3–6 % | 107–149 µm | 155–163 µm | 99.3–100.0 % | 0.0 到 1.5 µm |
| 800 µm/s | −3–44 % | −4–1 % | 136–159 µm | 161–164 µm | 99.0–100.0 % | 0.0 到 3.7 µm |

- 现在的算法下，中团在 50 µm/s 时是"落后四五十微米跟着走"（约等于速度 × 走完 63 % 要的那 1 秒）；到 100 µm/s 以上越落越远，落后超过 136 µm 就归了后面那条零线，被往回拉（所以有负的数）。这和上面估的"最快能跟多快"对得上：这三个中团是 73–117 µm/s，三个大团是 16–37 µm/s。
- 整团阻力下，每一跳之后团在十几到几十毫秒里就到了新的零线上，然后等下一跳（动画下面那一格的台阶）。

**4. 整团阻力下另外看到的**：

| | 现在的算法 | 整团阻力 |
|---|---|---|
| 沿零线横向滑了多少（走完时；全部各次的最大 / 中位数） | 12.5 / 2.1 µm | 70.6 / 5.0 µm |
| 其中 50 µm/s 那 6 次（3.47 秒） | 1.5、0.0、3.4、2.5、−5.3、−9.8 µm | 70.6、−21.0、−31.6、−22.1、15.8、−54.3 µm |
| 往上升（43.2 µm 的那个中团，起点时不贴着通道顶） | 0.1 秒 0.8 µm，1 秒 7.0 µm，3.47 秒 23.9 µm | 0.1 秒 65.6 µm（顶到通道顶），之后不动 |
| 往上升（另外 5 个起点，起点时已经靠近通道顶） | 1–9 µm | 0.5–10 µm |
| 连在一起的最大一块占团的多少，有没有比起点时少过 | 没有 | 没有 |
| 走完时团沿连线方向的大小 ÷ 起点时（50 µm/s 那 6 次） | 0.59–1.02 | 0.63–1.02 |

- 线形声阱沿着零线方向本来就不管团，所以团沿这条线滑不算错；整团阻力下同样的力推得快得多。
- 81.0 µm 的那个大团起点时按"连在一起"的标准（见下）就是两块（最大一块占 69 %），两种算法下一直如此。

**5. 一次不在这批测试里的试算**（只有一次，不下结论）：把第 30 节挑出来的中团配法（弄松一步，"音调 × 直径"36、团上 12 kPa）在一个 44.0 µm 的中团上的头 2 步，用整团阻力重放了一遍。弄松的那一步变得很猛：80 毫秒里团的中心往下沉了 48 µm，团里粒子沿一个方向的散开程度（标准差）从 10 µm 变到 48 µm，远处有粒子走了 542 µm；现在的算法下同一步团的中心动了不到 1.3 µm，散开程度一直是 9–15 µm。也就是说，第 26–30 节那些"弄松 → 压"的配法是按现在的算法调出来的，换成整团阻力不能直接照搬。

### 仿真器里改了什么（`new_microbubble_aggregation`，没有提交）

- `microbubble/hydrodynamics.py` 加了 `body_drag_force`：把互相挨着的粒子连成块（中心距小于两个半径之和的 1.25 倍就算连着；单个粒子自己是一块）；每一块算出实心球半径；给块里每个粒子补上同一份速度，补完以后整块的平移速度 = 合力 ÷ 实心球的阻力，块里粒子之间的相对运动不变。块贴着通道壁时（缝小于半径的 0.1 倍），补的速度里朝壁里去的那一份不加，不然团会被一个假的力压扁在壁上。
- `microbubble/integration.py`：任务里写 `"cluster_drag": "body"` 才打开；不写就完全照原来。打开时输出里多一个标签 `CLUSTER_BODY_DRAG`。
- `docs/MODEL_AND_CALLFLOW.md` 加了一段说明。
- 本工程：`datagen/simulate.py` 把 `cluster_drag` 这一项传给仿真器；`planner/execute.py` 的 `one_step` 多了一个参数 `simulation`（这一次另外改的仿真设置）。

### 图和动画（`figures/20261213_drag_test/`）

| 文件 | 内容 |
|---|---|
| `fig_drag.png`、`.pdf` | a：27 个起点的三种阻力半径对团的直径（纵轴是对数）。b：声阱挪一下以后走完 63 % 用了多久，横 = 估的，纵 = 仿真量到的，斜线 = 两者相等；现在的算法只有走到了 63 % 的 9 次（3 个中团）。c：声阱匀速走，团走的距离 ÷ 声阱走的距离对声阱的速度；每个起点一条细线（中团实线、大团虚线），粗线 = 6 个起点的中位数 |
| `drag_follow.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，10.9 秒 = 仿真里的 1.02 秒。四格：43.2 µm 的中团、69.4 µm 的大团，各自在两种算法下，声阱以 200 µm/s 走。上 = 粒子在这一步声压幅值的底色上怎么动，黑线 = 声压为零的线，虚线 = 起点时相机里的轮廓；下 = 四个团的中心和声阱（黑色台阶）沿连线方向的位置随时间，竖线 = 此刻 |
| `DRAG.json` | 图上和这一节用到的数 |

### 核对

- **开关关着时结果和以前逐个数字相同**：把以前在笔记本上算过的一次（`data/20261212_cycle_extend_movie/executions/case_005_g0062`）的头 2 步用改过的仿真器重放，全部粒子位置逐个相同，输出里没有新标签。
- **`body_drag_force` 单独验过**：一块里每个粒子补的速度相同；整块的速度 = 合力 ÷ 实心球的阻力；单个粒子按自己的球算；贴着壁时朝壁里的那一份不加、离开壁的那一份照加。
- **"一堆粘死的球"的算法验过**：单个球得到的正好是它自己的阻力；两个挨着的球，沿连线走和横着走的阻力是单个球的 1.231、1.391 倍，书上的精确值是 1.290、1.449 倍（凭记忆，没有另查），低 4–5 %。
- **估的和量到的对得上**（上面第 2、3 条）：这是两条互相独立的路，一条只用不走时间步的力，一条走时间步。
- **小步减半结果不变**（差 0.2–2.4 %）。
- 114 次全部算完，仿真器都没有喊停。数据图和动画开头、中间、结尾的画面都看过。

### 用时，在哪里跑的

- **在笔记本上跑。** 开始前（11:49 UTC）只读地看了一眼服务器，连不上；这个测试量小，就在笔记本上算了。写这一节时（14:50 UTC）服务器又能连上了，约一小时前重启过，空着；没有在上面上传或运行任何东西。
- 出题和不走时间步的那部分：33 秒。
- 走时间步：同时算 6 份。头 76 次用了约 23 分钟（约 12:58–13:21，当地时间）；之后程序因为一处写错停了（"小步减半"那一组的一项设置给了两次），等待的提醒没有发现，空等到 15:49 才改好接着算；剩下的 38 次 255 秒。各次仿真用时加起来 6350 秒。
- 画图、做动画约 1 分钟。`data/20261213_drag_test/` 433 MB（含每一次的粒子位置）；`executions/` 里 5 个带 `_interrupted` 的文件夹是停下时算到一半的，留着没删。

### 读这些数要知道的几件事

- **两种算法都没有算通道壁对整团的额外阻力。** 团被浮力顶在通道顶上，贴着壁滑比在空旷的水里费劲。对一个贴着壁滑的光滑的球，这个额外的倍数是 2–4（凭记忆的文献值，没有另查）；团不是光滑的球。所以真实的阻力在两种算法之间，按这个倍数看离整团阻力近得多。
- **整团阻力只改了"整块一起平移"。** 整块的转动、两块之间隔着水的相互影响没有算；块里粒子之间的相对运动（变形）还是每个粒子各受各的阻力。
- **"连着"的标准（1.25 倍）是自己定的。** 团一旦松到超过这个距离，就按几块、甚至单个粒子算；单个粒子在整团阻力下按 4.6 µm 的球算，比现在的算法（28 µm）快约 6 倍。
- **走时间步的只有 6 个起点**，每档 3 个；团都是压实的、没弄松的。
- **声阱是一步一跳的。** 一跳超过 136 µm 团就归了别的零线，所以每 0.102 秒换一次旋钮时，声阱最快约 1.3 mm/s，和阻力无关（自己的估算，没有测）。整团阻力下"最快能跟多快"估出来是几个 mm/s，这一节最快只测到 800 µm/s。
- **"最大的拉力"各个起点差得很大**（27 个起点 683–125000 pN），所以"最快能跟多快"只给了四分位。
- **另一处讨论里的那次测试**（图案移 188–750 µm、团只动 1–33 µm）的设置这里不知道，没有照着重做。这一节里现在的算法下中团在 50 µm/s 时是跟着走的，只是落后。
- **以前各节和造好的样本都是按现在的算法算的。** 变形是粒子之间的相对运动，整团阻力原则上不改它；可是上面第 5 条那一次试算说明弄松的那一步会不一样。

**自己的判断。** "整团阻力"这个做法通过了这一轮验证：它和一种独立的算法在没有壁面的水里差不到 13 %；估的和走时间步量到的对得上；小步够细；没有把团扯开。仿真器现在的算法把一个压实的团当成水能随便穿过，整团平移的阻力高了约两个量级，所以以前看到的"压实的团基本不跟着声阱走""团往上浮得很慢"，有一大部分是这个算法造成的，不能当成真实的团的性质。真实的值还差一个通道壁的倍数，仿真定不了；两种算法给出的时间差约 90 倍（中团约 1 秒对约 12 毫秒），在芯片上让声阱挪一下、拍团多久跟上，一次录像就能分出来。"弄松 → 压"的配法和已造好的 9839 条样本都是按现在的算法算的，换算法以后要重新看；用户看完这一节决定预训练改用整团阻力、壁的倍数留到迁移时再调，改了以后的情况在第 32 节。

## 32. 预训练改用"整团阻力"以后：样本生成器的试算，和"弄松 → 压"在整团阻力下重算一遍（2026-12-13，仿真在笔记本和服务器上跑）

**这一节做什么。** 看完第 31 节，用户 12-13 定了两件事、问了一个问题。定的：预训练的仿真改用整团阻力；通道壁对整团的额外阻力先不管，留到迁移（把模型搬到真芯片上）那一步再调。问的：同一组旋钮在以前的算法下只是把团弄松一点，在整团阻力下把团整个甩出去、还扯成了几块，那现在是不是更容易模拟出变形了？

这一节里两种算法的叫法：**以前的算法** = 每个粒子各受各的阻力（第 30 节及以前的结果、12-08 造好的那批样本都是它算的）；**整团阻力** = 连在一起的一团整块平移时只受一个实心球的阻力（第 31 节），生成器现在用它。

做了三件事：把样本生成器的设置改成用整团阻力；用它照原样生成 12 次，看样本变成什么样；把第二轮扫描（第 30 节）里"三对喇叭合成的声阱"那一行在整团阻力下原样重算一遍（8 种弄松 × 27 个中团、大团起点 = 216 次），和以前的结果一个起点对一个起点地比。

**结论先说。**

- **不是更容易了。以前管用的"弄松 → 压"，在整团阻力下基本不管用。** "两个方向都一眼看得出地变了"的起点数：中团最好的那一种弄松（"音调 × 直径"36）从 15 个里 11 个掉到 1 个；大团最好的那一种（30）从 12 个里 4 个掉到 0 个。七种弄松合起来：中团 105 次里 22 次 → 1 次，大团 84 次里 11 次 → 1 次。
- **不弄松、只用声阱压，两种算法算出来的形变一样。** 27 个起点逐个比，头一个声阱结束时的长宽比，整团阻力 ÷ 以前的算法 = 0.87–1.05，中位数 1.00。整团阻力只是让团多漂了一点（结束时离起点：中团中位数 1.3 → 11.5 µm，大团 1.8 → 21.4 µm）。这和第 31 节说的一致：整团阻力只改整块的平移，不改团里粒子之间的相对运动。
- **差别全出在弄松的那一步：团被整个甩走了。** 头一次弄松的 0.1 秒里，团的中心离开起点的距离（中位数）：以前的算法 0.2–10 µm，整团阻力 19–486 µm，同一种弄松下大了 27–184 倍。弄松用得越重甩得越远。
- **甩出去的同时还被扯散。** 头一次弄松结束时相机看还是一个团的：中团最好的那一种弄松从 100 % 掉到 33 %，大团最好的那一种从 33 % 掉到 14 %。
- **216 次里 29 次（13 %）团里有粒子冲到通道尽头，仿真器按规矩停下**（以前的算法 0 次）；其中 19 次就停在弄松的那 0.1 秒里。不弄松的 27 次没有一次停。
- **甩得越远，后面的声阱越压不动它。** 整团阻力下弄松过、算完的那些次按头一次弄松挪了多远分三份：挪得最远的那一份里，头一个方向一眼看得出的，中团 29 次里 0 次，大团 23 次里 1 次。声阱一直对着团起点时的位置，团已经不在那儿了。
- **团松没松，两种算法差不多**（头一次弄松结束时每个粒子挨着几个邻居，中团最好的那一种：4.56 对 4.42）。所以不是"弄松"这件事变了，是整团同时飞走、散开了。
- **样本生成器在整团阻力下的试算（12 次）**：团一步里挪动的距离大了约 17 倍（粒子一步的位移中位数 4.8 → 84 µm）；12 次里 8 次有粒子冲到通道尽头提前停下（以前 12 次都算完），240 步只得到 125 步；15 % 的样本里有团一步以后就找不到了（走出画面，或者碎到认不出；以前 0）。
- **同一次计算换一台机器，结果不一样**：6 次在笔记本和服务器上各算了一遍，其中一次从头 20 毫秒起就分开了（头一次弄松挪了 918 对 656 µm）。所以整团阻力下这些百分数只能当机会看。

图和动画在 `figures/20261213_cycle_body/`，数据在 `data/20261213_cycle_body/`（重算）和 `data/20261213_body_drag_trial/`（生成器的试算）。程序同第 28–30 节（`planner/cycle.py` 出题和算，`figures/cycle.py` 的 `body` 画图、做动画、写 `CYCLE_BODY.json`），设置是 `configs/cycle_body.json`。

### 改了什么

- **`configs/generator.json`**：`simulation` 里加了 `"cluster_drag": "body"`。以后用它生成的每一次运行都按整团阻力算，运行自己的 `RUN.json` 里记着这一项；去掉这一项就回到以前的算法。12-08 造好的那批样本（`data/20261208_group_16_clumps_2000/`）没有动，它们的 `RUN.json` 里没有这一项。
- **`worldmodel/datagen/simulate.py`**：设置里有 `cluster_drag` 就原样交给仿真器。
- **`worldmodel/planner/execute.py`、`planner/cycle.py`**：从一个存下来的起点接着算时，可以另给几项仿真设置盖在起点那次运行自己的设置上（`configs/cycle_body.json` 的 `simulation`）。这样才能拿 12-08 的起点在整团阻力下接着算。
- **`planner/cycle.py` 量画面的地方**修了一处：整团阻力下团被甩散以后，相机里装着主要的团最多的那一块有时只剩 2 个粒子，这时"最窄方向的宽度"本该是 0，算出来是 −1e-17 这样的舍入误差，开方出错，程序停下。现在把这种负数当 0。
- **`worldmodel/figures/cycle.py`**：加了 `body`（两种算法的对照图、四格动画、`CYCLE_BODY.json`）；动画的一格可以从另一个结果文件夹取；长宽比在主体只剩一个粒子时记成没有定义。
- 仿真器（`new_microbubble_aggregation`，没有提交）里的开关是第 31 节加的，这一节没有再改；`docs/MODEL_AND_CALLFLOW.md` 里那一段补了一句"生成器现在写着它"。

### 样本生成器在整团阻力下的试算

种子 0–11，起点和每一步的旋钮同 12-08 那批样本里的这 12 次，只多开整团阻力。

| | 以前的算法（12-08 的这 12 次） | 整团阻力 |
|---|---|---|
| 20 步都算完的 | 12 次 | 4 次（种子 1、5、7、10） |
| 有粒子冲到通道尽头、提前停下的 | 0 次 | 8 次（停在第 1、1、2、2、2、10、13、14 步之后） |
| 得到的步数（满的是 240） | 240 | 125 |
| 粒子一步的位移：中位数、九成以下、九成九以下 | 4.8、26.5、108 µm | 84、418、1139 µm |
| 样本里有分裂的 | 16 % | 18 % |
| 交给模型的 4 个团之间有合并的 | 4 % | 10 % |
| 和 4 个之外的团合并的 | 18 % | 22 % |
| 4 个团里有团一步以后找不到了的（走出画面，或者碎到认不出） | 0 % | 15 % |
| 走时间步用的时间 | 240 步 1230 秒（服务器的核） | 125 步 1998 秒（笔记本的核） |

12-08 整批 512 次里提前停下的是 41 次。要得到和那一批差不多多的样本，自己的估算是约 950 次、约 48 个核小时（服务器上约 3 小时）。完整重新生成还没有做，等用户点头。

### "弄松 → 压"重算了什么

第二轮扫描里"三对喇叭合成的声阱"那一行，原样重算：

- **起点**：第二轮的 15 个中团（40.6–49.7 µm）、12 个大团（57.6–81.0 µm），头一对喇叭的方向也相同。
- **顺序**：弄松 1 步 → 线形声阱 10 步 → 弄松 1 步 → 点形声阱 10 步 → 弄松 1 步 → 转过 90° 的线形声阱 10 步，共 33 步、3.37 秒。
- **弄松**：一对喇叭的波峰压在团起点时的中心上，团上约 12 kPa；音调按"音调 × 直径"取 24、30、36、42、48、54、60（MHz·µm）七种，另加一组不弄松的对照。
- **声阱**：2.75 MHz，三对喇叭合成，每片不超过单片上限；也对着团起点时的中心。
- **只多了一项**：仿真器的整团阻力开关。量法、"一眼看得出"的标准（长宽比变到 1.5 倍以上、垂直方向 1.5 分之一以下，那一刻相机看团没散）都同第 30 节。
- 以前的算法的数取自第 30 节那次扫描里的同一行（`data/20261212_cycle_extend/` 的 g0060–g0067）。

### 结果

**两个方向都一眼看得出地变了的起点数**（中团每格 15 个起点，大团 12 个；整团阻力下半路停在通道尽头的算"没变成"，括号里是停下的次数）：

| 弄松的"音调 × 直径" | 中团，以前的算法 | 中团，整团阻力 | 大团，以前的算法 | 大团，整团阻力 |
|---|---|---|---|---|
| 24 | 2 | 0（停 4） | 0 | 0（停 2） |
| 30 | 8 | 0（停 3） | 4 | 0（停 5） |
| 36 | 11 | 1（停 3） | 3 | 0（停 3） |
| 42 | 1 | 0（停 1） | 2 | 0（停 2） |
| 48 | 0 | 0（停 2） | 2 | 1（停 0） |
| 54 | 0 | 0（停 1） | 0 | 0（停 1） |
| 60 | 0 | 0（停 1） | 0 | 0（停 1） |
| 不弄松 | 0 | 0（停 0） | 0 | 0（停 0） |

**只看头一个方向**（头一个线形声阱结束时一眼看得出、那一刻没散）的起点数：

| 弄松的"音调 × 直径" | 中团，以前的算法 | 中团，整团阻力 | 大团，以前的算法 | 大团，整团阻力 |
|---|---|---|---|---|
| 24 | 4 | 0 | 2 | 0 |
| 30 | 11 | 1 | 7 | 0 |
| 36 | 15 | 3 | 5 | 1 |
| 42 | 5 | 4 | 4 | 1 |
| 48 | 1 | 1 | 7 | 4 |
| 54 | 0 | 0 | 5 | 3 |
| 60 | 0 | 0 | 3 | 2 |
| 不弄松 | 0 | 0 | 5 | 3 |

大团不弄松时"5 对 3"不是形变变小了：少掉的那两个起点，长宽比正好在 1.5 上下（1.57 对 1.49、1.52 对 1.41）。

**头一次弄松的那一步**（只算算完的那些次；"还是一个团" = 这一步结束时相机里装着主要的团最多的那个团还装着它不少于 95 % 的泡）：

| 弄松的"音调 × 直径" | 团的中心挪了多远，中位数（µm）：以前 → 整团阻力 | 还是一个团的（%）：以前 → 整团阻力 | 每个粒子挨着几个邻居，中位数：以前 → 整团阻力 |
|---|---|---|---|
| 中团 24 | 4.5 → 158 | 47 → 27 | 6.21 → 6.19 |
| 中团 30 | 3.9 → 153 | 47 → 17 | 4.91 → 4.63 |
| 中团 36 | 0.6 → 59 | 100 → 33 | 4.56 → 4.42 |
| 中团 42 | 0.4 → 43 | 100 → 93 | 4.99 → 5.11 |
| 中团 48 | 0.3 → 30 | 100 → 100 | 5.79 → 5.81 |
| 中团 54 | 0.3 → 24 | 100 → 100 | 6.32 → 6.34 |
| 中团 60 | 0.2 → 19 | 100 → 100 | 6.44 → 6.42 |
| 大团 24 | 2.6 → 486 | 75 → 50 | 6.75 → 5.93 |
| 大团 30 | 9.7 → 314 | 33 → 14 | 5.85 → 4.97 |
| 大团 36 | 4.5 → 122 | 42 → 22 | 5.60 → 5.23 |
| 大团 42 | 0.9 → 104 | 83 → 50 | 5.47 → 5.32 |
| 大团 48 | 0.7 → 67 | 92 → 67 | 5.15 → 5.33 |
| 大团 54 | 0.6 → 55 | 100 → 100 | 5.26 → 5.44 |
| 大团 60 | 0.35 → 64 | 100 → 100 | 5.39 → 5.22 |

全部 33 步结束时团离起点（中位数）：以前的算法各种弄松都在 1.4–6.3 µm；整团阻力下中团 19–457 µm、大团 29–630 µm（弄松越重越远）。

**甩得越远，声阱越压不动。** 整团阻力下弄松过、算完的那些次，按头一次弄松把团挪了多远分成三份：

| | 这一份挪了多远（µm） | 次数 | 头一个声阱结束时没散的 | 头一个方向一眼看得出的 | 两个方向都看得出的 |
|---|---|---|---|---|---|
| 中团 | 2–31 | 30 | 30 | 1 | 0 |
| 中团 | 31–63 | 29 | 26 | 8 | 1 |
| 中团 | 63–620 | 29 | 12 | 0 | 0 |
| 大团 | 7–61 | 23 | 22 | 7 | 0 |
| 大团 | 61–140 | 22 | 17 | 3 | 1 |
| 大团 | 140–918 | 23 | 9 | 1 | 0 |

中团挪得最少的那一份几乎没有变形，是因为那些是弄松得太轻的（"音调 × 直径"48–60），团根本没松，和以前的算法下一样。另有 4 次头一次弄松结束时相机一个团也没看见，29 次停在通道尽头，没有进这张表。

**不弄松的对照（27 个起点）**，同一个起点两种算法逐个比：

| | 以前的算法 | 整团阻力 |
|---|---|---|
| 头一个线形声阱结束时的长宽比，中位数 | 1.13 | 1.13 |
| 同一个起点：整团阻力 ÷ 以前的算法（最小、中位数、最大） | | 0.87、1.00、1.05 |
| 垂直方向的线形声阱结束时的长宽比，同样的比值 | | 0.80、1.00、1.16 |
| 结束时离起点，中团（最小、中位数、最大） | 0.4、1.3、4.1 µm | 0.5、11.5、21.1 µm |
| 结束时离起点，大团 | 0.5、1.8、2.6 µm | 1.6、21.4、40.2 µm |

**停在通道尽头的 29 次**都是仿真器的同一条规矩（团里有粒子的表面离竖通道的一头不到 3.56 µm，`PRETRAIN_WALL_GUARD`）：中团 15 次、大团 14 次；19 次停在某一次弄松的那 0.1 秒里，10 次停在弄松之后的声阱那几步（弄松后 0.05–0.7 秒）。

### 图和动画（`figures/20261213_cycle_body/`）

| 文件 | 画的是什么 |
|---|---|
| `fig_cycle_body.png`、`.pdf` | 蓝 = 以前的算法，橙 = 整团阻力；横 = 弄松的"音调 × 直径"，最右 = 不弄松。a、b = 中团、大团：实线 = 两个方向都一眼看得出地变了的占全部起点的百分之几，虚线 = 量长宽比的两个时刻相机看都是一个团的占百分之几。c = 头一次弄松的那一步里团的中心挪了多远（中位数，纵轴是对数；实线 = 中团，虚线 = 大团）。 |
| `cycle_body.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 1920 × 1080 像素，17.4 秒 = 一次计算的 3.37 秒。四格：一个中团（42.5 µm，弄松 36）、一个大团（60.2 µm，弄松 30），各自在两种算法下走同一套旋钮。每一格看多大一块按粒子走到过的最远处定，所以比例尺不一样：中团 20 µm 对 100 µm，大团 50 µm 对 500 µm。 |
| `CYCLE_BODY.json` | 上面各表的数，和动画每一格是哪一次、为什么挑它。 |

动画的起点是按规矩挑的：每档大小用第 30 节挑出来的那一种弄松；在整团阻力下算完的那些起点里，取头一次弄松把团挪得不多不少（中位数）的那一个。停在通道尽头的那些次没有画面，画不了，所以动画里看到的不是最猛的。画面里：以前的算法下团留在原地，先被压成一个方向的长条、再压成另一个方向的；整团阻力下，中团在弄松的那一步滑出去约 60 µm，之后被声阱拉成斜的一条，最后有 7 % 的泡离了群（长宽比 2.23、0.39，按"没散要 95 %"的标准差一点，没算成）；大团在弄松的那一步就碎成几块、飞到几百微米外，最后主体只剩 11 % 的泡。

### 核对

- **题目是同一套**：27 个起点、8 种配法和第二轮扫描里那一行逐项相同（出题后核对过）。
- **不弄松的对照两种算法对得上**（上表）。这说明两边的起点、旋钮、量法是一样的，差别确实来自弄松的那一步。
- **同样的 6 次在笔记本和服务器上各算了一遍**（起点 10，一个 81 µm 的大团）：一次在同一个时刻（0.0607 秒）停在通道尽头；四次在头一段里逐个数相同（头一次弄松挪了 268.5、212.2、53.9、140.8 µm，两边一样），到第二、三次弄松以后才分开；一次（弄松 24）从第一张画面起就不一样（918 对 656 µm）。表里用的是笔记本上的那一份。
- **量画面的那处修正验过**：出错的那一次（起点 12、弄松 30）166 张画面全部量出来了，出错的那两张画面里主体确实只有 2 个粒子、只装着团 1.4 % 的泡。
- 216 次都算了：187 次算完，29 次停在通道尽头，没有别的出错。数据图和动画开头、中间、结尾的画面都看过。

### 用时，在哪里跑的

- **生成器的试算**：笔记本，12 次，各次用时加起来 2207 秒。
- **重算的 216 次**：笔记本 60 次，服务器 156 次（用户 12-13 同意把剩下的 162 次放到服务器上；其中 6 次两边都算了，用笔记本的）。
  - 笔记本（同时算 6 份）：先试着 216 次全在笔记本上算，照这个速度要约 2.5 小时，算完一个起点的 8 次就停了，改成只算两档各自最好的那一种弄松和对照（54 次）。这 54 次头一回算了约 9 分钟就因为上面那处量画面的错停了，改好以后重算，49 次用了 2292 秒。各次用时加起来 14424 秒（一次的中位数 218 秒）。
  - 服务器（同时算 15 份）：16:13（UTC）开始，16:19 端口连不上（主机能 ping 通），16:48 恢复时主机已经重启，算到一半的 15 次没了，已经量完的 15 次都在。把修正过的 `planner/cycle.py` 传上去，重新开算剩下的 147 次，1474 秒算完（17:13）。各次用时加起来 18962 秒（一次的中位数 99 秒）。
- 画图、做动画约 1 分钟。`data/20261213_cycle_body/` 213 MB：每一次量出来的数，和算完的 188 次的粒子位置（`outcome.npz`）；带 `_interrupted` 的文件夹是停下时算到一半的，留着没删。
- **服务器上留下的**：`/workspace/new_microbubble_world_model/data/20261213_cycle_body/`（240 MB，含每一段的原始输出）；`/workspace/scratch/cycle_body_20261213/`（启动脚本和两份日志）；`/workspace/scratch/backup_20261213_before_cycle_body/`（上传前那几个程序文件原来的样子）。服务器上换成笔记本这一版的程序文件：仿真器的 `hydrodynamics.py`、`integration.py`，本工程的 `datagen/simulate.py`、`planner/execute.py`、`planner/cycle.py`，另加 `configs/cycle_body.json`。服务器上的 `configs/generator.json` 没有传，还是以前的算法。

### 读这些数要知道的几件事

- **这一轮说的是"以前那套配法原样拿过来不行"，不是"整团阻力下做不出明显的形变"。** 那套配法是在"团基本不挪窝"的仿真里找出来的：弄松和声阱从头到尾都对着团起点时的位置。整团阻力下团会走，配法要重新找。
- **声阱一直对着起点。** 团被甩出去以后，声阱压的是一块空地，或者只压到团的一角。让每一步都对着团此刻的位置，这一轮没有试。
- **百分数是机会。** 同一次计算换一台机器就可能不一样（上面"核对"第 3 条）。
- **每一步只存 5 张画面**（20.4 毫秒一张）。"头一次弄松挪了多远"是这一步结束时量的，中间怎么走的看不细。
- **半路停下的算"没变成"**，以前的算法下那一行没有停下的，所以两边的分母都是全部起点。
- **只重算了一行。** 第二轮扫描别的声阱、别的弄松强弱、小团都没有在整团阻力下算。
- **通道壁对整团的额外阻力没有算**（用户定的：留到迁移时调）。真实的团比这里走得慢一些，按第 31 节的估计慢 2–4 倍，甩得会近一些，但还是比以前的算法远得多。
- **生成器的试算只有 12 次**，百分数很粗。

**自己的判断。** 对用户的问题，答案是"不是"。整团阻力没有让团更容易变形：只用声阱压时形变和以前一样；它改的是整团挪得快不快。以前"弄松"能成，靠的是团在那 0.1 秒里几乎不挪窝，波峰的力只好把团里的粒子互相推开。自己的理解（没有单独验证）：波峰压在团的中心，对整团来说像把球放在坡顶上，稍微偏一点就往一边滑；以前的算法把整团的阻力算大了约一百倍，团来不及滑；整团阻力下团十几毫秒就滑走，还被扯成几块。同一次计算在两台机器上从头 20 毫秒就分开，也像是坡顶上的球。所以第 28–30 节找到的"弄松 → 压"配法，有一大部分是以前的算法才有的，不能直接当成真实的团的性质；真实的团在两种算法之间、离整团阻力近，更可能是被甩走。要在整团阻力下得到明显的形变，先要回答一个更小的问题：有没有一种弄松能让团留在原地、又不扯散。这只要算"弄松一步"，比算整套 33 步便宜得多。

## 33. 团做大以后压不压得动、弄松管不管用（"团的大小"测试）；大团怎么算得快；一组放 64、128 个泡行不行（2026-12-13，仿真在服务器上跑）

**这一节做什么。** 看完第 32 节，用户 12-13 提了三点：（1）问现在的计算是不是用了"同拍 + 紧凑"的分组；（2）认为"整团阻力下，以前管用的'弄松 → 压'基本不管用了；只用声阱压时，形变和以前一样"是因为团不够大；（3）让参考一份 PDF（`/home/lzy/projects/Claude_微泡簇一阶声辐射力_20261213-1831.pdf`，不要求复现），试试能不能把更大的团算得快，用来验证（2）。计算途中用户又定了三件事：能连上服务器就在服务器上算；团大了以后试试把一组的泡数从 16 提到 64 或 128，像第 11 节比 8、16、32 那样验证；验证时考虑第二份 PDF（`Claude_微泡簇一阶声辐射力_20261213-2029.pdf`）列的六条风险。算到 128 个泡一组那一批的中途，用户让停止计算；下面写的是停下时已经算出来的全部结果，没算的在"读这些数要知道的几件事"里列着。

对（1）的回答：**是的。** 现在全部计算都用"同拍 + 紧凑"分组（`starts.in_step_compact`：按位置和试算出来的振动先后把泡分组，默认 16 个泡一组变成一个粒子，见第 3、11 节）。

这一节的几个叫法：**松 / 紧** = 每个粒子平均挨着几个邻居（刚长出来的团约 3 个，压实以后 6 个以上）。**长宽比** = 团垂直于头一对喇叭连线方向的大小 ÷ 沿连线方向的大小，再除以起点时的值；线形声阱把团往零线上压，这个数该大于 1。**一眼看得出** = 长宽比到 1.5 以上，量的那一刻相机看还是一个团（同第 30 节）。**压实以后的变化** = 线形声阱压了 4 步、团已经压实以后，到这个声阱结束（再 6 步），长宽比又变成了几倍。**漂了多远** = 团的中心离起点时的位置多远；声阱一直对着起点时的位置。**每个泡单独算（标准）** = 不分组，每个泡自己当一个粒子，全部泡联立求解，是这个仿真器能算的最细的一档。**声力核对** = 同一个团，分组算出来的声力和这个标准比。

**结论先说。**

- **想法（2）没有被证实（自己的判断）。** 团做大确实让形变略大一点，但远远不够：16 个泡一组、直径 59–132 µm 的 24 个团，只用声阱压 10 步，长宽比 1.24–1.54，只有 1 个到了"一眼看得出"的 1.5；从 60 µm 到 130 µm 只多了约 0.1（秩相关 0.51，p = 0.014）。再大一档（16000 个泡，直径 122–155 µm，只能用 64、128 个泡一组算）没有跳上去：1.24–1.34（64 个一组）、0.95–1.19（128 个一组）。
- **压实以后几乎不再变，大小帮不上多少。** 压实以后的变化：16 个一组 1.04–1.17，64 个一组 1.00–1.14，128 个一组 0.98–1.11。新长出来的团那 1.2–1.5 的长宽比，主要是头 2–4 步里趁团还松的时候压出来的。
- **"弄松 → 压"没有因为团大而管用。** 以前最好的那种弄松（"音调 × 直径"36）把 24 个团全部甩走、扯散（弄松的那一步里甩出 58–1125 µm，越大甩得越远）。轻一些的那种（48）下 24 个里 20 个还是一个团，其中 5 个一眼看得出，全是扁团（直径 73–115 µm；同样的起点只用声阱压是 1.29–1.54），圆球和最大的 131 µm 扁团一个都没有。
- **大团多出一个新麻烦：线形声阱拦不住它沿零线漂。** 线形声阱结束时团漂了多远：60 µm 的 0–2 µm，105 µm 的圆球 52–57 µm，131 µm 的扁团 55–374 µm，16000 个泡的 140–467 µm（和直径的秩相关 0.83–0.92）。换到点形声阱时，7000、10000 个泡的团全部被甩出 286–705 µm。所以测试的后两段（点形、转过 90° 的线形）对大团无效，这一节只用头一段下结论。
- **算得快：做了两件事，量到的加速都有限。** ① 仿真器里加了"旧分解 + 迭代修正"（解泡与泡互相影响的那组联立方程时，留着早先的分解、每步只迭代修正；默认关着）。笔记本上量：解方程这一块快 1.8–3.2 倍，整个仿真小步快 1.08–1.32 倍（125–625 个粒子）。服务器上的计时排在最后，没有做。② 造起点时省了内存，16000 个泡的团能造出来了（约 9 GB）。
- **一组放 64 个泡：10000 个泡的团一次计算从 19–33 分钟降到 7–9 分钟，省下的几乎全是接触步；128 个一组反而比 64 个一组慢**（8–11 分钟）。算声力的那部分不随分组变少（每个泡自己的振动还是一个一个查），组内的泡还要联立解一次，组越大越贵。
- **大组算出来的形变偏小。** 同一个团、同样的旋钮、只用声阱压，长宽比是 16 个一组的 0.92 倍（64 个一组，中位数；10 %–90 %：0.85–1.00）和 0.89 倍（128 个一组；0.85–0.93）。
- **大组的声音在压团用的 2.75 MHz 上还行，在弄松用的低音调上不可信。** 声力核对（"想把团压扁的力矩"和标准差多少）：105 µm 的团在 2.75 MHz 的声阱下差 3 %（16）、7 %（64）、7 %（128）；在弄松用的 0.35 MHz 下差 6 %、34 %、39 %。60 µm 的团（只分成 31、16 个粒子）在声阱下就差 33 %、20 %。0.5 MHz 附近三种分组都差得多（39 %–229 %），16 个一组也一样。
- 所以**不建议把正式的分组改成 64 或 128**（自己的判断）：快得不多，形变偏小，低音调的声音不准，中小的团还分不出 5 层粒子。

图和动画在 `figures/20261213_size_test/`、`figures/20261213_size_groups/`，数据在 `data/20261213_size_*`（见"用时，在哪里跑的"）。程序：`planner/size.py`（造起点、列清单、计时、声力核对），算还是 `planner/cycle.py` 原样算，`figures/size.py` 画图、做动画。设置：`configs/size_starts.json`、`size_cycle.json`、`size_timing.json`、`size_group_064.json`、`size_group_128.json`、`size_forces.json`。

### 起点怎么造

每一种泡数（2000、4000、7000、10000、16000）× 两种形状（圆球；宽约为厚两倍、平躺着的扁团）× 3 个种子各一个起点。团怎么长、泡的大小怎么抽、怎么分组、粘力怎么定，全部照造样本的规则（`starts.clump`、`starts.particles_of`，就是 `make_start` 用的那两段）；不同的只有：只有这一个团，放在竖通道正中间、贴着通道顶；先不出声算一步（0.102 秒），测试从这一步结束时的状态出发。三个种子的头一对喇叭各用一个方向（连线 78.75°、11.25°、146.25°）。

刚长出来的团是**松的**（每个粒子挨着 2.6–3.1 个邻居），第 26–32 节用的起点是按随机旋钮走过几步、已经**压实**的（6 个以上）。所以这一批和以前那一批放在一起比的时候，只比"压实以后的变化"。

| 起点（16 个泡一组） | 粒子数 | 直径（µm） | 厚（µm） |
|---|---|---|---|
| 圆球 2000 / 4000 / 7000 / 10000 个泡 | 125 / 250 / 438 / 625 | 59–60 / 73–75 / 88–89 / 104–106 | 同直径 |
| 扁团 2000 / 4000 / 7000 / 10000 个泡 | 同上 | 72–74 / 94–95 / 113–115 / 130–131 | 39–41 / 51–52 / 60–62 / 70 |
| 16000 个泡（只在 64、128 个一组的两批里算了） | 250（64）/ 125（128） | 圆球 122–125，扁团 145–155 | 圆球同直径，扁团 74–81 |

分组时要解一张"泡对泡"的联立方程（算每个泡振动的先后），内存随泡数的平方涨：一万个泡 3.5 GB，16000 个约 9 GB，再大就要换造法（见最后"自己的判断"）。

### 怎么算、怎么量

和第 32 节同一套题（`configs/size_cycle.json`）：弄松一步 → 线形声阱 10 步 → 弄松一步 → 点形声阱 10 步 → 弄松一步 → 转过 90° 的线形声阱 10 步；声阱是 2.75 MHz、三对喇叭合成的，强弱 1；整团阻力。每个起点算三次：不弄松（g0000，只用声阱压）、弄松用"音调 × 直径"36（g0001，第 30 节中团最好的那一种）、48（g0002，轻一些）。一次计算每一段最多给 1800 秒。全部用"旧分解 + 迭代修正"算。量法同第 28–32 节（`planner/cycle.py` 每张画面量一次）。

### 结果：只用声阱压（16 个泡一组，24 个起点；图 `fig_size` a、b，动画 `size_trap.mp4`）

| 起点 | 直径（µm） | 线形声阱结束时的长宽比（3 个种子） | 压实以后的变化 | 线形声阱结束时漂了多远（µm） |
|---|---|---|---|---|
| 圆球 2000 | 59–60 | 1.24、1.28、1.36 | 1.05–1.06 | 0–1 |
| 扁团 2000 | 72–74 | 1.29、1.34、1.47 | 1.04–1.16 | 0–2 |
| 圆球 4000 | 73–75 | 1.28、1.35、1.37 | 1.08–1.13 | 5–11 |
| 扁团 4000 | 94–95 | 1.30、1.36、1.47 | 1.09–1.14 | 5–24 |
| 圆球 7000 | 88–89 | 1.33、1.40、1.40 | 1.09–1.10 | 7–18 |
| 扁团 7000 | 113–115 | 1.42、1.43、1.54 | 1.14–1.16 | 50–76 |
| 圆球 10000 | 104–106 | 1.34、1.37（第三个没算完） | 1.12、1.12 | 52–57 |
| 扁团 10000 | 130–131 | 1.32、1.37、1.46 | 1.05–1.17 | 55–374 |

- **趋势有，但小。** 长宽比和直径的秩相关（一个量跟着另一个一起变大的程度，+1 = 总是一起变大，0 = 没关系）：23 个起点 0.51（p = 0.014）；圆球单看 0.53（p = 0.10），扁团单看 0.19（p = 0.56）。"一眼看得出"的 23 个里 1 个（扁团 7000 的一个种子，1.54）。
- **松的团两步就压实了**（每个粒子挨着的邻居 3 → 6.2 个），之后长宽比涨得很慢。
- **压实以后的变化**和直径的秩相关：这一批 21 个起点（去掉漂出 100 µm 以上的 2 个）0.72（p = 0.0002）；连同以前那一轮的 27 个压实的起点（40.6–81.0 µm，同样的量法：0.98–1.22，多数 1.00–1.10）一共 48 个，0.76（p < 10⁻⁹）。也就是说团越大、压实以后还能再被压扁一点点，但最大的也只有 1.17 倍。
- **换到点形声阱以后大团被甩走。** 点形声阱结束时离起点：2000、4000 个泡的全部 0–1 µm；7000、10000 个泡的算完的 11 次全部 286–705 µm。原因（自己的理解）：线形声阱期间大团已经沿零线漂出几十微米，点形声阱的另一对喇叭打开时，团不在它的波谷上。

### 结果：先弄松再压（16 个泡一组；图 `fig_size` c，动画 `size_loosen_36.mp4`、`size_loosen_48.mp4`）

| | 弄松 36 | 弄松 48 |
|---|---|---|
| 弄松的那一步里团的中心挪了多远 | 58–1125 µm（圆球 2000：58–323；扁团 4000：724–1125；扁团 10000：700–746） | 多数 1–42 µm；扁团 7000：19–274，扁团 10000：11–120 |
| 线形声阱结束时相机看还是一个团 | 24 次里 0 次 | 24 次里 20 次 |
| 其中一眼看得出 | — | 5 次：扁团 2000（2.46、2.74）、扁团 4000（1.58、2.05）、扁团 7000（1.92） |
| 长宽比（还是一个团的那些） | — | 圆球 1.17–1.47（和只用声阱压一样）；扁团 1.04–2.74 |

弄松 48 下长宽比和直径的秩相关 0.06（20 次）：看不出团越大越好，最大的 131 µm 扁团是 1.04、1.32。

### 大团怎么算得快

**参考的 PDF 说了什么，用了哪一条。** 第一份 PDF 是另一套更简单的线性模型（没有粘力、泡不碰撞）里的做法：团里靠外的泡把里面的泡"挡住"以后，近处的泡逐个算、远处的按组算；团大了把一组做大，让"单元"的个数保持在一千左右。本仿真器早就是"按组算"（16 个泡一组），所以这次做了三件事：把解联立方程那一步做快（下面）；让造起点的程序省内存、能造到 16000 个泡；按用户的要求把一组做到 64、128 个泡（下一小节）。

**"旧分解 + 迭代修正"**（仿真器的运行开关 `coupling_reuse`，默认关着；`forces.KeptFactorisation`）。每个仿真小步要解一组联立方程：每个粒子的振动受别的所有粒子影响，未知数的个数 = 粒子数。以前每个小步都把这张表从头分解一遍（用时随粒子数的三次方涨）。相邻两个小步之间粒子只挪一点点，这张表几乎没变，所以现在留着早先那次分解，每步只在它上面迭代几次修正，并且每次都拿这一步现算的表核对：解的误差不超过 10⁻¹⁰ 才收下，否则重新分解。隔多久主动换一次新的分解按"迭代次数 × 已经用了几步"的计数定，不看时钟，同样的输入每次走的路一样。细节在仿真器的 `docs/MODEL_AND_CALLFLOW.md`。

计时（`planner/size.py timing`，笔记本，单线程，2.75 MHz 线形声阱下 200 个小步，同一个起点先后两种做法各算一遍；`data/20261213_size_timing_laptop/one_thread.json`，图 `fig_size` d）：

| 粒子数（泡数） | 125（2000） | 250（4000） | 438（7000） | 625（10000） |
|---|---|---|---|---|
| 一个小步，每步重新分解（毫秒） | 12.8 | 37.2 | 102.0 | 179.8 |
| 一个小步，旧分解 + 迭代修正 | 11.8 | 31.0 | 80.7 | 136.6 |
| 整个小步快了几倍 | 1.08 | 1.20 | 1.26 | 1.32 |
| 其中解方程那一块（毫秒） | 2.3 → 1.3 | 9.8 → 3.5 | 27.7 → 8.8 | 65.1 → 20.6 |
| 解方程那一块快了几倍 | 1.8 | 2.8 | 3.2 | 3.2 |
| 每步迭代几次；200 步里重新分解几次 | 5.0；10 | 5.5；13 | 6.0；14 | 5.9；13 |
| 200 步以后粒子位置和原来最多差 | 5 × 10⁻⁸ nm | 5 × 10⁻⁸ nm | 1.4 × 10⁻⁶ nm | 1.2 × 10⁻⁷ nm |

整个小步只快两三成，是因为解方程只是其中一块：625 个粒子时用了它以后，接触步（粒子互相顶住的那部分计算）59.6 毫秒占 44 %，查每个泡的振动 22.3 毫秒，粒子两两之间的力 20.1 毫秒，解方程 20.6 毫秒。这份计时是早一版的设置（"重新分解一次抵得上 22 次迭代"；测试里用的是 17 + 0.0185 × 粒子数）。文件里另有一行 1250 个粒子的（两个 10000 泡的团并排，只算了"每步重新分解"的 60 个小步，对照没算完就停了），没有用。服务器上的计时排在最后，用户让停止计算时还没有开始。

### 一组放 64、128 个泡（照第 11 节比 8、16、32 的办法；图 `fig_size_groups`，动画 `size_groups.mp4`）

做法：同样的起点编号在三批里是同一个团（核对过全部起点：泡的半径一个不差，位置最多差 0.0002 µm 的舍入误差；10002 号在 16 个一组那批里泡的存放顺序不同，团是同一个）、同样的旋钮，只有"一组几个泡"不同（改动文件 `configs/size_group_064.json`、`size_group_128.json`；分组时的两个长度按立方根跟着变：12.0、15.1 µm）。分出来的组不是整整齐齐的 16、64 或 128 个：16 那一批一组 4–36 个泡，64 那一批 32–107 个，128 那一批 74–187 个。64 个一组那批 90 次全部算了；128 个一组那批算了 63 次（4000 个泡的扁团和 7000、10000、16000 个泡的全部；2000 个泡的和 4000 个泡的圆球没算），用户让停了。

**用时**（服务器，同时算 12–15 份；一次计算 = 33 步旋钮）

| | 16 个一组 | 64 个一组 | 128 个一组 |
|---|---|---|---|
| 粒子的直径（µm） | 9.0–9.6 | 14.3–15.3 | 18.0–19.3 |
| 2000 / 4000 / 7000 / 10000 / 16000 个泡分成几个粒子 | 125 / 250 / 438 / 625 / — | 31 / 62 / 109 / 156 / 250 | 16 / 31 / 55 / 78 / 125 |
| 一次计算几分钟：2000 个泡 | 1.0 | 1.0–1.3 | 没算 |
| 　4000 个泡 | 2.5–3.8 | 2.0–2.7 | 3.7–4.2（扁团） |
| 　7000 个泡 | 8.9–20.9 | 4.2–6.0 | 5.3–7.6 |
| 　10000 个泡 | 18.7–32.6 | 7.2–9.0 | 8.0–11.3 |
| 　16000 个泡 | 没算 | 12.4–15.9 | 16.2–20.1 |
| 同一个 10000 泡的团头一段（2200 个小步）：总共；其中接触步 | 315 秒；184 秒 | 142 秒；15 秒 | 203 秒；4 秒 |
| 同一个 16000 泡的团头一段 | — | 246 秒；26 秒 | 365 秒；9 秒 |

从 16 到 64，接触步从 184 秒降到 15 秒，其余部分（主要是声力）131 秒 → 127 秒，没有变；到 128，其余部分涨到 199 秒。和第 11 节看到的一样：粒子少到一定程度，时间就不花在粒子两两之间了，查表是每个泡查一次，和分成几组没有关系；组内的泡还要联立解一次，这一步随一组的泡数涨（自己的理解，没有单独计时）。

**第二份 PDF 列的六条，逐条对照**

| PDF 说的风险 | 本仿真器里的情况 | 这次量到的 |
|---|---|---|
| ① 声音可能算错：组与组按中心的距离算，整组泡当成感受到同一个外来声压，组越大越不准，"必须先查" | 是这样算的（组内每个泡各查各的表、组内联立解一次；组与组之间按中心） | 声力核对，见下表 |
| ② 每个单元各受各的阻力时，换了分组时间尺度会变 | 不会：粒子的阻力半径 = 组里各泡半径之和，分组不改每个泡的阻力；整块平移用整团阻力 | 同一个团的长宽比曲线头 0.3 秒三批重合（`fig_size_groups` a），时间尺度没有变 |
| ③ 粘力要重新换算 | 一直是按"每单位断面拉力相同"换算：粒子之间的粘力 = 6 pN × 两组之间泡对泡的接触数 ÷ 碰着的粒子对数 | 每对粒子的粘力 88–98 pN（16）、317–372 pN（64）、685–890 pN（128） |
| ④ 形状分得清要团最窄的方向排得下 5 层单元 | — | 16 个一组：24 个起点里 21 个够 5 层；64 个一组：30 个里 14 个（4000 个泡的圆球 3 个里 2 个、7000 个泡以上的圆球、16000 个泡的扁团）；128 个一组：30 个里 6 个（10000、16000 个泡的圆球） |
| ⑤ 泡这一级的现象看不到了 | 同意；这里只看整团的形状 | — |
| ⑥ 结果更"颗粒"，要重复 2–3 次 | 每种大小、形状 3 个种子 | 3 个种子之间长宽比差 0.05–0.3，和分组带来的差别（约 0.1）一样大 |

PDF 里另有一条"先做 1 % 扰动测试"没有照做：这里直接拿"每个泡单独算"当标准量差多少，比看对扰动敏不敏感更直接（自己的判断）。

**声力核对**（`planner/size.py forces`；两个团：60 µm 和 105 µm 的圆球；声力 = 声场直接给的力 + 泡与泡之间的力，不算粘力、浮力。表里的数 = 声力对团的两个方向的力矩（Σ 粒子离中心的距离 × 力，沿喇叭连线和垂直于它各一个）合起来和标准差多少，0 = 一样，1 = 差得和力矩本身一样大）

| | 60 µm：16 / 64 / 128 个一组 | 105 µm：16 / 64 / 128 个一组 |
|---|---|---|
| 测试里压团用的线形声阱（2.75 MHz） | 0.10 / 0.33 / 0.20 | 0.03 / 0.07 / 0.07 |
| 测试里弄松用的声音（波峰压在团上；0.6 MHz / 0.35 MHz） | 0.28 / 0.36 / 0.54 | 0.06 / 0.34 / 0.39 |
| 只开一对、波谷压在团上：0.25 MHz | 0.006 / 0.03 / 0.03 | 0.14 / 0.20 / 0.27 |
| 　0.5 MHz | 1.80 / 2.29 / 0.90 | 0.39 / 0.71 / 0.82 |
| 　1 MHz | 0.97 / 0.78 / 0.82 | 0.15 / 0.41 / 0.37 |
| 　1.5 MHz | 0.44 / 0.68 / 0.70 | 0.19 / 0.38 / 0.31 |
| 　2 MHz | 0.39 / 0.33 / 0.32 | 0.15 / 0.19 / 0.18 |
| 　2.75 MHz | 0.11 / 0.35 / 0.20 | 0.05 / 0.13 / 0.14 |

- 105 µm 的团在线形声阱下，整团的合力是标准的 1.02、0.98、0.95 倍（方向差 2–4°），压扁的力矩差一成以内，三种分组都能用。
- 同一个团、同一个声阱，逐个粒子比"声场直接给的那部分力"差得多：0.66、0.85、0.90（组越大越差，和 PDF 说的方向一致），但这些差别加到整团上互相抵掉了。
- 0.25–1.5 MHz（团自己的集体频率附近，弄松用的音调在这里）差别最大，16 个一组在 0.5 MHz 也差 0.39–1.8。这条对已经采用的 16 个一组也成立，以前没有量过。
- 另两个团（131 µm 的扁团、16000 个泡的扁团）的核对排在最后，没有算。算标准很慢：10000 个泡要 401 秒（3 个线程），分组的只要 2–3 秒。

**同一个团、同样的旋钮，形变差多少**（头一个线形声阱结束时的长宽比；只算两批里相机看都是一个团的）

| | 64 ÷ 16 | 128 ÷ 16 |
|---|---|---|
| 只用声阱压：对数；比值的中位数（10 %–90 %）；秩相关 | 23 对；0.92（0.85–1.00）；0.21（p = 0.34） | 14 对；0.89（0.85–0.93）；0.50（p = 0.07） |
| 　其中够 5 层的 | 7 对；0.93 | 2 对；0.89 |
| 先弄松再压 | 19 对；0.89（0.77–1.32）；0.57 | 10 对；0.94（0.85–1.01）；0.59 |
| 一眼看得出的次数（16 个一组 → 这一批）：只用声阱压；弄松 48 | 1 → 0；5 → 6 | 1 → 0；5 → 2（只算了 21 个起点） |

大组的长宽比低约一成，而且哪个团变得多、哪个变得少，两批排不到一起（秩相关 0.21）。原因（自己的理解）：这些团的长宽比都挤在 1.2–1.5 之间，三个种子之间的差别和分组带来的差别一样大；大粒子排的层数少，团更"硬"。

**各批里"团越大形变越大"还在不在**（只用声阱压，长宽比和直径的秩相关）

| | 16 个一组 | 64 个一组 | 128 个一组 |
|---|---|---|---|
| 起点数；直径范围 | 23；59–132 µm | 29；59–155 µm | 21；94–155 µm |
| 秩相关 | +0.51（p = 0.014） | +0.04（p = 0.85） | −0.72（p = 0.0002） |
| 16000 个泡的团的长宽比 | 没算 | 圆球 1.27、1.30、1.34；扁团 1.24、1.33 | 圆球 1.14、1.18、1.19；扁团 0.95、1.16、1.17 |
| 16000 个泡的团漂了多远（µm） | — | 140–422 | 390–467 |

128 个一组那批里团越大长宽比反而越小，是因为最大的团在线形声阱的 1 秒里已经沿零线漂出 400 µm 上下，离开了声阱对着的地方。

**没算完和提前停下的**：16 个一组 72 次里 2 次没算完（都是 10001 号起点，停在点形声阱那一段：团被甩出去拉成 800 µm 长的一条，接触步越算越慢，一段用满了 1800 秒）；64 个一组 90 次里 7 次、128 个一组 63 次里 8 次提前停下，全部是团里有粒子冲到通道尽头（`PRETRAIN_WALL_GUARD`），15 次里 13 次是弄松 36 的那一组。

### 仿真器和本工程改了什么

- 仿真器（`new_microbubble_aggregation`，没有提交）：`microbubble/forces.py` 加 `KeptFactorisation` 和 `collective_fundamental(..., reuse=)`、`CPUForces(..., coupling_reuse=)`；`microbubble/integration.py` 认任务里的 `coupling_reuse`，运行摘要里记解了几次、迭代几次、分解几次；`microbubble/initial_conditions.py` 的 `irregular_cluster_3d` 里"哪个泡碰着哪些泡"改成用到哪一行才算哪一行（以前先建整张表，泡上万时内存放不下）；`docs/MODEL_AND_CALLFLOW.md` 加了一小节。不写 `coupling_reuse` 时新加的语句一句都不执行，算的还是原来那段代码。
- `worldmodel/datagen/starts.py`：把"长一个团"（`clump`，可以让压扁的方向竖着）和"分组、定粘力"（`particles_of`）从 `make_start` 里分出来，`planner/size.py` 和造样本共用同一段；`generate.py` 分出 `finish_run`；`simulate.py` 认 `coupling_reuse`、`force_threads`，加了只算一次声力的 `force_model`。
- `worldmodel/planner/size.py`（新）：`starts` 造起点，`list` 列清单，`timing` 计时，`forces` 声力核对。
- `worldmodel/figures/size.py`（新）：`test` 画 `fig_size`、三段动画、`SIZE_TEST.json`；`groups` 画 `fig_size_groups`、一段动画、`SIZE_GROUPS.json`。`figures/cycle.py` 的动画一格可以带自己的起点文件夹。

### 图和动画

| 文件 | 画的是什么 |
|---|---|
| `figures/20261213_size_test/fig_size.png`、`.pdf` | a = 只用声阱压，线形声阱结束时的长宽比对起点时的直径（蓝圆 = 圆球，橙方 = 扁团，灰圈 = 以前那一轮压实的起点；虚线 = 1.5）。b = 压实以后的变化对压实那一刻的直径（空心 = 已经漂出 100 µm 以上）。c = 先弄松再压（两种弄松各一种颜色；空心 = 量的那一刻不是一个团）。d = 一个仿真小步的用时对粒子数，两种解法，点上的数 = 快了几倍（笔记本）。 |
| `size_trap.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 四格 = 2000、4000、7000、10000 个泡的圆球（种子 0），只用声阱压，同一套旋钮。每格按粒子走到过的最远处定看多大一块，所以比例尺不一样：前两格 20 µm，后两格 500 µm（团在换点形声阱时被甩了出去）。下面两张小图 = 每个粒子挨着几个邻居、长宽比随时间。 |
| `size_loosen_36.mp4`、`size_loosen_48.mp4` | 同样四个起点，每个声阱前弄松一步，两种弄松各一段。36：团在头一步就被甩出去、扯散，长宽比量不出来（右下的小图基本是空的）。48：团留在原地，长宽比和不弄松差不多。 |
| `SIZE_TEST.json` | 上面各表的数、每个起点每一次的数、以前那一轮的对照、计时。 |
| `figures/20261213_size_groups/fig_size_groups.png`、`.pdf` | a = 同一个 10000 泡的团、只用声阱压，长宽比随时间，三批各一条线。b = 只用声阱压，线形声阱结束时的长宽比：横 = 16 个一组，纵 = 大组，一个点 = 一个起点（空心 = 这一批里团最薄的方向排不下 5 层粒子；斜线 = 两批一样）。c = 先弄松再压，同样的画法。d = 声力核对：力矩和"每个泡单独算"差多少，对音调（线 = 两个团的中位数）。 |
| `size_groups.mp4` | 三格 = 同一个 10000 泡的团在三批里，只用声阱压。 |
| `SIZE_GROUPS.json` | 三批的对照数、各批随直径的趋势、声力核对的全部数。 |

### 核对

- 三批里同一个编号是同一个团：16 个一组那批的 24 个起点逐个和另两批比，泡的半径一个不差，位置最多差 0.0002 µm（舍入误差；10002 号泡的存放顺序不同，按位置排好再比是同一个团）；64、128 两批的 30 个起点泡和位置完全相同。（`FORCES_*.json` 里的 `same_bubbles` 在 64、128 两批写着 False，是当时按"分毫不差"比的；程序已改成位置只许差 0.001 µm 以内，这两个文件没有重算。）
- "旧分解 + 迭代修正"算出的粒子位置和每步重新分解的最多差 1.4 × 10⁻⁶ nm（上面计时表）；测试里它每一步都拿现算的表核对了误差。
- 16 个一组那批 72 次、64 个一组那批 90 次都算了；提前停下的原因逐个读过（上面）。
- 数据图、四段动画最后一刻的画面都看过。
- 没有重做的核对（用户 12-13："不要进行无意义、多余、耗时的验证与测试"）：`make_start` 拆成两段以后造样本的结果是不是和以前逐个数相同，没有重跑；"旧分解 + 迭代修正"没有再拿一条长的运行和原来的比。

### 用时，在哪里跑的

- 全部仿真在服务器上跑（用户 12-13：能连上就在服务器上跑）。18:59（UTC）开始：16 个一组那批 72 次，同时算 12 份，3828 秒；造 64、128 两批的 60 个起点在 19:30–20:13（和上一批同时进行；16000 个泡的一个约 8 分钟）；64 个一组那批 90 次，同时算 15 份，2081 秒；128 个一组那批 20:47 开始，21:29 用户让停，算完 63 次。声力核对两个团约 7 分钟。21:33–21:39 之间服务器有几分钟连不上（那时计算已经停了；主机没有重启），之后恢复。
- 计时在笔记本上（早先量的那一份）；画图、做动画在笔记本上（服务器没有 Arial 字体），约 5 分钟。
- 本机的数据：`data/20261213_size_starts/`（16 个一组的 24 个起点，20 MB）、`_size_starts_group_064/`、`_size_starts_group_128/`（各 30 个起点）、`_size_test/`（45 MB）、`_size_test_group_064/`（19 MB）、`_size_test_group_128/`（8.6 MB，63 次）、`_size_forces/`（两个团的声力核对）、`_size_timing_laptop/`、`_size_logs/server/`（服务器上的启动脚本和日志）。各次每一段的原始输出只在服务器上。
- **服务器上留下的**：`/workspace/new_microbubble_world_model/data/20261213_size_*`（含 128 个一组那批停下时算到一半的 14 个文件夹，没有删）；`/workspace/scratch/size_test_20261213/`（脚本和日志）；`/workspace/scratch/backup_20261213_before_size_test/`（上传前那几个程序文件原来的样子）；16 个一组的文件夹里多两个没用上的 16000 泡扁团起点（16011、16012）。服务器上换成笔记本这一版的程序文件：仿真器的 `forces.py`、`integration.py`、`initial_conditions.py`，本工程的 `datagen/starts.py`、`generate.py`、`simulate.py`、`planner/size.py` 和这一节的几个设置文件。

### 读这些数要知道的几件事

- **最大只到 155 µm。** 16 个一组算到 132 µm，64、128 个一组算到 155 µm。PDF 里说的 250 µm（约 13 万个泡）没有算：现在分组要先解一张"泡对泡"的联立方程，13 万个泡要约 260 GB 内存，造不出来。"团要大到 250 µm 才行"这次既没有证实也没有否定；能说的是 60 → 155 µm 这一段没有看到要变好的苗头，漂走的问题倒是越来越重。
- **声阱一直对着起点时的位置。** 大团漂出去以后压的是空地。让每一步对着团此刻的位置，这一轮没有试。
- **新起点是松的，以前的起点是压实的**，两批的长宽比不能直接比，只能比"压实以后的变化"。
- **后两段（点形、转过 90° 的线形）对 7000 个泡以上的团无效**，没有用它们下结论。
- **一组 64、128 个泡的两批没有 16 个一组的 16000 泡对照**（用户问过造上万个泡有没有必要，这两档在 16 个一组下停了）；128 个一组那批缺 2000 个泡的 6 个起点和 4000 个泡的 3 个圆球。
- **声力核对只有两个圆球**，标准本身是这个仿真器的线性联立模型，不是实验。
- **每种大小、形状只有 3 个种子**，头一对喇叭的方向各不相同；秩相关的 p 值是这么少的点上算的。
- **服务器上的计时没有做**，"快了几倍"只有笔记本上的数。
- **同一次计算换一台机器可能不一样**（第 32 节），整团阻力下的次数、百分数只能当机会看。

**自己的判断。** 对（2）：这一轮的数不支持"只是因为团不够大"。只用声阱压，团大一倍多，长宽比只多 0.1，压实以后最多再变 1.17 倍；弄松的那一步照样把团甩走，团越大甩得越远。真正拦着的有两件事，都和大小无关或者随大小变坏：压实的团本身很难再变形（第 26 节就看到"松紧比宽度要紧"）；整团阻力下团会走，而声阱还对着老地方。对（3）：解方程那一步可以做快三倍，但它只占一个小步的三分之一，整体只快两三成；把一组做到 64 个泡能把万泡团快两三倍，代价是形变低一成、低音调的声音不准，128 个一组没有好处。下一步如果还要试更大的团，瓶颈已经不在走时间步，而在造起点（分组时那张"泡对泡"的表）。

## 34. 修改方案的问题一到三：粒子的阻力半径和"粒子间流体相互影响"、脱离时速度突变、弄松时把团留在原地（2026-12-14，仿真在服务器上跑）

**这一节做什么。** 用户 12-14 给了一份修改方案（`/home/lzy/projects/修改方案：让声阱能使微泡团变形并带着走.pdf`），要求照它把问题一到问题三实现、解决、验证，在服务器上跑，每个问题出图或动画。方案的问题四（样本生成器、世界模型怎么跟着改）和验证项 T4–T6 不在这一次的范围里，没有做；样本生成器的设置（`configs/generator.json`）也没有动，还是整团阻力。

方案说的三个问题：

- **问题一：团整个走得快，变形却慢一两百倍。** "整团阻力"（第 31、32 节）只把连在一起的一块的平移改成按实心球算，块内粒子之间的相对运动（变形）还是按每个粒子自己的阻力算，而一个粒子（一组 16 个泡）的阻力半径取的是组内各泡半径之和（约 28 µm）。方案分两步改：**1a** 把粒子的阻力半径换成接触半径（约 4.6 µm；挤在一起的一组泡，水从外面绕过去）；**1b** 把整团阻力换成"粒子间流体相互影响"——每个粒子的速度里算上别的粒子带起来的水流（Rotne–Prager–Yamakawa 公式），不再分块，平移和变形用同一套算法。
- **问题二：粒子一离开团，阻力立刻换一种算法，速度突然变成几倍。** 方案认为做了 1b 就没有了。
- **问题三：弄松的那一步把团甩走。** **3a** 在零点上弄松（两对喇叭的波谷都压在团上、错开四分之一拍，音调取团的跷跷板频率的 0.7–0.95 倍）；**3b** 声阱把团稳住、同时用低音调弄松（先用"一步里弄松和声阱交替"近似，正式做法是两个音调同时出、声力相加）。

这一节的几个叫法。**每个粒子各受各的** = 最早的算法（12-13 以前）。**现状** = 整团阻力，粒子的阻力半径取组内各泡半径之和。**只做 1a** = 整团阻力 + 接触半径。**不分块** = 1a + 1b 照方案原样（粒子间流体相互影响 + 接触半径）。**新算法** = 1a + 1b，再加这一次做出来的一条处理：粘在一起的一块粒子在算水流时当成不变形的一块（下面"1b 照原样做出了三件怪事"）。**粘在一起** = 两个粒子的表面相隔不到粘力的作用范围（0.2 µm）。**挨着几个邻居** = 每个粒子平均挨着几个粒子（压实的团 6 个以上，同第 27–33 节）。**长宽比** = 团垂直于头一对喇叭连线方向的大小 ÷ 沿连线方向的大小，再除以起点时的值。**弄松通过** = 方案 T3 的三条同时满足：这一步结束时团的中心挪动小于 10 µm、每个粒子少挨了 1 个以上的邻居、相机里还是一个团。

**结论先说。**

- **问题一：做了，变形快了 6–9 倍，但压实的团照样压不动。** 摊开的团在线形声阱里变窄走完 63 % 的时间：中团从 486 毫秒降到 53 毫秒，大团从 574 毫秒降到 69 毫秒；压出来的长宽比也更大（中团 1.49 → 1.86，大团 1.36 → 2.37），声阱从线形换成点形再换回线形时团跟着变（中团 1.86 → 1.20 → 1.79；以前换回去不动，1.33 → 1.36）。压实的中团原样放进声阱，新算法下和以前一样不动（长宽比 1.01，邻居 6.49 → 6.46）。这些变化**大部分来自 1a**（只做 1a：82 / 111 毫秒，中团 1.68 → 1.09 → 1.59），1b 再添一点。
- **1b 照方案原样做，在压实的团上不能用；加了一条处理以后能用。** 原样的 1b 让压实的团在声阱下像一滴水那样流开（方案自己提醒要核对的那一条），还让团不出声也自己漂、自己被压扁。处理办法是"粘在一起的一块粒子在算水流时当成不变形的一块"，写成仿真器里另一个开关值（`cluster_drag = rpy_bonded`）；方案原样的那一种留着（`rpy`），当对照。
- **问题二：小了一大截，没有完全消失。** 一个粒子离开团的那一刻，速度一下子变成：现状 4.5–6.8 倍，只做 1a 1.00–1.04 倍，不分块 1.000–1.002 倍，新算法 1.21–1.35 倍。一小块（2–32 个粒子）离开时：现状 2.7–33.5 倍，只做 1a 1.5–5.5 倍，不分块 1.000–1.002 倍，新算法 1.06–3.0 倍。方案说的"做了 1b 就没有了"对不分块的那一种成立；它不能用，换成新算法以后又有了一次小的突变（块的速度换成自己的速度）。
- **问题三：3a 不行，3b 行一半。** 在零点上弄松（3a）在三种阻力算法下都弄不松：三种算法、8 种设置、6 个起点里，只有 1 次每个粒子少挨到 1 个以上的邻居（那一次团挪了 10 µm 以上），多数反而更紧，团还漂 4–107 µm，没有一次通过。原来的"波峰压在团上"照旧把团甩走（新算法下 159–556 µm）。让声阱同时稳着（3b）管用：新算法下"弄松 1 毫秒、点形声阱 4 毫秒交替"6 个起点里 4 个通过，"两个音调同时出"3 个通过；现状（整团阻力）下也各有 3 个通过。**通过的几乎都是直径 41–50 µm 的团：58 µm 的那个在全部设置里只通过 1 次，最大的两个（69、81 µm）哪一种做法都没通过。**
- **各项验证**（细数在下面各小节）：

| 验证项 | 结果 |
|---|---|
| 开关都关着时，轨迹和改动前逐位相同 | 已通过（整团阻力、每个粒子各受各的各一条运行，粒子位置一位不差；最后一版程序又比了一遍） |
| T1 整团平移：粒子间流体相互影响 = 实心球的 1.1–1.3 倍 | 每个粒子受同样的力：已通过（51 个起点 1.16–1.31，50 个在范围里）。真实的声阱力：未全部通过（新算法对整团阻力，压实的 27 个起点里 15 个在范围里，中位数 1.18；不分块 7 个，中位数 1.38） |
| T2 声阱挪一下，走完 63 % 的时间和整团阻力同一量级 | 已通过（新算法是整团阻力的 0.62–0.97 倍；不分块 0.51–0.96 倍） |
| T2 仿真小步减半，差别小于 3 % | 新算法已通过（18 次里最大差 2.7 %）；不分块未通过（18 次里 4–5 次超过 3 %，最大 10 %） |
| T3 弄松：中心挪动 < 10 µm、每个粒子少挨 ≥ 1 个邻居、还是一个团 | 方案列的两种弄松（波峰；在零点上）在三种阻力下**未通过**（0 次）。加了声阱的两种做法部分通过（6 个起点里最多 4 个） |
| 另加的对照：压实的中团在声阱下是否仍然不动 | 不分块未通过（明显流动：长宽比 1.26，邻居 6.49 → 4.19，漂 26 µm）；新算法已通过（1.01，6.49 → 6.46，挪 1 µm） |
| 换一次音调的开销（交替之前先量） | 已量：12–67 毫秒一次（77–208 个粒子），一步 40 次是 0.5–2.7 秒，可以不计 |
| 未运行 | 不配接触半径的两种（只做 1b）的 T3 和对照；现状（整团阻力）下第 26 节的对照（第 32 节已有它的结果）；只做 1a、不分块下的"交替""同时出"；第 26 节那套题的小步减半 |

图和动画在 `figures/20261214_drag_laws/`，数据在 `data/20261214_*`。程序：`planner/flow.py`（不走时间步的核对、换音调计时），`planner/drag.py`、`planner/trap.py`、`planner/cycle.py`（原样的三套题，各多了"用哪种阻力算法"一项），`figures/flow.py` 画图、做动画。设置：`configs/flow_test.json`、`drag_rpy.json`、`drag_rpyb.json`、`trap_rpy.json`、`loosen_node.json`、`loosen_hold.json`、`loosen_both.json`。

### 仿真器和本工程改了什么

仿真器（`new_microbubble_aggregation`，没有提交）。四个运行开关，都默认关着，不写时新加的语句一句不执行：

| 任务里写 | 做什么 |
|---|---|
| `"particle_drag": "contact"`（可另写 `"particle_drag_factor"`，默认 1） | 1a：粒子的阻力半径 = 接触半径 × 系数。不写（`"members"`）= 组内各泡半径之和 |
| `"cluster_drag": "rpy"` | 1b 照方案原样：`hydrodynamics.interaction_force` 在力算完之后、接触步之前给每个粒子加一份力，让它没有接触时的速度等于算上别的粒子带起来的水流以后的速度。壁的处理同整团阻力。方案列的三处近似原样保留 |
| `"cluster_drag": "rpy_bonded"` | 1b + 第 2 处近似的处理：粘在一起的粒子连成块，块在算水流时当成不变形的一块——只有整块受的合力带起水流；块靠着壁时合力里指向壁的那一份由壁顶住，也不带起水流；算出来的附加力整块加起来，再按各粒子的阻力分回去。块内粒子之间的相对运动和不开开关时一样 |
| `integrate_pretrain(..., second_response=)` + 任务里 `"second_frequency_Hz"`，某一段里再写 `"second_amplitude_Pa_equivalent"`、`"second_phase_rad"` | 3b 的正式做法：这一段的每个小步用停在第二个音调上的另一个算力对象再算一次声力，两份相加以后再进阻力算法和接触步 |

改的文件：`microbubble/hydrodynamics.py`（新函数 `interaction_force`）、`microbubble/integration.py`（认这几个开关，运行标签、轨迹文件里多出的几项）、`workflows/f10ag.py`（把 `particle_drag` 两项传下去）、`docs/MODEL_AND_CALLFLOW.md`（四段说明）。

本工程：

- `worldmodel/datagen/simulate.py`、`helmet.py`：认第二个音调（旋钮里的 `second_tone_Hz`、`second_amplitude_Pa_eq`、`second_timing_rad`），把它交给仿真器。
- `worldmodel/planner/execute.py`：`chained` 的每一段可以有自己的时长（`duration_s`，交替用），可以带第二个音调。
- `worldmodel/planner/cycle.py`：`plan` 多一个参数"用哪种阻力算法"（设置里 `laws` 的一个名字）；弄松多了三样——在零点上弄松（`loosen_plates = node2`、`loosen_tone = dipole`、`loosen_dipole_factor`）、和点形声阱交替（`loosen_alternate = [[弄松几秒, 声阱几秒], …]`）、同时出点形声阱（`loosen_hold_strength`）。同时出时，两个音调在竖通道里的最大声压之和超过上限（30 kPa）就把两组旋钮一起按比例调小。
- `worldmodel/planner/drag.py`、`trap.py`、`spectrum.py`：阻力算法从设置里的 `laws` 读，不再写死两种。
- `worldmodel/planner/flow.py`（新）：`speeds`（不走时间步，同一份声力在几种算法下让团平移多快、压扁多快）、`detach`（一个粒子、一小块粒子离开团的那一刻速度跳不跳）、`switching`（换一次音调要多久）。
- `worldmodel/figures/flow.py`（新）：`one`、`two`、`three` 各画一个问题的图和动画。

### 1b 照原样做出了三件怪事，和怎么处理的

方案在 1b 的第 2 处近似里写了："附加力会放大接触力，粘附力相对变弱。要核对压实的团在声阱下是否仍然不动。"核对的结果是不行，而且不止这一件。根子是同一个：靠接触、粘力或壁顶住的受力平衡本来不带起水流，可是附加力只由外加的力算出，没有算进这些反力。

1. **压实的团在声阱下流开。** 声阱一边往里挤、一边没有力，附加力要求一种"沿挤的方向往里、往两边往外"的流动，只剩粘力拦着。第 26 节那套题，压实的中团原样：长宽比 1.26（以前 1.01），每个粒子挨着的邻居 6.49 → 4.19，中心漂 26 µm，10 次里 1 次没算完。
2. **不出声，团自己漂。** 粘力在团里成对出现、互相抵消，平均每个粒子约 230 pN，比声力还大。它也被当成"会带起水流的力"，在不对称的团上这些水流合起来不是零。不出声放 0.102 秒，6 个起点的团漂了 6–36 µm（最快每秒 340 µm），方向一直不变。
3. **不出声，靠在通道顶上的团被自己的浮力压扁。** 浮力同样被放大（48 个粒子的压实块：附加力是浮力的 11 倍），壁只拦住贴着它的那一层，下面的粒子被往上推。不出声放 0.102 秒，35–72 µm 厚的团变成 20–25 µm 厚。

第 2、3 件是从"不出声"的对照里看出来的（团在不出声的那一组里自己变松、自己挪地方），各用一个不走时间步的小计算确认了是哪一份力带出来的，再改的。

处理（`cluster_drag = rpy_bonded`）：粘在一起的粒子连成块，块在算水流时当成不变形的一块。只有整块受的合力带起水流，所以块内互相抵消的力（粘力、声阱里挤的那一份）不带起水流；块靠着壁时，合力里指向壁的那一份由壁顶住；算出来的附加力整块合起来，按各粒子的阻力分回去，整块多出同一个速度。改完以后不出声的对照：6 个起点的团挪 0.0–1.3 µm，每个粒子挨着的邻居变化不到 0.2 个（整团阻力下是 0.0 µm、不到 0.1 个）。

代价有两条。一是粒子离开块的那一刻速度又有一次小的突变（问题二）。二是"粘着就当成不变形"对松散的团偏硬：刚长出来的团每个粒子只挨着 3 个邻居，是一张靠粘力连着、能折能滑的网，新算法也把它当成一整块，它的变形只按 1a 加快（约 6 倍），不分块的算法给的是 15–43 倍。真实的值在两者之间；要算准得把完整的相互影响交给接触求解器，方案里明确没有做（第 1 处近似）。

### 问题一：平移和变形的快慢（图 `fig_problem1`，动画 `problem1_compact.mp4`、`problem1_spread.mp4`）

**不走时间步（T1；`planner/flow.py speeds`）。** 两批起点：27 个压实的中团、大团（第 31 节的那些，直径 41–81 µm，45–170 个粒子）和 24 个刚长出来的大团（第 33 节的，59–132 µm，125–625 个粒子，每个粒子挨着 2.6–3.1 个邻居）。声阱是三对喇叭合成的 2.75 MHz 线形声阱。同一份声力，换算法只换"力怎么变成速度"。

| 写成"每个粒子各受各的"的几倍（最小–最大，括号里是中位数） | 压实的 27 个 | 松的大团 24 个 |
|---|---|---|
| 平移（声阱离团 20 µm）：现状 | 34–191（89） | 112–450（229） |
| 平移：只做 1a | 33–189（88） | 110–442（224） |
| 平移：不分块（配不配接触半径都一样） | 69–269（125） | 157–2308（578） |
| 平移：新算法 | 63–205（112） | 137–762（312） |
| 压扁（声阱压在团的中心）：现状 | 1.0–12.8（1.0） | 1.0–1.03（1.0） |
| 压扁：只做 1a | 5.6–15.1（6.2） | 5.4–6.4（5.8） |
| 压扁：不分块 | 9.0–27.9（15.3） | 14.9–43.4（27.8） |
| 压扁：新算法 | 5.6–13.3（6.2） | 5.4–7.6（6.0） |

按中位数算，现状下平移比变形快 89 倍（压实的）、229 倍（松的大团）；新算法下是 18 倍、52 倍。差距没有抹平，是因为压实的团本来就该"整个走得动、变形走不动"，新算法保留了这一点，只把粒子自己的阻力改对了。

T1 的标准是"粒子间流体相互影响下整团的平移 = 实心球的 1.1–1.3 倍"。只留主要的团、每个粒子受同样的力时：1.16–1.31 倍（51 个起点，50 个在范围里，1 个是 1.31），团中间的粒子快、外圈的慢（各粒子的速度是平均的 0.40–1.29 倍）。用真实的声阱力、和整团阻力比时，不分块是 1.13–3.09 倍（压实的，中位数 1.38，27 个里 7 个在范围里）和 1.31–6.28 倍（松的大团，一个都不在）；新算法是 1.02–3.07 倍（压实的，中位数 1.18，15 个在范围里）和 1.18–2.07 倍（松的大团，中位数 1.37，8 个在范围里）。自己的理解：声阱的力在团上不均匀，不分块时不均匀的那一份也带起水流；新算法只让合力带起水流，所以更接近实心球，剩下出范围的是主要的团旁边还连着、粘着别的粒子的那些起点（两种算法"哪些粒子算一块"的规则不一样）。

`interaction_force` 调用一次的用时（服务器空闲时量的，`data/20261214_flow_speeds_no_wall_rule/`）：125 个粒子 0.7 毫秒，625 个 14 毫秒，随粒子数的平方涨。

**声阱挪一下（T2；`planner/drag.py`，同第 31 节的题）。** 6 个压实的起点，声阱一开始就放在离团 20、40、80 µm 的地方，看团多久回到声阱里，每种算法 18 次，全部算完。

| 算法 | 走完 63 % 的时间 | 是现状的几倍 | 小步减半以后是原来的几倍 | 超过 3 % 的次数 |
|---|---|---|---|---|
| 现状 | 10.2–38.3 毫秒 | 1 | 1.002–1.024 | 0 / 18 |
| 只做 1a | 10.2–36.6 毫秒 | 0.96–1.02 | 没算 | — |
| 只做 1b（不分块，不配接触半径） | 5.3–25.8 毫秒 | 0.52–0.95 | 0.90–1.06 | 5 / 18 |
| 不分块 | 5.2–26.3 毫秒 | 0.51–0.96 | 0.98–1.08 | 4 / 18 |
| 新算法 | 8.5–29.4 毫秒 | 0.62–0.97 | 1.000–1.027 | 0 / 18 |

不分块的两种里，团一边走一边沿零线被拉宽（结束时宽度是起点的 1.05–2.17 倍；现状、新算法是 0.74–1.15 倍），小步减半以后结果变得多，0.51 毫秒的小步对它不够细。新算法下 0.51 毫秒够用。

**对照：压实的团、摊开的团在声阱里（第 26 节那套题；`planner/trap.py`）。** 5 个中团、5 个大团起点，各两个方向；一对喇叭的 2.75 MHz 线形声阱 10 步 → 点形 10 步 → 线形 10 步；团原样和摊开（中团 1.6 倍、大团 2 倍）各走一遍。表里是中位数，方括号是 25 %–75 %。

| 团原样（压实的） | 每个粒子各受各的（12-12） | 只做 1a | 不分块 | 新算法 |
|---|---|---|---|---|
| 中团：头一段线形声阱结束时的长宽比 | 1.01 [1.00, 1.03] | 1.01 [0.98, 1.04] | 1.26 [1.14, 1.33] | 1.01 [0.98, 1.05] |
| 中团：邻居数，起点 → 这一段结束 | 6.49 → 6.47 | 6.49 → 6.46 | 6.49 → 4.19 | 6.49 → 6.46 |
| 中团：中心挪了多远（µm） | 0.2 | 0.9 | 26 | 1.2 |
| 大团：长宽比 | 1.13 [1.09, 1.15] | 1.19 [1.11, 1.36] | 1.41 [1.34, 1.49] | 1.18 [1.11, 1.44] |
| 大团：邻居数 | 5.50 → 5.75 | 5.50 → 6.07 | 5.50 → 4.92 | 5.50 → 6.08 |
| 大团：中心挪了多远（µm） | 0.2 | 2.5 | 31 | 2.2 |
| 算完的次数（中团 / 大团，各 10 次） | 10 / 10 | 10 / 10 | 9 / 10 | 10 / 10 |

| 摊开的团 | 每个粒子各受各的（12-12） | 只做 1a | 不分块 | 新算法 |
|---|---|---|---|---|
| 中团：变窄走完 63 % 的时间（毫秒） | 486 [472, 517] | 82 [72, 88] | 35 [26, 46] | 53 [48, 62] |
| 中团：长宽比，线形 → 点形 → 线形 | 1.49 → 1.33 → 1.36 | 1.68 → 1.09 → 1.59 | 1.21 → 0.95 → 1.17 | 1.86 → 1.20 → 1.79 |
| 大团：变窄走完 63 % 的时间（毫秒） | 574 [549, 583] | 111 [104, 132] | 49 [42, 59] | 69 [65, 88] |
| 大团：长宽比，线形 → 点形 → 线形 | 1.36 → 1.31 → 1.44 | 2.52 → 1.84 → 2.09 | 1.24 → 1.07 → 1.35 | 2.37 → 1.80 → 2.11 |

读法：压实的团原样，新算法和只做 1a 都和以前一样不动，方案要核对的那一条在新算法下成立。摊开的团压得快了 6–9 倍，头一步就把宽度压掉 42 %（中团）、49 %（大团），以前是 7 %、5 %；压实以后换点形声阱团变圆，再换回线形又被压长，这是以前没有的。不分块的那一种压得最快，可是团一直在自己翻动，邻居数停在 4 个多，长宽比反而上不去。

### 问题二：粒子离开团的那一刻（图 `fig_problem2`，动画 `problem2_detach.mp4`）

不走时间步（`planner/flow.py detach`）：3 个压实的起点，取团沿连线最靠外的 1、2、4、8、16、32 个粒子当"要离开的那一份"，把它往外挪 0–12 µm（每 0.1 µm 一格），只给它每个粒子 20 pN 往外的力，看它相对团的速度在相邻两格之间最多一下子变成几倍。

| 相邻两格之间速度最多变成几倍 | 现状 | 只做 1a | 只做 1b（不分块） | 新算法 |
|---|---|---|---|---|
| 一个粒子离开 | 4.5–6.8 | 1.00–1.04 | 1.000–1.002 | 1.21–1.35 |
| 一小块（2–32 个粒子）离开 | 2.7–33.5 | 1.5–5.5 | 1.000–1.002 | 1.06–3.0 |

照这个速度一小步一小步把 8 个粒子的一小块挪出去（动画的那个起点）：缝开到 30 µm 用 266 毫秒（现状）、63 毫秒（只做 1a）、52 毫秒（不分块）、65 毫秒（新算法）。现状下那一小块先几乎不动（40 毫秒时缝 1.6 µm），一断开突然变快；另三种从头就在走（9.6、22.4、14.0 µm）。

### 问题三：弄松的时候团留不留在原地（图 `fig_problem3`，动画 `problem3_loosen.mp4`）

6 个压实的起点（第 31 节走时间步的那 6 个：直径 41、43、50、58、69、81 µm，46–117 个粒子），每个只算弄松的那一步（0.102 秒），`planner/cycle.py` 每张画面量一次。三轮题：

- **T3（`configs/loosen_node.json`）**：波峰压在团上（头一对的两片，强弱 1，"音调 × 直径"取 36、48）；在零点上弄松（两对喇叭都是波谷、错开四分之一拍，音调 = 跷跷板频率的 0.7、0.8、0.9、0.95 倍，每片的强弱 1 和 0.5）；不出声的对照。
- **交替（`loosen_hold.json`，3b 的近似）**：弄松的声音和 2.75 MHz 点形声阱（三对喇叭合成，对着起点时团的中心）一轮一轮轮着出，四种排法：弄松 1 毫秒 / 声阱 4 毫秒、2 / 3、3 / 2、2 / 8。另有不出声、整步只出点形声阱两个对照。
- **同时出（`loosen_both.json`，3b 的正式做法）**：弄松的声音（强弱 1、0.5）和点形声阱（强弱 0.5、1）同时出，声力相加。点形声阱强弱 1 时自己在竖通道里就到声压上限 30 kPa，所以同时出时两边都被按比例调小：比如"弄松 1 + 声阱 1"实际是弄松 8.6 kPa + 声阱 21.4 kPa。

每一类弄松里最好的一种设置，6 个起点里几个通过：

| 弄松的做法 | 现状 | 只做 1a | 新算法 |
|---|---|---|---|
| 波峰压在团上，整步 | 0 | 0 | 0 |
| 在零点上弄松，整步（3a） | 0 | 0 | 0 |
| 波峰和点形声阱交替 | 3（弄松 2 毫秒 / 声阱 8 毫秒） | 没算 | 4（弄松 1 毫秒 / 声阱 4 毫秒） |
| 在零点上弄松和点形声阱交替 | 1 | 没算 | 0 |
| 波峰和点形声阱同时出 | 3（弄松 0.5 + 声阱 1） | 没算 | 3（弄松 1 + 声阱 1） |
| 在零点上弄松和点形声阱同时出 | 0 | 没算 | 0 |

各做法下的数（6 个起点的最小–最大）：

| 做法（"音调 × 直径"36 的那一种） | 算法 | 中心挪了多远（µm） | 每个粒子少挨几个邻居 |
|---|---|---|---|
| 波峰，整步 | 现状 | 75–269 | −0.9 到 2.3 |
| 波峰，整步 | 只做 1a | 83–406 | 1.1–3.8 |
| 波峰，整步 | 新算法 | 159–556 | −1.0 到 2.9 |
| 在零点上，0.9 倍、强弱 1 | 现状 / 只做 1a / 新算法 | 10–62 / 8–59 / 4.5–25 | 最多 0.2 / 0.9 / 0.9 |
| 波峰 1 毫秒 / 声阱 4 毫秒 | 现状 | 0.6–61（4 个小于 10） | −0.7 到 1.2（2 个不少于 1） |
| 波峰 1 毫秒 / 声阱 4 毫秒 | 新算法 | 0.3–31（4 个小于 10） | −1.0 到 2.0（4 个不少于 1） |
| 波峰 + 声阱同时出（1 + 1） | 新算法 | 1.1–83（3 个小于 10） | −0.5 到 4.2（3 个不少于 1） |
| 整步只出点形声阱（对照） | 现状 / 新算法 | 0.6–4.7 / 0.5–5.8 | 不到 0.1 |
| 不出声（对照） | 现状 / 只做 1a / 新算法 | 0.0 / 0.0–0.1 / 0.0–1.3 | 不到 0.1 |

几点读法：

- **在零点上弄松弄不松。** 三种算法各 8 种设置、每种 6 个起点，每个粒子少挨的邻居只有 1 次到 1.1 个，其余最多 0.9 个，多数是负的（更紧了）。零点确实对在团上（团的中心处声压 0.03–0.66 kPa，竖通道里最大 16.5–17.2 kPa），团还是会漂。自己的猜测：低音调的零点附近拉回的力弱，团稍微偏一点就顺着声压的坡滑走；这一条没有单独核对。
- **弄松的时间一长就拦不住。** 交替里弄松占六成（3 / 2 毫秒）时，新算法下团挪 8–365 µm，只有 1 个通过。
- **"音调 × 直径"48 的那一种留得住、弄不松**：交替和同时出里多数挪动小于 10 µm，可是少挨的邻居多数不到 1 个，一个都没通过。
- **团越大越难**：三种画了图的算法、全部设置加起来每个起点各 74 次，41、43、50 µm 的三个团通过 6、14、12 次，58 µm 的通过 1 次，69、81 µm 的 0 次（要么少挨的邻居不到 1 个，要么挪出 10 µm、被扯成几块）。这和第 27 节"58 µm 以上的团找不到弄松的旋钮"是同一件事。
- **不分块的那一种**在 T3 里的结果（记在 `PROBLEM3.json` 里，没有画）：不出声的对照里团自己就少挨 0.6–3.6 个邻居、挪 3.5–12 µm，所以它那几次"通过"不算数。

动画是 41 µm 的那个起点、新算法：整步出波峰，团在 0.1 秒里被甩出 159 µm（画面里只剩两个掉队的粒子）；在零点上弄松，团挪 14 µm、邻居数没少；交替和同时出，团留在声阱的零点上（挪 3.6、9.3 µm），邻居从 5.8 个降到 3.9、4.5 个。

### 图和动画（`figures/20261214_drag_laws/`）

| 文件 | 画的是什么 |
|---|---|
| `fig_problem1.png`、`.pdf` | a = 整团平移的速度是"每个粒子各受各的"的几倍，对团的直径（实心 = 松的大团，空心 = 压实的团）。b = 往零线上压扁的快慢是它的几倍。c = T1：粒子间流体相互影响下的平移速度比（灰点 = 每个粒子受同样的力，对实心球；三角 = 声阱的力、不分块，对整团阻力；星 = 声阱的力、新算法；灰带 = 1.1–1.3）。d = T2：走完 63 % 的时间，横 = 整团阻力，纵 = 别的算法（斜线 = 一样；空心 = 小步减半）。e = 压实的团原样，头一段线形声阱结束时的长宽比，四种算法（一个点一次仿真，横线 = 中位数）。f = 摊开的团变窄走完 63 % 的时间。 |
| `problem1_compact.mp4`、`problem1_spread.mp4`（各另有 `.png`、`.pdf` = 最后一刻） | 同一个中团（原样 / 摊开 1.6 倍），线形 → 点形 → 线形声阱，四格 = 每个粒子各受各的、只做 1a、不分块、新算法。下面两张小图 = 长宽比、每个粒子挨着几个邻居随时间。原样的那一段里，第 1、2、4 格的团不动（三条线叠在一起），第 3 格的团自己翻动、散开。 |
| `fig_problem2.png`、`.pdf` | a = 一个粒子离开团：它相对团的速度对挪开的距离，四种算法。b = 8 个粒子的一小块离开。c = 相邻两格之间速度最多变成几倍，对这一份有几个粒子。 |
| `problem2_detach.mp4` | 同一个团，8 个粒子的一小块被同样的力往外拉，四种算法各一格；下面是缝随时间怎么变。 |
| `fig_problem3.png`、`.pdf` | a–e：一个点 = 一个起点的一种设置，横 = 这一步结束时团的中心挪了多远，纵 = 每个粒子少挨了几个邻居，灰底 = 通过，空心 = 相机里已经不是一个团。a = 波峰，整步；b = 在零点上，整步；c = 波峰和点形声阱交替；d = 波峰和点形声阱同时出；e = 在零点上弄松配点形声阱（圆 = 交替，三角 = 同时出）。f = 每一类里最好的一种设置有几个起点通过。只画现状、只做 1a、新算法三种。 |
| `problem3_loosen.mp4` | 同一个起点、新算法，四格 = 波峰整步、在零点上整步、波峰 1 毫秒 / 声阱 4 毫秒交替、波峰和声阱同时出。画面按后三格定大小，第一格的团被甩出画面。下面两张小图 = 团的中心挪了多远（对数纵轴，虚线 = 10 µm）、每个粒子挨着几个邻居。 |
| `PROBLEM1.json`、`PROBLEM2.json`、`PROBLEM3.json` | 各图用到的数；`PROBLEM3.json` 里有每种算法、每种设置、每个起点的三项，含没画的不分块那一种。 |

### 核对

- **开关关着时逐位相同**：改动前后各算同一条运行（整团阻力、每个粒子各受各的各一条），每张画面的粒子位置一位不差。第二个音调、"粘成一块"的最后一版改完以后各重比了一遍，结果相同。
- **`interaction_force` 本身**：两个球的情形和公式手算的一致；和直接建完整的相互影响矩阵再乘出来的差 5.7 × 10⁻¹⁶（相对）。"粘成一块"那一支：块内互相抵消的力给出的附加力是 0（改之前是 2.5 × 10⁻¹⁰ N）；只有散着的粒子受力时和不分块的那一支一样；整块多出的是同一个速度；只和整块的合力有关；靠在顶上的块只受浮力时不多出速度；不分块的那一支和改之前逐个数相同。
- **不出声的对照**在每一轮弄松的题里都带着（上表最后一行）；三件怪事各用一个不走时间步的小计算找到了是哪一份力带出来的。
- 三张数据图和四段动画最后一刻的画面都看过。
- 没有做的核对（用户 12-13："不要进行无意义、多余、耗时的验证与测试"）：上面"未运行"的那几项；`planner/drag.py`、`trap.py`、`spectrum.py` 改成从设置读算法以后，没有拿第 26、31 节的旧设置原样重跑一遍对数。

### 用时，在哪里跑的

- 全部仿真在服务器上跑，同时算 15 份。新算法最后这一版（12-14 01:23 算完，服务器的钟）：交替 84 次 602 秒，T3 66 次 617 秒，同时出 60 次 231 秒，第 26 节那套题 40 次 378 秒，声阱挪一下 36 次 87 秒，只做 1a 的第 26 节那套题 40 次 333 秒；现状下交替 84 次 352 秒、同时出 60 次 206 秒。更早算的：T3 在现状、只做 1a、不分块下 583、807、1466 秒。
- 画图、做动画在笔记本上（服务器没有 Arial 字体）。
- **算了又作废的**（都留着，没有删）：新算法前两版的结果。名字带 `_no_wall_rule` 的是"块靠着壁时合力由壁顶住"加上之前算的，带 `_before_net_force_rule` 的是"只有合力带起水流"加上之前算的。笔记本上有 `data/20261214_flow_speeds_no_wall_rule/`、`20261214_trap_rpy/contact_rpyb_no_wall_rule/`、`20261214_loosen_hold/contact_rpyb_no_wall_rule/`、`20261214_loosen_hold/contact_rpyb_before_net_force_rule/`；服务器上另有 `20261214_loosen_node/` 下同样后缀的两个（没算完）、`20261214_flow_checks_before_net_force_rule/`、`20261214_loosen_hold/contact_rpy/`（不分块下的交替，算到一半停了）。
- 本机的数据：`data/20261214_flow_checks/`（不走时间步的核对、换音调计时）、`20261214_drag_rpy/`、`20261214_drag_rpyb/`（声阱挪一下）、`20261214_trap_rpy/contact_body|contact_rpy|contact_rpyb/`（第 26 节那套题）、`20261214_loosen_node/`、`20261214_loosen_hold/`、`20261214_loosen_both/`（三轮弄松，里面一种算法一个文件夹）。各次每一段仿真器的原始输出只在服务器上。这一轮在服务器上用的启动脚本、"开关关着时逐位相同"那项核对的脚本和设置存在 `data/20261214_run_scripts/`；运行日志（17 个）取回来放在 `data/20261214_run_logs/`。
- **服务器上留下的**：`/workspace/new_microbubble_world_model/data/20261214_*`（其中 `20261214_trap_rpy` 1.4 GB、`20261214_drag_rpy` 127 MB，别的没有量；整个盘用了 300 GB 里的 27 GB）；`/workspace/scratch/rpy_20261214/`（启动脚本、日志、几次试算、逐位相同核对的文件夹、三次中途的程序备份）；`/workspace/scratch/backup_20261214_before_rpy/`（上传前那几个程序文件原来的样子）。服务器上换成笔记本这一版的程序文件：仿真器的 `hydrodynamics.py`、`integration.py`、`workflows/f10ag.py`，本工程的 `datagen/simulate.py`、`helmet.py`、`planner/execute.py`、`cycle.py`、`drag.py`、`trap.py`、`spectrum.py`、`flow.py` 和这一节的几个设置文件。这些文件都核对过，和笔记本上的逐字节相同（服务器上没有仿真器的 `docs/`）。其中 `planner/flow.py` 开头的说明、`trap_rpy.json` 和三个 `loosen_*.json` 里 `laws.use` 的说明、这份说明文档，最后改定的字句是 12-14 08:50（服务器的钟）补传的，传之前的样子存在 `/workspace/scratch/rpy_20261214/backup_final_text/`。全部算完以后，12-14 约 01:40 到 08:38 服务器不认密钥，这段时间没有计算在跑；08:39 登录名单被平台从容器外面重写以后恢复，容器没有重启。中途我停过自己起的四份排队（按进程号），现在服务器上没有在算的东西。

### 读这些数要知道的几件事

- **"粘着就当成不变形"是这一次加的近似，不是方案里的。** 它让压实的团该不动时不动，代价是对松散的、靠粘力连着的团偏硬（上面说过），粒子离开块时速度有一次 1.2–1.35 倍的突变。
- **压实的团照样压不动。** 新算法没有改变"变形之前得先弄松"这件事，只是弄松以后压得快了。
- **1a 的代价**：一个粒子比它代表的那 16 个泡各自走时快约 6 倍，分组前后"单个泡在水里走多快"不再一致，和逐泡的对照运行不可比（运行标签里写着）。
- **壁**：和整团阻力一样，没有算贴着壁滑动时壁带来的额外阻力；方案也没有要求。
- **交替在现在的信号源上做不出来。** 一轮 5 毫秒就要换两次音调，而信号源是一批一批取命令的，两批相隔约 36 毫秒（11-24 台面实测）。它在这里只是"两个音调同时出"的仿真近似。
- **两个音调同时出**在仿真里是把两份声力相加（泡的振动是线性时成立）；两个音调叠在一起以后振动幅度变大带来的非线性没有算。真机上要让同一片喇叭同时出两个音调，得把两路信号加起来再放大，这条路没有验证过。
- **弄松只在 6 个起点上、每种设置算了一步**，通过的个数是 6 个里的几个；整团阻力和新算法下团都走得快，同一次计算换一台机器结果可能不同（第 32 节），个数只能当机会看。弄松之后接着压，这一次没有算。
- **T1 在真实的声阱力下没有全部落在 1.1–1.3 里**（新算法 27 个里 15 个）。
- **换音调的用时是服务器正忙的时候量的**（12–67 毫秒），空闲时会更短。

**自己的判断。** 问题一：方案的方向是对的，但效果主要来自 1a，1b 照原样不能用在压实的团上；加了"粘成一块的当成不变形"以后，T2、对照、不出声的核对都通过，可以当候选算法。问题二：没有按方案说的那样消失，从 4.5–6.8 倍降到 1.2–1.35 倍。问题三：3a 可以放下了，三种算法下都弄不松；3b 是对的方向，但只对 58 µm 以下的团管用，而且"交替"在真机上做不出来，要用就得是"两个音调同时出"。压实的大团怎么弄松，这一轮没有答案。

## 35. 预训练数据生成前的调整清单：粘力设为 0、粘成的一块连转动也按整块算、样本里加进设计的动作、小批试算（2026-12-14，仿真在服务器上跑）

**这一节做什么。** 用户 12-14 给了第二份方案（`/home/lzy/projects/预训练数据生成前的调整清单（12-14 更新版）.pdf`），要求照它把里面的内容实现、解决、验证，在服务器上跑，出图或动画。清单列了大批生成样本之前要做的 14 件事，分五步；第六步（大批生成）不在这一次的范围里，没有做，也没有训练任何模型。

清单的 14 项：

- **A 物理设置。** **A1** 粘力设为 0（预训练不考虑粘力，留到真机实验再定）。**A2** 生成器换成第 34 节的新算法（粒子间流体相互影响 + 粘在一起的一块当成不变形的一块 + 接触半径）。**A3** 粘成的一块连转动也按整块算（第 34 节只把平移按整块算）。**A4** 写了分块的算法而任务里缺粘力范围时报错。
- **B 样本里的动作。** **B1** 随机的动作留着，另加设计的动作（声阱对着团），设计的动作带上扰动。**B2** 每条运行里设计步占几成各不相同，一种声阱连着保持 1–4 步。**B3** 每个设计步开始前按团此刻的位置重新对准。**B4** 连着几步随机步以后，有一半的机会加一步"捞回来"的点形声阱；起始时团离有壁那一段两端的距离从 50 µm 加到 400 µm。**B5** 每条样本记下它是哪一类动作（不喂给模型），验证时随机步、设计步的误差分开看。
- **C 由用户定的三项。** **C1** 要不要加第二个音调（弄松用）；**C2** 一步多长；**C3** 团的大小范围。
- **D 核对和验收。** **D1** 粘力设为 0 以后的三项核对（它的结果决定 C1）。**D2** 改完生成器以后的小批试算（48 条 × 20 步），合格才放大。

这一节的几个叫法。**随机步** = 16 片喇叭的旋钮全部随机抽的一步（以前的样本全是这种）。**设计步** = 旋钮是一个对着某个团的声阱（再加扰动）的一步，有三种：**线形声阱**（只开头一对喇叭，声压为零的地方是一条线）、**转过去的线形声阱**（改开垂直的那一对，线转 90°）、**点形声阱**（两对都开、错开四分之一拍，声压为零的地方是一个点）。**捞回来的一步** = 连着的随机步之后插进去的一步不带扰动的点形声阱。**对着的团** = 这一步声阱对准的那个团。**提前停下** = 有粒子走到了竖通道有壁那一段的尽头，仿真器的保护让整条运行停在那一步（停下之前的各步照样是样本）。**团找不到** = 样本里交给模型的团里，有的一步以后跟踪程序找不到了。**新算法** = 第 34 节的那一种（`cluster_drag = rpy_bonded` + `particle_drag = contact`）；**整块转动** = A3 加的开关值（`rpy_bonded_turn`）。别的叫法同第 34 节。

**结论先说。**

- **A1、A2、A4 做了，核对通过。** 生成器的粘力是 0、算法是新算法；缺粘力范围时两个分块的开关值都报错，别的照常算。开关都关着时轨迹和改动前逐位相同。
- **D1：粘力一去掉，压实的团直接就能压变形，"弄松"和第二个音调（C1）照清单的话先放下。** 不出声放一步，团不漂也不散（中心挪 0.03–1.31 µm，每个粒子挨着的邻居变 −0.24 … +0.07 个，相机里都还是一个团）。压实的团原样放进线形 → 点形 → 线形声阱，长宽比 ÷ 起点：中团 1.63 → 1.05 → 1.55，大团 1.63 → 1.25 → 1.55（带粘力时是 1.01 → 0.94 → 0.95 和 1.18 → 1.09 → 1.15，等于不动）。变形要约 1 秒才看得出，头一步（0.102 秒）中团的宽度只变 −0.8 %。生成器试算（种子 0–11，全是随机步）12 条里 4 条跑完，和整团阻力时一样多。
- **A3：做了，团能跟着声阱整体转。** 不走时间步的六项核对都复现了清单里的数（转动从按整块严格算的 0.12–0.32 倍变成 1.16–1.38 倍）。"声阱转向"测试里，线形声阱每 0.51 秒转 22.5°：只有平移按整块算时，团的长轴落后（声阱转到 22.5°、45°、67.5°、90° 时长轴在 12°、30°、51°、71°），团里的粒子整体只转了 10°、25°、41°、57°；开了整块转动以后长轴在 22°、45°、67°、90°，粒子整体转了 21°、43°、65°、88°。不出声的对照和没开时一样，250 个粒子时一个仿真小步的用时也一样（22 毫秒）。生成器已经换成这个开关值（清单写"目标里有让团带着形状转向，这一条要补"，我据此换的，等用户确认）。
- **B1–B5 做了。** 生成器现在一条运行里随机步和设计步交叉出现，每个设计步开始前停下仿真器、按相机画面里团此刻的位置重新对准；样本带着"哪一类动作"的标记；检验程序和训练程序在样本带标记时把随机步、设计步的误差分开列（只用已有的模型做推断走了一遍，没有训练）。
- **D2：小批试算没有达到清单建议的两条门槛，现在不能放大。** 48 条运行里 31 条提前停下（65 %，门槛是不超过 10 %），600 条样本里 77 条有团找不到（12.8 %，门槛是不超过 5 %）。两条卡在同一处：音调低的步里团一步走得太远。1.5 MHz 及以下的步，粒子一步走 90–280 µm（中位数），31 次停下里 28 次出在这些步；2–2.75 MHz 的步只走 35 µm，每 100 步只有 0.3 步让运行停下，有团找不到的样本是 5.1 %。设计步对着的团一步以后还看得见的占 85–100 %。48 条用了 5.57 核小时。把一步缩短（C2）用这一批的数估过，单靠它过不了门槛。
- **C1–C3**（清单写"决定权在您"）先照清单的建议取了：C1 不加第二个音调；C2 一步保持 0.102 秒；C3 大团的泡数上限从 2000 提到 4000。三项都等用户确认；C3 的代价见 D2。

### 仿真器和本工程改了什么

仿真器（`new_microbubble_aggregation`，没有提交）：

- `microbubble/hydrodynamics.py`：`interaction_force` 多一个参数 `turning`。为真时粘成的一块的转动也按不变形的一块算，改三处：带起水流的力，先算各粒子"自己的力 ÷ 自己的阻力"的速度，在块内按阻力半径加权拟合成"平移 + 转动"，再乘回阻力（块受的力矩也带起水流）；算出来的速度同样拟合成"平移 + 转动"；靠着壁的块只留绕这面壁法线的转动。不到 3 个粒子的块没有转动这一项。逻辑和清单里那段 `interaction_force_turning` 相同。
- `microbubble/integration.py`：`cluster_drag` 多一个值 `rpy_bonded_turn`（标签 `BONDED_BLOCKS_TURN_AS_RIGID_BODIES`）；写了 `rpy_bonded` 或 `rpy_bonded_turn` 而任务里的 `adhesion_range_m` 缺失或不大于 0 时报 `ValueError`（A4）。
- `docs/MODEL_AND_CALLFLOW.md` 补了这两条，和"粘在一起只按表面的间距判断、粘力是 0 时照样分块"。

本工程：

- `configs/generator.json`：`start.adhesion_per_bubble_pair_N` = 0（A1）；`simulation` 里 `cluster_drag = rpy_bonded_turn`、`particle_drag = contact`（A2、A3）；`start.stem_end_margin_m` = 400 µm（B4）；`start.large_clump_bubbles` 上限 4000（C3 的第二项）；新的一块 `designed`（B1–B4 的全部数）。
- `datagen/simulate.py`：`cfg["simulation"]` 里写了 `adhesion_force_N` 时用它，不用起点记录里的粘力（A1；重跑以前带粘力造的起点时用）。
- `datagen/designed.py`（新）：一条运行的动作表怎么抽、设计步的旋钮怎么出。`datagen/generate.py`：有设计步的运行分几次交给仿真器（`in_parts`），汇总时把每步的标记写进样本文件。`datagen/camera.py`：相机画面可以一段一段地加（结果和一次画完逐位相同）；画面里最大的几个团。`datagen/samples.py`：设计步对着的团是交给模型的第几个、一步以后它的泡还有几成在看得见的团里。
- `model/check.py`、`model/train.py`：样本带标记时，一步的各项误差（检验）、每一遍的验证误差（训练）按随机步、设计步分开再算一遍（B5）。
- `planner/flow.py` 多一个 `turn` 命令（A3 不走时间步的核对）；`planner/trap.py` 的每一段可以写"声阱转过去几对喇叭"；`planner/spectrum.py` 出声阱旋钮的 `commands` 多一个参数 `fan`（两边各再开几对喇叭，设计步的三对合成用）；`configs/trap_turn.json`（"声阱转向"测试）、`configs/size_timing_adjust.json`（250 个粒子的计时）；`configs/loosen_node.json`、`trap_rpy.json` 的 `laws` 里加了带 `_adh0`（粘力 0）和 `rpybt`（整块转动）的几种。
- `figures/adjust.py`（新）：这一节的图和动画。

### D1：粘力设为 0 以后的三项核对（图 `fig_adjust_d1`，动画 `d1_trap_medium.mp4`、`d1_trap_large.mp4`）

三项都用新算法、粘力 0，和带粘力（6 pN）时比。

**不出声放一步**（第 34 节的 6 个压实起点，直径 41–81 µm，0.102 秒）：

| | 带粘力 | 粘力 0 |
|---|---|---|
| 团的中心挪了多远（µm） | 0.04–1.31 | 0.03–1.31 |
| 每个粒子挨着的邻居变了多少 | 0.00 … +0.15 | −0.24 … +0.07 |
| 团的直径变了多少（µm） | +0.04 … +1.57 | +0.12 … +1.65 |
| 相机里 | 都是一个团 | 都是一个团 |

没有粘力时团略微变松一点（最多的一个从 6.80 个邻居到 6.55），不漂、不散。

**压实的团在声阱里**（第 26 节那套题：线形 → 点形 → 线形声阱各 10 步，5 个中团、5 个大团，两个方向，原样和摊开各一遍；每种 10 次全部算完）。每一段结束时的长宽比 ÷ 起点时的长宽比，中位数 [上下四分位]：

| 起点 | 粘力 | 第一段线形 | 点形 | 第二段线形 | 走完时每个粒子挨着几个 | 中心挪了多远（µm） |
|---|---|---|---|---|---|---|
| 中团，原样（压实） | 6 pN | 1.01 [0.98, 1.05] | 0.94 | 0.95 | 6.46 | 1.4 |
| 中团，原样（压实） | 0 | 1.63 [1.46, 1.67] | 1.05 | 1.55 | 5.63 | 1.3 |
| 大团，原样（压实） | 6 pN | 1.18 [1.11, 1.44] | 1.09 | 1.15 | 6.12 | 2.0 |
| 大团，原样（压实） | 0 | 1.63 [1.52, 1.89] | 1.25 | 1.55 | 5.67 | 3.0 |
| 中团，摊开 1.6 倍 | 6 pN | 1.86 [1.66, 2.41] | 1.20 | 1.79 | 5.77 | 1.4 |
| 中团，摊开 1.6 倍 | 0 | 2.19 [1.98, 2.63] | 1.19 | 1.70 | 5.49 | 1.4 |
| 大团，摊开 2 倍 | 6 pN | 2.37 [2.02, 2.94] | 1.80 | 2.11 | 5.79 | 3.3 |
| 大团，摊开 2 倍 | 0 | 2.71 [2.30, 3.31] | 1.42 | 1.75 | 5.47 | 3.3 |

带粘力时压实的团压不动（第 26–34 节一直是这样）；粘力为 0 时压实的团直接被压长到 1.6 倍，换成点形声阱收回去，再换回线形又压长，团留在原地（中心挪 1–3 µm），没有散。清单写的是"第 2 项如果显示压实的团能直接被压变形，'弄松'和第二个音调（C1）就先放下"，这一条成立。要知道的一点：变形不是一步的事，压实的中团头一步（0.102 秒）宽度只变 −0.8 %，约 1 秒才到 1.6 倍。

**生成器试算**（种子 0–11，每条 20 步，全是随机步；这一项算的时候生成器还没有加设计步，离两端还是 50 µm，大团上限还是 2000 个泡）：

| | 跑完的运行 | 走完的步数（240 步里） | 有团找不到的样本 |
|---|---|---|---|
| 每个粒子各受各的，粘力 6 pN（12-08 那批里的这 12 条） | 12 | 240 | 0 / 240 |
| 整团阻力，粘力 6 pN（第 32 节） | 4 | 125 | 19 / 125（15 %） |
| 新算法，粘力 0 | 4 | 109 | 16 / 109（15 %） |

提前停下的 8 条里 7 条是粒子多（218–421 个）的运行，另一条只有 36 个粒子：粒子多，就更容易有一个走到有壁那一段的尽头。

### A3：粘成的一块连转动也按整块算（图 `fig_adjust_turn`，动画 `turn_medium.mp4`、`turn_large.mp4`）

**不走时间步**（`planner/flow.py turn`；27 个压实起点里各取最大的一块，41–170 个粒子），和清单里写的数对照：

| 核对 | 这一次算出来的 | 清单里的 |
|---|---|---|
| 绕竖直轴的转动 ÷ 按不变形的一块严格算：只有平移按整块算 | 0.12–0.32（中位 0.21） | 0.12–0.32 |
| 同上：转动也按整块算 | 1.16–1.38（中位 1.27） | 1.17–1.38（中位 1.28） |
| 均匀拉力下块的平均速度，两种算法相差 | 不超过 0.2 % | 不超过 0.2 % |
| 块内成对抵消的力（每对 100 pN）给出的附加力 ÷ 力 | 不超过 4 × 10⁻¹⁵ | 0 |
| 块上方有通道顶时，绕竖直轴的转动 ÷ 没有顶时 | 1.00 | 0.96–1.00 |
| 有通道顶时，让块倾斜的力矩给出的附加力 ÷ 力 | 不超过 7 × 10⁻¹³ | 0 |
| 625 个粒子调用一次 | 34–40 毫秒变成 37–38 毫秒（差别在两次测量的起伏以内） | 39 毫秒变成 42 毫秒 |

"按不变形的一块严格算"是另写的一个对照算法：块内所有粒子只许一起平移、一起转，用同样的相互影响公式解出块的平移速度和转速。转动偏快约 27 %，原因和平移偏快相同（只算了隔着水的远场影响）。

**走时间步："声阱转向"测试**（`configs/trap_turn.json`；清单说没有验证的那一项）。5 个中团、5 个大团，原样和摊开各一遍，粘力 0。2.75 MHz 的线形声阱先不转压 10 步，再每 5 步换成往后数一对喇叭（声阱那条线转 22.5°），一共转到 90°。两种算法各 20 次，各算完 18 次（同一个起点的两次在第 22 步有粒子走到了有壁那一段的尽头，两种算法一样）。每一段结束时，中位数（最小 – 最大）：

| 声阱那条线转到 | 0° | 22.5° | 45° | 67.5° | 90° |
|---|---|---|---|---|---|
| 团的长轴方向：只有平移按整块算 | −1° | 12°（8–21） | 30°（21–42） | 51°（39–63） | 71°（58–86） |
| 团的长轴方向：转动也按整块算 | 0° | 22°（16–24） | 45°（42–46） | 67°（65–69） | 90°（87–91） |
| 粒子整体转了多少：只有平移按整块算 | 0° | 10°（2–17） | 25°（6–35） | 41°（12–55） | 57°（18–76） |
| 粒子整体转了多少：转动也按整块算 | 0° | 21°（11–23） | 43°（31–45） | 65°（53–68） | 88°（74–90） |
| 长宽比（长轴 ÷ 短轴）：只有平移按整块算 | 1.93 | 2.07 | 2.08 | 2.06 | 1.95 |
| 长宽比（长轴 ÷ 短轴）：转动也按整块算 | 2.01 | 2.21 | 2.28 | 2.45 | 2.55 |

只有平移按整块算时，团是一边被声阱重新压成形、一边慢慢转，长轴落后声阱 10–24°，长宽比不再长；转动也按整块算时，团带着形状整体转过去，每一段 0.51 秒里都跟上了，同时继续被压长。

**对照。** 不出声放一步，开了整块转动和没开时一样（中心挪 0.03–1.33 µm，邻居变 −0.24 … +0.07 个，都是一个团）。开关不写时轨迹和改动前逐位相同（见"核对"）。计时（`configs/size_timing_adjust.json`，单线程，服务器空闲时）：125 个粒子的团一个仿真小步 7.3 毫秒（不开整块转动 7.0），250 个粒子 22.0 毫秒（22.1）。

### B1–B5：生成器当时怎么抽动作（同一天晚些时候改了抽法，现在的见第 36 节"改动 3"）

数都在 `configs/generator.json` 的 `designed` 一块，程序在 `datagen/designed.py`。清单定了的照清单；清单没有定、我补上的做法在下面标了"我定的"。

- **每条运行先抽一个"设计步占几成"**：0、0.25、0.5、0.75、1 里随机一个（B2）。占 0 成的运行就是以前那种全随机的运行。
- **一步一步往下排**：每到一步，按这条运行的成数决定这里开始一段设计步还是放一步随机步。一段设计步保持同一种声阱 1–4 步（B2），种类在线形、转过去的线形、点形里抽，和上一段不同（我定的）。每次抽的概率做过换算，让设计步的总数平均下来正好是这条运行的成数（我定的；2000 个种子的统计：随机步 50.1 %，设计步 46.4 %，捞回来的 3.6 %，三种声阱各约三分之一）。
- **一条运行用同一对喇叭当"头一对"**（我定的）：线形 = 只开这一对，转过去的线形 = 开垂直的那一对，点形 = 两对都开。两边要不要各再开一对（三对合成）在 0、1 里抽。
- **对着哪个团**：这一段开始时，相机画面里最大的 4 个团里随机一个（B1）；这一段里一直跟着它（按起初在它里面的那些粒子认，我定的）。
- **每个设计步开始前重新对准**（B3）：停下仿真器，取这个团此刻的中心（它的粒子按各代表几个泡加权的平均位置），声阱对着"中心 + 偏移"出旋钮，再接着算。连着的随机步不用看位置，并成一次交给仿真器。画面里一个团都没有时，这一步改用随机的旋钮，标成随机步（我定的）。
- **扰动**（B1）：对准点偏开 0–80 µm（方向随机）；强弱 0.3–1；音调一半用 2.75 MHz、一半在 54 个音调里随机；每片喇叭的先后加噪声，标准差在 0°、5°、15°、45° 里抽；另外随机多开 0–4 片喇叭。
- **捞回来的一步**（B4）：一段随机步之后要接设计步时，有一半的机会先插一步点形声阱，对准团此刻的位置，不偏、强弱 1、2.75 MHz、不加噪声、不多开喇叭（只在"随机步后面接设计步"的地方插，是我定的；所以全随机的运行里没有）。
- **标记**（B5）：每条样本记着 `step_class`（0 随机、1 设计、2 捞回来）、`trap_kind`、`trap_fan`、`trap_pair`、`hold_step`（这一段的第几步）、`aim_offset_um`、`aim_direction_rad`、`trap_level`、`timing_noise_deg`、`extra_plates`、`designed_share`，以及 `target_slot`（对着的团是交给模型的第几个，−1 = 不在那 4 个里）、`target_seen`（一步以后它的泡还有几成在看得见的团里）。这些数只存在样本文件里，不喂给模型。

### D2：小批试算（图 `fig_adjust_batch`、`fig_adjust_batch_cause`，动画 `batch_run_000021.mp4`、`batch_run_000023.mp4`、`batch_run_000038.mp4`）

**怎么跑的。** 生成器用上面的设置（粘力 0、新算法加整块转动、随机步和设计步交叉、起始时离两端 400 µm、大团上限 4000 个泡），种子 0–47，每条 20 步，一步 0.102 秒，服务器上同时算 15 条。48 条都有结果。

**清单要统计的几项：**

| 项 | 清单建议的门槛 | 这一批 | 过没过 |
|---|---|---|---|
| 提前停下的运行 | 不超过 10 % | 48 条里 31 条（65 %） | 未通过 |
| 有团找不到的样本 | 不超过 5 % | 600 条里 77 条（12.8 %） | 未通过 |
| 各类动作各得到多少条样本 | 没有定 | 随机 302，线形 76，转过去的线形 102，点形 98，捞回来的 22 | |
| 设计步对着的团一步以后还看不看得见 | 没有定 | 它的泡还在认得出的团里的份额：线形 85 %，转过去的线形 96 %，点形 99 %，捞回来的 100 % | |
| 用时 | 没有定 | 48 条共 5.57 核小时，同时算 15 条用了 62 分钟；照这个平均数，512 条约 59 核小时 | |
| 250 个粒子的团一个仿真小步的用时 | 没有定 | 22 毫秒（单线程） | |

31 条提前停下的是同一个原因：有粒子走到了有壁那一段的尽头（仿真器的 `PRETRAIN_WALL_GUARD`）。一共得到 600 条样本，平均一条运行 12.5 条（12-08 那批是 19.2 条）。

**按这条运行里设计步占几成分开：**

| 设计步占几成 | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| 运行 | 11 | 9 | 10 | 11 | 7 |
| 跑完 20 步的 | 0 | 3 | 3 | 7 | 4 |
| 一共走完的步 | 115 | 101 | 109 | 171 | 104 |

全是随机步的 11 条一条也没有跑完。整条运行停在哪一类动作的那一步里：随机 24 次，点形 3 次，线形 2 次，转过去的线形 1 次，捞回来的 1 次。按试过的步算，随机步 326 步里有 24 步让运行停下（7.4 %），设计步 305 步里 7 步（2.3 %）。

**各类动作的样本：**

| | 随机 | 线形 | 转过去的线形 | 点形 | 捞回来的 |
|---|---|---|---|---|---|
| 样本 | 302 | 76 | 102 | 98 | 22 |
| 有团找不到的 | 47（16 %） | 12（16 %） | 9（9 %） | 9（9 %） | 0 |
| 团一步走多远（µm）：中位数 / 九成的团不超过 | 44 / 126 | 25 / 99 | 29 / 93 | 41 / 85 | 39 / 89 |

"团一步走多远"只在没有分裂、合并的样本上量。12-08 那批是 2.2 / 14.6 µm，这一批大约是它的 20 倍。

**两条门槛为什么都没过：音调低的步，团一步走得太远**（图 `fig_adjust_batch_cause`）。把每一步按这一步的音调分成五档：

| 这一步的音调（MHz） | 0.5 及以下 | 0.5–1 | 1–1.5 | 1.5–2 | 2–2.75 |
|---|---|---|---|---|---|
| 试过的步 | 63 | 86 | 87 | 97 | 298 |
| 整条运行停在这一步的 | 9（14 %） | 10（12 %） | 9（10 %） | 2（2.1 %） | 1（0.3 %） |
| 样本 | 54 | 76 | 78 | 95 | 297 |
| 有团找不到的样本 | 16（30 %） | 22（29 %） | 11（14 %） | 13（14 %） | 15（5.1 %） |
| 粒子一步走多远（µm）：中位数 [上下四分位] | 279 [120, 667] | 143 [71, 248] | 93 [58, 148] | 71 [39, 96] | 35 [16, 59] |

（"粒子一步走多远"是每一步里全部粒子位移的中位数；每一档含上边的那个音调。）

- **提前停下。** 31 次停下里 28 次出在 1.5 MHz 及以下的步，这些步只占试过的步的 37 %（631 步里 236 步）。设计步里，音调被扰动换成别的音调的 130 步停了 6 次，留在 2.75 MHz 的 175 步只停了 1 次。一步让运行停下的机会平均约 5 %，连着 20 步都不停的机会是 0.95²⁰ ≈ 36 %，和实际跑完的 35 % 对得上；要让提前停下的运行不超过 10 %，一步停下的机会得降到约 0.5 %，现在只有 2–2.75 MHz 那一档做得到。
- **团找不到。** 找不到的团一共 99 个（分在 77 条样本里）。39 个是一步以后走出了画面。59 个一步以后还在画面里，没有散（团里粒子摊开的大小，中位数一步前后都是 4.4 µm），画面上它的暗斑也在；但它在相邻两张画面之间走了 57–175 µm（上下四分位，59 个全都超过 26 µm），而跟踪程序把两张画面里的暗斑认成同一个团，要么两个暗斑有重叠，要么相距不超过 15 个像素（26 µm）再加上按它已有速度留的余量，连不上就当成新出现的；连续 5 张画面连得上才给编号。走得这么快的团一直连不上，所以没有编号。剩下 1 个是这个团的轮廓里没有对上粒子。
- **粒子多少影响小。** 粒子不到 64 个的运行每 100 步停 3.9 步，400 个以上的 6.8 步。
- **两个例子。** 运行 38（793 个粒子，全是设计步）第 1 步的音调被扰动换成了 0.15 MHz，这一步里粒子位移的中位数是 1.46 mm，94 % 的粒子出了画面，之后 19 步画面里只剩 2–4 个小团（`batch_run_000038.mp4`）；这条运行算了 3335 秒，其中第 1 步 1837 秒。运行 23（237 个粒子，全是设计步）20 步里团一直在画面里（`batch_run_000023.mp4`）。

**把一步缩短（C2）管不管用。** 清单写的是"团仍然大量丢失就再改一步多长"，所以用这一批存下来的粒子位置估了一下，没有重跑仿真：

- 团找不到：同样这些运行，按更短的时间窗重新取样本。窗口 0.102 秒（现在的一步）是 12.8 %，0.041 秒是 12.7 %，0.020 秒是 9.3 %。几乎不降，因为找不到主要是团走得比跟踪程序跟得上的快，和一步多长关系不大。
- 提前停下：一步缩到 0.041 秒、还是走 20 步，一条运行只走 0.82 秒，这一批里 0.82 秒以后才停的运行就算跑完，提前停下的从 31 条降到 17 条（35 %）；缩到 0.020 秒是 8 条（17 %）。这是按旋钮不变估的，真缩短以后旋钮换得更勤，实际的数会有出入。

**用时。** 一条运行的用时主要看它有多少个粒子：150 个以下每步旋钮 1–6 核秒，150–400 个 6–69 核秒，400–800 个 28–167 核秒，最多的一条（1178 个粒子）608 核秒。超过 400 个粒子的 13 条运行占了全部用时的 81 %。这一批起点里最大的团有 3615 个泡，48 条里 12 条有超过 2000 个泡的团（C3 的上限提到 4000 以后才会有）。大的运行里最花时间的是接触步（约 790 个粒子时每个仿真小步约 0.7 秒）。有设计步的运行要分几次交给仿真器，平均一条 7.9 次，每次多花的启动时间中位数 0.13 秒，占仿真时间的 0.3 %。

### 各项核对的结果（已通过 / 未通过 / 未运行）

| 清单的项 | 核对了什么 | 结果 |
|---|---|---|
| A1 粘力 0 | 生成器的设置；不出声放一步、压实的团在声阱里（D1 的头两项） | 已通过 |
| A2 生成器用新算法 | 生成器试算 12 条、小批试算 48 条都用它算出了结果 | 已通过（门槛见 D2） |
| A3 开关不写时和改动前逐位相同 | 本机：`interaction_force` 120 个例子逐个数相同；服务器：整团阻力、每个粒子各受各的、新算法各一条运行，每张画面的粒子位置一位不差 | 已通过 |
| A3 不走时间步的六项 | 和清单里的数对照（上面的表） | 已通过 |
| A3 走时间步："声阱转向"测试 | 团的长轴、粒子的整体转角跟不跟得上声阱 | 已通过；两种算法各有 2 次因为粒子走到尽头没有算完 |
| A3 不出声的对照、计时 | 上面"对照"一段 | 已通过 |
| A4 缺粘力范围时报错 | 服务器上 8 种情形：给了范围，四个开关值都算 5 个小步；范围为 0，两个分块的值报错，另两个照常算 | 已通过 |
| B1–B4 生成器的动作 | 2000 个种子的动作表统计；相机画面分段画和一次画完逐位相同；两条运行的试跑；小批试算 48 条 | 已通过（程序照设计工作；数据合不合格见 D2） |
| B5 标记 | 600 条样本都带着标记，各类的条数和动作表对得上 | 已通过 |
| B5 验证时分开报误差 | 检验程序、训练程序里新加的那几行，用 12-08 的第一版模型只做推断走了一遍（见"读这些数要知道的几件事"） | 已通过（只验了程序走得通）；训练本身未运行 |
| C1、C2、C3 | 由用户定 | 先照清单的建议取，等用户确认 |
| D1 三项核对 | 上面 D1 一小节 | 已通过 |
| D2 提前停下的运行不超过 10 % | 65 % | 未通过 |
| D2 有团找不到的样本不超过 5 % | 12.8 % | 未通过 |
| D2 其余几项统计 | 上面 D2 一小节 | 已统计 |
| 第六步：大批生成 | 不在这一次的范围，D2 也没有合格 | 未运行 |
| 训练模型 | 没有授权 | 未运行 |

另外没有单独核对的：`planner/trap.py` 加了"声阱转过去几对喇叭"、`planner/flow.py` 加了 `turn` 命令以后，没有拿第 34 节的旧设置原样重跑一遍对数。

### 图和动画（`figures/20261214_adjust/`）

| 文件 | 画的是什么 |
|---|---|
| `fig_adjust_d1.png`、`.pdf` | a = 不出声放一步：每个粒子挨着的邻居变了多少，6 个压实的起点，带粘力、不带粘力各一个点。b = 压实的团原样放进线形 → 点形 → 线形声阱：长宽比 ÷ 起点随时间，带粘力、不带粘力，中团、大团各一条线（各次的中位数，色带 = 上下四分位）。c = 生成器试算（种子 0–11）：每条运行走完了 20 步里的几步，三种算法。 |
| `d1_trap_medium.mp4`、`d1_trap_large.mp4`（各另有 `.png`、`.pdf` = 最后一刻） | 同一个压实的起点（中团 66 个粒子、大团 115 个粒子），左 = 带粘力，右 = 不带粘力；下面是长宽比 ÷ 起点、每个粒子挨着几个邻居随时间。 |
| `fig_adjust_turn.png`、`.pdf` | a = 不走时间步：绕竖直轴的转动 ÷ 按不变形的一块严格算，27 个起点，两种算法。b = "声阱转向"测试：团的长轴方向随时间，黑线 = 声阱那条线的方向。c = 声阱开始转以后团里的粒子整体转了多少。 |
| `turn_medium.mp4`、`turn_large.mp4`（各另有 `.png`、`.pdf`） | 同一个起点，左 = 只有平移按整块算，右 = 转动也按整块算；下面是上面 b、c 两条曲线。 |
| `fig_adjust_batch.png`、`.pdf` | 小批试算。a = 每条运行走完了几步，按设计步占几成分开（蓝 = 跑完，橙 = 提前停下）。b = 各类动作各得到多少条样本。c = 各类动作的样本里有团找不到的占几成（灰）、设计步对着的团一步以后它的泡还在认得出的团里的占几成（蓝）。d = 每步旋钮用多少核秒，对这条运行的粒子数。 |
| `fig_adjust_batch_cause.png`、`.pdf` | 每一步按音调分五档。a = 整条运行停在这一步的占试过的步的几成（橙）、有团找不到的占样本的几成（灰）。b = 粒子一步走多远（点 = 中位数，竖线 = 上下四分位，对数纵轴）。 |
| `batch_run_000021.mp4`、`batch_run_000023.mp4`、`batch_run_000038.mp4`（各另有 `.png`、`.pdf`） | 三条跑完的运行：21 = 设计步占一半（561 个粒子）；23 = 全是设计步、团一直留在画面里（237 个粒子）；38 = 全是设计步、第 1 步是 0.15 MHz、团被甩出画面（793 个粒子）。上 = 粒子在这一步声压幅值的底色上怎么动，十字 = 这一步声阱对着的地方，蓝色 = 对着的团；下 = 每一步是哪一类动作。 |
| `ADJUST_D1.json`、`ADJUST_TURN.json`、`ADJUST_BATCH.json` | 各图用到的数；`ADJUST_BATCH.json` 里有 D2 的全部统计，含按音调分档的表和找不到的团的三种去向。 |

### 用时，在哪里跑的

- 全部仿真在服务器上跑（12-14 10:40–12:10，服务器的钟）。D1：不出声 6 次 15 秒，声阱那套题 40 次 556 秒（同时算 9 份），生成器试算 12 条。A3：不走时间步的核对两遍（第一遍我把比值的正负号写反了，出来的数是负的，改了以后重算，作废的那一遍留在服务器的 `turn_static_wrong_sign/`），"声阱转向"两种算法各 20 次，不出声对照 6 次。A4：8 次各 5 个小步。计时：4 次各 200 个小步。D2：48 条，同时算 15 条，62 分钟，5.57 核小时。
- 画图、做动画、用已有模型做推断在笔记本上（服务器没有 Arial 字体，也没有装 PyTorch）。
- 本机的数据：`data/20261214_adjust_silent/`、`20261214_adjust_trap/`、`20261214_adjust_trial/`（D1），`20261214_adjust_turn/`、`20261214_adjust_turn_static/`（A3），`20261214_adjust_timing/`（计时），`20261214_adjust_batch/`（D2：两个数据集文件和每条运行的记录、粒子位置、跟踪结果；仿真器每一段的原始输出只在服务器上）。启动脚本在 `data/20261214_run_scripts/`（`d1.sh`、`a3.sh`、`a3_static2.sh`、`d2.sh`），同一个文件夹里还有这一节另用的四个核对脚本（`adjust_a4_error.py` = A4 的八种情形，`adjust_b5_validation.py` = 训练程序里分开算验证误差的那几行只做推断，`adjust_shorter_step.py` = 按更短的时间窗重新取样本，`adjust_lost_seen.py` = 留在画面里却找不到的团在画面上有没有暗斑、相邻两张画面之间走了多远），日志在 `data/20261214_run_logs/`（`d1.log`、`d1_trial.log`、`a3*.log`、`a4_error.log`、`d2.log`）。B5 那次推断的结果在 `models/20261214_adjust_check/first_model_on_adjust_batch/`（里面的 `model.pt` 是 12-08 第一版模型的拷贝）。
- **服务器上留下的**：`/workspace/new_microbubble_world_model/data/20261214_adjust_*`（七个文件夹，共约 0.8 GB，其中 `adjust_trap` 352 MB、`adjust_turn` 346 MB、`adjust_batch` 96 MB）；`/workspace/scratch/adjust_20261214/`（启动脚本、日志、A4 的脚本和它的输出 `a4_error/`、两条试跑 `smoke_a/`、作废的 `turn_static_wrong_sign/`，以及四次上传前的文件备份 `backup_before/`、`backup_mid/`、`backup_mid2/`、`backup_final/`）。服务器上换成笔记本这一版的文件：仿真器的 `hydrodynamics.py`、`integration.py`，本工程 `datagen/` 的 `simulate.py`、`designed.py`、`generate.py`、`camera.py`、`samples.py`，`model/check.py`、`train.py`，`planner/flow.py`、`trap.py`、`spectrum.py`，`figures/adjust.py`，这一节的几个设置文件和这份说明文档；传完核对过，和笔记本上的逐字节相同。整个盘用了 300 GB 里的 28 GB。现在服务器上没有在算的东西。
- 仿真器工程的改动没有提交到它自己的仓库。算完以后用户要求把运行相关的代码、关键数据、日志同步到 GitHub 上的 `OZAKI39/trial_shape_change`，照做了（`tools/sync_to_github.py`；这一轮的小批试算连每条运行各自的文件一起带，约 22 MB，别的批次照旧只带汇总）。

### 读这些数要知道的几件事

- **两条门槛是清单"建议"的数**，合不合格最后由用户定；这里只照它报了过没过。
- **小批只有 48 条。** 按设计步占几成分开以后每档 7–11 条，按音调分档以后最少的一档 63 步，个数只能当机会看。按音调分档是算完以后才分的，不是事先设计的对比。
- **低音调的步在随机步里多、在设计步里少**：随机步的音调在 54 个里平均抽，这一批抽到的里 1 MHz 以下的占 30 %；设计步一半留在 2.75 MHz，1 MHz 以下的占 14 %。"随机步更容易让运行停下"里有一部分就是这个差别。
- **"团找不到"的意思**：样本里交给模型的团，一步以后它的泡一个也不在任何一个编了号的团里。走出画面、被跟踪程序跟丢都算。相机画面每 0.0204 秒一张。
- **团走得这么快对不对，没有和真机比过。** 新算法下团比 12-08 那批快约 20 倍，这是换阻力算法带来的（第 32、34 节）。另外，粒子间流体相互影响是按没有壁的水算的（只去掉了往壁里走的那一份），通道只有 150 µm 高，上下壁对远处水流的阻挡没有算；它在这里占多少没有查，只看到粒子在 400 个以下的运行里，粒子一步走多远和粒子数关系不大（42–45 µm，1 MHz 以上的步），400 个以上的是 73 µm。
- **缩短一步的两个数是估算**，旋钮没有重新抽。
- **B5 只验了程序。** 用的是 12-08 的第一版模型，它是在旧算法的数据上训练的，在这一批上不比"猜它不动"好（配对以后差多少 3.65 对 3.65）；分开报的数是：测试运行里随机步 24 条（3 条运行）5.44 对 5.32，设计步 52 条（4 条运行）2.79 对 2.84；训练程序里验证集 99 条分成随机 37 条、设计 62 条，误差 12.2 和 6.5。这些数只说明两类分得开、报得出来。
- **整块转动偏快约 27 %**，平移也偏快（第 34 节的 T1），原因相同。
- **生成器换成 `rpy_bonded_turn`** 是我照清单"这一条要补"的话换的；C1、C2、C3 是照清单的建议先取的。四件事都等用户确认，改回去各是 `configs/generator.json` 里的一个数。
- **C3 的代价**：上限提到 4000 个泡以后，四分之一的运行里有超过 2000 个泡的团，粒子最多的运行到了 1178 个；用时的 81 % 花在超过 400 个粒子的 13 条运行上。
- **设计步里"我定的"那几条**（一条运行用同一对喇叭当头一对、对着的团按粒子认、种类和上一段不同、捞回来的一步只插在随机步后面接设计步的地方）没有和别的做法比过。

**自己的判断。** A1–A4、B1–B5、D1 都做完了，可以用。D1 的结果让"弄松"和第二个音调可以先放下：粘力一去掉，压实的团约 1 秒就被压长到 1.6 倍，还能收回去再压长；整块转动加上以后，团能带着形状跟着声阱转。D2 不合格，现在不能放大。原因是清楚的：两条门槛都卡在音调低的步上，1.5 MHz 及以下的步里粒子一步走 90–280 µm（中位数），团要么冲到有壁那一段的尽头把整条运行停掉，要么快得跟踪程序跟不上。我的建议只有一条：先把"有一个粒子走到尽头，整条运行就停"改成"这个粒子离场，运行接着算"，然后把这 48 条重跑一遍再看两条门槛。理由是有壁那一段的两头本来就是开口（一头是端口，一头通往支路），粒子到了那里是离开了这一段，不是出了错；改了以后运行都能走满 20 步，全是随机步的运行也不会一条都跑不完。这一条改的是运行在什么情况下停，按规矩要用户点头，我没有动。它解决不了"团找不到"：那一条来自团走得比跟踪程序跟得上的快，缩短一步也基本不降（上面的估算）；它过不过得去取决于低音调的步留多少，这件事以前定了不限制动作，我这里不提改法，只把数报上来。

## 36. 小批试算之后的改动清单（第二轮）：粒子到尽头时离场、通道壁的修正、设计步的新抽法、新的验收表（2026-12-14，仿真在服务器上跑）

**这一节做什么。** 用户 12-14 给了第三份方案（`/home/lzy/projects/小批试算之后的改动清单（12-14 第二轮）.pdf`），要求照它把里面的内容实现、解决、验证，在服务器上跑，出图或动画。清单说的是第 35 节的小批试算之后，生成器还要改四处才能再试一批。大批生成不在这一次的范围里，没有做，也没有训练任何模型。

清单的四项：

- **改动 1（已定）** 有粒子走到竖通道有壁那一段的尽头时，只让这个粒子离场，整条运行接着算（以前是整条运行停在那一步）。画面里连着 3 步一个团都没有时，这条运行提前结束（清单的"第 6 条"）。
- **改动 2（建议；用户这一次确认了"做，照清单的建议"）** 通道壁的修正：粘在一起的每一块，整体速度按它的大小除以一个系数；修正的强弱每条运行随机取，记进样本，并作为模型的一个输入。
- **改动 3** 设计步的五处改法。**3a** 一种声阱连着保持的步数放宽（一半的段 6–12 步）。**3b** 同一个团连着压几段。**3c** 扰动分级，四分之一的段不加扰动。**3d** 强弱往高处取。**3e** 设计步的音调六成在 2 MHz 及以上的 16 个里取，四成在全部 54 个里取（已定）。
- **改动 4** 小批试算换验收标准：不再用"提前停下不超过 10 %、团找不到不超过 5 %"两条门槛，改看运行走没走完、团为什么找不到、样本里有没有形状变化；用种子 0–47 重跑 48 条来统计。

这一节的几个叫法。**离场** = 粒子走到有壁那一段的尽头，从这条运行里拿掉。**壁的修正** = 改动 2 加的那一项；**壁的强弱**（s）= 这一项用几成，0 是不修正，1 是照圆管公式的数；**倍数**（K）= 圆管公式说一个球在管正中走比没有管壁时慢多少倍。**一段** = 同一种声阱连着保持的那几步；**长段** = 抽到 6–12 步的段；**干净的段** = 不加扰动的段；**沿用** = 这一段接着压上一段的那个团。**压长的团** = 30 µm 以上、长宽比超过 1.5 的团。**还在画面里却跟丢** = 团的泡一步以后多半还在画面里，可是跟踪程序没有给它编号。别的叫法同第 35 节。

**结论先说。**

- **改动 1 做了。** 开关不写时轨迹和改动前逐位相同。打开以后用同样的种子重跑的 48 条里，47 条走完 20 步（上一批 17 条）；上一批提前停下的 31 条里 30 条这一次走完，种子 0–11 全部走完。样本从 600 条变成 944 条（平均每条运行 12.5 → 19.7 条）。没走完的 1 条（种子 36）是被仿真器另一条早就有的保护停下的（有粒子互相压进了对方），不是"粒子到尽头"。清单的第 6 条在这 48 条里没有触发，在补充的四组里触发过 1 次。
- **改动 2 做了，核对通过。** 壁的强弱为 0 时和改动前逐位相同；均匀拉力下块的速度正好除以公式的系数，块内的相对运动不变。走时间步的"声阱挪一下，团多久跟上"：整个团是一块的三个中团，量到的用时是公式的 1.006–1.028 倍；三个大团在路上分块、并块，是 0.74–1.67 倍。小批里"还在画面里却跟丢"的样本随壁的强弱变少：强弱 0–0.5、0.5–1、1–1.5 三档是 10.0 %、7.6 %、5.4 %（每档 14–18 条运行，只能当线索）。模型的输入加了这个数，只改了程序，没有训练。
- **改动 3 做了。** 2000 个种子的统计：设计步实际占的成数和抽到的成数对得上（0.257 / 0.493 / 0.751），长段占 48.9 %，干净的段占 24.9 %，2 MHz 以下的设计步占 28.4 %。
- **改动 4 的验收表：七项里有两项没有达到清单的期望，另有一项差 1 条运行。** 压长的团：全是设计步的运行里占 18 %（上一批 9 %），全是随机步的占 22 %，没有"明显高于"。干净的长段：这 48 条里只有 3 段，10 步以后的长宽比是开始时的 1.05、1.06、3.95 倍，不是期望的 1.6。运行走没走完：期望全部，实际 48 条里 47 条。别的四项：找不到的团 160 个，分三类报了；跟丢随壁的强弱变少，走向和期望一致；2 MHz 以下的设计步占 28 %（期望约三成）；用时 11.6 核小时。
- **两项没达到出在同一处，我另算了四组把它找了出来：设计步的音调现在每一步各抽各的，一段里插进一步低音调，前面压出来的形状就被毁掉。** 每步都用 2.75 MHz 时，干净的长段 26 段全部把团压长到 1.5 倍以上，从圆的团压起的头一段是 1.83、1.68 倍（壁的强弱 0、1），和粘力核对的 1.63 对得上；音调每步各抽各的时，13 段里只有 5–6 段超过 1.5 倍。小批自己的数也是这样：线形段里 2 MHz 及以上的 136 步，对着的团每步长宽比变成 1.05 倍（中位数）；1 MHz 以下的 28 步是 0.79 倍。照现在的抽法，一个 10 步的段里每一步都在 2 MHz 及以上的机会只有约 4 %。
- **用时是上一批的两倍**（11.60 对 5.57 核小时）。68 % 花在 1 MHz 以下的步上（这些步只占 23 %），85 % 花在粒子超过 400 个的 13 条运行上；最慢的一步（种子 41，1178 个粒子，0.2 MHz）一步算了 68 分钟。照这个平均数，512 条约 124 核小时。

### 仿真器和本工程改了什么

仿真器（`new_microbubble_aggregation`，没有提交）：

- `microbubble/geometry.py`：`YChannelCavity.walled_end_gaps` 给出每个粒子到有壁那一段两端的间隙（以前的 `walled_clearance` 只给全部粒子里最小的那一个）。
- `microbubble/integration.py`：任务里多两个开关。`"open_ends": true`（改动 1）：保护触发时不报错，触发的那个小步不算数，这一次计算正常结束，状态是 `PARTICLES_AT_END`，结果里的 `particles_at_end` 是到了尽头的那几个粒子；只能和 `"walls": "trunk"` 一起写。`"wall_strength"`（改动 2）：通道壁修正的强弱，连同竖通道的高一起交给 `interaction_force`；只能和 `rpy_bonded`、`rpy_bonded_turn` 一起写。两个都不写时轨迹和改动前逐位相同。
- `microbubble/hydrodynamics.py`：`tube_factor`（圆管公式的倍数）、`block_radii`（一块的半径，从 `body_drag_force` 里原样挪出来共用）；`interaction_force` 多两个参数 `wall_strength`、`channel_height_m`，粘成块的那一支里把每一块的整体运动除以 1 + 强弱 ×（倍数 − 1），倍数封顶 10。
- `docs/MODEL_AND_CALLFLOW.md` 补了这两个开关。

本工程：

- `configs/generator.json`：`simulation.open_ends = true`；新的一块 `wall`（强弱的范围 0–1.5）；新的一块 `run_end`（画面里连着 3 步没有团就结束）；`designed` 一块照改动 3 重写（见下面"改动 3"）。
- `datagen/generate.py`：`in_parts` 改成每一步旋钮交给仿真器一次；收到 `PARTICLES_AT_END` 时把那几个粒子拿掉接着算；全部粒子都离场、或画面里连着 3 步没有团时结束这条运行；每条运行抽一个壁的强弱；一段设计步开头"沿用上一段的团"；样本里加三个标记；汇总时记下每条运行怎么结束的。`datagen/simulate.py`：把还在场的粒子（和它们各自的那组泡）取出来重新编号，交给仿真器；两个新开关传给仿真器。`datagen/camera.py`、`datagen/samples.py`：位置是空值的粒子不在画面里、不属于任何团；每个团的泡有几成从尽头离场、几成在画面外面。`datagen/designed.py`：动作表照改动 3 重写。
- `model/data.py`、`model/net.py`、`configs/model.json`、`model_main_clump.json`、`model_mix_in.json`：样本里的 `wall_strength` 读成每条样本一个数；配置里 `features.wall_strength` 为真时，它接在旋钮那一串数后面一起进网络（三个配置都已写成真）。没有训练。
- `planner/flow.py` 多一个 `wall` 命令（改动 2 不走时间步的三项核对）；`configs/flow_test.json` 多一块 `wall`；`configs/drag_wall.json`（"声阱挪一下"在四个强弱下重算）。
- `figures/adjust.py`：多四个命令。`wall`、`accept` 出这一节的图、动画和验收表；`movie` 给任意一条运行做动画（离了场的粒子不画，右上角写已经有几个离场）；`hold` 做几条运行并排的近景动画（画面跟着声阱对着的团）。

### 改动 1：粒子走到尽头时离场，运行接着算

**怎么做的。**

- 仿真器：任务里写了 `"open_ends": true` 时，有粒子的表面离有壁那一段的任一端不到保护距离（3.56 µm），不再报错停下；触发的那个小步不算数，这一次计算正常结束，交回"是哪几个粒子到了尽头"。
- 生成器：每一步旋钮交给仿真器一次。收到"有粒子到了尽头"，就把那几个粒子从这条运行里拿掉（之后它们的位置存成空值），从停下的那个小步接着算这一步剩下的：先只算到下一张画面的时刻（20.4 毫秒一张），再把剩下的算完。
- 相机画面、跟踪、取样本的程序都跳过位置是空值的粒子。每条样本多三个数（只存不喂）：`left_fraction`（交给模型的每个团，它的泡这一步里有几成从尽头离场）、`outside_fraction`（有几成还在场、但到了画面外面）、`left_bubbles`（这一步一共多少个泡离场）。
- 清单的第 6 条：一步结束时画面里一个团都没有，连着 3 步都这样，这条运行就此结束；全部粒子都离了场时也结束。`RUN.json` 的 `simulation.ended` 记着这条运行是怎么结束的（`all_steps` 走完、`no_cluster_in_view`、`all_particles_left`、`stopped` 被仿真器停下）。

**和清单写法不同的一处。** 清单写的是"回到最近存下的一张画面重新算"。我做成了"从保护触发前最后算完的那个小步接着算"：仿真器交回的正好是那个小步的状态，这样已经算好的小步不用重算，粒子被拿掉之前的那一段也和不拿掉时完全一样。清单在同一条里写了"具体怎么接，要按仿真器实际返回的东西定"，我据此定的。代价是有粒子离场的那一步要多交给仿真器几次（见"改动 4"里"交给仿真器的次数"）。

**清单写的两条"做完的标志"**见"各项核对的结果"。

### 改动 2：通道壁的修正（图 `fig_round2_wall`，动画 `round2_wall_follow.mp4`）

**做的是什么。** 竖通道只有 150 µm 高，团夹在上下壁之间，水要从团和壁之间挤过去，团走得比在没有壁的水里慢。仿真器原来没有算这一项。现在照清单的办法补一个粗的修正：粘在一起的每一块，把它的整体速度（平移和转动）除以 1 + s ×（K − 1）。

- **K（倍数）**：一个球在圆管正中走，比没有管壁时慢多少倍（Haberman–Sayre 公式）。只看"块的直径 ÷ 通道高"：20 µm 的块 1.38，40 µm 2.10，60 µm 3.58，80 µm 7.06。公式只到"直径 ÷ 通道高 = 0.8"为止，再大的照 0.8 算，K 另外封顶 10。
- **s（壁的强弱）**：0 = 不修正，1 = 就用圆管公式的数。真实的通道不是圆管（上下两面壁、左右很宽），团也不是球，所以 s 真实是多少不知道。生成器每条运行在 0–1.5 里随机取一个 s，记在这条运行和它的每条样本里，并作为模型的一个输入：模型见过各种 s，到真机上只要定这一个数。
- 块里面粒子之间的相对运动（也就是变形）不动，只改整块怎么走。

**不走时间步的三项核对**（`planner/flow.py wall`；27 个压实起点各取最大的一块，直径 37.0–66.8 µm，K = 1.96–4.44；笔记本和服务器各算一遍，数相同）：

| 核对 | 结果 |
|---|---|
| s = 0 写上和不写，算出来的速度 | 54 个例子里 54 个逐位相同 |
| 均匀拉力下，块的平均速度 ÷ 没有修正时的，和 1 ÷（1 + s（K − 1））差多少 | 不超过 1.1 × 10⁻¹⁵（块上方有通道顶时也一样） |
| 块内粒子之间的相对速度，加修正前后差多少 | 不超过 1.1 × 10⁻¹⁴（除以块内相对速度的大小） |

**走时间步："声阱挪一下，团多久跟上"**（`configs/drag_wall.json`；第 34 节的 6 个压实起点 × 声阱挪开 20、40、80 µm × s = 0、0.5、1、1.5，一共 72 次，都算完了）。量的是团走完声阱挪开距离的 63 % 用的时间，除以 s = 0 时的时间；照修正的公式它应该等于 1 + s（K − 1）。每格是三个挪开距离的最小 – 最大，括号里是按起点时最大的一块估的数：

| 起点 | 团的直径（µm） | 最大的一块（µm） | K | s = 0 时用时（毫秒） | s = 0.5 | s = 1 | s = 1.5 |
|---|---|---|---|---|---|---|---|
| 中团 18 | 41 | 37.0 | 1.96 | 8.5–8.8 | 1.49（1.48） | 1.97–1.99（1.96） | 2.45–2.49（2.43） |
| 中团 4 | 43 | 41.8 | 2.19 | 9.6–10.8 | 1.61（1.59） | 2.22（2.19） | 2.83–2.84（2.78） |
| 中团 13 | 50 | 49.3 | 2.65 | 8.6–10.4 | 1.85–1.86（1.82） | 2.70–2.71（2.65） | 3.54–3.57（3.47） |
| 大团 22 | 58 | 55.4 | 3.13 | 18.1–26.2 | 1.87–2.03（2.07） | 2.69–3.00（3.13） | 3.50–3.97（4.20） |
| 大团 6 | 69 | 62.8 | 3.91 | 25.8–29.2 | 2.03–2.36（2.45） | 3.01–3.61（3.91） | 3.97–4.77（5.36） |
| 大团 5 | 81 | 43.9 | 2.31 | 20.5–28.4 | 1.88–2.56（1.65） | 2.76–3.74（2.31） | 3.60–4.93（2.96） |

三个中团整个团就是一块，量到的是估的数的 1.006–1.028 倍（27 次）。三个大团是 0.74–1.67 倍（27 次，中位 0.95）：大团在路上会分成几块、又并起来，每一块各按自己的直径修正，所以和"按起点时最大的一块估"的数对不齐；最明显的是大团 5（81 µm 的团起点时最大的一块只有 44 µm），走着走着并成更大的块，比估的慢。清单要核对的是"s = 1 时用时应该大致是原来的那么多倍"：s = 1 时量到 1.97–3.74 倍，估的是 1.96–3.91 倍。

**模型的输入加这一个数**（只改了程序，没有训练）。用已有的三个模型核对过：以前训练好的模型用现在的程序读进来，答的和改动前的程序逐个数相同；三个配置打开这一项以后，读旋钮的那一层从 165 个数变成 166 个，能在带这个数的新样本上算，把这个数加 1，答的会变。练习题那一支（答这一步的声音）不读这个数，是有意的：声音和壁的修正无关。

**清单里"可选的便宜核对"（把 12-01 给真机排的几组指令放进仿真器重放）没有做。** 我的判断：做了也定不出 s。12-01 的记录里结论是真机上的团没有照仿真的条纹走，而且真机是两片喇叭的 T 形芯片，生成器算的是 16 片喇叭的头盔阵列，重放出来的差别分不出哪一份来自壁。

### 改动 3：生成器现在怎么抽动作（图 `fig_round2_plan`）

数都在 `configs/generator.json` 的 `designed` 一块，程序在 `datagen/designed.py`。和第 35 节相比改了五处，其余不变（一条运行用同一对喇叭当头一对、对着的团按粒子认、种类和上一段不同、捞回来的一步只插在随机步后面接设计步的地方、每条运行 20 步）。

- **3a 一段保持几步。** 一半的段是短的（1–4 步），一半是长段（6–12 步）；压实的团约 1 秒（10 步）才压得变形，以前最长 4 步，看不到。一条运行只有 20 步、一段最长 12 步，"抽到设计步的概率"照以前的换算式会让设计步偏少，所以换成按 20 步精确算的换算（`designed.start_chance`）。2000 个种子的统计：这条运行抽到"设计步占 0.25 / 0.5 / 0.75"时，实际平均占 0.257 / 0.493 / 0.751（照旧的换算式会是 0.208 / 0.434 / 0.681）；全部的步里随机步 48.3 %、设计步 49.5 %、捞回来的 2.1 %；4082 段里长段占 48.9 %。
- **3b 同一个团连着压几段。** 每一段开头有 0.7 的机会沿用上一段的团（它还有粒子在画面里时），否则从画面里最大的 4 个团里重新挑；捞回来的一步后面那一段固定沿用。因为种类和上一段不同，同一个团上就会出现线形、点形、转过去的线形交替。
- **3c 扰动分级。** 每一段先抽一个"扰动有多大"u：四分之一的段 u = 0（干净的声阱），其余在 0–1 里均匀取。这一段里每一步：对准点偏开 u ×（0–80 µm 里抽的数），先后噪声的标准差 u × 45°，多开 u ×（0–4 里抽的数）四舍五入片喇叭。2000 个种子里干净的段占 24.9 %。
- **3d 强弱往高处取。** "强弱的平方"在 0.25–1 里均匀取再开方（强弱落在 0.5–1；声力按强弱的平方算）；干净的段强弱取 1。
- **3e 设计步的音调。** 每个设计步有 0.6 的机会从 2 MHz 及以上的 16 个音调里取，否则从全部 54 个里取；捞回来的一步仍是 2.75 MHz，随机步不变。2000 个种子里设计步音调在 2 MHz 以下的占 28.4 %。**音调是每一步各抽各的，干净的段里也是**（清单写的是"六成的设计步"，我照字面做的）；它对"干净的长段压不压得动"影响很大，见"补充的四组"。

每条样本多三个标记（只存不喂）：`hold_length`（这一段抽到保持几步）、`perturbation`（这一段的 u）、`target_kept`（这一段是不是沿用上一段的团）。

### 改动 4：48 条重跑的验收表（图 `fig_round2_accept`、`fig_round2_plan` b，动画 `round2_run_000026.mp4`、`round2_run_000038.mp4`）

**怎么跑的。** 生成器用 `configs/generator.json` 现在的设置（改动 1、2、3 都开着；粘力 0、整块转动、大团上限 4000 个泡不变），种子 0–47，每条 20 步，一步 0.102 秒，服务器上同时算 15 条。种子和上一批（第 35 节 D2，`data/20261214_adjust_batch`）相同，所以每条运行的粒子数、设计步占几成和上一批一样；旋钮因为抽法改了，不是同一串。48 条都有结果（`data/20261214_round2_batch`）。

**验收表**（"期望"一列是清单建议的）：

| 看什么 | 期望 | 上一批 | 这一批 | 达到没有 |
|---|---|---|---|---|
| 运行走没走完 | 全部走完 20 步或按第 6 条结束 | 48 条里 17 条走完 | 48 条里 47 条走完 20 步；按第 6 条结束的 0 条；被仿真器停下的 1 条 | 未达到，差 1 条 |
| 团为什么找不到 | 不设上限，分开报 | 99 个：走出画面 39，还在画面里却跟丢 59，其他 1 | 160 个：走出画面 51，从尽头离场 15，还在画面里却跟丢 94 | 已统计 |
| 跟丢随壁的强弱怎么变 | 壁越强越少 | 没有这一项 | 有团"还在画面里却跟丢"的样本：强弱 0–0.5，360 条里 36 条（10.0 %）；0.5–1，304 条里 23 条（7.6 %）；1–1.5，280 条里 15 条（5.4 %） | 走向和期望一致（三档各 18、16、14 条运行） |
| 压长的团有多少 | 设计步占 0.75–1 的运行明显高于全是随机步的 | 全是设计步 9 %，全是随机步 25 %，合计 19 % | 全是设计步 18 %，设计步占 0.75 的 21 %，全是随机步 22 %，合计 22 % | 未达到 |
| 干净的长段压不压得动 | 10 步以后的长宽比接近开始时的 1.6 倍（没有壁的修正时） | 没有这样的段 | 只有 3 段：1.05、1.06、3.95 倍 | 未达到；另算的四组见下一小节 |
| 各类动作的样本数 | 2 MHz 以下的设计步约占三成 | 随机 302，设计 276，捞回来的 22 | 随机 505，线形 147，转过去的线形 138，点形 132，捞回来的 22；设计步 417 步里 117 步在 2 MHz 以下（28.1 %） | 达到 |
| 用时 | 用来估大批的用时 | 5.57 核小时；81 % 在粒子超过 400 个的运行里 | 11.60 核小时；85 % 在粒子超过 400 个的 13 条运行里 | 已统计 |

**运行走没走完。** 上一批提前停下的 31 条里，30 条这一次走完了 20 步；种子 0–11 的 12 条全部走完。一共 944 条样本，平均每条运行 19.7 条（上一批 600 条、12.5 条）。33 条运行里有粒子离场，一共 953 个（全部 13655 个粒子的 7.0 %）；68 条样本里有泡离场。

没走完的 1 条是种子 36（337 个粒子，设计步占一半，壁的强弱 0.95）：第 5 步（随机步，0.3 MHz，竖通道里声压最高 19.7 千帕）里被仿真器的另一条保护 `PRETRAIN_OVERLAP` 停下，意思是一个小步算完以后有粒子互相压进了对方；前 4 步照样是样本。这条保护以前就有。我的判断：以前这样猛的步先撞上"粒子到尽头"那条保护，所以它没有露出来。我没有动它：保护的规则和小步的长短不在这份清单里。

**按这条运行里设计步占几成分开：**

| 设计步占几成 | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| 运行 | 11 | 9 | 10 | 11 | 7 |
| 走完 20 步的（上一批） | 11（0） | 9（3） | 9（3） | 11（7） | 7（4） |
| 有粒子离场的运行 | 7 | 7 | 9 | 9 | 1 |
| 离场的粒子（个） | 462 | 64 | 119 | 307 | 1 |
| 30 µm 以上的团（个） | 592 | 400 | 525 | 467 | 310 |
| 其中压长的 | 133（22.5 %） | 73（18.3 %） | 139（26.5 %） | 100（21.4 %） | 57（18.4 %） |
| 上一批压长的占几成 | 24.7 % | 17.4 % | 19.6 % | 17.7 % | 9.1 % |

全是随机步的 11 条上一批一条也没有走完，这一次全部走完。压长的团在全是设计步的运行里从 9.1 % 升到 18.4 %，但五档之间没有"设计步越多、压长的团越多"的走向。

**各类动作的样本：**

| | 随机 | 线形 | 转过去的线形 | 点形 | 捞回来的 |
|---|---|---|---|---|---|
| 样本 | 505 | 147 | 138 | 132 | 22 |
| 有团找不到的 | 62（12 %） | 19（13 %） | 11（8 %） | 24（18 %） | 1（5 %） |
| 对着的团一步以后，它的泡还在认得出的团里的份额 | | 91 % | 89 % | 93 % | 100 % |
| 音调在 2 MHz 以下的 | 366 | 45 | 32 | 40 | 0 |

有团找不到的样本合计 117 条，占 12.4 %（上一批 12.8 %）；这个数现在不是门槛，只是报出来。找不到的团按每 100 条样本算：走出画面 5.4 个（上一批 6.5），从尽头离场 1.6 个（上一批没有这一类），还在画面里却跟丢 10.0 个（上一批 9.8）。

**这一批实际抽到的设计步**（和改动 3 对照）：90 段，其中抽到 6 步以上的 42 段，实际算了 6 步以上的 29 段、10 步以上的 12 段（21 段被这条运行的第 20 步截短）；干净的段 20 段（22 %）；紧接在另一段设计步后面的 44 段里，31 段沿用了上一段的团（70 %，设的是 0.7），紧接在捞回来的一步后面的 21 段全部沿用；干净的 97 步强弱都是 1，带扰动的 320 步强弱在 0.50–1.00（中位数 0.79）。

**按这一步的音调分三档**（`data/20261214_run_scripts/r2_batch_numbers.py`）：

| 这一步的音调 | 1 MHz 以下 | 1–2 MHz | 2 MHz 及以上 |
|---|---|---|---|
| 样本 | 219 | 264 | 461 |
| 有团找不到的 | 58（26.5 %） | 42（15.9 %） | 17（3.7 %） |
| 有团还在画面里却跟丢的 | 33（15.1 %） | 29（11.0 %） | 12（2.6 %） |
| 有泡从尽头离场的 | 36（16.4 %） | 26（9.8 %） | 6（1.3 %） |
| 仿真器的用时占全部的 | 68.0 % | 17.6 % | 14.4 % |
| 一步用时的中位数（秒） | 18.3 | 7.9 | 4.1 |

随机步里，2 MHz 以下的 366 条样本有 61 条有团找不到（16.7 %），2 MHz 及以上的 139 条里只有 1 条。

**跟丢随壁的强弱变少，靠不靠得住。** 三档的 10.0 %、7.6 %、5.4 % 每档只有十几条运行。又看了两样：只看 2 MHz 以下的步，三档是 178 条里 30 条（16.9 %）、160 条里 18 条（11.2 %）、145 条里 14 条（9.7 %），走向相同；把 48 条运行按壁的强弱排一次名次、按"跟丢的样本占几成"排一次名次，两个名次是反着走的，秩相关 −0.30（−1 是完全反着走，0 是没有关系）。我的判断：走向和清单期望的一致，但 48 条定不出它有多大。和上一批比总数没有降（每 100 条样本 10.0 对 9.8 个）；两批之间不只差壁的修正这一样，运行现在走满 20 步、设计步的抽法也换了，所以这两个数不能当作"加了壁的修正没有用"的证据，也不能当作有用的证据。

**压长的团为什么没有随设计步变多。** 小批自己的数：线形、转过去的线形、对着 30 µm 以上的团的段一共 39 段，把段里每一步前后"对着的团的长宽比变成几倍"按这一步的音调分开：

| 这一步的音调 | 2 MHz 及以上 | 1–2 MHz | 1 MHz 以下 |
|---|---|---|---|
| 步 | 136 | 19 | 28 |
| 长宽比变成几倍（中位数） | 1.05 | 0.85 | 0.79 |
| 掉到 0.8 倍以下的步 | 6 | 8 | 15 |

算了 5 步以上的段有 15 段。每一步都在 2 MHz 及以上的只有 3 段：两段把团压长了（结束时的长宽比是开始时的 2.21、3.37 倍），一段对着的团开始时已经是长的（长宽比 3.27），压完还是 3.32。中间有 2 MHz 以下的步的 12 段，中位数 1.05 倍，4 段超过 1.5 倍，5 段反而变小（0.13–0.94 倍）。也就是 2 MHz 及以上的步在一点点把团压长，段里插进来的低音调的步把压出来的形状毁掉。段数很少，所以另算了下一小节的四组。

**用时。** 48 条共 11.60 核小时（上一批 5.57），同时算 15 条用了 2 小时 16 分钟；其中 47 条在 72 分钟内算完，剩下的时间在等粒子最多的那一条（种子 41）。照这个平均数，512 条约 124 核小时（上一批估的是 59）。

- 按粒子数：150 个以下的 21 条，每步旋钮 1–7 核秒；150–400 个的 14 条，6–46 核秒；400–800 个的 11 条，37–159 核秒；800 个以上的 2 条（943、1178 个粒子），216、407 核秒。粒子超过 400 个的 13 条占全部用时的 85 %。
- 按音调：1 MHz 以下的步占 23 %，用时占 68 %；粒子超过 400 个的运行里，2 MHz 以下的步占用时的 87 %。最慢的几步都是低音调的：种子 41（1178 个粒子）第 3 步 0.2 MHz 用了 4082 秒、第 19 步 0.3 MHz 用了 1424 秒；种子 6（739 个粒子）第 4 步 0.2 MHz，1406 秒；种子 38（793 个粒子）第 14 步 0.7 MHz，1274 秒；种子 28（943 个粒子）第 9 步 0.55 MHz，1138 秒。这些步的时间几乎都花在接触步上（种子 41 的第 3 步，4082 秒里 4012 秒）。
- 为什么比上一批多一倍。算的步多了（945 步，上一批 631 步）；另外，我的判断：上一批里最猛的那些低音调步一撞上"粒子到尽头"就停了，没有算完，现在要算完，而它们正是最慢的步。
- 交给仿真器的次数：944 步一共交了 1401 次，其中 373 次是因为有粒子到了尽头而结束的；68 步要交不止一次，最多的一步交了 46 次。每次多花的启动时间合起来占仿真时间的 0.5 %。

**两个例子。** 运行 26（259 个粒子，全是随机步）上一批走了 4 步就停了，这一次走完 20 步，一路上 144 个粒子从尽头离场（`round2_run_000026.mp4`）。运行 38（793 个粒子，全是设计步，壁的强弱 1.14）上一批第 1 步抽到 0.15 MHz，团被甩出画面；这一次 20 步里只有 2 步在 2 MHz 以下，头一段（干净的线形，7 步）把对着的团（45 µm）的长宽比从 1.01 压到 2.51（5 步以后），最后一段（干净的转过去的线形，5 步）把另一个团从 0.87 压到 2.95（`round2_run_000038.mp4`）。

### 补充的四组：干净的长段压不压得动（图 `fig_round2_accept` e，动画 `round2_clean_hold_000031.mp4`）

**为什么另算。** 验收表里这一项要的是"不加扰动、连着 10 步以上的线形段"。照现在的抽法，48 条小批里这样的段只有 3 段，数不出东西，所以另算了四组，专门看这一项。又因为照现在的抽法，10 步的段里每一步都在 2 MHz 及以上的机会只有约 4 %（0.72 的 10 次方），四组里把"音调怎么取"也当成一样来比。这四组是我加的，清单里没有；设置是跑之前定的。

**设置**（`data/20261214_run_scripts/r2_clean.sh` 和四个 `r2_clean_*.json`）。每组 16 条运行 × 20 步，种子取上一批里粒子 100–300 个的 16 条（7、13、15、16、19、23、24、26、27、30、31、34、37、39、43、46；这四组里每条运行 109–278 个粒子）。全是设计步、都不加扰动、每一段正好 10 步（一条运行两段，第二段的种类和第一段不同，有 0.7 的机会沿用同一个团）。两件事各取两种，其余同 `configs/generator.json`：

- 音调：**每步都是 2.75 MHz**，或者**照现在的抽法每步各抽各的**（六成在 2 MHz 及以上）；
- 壁的强弱：**0** 或 **1**。

**量什么。** 同验收表：线形或转过去的线形、对着 30 µm 以上的团的段，10 步以后的长宽比 ÷ 这一段开始时的。长宽比 = 对着的团沿声阱那条线的长 ÷ 横着的宽（按粒子位置量，和第 26 节以来的量法相同）。每组 13 段符合条件（别的段是点形声阱，或对着的团不到 30 µm）。

| 音调 | 壁的强弱 | 10 步以后 ÷ 开始时：中位数 [上下四分位]（最小 – 最大） | 13 段里超过 1.5 的 | 这条运行的头一段（5 段）：中位数（最小 – 最大） | 后面的段（8 段）：中位数（最小 – 最大） | 有团找不到的样本 | 从尽头离场的粒子（3014 个里） |
|---|---|---|---|---|---|---|---|
| 每步 2.75 MHz | 0 | 2.41 [1.91, 2.85]（1.50–5.32） | 13 | 1.83（1.50–2.69） | 2.64（1.91–5.32） | 320 条里 0 条 | 0 |
| 每步 2.75 MHz | 1 | 2.47 [1.85, 3.39]（1.54–5.88） | 13 | 1.68（1.54–2.47） | 3.20（1.85–5.88） | 320 条里 0 条 | 6 |
| 每步各抽各的 | 0 | 1.27 [0.32, 1.80]（0.03–6.23） | 5 | 1.23（0.17–2.29） | 1.38（0.03–6.23） | 306 条里 34 条 | 646 |
| 每步各抽各的 | 1 | 1.42 [1.00, 2.24]（0.46–66.3） | 6 | 1.00（0.46–1.37） | 2.02（0.87–66.3） | 320 条里 35 条 | 400 |

- **每步都是 2.75 MHz 时，干净的长段每一段都把团压长了**：26 段全部超过 1.5 倍。头一段是从生成器造出来的团（长宽比约 1）压起，1 步以后 1.20 倍，5 步以后 1.5 倍，10 步以后 1.83 / 1.68 倍，和粘力核对时的 1.63（第 35 节）是一回事。后面的段是从上一段压出来的形状压起（沿新的那条线量，开始时只有 0.62 / 0.66，也就是横躺着的），10 步以后被压成顺着新的线长（长宽比 1.9–2.0），所以比值更大。
- **壁的强弱 0 和 1 没有差别**（2.41 对 2.47）。修正只改整块怎么走，不改块里面的相对运动，这里看到的也是这样。清单的期望写的是"没有壁的修正时接近 1.6"；有修正时也一样。
- **音调每步各抽各的时，结果散得很开**：13 段里只有 5–6 段超过 1.5 倍，有的反而被压扁或打散（最小 0.03，最大 66）。把这两组的 260 步按这一步的音调分开看"这一步前后长宽比变了多少倍"：2 MHz 及以上的 179 步，中位数 1.09 倍，只有 1 步掉到 0.8 倍以下；1–2 MHz 的 41 步里 13 步掉到 0.8 倍以下；1 MHz 以下的 40 步，中位数 0.77 倍，21 步掉到 0.8 倍以下。也就是说，2 MHz 及以上的步在一点点把团压长，中间插进来的低音调的步把压出来的形状毁掉。这两组里有团找不到的样本占 11 %（每步 2.75 MHz 的两组是 0），1 MHz 以下的步里占 28–31 %。
- "每步各抽各的、壁的强弱 0"那一组里有一条运行（种子 46）走了 6 步以后按第 6 条提前结束（画面里连着 3 步没有团）。这是这一轮里第 6 条唯一触发的一次。

动画 `round2_clean_hold_000031.mp4` 是同一个种子（31）的三种设置并排：左、中 = 每步 2.75 MHz（壁的强弱 0、1），右 = 音调每步各抽各的（壁的强弱 0）。前 10 步是转过去的线形声阱，后 10 步是线形声阱，对着同一个团。左、中两格里团先被压成竖着的一条，再被压成横着的一条；右边那一格在第 4 步（0.75 MHz）被打散（它的粒子摊开的大小从 17 µm 变成 143 µm），第 8 步（0.45 MHz）它的 67 个粒子里有 23 个从尽头离场，后面的曲线断断续续。

### 各项核对的结果（已通过 / 未通过 / 未运行）

| 清单的项 | 核对了什么 | 结果 |
|---|---|---|
| 改动 1：开关不写时和改动前逐位相同 | 本机：`interaction_force`、`body_drag_force` 240 个例子逐个数相同。服务器：整团阻力、每个粒子各受各的、新算法、整块转动各一条运行，改动前后各算一遍，每张画面的粒子位置一位不差 | 已通过 |
| 改动 1：上一批提前停下的运行都能走完 20 步或按第 6 条结束 | 48 条重跑 | 种子 0–11 全部走完；31 条里 30 条走完，1 条（种子 36）被仿真器的另一条保护停下。未完全通过 |
| 改动 1：第 6 条（画面里连着 3 步没有团就结束） | 48 条里没有触发；补充的四组里触发 1 次（种子 46，走了 6 步以后结束，记成 `no_cluster_in_view`） | 已通过（只见到这 1 次） |
| 改动 1：粒子离场以后相机、跟踪、取样本、汇总 | 两条试跑（种子 11、5）；48 条的 944 条样本；`collect`、`retake` 在新的运行上走通 | 已通过 |
| 改动 2：壁的强弱为 0 时和现在逐位相同 | 54 个例子里 54 个相同（笔记本、服务器各一遍） | 已通过 |
| 改动 2：均匀拉力下块的平均速度 = 原来的 ÷ 系数 | 差不超过 1.1 × 10⁻¹⁵ | 已通过 |
| 改动 2：块内各粒子的相对速度不变 | 差不超过 1.1 × 10⁻¹⁴ | 已通过 |
| 改动 2：走时间步，"声阱挪一下，团多久跟上" | 6 个起点 × 3 个距离 × 4 个强弱 = 72 次 | 中团已通过（量到的是公式的 1.006–1.028 倍）；大团只是大致（0.74–1.67 倍，路上分块、并块） |
| 改动 2：模型的输入加这一个数 | 旧模型答的不变；三个配置打开以后读旋钮的那一层 165 → 166 个数，答的随这个数变 | 已通过（只验了程序）；训练未运行 |
| 改动 2：可选的便宜核对（重放 12-01 的真机指令） | | 未运行，理由见"改动 2" |
| 改动 3a：换算重算，2000 个种子的统计 | 设计步实际占 0.257 / 0.493 / 0.751 | 已通过 |
| 改动 3b–3e | 2000 个种子的动作表；这一批实际抽到的段（见"改动 4"） | 已通过（程序照清单工作） |
| 改动 4：重跑 48 条并统计 | 48 条都有结果 | 已运行 |
| 验收：运行走没走完（期望全部） | 48 条里 47 条 | 未达到，差 1 条 |
| 验收：找不到的团分三类 | 51 / 15 / 94 | 已统计 |
| 验收：跟丢随壁的强弱变少 | 10.0 % → 7.6 % → 5.4 % | 走向一致；每档 14–18 条运行，只能当线索 |
| 验收：压长的团，设计步多的运行明显高于全随机的 | 18 %、21 % 对 22 % | 未达到 |
| 验收：干净的长段接近 1.6 | 48 条里只有 3 段：1.05、1.06、3.95 | 未达到；补充的四组里每步 2.75 MHz 时头一段 1.83、1.68 |
| 验收：2 MHz 以下的设计步约三成 | 28.1 % | 达到 |
| 验收：用时 | 11.60 核小时，85 % | 已统计 |
| 补充的四组（我加的） | 64 条运行，63 条走完 20 步，1 条按第 6 条结束 | 已运行 |
| 大批生成 | 不在这一次的范围 | 未运行 |
| 训练模型（含清单说的"连着推 10 步"的验证） | 没有授权 | 未运行 |

另外没有单独核对的：`figures/adjust.py` 的 `movie`、`hold` 两个命令只是画图，出来的动画逐个看过，没有另写核对。

### 图和动画（`figures/20261214_round2/`）

| 文件 | 画的是什么 |
|---|---|
| `fig_round2_wall.png`、`.pdf` | 改动 2。a = 一块的整体速度被除以多少，对块的直径：线 = 公式（三个强弱），点 = 27 个压实起点里最大的一块，竖虚线 = 圆管公式只到这里。b = 线形声阱放到 40 µm 外以后，团走了这段距离的几成，对时间，四个强弱（起点 13）。c = 团走完 63 % 用的时间 ÷ 没有修正时的，对按起点时最大的一块估的数；圆 = 中团，方 = 大团，斜线 = 两者相等。 |
| `round2_wall_follow.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 同一个压实的中团（50 µm），线形声阱放在 40 µm 外，四个强弱各一格；下面是 b 的那几条线。 |
| `fig_round2_accept.png`、`.pdf` | 改动 4 的验收表，灰 = 上一批，蓝 = 这一批。a = 运行怎么结束的。b = 找不到的团每 100 条样本有几个，按原因分三类（柱顶 = 个数）。c = 按壁的强弱分三档，"有团还在画面里却跟丢"的样本占几成。d = 30 µm 以上的团里长宽比超过 1.5 的占几成，对这条运行设计步占几成。e = 干净的长段：10 步以后的长宽比 ÷ 开始时的，一段一个点（对数纵轴；实心 = 这条运行的头一段，空心 = 后面的段，横线 = 中位数，贴边的三角 = 超出纵轴范围）；从左到右是补充的四组和小批自己的 3 段。f = 各类动作各得到多少条样本。 |
| `fig_round2_plan.png`、`.pdf` | 改动 3。a = 2000 个种子的动作表里设计步实际占几成，对这条运行抽到的成数（蓝点 = 现在的换算，竖线 = 两倍标准误；方框 = 照旧的换算式会得到的）。b = 这一批每条运行每一步是哪一类动作（一行一条运行，按设计步占几成分组；白点 = 干净的段；没算的步空着）。 |
| `round2_run_000026.mp4`（另有 `.png`、`.pdf`） | 改动 1 的例子：一条全是随机步的运行（259 个粒子）。上一批它走了 4 步就停了；这一次走完 20 步，一路上 144 个粒子从尽头离场（右上角写着已经走了几个）。 |
| `round2_run_000038.mp4`（另有 `.png`、`.pdf`） | 一条全是设计步的运行（793 个粒子，壁的强弱 1.14；和第 35 节的 `batch_run_000038.mp4` 是同一个种子）。四段：干净的线形 7 步、带扰动的转过去的线形 6 步、带扰动的线形 2 步、干净的转过去的线形 5 步；20 步里只有 2 步的音调在 2 MHz 以下。头一段把对着的团（45 µm）从长宽比 1.01 压到 2.51（5 步以后），最后一段把另一个团从 0.87 压到 2.95。 |
| `round2_clean_hold_000031.mp4`（另有 `.png`、`.pdf`） | 补充的四组里同一个种子的三种设置并排的近景，画面跟着声阱对着的团（一格 150 µm 宽）：左、中 = 每步 2.75 MHz（壁的强弱 0、1），右 = 音调每步各抽各的。下面是对着的团沿声阱那条线的长 ÷ 横着的宽随时间（竖虚线 = 换成下一段声阱）。 |
| `ROUND2_WALL.json`、`ROUND2_ACCEPT.json` | 各图用到的数。`ROUND2_ACCEPT.json` 里有两批的验收表、被仿真器停下的运行、每一段设计步量到的长宽比、2000 个种子的动作表统计。 |

### 用时，在哪里跑的

- 全部仿真在服务器上跑（12-14 14:16–16:44，服务器的钟）。逐位相同的核对：四种阻力算法各一条运行，改动前、后各算一遍。不走时间步的壁的核对：27 个起点。两条试跑（种子 11、5）。"声阱挪一下"：72 次，同时算 15 份，158 秒（之前给 27 个起点量大小用了 70 秒）。48 条小批：同时算 15 条，14:28 到 16:44，共 2 小时 16 分钟，11.60 核小时；47 条在头 72 分钟里算完，种子 41（1178 个粒子）一条用了 8147 秒。补充的四组：64 条，同时算 15 条，12 分钟，2.1 核小时。
- 画图、做动画、模型输入的那项核对在笔记本上（服务器没有 Arial 字体，也没有装 PyTorch）。
- 本机的数据：`data/20261214_round2_wall_static/`（改动 2 不走时间步的核对）、`20261214_round2_drag_wall/`（"声阱挪一下"）、`20261214_round2_batch/`（48 条：两个数据集文件和每条运行的记录、粒子位置、跟踪结果）、`20261214_round2_clean_holds/`（补充的四组，四个子文件夹 `fixed_s0`、`fixed_s1`、`drawn_s0`、`drawn_s1`）。仿真器每一段的原始输出只在服务器上。启动脚本和核对脚本在 `data/20261214_run_scripts/`，都以 `r2_` 开头：`r2_main.sh`、`r2_checks1.sh`、`r2_drag.sh`、`r2_batch.sh`、`r2_clean.sh` 和四个 `r2_clean_*.json`（启动），`r2_identity3.sh`、`r2_identity3_compare.py`、`r2_identity_rpybt.json`（逐位相同的核对；另三种算法用的是同一文件夹里已有的 `identity_body.json`、`identity_each.json`、`identity_rpyb.json`），`r2_unit_identity2.py`（本机 240 个例子），`r2_model_input.py`（模型输入的核对），`r2_batch_numbers.py`（按音调分档的统计）。日志在 `data/20261214_run_logs/`，也都以 `r2_` 开头（`r2_clean_logs/` 里是补充的四组每条运行各一份）。
- **服务器上留下的**：`/workspace/new_microbubble_world_model/data/20261214_round2_*` 四个文件夹，共约 0.67 GB（`round2_batch` 278 MB、`round2_clean_holds` 296 MB、`round2_drag_wall` 93 MB）；`/workspace/scratch/round2_20261214/`（11 MB：启动脚本、日志、逐位相同核对的输出 `identity/`、两条试跑 `smoke/`、上传前的文件备份 `backup_before/`）。服务器上换成笔记本这一版的文件：仿真器的 `hydrodynamics.py`、`geometry.py`、`integration.py`，本工程 `datagen/` 的 `camera.py`、`designed.py`、`simulate.py`、`samples.py`、`generate.py`，`model/data.py`、`net.py`，`planner/flow.py`，`configs/` 的 `generator.json`、`flow_test.json`、`drag_wall.json` 和三个模型配置；算完以后核对过，和笔记本上的逐字节相同。`figures/adjust.py` 和这份说明文档在服务器上是旧的（图在笔记本上出）。整个盘用了 300 GB 里的 29 GB。现在服务器上没有在算的东西。
- 仿真器工程的改动没有提交到它自己的仓库。算完以后用户要求把运行相关的代码、关键数据、日志同步到 GitHub 上的 `OZAKI39/trial_shape_change`，照做了（`tools/sync_to_github.py`；这一轮的 48 条小批和另算的四组连每条运行各自的文件一起带，约 65 MB，别的批次照旧只带汇总）。

### 读这些数要知道的几件事

- **小批只有 48 条。** 按壁的强弱分三档以后每档 14–18 条运行，按设计步占几成分开以后每档 7–11 条；"随壁的强弱变少"这样的走向只能当线索，不能当结论。按音调分档是算完以后才分的，不是事先设计的对比。
- **两批不是只差一样。** 这一批同时换了三样（粒子离场、壁的修正、设计步的抽法），所以"这一批 ÷ 上一批"的差别分不到某一样头上；能单独看出一样的只有三处：壁的强弱在这一批里分三档、补充的四组里音调和壁的强弱各取两种、走时间步的"声阱挪一下"。
- **补充的四组是另算的，不是清单里的项。** 它们的种子是从上一批里挑的粒子 100–300 个的运行，团的大小是这些运行里本来就有的（对着的团 30–75 µm）；每组 13 段，其中头一段只有 5 段。
- **"后面的段"的比值大，不等于压得更狠。** 它开始时团是横躺着的（沿新的线量只有 0.6），比值里有一半是"从横的变回圆的"。和清单期望的 1.6 能直接比的是头一段的 1.83、1.68。
- **干净的段里音调每步各抽各的**，是我照清单 3e 的字面（"六成的设计步"）做的。10 步的段里每一步都在 2 MHz 及以上的机会只有 0.72¹⁰ ≈ 4 %。
- **"还在画面里却跟丢"怎么判的**：这个团的泡一步以后还有一半以上在场、在画面里，可是一个也不在编了号的团里。上一批没有粒子离场，用的是第 35 节的量法，两种量法在没有粒子离场时是同一个。
- **"压长的团"用的是跟踪程序量的长 ÷ 宽**（交给模型的那两个数），不分这个团是不是声阱对着的，也不分它是被声阱压长的还是被随机步拉成一条的；"干净的长段"用的是按粒子位置量的、沿声阱那条线的长 ÷ 横着的宽，只量对着的团。两个数不能互相比。
- **壁的修正是一块一块算的。** 松散的、没有粘成块的粒子各按自己的大小修正（16 个泡的一个粒子直径 7–12 µm，倍数只有 1.1–1.2），一群松散的粒子一起走时比压实的一团受到的修正小。圆管公式本身是"球在圆管正中"的，这里的通道是上下两面平壁，所以才把强弱做成一个待定的数。
- **走时间步的核对里"估的数"是按起点时最大的一块算的**，大团在路上分块、并块，所以只有整个团就是一块的中团对得上。
- **从"保护触发前最后一个小步"接着算**是和清单字面不同的一处（见"改动 1"）。
- **没有设计步的配置**（`designed` 这一块去掉）走的是一次算完整条运行的老路，那条路上没有接"粒子离场"；`configs/generator.json` 现在有这一块，所以用不到。
- **用时是各条运行自己的用时相加**（核小时），和同时算多少条无关；估大批的用时是"平均一条 × 512"，粒子最多的那几条占了大头，实际会随抽到多少条大运行上下浮动。
- **模型的输入加了壁的强弱，只验了程序**；新样本要训练，还得先给它算一份练习题的答案（这是以前就有的要求）。

**自己的判断。** 改动 1、2、3 都做完了，可以用。改动 1 让运行基本都走满 20 步，样本多了一半以上，全是随机步的运行也都走得完。改动 2 的程序是对的（四项核对），壁的强弱真实是多少要等真机。验收表没有全过，缺的正好是清单最在意的那一项：样本里"被设计的动作压变形的团"还不够多。这一次原因是清楚的，不是团压不动：每步都用 2.75 MHz 时，干净的长段 26 段全部把团压长到 1.5 倍以上，动画里同一个团先被压成竖着的一条、再被压成横着的一条；毁掉形状的是段里插进来的低音调的步。所以现在还不建议放大。

我的建议只有一条：设计步的音调改成"先给每一段抽一类，段里每一步只在这一类里抽"。六成的段是"只在 2 MHz 及以上的 16 个音调里抽"，四成的段是"在全部 54 个里抽"；每一步的音调仍然各抽各的。这样清单定的比例一个都不变（六成的设计步在高音调里取、四成在全部里取，2 MHz 以下的设计步仍是约 28 %），变的只是低音调的步不再散在每一段里，而是集中在四成的段里；六成的段从头到尾都在 2 MHz 及以上，能把团压出形状。依据是上面的数：2 MHz 及以上的步，不管音调是固定的还是每步换一个，每步都把对着的团压长一点。固定 2.75 MHz 的 260 步，中位数 1.05 倍，没有一步掉到 0.8 倍以下；每步换一个音调时，2 MHz 及以上的步在补充的两组里是 1.09 倍（179 步里 1 步掉到 0.8 倍以下），在小批里是 1.05 倍（136 步里 6 步）。这个改法本身没有跑过。它改的是清单里写着"已定"的 3e 的抽法，所以我没有动，等用户点头；改的是 `datagen/designed.py` 里的一处，改完把 48 条再跑一遍，看"压长的团"和"干净的长段"两项。

还等用户定的几件事，我只把数报上来：

- **随机步里 2 MHz 以下的音调留不留**（清单说取决于硬件）。这一批里它们的代价是：随机步 2 MHz 以下的 366 条样本有 61 条有团找不到，2 MHz 及以上的 139 条里只有 1 条；全部用时的 86 % 花在 2 MHz 以下的步上；被仿真器停下的那一条运行也出在 0.3 MHz 的随机步里。
- **上一轮先照建议取的四项**：阻力开关 `rpy_bonded_turn`、不加第二个音调、一步 0.102 秒、大团上限 4000 个泡。这一批 85 % 的用时在粒子超过 400 个的 13 条运行里。
- **种子 36 那一类停下**（粒子互相压进对方的保护）：48 条里 1 条，我没有处理。

## 37. 大批生成前的改动清单（第三轮）：一段设计步先抽一类音调、一条运行 30 步、仿真小步够不够细、随机步的总音量、修订的验收表（2026-12-14，仿真在服务器上跑）

**这一节做什么。** 用户 12-14 给了第四份方案（`/home/lzy/projects/大批生成前的改动清单（12-14 第三轮）.pdf`），要求照它把里面的内容实现、解决、验证，在服务器上跑，出图或动画。清单说的是第 36 节的 48 条小批之后，大批生成之前还要改的五处和一张修订的验收表。大批生成不在这一次的范围里，没有做，也没有训练任何模型。

清单的五项：

- **改动 1（已定）** 设计步的音调先给每一段抽一类：六成的段从头到尾只在 2 MHz 及以上的 16 个音调里取，四成的段在全部 54 个里取（第 36 节末尾的那条建议）。
- **改动 2（已定）** 一条运行从 20 步加到 30 步。
- **改动 3** 仿真小步。**3a** 挑 6 个低音调的步，把小步减半重算，看团一级的结果变不变；要不要改小步、要不要限制低音调，等结果出来由用户定。**3b** 被"粒子互相压进对方"的保护停下的一步，回到这一步开头、把小步减半重算，最多减半两次。
- **改动 4** 修订的验收表：种子 0–47 × 30 步重跑一批，12 行。清单写的是：前四行和"随机步的声压有没有抽宽"一行达到期望，就可以按同样的设置大批生成。
- **改动 5（建议值，等用户确认；这一次先照建议值做了）** 随机步另抽一个总音量，把声压的范围往低处抽宽；说明里写明强弱是按声压定的。

这一节的几个叫法。**高音调的段** = 段里每一步的音调都在 2 MHz 及以上的 16 个里取的段；**另一类的段** = 每一步在全部 54 个音调里取的段。**总音量** = 随机步另抽的一个 0.1–1 的数，这一步 16 片的强弱都乘上它。**减半重算** = 改动 3b：把仿真小步减半，把被停下的那一步从头再算一遍。**对照的那一遍** = 改动 3a 里小步不变、只把声源幅值乘 1.000001 的一遍。**高音调的干净长段** = 高音调的段里不加扰动、线形或转过去的线形、对着 30 µm 以上的团、实际算了 10 步以上的段。别的叫法同第 35、36 节。

**结论先说。**

- **改动 1、2、3b、5 都做了，清单写的"做完的标志"都对上了。** 2000 个种子的动作表：高音调的段占 59.8 %，这些段里没有一步低于 2 MHz，2 MHz 以下的设计步占 28.6 %；30 步时设计步实际占的成数和抽到的成数对得上（0.249 / 0.492 / 0.759）；随机步里总音量是 1 的占 50.0 %；配置里不写总音量时，旋钮和改动前逐位相同。种子 36 用第二轮的抽法重跑：第 5 步照样被那条保护停下，减半重算 1 次就过了，整条运行走完 20 步。
- **改动 3a：照清单的判断是"没有对上"，可是原因不在小步。** 六个猛的低音调步，小步减半以后 24 个团里只有 10 个的位移和原来相差不超过 10 %；但小步一点不变、只把声源幅值改百万分之一的对照，也只有 11 个。把声压降到约三分之一，同一步算几遍就对得上了（对照差 0.3 %，减半差 2.0 %）。我的判断：这类步本身对极小的差别都敏感，换更细的小步换不来更可靠的样本，所以不建议改小步；低音调限不限制仍由用户定。
- **改动 4：48 条全部走完 30 步，1440 条样本，没有一条被仿真器停下**（上一批 47 条走完 20 步、944 条）。清单定的那五行里四行达到，一行差 0.01：高音调线形段里对着的团每步长宽比变成 1.04 倍，期望是不低于 1.05。我的判断：这不是压不动。这一行里，一段的头三步是 1.07 倍，团压长以后的步接近 1；整段看，算了 5 步以上的 7 段全部变长，中位数 1.47 倍（上一批 15 段是 1.05 倍，5 段反而变小）。
- **高音调的段确实把团压出了形状。** 补充的两组（全是高音调的干净长段，音调每步在 2 MHz 及以上的 16 个里各抽各的）29 段里 26 段压到 1.5 倍以上；从圆的团压起的头一段，两组的中位数是 1.66、1.82 倍，和上一轮"每步都是 2.75 MHz"的 1.83、1.68 是一回事。小批自己只抽到 1 段高音调的干净长段（和抽法预计的约 2 段相符），它是 2.23 倍。
- **总音量把随机步的声压抽宽了。** 竖通道里最大声压低于 6 kPa 的随机步从 0.8 % 变成 27.5 %。弱的步里团动得少、丢得少：2 MHz 及以上的随机步里 40 µm 以上的团一步挪 28、9.7、2.9、0.58 µm（总音量从 1 到最弱一档）；2 MHz 以下的随机步里有团找不到的样本占 13.8 %、9.2 %、2.2 %、1.2 %。
- **找不到的团少了。** 每 100 条样本 9.4 个（上一批 16.9 个），其中"还在画面里却跟丢"5.1 个（上一批 10.0 个）。
- **用时 12.02 核小时**（上一批 11.60），步数多了一半，平均每步从 44 核秒降到 30 核秒。61 % 花在 1 MHz 以下的步上（这些步占 21.5 %），83 % 花在粒子超过 400 个的 13 条运行上。没有一步用到减半重算。照这个平均数，512 条 × 30 步约 128 核小时，342 条约 86 核小时。

### 仿真器和本工程改了什么

仿真器（`new_microbubble_aggregation`）这一轮没有改。

本工程：

- `configs/generator.json`：`knobs.steps_per_run` 20 → 30；新的一块 `knobs.loudness`（`full_probability` 0.5、`range` [0.1, 1]）；`designed.tone_leak_probability` = 0，`designed.trap_tone_probability` 0.6 的意思从"每个设计步"换成"每一段"；`simulation.overlap_halvings` = 2；各块的用途说明跟着改了，`helmet.use` 里写明强弱按声压定、到真机上怎么换算。
- `datagen/designed.py`：一段设计步先抽这一段是哪一类音调，段里每一步在这一类里各抽各的（改动 1）；`start_chance` 本来就按 `steps_per_run` 算，30 步不用另改（改动 2）；动作表多两个标记 `high_tone_hold`、`substep_halvings`。
- `datagen/helmet.py`：新函数 `loudness`；`draw_knobs` 在配置里有 `knobs.loudness` 时，用单独的一串随机数（`[种子, 8]`）给每一步抽一个总音量，乘到这一步 16 片的强弱上，再过 30 kPa 的上限；旋钮里多一项 `loudness`（改动 5）。`datagen/practice.py`：练习题的旋钮照同样的规则乘（只改了程序，没有运行）。
- `datagen/simulate.py`：`run` 多一个参数"这一次用的小步长"，不给就用配置里的。`datagen/generate.py`：`in_parts` 里每一步开始前记下这一刻的状态；这一步被 `PRETRAIN_OVERLAP` 停下时回到这一刻，把小步减半重算，最多减半 `overlap_halvings` 次；设计步和捞回来的一步的总音量记 1；每条样本多 `loudness`、`high_tone_hold`、`substep_halvings` 三个标记（只存不喂），运行记录里记下每一步减半了几次、哪几次计算被丢掉重算（改动 3b、5）。
- `figures/round3.py`（新）：这一节的图、动画和验收表。`figures/adjust.py`：每一段设计步的记录里多"是不是高音调的段"；运行的动画在总音量小于 1 的步上写出总音量；近景动画（`hold`）不到三条运行时几格居中，夹着随机步的运行也能画（随机步里画面不动、曲线断开，竖虚线只画在换成下一段声阱的时刻）。
- `data/20261214_run_scripts/` 里以 `r3_` 开头的脚本：`r3_substep.py`（改动 3a 的重算和量法）、`r3_draw_checks.py`（抽法的核对）、各个启动脚本和小的改动文件（见"用时，在哪里跑的"）。

### 改动 1：一段设计步先抽一类音调

**为什么改。** 第二轮的抽法是每个设计步各抽各的：六成的机会在 2 MHz 及以上的 16 个音调里取，四成在全部 54 个里取。这样一个 10 步的段里每一步都在 2 MHz 及以上的机会只有约 4 %，而段里只要插进一步低音调，前面压出来的形状就被毁掉（第 36 节"补充的四组"）。

**现在怎么抽。** 每一段开头先抽一次这一段的类别：0.6 的机会是**高音调的段**，段里每一步的音调都在 2 MHz 及以上的 16 个里各抽各的；否则是**另一类的段**，段里每一步在全部 54 个里各抽各的。`designed.tone_leak_probability`（高音调的段里某一步漏到全部 54 个里去抽的机会）先设成 0，留着以后想放一点低音调进去时用。捞回来的一步仍是 2.75 MHz，随机步的音调不变，段长、沿用、扰动、强弱都同第 36 节。每条样本多一个标记 `high_tone_hold`（只存不喂）：这一步在高音调的段里记 1，别的记 0。

**清单写的"做完的标志"**（2000 个种子 × 30 步的动作表，`r3_draw_checks.py`）：

| 看什么 | 清单的期望 | 量到的 |
|---|---|---|
| 高音调的段占多少 | 约 60 % | 5752 段里 59.8 %（按步数算 59.6 %） |
| 高音调的段里有没有 2 MHz 以下的步 | 没有 | 0 步 |
| 2 MHz 以下的设计步占多少 | 约 28 % | 28.6 %（其中另一类的段里的步有 70.9 % 在 2 MHz 以下） |

三项都对上了。

### 改动 2：一条运行 30 步

**为什么改。** 长段是 6–12 步，一条运行只有 20 步时，抽到的长段有三分之一以上被运行的最后一步截短（2000 个种子：2016 段里 728 段），能压满 10 步的高音调的段平均每条运行只有 0.16 段。

**改了什么。** `knobs.steps_per_run` 从 20 改成 30（一条运行 3.06 秒）。"抽到设计步的概率"的换算（`designed.start_chance`）本来就是按这个数精确算的，跟着重算。翻了一遍 `worldmodel/` 和 `tools/`，没有哪一处的算法写死了 20；写着 20 的只有画旧数据的图上的字和注释（`figures/adjust.py` 的 `d1` 那张图的纵轴、`figures/timing.py` 和 `figures/batch.py` 的注释），它们画的是 20 步的旧数据，没有动。"画面里连着 3 步没有团就结束"这条规矩不变。

**同一个种子的旋钮不再是第二轮那一串。** 一条运行的音调、开关、强弱、先后是各自整条一起抽的，步数从 20 变成 30 以后，随机步里只有头 20 步的音调和第二轮相同，开关、强弱、先后是新抽的一串（核对过：两批都是随机步的 473 步，音调 473 步相同，开关、先后没有一步相同）。起始的团（48 条逐位相同）、壁的强弱、设计步占几成不变。所以两批之间只能按统计比，不能一步对一步比。

**2000 个种子的统计**（`r3_draw_checks.py`；括号里是同样的抽法、一条运行 20 步时的数）：

| 这条运行抽到"设计步占几成" | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| 实际平均占几成 | 0（0） | 0.249（0.255） | 0.492（0.493） | 0.759（0.755） | 1（1） |

- 全部的步里随机步 48.4 %、设计步 49.5 %、捞回来的 2.1 %。
- 一条运行平均 2.88 段设计步（20 步时 2.03 段）。抽到的长段 2886 段里被运行的最后一步截短的 711 段（20 步时 2016 段里 728 段）。
- 压满 10 步的段平均每条运行 0.46 段（20 步时 0.27）；其中高音调的 0.27 段（0.16）；其中又不加扰动、又是线形或转过去的线形的 0.042 段（0.028）。也就是 48 条运行里，高音调、压满 10 步的段预计约 12.9 段，高音调的干净长段只有约 2 段。

### 改动 3a：低音调的步，把仿真小步减半，团一级的结果变不变（图 `fig_round3_substep`，动画 `round3_substep_seed43_step01.mp4`）

**为什么查。** 仿真小步 0.51 毫秒是 12-08 用当时的样本对照定的（第 3 节）；现在的样本里低音调的步一步能把团甩出几百微米，清单要看这种步里小步够不够细。

**怎么挑的步。** 第二轮那一批（`data/20261214_round2_batch`）里，音调低于 1 MHz、这条运行有 100–400 个粒子的步一共 84 步（20 条运行）。按"这一步里粒子位移的九成位数"从大到小排，每条运行只取一步，取前 5 步，再加上清单点名的种子 36 被停下的那一步：

| 步 | 这一步是 | 音调 | 竖通道里最大的声压 | 开始时在场的粒子 | 壁的强弱 | 最大的 4 个团各有几个粒子 |
|---|---|---|---|---|---|---|
| 种子 16 第 19 步 | 设计步 | 0.35 MHz | 23.5 kPa | 142 | 1.33 | 42、49、18、10 |
| 种子 24 第 17 步 | 随机步 | 0.20 MHz | 14.2 kPa | 210 | 0.04 | 187、13、2、2 |
| 种子 26 第 13 步 | 随机步 | 0.45 MHz | 15.8 kPa | 253 | 0.47 | 138、40、15、14 |
| 种子 34 第 8 步 | 随机步 | 0.40 MHz | 11.6 kPa | 243 | 1.27 | 62、29、24、28 |
| 种子 36 第 5 步 | 随机步 | 0.30 MHz | 19.7 kPa | 334 | 0.95 | 199、29、22、19 |
| 种子 43 第 2 步 | 随机步 | 0.50 MHz | 15.5 kPa | 278 | 0.06 | 203、18、17、11 |

**怎么算。** 每一步从第二轮存下的这一步开始时的粒子位置出发，用这条运行自己的设置和这一步当时的旋钮，只算这一步，算几遍：

- **0.51 毫秒**（原样）、**0.255 毫秒**（减半）、**0.1275 毫秒**（减到四分之一；清单只要求减半，这一遍是我加的）。存画面的间隔不变。
- **对照的那一遍**（我加的）：小步还是 0.51 毫秒，只把 16 片的声源幅值都乘 1.000001。它回答的是"小步不变、只差百万分之一时，结果自己会差多少"；没有它，就分不出减半以后的差别是小步带来的，还是这种步本来就这样。
- **声压弱的两组**（我加的）：同样的六步，把声源幅值乘 0.316 和 0.1（相当于总音量 0.316、0.1，声力约是原来的十分之一、百分之一），各算三遍（0.51 毫秒、对照、0.255 毫秒）。改动 5 以后一半的随机步声压会比原来弱，所以也看一下弱的时候是什么样。

**怎么量**（清单要比的是团一级的数）。开始那张画面里面积最大的 4 个团，各遍用同一批粒子：一步以后这批粒子的中心挪了多远、朝哪边；步末还找不找得到这个团。另外量有多少粒子从尽头离场、全部粒子位移的中位数。清单建议的判断是"六步里多数的步，团的位移相差不超过 10 %、找不到的是同一批团，就算现在的小步够用"；我把一步算"对得上"定成：4 个团里至少 3 个的位移相差不超过 10 %，并且找不到的是同一批团。

**结果。** 每格是"和 0.51 毫秒那一遍比，六步里对得上的步数；24 个团里位移相差不超过 10 % 的个数；位移相差的中位数"：

| 声源幅值 | 对照（小步不变，幅值 × 1.000001） | 小步减半 | 小步减到四分之一 |
|---|---|---|---|
| 原样（× 1） | 1 步；11 个；15 % | 0 步；10 个；19 % | 0 步；8 个；23 % |
| × 0.316 | 5 步；21 个；0.3 % | 4 步；17 个；2.0 % | 没算 |
| × 0.1 | 6 步；23 个；0.0003 % | 5 步；21 个；1.1 % | 没算 |

- **原样的声压下，照清单的判断是"没有对上"；可是对照的那一遍同样对不上。** 小步减半以后 24 个团里只有 10 个的位移在 10 % 以内，六步里没有一步对得上；而小步一点不变、只把声源幅值改百万分之一，也只有 11 个团在 10 % 以内，六步里只有 1 步对得上。减到四分之一也没有比减半更接近（8 个）。全部粒子位移的中位数在四遍之间上下跳，没有随小步变细往一个数上靠（例如种子 26 的那一步：351、663、342、617 µm）。
- 这六步都很猛：最大的那几个团一步挪 300–1400 µm（画面长 2228 µm），24 个团里一步以后有 15 个找不到（四遍是 15、16、13、17 个），六步合起来有 132–174 个粒子从尽头离场（全部 1460 个粒子里）。
- **声压降下来，同一步算几遍就对得上了。** 幅值乘 0.316 时，对照的那一遍和原来的差 0.3 %，减半的差 2.0 %，六步里 5 步、4 步对得上，找不到的团从 15 个降到 3 个，没有粒子离场。乘 0.1 时 6 步、5 步对得上。幅值乘 0.316 以后唯一仍然对不上的是种子 36 的那一步（就是第二轮被仿真器停下的那一步，0.30 MHz、334 个粒子）。
- 声压降下来以后粒子位移的中位数：原样 251–893 µm，乘 0.316 是 24–871 µm，乘 0.1 是 12–273 µm。0.2 MHz 的那一步（种子 24）即使乘了 0.316，全部粒子还是一起挪了 870 µm，最大的团出了画面；但这时几遍算出来的是同一个结果。
- **用时**：小步减半，这一步的用时不是两倍。原样的声压下六步合计：0.51 毫秒 439 秒，对照 317 秒，减半 618 秒（1.4 倍），减到四分之一 543 秒（1.2 倍）。这种步的时间主要花在接触步上，小步细了接触步反而少一些。声压弱的两组（0.51 毫秒、对照、减半）：乘 0.316 是 141、149、135 秒，乘 0.1 是 55、56、90 秒。
- 种子 36 的那一步在这里四遍都算完了，没有被停下。它是从存下来的位置（存的时候只留了一半的小数位数）出发的，和第二轮当时的状态差了一点点，这一点点就够让它不再撞上那条保护。这本身也说明这类步对极小的差别很敏感。

**我的判断。** 这六步在原样的声压下对不上，不是小步不够细造成的：小步不变的对照同样对不上，把小步再减半也不收敛。原因是这类步本身太猛，团被打散、甩出几百微米，结果对极小的差别都敏感；这样的步，换哪一个小步算出来的都只是"可能的结果里的一个"。把低音调的步改用更细的小步，换不来更可靠的样本，只多花时间，所以我不建议改。声压弱下来以后（位移降到一两百微米以内），现在的小步是够用的。"低音调的步要不要限制"仍然是用户定的事，这里的数只说明：猛的低音调步的样本，模型能学到的只是"团会被打散、甩走"这个大概，学不到具体落在哪里。

### 改动 3b：被"粒子互相压进对方"停下的一步，把小步减半重算

**做的是什么。** 第二轮没走完的那一条（种子 36）是被仿真器的保护 `PRETRAIN_OVERLAP` 停下的：一个小步算完以后有粒子互相压进了对方。现在生成器遇到这种情况不再结束整条运行：回到这一步开头（位置、已经离场的粒子、已经存下的画面都恢复到这一步开始的那一刻），把仿真小步减半（0.255 毫秒，存画面的间隔不变），把这一步重新算一遍；还被停下就再减半一次（0.1275 毫秒）；两次以后还停，才像以前那样结束这条运行。只有被停下的那一步用细的小步，下一步又回到 0.51 毫秒。每条样本多一个标记 `substep_halvings`（只存不喂）：这一步减半了几次（0、1、2）；运行记录 `RUN.json` 里也记着每一步减半了几次、哪几次计算被丢掉重算。仿真器的保护规则本身没有动。

**清单写的"做完的标志"：种子 36 的那条运行能走完。** 用第二轮当时的抽法把种子 36 重跑了一遍（20 步、总音量都取 1；`r3_seed36_retry.sh`，在服务器上）：前五步的旋钮和第二轮的相同，前 21 张画面的粒子位置和第二轮的相同；第 5 步照样撞上了那条保护，生成器把这一步用 0.255 毫秒重算了一遍（减半 1 次就过了），整条运行走完了 20 步，记录里这一步的 `substep_halvings` 是 1，别的步是 0。已通过。

**这一批 48 条里没有一步触发。** 1440 步的 `substep_halvings` 全是 0。种子 36 这一次也没有撞上那条保护：它的旋钮换了一串（见"改动 2"），第 5 步仍是 0.3 MHz，但总音量抽到 0.62，竖通道里最大的声压从 19.7 kPa 变成 10.6 kPa。所以减半重算这条路在这一轮只在上面那一次重跑里走过。

### 改动 5：随机步的总音量

**为什么加。** 随机步的强弱是 16 片各自在 0–1 里均匀抽的，合起来竖通道里最大的声压几乎总在 9–27 kPa（第二轮 505 个随机步里低于 6 kPa 的只有 4 步）。模型没见过"声音轻"的步，而真机上轻的声音是常用的。

**怎么抽。** 每个随机步另抽一个**总音量**：一半的机会是 1（和以前一样）；另一半在 0.1–1 里按倍数均匀取（落在 0.1–0.22、0.22–0.46、0.46–1 三段的机会一样多）。这一步 16 片的强弱都乘上它，再过 30 kPa 的上限。设计步和捞回来的一步不乘（记成 1）。总音量用单独的一串随机数抽，所以加了它以后，音调、开关、先后和原来逐位相同，总音量是 1 的步连强弱也和原来逐位相同。每条样本多一个标记 `loudness`（只存不喂；模型看到的是乘完以后的 16 个强弱）。0.5 和 [0.1, 1] 是清单的建议值，我照着先取了，等用户确认。

**强弱是按声压定的。** 这一条照清单写进了 `configs/generator.json` 和 `datagen/helmet.py` 的说明里：强弱 = 1 指"只开这一片时对准点的声压是 6 kPa"，每个音调都一样；到真机上，强弱 = 这一片的电压 × 这个音调下每伏在对准点出的声压 ÷ 6 kPa。"每个音调下每伏出多少声压"现在没有量过（12-14 的问答），要在真机上标定。

**清单写的"做完的标志"**（`r3_draw_checks.py`）：

| 看什么 | 清单的期望 | 量到的 |
|---|---|---|
| 配置里不写 `loudness` 时，抽到的旋钮和改动前逐位相同 | 相同 | 48 个种子，20 步、30 步各一遍，没有一个数组不同 |
| 写了以后，音调、开关、先后、时长 | 不变 | 192 个数组里 192 个相同；总音量是 1 的 725 步，每一步的强弱、幅值、最大声压、上限的倍数（725 × 4 = 2900 项）全部相同 |
| 随机步里总音量是 1 的占多少（2000 个种子） | 约一半 | 29046 步里 50.0 % |
| 其余三段各占多少 | 各约六分之一 | 16.5 %、16.6 %、16.8 % |
| 竖通道里最大的声压（种子 0–47 抽到的全部 1440 步，都当随机步算） | 抽宽 | 中位数 12.5 kPa（5 %–95 %：2.1–24.9 kPa）；低于 6 kPa 的占 28.4 %，低于 3 kPa 的占 12.2 % |

### 改动 4：48 条重跑的验收表（图 `fig_round3_accept`、`fig_round3_loudness`、`fig_round3_plan`，动画 `round3_run_000019.mp4`、`round3_run_000026.mp4`、`round3_hold_000004.mp4`）

**怎么跑的。** 生成器用 `configs/generator.json` 现在的设置（改动 1、2、3b、5 都开着；别的同第 36 节），种子 0–47，每条 30 步，一步 0.102 秒，服务器上同时算 15 条。种子和上一批（第 36 节，`data/20261214_round2_batch`）相同，所以每条运行的粒子数、起始的团、壁的强弱、设计步占几成和上一批一样；旋钮不是同一串（见"改动 2"），设计步的动作表也因为多抽了"哪一类音调"而不同。48 条都有结果（`data/20261214_round3_batch`）。

**验收表**（"期望"一列是清单建议的；前四行和第 9 行是清单定的"过了就可以大批生成"的那五行）：

| | 看什么 | 期望 | 上一批 | 这一批 | 达到没有 |
|---|---|---|---|---|---|
| 1 | 运行走没走完 | 全部走完 30 步，或因为画面里连着 3 步没有团而结束 | 48 条里 47 条走完 20 步 | 48 条全部走完 30 步；按"连着 3 步没有团"结束的 0 条，被仿真器停下的 0 条 | 达到 |
| 2 | 高音调的干净长段压到几倍（10 步以后的长宽比 ÷ 开始时的） | 从圆的团压起的段接近 1.7–1.8 倍；绝大多数段超过 1.5 倍 | 只有 3 段：1.05、1.06、3.95；另算的四组里每步 2.75 MHz 时是 1.83、1.68 | 这一批里只有 1 段：2.23 倍。补充的两组 29 段：26 段超过 1.5 倍；从圆的团压起的头一段，两组的中位数 1.66、1.82 | 达到（靠补充的两组；这一批自己只有 1 段） |
| 3 | 压满的高音调长段有多少（实际压了 10 步以上） | 和动作表的平均数相符 | 实际算了 10 步以上的段 12 个，每一步都在 2 MHz 及以上的极少 | 11 段；这 48 个种子的动作表抽到的正是 11 段，2000 个种子的平均是 12.9 段 | 达到 |
| 4 | 高音调的步每步压多少（线形段里对着的团一步前后长宽比的比值，中位数） | 不低于 1.05 | 2 MHz 及以上的 136 步是 1.05 | 118 步，1.04 | 差 0.01，未达到 |
| 5 | 低音调打在压长的团上的样本还有没有 | 不为零 | 没有统计过 | 105 步，分在 27 条运行里 | 达到 |
| 6 | 团为什么找不到 | 不设上限，分开报 | 160 个：走出画面 51，从尽头离场 15，还在画面里却跟丢 94 | 135 个：走出画面 51，从尽头离场 10，还在画面里却跟丢 74 | 已统计 |
| 7 | 跟丢随壁的强弱怎么变（强弱 0–0.5、0.5–1、1–1.5 三档，"有团还在画面里却跟丢"的样本占几成） | 壁越强越少 | 10.0 %、7.6 %、5.4 % | 4.6 %（540 条里 25 条）、5.2 %（480 条里 25 条）、3.1 %（420 条里 13 条） | 最强的一档最少，前两档没有分开 |
| 8 | 各类动作的样本数 | 高音调的段约占六成；2 MHz 以下的设计步约 28 % | 随机 505，线形 147，转过去的线形 138，点形 132，捞回来的 22；设计步 417 步里 117 步在 2 MHz 以下 | 随机 743，线形 240，转过去的线形 222，点形 202，捞回来的 33；139 段里高音调的 92 段（66 %）；设计步 664 步里 160 步在 2 MHz 以下（24 %） | 和这 48 个种子的动作表一模一样；比"约六成、约 28 %"偏了 6 和 4 个百分点 |
| 9 | 随机步的声压有没有抽宽 | 总音量为 1 的约占一半；竖通道里最大声压低于 6 kPa 的约占 28 % | 505 步全部是满音量；4 步低于 6 kPa（0.8 %） | 743 步里总音量为 1 的 379 步（51.0 %）；低于 6 kPa 的 204 步（27.5 %） | 达到 |
| 10 | 弱的步里团动多少（2 MHz 及以上的随机步、40 µm 以上的团，一步位移的中位数，按总音量分四档） | 音量越小位移越小，最弱一档比满音量小一个量级左右；不设门槛 | 没有弱的步；满音量 27 µm | 28、9.7、2.9、0.58 µm（各 171、52、59、48 个团） | 走向一致；最弱一档是满音量的约五十分之一 |
| 11 | 找不到团的比例随总音量怎么变（2 MHz 以下的随机步，同样的四档） | 音量越小越少；不设门槛 | 366 步里 61 步（16.7 %），全部是满音量 | 275 步里 38 步（13.8 %）、87 步里 8 步（9.2 %）、89 步里 2 步（2.2 %）、86 步里 1 步（1.2 %） | 走向一致 |
| 12 | 用时 | 用来估算大批的用时 | 11.60 核小时（944 步）；68 % 在 1 MHz 以下的步；85 % 在粒子超过 400 个的运行 | 12.02 核小时（1440 步）；61 % 在 1 MHz 以下的步；83 % 在粒子超过 400 个的 13 条运行；减半重算了 0 步 | 已统计 |

**运行走没走完（第 1 行）。** 48 条都走满 30 步，一共 1440 条样本（上一批 944 条）。25 条运行里有粒子离场，一共 787 个（全部 13655 个粒子的 5.8 %；上一批 33 条、953 个、7.0 %）；63 条样本里有泡离场。上一批被停下的种子 36 这一次走完了（见"改动 3b"）。

**高音调的段压不压得动（第 2–4 行）。** 这一批一共 139 段设计步、664 步，其中高音调的段 92 段（66 %）、420 步，里面没有一步低于 2 MHz；另一类的段 47 段、244 步，其中 160 步低于 2 MHz。这些数和种子 0–47 的动作表抽到的一模一样（抽到的段全部算了）；高音调的段比 2000 个种子的 59.8 % 多，是 48 个种子抽出来的偏差。

- **压满 10 步的高音调的段有 11 段**，和这 48 个种子的动作表抽到的 11 段相同（2000 个种子的平均是 48 条 12.9 段；一条运行 20 步时只有 7.8 段）。其中线形或转过去的线形、对着 30 µm 以上的团的有 4 段，10 步以后的长宽比是开始时的 2.23、1.59、1.44、1.44 倍（种子 4、6、19、36；后三段带扰动）。别的 7 段是点形声阱（3 段）或对着的团不到 30 µm（4 段）。
- **高音调的干净长段在这一批里只有 1 段**，和抽法预计的约 2 段相符：种子 4（749 个粒子，壁的强弱 1.46）第 10–19 步的转过去的线形声阱，对着一个 89 µm 的团（158 个粒子），长宽比头一步就从 1.31 变成 3.0，后面 9 步一直在 2.9–3.2，10 步以后是 2.92（2.23 倍；动画 `round3_hold_000004.mp4`）。抽到的另一段（种子 15，11 步）对着的团只有 28 µm，不到 30 µm 的线，没有算进这一行；它从 0.75 压到 1.73。1 段数不出"绝大多数段"，所以这一行靠下一小节补充的两组来答。
- **线形段里对着的团每一步长宽比变成几倍**（线形、转过去的线形，对着 30 µm 以上的团）：

| | 高音调的段 | 另一类的段里 2 MHz 及以上的步 | 另一类的段里 2 MHz 以下的步 | 上一批 2 MHz 及以上的步 | 上一批 2 MHz 以下的步 |
|---|---|---|---|---|---|
| 步 | 118（27 段，17 条运行） | 38 | 75 | 136 | 47 |
| 中位数 [上下四分位] | 1.04 [1.00, 1.10] | 1.06 [0.98, 1.24] | 0.98 [0.83, 1.18] | 1.05 [1.01, 1.27] | 0.80 [0.46, 1.00] |
| 掉到 0.8 倍以下的步 | 3 | 3 | 17 | 6 | 23 |

  高音调的段是 1.04，比清单期望的 1.05 低 0.01。把这 27 段有放回地重抽 4000 次，中位数的 95 % 范围是 1.02–1.06，1.05 在这个范围里面。把这 118 步分开看：一段的头三步是 1.07（66 步），第 4–6 步是 1.03（25 步），第 7 步以后是 1.02（27 步）；这一步开始时团还不长（长宽比小于 1.5）的 73 步是 1.06，团已经压长了（1.5 以上）的 45 步是 1.02，2.5 以上的 14 步是 1.00。也就是团压长以后就不再接着变长，这些"已经压到头"的步把中位数拉低了。带扰动的 100 步是 1.04，不加扰动的 18 步是 1.06；补充的两组（全不加扰动）里同样的量法是 1.05（下一小节）。
- **整段看**：算了 5 步以上的高音调线形段 7 段，结束时的长宽比是开始时的 1.47 倍（中位数；7 段都超过 1.2 倍，没有一段变小）。另一类的 9 段是 1.16 倍，3 段变小。上一批的 15 段是 1.05 倍，5 段变小。

**压长的团挨了低音调（第 5 行）。** 模型还要学"压好的形状被低音调毁掉"是什么样，所以清单要求这样的步不能是 0。量法：这一步的音调低于 2 MHz，最近一次声阱对着的那个团这时八成以上的泡仍在同一个团里、直径 30 µm 以上、长宽比（按它自己最长的方向量）超过 1.5。这样的步有 105 步，分在 27 条运行里：56 步在另一类的设计段里，49 步在设计段后面的随机步里。这一步前后长宽比变成 0.95 倍（中位数，四分位 0.74–1.11），104 步里 34 步掉到 0.8 倍以下。

**找不到的团（第 6、7 行）。** 有团找不到的样本 111 条，占 7.7 %（上一批 117 条、12.4 %）。找不到的团按每 100 条样本算：走出画面 3.5 个（上一批 5.4），从尽头离场 0.7 个（1.6），还在画面里却跟丢 5.1 个（10.0）。按这一步是什么分：

| | 随机 | 线形 | 转过去的线形 | 点形 | 捞回来的 |
|---|---|---|---|---|---|
| 样本 | 743 | 240 | 222 | 202 | 33 |
| 有团找不到的 | 50（6.7 %） | 26（10.8 %） | 9（4.1 %） | 22（10.9 %） | 4（12.1 %） |
| 音调在 2 MHz 以下的 | 537 | 77 | 41 | 42 | 0 |

设计步里，高音调的段的 420 步有 23 步有团找不到（5.5 %），有泡离场的 5 步；另一类的段的 244 步是 34 步（13.9 %）、32 步。

按壁的强弱分三档，"跟丢"是 4.6 %、5.2 %、3.1 %（各 18、16、14 条运行）：最强的一档最少，但前两档没有分开，上一批那样一档比一档少的走向这一次没有再现。三档都比上一批低了一半左右；两批之间换了总音量、音调的抽法和步数，这个下降分不到壁的修正头上。

**按这一步的音调分三档**（`data/20261214_run_scripts/r2_batch_numbers.py`，对这一批重跑；括号里是上一批）：

| 这一步的音调 | 1 MHz 以下 | 1–2 MHz | 2 MHz 及以上 |
|---|---|---|---|
| 样本 | 310（219） | 387（264） | 743（461） |
| 有团找不到的 | 15.8 %（26.5 %） | 8.5 %（15.9 %） | 3.9 %（3.7 %） |
| 有团还在画面里却跟丢的 | 8.4 %（15.1 %） | 5.4 %（11.0 %） | 2.2 %（2.6 %） |
| 有泡从尽头离场的 | 11.9 %（16.4 %） | 5.2 %（9.8 %） | 0.8 %（1.3 %） |
| 仿真器的用时占全部的 | 61.3 %（68.0 %） | 19.3 %（17.6 %） | 19.4 %（14.4 %） |
| 一步用时的中位数（秒） | 11.6（18.3） | 6.2（7.9） | 3.1（4.1） |

**随机步的总音量（第 9–11 行；图 `fig_round3_loudness`）。** 743 个随机步里总音量为 1 的 379 步（51.0 %），其余三档 125、122、117 步（16.8 %、16.4 %、15.7 %）。竖通道里最大声压的中位数 12.8 kPa（5 %–95 %：2.1–24.5 kPa；上一批 17.8 kPa，9.0–26.8）；低于 6 kPa 的 27.5 %，低于 3 kPa 的 11.0 %。

| 总音量 | 1 | 0.46–1 | 0.22–0.46 | 0.1–0.22 |
|---|---|---|---|---|
| 随机步 | 379 | 125 | 122 | 117 |
| 竖通道里最大声压的中位数（kPa） | 17.7 | 11.7 | 5.5 | 2.7 |
| 2 MHz 及以上、40 µm 以上的团：一步位移的中位数 [上下四分位]（µm） | 28 [10, 65]（171 个团） | 9.7 [3.8, 27]（52） | 2.9 [0.8, 5.3]（59） | 0.58 [0.32, 1.06]（48） |
| 2 MHz 以下：有团找不到的样本 | 275 里 38（13.8 %） | 87 里 8（9.2 %） | 89 里 2（2.2 %） | 86 里 1（1.2 %） |
| 2 MHz 及以上：有团找不到的样本 | 104 里 1 | 38 里 0 | 33 里 0 | 31 里 0 |
| 仿真器一步的用时，平均（中位数），秒 | 53（11.2） | 38（5.1） | 12.5（4.4） | 14.6（4.8） |

- 位移大致跟着总音量的平方走（声力和声压的平方成正比）：三档的中间值 0.68、0.32、0.15 平方以后乘满音量的 28 µm 是 13、2.8、0.6 µm，量到的是 9.7、2.9、0.58 µm。
- 最弱一档里 2 MHz 及以上的步，团一步只挪 0.58 µm，是相机一个像素（1.74 µm）的三分之一；第二弱的一档是 2.9 µm。这一档里 2 MHz 及以上的步有 31 步（全部随机步的 4 %），它们给模型看的是"声音很轻、高音调时团几乎不动"。
- 2 MHz 以下的随机步合起来 537 步里 49 步有团找不到（9.1 %；上一批 16.7 %）；总音量 0.46 以下的 175 步里只有 3 步。

**用时（第 12 行）。** 48 条共 12.02 核小时（上一批 11.60），算了 1440 步（上一批 945 步），平均每步 30 核秒（上一批 44）。同时算 15 条用了 2 小时 10 分钟：47 条在头 85 分钟里算完，剩下的时间在等粒子最多的那一条（种子 41，1178 个粒子，7812 秒）。照这个平均数，512 条 × 30 步约 128 核小时，342 条约 86 核小时（清单按上一批估的是 186 和 124）。

- 按音调：1 MHz 以下的步占 21.5 %，用时占 61.3 %（7.17 核小时）；1–2 MHz 2.25 核小时；2 MHz 及以上 2.27 核小时。粒子超过 400 个的运行里，2 MHz 以下的步占用时的 83 %。
- 按粒子数：150 个以下的 21 条，共 0.38 核小时（3 %），每步 1–5 核秒；150–400 个的 14 条，1.68 核小时（14 %），4–33 核秒；400–800 个的 11 条，6.46 核小时（54 %），31–130 核秒；800 个以上的 2 条（943、1178 个粒子），3.49 核小时（29 %），159、260 核秒。粒子超过 400 个的 13 条占全部用时的 83 %。
- 按总音量（随机步）：满音量的 379 步 5.62 核小时，三档弱的 364 步合起来 2.21 核小时；弱的步一步用时的中位数是满音量的四到五成。
- 最慢的几步仍然都是低音调、满音量或接近满音量的：种子 41 第 17 步（0.15 MHz）2294 秒、第 3 步（0.2 MHz）1331 秒；种子 38（793 个粒子）第 2 步（0.45 MHz，设计步）1331 秒；种子 6（739 个粒子）第 13 步（0.5 MHz，设计步）985 秒。
- 减半重算：0 步。交给仿真器的次数：1440 步一共交了 1896 次，其中 381 次是因为有粒子到了尽头而结束的；63 步要交不止一次，最多的一步交了 56 次；每次多花的启动时间合起来占仿真时间的 0.5 %。

**三个例子。**

- 运行 19（266 个粒子，设计步占 0.75，壁的强弱 0.36；`round3_run_000019.mp4`）。头 9 步是另一类的线形段（9 步里 6 步低于 2 MHz），对着一个 30 µm 的小团，长宽比到过 1.95 又落回 1.33；4 个随机步（其中两步总音量 0.28、0.23）和一步捞回来的之后，是一段 12 步的高音调的转过去的线形（带一点扰动），把一个 72 µm 的团（129 个粒子）从 1.81 一步一步压到 2.65；最后 4 步是高音调的线形，对着的团（100 个粒子）沿新的那条线从 0.45 变到 1.57。30 步里没有粒子离场。
- 运行 26（259 个粒子，全是随机步，壁的强弱 0.47；`round3_run_000026.mp4`）。和第 36 节的 `round2_run_000026.mp4` 是同一个种子：起始的团相同，头 20 步的音调相同，开关、强弱、先后是新抽的一串，30 步里 12 步的总音量小于 1（画面右上角写着）。这一次走完 30 步，有 10 个粒子从尽头离场（上一批 20 步里 144 个）。
- 运行 4 的近景（`round3_hold_000004.mp4`）。画面跟着声阱对着的团。头 9 步是随机步（画面不动）；第 10–19 步就是这一批唯一的那段高音调的干净长段，团被压成顺着声阱的一长条；第 20 步是随机步；第 21–29 步是另一类的干净线形段（9 步里 5 步低于 2 MHz），同一个团先被压到 2.56，中间一步 0.5 MHz 把它从 2.11 打回 1.56，到这一段结束是 1.55。

### 补充的两组：高音调的干净长段压不压得动（图 `fig_round3_accept` b，动画 `round3_clean_hold_000031.mp4`）

**为什么另算。** 验收表第 2 行要的段，照现在的抽法 48 条里预计只有约 2 段（实际 1 段），数不出"绝大多数段超过 1.5 倍"。所以照第 36 节的做法另算了两组，专门看这一行。这两组是我加的，清单里没有；设置是跑之前定的。

**设置**（`data/20261214_run_scripts/r3_clean.sh` 和两个 `r3_clean_high_*.json`）。每组 16 条运行 × 30 步，种子同第 36 节另算的四组（粒子 100–300 个的 16 条：7、13、15、16、19、23、24、26、27、30、31、34、37、39、43、46）。全是设计步、都不加扰动、每一段正好 10 步（一条运行三段，相邻两段的种类不同，有 0.7 的机会沿用同一个团）、每一段都是高音调的那一类（每一步的音调在 2 MHz 及以上的 16 个里各抽各的）。壁的强弱一组是 0，一组是 1。其余同 `configs/generator.json`。32 条都走完了 30 步。

**量什么。** 同验收表第 2 行：线形或转过去的线形、对着 30 µm 以上的团的段，10 步以后的长宽比 ÷ 这一段开始时的。下表把第 36 节另算的四组放在一起（那四组是 20 步、一条运行两段）：

| 音调 | 壁的强弱 | 段 | 10 步以后 ÷ 开始时：中位数 [上下四分位]（最小 – 最大） | 超过 1.5 的 | 这条运行的头一段：中位数（最小 – 最大） | 后面的段：中位数 |
|---|---|---|---|---|---|---|
| 每步在 2 MHz 及以上的 16 个里抽（这一轮） | 0 | 14 | 2.97 [2.13, 5.61]（1.38–244） | 13 | 3 段：1.66（1.50–2.58） | 11 段：4.23 |
| 每步在 2 MHz 及以上的 16 个里抽（这一轮） | 1 | 15 | 2.32 [1.97, 5.23]（1.24–337） | 13 | 3 段：1.82（1.60–2.32） | 12 段：3.31 |
| 每步都是 2.75 MHz（第 36 节） | 0 | 13 | 2.41 [1.91, 2.85]（1.50–5.32） | 13 | 5 段：1.83（1.50–2.69） | 8 段：2.64 |
| 每步都是 2.75 MHz（第 36 节） | 1 | 13 | 2.47 [1.85, 3.39]（1.54–5.88） | 13 | 5 段：1.68（1.54–2.47） | 8 段：3.20 |
| 每步在全部 54 个里抽（第 36 节） | 0 | 13 | 1.27 [0.32, 1.80]（0.03–6.23） | 5 | 5 段：1.23（0.17–2.29） | 8 段：1.38 |
| 每步在全部 54 个里抽（第 36 节） | 1 | 13 | 1.42 [1.00, 2.24]（0.46–66.3） | 6 | 5 段：1.00（0.46–1.37） | 8 段：2.02 |

- **高音调的段里音调每步各抽各的，和每步都用 2.75 MHz 压得一样。** 29 段里 26 段超过 1.5 倍（上一轮每步 2.75 MHz 是 26 段里 26 段；每步在全部 54 个里抽是 26 段里 11 段）。从生成器造出来的圆团压起的头一段，两组的中位数是 1.66、1.82 倍，落在清单期望的 1.7–1.8 上下；每组只有 3 段（种子 26、31、37），六段是 1.50、1.66、2.58 和 1.60、1.82、2.32。
- 没超过 1.5 倍的 3 段是 1.38、1.25、1.24 倍，都是一条运行的第三段，紧接在一段点形声阱后面。
- 很大的比值（244、337）不是压得特别狠：这两段开始时团正好横躺在新的那条线上（沿新的线量只有 0.01），比值里绝大部分是"从横的变回顺的"。
- 这两组里每一步前后长宽比变成几倍：1.05、1.05（140、150 步的中位数），掉到 0.8 倍以下的各只有 1 步；一段的头三步是 1.13、1.14。
- 有团找不到的样本：480 条里 11 条、8 条（2.3 %、1.7 %）；有泡离场的 4 条、2 条。壁的强弱 0 和 1 没有看出差别。
- 点形声阱把压长的团压回圆的：例如种子 31 的第三段，长宽比从 2.19 回到 1.07。

动画 `round3_clean_hold_000031.mp4` 是同一个种子（31）的两条运行并排：左 = 壁的强弱 0，右 = 壁的强弱 1。前 10 步是转过去的线形声阱，中间 10 步是线形声阱，最后 10 步是点形声阱，对着同一个团（67 个粒子，46 µm）：团先被压成顺着一条线的长条（2.6 倍、2.3 倍），再被压成顺着另一条线的长条，最后被点形声阱压回圆的。每一步的音调在 2.0–2.75 MHz 里各抽各的。

### 各项核对的结果（已通过 / 未通过 / 未运行）

| 清单的项 | 核对了什么 | 结果 |
|---|---|---|
| 改动 1：高音调的段约 60 % | 2000 个种子的动作表：59.8 % | 已通过 |
| 改动 1：高音调的段里没有 2 MHz 以下的步 | 2000 个种子：0 步；这一批 420 步：0 步 | 已通过 |
| 改动 1：2 MHz 以下的设计步约 28 % | 2000 个种子：28.6 %（这一批的 48 个种子抽到 24.1 %） | 已通过 |
| 改动 2：换算重算、2000 个种子的统计 | 设计步实际占 0.249 / 0.492 / 0.759 | 已通过 |
| 改动 2：有没有把 20 写死的地方 | `worldmodel/`、`tools/` 翻了一遍，算法里没有 | 已通过 |
| 改动 3a：六个低音调的步，小步减半，团的位移相差不超过 10 %、找不到的是同一批团 | 原样的声压：六步里 0 步对得上（对照的那一遍 1 步）；幅值 × 0.316：4 步（对照 5 步）；× 0.1：5 步（对照 6 步） | 原样的声压下未通过；对照同样对不上，原因不在小步（见"改动 3a"） |
| 改动 3b：种子 36 的那条运行能走完 | 用第二轮的抽法重跑：第 5 步减半 1 次，走完 20 步 | 已通过 |
| 改动 5：不写 `loudness` 时旋钮和改动前逐位相同 | 48 个种子，20 步、30 步各一遍 | 已通过 |
| 改动 5：总音量为 1 的约一半、其余按倍数均匀 | 2000 个种子：50.0 %；16.5 %、16.6 %、16.8 % | 已通过 |
| 改动 5：练习题的旋钮照同样的规则乘（`datagen/practice.py`） | 只改了程序 | 未运行 |
| 改动 4：重跑 48 条 × 30 步并统计 | 48 条都有结果，`collect`、`retake` 在新的运行上走通 | 已运行 |
| 验收 1：运行走没走完 | 48 条里 48 条 | 达到 |
| 验收 2：高音调的干净长段 | 这一批 1 段 2.23 倍；补充的两组 29 段里 26 段超过 1.5 倍，头一段 1.66、1.82 | 达到（靠补充的两组） |
| 验收 3：压满的高音调长段 | 11 段，动作表抽到 11 段，平均数 12.9 段 | 达到 |
| 验收 4：高音调的步每步不低于 1.05 | 1.04（118 步） | 未达到，差 0.01 |
| 验收 5：压长的团挨了低音调 | 105 步 | 达到 |
| 验收 6、7、8、10、11、12 | 见验收表 | 已统计（这几行清单不设门槛） |
| 验收 9：随机步的声压抽宽 | 满音量 51.0 %；低于 6 kPa 的 27.5 % | 达到 |
| 补充的两组（我加的） | 32 条运行都走完 30 步 | 已运行 |
| 大批生成 | 不在这一次的范围 | 未运行 |
| 训练模型 | 没有授权 | 未运行 |

另外没有单独核对的：`figures/round3.py` 和 `figures/adjust.py` 的改动只是画图和统计，出来的图和动画逐个看过；`accept_numbers` 用上一批的数据算出来的数和第 36 节记的一致（47 条走完、随机步 505、找不到的团 51 / 15 / 94）。

### 图和动画（`figures/20261214_round3/`）

| 文件 | 画的是什么 |
|---|---|
| `fig_round3_substep.png`、`.pdf` | 改动 3a。a = 面积最大的 4 个团各自一步挪了多远：横轴 = 小步 0.51 毫秒那一遍，纵轴 = 另外几遍（对照、0.255 毫秒、0.1275 毫秒）；灰带 = 相差不超过一成；空心 = 这一遍里这个团步末找不到了。b = 这些团里"挪动的距离和 0.51 毫秒那一遍相差不超过一成"的占多少，按声压分三组，每组里对照和减半各一根柱子。c = 全部粒子一步位移的中位数，对声源幅值乘的倍数，一条线一步。 |
| `round3_substep_seed43_step01.mp4`（另有 `.png`、`.pdf` = 最后一刻） | 同一步（种子 43 第 2 步，0.5 MHz）、同样的起始位置，四格各是一遍（0.51 毫秒、对照、0.255、0.1275 毫秒）；颜色 = 开始时面积最大的 4 个团。一步里只有 6 张存下来的画面，每张停半秒。 |
| `fig_round3_accept.png`、`.pdf` | 改动 4 的验收表，灰 = 上一批，蓝 = 这一批。a = 运行怎么结束的。b = 干净的长段 10 步以后的长宽比 ÷ 开始时的，一段一个点（对数纵轴；实心 = 这条运行的头一段，空心 = 后面的段，横线 = 中位数，贴边的三角 = 超出纵轴范围）；从左到右是第 36 节的四组、这一轮补充的两组、小批自己的 1 段。c = 线形段里对着的团一步前后长宽比的比值（点 = 中位数，竖线 = 上下四分位，数字 = 步数）：上一批按音调分两档，这一批是高音调的段、另一类的段里的两档。d = 找不到的团每 100 条样本有几个，按原因分三类（柱顶 = 个数）。e = 按壁的强弱分三档，"有团还在画面里却跟丢"的样本占几成（柱顶 = 条数）。f = 各类动作各得到多少条样本。 |
| `fig_round3_loudness.png`、`.pdf` | 改动 5。a = 随机步竖通道里最大声压的累积分布，两批（竖虚线 = 6 kPa）。b = 2 MHz 及以上的随机步里 40 µm 以上的团一步挪了多远，按总音量分四档（点 = 中位数，竖线 = 上下四分位，数字 = 团的个数；对数纵轴）。c = 随机步里有团找不到的样本占几成，按总音量分四档，2 MHz 以下和 2 MHz 及以上各一条线（灰点 = 上一批 2 MHz 以下）。d = 仿真器的用时按这一步的音调分三档各占多少，两批（柱顶 = 核小时）。 |
| `fig_round3_plan.png`、`.pdf` | 改动 1、2。a = 这 48 条运行每一步是哪一类动作（一行一条运行，按设计步占几成分组；设计步顶上的黑线 = 高音调的段，白点 = 不加扰动的段，随机步颜色越浅总音量越小）。b = 压满 10 步以上的高音调段有几段：按 2000 个种子的动作表平均到 48 条（20 步、30 步各一根）、这 48 个种子抽到的、实际算出来的。 |
| `round3_run_000019.mp4`（另有 `.png`、`.pdf`） | 一条设计步占 0.75 的运行（266 个粒子）：另一类的线形段 9 步、随机步 4 步、捞回来的 1 步、高音调的转过去的线形 12 步、高音调的线形 4 步。 |
| `round3_run_000026.mp4`（另有 `.png`、`.pdf`） | 一条全是随机步的运行（259 个粒子），30 步里 12 步的总音量小于 1（右上角写着）；10 个粒子从尽头离场。和第 36 节的 `round2_run_000026.mp4` 是同一个种子。 |
| `round3_hold_000004.mp4`（另有 `.png`、`.pdf`） | 运行 4 的近景，画面跟着声阱对着的团（一格 150 µm 宽）：第 10–19 步是这一批唯一的高音调的干净长段，第 21–29 步是另一类的干净线形段。下面是对着的团沿声阱那条线的长 ÷ 横着的宽随时间（竖虚线 = 换成下一段声阱；随机步里不量）。 |
| `round3_clean_hold_000031.mp4`（另有 `.png`、`.pdf`） | 补充的两组里同一个种子的两条运行并排的近景：左 = 壁的强弱 0，右 = 壁的强弱 1。转过去的线形 10 步、线形 10 步、点形 10 步，对着同一个团。 |
| `ROUND3_SUBSTEP.json`、`ROUND3_ACCEPT.json` | 各图用到的数。`ROUND3_ACCEPT.json` 里有两批的验收表、每条运行怎么结束的、每一段设计步量到的长宽比、压长的团挨了低音调的每一步、抽法的核对。 |

### 用时，在哪里跑的

- 全部仿真在服务器上跑（12-14 19:46–22:09，服务器的钟）。改动 3a：六步 × 四遍（先算三种小步，再补对照的那一遍），19:46 到 19:52；声压弱的两组 36 遍，20:02 到 20:06。抽法的核对约 3 分钟。种子 36 的重跑约 4 分钟（仿真 232 秒）。48 条小批：同时算 15 条（粒子最多的五条各占一个进程，一开始就算），19:58 到 22:08，共 2 小时 10 分钟，12.02 核小时；47 条在头 85 分钟里算完，种子 41（1178 个粒子）一条用了 7812 秒。补充的两组：32 条，同时算 10 条，等小批只剩最大的那一条时开始，21:23 到 21:33，1.25 核小时。
- **服务器中途有一小时登不上。** 小批开始后约 9 分钟（服务器的钟 20:07），服务器不再认我的密钥（和 12-09、12-11、12-14 凌晨是同一种情况），已经在跑的计算没有受影响。照用户的规矩向用户报告了；等的时候在笔记本上开了同一批的后备计算（6 条同时算）和改动 3a 声压弱的两组。约一小时后用户在服务器的终端里把我的公钥补了回去，登录恢复，服务器上的小批一直在算；我随即停了笔记本上的后备计算，删掉了它没算完的半截文件夹（里面没有一条算完的运行）。这一节的数全部来自服务器。笔记本上重算的"声压弱的两组"和服务器的对过：144 个团里 128 个的位移相同到千分之一，有差别的都在种子 36 和种子 24 的两遍里。
- 画图、做动画在笔记本上（服务器没有 Arial 字体）。
- 本机的数据：`data/20261214_round3_substep/`（改动 3a：每一步每一遍的粒子位置和 `SUBSTEP.json`）、`20261214_round3_checks/`（`DRAW_CHECKS.json` 和种子 36 的重跑 `seed36_retry/`）、`20261214_round3_batch/`（48 条：三个数据集文件和每条运行的记录、粒子位置、跟踪结果）、`20261214_round3_clean_holds/`（补充的两组，子文件夹 `high_s0`、`high_s1`）。仿真器每一段的原始输出只在服务器上。启动脚本和核对脚本在 `data/20261214_run_scripts/`，都以 `r3_` 开头：`r3_substep.py`、`r3_substep.sh`、`r3_substep_repeat.sh`（对照的那一遍）、`r3_substep_quiet.sh`（声压弱的两组）、`r3_substep_numbers.sh`、`r3_draw_checks.py`、`r3_draw_checks.sh`、`r3_seed36_retry.sh` 和 `r3_seed36_retry.json`、`r3_batch.sh`、`r3_clean.sh` 和两个 `r3_clean_high_*.json`；`r3_batch_laptop.sh`、`r3_substep_quiet_laptop.sh` 是笔记本上后备计算用过的。日志在 `data/20261214_run_logs/`，也都以 `r3_` 开头（`r3_laptop_*` 是后备计算的）。
- **服务器上留下的**：`/workspace/new_microbubble_world_model/data/20261214_round3_*` 四个文件夹，共约 0.73 GB（`round3_batch` 380 MB、`round3_clean_holds` 190 MB、`round3_substep` 159 MB、`round3_checks` 6 MB）；`/workspace/scratch/round3_20261214/`（约 1 MB：日志、上传前的文件备份 `backup_before/`）。服务器上换成笔记本这一版的文件：`datagen/` 的 `helmet.py`、`practice.py`、`designed.py`、`simulate.py`、`generate.py` 和 `configs/generator.json`，算完以后核对过，和笔记本上的逐字节相同。`figures/` 和这份说明文档在服务器上是旧的（图在笔记本上出）。整个盘用了 300 GB 里的 29 GB。现在服务器上没有在算的东西。
- 仿真器工程没有改动。算完以后用户要求把运行相关的代码、关键数据、日志同步到 GitHub 上的 `OZAKI39/trial_shape_change`，照做了（`tools/sync_to_github.py`；这一轮的 48 条小批、补充的两组和种子 36 的重跑连每条运行各自的文件一起带，约 71 MB；改动 3a 每一遍的粒子位置和画面只带动画用到的那一步，其余五步约 107 MB 没有带，各遍量出来的数都在带着的 `SUBSTEP.json` 里）。

### 读这些数要知道的几件事

- **小批只有 48 条。** 高音调的线形段 27 段、算了 5 步以上的只有 7 段、高音调的干净长段只有 1 段；按壁的强弱分三档以后每档 14–18 条运行。这些数只能当线索。
- **验收表第 2 行靠的是另算的两组**，不是小批自己。这两组全是设计步、不加扰动、种子是挑的（粒子 100–300 个），头一段每组只有 3 段。
- **"后面的段"的比值大，不等于压得更狠**（同第 36 节）：它开始时团是横躺着的，比值里有一大块是"从横的变回顺的"。和清单期望的 1.7–1.8 能直接比的是头一段。
- **第 4 行的 1.04 和上一批的 1.05 不是同一种情形下量的。** 上一批的段里夹着低音调的步，团常被打散再重新压，所以 2 MHz 及以上的步里比值大的多（四分之一的步超过 1.27 倍）；这一批高音调的段里团一路被压长，压到头以后的步比值接近 1。
- **两批不是只差一样，旋钮也不是同一串**（见"改动 2"）。这一批同时换了音调的抽法、步数、总音量；"这一批 ÷ 上一批"的差别分不到某一样头上。能单独看出一样的：总音量在这一批里分四档；高音调的段和另一类的段在这一批里并排。
- **总音量的四档是按抽到的数分的**；同一档里各步的音调、开几片、各片的强弱都不同，所以档内的散布很大（满音量时团一步挪 10–65 µm）。
- **改动 3a 只有六步**，是特意挑的最猛的步，不代表一般的低音调步；"对得上"的定法（4 个团里 3 个在 10 % 以内）是我定的。对照的那一遍、四分之一小步、声压弱的两组都是我加的。
- **减半重算只在一次重跑里走过**（种子 36，减半 1 次）；减半两次、两次以后仍然停下这两条路没有遇到过。
- **用时是各条运行自己的用时相加**（核小时）；估大批的用时是"平均一条 × 条数"，粒子最多的那几条占了大头，实际会随抽到多少条大运行上下浮动。同时算 15 条时，从开始到算完要多久由最大的那一条决定（这一批是 2 小时 10 分钟）。
- **强弱按声压定**：样本里的强弱 1 = 单片在对准点 6 kPa，每个音调都一样。真机上每个音调每伏出多少声压没有量过；标定以前，样本里的强弱不能直接换成电压。
- **模型的输入没有变**：`loudness`、`high_tone_hold`、`substep_halvings` 只存不喂。新样本要训练，还得先给它算一份练习题的答案（以前就有的要求）；练习题的旋钮现在也乘总音量，这一处只改了程序。

**自己的判断。** 五处改动都做完了，可以用。这一轮要解决的是上一轮留下的那一件事："设计的动作把团压变形"的样本不够。现在有了：高音调的段里没有低音调的步，团一路被压长，补充的两组 29 段里 26 段压到 1.5 倍以上，小批里算了 5 步以上的 7 段全部变长；另一类的段和随机步里又留着 105 步"压长的团挨了低音调"的样本。运行全部走完，找不到的团少了四成多，随机步的声压抽宽到了 2–25 kPa。

清单定的五行里，第 4 行按字面没有过（1.04 对 1.05）。我的判断是这不妨碍大批生成：差的 0.01 在抽样的摆动范围里（1.02–1.06），而且这一行把"团已经压到头"的步也算了进去；直接回答"压不压得动"的第 2 行和整段的数都是好的。所以我的建议是：按现在的设置大批生成。这一步要用户发话，我没有做。

等用户定的几件事，我只把数报上来：

- **第 4 行算不算过。** 上面是我的判断；清单的期望是用户定的。
- **改动 5 的两个数**（一半满音量、其余在 0.1–1 里取）。照这两个数，低于 6 kPa 的随机步是 27.5 %，和清单要的 28 % 相符；最弱一档里高音调的步，团一步只挪三分之一个像素。我的判断：可以照用。
- **低音调限不限制、小步改不改**（改动 3a）。我的建议是小步不改。低音调的代价：1 MHz 以下的步占 21.5 %，用时占 61 %，有团找不到的样本占 15.8 %（2 MHz 及以上是 3.9 %）；满音量的猛步结果对极小的差别敏感。它的用处：弱的低音调步是规矩的（总音量 0.46 以下的 175 步里只有 3 步有团找不到），"压长的团挨了低音调"的样本要靠它。
- **大批生成跑多少条。** 512 条 × 30 步约 128 核小时，342 条约 86 核小时（15 个进程同时算，分别约 9、6 小时，再加上最大的几条运行拖的尾巴）。这个估算偏低，原因见第 38 节“用时”里的“估算和实际”。
- **真机上"每个音调每伏出多少声压"在哪里标定**（两片的 T 形芯片，还是 16 片的阵列）。
- **先照建议取的几项**：阻力开关 `rpy_bonded_turn`、不加第二个音调、一步 0.102 秒、大团上限 4000 个泡。这一批 83 % 的用时在粒子超过 400 个的 13 条运行里。

## 38. 正式的一批预训练数据：512 条运行 × 30 步，和在它上面重新训练的响应模型（2026-12-15）

**这一节做什么。** 用户 12-15 给了一份任务清单：按现在的设置生成正式的一批预训练数据，用它重新训练响应模型并检验。清单分四块：

- **生成。** `configs/generator.json` 的设置，种子 0–511，每条 30 步，在服务器上跑；种子 0–47 已经在第 37 节算过（设置相同），直接复用；粒子多的运行先启动，用断开登录也不会停的方式跑，把所用的提交号记进这一批的记录。跑完后只报五个数：走完的运行数、被仿真器停下的运行数、减半重算的步数、随机步 / 设计步 / 捞回来的一步各占多少、总核小时。被仿真器停下的运行超过 10 条，或动作的比例和动作表对不上，就停下来报告，不接着训练。
- **训练。** 只训练一个模型（`configs/model_mix_in.json`，随机种子 0）。练习题按新样本重新出，配置里只改练习题文件的路径。划分照旧按种子：除以 8 余 6 的运行验证，余 7 的运行测试。
- **检验。** 用 `model.check` 在测试运行上检验，和“猜它不动”对照；另外把测试样本按存下的标记分三种方式各报一遍。
- **交付。** 这一节、一张图、同步到 GitHub。

清单的规矩：仿真器、生成器、模型的设置都不改；不做清单以外的验证、扫描或补充试算。生成做到一半时用户又给了一份“加快预训练数据生成的改动清单”，设置只许改它列的六处（第 39 节），整批算完以后再报两个数：接着算过的运行数、有一步算满 4 小时被停下的次数。

**核小时** = 一个核算一小时。**粒子** = 一组 16 个泡。**小步** = 仿真器往前走的一小格时间（0.51 毫秒；一步旋钮是 200 个小步）。别的叫法同第 35–37 节和第 39 节。

**结论。**

1. **数据算完了。** 512 条运行都有结果，一共 15262 步样本，是计划的 15360 步的 99.4 %：506 条走完 30 步，2 条被仿真器停下，4 条提前结束（画面里没有团 2 条，场里剩不到 4 个粒子 2 条）。清单定的两个停下来的条件都没有触发；动作那一条有 37 步要说明（见“这一批的数”）。一共 75.0 核小时，后算的 459 条在另租的机器上用了 2 小时 24 分钟。
2. **团在哪里、多大，新模型比“猜它不动”准。** 测试运行上“一对团差多少”是 1.79 对 2.09，位置差的中位数 18.5 对 22.8 微米。连着两步、随机步和设计步分开、挪得远的和其余的分开、总音量四档分开，都是模型更准。
3. **团有几个，新模型不如“猜它不动”。** 个数答对的样本 80.4 % 对 87.9 %：模型漏答的团多，团变多了的样本只说中 16 %。
4. **声阱把团压长了多少，模型没有学到。** 高音调的设计段里声阱对着主要的团的 464 条测试样本：变长还是变圆，模型说对的占 46 %，和瞎猜分不开；真实的变化本身只有一步 1–2 %。团挪多远模型也说得太小（中位数 3.6 微米，真实 17.7 微米）。
5. **中途三件事。** 原来的服务器开算 3 小时后断了，换到用户另租的机器；启动前按“加快预训练数据生成的改动清单”改了六处（第 39 节），所以这一批里有两种设置；有两条运行因为场里只剩 3 个粒子程序出错，用户同意以后给生成器加了一条结束规则，把它们从存档接着算完。
6. **只训练了一个模型、一个随机种子**（清单定的）。不同随机种子之间会差多少，这一节没有量。

### 生成：做了什么

| 清单的哪一条 | 做了什么 | 结果 |
|---|---|---|
| 设置和范围 | `configs/generator.json`，没有另加改动文件；种子 0–511，每条 30 步 | 512 条都有结果。这一批里有两种设置：先算完的 53 条是加快清单改动以前的，后算的 459 条是改动以后的（见“一批里的两种设置”） |
| 复用 | 种子 0–47 的 48 个运行文件夹从 `data/20261214_round3_batch` 原样拷进这一批，没有重算 | 拷之前核对过两样：48 条的 `RUN.json` 里记的配置和当时的 `configs/generator.json` 相同（48 / 48）；按当时的程序重抽这 48 个种子的泡数，和算过的相同（48 / 48） |
| 启动顺序 | 种子 48–511 按起始状态里泡的总数排（`data/20261215_run_scripts/pretrain_order.py`，只抽数、不长团、不仿真），泡多的先启动 | 后算的 459 条里排在最前面的是种子 132（17471 个泡）、78（15826）、428（14696） |
| 在哪里算、怎么启动 | 先在原来的服务器上：12-14 23:14 UTC 启动，同时算 15 条（`pretrain_batch.sh`）。3 小时后服务器登不上了，那时算完 5 条。其余 459 条在用户另租的一台机器上：12-15 12:36 UTC 启动，分两路（`pretrain_batch_two_streams.sh`：8 个快核从泡最多的往下取，16 个慢核从泡最少的往上取）。两处都是每条运行一个进程、一份日志，`setsid nohup` 启动 | 另租的机器上 15:00 UTC 全部运行结束，用了 2 小时 24 分钟。启动后看过：24 个核都在算，最大的 8 条在快核上（第 39 节改动 6）。中途机器没有重启，没有运行被打断 |
| 提交号 | 记在 `data/20261215_pretrain_512/BATCH_RECORD.json`：原来的服务器用 `OZAKI39/trial_shape_change` 的提交 `e6ae825`，另租的机器用 `33d1290`（启动前做的一次同步，带着加快清单的全部改动） | 两次启动前都把机器上的文件和提交里的文件按内容逐个比过：生成器用到的程序和设置全部相同（另租的机器上 181 个文件全部相同）。种子 113、510 两条是整批算完以后用改了一处的生成器接着算完的（见“场里剩不到 4 个粒子的两条”），这处改动的文件哈希值也记在里面 |
| 汇总 | `generate collect`、`generate retake`（24 个进程） | `dataset.npz`：15262 条样本（一步一条）；`dataset_main_clump.npz`：58969 条“主要的团 + 近邻”样本。各用 2 秒 |
| 练习题“先确认能跑通” | `practice.py` 加了总音量以后没有运行过，启动前先在已有的 48 条上跑了一遍 | 跑通：5639 条样本、120 万组旋钮、250.6 秒。只为确认能跑，那份练习题不用于训练，没有留在工程里 |
| 分组统计和图的程序 | 新写了 `worldmodel/model/check_by_tag.py`（把检验结果按样本里存下的标记分组再报一遍）和 `worldmodel/figures/pretrain.py`（检验结果的一张图）；训练用的配置和脚本放在 `models/20261215_pretrain_512/` | 启动前用旧模型（`models/20261209_mix_in/mix_in_seed0`）和已有的 48 条试过：检验、分组统计、画图三个程序都能跑。只是查程序，试出来的数不是结果，没有留在工程里 |

### 这一批的数

清单要报的五个数，和加快清单加的两个：

| | 512 条合计 | 先算完的 53 条 | 后算的 459 条 |
|---|---|---|---|
| 走完 30 步的运行 | 506 | 53 | 453 |
| 被仿真器停下的运行 | 2 | 0 | 2 |
| 减半重算的步 | 1 | 0 | 1 |
| 随机步 / 设计步 / 捞回来的一步 | 7551 / 7407 / 304（49.5 % / 48.5 % / 2.0 %） | 788 / 764 / 38（49.6 % / 48.1 % / 2.4 %） | 6763 / 6643 / 266（49.5 % / 48.6 % / 1.9 %） |
| 核小时 | 75.03 | 23.94 | 51.09 |
| 接着算过的运行 | 2 | 0 | 2 |
| 有一步算满 4 小时被停下 | 0 | 0 | 0 |

- 样本一共 15262 步，是计划的 15360 步的 99.4 %；少的 98 步都在下面 6 条没有走完的运行里。
- 减半重算的那一步是种子 190 的第 10 步，减半一次以后算完。
- 接着算过的 2 条就是种子 113、510（改了生成器以后从存档接着算的）；没有运行是因为机器中断而接着算的。
- 按种子划分：训练 384 条运行（11448 步），验证 64 条（1894 步），测试 64 条（1920 步）。

没有走完 30 步的 6 条：

| 种子 | 起始粒子数 | 怎么结束的 | 留下几步 | 说明 |
|---|---|---|---|---|
| 78 | 989 | 被仿真器停下 | 7 | 第 8 步是一个 0.15 MHz 的随机步，算了 62 分钟、走了 95 个小步以后，接触步的求解器解不出来（`PRETRAIN_CONTACT_UNSOLVED`） |
| 291 | 394 | 被仿真器停下 | 2 | 第 3 步是一个 0.2 MHz 的设计步，算了 23 分钟、走了 195 个小步以后，同样的原因 |
| 260 | 80 | 画面里连着 3 步没有团 | 20 | 生成器的规则（第 36 节） |
| 457 | 491 | 画面里连着 3 步没有团 | 7 | 同上 |
| 113 | 37 | 场里剩不到 4 个粒子 | 19 | 见“场里剩不到 4 个粒子的两条” |
| 510 | 131 | 场里剩不到 4 个粒子 | 27 | 同上 |

被仿真器停下的两条，原因没有查：清单规定不做额外试算。能说的只有三点。两条都停在低音调的一步里；这一批先算完的 53 条里没有出现过这种停机；它和窄名单（第 39 节改动 5）有没有关系，要把同一步开着和关着各算一遍才知道，这没有做。

**清单定的两个停下来的条件，都没有触发：**

1. **被仿真器停下的运行 2 条，没有超过 10 条。**
2. **动作和动作表对得上。** 动作表是 `designed.draw_plan` 事先按种子抽的（只抽表、不仿真）：种子 0–511 共 15360 步，随机步 7563 步（49.2 %）、设计步 7492 步（48.8 %）、捞回来的一步 305 步（2.0 %）。把算出来的 15262 步和动作表里同一个种子、同一步逐个比：15225 步相同；其余 37 步在动作表里是设计步，算出来记成了随机步。这 37 步在 6 条运行里（种子 70、108、257、307、409、427），原因都是同一个：轮到这一步时没有团可以对准（声阱要对着的团已经没有粒子在场，或者画面里没有团），生成器照已有的规则把这一步按随机抽的旋钮算，并记成随机步（`designed.unaimed`，从有设计步起就在生成器里，第 35 节）。所以比例是 49.5 % / 48.5 % / 2.0 %，动作表里同样这些步是 49.2 % / 48.8 % / 2.0 %，差 0.24 个百分点。把它判成“对得上”是自己的判断：差的每一步都有同一个已知的原因，没有哪一步的动作是抽错或者记错的。

### 一批里的两种设置

先算完的 53 条（种子 0–47 和 75、84、226、280、410）是加快清单改动以前的：一条运行 2–64 个小团，联立求解每个小步重新分解，接触步把宽名单全部交给求解器。后算的 459 条是改动以后的：2–24 个小团，联立求解沿用旧分解，接触步用窄名单，粒子间水流用编译的逐对循环，每走完一步存一次档（第 39 节）。两种设置下，同一个种子的大团、旋钮和设计步的抽法、相机、仿真器的物理模型都相同；不同的是小团的个数（小团超过 24 个的画面只在那 53 条里有）和两处数值上的差别（第 39 节）。每条运行实际用的整份配置在它自己的 `RUN.json` 里，哪些运行是哪一种写在 `BATCH_RECORD.json` 里。

### 场里剩不到 4 个粒子的两条，和生成器的一处改动

- **发生了什么。** 种子 113 算到第 20 步、种子 510 算到第 28 步时，程序报错停下，没有写出结果。这不是仿真器的停止规则，是程序本身出错。
- **原因。** 粒子陆续从有壁那一段的尽头离场，场里只剩 3 个：种子 113 在那一步里是 6 → 5 → 3，种子 510 是 14 个陆续离场直到剩 3 个。仿真器算团的形状至少要 4 个粒子，少于 4 个就报错（`microbubble/analysis.py` 的 `geometry`）。生成器原来只在“粒子全部离场”和“画面里连着 3 步没有团”时提前结束一条运行，“只剩 1–3 个”没有处理。这个缺口在加快清单的改动以前就有；自己的判断是小团改成 2–24 个以后粒子少的运行多了，才第一次碰到。
- **怎么处理的。** 问过用户，用户定了：整批算完以后改生成器，把这两条接着算完。改的是 `worldmodel/datagen/generate.py`：场里剩不到 4 个粒子时不再交给仿真器，这条运行提前结束（`RUN.json` 的 `simulation.ended` = `too_few_particles`），没算完的那一步不要，前面算完的整步照常取样本。整批算完以后才把改过的文件放到机器上，所以其余 510 条用的都是提交 `33d1290` 的生成器。
- **结果。** 两条都从存档接着算完，各用几秒：种子 113 留下 19 步，种子 510 留下 27 步，都记成 `too_few_particles`；然后 `collect`、`retake` 重做了一遍。这条规则只在场里剩 1–3 个粒子时起作用，以前的程序在这种情况下报错，所以别的运行算出来的结果不受它影响。出错时写下的两份记录留在 `data/20261215_run_logs/pretrain_new_machine/`（`run_113_ERROR.txt`、`run_510_ERROR.txt`）。

### 服务器断了，换了机器

- 原来的服务器开算 3 小时后（12-15 02:17 UTC 前后）登不上了，和 12-12、12-13 的四次是同一种情况，之后没有恢复。断开以前笔记本每 20 分钟把算完的运行拉回来一次，所以那时算完的 53 条（复用的 48 条和新算完的 5 条）都在笔记本上。断开时正在算的 15 条是粒子最多的那些；那时一条运行被打断后只能从第 1 步重算，它们已经算的部分作废，约 34 核小时（自己的估算：15 个核 × 3 小时，减去算完的 5 条用的 11.9 核小时）。
- 用户另找了两台机器。头一台硬盘只有 16 GB，装了运行环境以后用户叫停。第二台（显卡 RTX 4090；处理器有 8 个快核、16 个慢核；内存 125 GB）装好了运行环境：Python 和 29 个包的版本同笔记本；在它的显卡上给种子 75 重抽随机步的旋钮，和旧服务器存下的逐个相同。用户交代了两条：开始计算前先向他确认；不必在新机器上重算一条运行来对照。
- 启动之前按用户的“加快预训练数据生成的改动清单”改了六处并逐项对照（第 39 节）。用户看过对照的结果以后定了：先把改动同步到 GitHub，再按改过的设置启动其余 459 条。

### 这一批有多大

种子 48–511 的 464 条新运行，按起始状态里泡的总数分。左边一列是这一批开算时的抽法（一条运行 2–64 个小团），原来的服务器上算完的 5 条（种子 75、84、226、280、410）是这样抽的；右边一列是改成 2–24 个小团以后的抽法（第 39 节改动 1），后算的 459 条按它抽：

| 泡的总数 | 运行数，小团 2–64 个 | 运行数，小团 2–24 个 |
|---|---|---|
| 30000 以上 | 2 | 0 |
| 20000–30000 | 8 | 0 |
| 12800–20000 | 35 | 7 |
| 6400–12800 | 103 | 90 |
| 2400–6400 | 154 | 176 |
| 2400 以下 | 162 | 191 |

同一个种子抽到的大团个数和每个大团的泡数，两种抽法下相同。算完的 512 条里，一条运行的泡数中位数是 3286 个，最大的是种子 410（25220 个泡、1574 个粒子，先算完的 53 条里的）；后算的 459 条里最大的是种子 132（17471 个泡、1090 个粒子）。粒子 400 个以上的运行有 110 条。有粒子从尽头离场的运行 285 条，离场的粒子占全部粒子的 14 %。

### 用时

**总数。** 512 条一共 75.0 核小时：先算完的 53 条 23.9，后算的 459 条 51.1。后算的 459 条在 24 个核上从启动到算完 2 小时 24 分钟。

**估算和实际。** 第 37 节末尾写的“512 条 × 30 步约 128 核小时”是照那 48 条的平均数估的，估低了：那 48 条里最大的一条是 18869 个泡，而这 512 条按当时的抽法有 10 条超过 20000 个泡，最大的 42744 个。照 48 条里泡数超过 2400 的 27 条拟合（用时的秒数 ≈ e^(−11.26) × 泡数^2.06；更小的运行取中位数 55 秒），当时的 464 条新运行约 178 核小时，最大的一条自己估要一天以上。小团改成 2–24 个以后，同一个式子给后算的 459 条约 67 核小时；实际用了 51.1 核小时。按泡数分开看，和这个式子比：

| 泡的总数（后算的、走完 30 步的运行） | 运行数 | 一条运行用时的中位数 | 实际 ÷ 式子（中位数） |
|---|---|---|---|
| 2400 以下 | 188 | 2.0 分钟（最长 3.6 分钟） | 2.18 |
| 2400–6400 | 175 | 6.9 分钟（最长 26.5 分钟） | 1.15 |
| 6400–12800 | 87 | 11.8 分钟（最长 32.4 分钟） | 0.42 |
| 12800–20000 | 3 | 31.7 分钟（最长 78.8 分钟） | 0.38 |

这张表不能当成“改动让程序快了多少”：式子是在原来的服务器上、照改动以前的程序拟合的；小的运行在慢核上算，大的运行在快核上算；改动和换机器的效果混在一起。没有拿同一条运行在同一台机器上做改动以前和以后的对照（用户说过不必重算已有的运行）。各处改动单独量出来的数在第 39 节。

最大的一条（种子 132，1090 个粒子）用了 78.8 分钟，走完了 30 步。最慢的一步是种子 78 被停下的那一步（62 分钟）；走完的步里最慢的是种子 132 的第 3 步（2.0 MHz，27 分钟），其次是几个 0.15–0.2 MHz 的步（19–21 分钟，400–500 个粒子的运行）。超过 30 分钟的步只有种子 78 的那一步。

**用时花在哪里。** 用户 12-15 问过造样本的计算卡在哪里。下面的数来自各条运行自己记下的用时（`RUN.json`），没有另跑仿真。左列是先算完的 53 条（改动以前，原来的服务器），右列是后算的 459 条（改动以后，另租的机器）：

| 部分 | 先算完的 53 条 | 后算的 459 条 |
|---|---|---|
| 仿真 | 98.3 % | 89.7 % |
| 画相机画面、跟踪、出样本 | 1.2 % | 7.6 % |
| 准备起始状态 | 0.5 % | 2.7 % |

仿真里一个小步再拆开（每个小步的平均用时，括号里是占这个小步的几成）：

| 小步里的部分 | 先算完的 53 条 | 后算的 459 条 | 后算的里粒子 400 个以上的 92 条 | 它在做什么 |
|---|---|---|---|---|
| 整个小步 | 265.4 毫秒 | 59.0 毫秒 | 135.5 毫秒 | |
| 接触步 | 139.5 毫秒（52.6 %） | 21.8 毫秒（36.9 %） | 55.9 毫秒（41.2 %） | 按受力挪粒子，同时保证粒子不互相穿进对方 |
| 泡之间互相影响的联立求解 | 61.1 毫秒（23.0 %） | 11.4 毫秒（19.4 %） | 33.9 毫秒（25.0 %） | 解一个大方程组 |
| 　其中检查方程组是否接近解不出来 | 40.0 毫秒（15.1 %） | 1.0 毫秒（1.7 %） | 3.5 毫秒（2.6 %） | |
| 　其中分解方程组 | 16.4 毫秒（6.2 %） | 0.3 毫秒（0.4 %） | 0.8 毫秒（0.6 %） | |
| 粒子间水流的相互影响等 | 30.2 毫秒（11.4 %） | 4.9 毫秒（8.3 %） | 6.1 毫秒（4.5 %） | 算力的那一段里没有单独计时的部分 |
| 泡的振动 | 14.9 毫秒（5.6 %） | 13.7 毫秒（23.1 %） | 23.5 毫秒（17.3 %） | |
| 泡间声力 | 14.0 毫秒（5.3 %） | 4.0 毫秒（6.7 %） | 11.0 毫秒（8.1 %） | |
| 声音地图（显卡上算） | 1.4 毫秒（0.5 %） | 1.6 毫秒（2.7 %） | 1.9 毫秒（1.4 %） | |
| 其余 | 4.3 毫秒（1.6 %） | 1.7 毫秒（2.9 %） | 3.3 毫秒（2.4 %） | |

几列之间同样不能直接算倍数：先算完的 53 条里新算的 5 条都是 1100–1574 个粒子的大运行，后算的 459 条大多是小运行，机器也不同。能读出来的是份额怎么变了：“检查”和“分解”从合起来两成多降到两三个百分点（联立求解的 254 万次里重新分解的只占 8 %，其余沿用旧分解）；接触步仍然是最大的一块；泡的振动那一段的份额涨到两成上下，它没有改过，是别的部分变短以后显出来的。接触步的名单：每个小步平均宽名单 3267 对，交给求解器 770 对，真正顶着的 327 对；273 万个小步里补名单 35845 轮。

把用时放大的三样东西，先算完的 53 条里是这样的，后算的 459 条里仍然看得到：

- **粒子数。** 先算完的 53 条里，一个小步的用时大约按粒子数的平方涨（指数 2.0；联立求解那一部分 2.6，接触步 1.8），最大的 10 条占了 77 % 的用时。后算的 459 条里，粒子 400 个以上的 92 条占了 42 % 的用时。
- **低音调。** 先算完的 53 条里 1 MHz 以下的步占步数的 21 %，占用时的 48 %；后算的 459 条里占步数的 23 %，占仿真用时的 37 %。慢在接触步上，被仿真器停下的两条也都停在 0.15–0.2 MHz 的步里。为什么慢，自己的判断：低音调的步把团推散，一大批粒子同时互相顶着，接触步要反复算很多轮。这一点没有实测：每个小步各部分的用时只留了整条运行的平均数。
- **一条运行只用一个核，而且一步接一步。** 核再多也只能多开几条运行，不能让某一条更快，所以整批什么时候算完由最慢的那几条决定：这一次最后算完的是种子 293（414 个粒子，在一个慢核上算了 32 分钟）。

启动后头一个小时算完 298 条；那时取的各部分用时和头几条大运行的“检查”“分解”用时见第 39 节改动 3 一行，原始输出在 `data/20261215_run_logs/pretrain_new_machine/first_hour.txt`。

### 训练

| 清单的哪一条 | 做了什么 | 结果 |
|---|---|---|
| 只训练一个模型 | 配置是 `configs/model_mix_in.json` 的拷贝（`models/20261215_pretrain_512/configs/mix_in_seed0.json`），随机种子 0。两份逐项比过，只有练习题文件的路径不同，网络和训练参数都没有改 | 网络 108 万个参数。在笔记本上用处理器算（12 个线程），一共 55 分钟：先只做练习题 8 万次（16 分钟），再把训练样本过 60 遍。验证误差最小的是第 18 遍，留下的是那一遍的网络；之后训练误差还在降，验证误差没有再降 |
| 练习题按新样本重新出 | `worldmodel.datagen.practice` 在这一批上运行 | 120 万道题，248 秒（`data/20261215_practice_pretrain_512/`） |
| 划分照旧按种子 | 除以 8 余 6 的运行验证，余 7 的运行测试 | 训练 384 条运行、44043 条样本；验证 64 条、7486 条；测试 64 条、7440 条。这里的样本是“主要的团 + 近邻”的样本：一步里面积最大的几个团（最多 4 个）各当一次主要的团 |

### 检验

在测试运行上（64 条运行、7440 条样本）用 `model.check` 检验。对照是“猜它不动”：把之前的团原样当作答案。括号里是把测试运行整条重抽得到的 95 % 范围。“模型 − 不动”是负的 = 模型更准（个数答对的样本那一行反过来，正的才是模型更准）。

| | 模型 | 猜它不动 | 模型 − 不动 |
|---|---|---|---|
| 一对团差多少（七项相加，越小越好） | 1.79 | 2.09 | −0.30（−0.35 到 −0.26） |
| 位置差的中位数 | 18.5 微米 | 22.8 微米 | −4.4 微米（−5.9 到 −3.4） |
| 团的个数答对的样本 | 80.4 % | 87.9 % | −7.5 个百分点（−9.0 到 −6.0） |
| 每条样本漏答的团 | 0.21 个 | 0.12 个 | +0.08（+0.06 到 +0.10） |
| 每条样本多答的团 | 0.04 个 | 0.04 个 | 0.00（−0.01 到 +0.01） |
| 连着两步：一对团差多少 | 2.64 | 3.13 | −0.49（−0.58 到 −0.41） |
| 连着两步：位置差的中位数 | 35.3 微米 | 44.7 微米 | −9.4 微米（−12.0 到 −6.9） |

- **团在哪里、多大，模型比“猜它不动”准。** “一对团差多少”少 14 %，位置差的中位数少 19 %，连着两步时差得更开。随机步（3881 条样本）和设计步（含捞回来的一步，3559 条）都是这样：“差多少”分别是 1.81 对 2.15、1.76 对 2.02。
- **团有几个，模型不如“猜它不动”。** 个数答对的样本少 7.5 个百分点，原因是漏答：模型每条样本平均漏掉 0.21 个团，“猜它不动”是 0.12 个。真实里一步以后团变多了的样本占 7.8 %，模型说会变多的只有 2.2 %，真变多的里面说中 16 %，误报 1.0 %。
- **团往哪边挪，方向对了四成，挪多远说得太小。** 方向对了几成（1 = 全对，0 = 瞎猜）：0.41（0.38 到 0.44）；按音调分，0.3 MHz 以下 0.57，0.35–0.95 MHz 0.51，1 MHz 以上 0.38。团真实挪动的中位数是 17.7 微米，模型答的是 3.6 微米。练习题（这个位置的声音朝哪边变大）的方向：0.56，1 MHz 以下 0.83–0.85，1 MHz 以上 0.46。

**按存下的标记分组（清单第 10 条；只是把同一批测试样本分开统计，没有新跑仿真；`model.check_by_tag`）：**

a. 主要的团一步挪了 150 微米以上或者找不到了的样本，和其余样本：

| | 样本数 | 一对团差多少：模型 / 不动 | 模型 − 不动 | 位置差的中位数：模型 / 不动 |
|---|---|---|---|---|
| 挪了 150 微米以上或找不到 | 1031（挪得远 717，找不到 314） | 7.83 / 9.37 | −1.55（−1.94 到 −1.14） | 171 / 226 微米 |
| 其余 | 6409 | 1.35 / 1.56 | −0.21（−0.25 到 −0.18） | 16.4 / 20.1 微米 |

两组里模型都比“猜它不动”准，挪得远的那一组差得更多，但那一组的位置差本身仍然很大（171 微米）。主要的团找不到了的 314 条里，模型也答“没有了”的占 58 %。

b. 高音调的设计段里、声阱对着的团正好是主要的团的样本（495 条；去掉主要的团找不到的 2 条和配不上答案的 29 条，剩 464 条，来自 40 条运行）：一步里长宽比变成原来的几倍。

| | 真实的（中位数） | 模型答的（中位数） |
|---|---|---|
| 全部 464 条 | 1.013（1.005 到 1.020） | 0.988（0.987 到 0.989） |
| 线形声阱（147 条） | 1.021 | 0.988 |
| 转过去的线形声阱（155 条） | 1.021 | 0.987 |
| 点形声阱（162 条） | 0.994 | 0.989 |

**模型没有学到声阱把团压长了多少。** 不管是哪种声阱，模型答的都是“略微变圆”（0.988 倍上下）；真实的是线形声阱一步压长约 2 %，点形声阱略微变圆。变长还是变圆，模型说对的占 46 %（40 % 到 52 %），和瞎猜分不开；模型答的和真实的按大小排的相关是 0.20（0.06 到 0.30）；长宽比的误差模型是 0.052，“猜它不动”是 0.049（取对数以后的差，中位数），模型不比“猜它不动”准。真实的变化本身就小：一步 1–2 %。

c. 随机步按总音量分四档：

| 总音量 | 样本数 | 一对团差多少：模型 / 不动 | 模型 − 不动 | 位置差的中位数：模型 / 不动 |
|---|---|---|---|---|
| 1 | 1972 | 2.75 / 3.31 | −0.56（−0.68 到 −0.45） | 35.2 / 48.7 微米 |
| 0.46–1 | 580 | 1.99 / 2.33 | −0.34（−0.50 到 −0.20） | 20.1 / 27.3 微米 |
| 0.22–0.46 | 651 | 0.81 / 0.94 | −0.13（−0.16 到 −0.10） | 4.9 / 5.9 微米 |
| 0.1–0.22 | 678 | 0.48 / 0.50 | −0.02（−0.03 到 −0.01） | 1.4 / 1.7 微米 |

总音量越小团动得越少，四档里模型都比“猜它不动”准一点，差距跟着总音量变小：最响的一档少 0.56，最轻的一档少 0.02。

**图：** `figures/20261215_pretrain/fig_pretrain_check.png`（PDF 同名）。a：“一对团差多少”，全部、随机步、设计步；b：分组 a 的位置差；c：分组 b，每个点一条样本，横轴真实的、纵轴模型答的；d：分组 c。蓝 = 模型，灰 = “猜它不动”，竖线 = 95 % 范围。图上的数在 `figures/20261215_pretrain/PRETRAIN_CHECK.json`。

### 测试运行的例子动画

为了直接看模型在测试运行上答成什么样，挑了六条测试运行各做一个动图（`worldmodel/figures/test_cases.py`，在笔记本上做；每个 39 秒：30 步，每步 13 拍，每秒 10 拍，每一步的开头和结尾各停一下。这是当时的放法；程序 2026-12-16 改成了连着放，这一节的六个文件没有重做，见第 41 节）。只是把已有的运行和 `PREDICTIONS.npz` 里已有的答案画出来，没有新跑仿真，也没有重新训练。模型每一步都从相机看到的真实状态出发，只往后答一步（和检验时一样）。动图一路跟着起始画面里最大的团；它跟不上了（这一步以后找不到了，或者不在这一步交给模型的团里）就改跟当时画面里最大的团。

每个动图四块：

- **a 整幅相机画面的范围。** 底色 = 这一步的声压幅值（千帕；只画通道里面，算在粒子起始那一层高度上；和生成器用的是同一个算法：核对的 6 步里，画面里的最大值和生成器记下的竖通道最大声压最多差 0.02 千帕）。圆点 = 仿真器里的粒子（蓝 = 这一步开始时在跟着的团里的，浅蓝 = 在这一步交给模型的三个近邻里的，灰 = 别的）。细实线 = 跟踪程序在相机画面里描出的每个团的轮廓；虚线 = 跟着的团这一步开始时的轮廓，也就是“猜它不动”的答案；橙色椭圆 = 模型在这一步开始时答的“这一步结束时这个团变成的团”（粗 = 跟着的团的，细 = 这一步交给模型的别的团各自的）；十字 = 设计步的声阱对着的地方；黑方框 = b 画的那一块。图例、比例尺、时刻都放在通道侧壁外面的两条空白里。
- **b 方框里的画面放大。** 方框每一步开始时挪到跟着的团那里；团走得远的那一步方框变大，b 下面的比例尺跟着变。
- **c 这一步的旋钮。** 16 片喇叭的小表盘（指针长短 = 强弱，方向 = 先后，灰圈 = 关着），中间是音调和竖通道里最大的声压；上面是底色的色标，下面写第几步、这一步是哪一类动作。
- **d 四条曲线，竖线 = 现在放到哪里。** 音调（上沿的色条 = 每一步是哪一类动作）；位置差（对数纵轴）：这一步结束时，模型答的团的中心、“猜它不动”各自离相机看到的团的中心多远；面积、长宽比：蓝线 = 相机看到的，橙点 = 模型答的这一步结束时的值。

**怎么挑的。** 在 64 条测试运行里按规则挑，挑的时候不看模型答得好不好，一条运行只挑一次（规则写在程序开头，挑的结果和每一步的数在 `TEST_CASES.json`）。“位置差”两列都是中位数，单位微米，写成“模型 / 猜它不动”：

| 种子 | 挑它的规则 | 粒子数 | 30 步里各类动作 | 跟着的团的位置差 | 模型更近的步数 | 这条运行全部测试样本的位置差 |
|---|---|---|---|---|---|---|
| 415 | 全是随机步、跟着的团 30 步都跟得上的 5 条里，它每步挪得最远（中位数 53 微米） | 249 | 随机 30 | 26.4 / 53.0 | 30 步里 26 步 | 10.7 / 22.5 |
| 447 | 同样这些运行里，它裂开、有近邻混进来的次数最多（17 次） | 495 | 随机 30 | 10.1 / 10.2 | 30 步里 15 步 | 12.3 / 14.2 |
| 359 | 高音调的线形声阱对着跟着的团的步数最多（10 步） | 239 | 随机 4、线形 13、转过去的线形 12、捞回来的一步 1 | 4.7 / 4.7 | 30 步里 17 步 | 16.6 / 21.8 |
| 7 | 高音调的转过去的线形声阱对着跟着的团的步数最多（9 步；359 也是 10 步，已经挑过） | 116 | 线形 4、转过去的线形 24、点形 2 | 13.7 / 18.0 | 30 步里 24 步 | 16.9 / 20.9 |
| 191 | 高音调的点形声阱对着跟着的团的步数最多（11 步） | 274 | 线形 3、转过去的线形 12、点形 15 | 21.7 / 16.7 | 30 步里 15 步 | 20.4 / 20.7 |
| 87 | 团挪得最远的一条：全部测试样本上“猜它不动”的位置差中位数最大（55 微米） | 503 | 线形 2、转过去的线形 15、点形 13 | 45.8 / 48.1（能比的 21 步） | 21 步里 12 步 | 26.0 / 29.3 |

“跟着的团的位置差”是动图 d 里画的那个量：模型答的团里面积最大的那个的中心、这一步开始时的中心，各自离相机在这一步结束时看到的团的中心多远。最后一列和上面“检验”的表是同一种算法（两种答法都配上了的那些团）。

**这六条里能直接看到的**（都是这六条运行的数，不是新的检验）：

- **低音调的步团挪得远，两种答法差得都多，模型差得少一些。** 种子 415：1 MHz 以下的 13 步，位置差中位数是模型 56.9 微米、“猜它不动”159.9 微米；1 MHz 及以上的 17 步是 10.4 和 17.5 微米。种子 87：1 MHz 以下的 11 步是 354 和 614 微米，1 MHz 及以上是 27.0 和 27.4 微米。
- **高音调的声阱一步一步把团压长，模型每一步答的都偏短。** 种子 359 的第 4–13 步（转过去的线形声阱连着 10 步），相机看到的长宽比从 1.11 升到 2.32；这 10 步模型答的长宽比每一步都比相机看到的小（比如第 7 步：这一步开始时 1.45，结束时相机看到 1.84，模型答 1.44），都贴着这一步开始时的值。这和上面分组 b 的结论是同一件事：模型没有学到声阱把团压长了多少。
- **点形声阱的那一条里模型不比“猜它不动”准。** 种子 191 跟着的团的位置差是模型 21.7 微米、“猜它不动”16.7 微米，30 步里模型更近的是 15 步。
- **模型有时把团答到通道侧壁外面。** 种子 447 的第 3 步（0.6 MHz），模型答的两个团的中心在侧壁外面 92 和 158 微米（后一个已经出了相机画面）。全部测试样本里，把握过半的 6817 个答案里有 93 个（1.4 %）伸到侧壁外面 20 微米以上。真实的团不可能在那里；检验的各项总数没有把这一类错单独列出来。六条例子里有椭圆越过侧壁的一共 23 步：种子 447 有 12 步（最多伸出去 171 微米），种子 87 有 5 步（最多 55 微米），种子 415 有 5 步（最多 8 微米），种子 359 有 1 步（1.5 微米）。这样的椭圆在 a 里只画通道里面的部分，在 b 里照画；哪几步有，记在 `TEST_CASES.json` 的 `labels` 里。
- **团挪得最远的那一条里，跟着的团 5 次找不到，模型 8 步没有答案。** 种子 87 的第 11、13、24、25、30 步以后跟着的团找不到了（之后改跟当时画面里最大的团）；第 9、11、14、15、18、24、25、30 步模型对跟着的团没有把握过半的答案，也就是答“没有了”。

**读这些动图要知道的：** 六条是按规则挑的例子，不代表全部测试运行，全部测试样本的数在上面“检验”的表里；曲线只画跟着的那一个团，别的团只在 a 里画了答案的椭圆；底色只算在一层高度上，颜色的上端是 30 千帕（生成器里竖通道最大声压的上限）。

### 读这些数要知道的几件事

- **只有一个模型、一个随机种子。** 清单定的就是这样。第 13–16 节看到过不同随机种子之间的差别，所以上面的数里哪些是这一次训练碰巧的，分不出来；95 % 范围只反映测试运行抽得不同会差多少。
- **不能和第 13–16 节的数直接比。** 那几节的模型是在 12-08 的样本上训练和检验的，那批样本里团一步挪动的中位数是 2 微米；这一批是 17.7 微米，随机步、设计步、总音量、粒子离场都是后来加的。两批数据难易不同。
- **一批里有两种设置**（上面“一批里的两种设置”）。训练、验证、测试三部分里都有先算完的 53 条里的运行，没有把它们分开检验。
- **这一批是不是够用，这一节没有回答。** 清单只要求和“猜它不动”对照和三种分组。模型没有学到声阱把团压长了多少（分组 b），是数据的问题（一步的变化只有 1–2 %，和别的变化混在一起）还是模型的问题，这一节没有查。第 40 节把团所在位置的声场用公式算好交给模型以后，团往哪边挪学到了，压长了多少仍然没有学到。

### 没有做的

- 被仿真器停下的两条运行（种子 78、291）的原因没有查；它们和窄名单有没有关系没有查。
- 没有拿同一条运行在同一台机器上做加快清单改动以前和以后的用时对照。
- 没有训练别的模型或别的随机种子，没有换网络或训练参数，没有把新模型接到规划程序上重测。
- 没有用旧模型在新数据上检验，也没有用新模型在旧数据上检验。
- 没有做清单以外的验证、扫描或补充试算。
- 仿真器工程的改动（加快清单改的四个文件）没有提交到它自己的 git 记录；同步到 GitHub 的是它的工作目录现在的样子。

### 文件在哪里

- `data/20261215_pretrain_512/`：`BATCH_RECORD.json`（这一批的说明、两种设置各是哪些运行、提交号）；`DATASET.json`、`dataset.npz`（一步一条样本）；`DATASET_MAIN_CLUMP.json`、`dataset_main_clump.npz`（“主要的团 + 近邻”的样本）；`runs/` 里 512 个运行文件夹（复用的 48 个和 `data/20261214_round3_batch/runs/` 里的逐字节相同）。
- `data/20261215_run_scripts/`：`pretrain_batch.sh`（原来的服务器上的启动脚本）、`pretrain_batch_two_streams.sh`（另租的机器上的启动脚本）、`pretrain_order.py`（启动顺序）、`pretrain_record.json`（拷成 `BATCH_RECORD.json` 的那份记录）、`pretrain_first_hour.py`（启动后头一个小时的数）。
- `data/20261215_run_logs/pretrain_server/`：原来的服务器上的日志到最后一次拉回时的样子。`data/20261215_run_logs/pretrain_new_machine/`：另租的机器上的日志：`pretrain_batch.log`、`order.txt`（启动顺序和泡数）、`runs/run_<种子>.log`（459 条运行各一份）、`first_hour.txt`、两份出错记录。日志里那台机器的用户名换成了 `USER`。
- `data/20261215_practice_pretrain_512/`：练习题（`practice.npz` 177 MB，能重算，不放进 GitHub 仓库；`PRACTICE.json` 是它的说明）。
- `models/20261215_pretrain_512/`：`configs/mix_in_seed0.json`、`run_training.sh`（出练习题 → 训练 → 检验 → 分组统计，在笔记本上跑）、`logs/`（四步各一份日志）、`mix_in_seed0/`（`model.pt`、`TRAINING.json`、`CHECK.json`、`CHECK_BY_TAG.json`、`CHECK_BY_TAG.npz`、`PREDICTIONS.npz`）。训练放在笔记本上，是因为两台机器的运行环境里都没有装 PyTorch。
- `figures/20261215_pretrain/`：`fig_pretrain_check`（PNG、PDF）、`PRETRAIN_CHECK.json`；画图的程序是 `worldmodel/figures/pretrain.py`。
- `figures/20261215_test_cases/`：六个例子动画 `test_case_run_<种子>.mp4`（种子 415、447、359、7、191、87；各有最后一刻的 PNG、PDF）、`TEST_CASES.json`（挑的规则、每条运行每一步的数）；画图的程序是 `worldmodel/figures/test_cases.py`。
- 仿真器每一步的原始输出（`parts/`，约 3.5 GB）只在另租的机器上，没有拉回来；每条运行的起始状态、粒子位置、跟踪结果、样本、旋钮和记录都在笔记本上。
- 同步到 GitHub（`OZAKI39/trial_shape_change`，`tools/sync_to_github.py`）时，这一批每条运行带它的记录、旋钮和样本（`RUN.json`、`knobs.npz`、`samples.npz`），起始状态、粒子位置和跟踪结果不带。两处例外：复用的 48 条的这些文件在 `data/20261214_round3_batch/` 里本来就带着；例子动画画的六条测试运行（种子 7、87、191、359、415、447）这三样也带（约 5 MB），`worldmodel/figures/test_cases.py` 要读。模型的答案 `PREDICTIONS.npz`（13 MB）和别的模型的一样不带：用 `worldmodel.model.check` 由带着的模型参数和样本能重算（要装 PyTorch），重做例子动画之前先跑它。

## 39. 加快预训练数据生成的改动清单：小团的个数、断了接着算、仿真器的三处提速、分两路启动（2026-12-15；对照在另租的机器上跑）

**这一节做什么。** 第 38 节的那一批算到 53 条时断了，剩下的 459 条要在另租的机器上算。启动之前，用户 12-15 给了一份“加快预训练数据生成的改动清单”（六处改动，各有过关条件），要求照它在这台机器上实现、对照，并出图和动画。清单的规矩：只做它那张对照表里的验证；除它列的以外，仿真器、生成器、模型的设置都不改；已经算完的 53 条不重算；停下来报告的两个条件、数据算完以后的训练和检验照第 38 节的任务清单不变。

**现在到了哪一步。** 六处改动都写好了，对照表里能在启动前做的都做了，结果在下面。改好的程序和设置已经放到这台机器上（改过的 7 个文件和笔记本上的按内容的哈希值逐个相同）。结果连同下面两处要用户拿主意的地方（小团 2–24 个是清单里“等确认”的建议值；窄名单的对照有保留）报给了用户，用户 12-15 定了：先同步到 GitHub，再按现在的设置启动。这一批 12-15 12:36 UTC 启动，15:00 UTC 算完。整批的数在第 38 节；清单定的“启动以后看”的几项在下面的表里。

叫法：**小步** = 仿真器往前走的一小格时间（0.51 毫秒；一步旋钮是 200 个小步）。**接触步** = 一个小步里“按受力挪粒子，同时保证粒子不互相穿进对方”的那一段。**候选对** = 这一小步里可能碰到一起的两个粒子（或一个粒子和一面壁）。**宽名单** = 按“全场最快的粒子这一小步能走多远”列出来的全部候选对。**窄名单** = 按每一对自己的两个粒子能互相靠近多少，从宽名单里挑出来交给求解器的那些对。**求解器** = 接触步里解“每个粒子最后挪多少”的那段程序。**联立求解** = 解“每个泡的振动都受别的泡影响”的那个大方程组。**存档** = 每走完一步，把接着算要用的东西写到硬盘上。**快核 / 慢核** = 这台机器的处理器里有两种核，8 个快的、16 个慢的。别的叫法同第 35–38 节。

图：`figures/20261215_accel/fig_accel_checks.png`（a–f 六格，下面各处会说到哪一格）；动画：`figures/20261215_accel/accel_resume_seed64.mp4`（改动 2）、`figures/20261215_accel/accel_candidates_seed36_step04.mp4`（改动 5）。

### 六处改动和对照的结果

| 改动 | 改了什么 | 清单定的过关条件 | 结果 |
|---|---|---|---|
| 1 小团的个数 | `configs/generator.json` 的 `start.small_clump_count` 由 2–64 改成 2–24。清单写的是“建议值，等确认”，这里照建议值做了，用户看过以后同意按它启动 | 没算的 464 个种子重抽：最大的一条不超过 17471 个泡，没有超过 20000 个泡的，每个种子的大团泡数和以前相同 | **已通过。** 最大 17471 个泡（种子 132；以前 42744），超过 20000 的 0 条（以前 10 条），464 个种子的大团泡数全部相同（图 a）。一条运行里团的个数：中位数 10 个（以前 14），九成的运行不超过 21 个（以前 46） |
| 2 断了接着算 | `worldmodel/datagen/generate.py`：每走完一步存一次档；成批跑时留着有存档的半截运行，从存下的那一步接着算 | 同一条小运行算两遍：一遍不打断，一遍中途杀两次（一次在随机步里，一次在一段设计步的中间）；样本、旋钮、粒子位置逐个数相同 | **已通过。** 种子 64（123 个粒子，30 步）：在第 7 步（一段 11 步的设计段的第 5 步）和第 21 步（随机步）正在算时各杀一次。`samples.npz`（24 个数组）、`knobs.npz`（36 个）、`trajectory.npz`（3 个）、`objects.npz`（21 个）全部逐个数相同（图 b、动画）；接着算了 2 次，记在 `RUN.json`；跑完以后存档已删掉；30 次存档一共 0.21 秒（整条运行 52 秒） |
| 3 联立求解沿用旧分解 | `configs/generator.json` 的 `simulation` 里打开仿真器 12-13 就有的开关 `coupling_reuse`（第 33 节），三个数照清单 | 清单规定不另做对照；启动以后看头几条大运行的记数，和“检查”“分解”两项每个小步的用时（对照种子 75、84：检查 417–460 毫秒，分解约 150 毫秒） | **已打开，没有单独对照（照清单）；启动后看过。** 头一个小时里算完的最大的 8 条运行（653–916 个粒子）：每条解 5369–5549 次，其中重新分解 451–631 次（8–12 %），每次解迭代 10–13 轮；“检查”每个小步 6.8–19.4 毫秒，“分解” 1.4–3.4 毫秒；联立求解整体 58–118 毫秒（种子 75、84 是 601–646 毫秒），现在主要的用时是迭代修正本身。和种子 75、84 不是同样条件的对照：那两条有 1280、1332 个粒子，在原来的服务器上算。后算的 459 条合起来，254 万次求解里重新分解的占 8 % |
| 4 粒子间水流的求和 | 仿真器 `microbubble/hydrodynamics.py`：由全部粒子受的力算每个粒子被带着走多快，原来要建几张“粒子数 × 粒子数”的大表，改成编译过的逐对循环；哪些粒子粘成一块，改成只查离得近的对 | 取一个存下的状态加随机的力，旧、新两种算法各算一遍（分块、转动、壁、壁的修正都开着）：最大相对差不超过 1 × 10⁻¹²；报两边的用时 | **已通过。** 种子 84 的起始状态（1332 个粒子，壁的强弱 0.48）：最大的差 ÷ 最大的值 = 2.4 × 10⁻¹⁵；一次调用 100.4 毫秒 → 15.7 毫秒，快 6.4 倍（一个快核，各 20 次取中位数；图 c） |
| 5 接触步的窄名单 | 仿真器 `native/contact_step.cpp` 等：新的运行开关 `contact_candidates = relative`，只把窄名单交给求解器，宽名单留着查漏 | 开关关着时和以前逐位相同；一个平稳的高音调步：团的位移相差不超过 1 %；两个猛的低音调步：差别不大于“声源幅值乘 1.000001”的对照；检查都通过；没有“接触落在候选对以外”的停机 | 见下一小节。**前两条已通过；第三条按清单的比法通过，但对照只有一遍，有一处要说明；“检查都通过”这一条开不开都不成立。** 开关打开了（把 `configs/generator.json` 里这一行删掉就是关，别的几处不受影响）；保留的地方报给了用户，用户同意按现在的设置启动 |
| 6 分两路启动 | `data/20261215_run_scripts/pretrain_batch_two_streams.sh`：泡最多的运行放在 8 个快核上（同时 8 条，从顺序表的头往后取），其余放在 16 个慢核上（同时 16 条，从表尾往前取）；每条运行一个进程、一份日志；每一步最多算 4 小时的限制不改 | 启动以后看：最大的运行在快核上，24 个核都在用 | **已通过。** 启动后 2 分钟看：24 个进程各占满一个核；泡最多的 8 条（种子 132、78、428、471、438、355、140、311）在快核上，16 条小运行在慢核上。启动前做过一次空跑（把仿真换成什么都不算的替身）：459 个种子各被取走一次，快核一路从泡最多的取，慢核一路从泡最少的取，算完的 5 条没有被碰，上一次留下的占位被清掉 |

### 改动 5 的对照

**为什么慢、能省多少（用存下的记录先看）。** 两个低音调的步里，宽名单比真正顶着的对多几十倍，接触步的用时几乎全花在求解器上，而且名单越长越慢：

| | 宽名单（每个小步的中位数） | 真正顶着的对 | 接触步每个小步 | 其中求解器 | 用时和名单长短的秩相关 |
|---|---|---|---|---|---|
| 种子 36 第 5 步（0.30 MHz，334 个粒子） | 18008 对 | 725 对 | 252 毫秒 | 250 毫秒 | 0.89 |
| 种子 43 第 2 步（0.50 MHz，278 个粒子） | 24383 对 | 506 对 | 183 毫秒 | 182 毫秒 | 0.91 |

**怎么改的。** 宽名单照旧建，各项检查照旧在它上面做。交给求解器的只有窄名单：一对粒子此刻的间隙，不超过“这一小步里它们两个不管接触时互相靠近的距离，再加半个粒子半径”的，才交出去。解完以后把宽名单里没交出去的对查一遍：有哪一对被压进去超过 1 × 10⁻¹⁰ 米，就补进名单重解；补 3 轮还有，就把整份宽名单交出去（也就是不开时的算法）。接触步解的问题只有一个解，没交出去、又没被压进去的对在这个解里本来就不起作用，所以开不开只差求解器的精度。

**对照。** 从三条算过的运行里取出三个步，从同一个起点各算一遍“不开”和“开”；两个低音调的步另算一遍“不开，声源幅值乘 1.000001”当对照（就是第 37 节改动 3a 的那种对照：看这个步对极小的差别本来有多敏感）。每一遍 200 个小步，在另租的机器上算。

| | 种子 38 第 5 步（2.75 MHz，793 个粒子，平稳） | 种子 36 第 5 步（0.30 MHz，334 个粒子） | 种子 43 第 2 步（0.50 MHz，278 个粒子） |
|---|---|---|---|
| 整步用时：不开 / 开 / 对照 | 29.1 / 29.3 秒 / 没有算 | 64.3 / 26.1 / 114.3 秒 | 39.8 / 13.4 / 41.0 秒 |
| 接触步每个小步：不开 / 开 / 对照 | 18.3 / 18.0 毫秒 | 260 / 89 / 530 毫秒 | 182 / 50 / 179 毫秒 |
| 交给求解器的对（每个小步平均）：不开 / 开 | 2606 / 2537 | 18740 / 4207 | 21953 / 2949 |
| 真正顶着的对（开的那一遍） | 1226 | 690 | 398 |
| 补名单 | 没有补过 | 69 个小步补过，一个小步最多补 2 轮 | 82 个小步补过，有 1 个小步补满 3 轮以后退回整份宽名单 |
| 4 个团的位移和“不开”相差 | 都不到 3 × 10⁻⁸ % | 开：0.8 %、63 %、113 %、211 %；对照：7.6 %、58 %、80 %、104 % | 开：0.4 %、0.6 %、69 %、7.4 %；对照：8.4 %、0.6 %、56 %、1.5 % |
| 相差 10 % 以内的团 | 4 个里 4 个 | 开：4 个里 1 个；对照：4 个里 1 个 | 开：4 个里 3 个；对照：4 个里 3 个 |
| 步末粒子位置和“不开”相差（中位数） | 2.6 × 10⁻⁸ 微米（最大 6 × 10⁻⁷） | 开 85 微米；对照 92 微米 | 开 178 微米；对照 212 微米 |

读法和判断：

- **开关关着：逐位相同（已通过）。** 两个低音调的步用改过的程序、开关关着重算，粒子位置、相机画面、每个小步的计数和改动以前逐个相同。
- **平稳的步：已通过。** 4 个团的位移相差不到 3 × 10⁻⁸ %（条件是 1 %），用时不变——平稳的步里宽名单本来就不长（2606 对，顶着的 1226 对）。
- **猛的低音调步：按清单的比法通过。** 这两个步本来就对极小的差别敏感：声源幅值只改百万分之一，步末粒子的位置就和原来差 92、212 微米（中位数），4 个团里有 3 个、1 个的位移差出 10 % 以上（图 f 的灰点）。开关带来的差别同样大：粒子位置的中位差 85、178 微米，比对照略小；位移相差 10 % 以内的团，开关和对照一样多（图 f 的蓝点）。
- **要说明的一处。** 单看差得最多的那个团，开关比对照大：种子 36 是 211 % 比 104 %，种子 43 是 69 % 比 56 %。对照每个步只有一遍，“百万分之一的差别最多能带来多大的差”本身有多散，没有量。所以这里能说的是“差别和对照同样大”，不能说“一定不比对照大”。这些位移差得多的团，步末多数已经找不到了（图 f 的空心点），量到的是它散开以后剩下的一部分。
- **“检查都通过”：开不开都不成立。** 会让运行停下的两项（粒子有没有互相压进去、有没有接触落在候选对以外）在每一遍的每个小步都通过，也没有出现“接触落在候选对以外”的停机。只记录、不停机的几项在低音调的步里本来就不通过：三项（接触修正、反力平衡、间隙互补）在两个低音调步的每个小步都不通过（只有一遍里的一个小步例外），不开时也一样；“局部二次规划”一项在种子 36 的 8 / 22 / 29 个小步（不开 / 开 / 对照）、种子 43 的 7 / 5 / 7 个小步不通过；平稳的步里只有反力平衡一项不通过（开不开一样）。
- **快了多少。** 两个低音调的步：接触步快 2.9、3.6 倍，整步快 2.5、3.0 倍；平稳的步不变。交给求解器的对从 18740、21953 降到 4207、2949，是稳的（图 d、动画）。整步的倍数带着偶然：同一个步只把声源幅值改百万分之一，用时就从 64 秒变成 114 秒（图 e）。1000 个粒子以上的运行没有量，整批能快多少要等启动以后看。

### 各处改了什么

**生成器（本工程）。**

- `configs/generator.json`：`start.small_clump_count` 改成 [2, 24]；`simulation` 里加 `coupling_reuse`（`tolerance` 1 × 10⁻¹⁰、`max_iterations` 30、`factorisation_cost` [17, 0.0185]）和 `contact_candidates`（`relative`）。两处的说明文字也改了。别的设置没有动。
- `worldmodel/datagen/generate.py`：存档和接着算。每走完一步，把接着算要用的东西写进这条运行的文件夹（`resume.pkl`：下一步是第几步、粒子位置和哪些粒子还在场、相机连同它的随机数、每次调用仿真器的记录、旋钮和动作表、声阱对着的粒子、连续几步画面里没有团；`resume_frames/`：到这一步为止的粒子位置和相机画面，每步一个文件）。写的时候先写到临时文件再改名，所以断在写的中途也不会留下半个存档。接着算的条件：存档里的种子和整份配置与现在的相同，否则从头算。成批跑时，没有 `RUN.json` 但有存档的文件夹留着，只删掉没算完的那一步留下的仿真器输出；`RUN.json` 写出以后存档删掉。`RUN.json` 里多记四项，`collect` 多报两个数（第 5 节）。
- `worldmodel/datagen/simulate.py`：把 `contact_candidates` 交给仿真器；每次调用的摘要里多一项 `contact_rows`。

**仿真器（`new_microbubble_aggregation`）。** 方程、阈值、检查都没有改，改的是算法的写法和一个默认关着的开关：

- `microbubble/hydrodynamics.py`（改动 4）：`flow_velocity_pairs`，编译过的逐对循环；粘成一块的判断用近邻查找。算出来的力和以前相差 2.4 × 10⁻¹⁵。
- `native/contact_step.cpp`、`microbubble/contact.py`、`microbubble/integration.py`（改动 5）：运行开关 `contact_candidates`；不写它时和以前逐位相同。每个小步的记录多两个数：这一步交给求解器多少对、补了几轮。
- 改动 3 用的 `coupling_reuse` 是 12-13 加的开关（第 33 节），这次没有改它的程序。
- 说明写进了仿真器的 `docs/MODEL_AND_CALLFLOW.md`。仿真器自己的测试文件这次没有跑。

### 这一批现在是什么样

- **两种设置混在一批里。** 先算完的 53 条（种子 0–47 和 75、84、226、280、410）是改动以前的：小团 2–64 个，联立求解每个小步重新分解，宽名单全部交给求解器。其余 459 条是改动以后的。两种设置下，同一个种子的大团、旋钮和设计步的抽法、相机、仿真器的物理模型都相同；不同的是小团的个数（小团超过 24 个的画面只在那 53 条里有）和两处数值上的差别（联立求解的相对差不超过 1 × 10⁻¹⁰；接触步见上）。这些写在 `data/20261215_run_scripts/pretrain_record.json` 里，启动时拷成这一批的 `BATCH_RECORD.json`；每条运行自己的 `RUN.json` 里有它实际用的整份配置。
- **算了多久。** 459 条 12-15 12:36 UTC 启动，15:00 UTC 算完，一共 51.1 核小时；最大的种子 132（17471 个泡、1090 个粒子）用了 78.8 分钟。照第 38 节那个按改动以前的程序拟合的式子估是 67 核小时。这两个数不是同样条件的对照（机器不同，快核、慢核各算一部分），见第 38 节“用时”。
- **提交号。** 其余 459 条用的程序 = 提交 `33d1290`（启动前做的一次同步，接在 `bc1ad3d` 后面，带着这一节的全部改动）；启动前把机器上生成器用到的 181 个文件和这次提交逐个比过，全部相同。一次提交写不进它自己的号，所以 `33d1290` 里带的那份 `pretrain_record.json` 只有改过的 7 个文件各自内容的哈希值；提交号在同步以后写进了这一批的 `BATCH_RECORD.json`，由后一次同步带上。
- **启动以后报的数（清单定的）。** 头一个小时算完 298 条（297 条走完 30 步，1 条因为画面里连着 3 步没有团提前结束），原始输出在 `data/20261215_run_logs/pretrain_new_machine/first_hour.txt`。每个小步各部分的平均用时和第 38 节那张表并排，写在第 38 节“用时”里（整批的数）。整批算完以后的七个数在第 38 节“这一批的数”：没有哪一步碰到 4 小时的时限；接着算过的运行 2 条，都不是因为中断（第 38 节“场里剩不到 4 个粒子的两条”）。

### 没有做的

- 改动 3 没有做“开和不开”的对照（清单规定不做）。它的精度由 `tolerance` 定，第 33 节量过的是 200 个小步以后粒子位置最多差 1.4 × 10⁻⁶ 纳米（单独一个团、2.75 MHz）。
- 改动 5：每个低音调的步只有一遍对照；没有量 1000 个粒子以上的运行；没有拿一整条运行做“开和不开”的对照。这些都在清单的对照表以外，没有做。
- 没有把一条算过的大运行用改过的程序整条重算来比用时（用户说过不必重算已有的运行）。
- 后算的 459 条里有 2 条被仿真器停下（接触步的求解器解不出来，第 38 节）。它和窄名单有没有关系没有查：要把同一步开着和关着各算一遍，这在两份清单的范围以外。
- 仿真器工程的改动没有提交到它自己的 git 记录；同步到 GitHub 的是它的工作目录现在的样子。

### 文件在哪里

- `data/20261215_run_scripts/`：`accel_counts.py`（改动 1 的重抽）、`accel_resume.sh` 和 `accel_resume_compare.py`（改动 2）、`accel_flow_sum.py`（改动 4）、`accel_candidates*.py` 和 `accel_candidates_arm.sh`（改动 5：先看记录、逐位相同、三个步的对照）、`pretrain_batch_two_streams.sh`（改动 6）、`pretrain_record.json`、`pretrain_first_hour.py`（启动后头一个小时的数）。
- `data/20261215_accel_checks/`：`counts/`（`COUNTS.json`、每个种子的泡数）、`resume/`（`RESUME.json`，两遍的运行文件夹）、`flow_sum/`（`FLOW_SUM.json`，两边算出来的力）、`candidates/`（`runs/CANDIDATES.json`、每一遍的粒子位置和每个小步的记录、`PRECHECK.txt`、`IDENTITY.txt`、`EARLY.txt`、`NUMBERS.txt`、日志）。
- `figures/20261215_accel/`：`fig_accel_checks`（PNG、PDF）、两段动画和各自最后一张画面、`ACCEL_CHECKS.json`（图上的数）；画图的程序是 `worldmodel/figures/accel.py`。
- `data/20261215_run_logs/accel_checks/`：改动 2 的三份日志。
- 另租的机器上：对照的原始输出在它的临时文件夹里。

## 40. 响应模型的改动清单：声场由公式算好交给模型（2026-12-15、12-16；训练和检验在另租的机器上跑）

**这一节做什么。** 第 38 节的模型有两处没学到：高音调下团往哪边挪（方向只对了 0.38）、声阱把团压长了多少。用户 12-15 给了一份“响应模型的改动清单：声场由公式算好交给模型”：把“旋钮 → 声场”这一段从“让网络学”改成“用公式算”，网络只学“声场 → 团怎么变”。清单一共四处改动，训练两个模型，要求照它实现、核对、训练、检验，并出图和动画。清单的规矩：数据不重新生成，仿真器和生成器不动；现有的模型和配置文件不改，新功能都由配置里的新项打开；网络的大小、七项误差的权重、训练的数都不改；每个模型只训练一次；有效与否只看两项；两个都不有效时停下来报告，不自行换网络、换训练的数、加随机种子；不接规划程序，不做清单以外的验证、扫描或补充试算。两个模型各训练一次以后，决定留谁的那一项只差在范围的下端；用户 12-16 同意给 A、B 各再训练两个随机种子（别的都不变），看这些差别有多少是碰巧。

**结果。**

- **高音调下团往哪边挪，新模型都答对了八成多，换随机种子也一样。** 1.0–2.75 MHz 的挪动方向（1 = 全对，0 = 瞎猜）：现在的模型 0.38；模型 A 三个随机种子 0.84、0.83、0.84，模型 B 0.82、0.83、0.82。位置差的中位数从 18.5 微米降到 10.1–10.8 微米；模型答的挪动距离从 3.6 微米升到 15.4–18.0 微米（真实约 21 微米）。
- **声阱对着的团变长还是变圆：过不过线跟着随机种子变。** 说对的比例，现在的模型 46 %。种子 0：A 56.6 %（95 % 范围 50.0–62.5 %，下端不到 52 %，没过线），B 60.6 %（56.3–64.9 %，过线）。种子 1 反过来：A 58.2 %（52.4–63.6 %，过线），B 57.8 %（51.7–63.8 %，没过）。种子 2 两个都没过（54.0 %、55.7 %）。六个模型都在“每一条都答变长也能对”的 57 % 附近。
- **默认的模型仍然是种子 0 的模型 B**（`models/20261215_field/field_no_plates_seed0`）。种子 0 那一对按清单的规则留下的是它：当时两项都过线的只有它。再训练两个种子以后看，“只有 B 有效”是碰巧；A 和 B 答得一样好，没有理由换（下面“换随机种子再训练”）。
- **“压长了多少”仍然没有学到，六个模型都是。** 模型答的和真实的按大小排的相关在 0.19–0.29，和现在的模型（0.20）分不开；长宽比的误差没有一个比“猜它不动”小。种子 0 的 B 在 81 % 的样本上答“变长”（真实里变长的占 57 %），对线形、转过去的线形、点形三种声阱答的都是变长约 1.5 %；这是这一个种子自己的偏向，B 的另两个种子答“变长”的占 62 %、41 %。
- **个数的新读法把“个数答对”拉回到“猜它不动”的水平**：六个模型 87.7–88.3 %，“猜它不动” 87.9 %（现在的模型按旧读法 80.4 %）。“还在不在”的出口本身只认出了少数真没了的团（A 15–21 %、B 11–12 %）。

叫法：**声场公式层** = 模型里新加的、不用训练的一层，按旋钮和团的位置用公式算出团所在位置的声场。**相对声压** = 这个位置的声压相对这一步的驱动有多大。**斜率** = 声压的平方朝哪边变大、变得多快。**曲率** = 斜率自己沿各个方向变得多快：像碗底（四周声压更大）还是像山顶，哪个方向陡、哪个方向平。**“松”的方向** = 最平的方向，团容易顺着它被压长。**驱动强度** = 这一步 16 片喇叭合起来开得多大（一步一个数）。**“还在不在”的出口** = 模型新加的一个答案：主要的团一步以后还在不在画面里。**旧读法 / 新读法** = 数模型答了几个团的两种数法（见下面“接进模型”）。**模型 A / 模型 B** = 这一节训练的两个模型：A 用声场公式层，B 在 A 的基础上不再把每片喇叭的强弱和先后直接交给网络。**现在的模型** = 第 38 节训练的 `mix_in_seed0`。别的叫法同第 13–16、35–38 节。

图：`figures/20261215_field/fig_field_layer.png`（声场公式层的核对，a–d）、`figures/20261215_field/fig_field_models.png`（三个模型并排，a–i）、`figures/20261215_field/fig_field_seeds.png`（A、B 各三个随机种子并排，a–d）、`figures/20261215_field/fig_field_seed_bars.png`（同样六个模型画成柱状图，a–d）；动画：`figures/20261215_field_test_cases/test_case_run_<种子>.mp4`（六条测试运行，用种子 0 的模型 B 重做）。

### 四处改动和各自的结果

| 改动 | 改了什么 | 清单定的过关条件或“做完的标志” | 结果 |
|---|---|---|---|
| 1 声场公式层 | 新文件 `worldmodel/model/field.py`：按旋钮和团的位置，用造样本的同一个公式算出团所在位置的声场，整理成 8 个数 | 三项核对：和出练习题的公式一致；差分步长够小；朝向的约定没有弄反 | **三项都已通过**（下面“三项核对”）。第一项的过关条件在清单的 PDF 里被换页截掉了，用的是我定的 1 × 10⁻⁹ |
| 2 接进模型 | 这 8 个数取代“听声音”小网络写的 64 个数；练习题整块去掉 | 不写新项时，用 `mix_in_seed0` 的参数重跑 `model.check`，各项数和存着的 `CHECK.json` 相同；写了新项的模型能训练、能检验 | **前一条：改以前和改以后的程序结果完全相同；和存着的文件比，主要的数相同，9 个数在第 7 位有效数字上不同**（下面“现有的模型不受影响”）。**后一条已通过**（两个模型都训练、检验完） |
| 3 对比用的第二个模型 | 模型 B 不再把 16 片各自的强弱和先后交给网络，只留音调、时长、壁的强弱、驱动强度 | 两个模型报同样的数来比 | **已做。** 清单的想法是“去掉以后模型少背训练样本”；三个随机种子上都没有看到：同一个种子比，B 的训练误差和验证误差的差距都不比 A 小（下面“训练”） |
| 4 “还在不在”的出口 | 给主要的团加一个单独的出口；个数的读法跟着改 | 只报数：个数答对（旧读法 / 新读法）、这个出口真没了的说中几成、团还在的误报几成 | **已做。** 种子 0：新读法下个数答对 88.2 %（A）、88.3 %（B），回到“猜它不动”（87.9 %）附近；出口本身说中 19 %、12 %，误报 1.1 %、0.5 %。另两个种子相近（下面“换随机种子再训练”） |

### 声场公式层算什么（改动 1，`worldmodel/model/field.py`）

给定一步旋钮和几个位置，算出每个位置的 8 个数。这一层没有可以训练的数，也不往回传梯度。全程用双精度算，最后转成网络用的单精度。

每个位置怎么算：

1. **每片喇叭的声压和斜率。** 照仿真器 `microbubble/acoustics.py` 的 `WaterDiscs.evaluate` 用 PyTorch 重写了一遍（同一个积分，求积点的个数也照仿真器：5 MHz 以下 96 个）。圆片清单读 `inputs/helmet_v7A.json`。点取在通道中面上，和出练习题的 `datagen/practice.py` 的 `sound_at` 相同。
2. **乘旋钮再相加。** 第 k 片的系数 = 强弱 × 6000 Pa ÷（这一片单独开时对准点的声压幅值）× e^(i × 先后)，同 `sound_at`。得到这个位置的声压 p 和它的斜率。
3. **声压平方的斜率** g = 2 Re(p* ∇p)，沿通道、横跨通道两个分量。
4. **曲率。** 在这个位置的沿、横两个方向各偏 ±3 微米，再算 4 个点的 g，用差分得到 |p|² 的三个二阶导数。一个位置一共算 5 个点。

这 6 个原始量（|p|²、g 两个、二阶导数三个）带着声压的绝对大小。交给网络之前先按这一步的驱动和波长折算掉：R =（6000 Pa）² × 16 片强弱的平方和，k = 2π × 频率 ÷ 1500 m/s，c(v) = log10(1 + v ÷ 0.1)。

| 数 | 算法 | 管什么 |
|---|---|---|
| 相对声压（1 个） | c(\|p\|² ÷ R) | 这个位置的声压相对这一步的驱动有多大；0 = 正好在声压为零的地方 |
| 斜率（2 个） | g 的方向 × c(\|g\| ÷ (kR)) | 团往哪边走 |
| 平均曲率（1 个） | m = (H沿沿 + H横横) ÷ 2；m 的正负号 × c(\|m\| ÷ (k²R)) | 这里像谷（四周声压更大）还是像峰，有多陡 |
| 曲率的偏向（2 个） | A = ((H沿沿 − H横横) ÷ 2, H沿横)；A 的方向 × c(\|A\| ÷ (k²R)) | 哪个方向陡、哪个方向平，差多少 |
| 团的朝向相对声场（2 个） | q = 模型里已有的朝向两个数；n = −A ÷ \|A\|；q∥ = q₁n₁ + q₂n₂，q⊥ = q₁n₂ − q₂n₁ | 团的长轴顺着声场“松”的方向有几成 |

A 指着最陡的方向，−A 指着最平（“松”）的方向，和团的朝向是同一种记法（两倍角）。主要的团和 3 个近邻各算一份；不在场的团、16 片全关的步，8 个数全是 0。

**驱动强度**（每一步 1 个数）：L = log10(16 片强弱的平方和)，16 片全关时取 −4。声压的绝对大小只通过这一个数进模型；它和旋钮一起交给“读旋钮”那一小块，本步和上一步各 1 个，没有上一步时填 0。

**给真机校正留的口子。** 配置里的 `correction_file` 给了文件，第 2 步的系数就再乘一个修正量（每个音调、每片一个复数）；没给就全是 1。这一次没有用。

常数（差分步长 3 微米、0.1、声速、6000 Pa、圆片清单）都写在配置的 `features.local_field` 里。

### 声场公式层的三项核对（图 `fig_field_layer`）

用 `worldmodel/model/field_check.py` 做，只读样本、不跑仿真；在另租的机器上 18 秒。

| 核对什么 | 怎么做 | 过关条件 | 结果 |
|---|---|---|---|
| 和出练习题的公式一致 | 从训练运行的样本里随机取 1000 组旋钮和位置，公式层和 `sound_at`（仿真器的 numpy 算法）各算一遍 \|p\|² 和它的斜率 | 清单这一格在 PDF 的换页处被截掉了，读不到。这里用的是：最大的差 ÷ 最大的值 ≤ 1 × 10⁻⁹（两边都是双精度，照理只差舍入） | **已通过。** \|p\|²：2.0 × 10⁻¹⁴；斜率：6.5 × 10⁻¹⁴（图 b）。这是把样本里存的双精度旋钮直接交给两边时的差。模型实际用的旋钮是单精度的（“强弱 × cos、强弱 × sin”存成单精度的数），经过这一道以后和公式差 3.3 × 10⁻⁸、3.2 × 10⁻⁸：差在输入的精度上，不在公式上 |
| 差分的步长够小 | 同样 1000 组，步长 3 微米和 1.5 微米各算一遍三个二阶导数 | 最大的差 ÷ 最大的值 ≤ 1 × 10⁻² | **已通过。** 4.2 × 10⁻⁴（三个二阶导数分别是 4.2 × 10⁻⁴、4.2 × 10⁻⁴、1.8 × 10⁻⁴；图 c） |
| 朝向的约定没有弄反 | 取高音调的设计段、声阱对着主要的团、线形或转过去的线形、段内第 5 步及以后、扁的程度大于 0.25 的样本，算 q∥ ÷ 扁的程度 的平均值 | ≥ 0.9（清单的作者量到 0.96，260 条样本） | **已通过。** 260 条样本（来自 69 条运行），平均 0.956，中位数 0.9992；线形声阱 105 条 0.948，转过去的线形 155 条 0.962；97 % 的样本在 0.5 以上，7 条在 0.5 以下（最小 −0.21）（图 d） |

图 a 是一个例子（按规则取的：第三项核对的 260 条里比值正好在中间的那一条，种子 141 第 13 步，2.25 MHz，转过去的线形声阱压到第 5 步）：底色是团周围的相对声压，白的一条是声压为零的地方；黑椭圆是这个团（长 29.8 微米、宽 15.8 微米，长轴 60.8°），黑线是公式层算出的“松”的方向（59.6°），两者差 1.1°。

整理以后 8 个数的大小（300 条样本上，绝对值的中位数）：相对声压 0.67，斜率 0.49、0.54，平均曲率 0.89，曲率的偏向 0.56、0.46，朝向的两个数 0.05、0.04；最大 1.64。

### 接进模型（改动 2、3、4）

三处都由配置里的新项打开，不写就和原来一样：

- **`features.local_field`（改动 2）。** 每个团的笔记的输入里，这 8 个数取代“听声音”小网络写的 64 个数；“听声音”小网络和练习题整块不用（配置里 `practice` 必须是 `null`，两样同时写就报错）。样本真实位置上的 6 个原始量预先算好：`data.load` 第一次算完写到样本文件夹里的 `field_<样本文件名>.npz`（连同算它们时用的位置和设置；设置或位置对不上就重算），以后直接读。模型往前算时，位置和预先算的相同的团直接用，对不上的团现算（连着两步时，第二步的主要的团在模型自己答的位置上）；朝向的 2 个数每次都按团此刻的朝向现算。
- **`features.plate_knobs: false`（改动 3，模型 B）。** “读旋钮”那一小块的输入里，本步和上一步各去掉 48 个数（16 片的强弱、强弱 × cos、强弱 × sin），输入从 168 个数变成 72 个数。音调的查表、音调、时长、有没有上一步、壁的强弱、驱动强度照旧。声场公式层照旧从旋钮里取强弱和先后来算声场，只是这些数不再直接进网络。
- **`alive` 一块（改动 4）。** 消息传完以后，把主要的团的笔记交给一个两层的小网络，写出 1 个数：主要的团一步以后还在不在画面里。标准答案 = 样本里的 `lost` 取反。总误差里加一项（交叉熵 × `weight`，第一步、第二步都算），挑留下哪一遍的那个数（`select`）里也加上。检验时个数的读法跟着改：把握过半的格子照旧算答案；一个都没有过半、而这个出口说“还在”时，把握最高的那个格子算答案（**新读法**）。各项数按新读法算，“个数答对”另按旧读法再报一遍；这个出口本身答得怎样（真没了的说中几成、团还在的误报几成）也报。

两个新配置：`configs/model_field.json`（模型 A = `configs/model_mix_in.json` + `local_field` + `"practice": null` + `alive`）、`configs/model_field_no_plates.json`（模型 B = 模型 A + `"plate_knobs": false`）。网络的大小、七项误差的权重、训练的数都没有改。网络的参数：现在的模型 1,081,198 个，模型 A 855,404 个，模型 B 843,116 个。

### 现有的模型不受影响（改动 2 的“做完的标志”）

清单定的标志：不写 `local_field`，用 `models/20261215_pretrain_512/mix_in_seed0` 的参数重跑 `model.check`，各项数和现在的 `CHECK.json` 相同。

- **改以前的程序和改以后的程序，在同一台机器上同一天各跑一遍：完全相同（已通过）。** `CHECK.json` 的 635 个数全部相同，`PREDICTIONS.npz` 的 77 个数组全部逐个数相同（笔记本上）。
- **和存着的那份 `CHECK.json` 比：主要的数相同，有 9 个数在第 7 位有效数字上不同。** 一对团差多少 1.7853502、位置差 18.4567 微米、个数答对 80.40 %，都和存着的相同；635 个数里 9 个不同，最大的相对差 4.7 × 10⁻⁷。改以前的程序重跑，也是这 9 个数不同，而且其中有“猜它不动”一栏的数（那一栏不经过模型），所以这点差别不是这次改动带来的；同一份程序重跑为什么会差在末位，没有查。在另租的机器上重跑（处理器不同，装的 numpy 版本也不同）：345 个数相同，290 个在末位不同，最大的相对差 5.9 × 10⁻⁷，主要的数相同。
- 所以“各项数相同”按“写出来的那几位相同”是成立的，按“逐位相同”不成立，原因和这次改动无关。

### 训练

| | 模型 A | 模型 B |
|---|---|---|
| 配置 | `configs/model_field.json`（拷贝在 `models/20261215_field/configs/field_seed0.json`） | `configs/model_field_no_plates.json`（拷贝 `field_no_plates_seed0.json`） |
| 包含的改动 | 1、2、4 | 1、2、3、4 |
| 放在哪里 | `models/20261215_field/field_seed0` | `models/20261215_field/field_no_plates_seed0` |
| 网络的参数 | 855,404 个 | 843,116 个 |
| 用时（把训练样本过 60 遍） | 56.5 分钟（8 个快核） | 73.7 分钟（16 个慢核） |
| 留下的是第几遍（验证误差 `select` 最小的一遍） | 第 26 遍，`select` 6.863 | 第 21 遍，`select` 6.937 |
| 最后一遍的训练误差 / 验证误差（`first_pairs`） | 1.17 / 2.76 | 1.22 / 2.84 |

上表是随机种子 0 的一对。数据 `data/20261215_pretrain_512`，划分照旧（训练 44043 条样本、验证 7486 条、测试 7440 条）。两个模型在另租的机器上同时训练（`models/20261215_field/run_training.sh`）；训练前先把全部样本 4 个团位置上的声场算好存下（58969 条样本 × 4 个位置，连读样本一共 104 秒，各个模型共用）。两个模型用的核不同，所以两边的用时不能当作“哪个模型算得快”来比。

之后 A、B 各再训练两次，只换随机种子（1 和 2）：配置和种子 0 的逐字相同，只差 `training.seed` 一行（`models/20261215_field/configs/`）；存好的声场沿用。分两队同时跑（`models/20261215_field/run_seeds.sh`），用的核和种子 0 那次一样：A 的两次在 8 个快核上一个接一个，B 的两次在 16 个慢核上一个接一个，四次一共 2 小时 25 分钟。每个模型的用时、留下的是第几遍、训练误差和验证误差在下面“换随机种子再训练”的表里。

**模型仍然在背训练样本，去掉每片的强弱和先后没有改变这一点。** 现在的模型最后一遍是训练误差 1.11、验证误差 3.05；种子 0 的 A 是 1.17、2.76，B 是 1.22、2.84。验证误差比现在的模型低了约 0.2–0.3，但训练误差和验证误差之间的差距还在。三个随机种子的差距：A 是 1.59、1.55、1.53，B 是 1.62、1.56、1.58；同一个种子比，B 的差距都不比 A 小，B 的验证误差（2.81–2.84）也都不比 A（2.75–2.77）低。清单里“每片的强弱和先后让网络能认出是哪一条训练样本”的想法，三个种子都没有支持它。

### 检验：三个模型并排（图 `fig_field_models`）

`model.check` 和 `model.check_by_tag`，测试运行 64 条、7440 条样本。这一小节的表和图是随机种子 0 的一对模型；另两个种子在下面“换随机种子再训练”。括号里是把测试运行整条重抽得到的 95 % 范围。“参考”一列是清单给的、直接用公式算出的声场能达到的水平，不是过关线。

| 项 | 现在的模型 | 模型 A | 模型 B | 参考 |
|---|---|---|---|---|
| 一对团差多少：模型 / 猜它不动 | 1.79 / 2.09 | 2.00 / 2.69 | 2.01 / 2.73 | |
| 同上：模型 − 不动 | −0.30（−0.35 到 −0.26） | −0.69（−0.76 到 −0.61） | −0.73（−0.81 到 −0.66） | |
| 位置差的中位数：模型 / 猜它不动 | 18.5 / 22.8 微米 | 10.3 / 27.1 微米 | 10.7 / 27.3 微米 | |
| 挪动方向，0.1–0.3 MHz | 0.57（0.46–0.67） | 0.73（0.64–0.80） | 0.68（0.60–0.76） | |
| 挪动方向，0.35–0.95 MHz | 0.51（0.45–0.57） | 0.63（0.58–0.67） | 0.59（0.54–0.64） | |
| **挪动方向，1.0–2.75 MHz（过关线：95 % 范围整个在 0.42 以上）** | 0.38（0.35–0.42） | **0.84（0.82–0.86），过线** | **0.82（0.80–0.84），过线** | 按斜率定方向约 0.8 |
| 模型答的挪动（中位数）/ 真实的 | 3.6 / 17.7 微米 | 16.6 / 21.0 微米 | 16.3 / 21.2 微米 | |
| **声阱对着的团：变长还是变圆说对的比例（过关线：95 % 范围整个在 52 % 以上）** | 46.3 %（39.7–51.9 %） | **56.6 %（50.0–62.5 %），没过线** | **60.6 %（56.3–64.9 %），过线** | 加上声场的简单拟合 71 %（68–75 %） |
| 同上：模型答的和真实的排序相关 | 0.20（0.06–0.30） | 0.25（0.13–0.35） | 0.19（0.10–0.25） | 简单拟合 0.56 |
| 同上：线形声阱一步的长宽比变化，模型 / 真实 | 0.988 / 1.021 | 0.997 / 1.021 | 1.015 / 1.021 | |
| 个数答对的样本：旧读法 / 新读法（猜它不动 87.9 %） | 80.4 % / 没有 | 84.6 % / 88.2 % | 85.3 % / 88.3 % | |
| “还在不在”的出口：真没了的说中几成 / 团还在的误报几成 | 没有这个出口 | 19.1 %（12.8–25.4 %）/ 1.1 %（0.8–1.4 %） | 11.8 %（5.6–17.4 %）/ 0.5 %（0.3–0.7 %） | |
| 训练误差 / 验证误差（`first_pairs`，最后一遍），留下的是第几遍 | 1.11 / 3.05，第 18 遍 | 1.17 / 2.76，第 26 遍 | 1.22 / 2.84，第 21 遍 | |

**怎样算有效（清单定的）：** 上面加粗的两项都过线。模型 A 第一项过线、第二项没过（范围的下端 50.0 %，不到 52 %）；模型 B 两项都过线。**种子 0 这一对里只有 B 有效，按规则留下 B 作为以后的默认。**（两个都有效时才比验证误差：A 的 `select` 是 6.863，B 是 6.937，A 略小。）换了随机种子以后这个结论不再成立（下面“换随机种子再训练”）：种子 1 是 A 有效、B 无效，种子 2 两个都无效。

逐项说明：

- **团往哪边挪：三段音调都变好了，高音调变得最多。** 1.0–2.75 MHz 从 0.38 升到 0.84、0.82，和清单给的“按斜率定方向约 0.8”相当；低的两段也各升了约 0.1。模型答的挪动距离不再偏小：中位数 16.6、16.3 微米，真实约 21 微米（现在的模型是 3.6 对 17.7）。
- **位置差的中位数降到约 10 微米。** “猜它不动”在同样这些团上是 27 微米。
- **“一对团差多少”不能三个模型直接横着比。** 这个数只在“模型和‘猜它不动’都配上了答案的团”上算。新读法以后，新模型对挪得远的团也有答案了，所以算进来的团变多、变难：同一个“猜它不动”，在现在的模型配上的团上是 2.09，在 A、B 配上的团上是 2.69、2.73。要比就比各自的“模型 − 不动”：−0.30、−0.69、−0.73，新模型领先得更多。位置差的中位数、挪动方向（现在的模型 5220 个团，A 5815 个，B 5837 个）、声阱对着的团（464 条对 493 条）也都是各算各的那些团。
- **声阱对着的团变长还是变圆：种子 0 的 B 过了线，但主要靠“大多答变长”。** 这 493 条样本里真实变长的占 57.0 %，所以每一条都答“变长”就能对 57.0 %（图 e 的灰短线）。B 在 81 % 的样本上答“变长”，对了 60.6 %；A 在 48 % 的样本上答“变长”，对了 56.6 %；现在的模型只在 12 % 的样本上答“变长”，对了 46 %。按声阱分：

| | 真实里变长的占 | A 答“变长”的占 / 说对的占 | B 答“变长”的占 / 说对的占 | 一步的长宽比变化（中位数）：真实 / A / B |
|---|---|---|---|---|
| 线形声阱（153 条） | 65 % | 39 % / 51 % | 82 % / 66 % | 1.021 / 0.997 / 1.015 |
| 转过去的线形声阱（161 条） | 66 % | 48 % / 62 % | 82 % / 66 % | 1.021 / 0.998 / 1.014 |
| 点形声阱（179 条） | 42 % | 55 % / 56 % | 80 % / 51 % | 0.993 / 1.001 / 1.017 |

  B 对三种声阱答的几乎一样（都是变长约 1.5 %），分不出线形和点形；它答的变化范围也窄（九成的答案在 0.97–1.03 倍之间，真实的是 0.82–1.29 倍）。模型答的和真实的排序相关：A 0.25、B 0.19，现在的模型 0.20，三个的范围互相重叠。长宽比的误差（取对数以后的差，中位数）：A 0.050、B 0.051，“猜它不动” 0.050。**所以“压长了多少”两个新模型都还没有学到**；清单给的参考（用声场做的简单拟合能说对 71 %、排序相关 0.56）说明这份信息在数据里，网络还没有用上。
- **个数：新读法把“个数答对”拉回到“猜它不动”附近。** A 88.2 %、B 88.3 %，“猜它不动” 87.9 %。新读法给 A 的 560 条、B 的 545 条样本补上了答案。按旧读法是 84.6 %、85.3 %，也比现在的模型（80.4 %）高。
- **“还在不在”的出口几乎总说“还在”。** 真没了的 314 条里，A 说中 60 条（19 %），B 说中 37 条（12 %）；团还在的 7126 条里误报 76 条（1.1 %）、33 条（0.5 %）。它没有学会分辨“没了”和“挪远了”，新读法起的作用主要是“不再把挪远了的团答成没有了”。主要的团找不到了的样本里，模型也答“没有了”的：现在的模型 58 %，A 17 %，B 11 %。
- **别的分组（只报数）。** 随机步、设计步，“模型 − 不动”：A −0.61、−0.76，B −0.61、−0.86（现在的模型 −0.34、−0.26）。挪了 150 微米以上或找不到的样本，位置差的中位数：A 170 微米、B 166 微米（“猜它不动” 242、245 微米），这一组仍然差得远；其余样本：A 8.7 微米、B 8.9 微米（“猜它不动” 22.4、22.5 微米）。随机步按总音量分四档，位置差的中位数（模型 / 猜它不动）：A 26.0 / 55.3、13.9 / 29.8、3.3 / 6.0、1.1 / 1.7 微米，B 27.8 / 56.1、15.6 / 29.8、3.6 / 6.1、1.5 / 1.7 微米。连着两步：位置差的中位数 A 20.2 微米、B 21.2 微米（“两步都不动” 52.9、53.5 微米；现在的模型 35.3 对 44.7）。一步以后团变多了的样本（占 7.8 %）：说中的 A 16 %、B 12 %（现在的模型 16 %），这一项没有变好。

### 换随机种子再训练：A、B 各三个种子（图 `fig_field_seeds`）

上面那一对模型各只训练了一次，决定留谁的那一项（变长还是变圆说对的比例）只差在范围的下端。为了看清这些差别有多少是碰巧，A、B 各再训练了两次，只换随机种子。**随机种子** = 训练开始前定的一个数，决定网络参数一开始取什么值、训练样本按什么顺序过；同一份配置换一个种子，会得到一个略有不同的模型。六个模型在同一批测试运行上检验（64 条运行、7440 条样本；括号里是 95 % 范围）：

| 项 | A 种子 0 | A 种子 1 | A 种子 2 | B 种子 0 | B 种子 1 | B 种子 2 |
|---|---|---|---|---|---|---|
| **挪动方向，1.0–2.75 MHz（过关线：范围整个在 0.42 以上）** | 0.84（0.82–0.86） | 0.83（0.81–0.85） | 0.84（0.82–0.86） | 0.82（0.80–0.84） | 0.83（0.81–0.85） | 0.82（0.80–0.84） |
| 挪动方向，0.35–0.95 MHz | 0.63 | 0.59 | 0.64 | 0.59 | 0.60 | 0.58 |
| 挪动方向，0.1–0.3 MHz | 0.73 | 0.72 | 0.73 | 0.68 | 0.70 | 0.70 |
| 位置差的中位数：模型 / 猜它不动（微米） | 10.3 / 27.1 | 10.8 / 26.9 | 10.1 / 27.0 | 10.7 / 27.3 | 10.2 / 27.2 | 10.6 / 27.3 |
| 一对团差多少：模型 / 猜它不动 | 2.00 / 2.69 | 1.97 / 2.65 | 1.96 / 2.67 | 2.01 / 2.73 | 1.96 / 2.69 | 1.97 / 2.69 |
| **声阱对着的团：变长还是变圆说对的比例（过关线：范围整个在 52 % 以上）** | 56.6 %（50.0–62.5 %），没过 | **58.2 %（52.4–63.6 %），过线** | 54.0 %（48.2–59.4 %），没过 | **60.6 %（56.3–64.9 %），过线** | 57.8 %（51.7–63.8 %），没过 | 55.7 %（50.2–61.4 %），没过 |
| 同上：模型答“变长”的占几成（真实里变长的占 57 %） | 48 % | 58 % | 58 % | 81 % | 62 % | 41 % |
| 同上：模型答的和真实的排序相关 | 0.25（0.13–0.35） | 0.29（0.17–0.36） | 0.19（0.07–0.28） | 0.19（0.10–0.25） | 0.23（0.10–0.34） | 0.22（0.11–0.30） |
| 个数答对的样本，新读法（猜它不动 87.9 %） | 88.2 % | 87.7 % | 87.7 % | 88.3 % | 87.8 % | 88.3 % |
| “还在不在”的出口：真没了的说中几成 / 团还在的误报几成 | 19 % / 1.1 % | 21 % / 1.6 % | 15 % / 1.4 % | 12 % / 0.5 % | 12 % / 0.7 % | 11 % / 0.5 % |
| 留下的是第几遍，验证误差 `select` | 第 26 遍，6.863 | 第 23 遍，6.936 | 第 22 遍，6.924 | 第 21 遍，6.937 | 第 24 遍，6.953 | 第 19 遍，6.880 |
| 最后一遍的训练误差 / 验证误差（`first_pairs`） | 1.173 / 2.759 | 1.223 / 2.769 | 1.219 / 2.749 | 1.219 / 2.843 | 1.253 / 2.815 | 1.230 / 2.807 |
| 训练用时（A 在 8 个快核上，B 在 16 个慢核上） | 56.5 分钟 | 55.4 分钟 | 57.0 分钟 | 73.7 分钟 | 72.6 分钟 | 72.0 分钟 |

图 `fig_field_seeds`（当时的 `figures.field seeds` 命令画的；这个命令在第 42、43 节换成了另一种并排比较，这一张图的文件留着，同样的内容现在由 `seed_bars` 画成柱状图）：点的形状 = 随机种子，竖线 = 95 % 范围，彩色横线 = 这一类三个种子的平均。a 1.0–2.75 MHz 的挪动方向（虚线 = 过关线）；b 变长还是变圆说对的比例（虚线 = 过关线，灰短线 = 每一条都答“变长”能对几成）；c 模型答“变长”的占几成（灰短线 = 真变长的占几成）；d 模型答的和真实的排序相关。

图 `fig_field_seed_bars`：把上表里最要紧的四行画成机器学习论文常见的柱状图，一个模型一根柱子（左边多画一根现在的模型作对照）。柱子从 0 画起，柱子里的数 = 柱子的高度；柱顶的形状 = 随机种子，带帽的细竖线 = 95 % 范围；模型名下面一行 = 这一类三个种子的平均 ± 种子之间的标准差；纵轴名字后面的 ↑ = 越大越好，↓ = 越小越好。a 1.0–2.75 MHz 的挪动方向，b 变长还是变圆说对的比例（a、b 的虚线 = 过关线，柱子上面写着过没过；b 的灰短线 = 每一条都答“变长”能对几成）；c 模型答“变长”的占几成（灰短线 = 真变长的占几成；这一格没有 95 % 范围）；d 位置差的中位数（灰短线 = 同样这些团上“猜它不动”的位置差）。三个种子的平均 ± 标准差：挪动方向 A 0.837 ± 0.006、B 0.824 ± 0.003；变长还是变圆 A 56.3 ± 2.1 %、B 58.0 ± 2.5 %；答“变长”的 A 54.5 ± 5.9 %、B 61.4 ± 20.1 %；位置差 A 10.4 ± 0.3 微米、B 10.5 ± 0.2 微米。

- **高音调下团往哪边挪：六个模型都过线，而且几乎一样。** 都在 0.82–0.84，同一类三个种子之间最多差 0.01。位置差的中位数（10.1–10.8 微米）、个数答对（87.7–88.3 %）也一样稳。“方向学到了”不靠运气。
- **变长还是变圆：每一类三个种子里只有一个过线，而且不是同一个种子。** A 是种子 1 过线，B 是种子 0 过线，种子 2 两个都没过。照清单的规则一个种子一个种子地判：种子 0 留 B，种子 1 留 A，种子 2 两个都不有效。所以只训练一次时得到的“只有 B 有效”是碰巧，换一个种子结论就反过来。
- **六个模型说对的比例都在“每一条都答变长”（57 %）附近。** A 三个种子平均约 56 %，B 平均约 58 %；六个模型的 95 % 范围都盖住了 57 %。同一类不同种子之间能差 4–5 个百分点（A 54.0–58.2 %，B 55.7–60.6 %），比 A、B 平均值之间的差（约 2 个百分点）大。过不过线只差在范围的下端落在 52 % 的哪一边。
- **“大多答变长”是种子 0 的 B 自己的偏向，不是模型 B 的特点。** B 的三个种子答“变长”的占 81 %、62 %、41 %，A 是 48 %、58 %、58 %。这个比例跟着种子大幅变，说明模型在“变长还是变圆”上没有学到稳定的东西，只是各自落在一个偏向上。排序相关六个都在 0.19–0.29，范围互相重叠；长宽比的误差（取对数以后的差，中位数 0.050–0.056）没有一个比“猜它不动”（0.050）小。**“压长了多少”六个模型都没有学到。**
- **A 和 B 之间，三个种子里方向一致的差别只有三处，都很小。** 挪动方向 A 略高（1.0–2.75 MHz 平均 0.837 对 0.824；0.1–0.3 MHz 是 0.72–0.73 对 0.68–0.70）；验证误差 A 略低（最后一遍 2.75–2.77 对 2.81–2.84）；“还在不在”的出口 B 更少说“没了”（说中 11–12 % 对 15–21 %，误报 0.5–0.7 % 对 1.1–1.6 %）。位置差、个数、一对团差多少（模型自己的数 1.96–2.01 对 1.96–2.00）分不出来。
- **去掉每片的强弱和先后没有让模型少背训练样本。** 训练误差和验证误差的差距，A 三个种子是 1.59、1.55、1.53，B 是 1.62、1.56、1.58；同一个种子比，B 都不比 A 小。

**默认的模型没有变**，仍然是 `models/20261215_field/field_no_plates_seed0`（B，种子 0）。六个里按清单的两条线有效的是 A 种子 1 和 B 种子 0，两个的验证误差 `select` 是 6.936 对 6.937，分不出高下，没有理由换。两类答得一样好时选 B 的理由（我的判断）：B 只通过算好的声场知道喇叭在做什么，以后换成真机上的声场时只需要换声场公式层给的数；A 还直接读每片的强弱和先后，这一部分是照仿真里的喇叭布置学的。A 在方向上高出的 0.01–0.04 不足以改变这个选择。

### 测试运行的例子动画（用默认的模型：种子 0 的模型 B）

六条测试运行和第 38 节是同样的六条（种子 415、447、359、7、191、87；当初按规则挑的，挑的时候不看模型答得好不好），画法也相同（`worldmodel/figures/test_cases.py` 当时的画法，每个 39 秒，每一步开头和结尾各停一下；连着放的新画法见第 41 节；四块：a 整幅相机画面，底色 = 这一步的声压，圆点 = 粒子，橙色椭圆 = 模型答的；b 跟着的团放大；c 这一步 16 片喇叭的旋钮；d 音调、位置差、面积、长宽比四条曲线）。只是把已有的运行和模型 B 在 `PREDICTIONS.npz` 里已有的答案画出来，没有新跑仿真。模型每一步都从相机看到的真实状态出发，只往后答一步；算答案的格子按新读法。动画在 `figures/20261215_field_test_cases/`，每一步的数在同一个文件夹的 `TEST_CASES.json`。

“位置差”都是中位数，单位微米。括号里是第 38 节现在的模型在同一条运行上的数：

| 种子 | 这条运行是什么 | 跟着的团的位置差：模型 B / 猜它不动 | 模型更近的步数 | 这条运行全部测试样本的位置差：模型 B / 猜它不动 |
|---|---|---|---|---|
| 415 | 全是随机步，团每步挪得最远 | 29.1 / 53.0（现在的模型 26.4） | 30 步里 27 步（26 步） | 13.8 / 25.4（10.7 / 22.5） |
| 447 | 全是随机步，裂开、混进来的次数最多 | 7.8 / 10.2（10.1） | 30 步里 20 步（15 步） | 10.0 / 15.9（12.3 / 14.2） |
| 359 | 线形声阱对着跟着的团的步数最多 | 1.6 / 4.7（4.7） | 30 步里 25 步（17 步） | 5.1 / 23.6（16.6 / 21.8） |
| 7 | 转过去的线形声阱对着的步数最多 | 6.6 / 18.0（13.7） | 30 步里 28 步（24 步） | 5.8 / 20.9（16.9 / 20.9） |
| 191 | 点形声阱对着的步数最多 | 4.9 / 16.7（21.7） | 30 步里 24 步（15 步） | 6.1 / 20.7（20.4 / 20.7） |
| 87 | 团挪得最远的一条 | 16.8 / 48.4（能比的 25 步；现在的模型 45.8，能比的 21 步） | 25 步里 20 步（21 步里 12 步） | 16.8 / 48.1（26.0 / 29.3） |

最后一列里两个模型的“猜它不动”不一样，是因为各算各配上答案的那些团（见上面“逐项说明”）。

**这六条里能直接看到的**（都是这六条运行的数，不是新的检验）：

- **有声阱的四条里，模型 B 答的位置贴着相机看到的。** 种子 359、7、191 跟着的团的位置差是 1.6、6.6、4.9 微米，“猜它不动”是 4.7、18.0、16.7 微米；现在的模型在这三条上是 4.7、13.7、21.7 微米。点形声阱的那一条（191）现在的模型不比“猜它不动”准，模型 B 准了。
- **团挪得最远的那一条差得最多。** 种子 87：1 MHz 及以上的 18 步，位置差 9.6 微米对“猜它不动” 27.6 微米（现在的模型 27.0 微米）；1 MHz 以下能比的 7 步是 153.5 对 528.9 微米，仍然差得远。跟着的团 5 次找不到（第 11、13、24、25、30 步以后），模型 B 只在第 30 步没有答案（现在的模型 8 步没有答案）。
- **全是随机步、团挪得远的那一条，模型 B 不比现在的模型准。** 种子 415 跟着的团：29.1 微米（现在的模型 26.4 微米）。1 MHz 以下的 13 步是 44.6 对“猜它不动” 159.9 微米（现在的模型 56.9）；1 MHz 及以上的 17 步是 13.5 对 17.5 微米（现在的模型 10.4）。
- **声阱一步一步把团压长，模型 B 每一步答的仍然贴着这一步开始时的值。** 种子 359 的第 4–13 步（转过去的线形声阱连着 10 步），相机看到的长宽比从 1.25 升到 2.32；比如第 7 步：这一步开始时 1.45，结束时相机看到 1.84，模型 B 答 1.48（现在的模型答 1.44）。B 答的比开始时略大，现在的模型答的比开始时略小，都没有跟上真实的变化。这和上面“压长了多少没有学到”是同一件事。
- **模型仍然会把团答到通道侧壁外面，而且比现在的模型多。** 六条里有椭圆越过侧壁的一共 22 步：种子 447 有 8 步（最多伸出去 87 微米），87 有 6 步（最多 263 微米），415 有 6 步（最多 17 微米），359 有 2 步（0.9 微米）。全部测试样本里，算作答案的 7630 个里有 218 个（2.9 %）伸到侧壁外面 20 微米以上；模型 A 是 7638 个里 172 个（2.3 %），现在的模型是 6817 个里 93 个（1.4 %）。真实的团不可能在那里；检验的各项总数没有把这一类错单独列出来。

**读这些动图要知道的：** 六条是按规则挑的例子，不代表全部测试运行，全部测试样本的数在上面“检验”的表里；曲线只画跟着的那一个团；底色只算在一层高度上，颜色的上端是 30 千帕。


### 读这些数要知道的几件事

- **检验的表（三个模型并排）和例子动画用的是随机种子 0 的模型；A、B 各有三个随机种子（0、1、2）。** 清单定的是每个模型只训练一次；用户 12-16 同意各再训练两次。三个种子之间，变长还是变圆说对的比例能差 4–5 个百分点，所以这一项上一次训练分不出两个模型谁好。95 % 范围只反映测试运行抽得不同会差多少（声阱对着的团那一组来自 40 条运行），不包含换种子带来的差别。
- **过了第二条线，不等于学会了压长。** 每一条都答“变长”也能对 57 %；六个模型在 54.0–60.6 % 之间，范围都盖住 57 %（见“换随机种子再训练”）。
- **三个模型的“一对团差多少”、位置差不能直接横着比**，要和各自的“猜它不动”比（见上）。
- **声场公式层算的是生成器里的声场。** 它和造样本用的是同一个公式（核对过），所以在仿真数据上它给的声场就是真的。真机上的声场和它差多少没有量过；给真机校正留的口子（`correction_file`）这一次没有用，给了文件的那条路也没有试过。
- **第一项核对的过关条件是我定的**（清单那一格被换页截掉了）。
- **这一批里有两种设置**（第 38 节“一批里的两种设置”），这一节同样没有把它们分开检验。

### 没有做的

- 没有接规划程序；规划程序接新模型时要给声场公式层加的“按音调 + 位置去重”没有写（清单留到那时做）。
- 没有换网络或训练的数；随机种子每类只有三个。
- 例子动画只用默认的模型（种子 0 的 B）做了；模型 A 和种子 1、2 的四个模型没有另做动画（默认的模型没有变）。
- 清单里“动机”“参考”的那些数（按斜率定方向 0.8、简单拟合 71 % 和 0.56、团还在却答“没有了”的 797 条等）是清单作者算的，这里没有重算。
- “同一份程序重跑，`CHECK.json` 为什么有 9 个数差在末位”没有查。
- 没有做清单以外的验证、扫描或补充试算。

### 各处改了什么

只动了本工程的模型和画图程序；仿真器、生成器、数据、现有的模型和配置文件都没有动。

- `worldmodel/model/field.py`（新）：声场公式层（上面“声场公式层算什么”）。位置多时每次算 1000 个，只为了不占太多内存，不改结果。
- `worldmodel/model/field_check.py`（新）：三项核对，另存一个例子周围的声场给图用。
- `worldmodel/model/data.py`：有 `features.local_field` 时预先算好每条样本 4 个团位置上的 6 个原始量并存成 `field_<样本文件名>.npz`；有 `alive` 一块时把样本里的 `lost` 取反当作标准答案。
- `worldmodel/model/net.py`：`local_field`（8 个数代替声音笔记，驱动强度进“读旋钮”那一小块）、`plate_knobs`（不再给每片的强弱和先后）、`alive`（“还在不在”的出口）。`local_field` 和 `practice` 同时写会报错。
- `worldmodel/model/train.py`：总误差和 `select` 里加上“还在不在”一项。
- `worldmodel/model/check.py`：个数的新读法；“个数答对”按旧读法再报一遍；“还在不在”的出口本身答得怎样；`PREDICTIONS.npz` 里多存两个数组（每个格子按新读法算不算答案 `answered`、出口的把握 `alive_sure`）。没有这个出口的模型，结果和以前相同。
- `worldmodel/figures/field.py`（新）：四张图（声场公式层的核对、三个模型并排、各个随机种子并排的两种画法）。`worldmodel/figures/pretrain.py`：把“几组点并排画”那一段提成一个函数给新图共用（重画第 38 节的图，PNG 和 `PRETRAIN_CHECK.json` 逐字节相同）。`worldmodel/figures/test_cases.py`：模型的答案按 `PREDICTIONS.npz` 里的 `answered` 画（没有这一项的旧文件照旧按“把握过半”）。
- `configs/model_field.json`、`configs/model_field_no_plates.json`（新）。

### 文件在哪里

- 程序：`worldmodel/model/field.py`、`worldmodel/model/field_check.py`、`worldmodel/figures/field.py`；配置：`configs/model_field.json`、`configs/model_field_no_plates.json`。
- `data/20261215_field_checks/`：`FIELD_CHECKS.json`（三项核对的数、例子是哪一条）、`FIELD_CHECKS.npz`（每个位置的差、每条样本的比值、例子周围的声场）。
- `data/20261215_pretrain_512/field_dataset_main_clump.npz`：预先算好的声场（13 MB；删掉以后下次读样本时会重算，约 2 分钟）。
- `models/20261215_field/`：`configs/`（六份配置：两类各三个随机种子，同一类之间只差 `training.seed` 一行）、`run_training.sh`（种子 0：先算声场 → 两个模型同时训练 → 检验 → 分组统计）、`run_seeds.sh`（种子 1、2：分两队训练 → 检验 → 分组统计）、`logs/`（每个模型训练、检验、分组统计各一份日志，`field_cache.log`，`DONE`、`DONE_seeds`）、`field_seed0/`、`field_seed1/`、`field_seed2/`（模型 A）和 `field_no_plates_seed0/`、`field_no_plates_seed1/`、`field_no_plates_seed2/`（模型 B）（各有 `model.pt`、`TRAINING.json`、`CHECK.json`、`CHECK_BY_TAG.json`、`CHECK_BY_TAG.npz`、`PREDICTIONS.npz`）。
- `figures/20261215_field/`：`fig_field_layer`、`fig_field_models`、`fig_field_seeds`、`fig_field_seed_bars`（PNG、PDF）、`FIELD_LAYER.json`、`FIELD_MODELS.json`（图上的数；后一份里有种子 0 的一对两条过关线过没过、留下哪个）、`FIELD_SEEDS.json`（六个模型各自的数、每一类三个种子的平均和散开多少、同一个种子的 A 和 B 按两条过关线该留哪个）、`FIELD_SEED_BARS.json`（柱状图上每根柱子的数）。
- `figures/20261215_field_test_cases/`：六个例子动画 `test_case_run_<种子>.mp4`（各有最后一刻的 PNG、PDF）、`TEST_CASES.json`。
- 在哪里跑的：三项核对、现有模型的重跑、六个模型的训练和检验在另租的机器上（那里另建了一个带 PyTorch 的环境：在仿真器的环境上加装 torch 2.5.1 CPU 版，仿真器的环境本身没有动）；图和动画在笔记本上画。
- 同步到 GitHub 时，预先算好的声场（`field_*.npz`）和各个模型的 `PREDICTIONS.npz`、`CHECK_BY_TAG.npz` 不带：前者读样本时会重算，后两个用 `worldmodel.model.check`、`worldmodel.model.check_by_tag` 由带着的模型参数和样本重算（重画 `fig_field_models`、`fig_field_seeds`、重做例子动画之前先跑它们）。

## 41. 挑模型答得可靠的、不可靠的测试运行各三条，例子动画改成连着放（2026-12-16，在笔记本上画）

**这一节做什么。** 第 38、40 节的例子动画是按规则挑的六条运行（挑的时候不看模型答得好不好），放的时候每一步的开头和结尾各停一下，看起来一顿一顿。用户 12-16 要一组新的例子：在全部测试运行里挑（不限于已经画过的六条），整条运行里“方向、变形”预测可靠的三条，不可靠的三条；动画要流畅地放；不显示声阱对着哪里（Trap aim）；画的时候要能一眼分出“模型预测的”和“现在的”。只是把已有的运行和默认的模型（种子 0 的模型 B）在 `PREDICTIONS.npz` 里已有的答案画出来，没有新跑仿真，没有重新训练。

**结果。**

- **可靠的三条是种子 263、423、303，不可靠的三条是种子 127、439、207。** 六个动画在 `figures/20261216_field_reliability_cases/`，每个 31 秒。
- **动画现在连着放。** 每秒 30 拍，一步 30 拍（1 秒），每一拍的画面都不一样；只有最后一张画面多停 1 秒。量了两个新动画：931 拍里静止的只有结尾的那 30 拍。
- **可靠的三条里，跟着的团往哪边挪模型几乎每一步都答对**（方向 0.90–0.97，一共 69 步里 66 步偏差在 45° 以内，没有一步指到反方向一侧）；形状明显变了的步里，变长还是变圆答对了 37 步里的 30 步。
- **不可靠的三条里，方向只有 0.36–0.67**（61 步里 12 步指到反方向一侧）；变长还是变圆，48 步里答对 28 步；长宽比的误差不比“猜它不动”小。
- **“可靠”是这 64 条里排在最前面的，不是一般水平。** 全部测试运行的中位数是方向 0.79、变形 0.30（这两个数的意思见下面“怎么挑的”）。

叫法：**跟着的团** = 动画一路跟着画的那个团（起始画面里最大的；它找不到了就改跟当时最大的）。**拍** = 动画里的一张画面。

图：`figures/20261216_field_reliability_cases/fig_case_selection.png`（64 条测试运行各一个点，挑中的六条标了种子）；动画：同一个文件夹里的 `test_case_run_<种子>.mp4`。

### 怎么挑的

两个数都只看跟着的团，模型的答案取算答案的格子里面积最大的那个（和动画里粗的椭圆、d 里的橙点是同一个）：

- **方向**：这一步它只是挪动（没有分裂、合并）、真实挪了 1 微米以上的那些步里，模型说的挪动方向和真实方向的夹角余弦，取平均。1 = 每一步都完全一致，0 = 没有关系。和检验程序的“方向”是同一个算法，只是换成这一条运行、这一个团。
- **变形**：长宽比（长 ÷ 宽）一步里变了多少，模型答的和相机看到的，在这条运行各步上的排序相关。1 = 真实压得越长的步模型答的也越长，0 = 没有关系。

拿来挑的运行：跟着的团的长宽比明显变了（一步变了约 5 % 以上）的步不少于 10 步的，64 条里有 54 条。另外 10 条里团的形状没怎么变（这样的步只有 2–9 步），谈不上变形答得好不好，不挑。这 54 条按两个数各排一次名次（大的在前），两个名次相加：和最小的三条算可靠，和最大的三条算不可靠。“一步变了 5 %”“不少于 10 步”“两个名次相加”都是我定的。

图 `fig_case_selection`：横轴是方向，纵轴是变形，一条运行一个点；实心灰点 = 拿来挑的 54 条，空心灰点 = 没拿来挑的 10 条，绿点 = 挑中的可靠的三条，紫红点 = 不可靠的三条，旁边写着种子。可靠的三条在右上角，不可靠的三条在左下方。

六条运行的数（都只算跟着的团；“位置差”是中位数，单位微米）：

| 类别 | 种子 | 这条运行是什么 | 方向（用了几步；45° 以内 / 指到反方向一侧的步数） | 变形（排序相关） | 形状明显变了的步里，变长还是变圆答对的 | 长宽比的误差：模型 / 猜它不动 | 位置差：模型 / 猜它不动 |
|---|---|---|---|---|---|---|---|
| 可靠 | 263 | 22 步设计步、8 步随机步；6 步低于 1 MHz | 0.97（23 步；23 / 0） | 0.54 | 11 步里 9 步 | 0.073 / 0.091 | 5.4 / 34.5 |
| 可靠 | 423 | 22 步设计步、8 步随机步；9 步低于 1 MHz | 0.92（20 步；19 / 0） | 0.51 | 14 步里 12 步 | 0.109 / 0.135 | 23.3 / 79.1 |
| 可靠 | 303 | 30 步都是设计步；2 步低于 1 MHz | 0.90（26 步；24 / 0） | 0.68 | 12 步里 9 步 | 0.095 / 0.129 | 14.5 / 35.1 |
| 不可靠 | 127 | 16 步设计步、14 步随机步；11 步低于 1 MHz | 0.55（20 步；13 / 4） | 0.08 | 18 步里 7 步 | 0.129 / 0.130 | 12.9 / 36.3 |
| 不可靠 | 439 | 30 步都是随机步；7 步低于 1 MHz | 0.36（18 步；8 / 5） | 0.16 | 13 步里 9 步 | 0.110 / 0.085 | 15.3 / 21.5 |
| 不可靠 | 207 | 26 步随机步、4 步设计步；15 步低于 1 MHz | 0.67（23 步；19 / 3） | 0.16 | 17 步里 12 步 | 0.175 / 0.169 | 20.1 / 33.3 |

“长宽比的误差” = 模型答的长宽比变化和真实的差多少（对数之差的绝对值，各步平均）；“猜它不动”的误差就是真实变化本身的大小。

**这六条里能直接看到的**（都是这六条运行的数，不是新的检验）：

- **可靠的三条以高音调的设计步为主，不可靠的三条随机步多、低于 1 MHz 的步多。** 可靠的：设计步 22、22、30 步，低于 1 MHz 的 6、9、2 步。不可靠的：随机步 14、30、26 步，低于 1 MHz 的 11、7、15 步。这和第 40 节之后按音调拆开看到的“1 MHz 以下方向答得差”是一个方向，但这里只有六条运行，不是新的证据。
- **可靠的三条里，长宽比的误差比“猜它不动”小两成左右**（0.073 对 0.091、0.109 对 0.135、0.095 对 0.129），模型答的变化量仍然比真实的小。不可靠的三条里这个误差和“猜它不动”持平或更大。
- **不可靠的三条里，位置差仍然比“猜它不动”小**（12.9 对 36.3、15.3 对 21.5、20.1 对 33.3 微米）：方向常常不准，但挪了多远答得还可以。
- **跟着的团会换。** 种子 423 第 9 步以后原来的团找不到了；127 是第 9、28 步以后；207 是第 3、9、20 步以后；303 在第 20 步换了一次（那一步交给模型的团里没有原来的那个）；263、439 整条运行跟的是同一个团。换团的那几步动画里放大的方框会滑到新的团那里。

### 动画怎么放、怎么画

版面和第 38 节一样是四块（a 整幅相机画面，b 跟着的团放大，c 这一步 16 片喇叭的旋钮，d 音调、位置差、面积、长宽比四条曲线）。改了五处：

- **连着放。** 仿真存下来的画面一步只有 6 张。以前每张放一拍，一步的开头停 4 拍、结尾停 5 拍，所以一顿一顿。现在相邻两张存下来的画面之间放 6 拍，粒子的位置按直线补出来，每秒 30 拍，一步正好 1 秒，中间不停。**补出来的位置只用来显示**：不是仿真算的，不进任何统计；d 里的曲线只用存下来的画面上的数。团的黑色轮廓由每一拍的粒子位置重画一张不加噪声的相机画面、再用跟踪程序的分割那一步描出来，所以刚裂出来、跟踪程序还没认的小块也有轮廓。
- **放大的方框（b）不再跳。** 每一步仍然有一个方框（装得下团这一步开始和结束时的样子）；现在在一步的最后三成和下一步的最初三成里匀着滑过去，一步的中间不动。
- **“现在的”和“模型预测的”分开画。** 现在的 = 实心圆点（粒子）加黑色细实线（此刻的轮廓）。模型预测的 = 深橙色的粗椭圆，下面垫白边，里面淡淡地填同一种颜色；它画的是模型在这一步开头答的“这一步结束时团在哪里、什么形状”，所以团在一步里朝它走过去。画面里任何时候每个团只有一个预测：一步开头换成这一步的，在头 0.2 秒里淡入。这一步开始时的轮廓改成灰色虚线（原来是黑色虚线，容易和此刻的轮廓混）。d 里模型的点也改成同一种深橙色。
- **不画声阱对着哪里**（原来的十字和图例里的 Trap aim 都去掉了）。这一步是哪一类动作仍然看 c 下面的字和 d 上沿的色条。
- **版面。** a 里通道的两条侧壁画成紫色的线，和黑色的外框分得开，图例里有 Channel wall 一格（灰点那一格因此写成 Others）。b 的比例尺在框里的右上角，垫一块半透明的白底，长短跟着方框的大小变。d 上面的两行图例（Step type 一行，Camera / Model / No change 一行）都靠右边对齐，Step type 那一行和字母 d 一样高。上面一行图（a、b）和下面一行图（c、d）之间留约 0.4 英寸的空白（第 38 节的动画里约 0.24 英寸，中间还夹着 b 的比例尺）。整幅画面 1920 × 1440 像素。

底色（声压）、粒子的颜色、旋钮仍然在一步开头换：旋钮本来就是一步一换。

### 读这些动图要知道的

- **这六条是看着模型的答案挑的两头，不代表一般水平**，也不是新的检验；全部测试样本的数在第 40 节的表里。
- **两个数都只算跟着的团。** 画面里别的团（细的橙色椭圆）答得怎样没有参加挑选。
- **“变形”那个数是一条运行里约 30 步上的排序相关**，步数少，一条运行自己的这个数会晃（我的估算：正负 0.2 左右）。排在最前面的三条里有一部分是碰巧高。
- **粒子在相邻两张存下来的画面之间走的是补出来的直线**，真实的路线可以是弯的：动画里粒子一步走的是 5 小段直线。
- 底色只算在一层高度上，颜色的上端是 30 千帕。

### 没有做的

- 第 38、40 节的六个动画没有用新的放法重做（文件还是当时的）。
- 只用默认的模型（种子 0 的模型 B）挑和画；别的五个模型没有做。
- 没有按别的规则再挑一遍（比如只看方向，或者把画面里所有的团都算上）。

### 各处改了什么

- `worldmodel/figures/test_cases.py`：连着放；去掉声阱对着哪里的十字和图例；预测的新画法；版面（侧壁的颜色、b 的比例尺、d 的图例、两行图的间隔）；新的挑法 `pick_by_reliability` 和图 `fig_case_selection`；几条运行同时画，一个进程画一条。原来按规则挑六条的挑法（`pick_cases`）没有动。
- `worldmodel/figures/runs.py`：`Run.outlines_at`，由一组粒子位置描出相机画面里每个暗区的轮廓。
- `worldmodel/datagen/camera.py`：把“不加噪声的画面”（`clean_picture`）和“只做分割这一步”（`segmented`）各提成一个函数，给上面的轮廓用；造样本时的画面没有变（改之前、之后用同一条运行的头 8 张画面和一张分割结果对过，逐位相同）。这一处只改在笔记本上，另租的机器上的那一份没有动。
- `worldmodel/figures/answer_movie.py`：画椭圆的函数多了一个可选的颜色，不给时和以前一样。

### 文件在哪里

- `figures/20261216_field_reliability_cases/`：六个动画 `test_case_run_<种子>.mp4`（种子 263、423、303、127、439、207；各有最后一刻的 PNG、PDF）、`fig_case_selection.png`、`.pdf`、`TEST_CASES.json`（`selection` 里是 64 条测试运行各自的两个数、名次和挑的规则；`runs` 里是六条运行每一步的数）。
- 六个动画同时画，在笔记本上一共用了 17 分钟。

## 42. 上一版改动清单“让同一个模型学会形状变化”：三档各按权重 2、权重 1 训练完为止的结果（2026-12-16、12-17；训练和检验在另租的机器上跑）

**这一节记的是上一版清单的结果。** 第 40 节的模型没有学到“声阱把团压长了多少”。用户 12-16 给了一份“响应模型的改动清单：让同一个模型学会形状变化”：在模型 B 上一档一档加东西（S1、S2、S3），数据、仿真器、声场公式层都不动。三档各按清单定的权重 2 训练、检验完，又按清单的规定降到权重 1 重训、检验完以后，用户 12-17 通知清单有了新版（方案只管变形和搬运），之后以新版为准，这一版到此为止：**没有选档，没有补训种子 1、2，没有训练 S3b（形状历史 3 步），没有做改动 6（单独的形状小网络），没有画最终的对比图，没有做例子动画。** 默认的模型没有变，仍然是 `models/20261215_field/field_no_plates_seed0`（种子 0 的模型 B）。

**结果。**

- **形状学进去了。** 54 个测试保持段上的整段排序相关（1 = 真实压得越长的保持段，模型答的也越长；0 = 没有关系），种子 0 的模型 B 是 0.13，六个新模型是 0.39–0.59。
- **权重 2（清单定的值）：三档的位置和挪动方向都退步了。** 最厉害的是 0.1–0.3 MHz 的挪动方向：模型 B 0.68，S1 0.11、S2 0.30、S3 0.41。同一批团上的位置差从 8.8 微米升到 10.1–10.7 微米。按清单“有一样退步就把权重从 2 降到 1 重训这一档”，三档都重训了。
- **权重 1：S1 不再退步，但形状那一条算“没起作用”；S2、S3 形状算“学会了”，位置和方向仍然退步，只是退得少了。** S1 的整段排序相关 0.40，和模型 B 成对比的差 +0.27（95 % 范围 −0.07 到 +0.59，含 0）。S2 是 0.59（差 +0.46，+0.12 到 +0.73），S3 是 0.51（差 +0.38，+0.11 到 +0.66）；它们 0.1–0.3 MHz 的挪动方向是 0.57、0.53（模型 B 0.68）。
- **六个模型里没有一个同时满足清单的两条判据。** 每个模型只训练了一次（种子 0）。

叫法：**保持段** = 声阱连着几步对着同一个团不变的一段。**整段** = 一个保持段从头到尾，模型接着自己的答案一步步往下答。**整段排序相关** = 模型答的整段变化（长 ÷ 宽变了多少，取对数）和真实的按大小排的相关（Spearman）。**不动值** = 在训练运行上把主要的团原样当答案（猜它不动）时，误差里的某一项差多少的平均。**权重** = 形状四项除以各自的不动值以后再乘的那个数。**同一批团** = 参加比较的模型都配上了答案的那些真实的团。**成对的差** = 新模型的数减去种子 0 的模型 B 的数，同一次重抽里各算一个再相减。**退步** = 成对的差的 95 % 范围整个落在变差的一边。别的叫法同第 40 节。

### 这一版改了什么

- **整段检验**（清单的改动 4a，新程序 `worldmodel/model/check_holds.py`）。一步里长宽比只变百分之一二，和画面跟踪的误差一样大；一个保持段里声阱不变，变化一步一步累积，噪声不累积，所以形状学没学到改成看整段。保持段只在测试运行里取：起点 = 设计步、在高音调的段里、声阱对着主要的团、是这一段的第 0 步的样本；往后接同一条运行里下一步同样的样本（段里的步数正好加 1；同一步有几条时只留最后一条，有的段因此半路换了团，后来改成只接主要的团的编号接得上的那一条，见第 44 节，这一节的数是改之前的）；只留接上 4 步以上、最后一步以后主要的团还在的。一共 54 个保持段，来自 31 条运行（线形 16、转过去的线形 15、点形 23；一段 4–12 步），真实变长的占 63.0 %，“猜它不动”的整段误差（中位数，对数）是 0.133。模型第一步从真实的起点出发，之后每一步的起点是它自己上一步的答案，旋钮和近邻用真实的。95 % 范围：把有保持段的测试运行整条整条地有放回重抽 300 次（同 `model.check`）。
- **同一批团上的位置差**（改动 4b，在 `worldmodel/figures/field.py` 里算，`model.check` 不动）。第 40 节的位置差每个模型在它自己配上答案的团上算，各模型的团不完全一样；现在取所有参加比较的模型都配上了答案的团，三个音调带各一个中位数，和成对的差用同一套重抽。
- **S1：训练用的误差里把形状四项放大**（改动 1，配置里的 `loss.shape_terms`）。面积、长、宽、朝向四项各除以自己的不动值，再乘权重；位置、腰、实心度和别的项不变，配对和检验的算式不变，挑“留下哪一遍”的数同样按放大以后的算。训练记录里另外按步记下七项各自的验证值。
- **S2：再加训练时连着往后答 4 步**（改动 2，`training.rollout_steps: 4`；不写 = 2，和以前一样）。每一步的起点是模型上一步自己的答案，梯度穿过整条链；训练用的误差 = 第 1 步 + `later_step_weight` ×（第 2 步 + … + 第 4 步）。`later_step_weight` 是 `second_step_weight` 的新名字，旧名字照样认。训练样本里连得上第 2、3、4 步的各有 39087、35670、32877 条。
- **S3：再加主要的团上一步的形状变化**（改动 3，`features.shape_history: 1`）。上一步里 ln 面积、ln 长、ln 宽和两个朝向数各变了多少（5 个数），加一个“有没有”的标记，交给网络；连着往后答时用模型自己上一步答的变化。网络多 768 个参数（843116 → 843884）；训练样本里有形状历史的是 32269 条。
- **并排比较的程序**（改动 5 的程序，`worldmodel.figures.field seeds`）。读各个模型的检验结果，算同一批团上的位置差、成对的差和两条判据，写进 `FIELD_SEEDS.json`，顺带画一张各种做法并排的图。清单要的最终对比图没有画；存着的两张（权重 2、权重 1 各一张）是算判据时顺带写出的中间结果。

三份配置 `configs/model_field_shape_loss.json`、`model_field_shape_rollout.json`、`model_field_shape_history.json` 写的是清单定的权重 2；权重 1 的三份在 `models/20261216_shape_weight1/configs/`。

### 清单的两条判据

- **判据一（形状有没有学会）**：整段排序相关和种子 0 的模型 B 成对比。差的 95 % 范围不含 0、而且自己的范围上端不低于 0.58 = “学会了”；差的范围不含 0 但上端低于 0.58 = “有改善，但不如小网络”；差的范围含 0 = “这一档没起作用”。
- **判据二（别的不能退步）**：同一批团上的位置差（三个音调带）、挪动方向（三个音调带）、团的个数答对的比例，成对的差的范围要含 0 或者偏向更好的一边。有一样退步，就把权重从 2 降到 1 重训这一档。

### 权重 2 的三档（`models/20261216_shape/`）

对照 = 种子 0 的模型 B。“差”= 成对的差，括号里是 95 % 范围；加粗的是退步的项。这一张表的同一批团是 6198 个。

| 项 | 模型 B 种子 0 | S1 | S2 | S3 |
|---|---|---|---|---|
| 整段排序相关 | 0.13（−0.07 到 0.38） | 0.39（0.12 到 0.59） | 0.47（0.20 到 0.65） | 0.49（0.22 到 0.72） |
| 同上，差 | — | +0.26（−0.02 到 +0.54） | +0.34（+0.06 到 +0.63） | +0.36（+0.04 到 +0.66） |
| **判据一** | — | 没起作用（范围含 0） | 学会了 | 学会了 |
| 挪动方向，0.1–0.3 MHz | 0.68 | 0.11，**差 −0.57（−0.67 到 −0.48）** | 0.30，**差 −0.38（−0.50 到 −0.28）** | 0.41，**差 −0.27（−0.35 到 −0.19）** |
| 挪动方向，0.35–0.95 MHz | 0.59 | 0.37，**差 −0.22（−0.29 到 −0.15）** | 0.44，**差 −0.15（−0.21 到 −0.09）** | 0.48，**差 −0.11（−0.16 到 −0.06）** |
| 挪动方向，1.0–2.75 MHz | 0.82 | 0.79，**差 −0.032（−0.042 到 −0.022）** | 0.80，**差 −0.024（−0.041 到 −0.011）** | 0.81，**差 −0.011（−0.019 到 −0.004）** |
| 位置差（微米），0.1–0.3 MHz | 10.7 | 17.0，**差 +6.3（+3.7 到 +9.4）** | 16.2，**差 +5.5（+2.6 到 +9.5）** | 15.5，**差 +4.8（+2.5 到 +8.0）** |
| 位置差（微米），0.35–0.95 MHz | 27.4 | 33.1，**差 +5.8（+2.3 到 +9.4）** | 32.2，**差 +4.8（+1.0 到 +7.6）** | 29.7，差 +2.4（−1.3 到 +5.2） |
| 位置差（微米），1.0–2.75 MHz | 7.5 | 9.2，**差 +1.7（+1.3 到 +2.0）** | 8.8，**差 +1.3（+0.9 到 +1.7）** | 8.4，**差 +0.9（+0.5 到 +1.3）** |
| 位置差（微米），全部 | 8.8 | 10.7，差 +1.9（+1.5 到 +2.3） | 10.4，差 +1.6（+1.2 到 +2.0） | 10.1，差 +1.2（+0.8 到 +1.6） |
| 个数答对 | 88.3 % | 88.0 %，差 −0.3（−0.7 到 +0.1） | 87.9 %，差 −0.4（−0.7 到 +0.0） | 88.2 %，差 −0.1（−0.4 到 +0.3） |
| **判据二** | — | 退步：位置三个带、方向三个带 | 退步：位置三个带、方向三个带 | 退步：位置两个带、方向三个带 |
| 整段误差的中位数（猜它不动 0.133） | 0.168 | 0.182 | 0.140 | 0.134 |
| 整段：变长还是变圆说对 / 答“变长”的占几成 | 63 % / 96 % | 63 % / 81 % | 61 % / 54 % | 69 % / 80 % |
| 一步：变长还是变圆说对 / 答“变长”的占几成 | 60.6 % / 81 % | 67.1 % / 73 % | 64.3 % / 52 % | 68.2 % / 73 % |
| 留下的是第几遍 / 训练用时 | 第 21 遍 / 74 分钟 | 第 45 遍 / 55 分钟 | 第 33 遍 / 186 分钟 | 第 31 遍 / 136 分钟 |

后一档和前一档成对比（整段排序相关）：S2 − S1 = +0.08（−0.10 到 +0.23），S3 − S2 = +0.01（−0.15 到 +0.19），都分不开。

### 权重 1 的三档（`models/20261216_shape_weight1/`）

别的都和权重 2 的三档一样，只把权重从 2 改成 1。这一张表的同一批团是 6192 个。

| 项 | 模型 B 种子 0 | S1 | S2 | S3 |
|---|---|---|---|---|
| 整段排序相关 | 0.13（−0.07 到 0.38） | 0.40（0.09 到 0.66） | 0.59（0.34 到 0.77） | 0.51（0.26 到 0.70） |
| 同上，差 | — | +0.27（−0.07 到 +0.59） | +0.46（+0.12 到 +0.73） | +0.38（+0.11 到 +0.66） |
| **判据一** | — | 没起作用（范围含 0） | 学会了 | 学会了 |
| 挪动方向，0.1–0.3 MHz | 0.68 | 0.68，差 −0.00（−0.07 到 +0.05） | 0.57，**差 −0.12（−0.19 到 −0.04）** | 0.53，**差 −0.15（−0.23 到 −0.05）** |
| 挪动方向，0.35–0.95 MHz | 0.59 | 0.60，差 +0.01（−0.02 到 +0.06） | 0.51，**差 −0.08（−0.13 到 −0.03）** | 0.51，**差 −0.08（−0.13 到 −0.02）** |
| 挪动方向，1.0–2.75 MHz | 0.82 | 0.82，差 +0.002（−0.006 到 +0.010） | 0.81，**差 −0.008（−0.015 到 −0.001）** | 0.79，**差 −0.034（−0.047 到 −0.023）** |
| 位置差（微米），0.1–0.3 MHz | 10.4 | 12.1，差 +1.7（−0.1 到 +4.9） | 15.2，**差 +4.8（+1.7 到 +7.1）** | 14.3，**差 +3.9（+1.8 到 +7.3）** |
| 位置差（微米），0.35–0.95 MHz | 27.2 | 27.9，差 +0.7（−3.9 到 +2.8） | 29.6，差 +2.3（−0.7 到 +5.0） | 29.2，差 +2.0（−1.0 到 +4.6） |
| 位置差（微米），1.0–2.75 MHz | 7.5 | 7.5，差 −0.0（−0.4 到 +0.2） | 7.9，差 +0.4（−0.0 到 +0.6） | 8.4，**差 +0.9（+0.5 到 +1.1）** |
| 位置差（微米），全部 | 8.8 | 8.7，差 −0.1（−0.3 到 +0.3） | 9.4，差 +0.6（+0.3 到 +1.0） | 9.7，差 +0.9（+0.7 到 +1.2） |
| 个数答对 | 88.3 % | 88.2 %，差 −0.1（−0.3 到 +0.2） | 88.1 %，差 −0.1（−0.4 到 +0.1） | 88.1 %，差 −0.2（−0.4 到 +0.1） |
| **判据二** | — | 没有退步的项 | 退步：位置一个带、方向三个带 | 退步：位置两个带、方向三个带 |
| 整段误差的中位数（猜它不动 0.133） | 0.168 | 0.133 | 0.127 | 0.149 |
| 整段：变长还是变圆说对 / 答“变长”的占几成 | 63 % / 96 % | 69 % / 80 % | 72 % / 72 % | 65 % / 80 % |
| 一步：变长还是变圆说对 / 答“变长”的占几成 | 60.6 % / 81 % | 67.1 % / 71 % | 67.3 % / 68 % | 65.3 % / 62 % |
| 留下的是第几遍 / 训练用时 | 第 21 遍 / 74 分钟 | 第 32 遍 / 55 分钟 | 第 28 遍 / 193 分钟 | 第 23 遍 / 135 分钟 |

后一档和前一档成对比（整段排序相关）：S2 − S1 = +0.19（+0.01 到 +0.36），S2 明显高于 S1；S3 − S2 = −0.08（−0.27 到 +0.09），分不开。

### 自检：清单给的数哪些对上了

- **已通过**：保持段 54 个、31 条运行、线形 16、转过去的线形 15、点形 23、真实变长 63.0 %、猜它不动 0.133；现有模型的整段排序相关（B 三个种子 0.13、0.06、0.21，A 三个种子 0.09、0.26、0.10）；同一批团 8055 个里的 6210 个，各音调带的中位数和清单的表逐格相同；不动值（位置 1.964、面积 0.168、长 0.133、宽 0.093、朝向 0.108、腰 0.148、实心度 0.020，42672 对）；连得上第 2 步的训练样本 39087 条；有形状历史的训练样本 32269 条（不超过 39087）；并排图上现有模型各面板的平均数。
- **已通过，但只对了头 2 遍**：不写新项时和以前逐位相同。用新程序、模型 B 的旧配置训练 2 遍，训练记录里的 104 个数和存着的 `field_no_plates_seed0/TRAINING.json` 的头 2 遍完全相同；没有把 60 遍重训一次。
- **未运行**：并排图的版面和清单说一起交来的示例图 `field_seeds_three_bands.png` 对照。这张图在电脑上没有找到，版面是按清单的文字做的。

### 读这些数要知道的几件事

- **每个模型只训练了一次。** 第 40 节的 A、B 各三个随机种子，整段排序相关在 0.06–0.26 之间，同一类里能差 0.15。这里各档之间、权重 2 和权重 1 之间的差别有多少是碰巧，没有量。
- **54 个保持段不多**，整段排序相关的范围宽约 ±0.2 到 ±0.3。现有模型的 95 % 范围两端和清单给的差 0.03 以内，数值本身相同。
- **两张表的同一批团差 6 个**（6198 和 6192：两组模型分开比），所以对照模型在 0.1–0.3 MHz 的位置差一张是 10.7、一张是 10.4。
- **按误差看，形状四项在验证运行上没有降到不动值以下。** 留下的那一遍，长这一项的验证值六个模型是 0.125–0.131（不动值 0.133），训练值是 0.083–0.109，训练到最后降到 0.076–0.083，而验证值回升到 0.128–0.137。我的判断：排序学到了，幅度没有；这和清单“局限”里说的过拟合是一回事。
- **权重 2 时低音调的挪动方向为什么掉得这么多，没有查。**

### 各处改了什么

- 新文件：`worldmodel/model/check_holds.py`；三份配置（见上）；`models/20261216_shape/run_training.sh`（在另一台机器上一个接一个地训练、检验；前面加 `OUT=文件夹` 写到别的文件夹）。
- `worldmodel/model/train.py`：`loss.shape_terms`、`training.rollout_steps`、`later_step_weight`，训练记录里每一步各项的验证值、各步连得上的样本数。`data.py`：读样本时算形状历史。`net.py`：形状历史进网络。`check.py`：连着往后答时带上形状历史。`clumps.py`：形状五个数的位置。
- `worldmodel/figures/field.py`：`seeds` 命令换成上面说的并排比较（用法见第 4 节，要 PyTorch 的环境；第 40 节的图 `figures/20261215_field/fig_field_seeds.png` 是原来的命令画的，文件留着）。`seed_bars` 纵轴名字后面的箭头方向改对了，图重画过。

### 文件在哪里

- `models/20261216_shape/`（权重 2）、`models/20261216_shape_weight1/`（权重 1）：各有 `shape_loss_seed0`（S1）、`shape_rollout_seed0`（S2）、`shape_history_seed0`（S3），每个里面是 `model.pt`、`TRAINING.json`、`CHECK.json`、`CHECK_BY_TAG.json`、`CHECK_HOLDS.json`（和 `.npz`）；`configs/` 是各自的配置，`logs/` 是训练和三项检验的日志、`DONE`（起止时间）。
- 现有七个模型补跑的整段检验：各自文件夹里的 `CHECK_HOLDS.json`。
- `figures/20261216_shape/weight_2/`、`weight_1/`：`FIELD_SEEDS.json`（上面两张表的数、成对的差、判据）和算它时顺带画的 `fig_field_seeds.png`、`.pdf`。
- 这一节的代码、六个模型和它们的检验结果 12-17 同步到了 GitHub（`OZAKI39/trial_shape_change`）；各模型的 `.npz` 不带，能由模型参数和样本重算。

## 43. 响应模型的改动清单“模型 B + 形状小网络”：已经分散的步不用、另训一个只管形状的小网络、带范围重新检验（2026-12-17；检验和小网络的训练在另租的机器上跑，图和动画在笔记本上画）

**这一节记的是 12-17 那份清单（“响应模型的改动清单：让同一个模型学会形状变化（12-17）”，内容是“模型 B + 形状小网络”）的实现和结果。** 上一版清单想让同一个模型同时学会挪动和形状，形状学进去了、挪动却退步（第 42 节）。这一版换了做法：模型 B 不动、不重训，另训一个只管“团保持完整时，这一步形状怎么变”的小网络；模型 B 答出正好一个团时，把这个团的形状数换成小网络的答案。分裂、走散、消失算失败，不归小网络管；“这一步会不会散”仍由模型 B 答。数据、仿真器、声场公式层、模型 A 和 B 都没动，没有重新造数据，没有训练大模型。

**结果。**

- **判据一过了：形状学会了，三个种子都是。** 47 个测试保持段上的整段排序相关，模型 B 三个种子是 0.14、0.04、0.24，接上小网络以后是 0.75、0.71、0.73；和各自的模型 B 成对比的差是 +0.61（95 % 范围 +0.35 到 +0.86）、+0.67（+0.27 到 +1.05）、+0.50（+0.24 到 +0.75），范围都不含 0。这一节的整段数是保持段按团的编号接之前算的；改了接法以后（46 段）组合模型是 0.80、0.76、0.77，成对的差 +0.58、+0.63、+0.49，范围仍都不含 0（第 44 节）。
- **判据二的连推那一项过了。** 保持段结束时的位置误差，组合模型减模型 B 是 +0.2（−2.2 到 +0.4）、−1.8（−3.0 到 +0.3）、+0.1（−1.3 到 +2.4）微米，范围都含 0。
- **判据二的一步那一项：位置误差不逐位相同，用户看过原因以后定为算过。** 个数答对、三个频率带的挪动方向和模型 B 逐位相同；**位置误差不逐位相同**，差在小数点后第二、三位（种子 0：10.333 对 10.326 微米；种子 1：数相同，区间上端 11.120 对 11.127；种子 2：10.176 对 10.181）。原因查清了，不是组合模型改了位置：它答的位置、腰、实心度、“有没有团”的把握、哪些格子算答案，在全部 6589 条测试样本上和模型 B 逐位相同；不同出在检验的配对上。检验把模型的答案和真实的团一一配对时，代价里有形状的几项（`clumps.match`，七项乘权重相加）；团在一步里裂成 2–4 块、而模型 B 只答一个团时，形状换了以后这个答案可能配上另一块，配上的团换了，位置差就跟着变。这样的样本三个种子各有 4、2、3 条（共 6589 条）。清单说“不同就说明实现有误”，照清单先对了自检数、找了出入：出入在检验的配对，不在组合模型。要让它逐位相同，得改检验的配对（比如组合模型的位置按模型 B 的配对算），这就换了方案，清单说不要自己换，所以检验没改。**两条判据都过了，默认的模型换成了组合模型种子 0**（`models/20261217_shape_net/field_no_plates_shape_net_seed0`）；第 44 节在它上面接了档次头，现在首页写的默认模型是带档次头的那个，平时的输出和它逐位相同。
- **一步的“变长还是变圆”**（只报告）：说对的比例，小网络 75.7 %、74.6 %、74.1 %，模型 B 62.7 %、58.4 %、54.8 %，永远答占多数的一边 57.9 %；答“变长”的比例，小网络 64 %、63 %、67 %，模型 B 82 %、62 %、39 %，真实 58 %。
- **学到的是排序，不是幅度**（只报告）。整段误差的中位数，组合模型 0.139、0.134、0.144，“猜它不动”0.140（种子 2 的 46 段上 0.145），差不多；模型 B 是 0.170、0.185、0.164。整段“变长还是变圆”说对的比例，组合模型 81 %、81 %、83 %，模型 B 66 %、55 %、54 %，永远猜变长 66 %。保持段改了接法以后，组合模型的整段误差是 0.100、0.125、0.123，“猜它不动”0.133（种子 2 的 45 段上 0.136）；幅度改由第 44 节的档次来评。
- **对准画面里最大的团的 14 个保持段**（只报告，个数太少，下不了结论）：整段排序相关，组合模型 0.54（0.06 到 0.88）、0.49（−0.10 到 0.86）、0.51（−0.17 到 0.90；13 段），模型 B 0.04、−0.30、0.41。
- **一步的形状误差**（只报告；团一步以后还在、没有裂开、模型 B 正好答一个团的测试样本，种子 0 是 5763 条）：

| 平均绝对误差 | 小网络 | 模型 B 种子 0 | 猜它不动 |
|---|---|---|---|
| ln 长 | 0.098 | 0.102 | 0.117 |
| ln 宽 | 0.073 | 0.077 | 0.081 |
| 朝向（两个朝向数之差的长度） | 0.087 | 0.097 | 0.097 |
| ln 面积 | 0.132 | 0.129 | 0.147 |

  面积这一项小网络略差于模型 B。这张表和清单的试算逐位对上；种子 1、2 的在 `FIELD_SEEDS.json` 里，同样的高低。

叫法：**已经分散** = 一步开始时画面里最大的团的面积，不到这条运行第 0 步时的一半（`largest_fraction_min` = 0.5）。**带范围** = 检验时不用这些步的样本。**组合模型** = 模型 B + 形状小网络（模型文件夹名 `field_no_plates_shape_net_seed<k>`，种子 k 的小网络配模型 B 种子 k）。**保持段**、**整段排序相关**见第 42 节。

### 这一版改了什么

- **改动 0：已经分散的步不用**（`worldmodel/model/data.py` 的 `largest_fraction`，配置的 `data.scope`）。每条样本那一步开始时最大的团的面积（那一步 `clump` = 0 的样本里第 0 个团的面积）除以同一条运行第 0 步的这个数，小于 `largest_fraction_min` 就算已经分散，这一步的样本训练、验证、测试都不用，“下一步”指向它们的也断开。样本文件里没有第 0 步的 7 条运行不判。“走散的那一步”（开始时没散、这一步散了）照样留着。配置里不写 `scope` 就和以前一样。
- **三个检验程序加了 `--largest-fraction-min`**（`check.py`、`check_by_tag.py`、`check_holds.py`）。给了就只用范围里的测试样本，结果写到 `CHECK_SCOPE.json` 这样带 `_SCOPE` 的文件，不覆盖原来的；保持段的起点和往后接的每一步都只从范围里的样本取，在已经分散的地方断开。三个程序都改用统一的读模型函数 `shape_net.load_model`（文件夹里有 `shape_net.pt` 就是组合模型，否则是原来的模型）。`check_holds.py` 多记一个数：保持段结束时的位置误差（`end_position_error_um`）。`check.py` 的 `PREDICTIONS*.npz` 多存模型答的网络里的 9 个数（`inside`），算一步的形状误差用。
- **改动 1：形状小网络**（新文件 `worldmodel/model/shape_net.py`、`configs/shape_net.json`）。输入 15 个数：主要的团所在位置的声场公式层 8 个数、驱动强度、音调、ln 面积、扁的程度、腰、实心度、通道壁的修正；输出 5 个数：这一步 ln 长、ln 宽、两个朝向数沿声场“松”的方向和垂直于它的变化、ln 面积。两层，每层 128 个单元，19205 个参数；绝对值误差，AdamW，120 遍，留下验证误差最小的一遍（三个种子是第 39、40、29 遍）。训练样本是主要的团一步以后还在、不在已经分散的步里的：训练 39230 条、验证 6761 条。在机器上每个训练 13–15 秒。组合模型（`WithShapeNet`）对外和原来的模型一样用：模型 B 正好答一个团时，这个团的 5 个形状数（ln 面积、ln 长、ln 宽、两个朝向数）换成小网络的答案，别的都是模型 B 的；连着往后推时，下一步的小网络从换过形状的答案出发。
- **改动 2：16 个模型都带范围重跑了三项检验**（第 38 节的旧模型、模型 A 和 B 各三个种子、上一版的六个、三个组合模型），在机器上每个模型三项检验一共 10–25 秒。组合模型另外不带范围跑了一遍（核对自检数、画例子动画用）。
- **改动 3：图和对照表。** `worldmodel/figures/field.py` 的 `seeds` 改成四种方法、读带范围的结果；对照表、两条判据、只报告的数一起写进 `FIELD_SEEDS.json`。
- 例子动画的挑法图 `fig_case_selection`：标签原来是 6 号字、固定放在点的左边，这一次挑中的点挤在一起，字压到了别的点和纵轴的刻度上；改成 7 号字，从近到远找一个不压点、不压字、不出框的地方（远的画一条细线连到点上），右边、上面各留出一条空白（`test_cases.place_labels`）。

### 判据

| | 种子 0 | 种子 1 | 种子 2 |
|---|---|---|---|
| 整段排序相关：模型 B → 组合模型 | 0.14 → 0.75 | 0.04 → 0.71 | 0.24 → 0.73 |
| 成对的差（95 % 范围） | +0.61（+0.35 到 +0.86） | +0.67（+0.27 到 +1.05） | +0.50（+0.24 到 +0.75） |
| **判据一** | 过 | 过 | 过 |
| 一步：个数答对、三个频率带的挪动方向 | 和模型 B 逐位相同 | 逐位相同 | 逐位相同 |
| 一步：位置误差的中位数（微米），组合模型 / 模型 B | 10.333 / 10.326 | 9.938 / 9.938（区间上端 11.120 / 11.127） | 10.176 / 10.181 |
| 配上的真实的团换了的样本（6589 条里） | 4 条 | 2 条 | 3 条 |
| 保持段结束时的位置误差（微米），组合模型 / 模型 B | 10.9 / 10.7 | 9.5 / 11.3 | 10.1 / 10.0 |
| 同上，成对的差（95 % 范围） | +0.2（−2.2 到 +0.4） | −1.8（−3.0 到 +0.3） | +0.1（−1.3 到 +2.4） |
| **判据二** | 过（连推过；一步的位置误差差在检验的配对上、不逐位相同，用户定为算过） | 同左 | 同左 |

保持段 47 个、27 条运行；种子 2 的模型 B（和配它的组合模型）有一个保持段某一步没有答案，那一列是在 46 个上算的。

### 对照表：为什么不在同一个模型里学形状

给论文补充材料用，英文。每格 = 这个模型的数（括号里是和模型 B 种子 0 成对比的差，和它的 95 % 范围）；加粗 = 范围整个在变差的一边。同样的表在 `figures/20261217_shape_net/TABLE_SHAPE_COMPARISON.md`。

| Model | Whole-hold rank correlation ↑ | Direction, 0.1–0.3 MHz ↑ | Direction, 0.35–0.95 MHz ↑ | Direction, 1.0–2.75 MHz ↑ | Position error, 0.1–0.3 MHz (µm) ↓ | Position error, 0.35–0.95 MHz (µm) ↓ | Position error, 1.0–2.75 MHz (µm) ↓ | Cluster count right (%) ↑ |
|---|---|---|---|---|---|---|---|---|
| Analytic field only, seed 0 | 0.14 | 0.68 | 0.60 | 0.82 | 14.9 | 38.2 | 8.3 | 88.5 |
| S1, scaled shape loss, weight 1 | 0.50 (+0.37; +0.09 to +0.66) | 0.69 (+0.00; −0.07 to +0.06) | 0.62 (+0.02; −0.02 to +0.06) | 0.82 (+0.00; −0.01 to +0.01) | 17.0 (+2.1; −0.6 to +7.8) | 37.1 (−1.0; −5.7 to +1.8) | 8.1 (−0.1; −0.4 to +0.2) | 88.3 (−0.1; −0.4 to +0.2) |
| S2, + rollout training, weight 1 | 0.67 (+0.53; +0.29 to +0.80) | **0.55 (−0.14; −0.21 to −0.06)** | **0.51 (−0.09; −0.13 to −0.04)** | **0.81 (−0.01; −0.02 to −0.00)** | **19.3 (+4.4; +1.8 to +7.7)** | 40.8 (+2.6; −0.9 to +7.0) | 8.5 (+0.3; −0.1 to +0.6) | 88.3 (−0.1; −0.4 to +0.1) |
| S3, + shape history, weight 1 | 0.56 (+0.42; +0.19 to +0.66) | **0.53 (−0.15; −0.25 to −0.05)** | **0.50 (−0.10; −0.15 to −0.05)** | **0.78 (−0.04; −0.05 to −0.03)** | **21.8 (+6.9; +2.8 to +9.4)** | 42.2 (+4.1; −0.5 to +7.4) | **9.0 (+0.7; +0.4 to +1.1)** | 88.3 (−0.2; −0.4 to +0.1) |
| S1, scaled shape loss, weight 2 | 0.50 (+0.37; +0.14 to +0.62) | **0.10 (−0.58; −0.68 to −0.49)** | **0.38 (−0.22; −0.28 to −0.15)** | **0.79 (−0.03; −0.04 to −0.02)** | **25.0 (+10.1; +4.8 to +13.1)** | **51.2 (+13.1; +5.9 to +16.9)** | **9.8 (+1.5; +1.1 to +1.9)** | 88.1 (−0.3; −0.8 to +0.1) |
| S2, + rollout training, weight 2 | 0.54 (+0.41; +0.16 to +0.69) | **0.32 (−0.37; −0.49 to −0.27)** | **0.47 (−0.13; −0.20 to −0.07)** | **0.79 (−0.03; −0.04 to −0.01)** | **20.2 (+5.2; +2.1 to +10.9)** | **47.2 (+9.0; +3.6 to +14.9)** | **9.4 (+1.1; +0.8 to +1.5)** | 88.2 (−0.3; −0.6 to +0.1) |
| S3, + shape history, weight 2 | 0.61 (+0.48; +0.21 to +0.74) | **0.39 (−0.29; −0.38 to −0.20)** | **0.52 (−0.09; −0.14 to −0.04)** | **0.81 (−0.01; −0.02 to −0.00)** | **21.3 (+6.4; +2.5 to +13.1)** | **44.5 (+6.4; +0.7 to +9.2)** | **9.2 (+1.0; +0.5 to +1.3)** | 88.4 (−0.1; −0.4 to +0.3) |
| Analytic field only + shape network, seed 0 | 0.75 (+0.61; +0.35 to +0.86) | 0.68 (+0.00; +0.00 to +0.00) | 0.60 (+0.00; +0.00 to +0.00) | 0.82 (+0.00; +0.00 to +0.00) | 14.9 (+0.0; +0.0 to +0.0) | 38.2 (+0.0; +0.0 to +0.0) | 8.3 (+0.0; +0.0 to +0.0) | 88.5 (+0.0; +0.0 to +0.0) |

Each cell: the model's value; in parentheses, the paired difference from Analytic field only, seed 0 and its 95% bootstrap confidence interval (test runs resampled). Bold: the interval lies entirely on the worse side. Whole-hold rank correlation over 47 trap holds from 27 test runs; direction and cluster count over all test samples in scope; position error on the 6,206 clusters matched by every model in the table and by the no-change prediction. The six models of the previous list (S1–S3, two loss weights) were each trained with one seed only.

上一版的三档在两种权重下都换来了形状（整段排序相关 0.50–0.67），但除了 S1 权重 1，都在挪动方向或位置上退步；组合模型形状最高（0.75），挪动方向、个数和模型 B 相同，同一批团上的位置差到小数点后一位相同。

### 图

`figures/20261217_shape_net/fig_field_seeds.png`（PDF 同名，7.16 英寸宽，字嵌在里面）。版式按清单的文字做：清单说一起交来的示例图 `field_seeds_three_bands.png` 在电脑上没有找到。五个面板都画四种方法。组合模型答的位置就是配的模型 B 的，所以面板 a、b 上它的柱子、白圆点、竖线和模型 B 的完全一样，画出来是为了让人一眼看到：接上小网络，挪动的本事没有变差。b 的“同一批团”把组合模型也算在里面，是 5671 个；检验配对时组合模型和模型 B 配上了不同的团的那几条样本，这两个团都不在里面。第 38 节的旧模型（Learned field）只训练了一个种子，也画柱子，用浅灰色，柱子就是这个种子的数，白圆点和竖线同别的方法。图注（英文，n 已经填好）：

> One-step and whole-hold accuracy of the response models on 64 held-out test runs (6,589 samples; steps that start from an already dispersed cluster are excluded). Bars, mean over training seeds (the learned-field model, light grey, was trained with one seed); circles, individual seeds; whiskers, 95% bootstrap confidence intervals from resampling test runs. (a) Cosine similarity between predicted and true cluster displacement, by driving-frequency band. (b) Median position error by driving-frequency band, evaluated on the clusters for which all models returned a matched prediction (n = 5,671); dashed lines, no-change prediction. In a and b, the model with the shape network uses the positions of the analytic-field-only model and therefore shows the same values. (c) Accuracy of the predicted sign of the one-step aspect-ratio change, for test samples in which a designed trap is aimed at the main cluster during holds at 2.0–2.75 MHz (n = 419–437, depending on the model); dashed line, majority-class prediction. (d) Share of those samples predicted as elongating; dashed line, ground truth. (e) Spearman rank correlation between predicted and true aspect-ratio change over whole trap holds (n = 47 holds from 27 runs), with each model rolled forward on its own predictions.

和清单给的图注比，改了一处：清单写的是 “the model with the shape network is identical to the analytic-field-only model”。组合模型答的形状和模型 B 不同，一步检验里的位置误差也因为配对差在小数点后第二、三位（见上面判据二），所以不说两个模型“相同”，改成 “uses the positions of the analytic-field-only model and therefore shows the same values”：在 a、b 用的这批团上，两个模型的数逐位相同。c 的 n：模型 A、B 和组合模型是 437（种子 2 的是 436），第 38 节的旧模型是 419（它的答案配上主要的团的样本少一些）。

### 结构图（`figures/20261217_shape_net_architecture/`）

两张图，画法、配色和第 16 节的响应模型结构图是同一套，图上的数都从组合模型种子 0 的 `TRAINING.json` 和它配的模型 B 的 `TRAINING.json` 读。图上不写“模型 B”这种只在本工程里有意义的叫法：模型 B 写作 Response model（响应模型），声场公式层写作 Analytic field layer（和 `fig_field_seeds` 里 “Analytic field only” 的叫法一致）。符号避开重名：长、宽、面积用 L、W、A，所以驱动强度写 D、音调写 ν、这一步的时长写 τ、通道壁的修正写 κ。a 里旋钮的线照模型 B 实际读的画：这一步的旋钮 a^t（音调、时长、16 片各自的强弱和先后）全部进声场公式层；进响应模型的那条线只标 ν、τ、D（上一步、这一步各一份）和 κ，因为模型 B 从旋钮里只读这几样（还有一个“有没有上一步”的标记），16 片各自的强弱和先后只经过声场公式层、变成每个团那里的 f_i 才进模型。s_i^t 是每个团的 9 个数，连同这个团上一步挪了多少（响应模型读它，小网络不读）。

- `fig_shape_net_architecture`（7.2 × 5.0 英寸）：a 组合模型走一步的两道路（上面是不再训练的响应模型，下面是形状小网络和形状的更新）；b 形状小网络本身（15 个输入按来源分四组，每个小方块是一个数 → 减均值、除以标准差 → 两层各 128 个单元 → 5 个数 → 乘输出的标准差 → 5 个变化）；c 5 个变化怎样加到现在的形状上；d 训练（虚线框 = 只在训练时用）。
- `fig_shape_net_overview`（4.7 × 2.4 英寸）：a 单独一张，排得窄一些：响应模型画成一个方框（不分三块），图例分两行，下一步的输入放到右下角。给幻灯片或只放一张流程图时用。

图注（英文）：

> Architecture of the response model with the shape network. (a) One prediction step. Upper path, the frozen response model (843,116 parameters). s_i^t, state of cluster i at step t (position, ln A, ln L, ln W, orientation vector q, waist and solidity) together with its displacement over the previous step; a^t, actuation at step t (frequency, step duration, and amplitude and phase of each of the 16 transducers). The analytic field layer, which has no trainable parameters, computes from a^t the local field f_i at the position of each of the four clusters. The response model takes s_i^t and f_i, the frequency ν, step duration τ and drive level D (log10 of the summed squared transducer amplitudes) of steps t−1 and t, and the wall-correction strength κ (how strongly the channel walls slow the clusters, drawn at random for each simulated run), and returns four slots (cluster state ŝ_k and presence confidence ô_k); the amplitudes and phases of the individual transducers reach it only through the analytic field layer. Lower path: the shape network takes the main cluster s_0^t, the local field at its position f_0, the drive level D and the frequency ν of step t, and κ, and returns five changes Δ, which the shape update adds to the current shape using the loose direction n of the local field. If exactly one slot is answered, its shape is replaced by the updated shape; all other outputs are those of the response model. In rollout, the output is the input of the next step. (b) Shape network: 15 inputs grouped by source (one square per number), standardized, two hidden layers of 128 units with GELU and a linear output layer; the 5 outputs are rescaled by their standard deviations σ (19,205 parameters). (c) Shape update: the changes of ln L, ln W and ln A are added to the current values; the orientation vector q is shifted along n and across n, and its size is set by the new length-to-width ratio. q and n are written in the doubled-angle form (a vector at angle 2θ for an axis at angle θ), so n⊥, n turned by 90° in this form, stands for an axis at 45° to the loose direction. (d) Training (dashed, used in training only): L1 loss between the predicted (Δ̂) and the simulated (Δ*) changes, each scaled by its standard deviation over the training samples; 39,230 training and 6,761 validation samples, AdamW, 120 epochs, the epoch with the lowest validation loss kept; the response model is not retrained.

`fig_shape_net_overview` 单独用时，图注取上面 (a) 那一段。

### 自检：清单给的数哪些对上了

- **已通过（对上了）**
  - 改动 0：已经分散的步 1449 个，样本 5078 条；训练去掉 3676 条（剩 40367 条），验证 551 条（剩 6935 条），测试 851 条（剩 6589 条）；走散的那一步 263 步（164 条运行）都留着；测试保持段 54 个剩 47 个、27 条运行，线形 11、转过去的线形 15、点形 21，真实变长的 66.0 %，猜它不动的整段误差 0.140；阈值取 0.75 时去掉 14.9 %，取 0.25 时 3.5 %。不带范围时和以前逐位相同：模型 B 种子 0 的拷贝在机器上不带范围重跑三项检验，三个 JSON 和三个 npz 里原有的数组都和存着的逐位相同（新多出来的只有 `inside`、`end_position_error_um`）。
  - 改动 1：训练样本 39230 / 6761 条，参数 19205 个；连推时每一步都换了形状（不带范围的 54 个保持段，种子 0，一共 380 步，每一步模型 B 都正好答一个团）；种子 2 的模型 B 有一段没有答案，46 段。
  - 改动 2：带范围以后，模型 B 种子 0 和上一版六个模型的整段排序相关、三个频率带的挪动方向和清单的一览表相同，只有两处差在四舍五入的边上（S2 权重 1 的 0.35–0.95 MHz 是 0.5149，表里 0.52；S2 权重 2 的 1.0–2.75 MHz 是 0.7948，表里 0.80）；模型 A 三个种子 0.11、0.36、0.18；保持段结束时的位置误差，模型 B 10.7、11.3、10.0 微米，组合模型 10.9、9.5、10.1 微米。
  - 改动 3：面板 c、d，小网络说对 74–76 %、模型 B 种子 0 62.7 %、真实变长 57.9 %；答“变长”小网络 63–67 %、模型 B 种子 0 81.9 %。一步的形状误差（5763 条）逐位对上。
- **接近，没有逐位对上**：组合模型的整段排序相关，种子 0 是 0.75（清单 0.73），种子 1、2 是 0.71、0.73（相同）；不带范围的 54 段上 0.69、0.65、0.64（清单 0.65、0.66、0.64）；成对的差 +0.61、+0.67、+0.50（清单 +0.60、+0.67、+0.49）。我的理解：小网络是照清单的设置重新训练的，网络一开始的参数、样本的顺序和清单的草稿代码不同，差别在这一层。
- **没有逐位相同、用户定为算过**：判据二的一步那一项的位置误差（原因见上面的“结果”）。
- **未运行**：并排图和示例图 `field_seeds_three_bands.png` 对照（没有找到这张图）。

### 例子动画

用组合模型种子 0 不带范围的答案（`PREDICTIONS.npz`），按第 41 节的挑法（`reliability`）在 64 条测试运行里挑了答得可靠的、不可靠的各三条：**可靠的是种子 335、359、367，不可靠的是种子 439、511、311**。挑的两个数里，“方向”看的是位置，位置是模型 B 的，所以 64 条运行每一条的方向都和第 41 节的相同；“变形”看的是小网络答的形状。画法同第 41 节（连着放；深橙色的椭圆 = 模型答的这一步结束时的团，现在的 = 实心圆点加黑色细实线）。文件在 `figures/20261217_shape_net_reliability_cases/`：`test_case_run_<种子>.mp4`（六个都是 31 秒，每秒 30 拍）、各自最后一刻的 PNG 和 PDF、`fig_case_selection.png`（64 条测试运行各一个点，挑中的六条标了种子）、`TEST_CASES.json`。

六条运行的数（都只算跟着的团；“位置差”是中位数，单位微米；各列的意思同第 41 节）：

| 类别 | 种子 | 这条运行是什么 | 方向（用了几步；45° 以内 / 指到反方向一侧的步数） | 变形（排序相关） | 形状明显变了的步里，变长还是变圆答对的 | 长宽比的误差：模型 / 猜它不动 | 位置差：模型 / 猜它不动 |
|---|---|---|---|---|---|---|---|
| 可靠 | 335 | 14 步设计步、16 步随机步；9 步低于 1 MHz | 0.96（29 步；28 / 0） | 0.75 | 15 步里 13 步 | 0.064 / 0.081 | 5.1 / 15.8 |
| 可靠 | 359 | 25 步设计步、1 步捞回来的一步、4 步随机步；2 步低于 1 MHz | 0.92（20 步；18 / 0） | 0.80 | 15 步里 14 步 | 0.061 / 0.117 | 1.6 / 4.7 |
| 可靠 | 367 | 30 步都是设计步；5 步低于 1 MHz | 0.97（24 步；24 / 0） | 0.71 | 16 步里 14 步 | 0.119 / 0.165 | 12.1 / 25.9 |
| 不可靠 | 439 | 30 步都是随机步；7 步低于 1 MHz | 0.36（18 步；8 / 5） | 0.24 | 13 步里 8 步 | 0.088 / 0.085 | 15.3 / 21.5 |
| 不可靠 | 511 | 17 步设计步、13 步随机步；16 步低于 1 MHz | 0.22（17 步；9 / 6） | 0.38 | 20 步里 13 步 | 0.163 / 0.199 | 8.7 / 9.8 |
| 不可靠 | 311 | 30 步都是随机步；17 步低于 1 MHz | 0.56（17 步；10 / 4） | 0.39 | 17 步里 12 步 | 0.120 / 0.135 | 40.3 / 46.7 |

- **这一组和第 41 节挑出来的不同，是因为“变形”变了。** 64 条运行各自的变形（排序相关），中位数从模型 B 的 0.30 升到 0.54；形状明显变了的步里，变长还是变圆答对的从 906 步里 586 步（64.7 %）升到 690 步（76.2 %）；长宽比的误差小于“猜它不动”的运行从 41 条升到 57 条。第 41 节不可靠的三条里，127、207 这次的变形是 0.62、0.73，不再排在后面；439 仍在不可靠的三条里（0.16 → 0.24），它的长宽比误差仍不比“猜它不动”小。
- **不可靠的三条里，两条整条都是随机步；低于 1 MHz 的步有 7、16、17 步**（可靠的三条是 9、2、5 步）。311 的跟着的团在第 5、10 步以后找不到，中途换了四次团，它的位置差也是六条里最大的。
- **画面上的一处遮挡**：b 的比例尺按第 41 节的版式固定在右上角，底下垫着半透明的白底；团走到这个角上时会被盖住一部分（比如 511 的最后一刻，右上角那个近邻），盖住的部分仍看得见。

**四种做法并排的挑选图** `figures/20261217_shape_net_reliability_cases/fig_case_selection_methods.png`（PDF 同名，183 毫米宽）：同样的两个数，第 38 节的旧模型、模型 A、模型 B、组合模型各取种子 0，一个模型一个面板排成一行。四个面板的轴范围、刻度、网格都一样（横轴 −0.25 到 1.05，纵轴 −0.35 到 1.05，刻度每 0.5 一个，网格线每 0.25 一条），每个面板宽约 1.39 英寸、高 1.40 英寸，面板之间空 0.22 英寸；图例在四个面板正上方居中排成一行；字母和方法名都只占一行、在同一条基线上（d 的名字长，伸到右边距里）。每个面板里黑框白心的菱形加横竖两条线 = 64 条运行两个数各自的中位数和四分位范围（中间一半的运行落在哪里）。只有组合模型的面板（d）标出挑中的六条，别的面板没有绿点和粉点；标签离它自己的点最近，放不下的用细线连到点上。单张的 `fig_case_selection` 用同样的画法重画了（轴名里不再写 model vs camera，也加了中位数十字）。每个模型每条运行的两个数、中位数和四分位在 `CASE_SELECTION_METHODS.json`。全部 64 条测试运行（括号里是四分位范围）：

| | 第 38 节的旧模型 | 模型 A | 模型 B | 组合模型 |
|---|---|---|---|---|
| 方向（余弦） | 0.44（0.23–0.57） | 0.82（0.74–0.91） | 0.79（0.72–0.90） | 0.79（0.72–0.90） |
| 变形（排序相关） | 0.30（0.09–0.41） | 0.31（0.15–0.48） | 0.30（0.18–0.43） | 0.54（0.40–0.66） |

四种做法里，拿来挑的运行（形状明显变了的步不少于 10 步的）都是 54 条。图注（英文）：

> Per-run reliability of the one-step predictions on the 64 held-out test runs, for seed 0 of each method: (a) learned field, (b) analytic field + commands, (c) analytic field only, (d) analytic field only + shape network. Each point is one test run. x, mean cosine between the predicted and the true displacement of the followed cluster over the steps in which it only moved (by more than 1 µm); y, Spearman rank correlation between the predicted and the true one-step change of ln(length/width) over the steps of the run. Filled grey, runs with at least 10 steps of clear shape change (|Δ ln(length/width)| > 0.05), which were ranked; open grey, runs with fewer such steps. Diamonds with bars, median and interquartile range of all 64 runs along each axis. Green and pink points in d, the three runs with the most and the three with the least reliable predictions of the model in d (smallest and largest sum of the two ranks), shown as case animations. All panels share axis ranges and ticks.

### 读这些数要知道的几件事

- **学到的是排序，不是幅度。** 组合模型的整段误差和“猜它不动”差不多。规划器能据此比较哪种声阱压得更长，还不能据此算出会压长多少。
- **测试保持段只有 47 个，多数是小团**；对准画面里最大的团的只有 14 个。
- **小网络只按一步训练**，它在保持段里的表现靠一步答案的累积；训练样本里含“主要的团裂开、取最大的那一块”的步。
- **“已经分散”的阈值 0.5 是定的**，没有比较过。
- **组合模型的一步检验里有几条样本配对和模型 B 不同**（见判据二），所以按 `CHECK_SCOPE.json` 比较组合模型和模型 B 的位置误差时，差在小数点后第二、三位。

### 各处改了什么

- 新文件：`worldmodel/model/shape_net.py`、`configs/shape_net.json`；`models/20261217_shape_net/run_checks.sh`（给已有的模型带范围跑三项检验）、`run_shape_net.sh`（训练小网络，再给组合模型跑带范围和不带范围的三项检验）、`configs/shape_net_seed0.json`（1、2；只改了随机种子的拷贝）。
- `data.py`：`largest_fraction`、`data.scope`。`net.py`：`answered`（从 `check.py` 挪过来，几个程序共用）；声场的原始量拆成单独的 `field_raw`（组合模型把算好的原始量交给模型 B，不算两遍）。`field.py`：声场“松”的方向拆成单独的 `LocalField.loose`（小网络也用）。这两处拆分不改模型 B 的答案（上面“不带范围时逐位相同”核对过）。
- `check.py`、`check_by_tag.py`、`check_holds.py`：见上。`figures/field.py`：`seeds`。`figures/test_cases.py`：`fig_case_selection` 的标签和轴名；画一个面板的部分拆成 `selection_panel`，加了几个模型排成一行的 `selection_row`（命令 `selection`，用法见第 4 节）；每个面板加了中位数和四分位范围的十字；`place_labels` 多了一条：不画细线时，离字最近的得是它自己的点。
- 新文件 `worldmodel/figures/shape_net_architecture.py`：结构图（用法见第 4 节）。
- 没有动：仿真器、生成器、样本、模型 A 和 B 的参数、训练程序。

### 文件在哪里

- `models/20261217_shape_net/field_no_plates_shape_net_seed0`（`seed1`、`seed2` 同样）：`shape_net.pt`、`TRAINING.json`、`BASE.json`（配的是哪个模型 B），带范围的 `CHECK_SCOPE.json`、`PREDICTIONS_SCOPE.npz`、`CHECK_BY_TAG_SCOPE.json`、`.npz`、`CHECK_HOLDS_SCOPE.json`、`.npz`，和不带范围的同样六个文件。`logs/` 是机器上的日志。
- 其余 13 个模型：各自文件夹里多了带 `_SCOPE` 的六个文件；原来的检验结果没动。
- `figures/20261217_shape_net/`：`fig_field_seeds.png`、`.pdf`，`FIELD_SEEDS.json`（图上的数、两批“同一批团”、成对的差、判据、一步的形状误差、对照表），`TABLE_SHAPE_COMPARISON.md`。
- `figures/20261217_shape_net_reliability_cases/`：例子动画（见上）、四种做法并排的挑选图 `fig_case_selection_methods.png`、`.pdf` 和它的数 `CASE_SELECTION_METHODS.json`。
- `figures/20261217_shape_net_architecture/`：结构图 `fig_shape_net_architecture.png`、`.pdf`，单独的 a `fig_shape_net_overview.png`、`.pdf`，图上用到的数 `SHAPE_NET_ARCHITECTURE.json`。
- 这一节的代码、三个组合模型（小网络参数、训练记录、两种检验结果、设置、日志、脚本）、其余 13 个模型带范围的检验结果、三个图文件夹的 PNG、JSON 和六个例子动画 12-17 同步到了 GitHub（`OZAKI39/trial_shape_change`）。不带的：各模型的 `.npz`（能由模型参数和样本重算）、图的 `.pdf`（和 `.png` 是同一张图）、`TABLE_SHAPE_COMPARISON.md`（同样的表在上面的对照表和 `FIELD_SEEDS.json` 里）。例子动画画的六条测试运行，每条运行各自的文件都带（种子 311、335、367、511 是这次新加进同步清单的，359、439 前面已有）。

## 44. 响应模型的改动清单“形状变化的幅度按档次来学、按档次来评”：五档、档次头、三个种子合抽的概率和档次范围（2026-12-18；训练和检验在另租的机器上跑，图和动画在笔记本上画）

**这一节记的是 12-18 那份清单（“响应模型的改动清单：形状变化的幅度按档次来学、按档次来评（12-18）”）的实现和结果。** 第 43 节的组合模型学会了“哪一段压得更长”（排序），没学会“压长多少”（幅度）：整段误差和“猜它不动”差不多。这一版不再拿一个连续的数去学幅度，而是：把一整段的变化分成五档；在形状小网络后面接一个只训练它自己的“档次头”，学一步里长宽比变化的分布；一整段落在哪一档的概率由抽样连推得到，三个种子合起来；再用验证运行的保持段定出交给控制器的“档次范围”。模型 B、形状小网络一个参数都没动，组合模型平时的输出和连推都和第 43 节逐位相同；数据、仿真器、声场公式层都没动，没有重新造数据。检验时还查出整段检验接保持段的办法有毛病（有的段半路换成了别的团，见“结果”最后一条），改成按团的编号接以后，这一节和第 42、43 节的整段数都重算了；下面的数都是改好的接法算的，按原来的接法算的那一套（和清单的原型对得上）记在“自检”里。

**结果。**

- **判据一过了：其余输出不变。** 三个种子、三个检验程序、带范围和不带范围，原有的每个数都和第 43 节的组合模型逐位相同，JSON 只多出新的键（`levels`）。种子 0 第一次不带范围的检验有几个数在最后几位上不同，同样的命令重算以后逐位相同，第一次的文件留着（见“自检”）。保持段改了接法、各模型都重算以后又核对了一次：带档次头的模型和组合模型的整段检验，除了档次的概率，三个种子带范围、不带范围都逐位相同。
- **判据二过了：整段的档次概率比基础概率准。** 三个种子合抽，45 个测试保持段上：五档的对数损失 0.872，基础概率 1.438，差 −0.567（95 % 范围 −0.766 到 −0.390）；“至少变长”的 Brier 分数 0.129，基础概率 0.235，差 −0.106（−0.169 到 −0.042）。两个范围都整个在 0 以下。
- **判据三过了：档次范围的覆盖不太低。** 在 52 个验证段上定阈值的 90 % 档次范围，45 个测试段里真实的档落在范围里的有 40 段，88.9 %（79.3 % 到 95.7 %），要求不低于 80 %；范围平均 1.84 档。
- **按原来的接法算，三条也都过了**（清单的原型也是这样算的）：对数损失减基础概率 −0.534（−0.726 到 −0.362），Brier 分数减基础概率 −0.099（−0.163 到 −0.026），覆盖 42 / 46 = 91.3 %（81.9 % 到 98.0 %）。
- **三条都过了，默认的模型换成了带档次头的组合模型种子 0**（`models/20261218_shape_levels/field_no_plates_shape_levels_seed0`，写在首页）。档次的概率和档次范围要三个种子一起算，所以三个种子的文件夹都要在。
- **只报告：最可能的一档。** 合抽时概率最大的那一档就是真实那一档的，45 段里 25 段，55.6 %（39.4 % 到 67.7 %）；永远答“基本不变”是 44.4 %。
- **只报告：整段的五档答对率（新的 d 格）。** 各模型连推一次（不抽样），说的档和真实的档相同的比例：组合模型 54.3 %、54.3 %、60.0 %，模型 B 32.6 %、43.5 %、40.0 %，永远答“基本不变”43.5 %、43.5 %、44.4 %；组合模型没有一段说反（真实变长却说变圆，或者反过来），模型 B 说反的有 6.5 %、4.3 %、0。档次头不改连推，这些数就是组合模型的。
- **只报告：概率偏向“变长”，测试段上偏得比清单说的略多。** 抽样连推的平均值比真实的整段变化高（ln(长/宽) 计）：测试段 +0.076、+0.067、+0.056，验证段 +0.029、+0.015、+0.040（清单说两组都是 0.04–0.07）；连推一次偏得少（测试段 +0.019、+0.012、+0.006）。可靠性表里测试段中间那一组明显偏高（说 0.46，实际 0.20）。
- **保持段改成了按团的编号接。** 整段检验（`check_holds.holds`）原来按（运行，第几步）找下一步“声阱对着主要的团”的样本，同一步有两条以上时只留最后一条，于是有的段半路换成了另一个团：训练运行 334 段里 17 段、验证运行 54 段里 3 段、测试运行 47 段里 5 段（原来例子动画里不可靠的 151 就是一段）。现在只接主要的团的编号接得上的那一条，没有一段再换团；带范围的段数变成训练 329、验证 52、测试 46。所有有整段检验的模型都重算了：各模型的整段排序相关大多略升，组合模型 0.80、0.76、0.77（原来 0.75、0.71、0.73），第 43 节的判据照样过（见“保持段改了接法以后，第 42、43 节的整段数”）。

叫法：

- **五档（档次）**：一个保持段从第一步开始到最后一步结束，ln(长/宽) 变了多少，记作 Δa。第 0 档“明显变圆”Δa ≤ −0.40；第 1 档“变圆”−0.40 < Δa ≤ −0.10；第 2 档“基本不变”|Δa| < 0.10；第 3 档“变长”0.10 ≤ Δa < 0.40；第 4 档“明显变长”Δa ≥ 0.40。0.40 约等于长宽比变成 1.5 倍，一眼看得出来；0.10 约 1.1 倍，几乎不加声的步里一步的晃动有 87 % 在它以内（清单的依据）。
- **档次头**：接在形状小网络第二层的 128 个数后面的小网络（128 → 64 → 56），答“这一步长宽比的变化落在 56 个小格（箱）里各有多大概率”。箱从 −0.675 到 +0.725，每个宽 0.025，五档的界线正好落在箱边上。
- **抽样连推**：连推时每一步长宽比的变化不用小网络答的那一个数，而是按档次头给的概率抽一个箱、再在箱里随便取一个数；大小的变化仍用小网络的。一个保持段这样推 100 份，看 100 份的结尾落在各档的份数。
- **合抽**：三个种子各推 100 份、合起来 300 份算概率；种子之间答得不一样的地方，也算进了概率。一档的概率 = (这一档的份数 + 0.5) ÷ (份数 + 2.5)，加 0.5 免得哪一档是 0。
- **基础概率**：不看模型，按训练运行的保持段里各档占的比例给概率：0.082、0.185、0.359、0.234、0.140（329 段）。
- **对数损失**：给真实那一档的概率取 −ln，再对各段平均；越小越准。**Brier 分数**：“至少变长”（第 3、4 档）的概率和“真的至少变长了没有”（是 1、否 0）之差的平方的平均；越小越准。
- **档次范围**：交给控制器的“这一段会落在这几档”。校准过的（采用）= 在 52 个验证段上定阈值，让真实的档落在范围里的平均约 90 %（共形预测：每段每一档按合抽的概率打一个分，分数小的档在分布的中间；把验证段上真实那一档的分数从小到大排，第 ⌈53 × 0.9⌉ = 48 小的当阈值，一段的范围就是分数不超过阈值的那几档）。不校准的 = 两头各去掉 5 %。
- **可靠性表**：按“至少变长”的概率把段分成三组（0–1/3、1/3–2/3、2/3–1），看每组说的平均概率和实际至少变长的比例对不对得上。

### 这一版改了什么

- **改动 1：五档写在一处**（`worldmodel/model/clumps.py`）：`LEVEL_EDGES = (0.10, 0.40)`、`LEVELS = 5`、`elongation_level(delta)`。检验程序和图都调用它。
- **改动 2：档次头**（新文件 `worldmodel/model/level_head.py`、`configs/level_head.json`；`worldmodel/model/shape_net.py`）。软标签：以真实的一步 Δa 为中心、标准差 0.75 个箱宽的高斯落在各箱里的面积（第一个、最后一个箱向外延到无穷）；损失是交叉熵；AdamW，学习率 1e-3，权重衰减 1e-3，每一批按余弦降到 0，120 遍，每批 256 条，留下验证交叉熵最小的一遍。样本和形状小网络的相同（训练 39230 条、验证 6761 条），种子 k 的头接在种子 k 的组合模型上。组合模型（`WithShapeNet`）把小网络第二层的 128 个数只算一次，交给小网络的最后一层，也交给档次头；有档次头时多返回 `aspect_bins`（这一步落在 56 个箱里的概率）。开关 `draw_aspect` 默认关着；打开时这一步的 Δa 从 `aspect_bins` 里抽，Δln 长 = Δs + Δa / 2、Δln 宽 = Δs − Δa / 2（Δs 是小网络答的大小的变化），随机数由调用的一方给，能重现。`load_model` 见到 `level_head.pt` 就把头接上，并核对里面存的五档界线和 `clumps` 的相同。
- **改动 3：整段检验加上档次**（`worldmodel/model/check_holds.py`）。所有模型都多算三个数：档次答对率、平均差几档、说反的比例，对照是永远答“基本不变”。有档次头的模型再抽样连推：每段 100 份，种子 k 的随机数种子测试段用 100 + k、验证段用 200 + k；中途答不出团的那份不算，一半以上的份答不出，这一段就不算；给出这个种子自己的五档概率和对数损失、Brier 分数（只报告）。验证运行的保持段（52 个）照样连推一次、抽样 100 份，给改动 4 用。`CHECK_HOLDS*.json` 多一个键 `levels`；`CHECK_HOLDS*.npz` 多存每段的五档概率、100 份的整段变化，验证段的加前缀 `val_`。算这几个数的 `level_record` 画图的程序也用。
- **改动 3 的第 1 项：第 43 节的六个模型（模型 B 和组合模型各三个种子）带范围重跑了整段检验**，它们的 `CHECK_HOLDS_SCOPE.json`、`.npz` 换成了多出档次指标的新文件：原有的键和数组逐位相同，只多出新的。换之前的 12 个文件留在 `models/20261218_shape_levels/logs/check_holds_scope_before_levels/`（按原来的路径放）。
- **改动 4：三个种子合抽**（新文件 `worldmodel/model/check_levels.py`）。读三个种子的 `CHECK_HOLDS_SCOPE.npz`，按序号对齐保持段并核对起点相同；一段在三个种子里都算，合抽才算它（测试段 45 段，种子 2 少一段）。算概率的指标、档次范围（阈值取 n 个验证段的分数里第 ⌈(n + 1) × 0.9⌉ 小的，52 段时是第 48 小）、可靠性表、不校准的范围；区间都按测试运行整条重抽 300 次。写 `models/20261218_shape_levels/CHECK_LEVELS_SCOPE.json`、`.npz`。
- **改动 5：图和表**（`worldmodel/figures/field.py` 的 `seeds`）。d 格换成整段的五档答对率，虚线是每种方法各个种子的“永远答基本不变”的平均；a、b、c、e 格不变。原来 d 格的数（一步里说“变长”的比例）、档次的三个数、每个种子和合抽的概率、档次范围、可靠性表进表。按改好的接法画的图和表在 `figures/20261218_shape_levels_same_cluster/`；`figures/20261218_shape_levels/` 是按原来的接法画的，留着；第 43 节的都不覆盖。
- **保持段的接法**（清单里没有，检验时查出来的）：`check_holds.holds` 接下一步时只找主要的团的编号接得上的那条样本（下一条的 `before_id[0]` 等于这一条的 `after_id[0]`），原来是按（运行，第几步）找、同一步只留最后一条。一步里会有几条样本都算“声阱对着主要的团”，是因为这一步声阱对准的粒子分在了几个团里，每条样本只在自己的四个团里比（全部样本里 4325 个（运行，步）有 121 个是这样）；这个定义没改，改的只是怎么往下接。所有有整段检验的 19 个模型（第 38 节的旧模型、模型 A、模型 B、第 42 节的六个、组合模型、带档次头的模型）带范围、不带范围都重跑了整段检验，再重跑合抽和 `hold_paths`（`models/20261218_shape_levels/run_same_cluster.sh`，机器上用了约 5 分半钟）。重跑之前的 79 个文件（各模型的 `CHECK_HOLDS*.json`、`.npz`，`CHECK_LEVELS_SCOPE.*`、`HOLD_PATHS_SCOPE.npz`）留在 `models/20261218_shape_levels/logs/check_holds_before_same_cluster/`（按原来的路径放）。
- **例子动画要的两样**（清单里没有，为了按档次挑例子、画整段的档次）：新文件 `worldmodel/model/hold_paths.py`，存每个保持段每一步以后真实的、连推一次的、抽样连推 100 份的长宽比变化；为此 `check_holds.py` 的连推（`roll`）多返回每一步的答案，抽样（`sampled`）多返回每一步的变化，检验的结果不变（下面“自检”核对过）。`worldmodel/figures/test_cases.py` 加了 `levels` 的挑法和画法（见“例子动画”）。

### 训练

| 种子 | 最好的一遍 | 验证交叉熵 | 清单的原型 | 在机器上训练一个头 |
|---|---|---|---|---|
| 0 | 第 34 遍 | 2.7601 | 第 32 遍，2.760 | 7.3 秒 |
| 1 | 第 33 遍 | 2.7557 | 第 36 遍，2.758 | 7.3 秒 |
| 2 | 第 32 遍 | 2.7481 | 第 31 遍，2.747 | 7.4 秒 |

参数 11896 个；训练样本一步 Δa 的第 1、第 99 百分位是 −0.657、+0.717，98.1 % 落在箱的范围里。一个种子从训练到带范围、不带范围各跑完三项检验（含抽样连推）在机器上用了约 1 分钟 45 秒（8 个核）；合抽约 1 秒；第 43 节六个模型的整段检验每个约 2 秒。

### 判据

| 判据 | 按团的编号接（采用） | 原来的接法 | 要求 | |
|---|---|---|---|---|
| 一：其余输出不变 | 三个种子 × 三个检验程序 × 带不带范围，原有的数逐位相同，JSON 只多出 `levels`；`shape_net.pt` 和第 43 节的逐字节相同；改了接法以后，带档次头的模型和组合模型的整段检验除档次的概率外逐位相同 | 同左（不含最后一条） | 逐位相同 | 过 |
| 二：五档对数损失 − 基础概率 | −0.567（−0.766 到 −0.390） | −0.534（−0.726 到 −0.362） | 95 % 范围整个 < 0 | 过 |
| 二：“至少变长”的 Brier − 基础概率 | −0.106（−0.169 到 −0.042） | −0.099（−0.163 到 −0.026） | 95 % 范围整个 < 0 | 过 |
| 三：校准过的 90 % 档次范围，测试段的覆盖 | 40 / 45，88.9 %（79.3 % 到 95.7 %） | 42 / 46，91.3 %（81.9 % 到 98.0 %） | 不低于 80 % | 过 |

### 每个种子各自的、合抽的概率（测试段；括号里是 95 % 范围）

| | 段数 | 五档对数损失 | 减基础概率 | “至少变长”的 Brier | 减基础概率 | 最可能的一档答对 |
|---|---|---|---|---|---|---|
| 种子 0 | 46 | 0.890 | −0.549（−0.710 到 −0.396） | 0.129 | −0.110（−0.166 到 −0.047） | 52.2 % |
| 种子 1 | 46 | 0.983 | −0.456（−0.653 到 −0.274） | 0.140 | −0.099（−0.155 到 −0.034） | 52.2 % |
| 种子 2 | 45 | 0.845 | −0.593（−0.798 到 −0.397） | 0.123 | −0.112（−0.176 到 −0.052） | 60.0 % |
| **合抽** | 45 | 0.872（0.716 到 1.008） | −0.567（−0.766 到 −0.390） | 0.129（0.083 到 0.173） | −0.106（−0.169 到 −0.042） | 55.6 %（39.4 % 到 67.7 %） |
| 基础概率 | 45 | 1.438 | — | 0.235 | — | 永远答“基本不变”44.4 % |

种子之间差得不少（对数损失 0.845–0.983），合抽比单个种子的平均好一些。

### 档次范围（合抽）

| | 校准过的 90 %（采用） | 不校准（两头各去掉 5 %） |
|---|---|---|
| 阈值 | 0.731 | 0.95 |
| 测试段覆盖 | 40 / 45，88.9 % | 45 / 45，100 % |
| 验证段覆盖 | 用来定阈值 | 51 / 52 |
| 测试段的范围平均几档 | 1.84（1.74 到 1.95） | 2.98（2.76 到 3.17） |
| 范围全在“变长、明显变长”里：段数（其中真的至少变长的） | 13（12） | 7（7） |

不校准的范围太宽（平均近 3 档，五档里占了一大半），校准过的不到 2 档，覆盖仍在 90 % 上下。范围全在第 3、4 档的 13 段里有 12 段真的至少变长：控制器只在这种时候把一段当作“会变长”，13 次里错 1 次。

### 可靠性表（合抽的“至少变长”的概率；每格：段数，说的平均概率 → 实际的比例）

| 给的概率 | 验证段（52 段） | 测试段（45 段） |
|---|---|---|
| 0–1/3 | 19 段，0.09 → 0.00 | 16 段，0.20 → 0.12 |
| 1/3–2/3 | 13 段，0.53 → 0.46 | 15 段，0.46 → 0.20 |
| 2/3–1 | 20 段，0.91 → 0.95 | 14 段，0.89 → 0.86 |

两头两组大致对得上；中间那一组测试段明显偏高（说 0.46，实际 0.20），验证段也偏高一些（0.53 → 0.46），每组只有 13–16 段。清单试过整体平移等几种事后改概率的办法，都没让测试段的对数损失变好，所以不加校准层，交给控制器的是档次范围（见“读这些数要知道的几件事”）。

### 整段的五档答对率（新的 d 格）和挪进表里的一步的数

| 方法 | 段数 | 档次答对率 | 永远答“基本不变” | 平均差几档 | 说反 | 一步里说“变长”的比例（真实） |
|---|---|---|---|---|---|---|
| 第 38 节的旧模型 | 42 | 40.5 % | 42.9 % | 0.98 | 16.7 % | 11.5 %（58.7 %） |
| 模型 A 种子 0 / 1 / 2 | 46 | 39.1 / 39.1 / 45.7 % | 43.5 % | 0.83 / 0.78 / 0.78 | 4.3 / 0 / 4.3 % | 46.9 / 57.2 / 56.1 %（57.9 %） |
| 模型 B 种子 0 / 1 / 2 | 46 / 46 / 45 | 32.6 / 43.5 / 40.0 % | 43.5 / 43.5 / 44.4 % | 0.87 / 0.78 / 0.80 | 6.5 / 4.3 / 0 % | 81.9 / 61.6 / 39.2 %（57.9 / 57.9 / 57.8 %） |
| 组合模型种子 0 / 1 / 2 | 46 / 46 / 45 | 54.3 / 54.3 / 60.0 % | 43.5 / 43.5 / 44.4 % | 0.46 / 0.46 / 0.40 | 0 | 64.3 / 63.2 / 67.2 %（同上） |

带档次头的模型不抽样时和组合模型逐位相同，所以图里不另画一种方法。组合模型连推一次比永远答“基本不变”高 11–16 个百分点，没有一段说反；模型 A、B 和旧模型在永远答“基本不变”上下（32.6–45.7 % 对 42.9–44.4 %）。“平均差几档”，永远答“基本不变”是 0.78–0.81，模型 A、B 0.78–0.87，组合模型 0.40–0.46。

### 保持段改了接法以后，第 42、43 节的整段数

带范围的测试保持段原来 47 段，现在 46 段（27 条运行；线形 11、转过去的线形 15、点形 20；一段 4–12 步），真实变长的 67.4 %（原来 66.0 %），“猜它不动”的整段误差 0.133（原来 0.140）；不带范围的原来 54 段（31 条运行），现在 52 段（31 条运行）。没换团的段（带范围 42 段、不带范围 48 段）上，真实的整段变化逐位相同。整段排序相关（括号里是 95 % 范围）：

| 模型 | 带范围：原来 47 段 → 现在 46 段 | 和种子 0 的模型 B 成对的差（带范围）：原来 → 现在 | 不带范围：原来 54 段 → 现在 52 段 | 整段误差的中位数（带范围）：原来 → 现在 |
|---|---|---|---|---|
| 第 38 节的旧模型 | 0.11 → 0.05（−0.24 到 0.32） | — | 0.11 → 0.05 | 0.186 → 0.168 |
| 模型 A 种子 0 / 1 / 2 | 0.11 / 0.36 / 0.18 → 0.17 / 0.45 / 0.25 | — | 0.09 / 0.26 / 0.10 → 0.12 / 0.33 / 0.15 | 0.144 / 0.166 / 0.119 → 0.130 / 0.142 / 0.110 |
| 模型 B 种子 0 / 1 / 2 | 0.14 / 0.04 / 0.24 → 0.22 / 0.12 / 0.28 | — | 0.13 / 0.06 / 0.21 → 0.20 / 0.13 / 0.24 | 0.170 / 0.185 / 0.164 → 0.128 / 0.122 / 0.125 |
| S1，权重 2 / 权重 1 | 0.50 / 0.50 → 0.53 / 0.48 | +0.37 / +0.37 → +0.31（+0.08 到 +0.57）/ +0.26（−0.00 到 +0.56） | 0.39 / 0.40 → 0.43 / 0.37 | 0.152 / 0.118 → 0.140 / 0.118 |
| S2，权重 2 / 权重 1 | 0.54 / 0.67 → 0.61 / 0.68 | +0.41 / +0.53 → +0.39（+0.12 到 +0.68）/ +0.46（+0.23 到 +0.74） | 0.47 / 0.59 → 0.55 / 0.62 | 0.132 / 0.124 → 0.119 / 0.116 |
| S3，权重 2 / 权重 1 | 0.61 / 0.56 → 0.73 / 0.60 | +0.48 / +0.42 → +0.50（+0.25 到 +0.77）/ +0.37（+0.14 到 +0.65） | 0.49 / 0.51 → 0.60 / 0.55 | 0.131 / 0.150 → 0.122 / 0.140 |
| 组合模型种子 0 / 1 / 2 | 0.75 / 0.71 / 0.73 → 0.80（0.66 到 0.89）/ 0.76（0.54 到 0.87）/ 0.77（0.59 到 0.88） | 和各自的模型 B：+0.61 / +0.67 / +0.50 → +0.58（+0.35 到 +0.84）/ +0.63（+0.31 到 +0.98）/ +0.49（+0.23 到 +0.74） | 0.69 / 0.65 / 0.64 → 0.74 / 0.69 / 0.66 | 0.139 / 0.134 / 0.144 → 0.100 / 0.125 / 0.123 |

- **第 43 节的判据照样过。** 组合模型和各自的模型 B 成对的差，三个种子的 95 % 范围都不含 0（形状学会了）；保持段结束时的位置误差，成对的差 +0.10（−1.36 到 +0.51）、−0.72（−2.21 到 +0.09）、−0.14（−1.41 到 +0.13）微米，没有一个整个落在变差的一边。默认模型的选择不受影响。
- **第 42 节的判据没有按新的接法重判**（那一版清单已经停了；它的判据用的是不带范围的段和这里没有算的成对的差）。上表里各档的数只供对照。
- **整段误差**：组合模型种子 0 是 0.100，比“猜它不动”的 0.133 低；种子 1、2 是 0.125、0.123，差不多。没有算成对的范围，不下结论；第 43 节“学到的是排序，不是幅度”这句话按原来的接法写的，这一节的档次指标才是看幅度的。

### 图（`figures/20261218_shape_levels_same_cluster/`）

`fig_field_seeds.png`（PDF 同名，7.16 英寸宽，字嵌在里面）：五个面板和第 43 节的一样，只有 d 换了（纵轴 Level accuracy (%)，小标题 Whole-hold aspect-ratio change, 5 levels）；每种方法上面一小段虚线是它各个种子的“永远答基本不变”的平均。d、e 两格和表里整段的数按改好的接法算，a、b、c 格和一步的数和第 43 节的相同。`FIELD_SEEDS.json` 多了 `levels`、`level_holds`、`level_unchanged`、`level_head`；`TABLE_SHAPE_COMPARISON.md` 在对照表后面多了四张英文表（五档、档次概率、档次范围、可靠性表），给论文补充材料用。`figures/20261218_shape_levels/` 里是按原来的接法画的同样的图和表，留着对照。图注（英文，n 已经填好）：

> One-step and whole-hold accuracy of the response models on 64 held-out test runs (6,589 samples; steps that start from an already dispersed cluster are excluded). Bars, mean over training seeds (the learned-field model, light grey, was trained with one seed); circles, individual seeds; whiskers, 95% bootstrap confidence intervals from resampling test runs. (a) Cosine similarity between predicted and true cluster displacement, by driving-frequency band. (b) Median position error by driving-frequency band, evaluated on the clusters for which all models returned a matched prediction (n = 5,671); dashed lines, no-change prediction. In a and b, the model with the shape network uses the positions of the analytic-field-only model and therefore shows the same values. (c) Accuracy of the predicted sign of the one-step aspect-ratio change, for test samples in which a designed trap is aimed at the main cluster during holds at 2.0–2.75 MHz (n = 419–437, depending on the model); dashed line, majority-class prediction. (d) Accuracy of the predicted level of the whole-hold change of ln(length/width) over trap holds of four or more steps at 2.0–2.75 MHz, with each model rolled forward once on its own predictions (n = 42–46 holds, depending on the model); five levels with edges at ±0.10 and ±0.40; dashed lines, always predicting the middle level (“unchanged”), averaged over the seeds of each method. (e) Spearman rank correlation between predicted and true aspect-ratio change over whole trap holds (n = 42–46 holds from 27 runs, depending on the model), with each model rolled forward on its own predictions.

### 自检：清单给的数哪些对上了（按原来的接法；清单的原型也是这样算的）

- **已通过（逐位对上）**
  - 改动 1：保持段的五档分布，训练运行 334 段 28 / 64 / 120 / 76 / 46，验证运行 54 段 5 / 11 / 13 / 11 / 14，测试运行 47 段 3 / 6 / 17 / 13 / 8；基础概率 0.0838 / 0.1916 / 0.3593 / 0.2275 / 0.1377。
  - 改动 2：参数 11896 个，训练 39230 条、验证 6761 条；`aspect_bins` 每行相加是 1（6589 条测试样本，最大的出入 3e-7）；`draw_aspect` 关着时其余输出和组合模型逐位相同（判据一）。
  - 改动 3 的自检表（第 43 节的六个模型，带范围）：永远答“基本不变”36.2 / 36.2 / 37.0 %、平均差 0.872 / 0.872 / 0.870；模型 B 29.8 / 36.2 / 32.6 %、0.936 / 0.915 / 0.913、说反 8.5 / 6.4 / 2.2 %；组合模型 51.1 / 46.8 / 54.3 %、0.489 / 0.553 / 0.478、说反 0；基础概率的对数损失 1.486，Brier 0.254 / 0.254 / 0.251；测试保持段 4 步的 14 段、6–12 步的 33 段。
  - 改动 5：d 格的虚线 36.2 / 36.2 / 37.0 %；模型 B 和组合模型在 d 格的柱子等于上一条的数；a、b、c、e 格和第 43 节的图一样（e 格 0.75 / 0.71 / 0.73），画图程序从存着的 `CHECK_HOLDS_SCOPE.npz` 算的档次指标和检验程序 JSON 里的逐位相同。
  - 连推的两处改动（为例子动画）没有改检验的结果：`hold_paths` 重算的每段 100 份的结尾、连推一次的结尾、真实的整段变化，和三个种子 `CHECK_HOLDS_SCOPE.npz` 里存的逐位相同。
- **接近，没有逐位对上**：最好的一遍和验证交叉熵（见“训练”）；每个种子和合抽的概率指标、档次范围、可靠性表（下表）。清单说正式训练换了随机数的顺序，抽样也有随机性，数会略有出入；合抽的对数损失、Brier 分数和它们减基础概率的差，和原型的都差在 0.02 以内。

| 按原来的接法 | 实现的 | 清单的原型 |
|---|---|---|
| 合抽的对数损失，减基础概率 | 0.952，−0.534（−0.726 到 −0.362） | 0.968，−0.518（−0.700 到 −0.354） |
| 合抽的 Brier 分数，减基础概率 | 0.152，−0.099（−0.163 到 −0.026） | 0.157，−0.094（−0.157 到 −0.029） |
| 单个种子的对数损失 | 1.036、0.977、0.938 | 0.989、1.036、0.956 |
| 单个种子的 Brier 分数 | 0.158、0.150、0.151 | 0.149、0.166、0.156 |
| 合抽时最可能的一档答对 | 50.0 %（46 段里 23 段） | 48 % |
| 校准过的档次范围：阈值，测试段覆盖，平均几档 | 0.774，42 / 46，1.98 | 0.76，41 / 46，1.96 |
| 同上，范围全在第 3、4 档的段数（其中真的至少变长的） | 12（11） | 13（12） |
| 不校准的范围：测试段覆盖，验证段覆盖，平均几档 | 45 / 46，52 / 54，2.93 | 46 / 46，52 / 54，3.07 |
| 同上，范围全在第 3、4 档的段数（其中真的至少变长的） | 7（7） | 6（6） |
| 可靠性表，验证段三组 | 20 段 0.10 → 0.00，14 段 0.55 → 0.43，20 段 0.92 → 0.95 | 19 段 0.10 → 0.00，13 段 0.53 → 0.46，22 段 0.90 → 0.86 |
| 可靠性表，测试段三组 | 16 段 0.20 → 0.19，15 段 0.44 → 0.27，15 段 0.88 → 0.87 | 13 段 0.18 → 0.15，19 段 0.45 → 0.32，14 段 0.89 → 0.86 |
| 抽样连推的平均减真实，测试段 / 验证段 | +0.057、+0.055、+0.042 / +0.028、+0.035、+0.044 | 两组都是 0.04–0.07 |

- **改了接法以后的核对（已通过）**
  - 新接法下没有一段换团：带范围的训练 329 段、验证 52 段、测试 46 段，相邻两步主要的团的编号都接得上；（运行，步，主要的团）在 4468 条“声阱对着主要的团”的样本里各不相同，接下一步时不会有两条可选。
  - 没换团的段（带范围 42 段、不带范围 48 段）上，19 个模型的真实的整段变化逐位相同；连推一次的整段变化最多差 1.4e-6，结束时的位置误差最多差 5.6e-4 微米。我的理解：一起算的段换了几段，一批里矩阵相乘的累加顺序跟着变，差在浮点数的最后几位。
  - 带档次头的模型和组合模型的整段检验，除了档次的概率（`levels` 里的 `probabilities`、`validation`），三个种子带范围、不带范围都逐位相同（判据一）。
  - “概率偏向变长”的算法先用原来的文件重算，和原来报的数逐位相同，再用在新文件上。
  - 改之前只读已存的结果估过一次（去掉换了团的段，不重推）：对数损失减基础概率 −0.585、Brier 分数减基础概率 −0.105、覆盖 36 / 41 = 87.8 %；改好重算的是 −0.567、−0.106、88.9 %，结论相同。
- **种子 0 第一次不带范围的检验，有几个数在最后几位上不同。** 机器上第一次跑种子 0 不带范围的三项检验时，`PREDICTIONS.npz` 里第 6035–6037 条样本的数在最后几位上和第 43 节的不同，和模型无关的数组也有出入（`reference` 最大差 0.0032，`still_terms` 一个数差 9.5e-7）；种子 1、2 和所有带范围的文件都逐位相同。同样的三项检验先在一份拷贝里、再在原处重跑，都和第 43 节逐位相同。第一次的 9 个文件（`CHECK.json`、`PREDICTIONS.npz`、`CHECK_BY_TAG.json`、`.npz`、`CHECK_HOLDS.json`、`.npz` 和 3 个日志）留在 `models/20261218_shape_levels/logs/seed0_unscoped_first_run/`。原因没有查到；我的猜测：租的机器上偶发的浮点计算不确定，因为连和模型无关的数组也变了，不是档次头的问题。判据只用带范围的结果，这件事不影响判据。

### 例子动画（`figures/20261218_shape_levels_same_cluster_cases/`）

这一版的预测是“一整段落在哪一档”，所以例子按保持段挑、按保持段放（`test_cases ... levels`）。用默认模型（带档次头的组合模型种子 0）不带范围的一步答案（`PREDICTIONS.npz`，和组合模型的逐位相同）。保持段按改好的接法，只看三个种子都算进来的 45 个测试保持段：

- **可靠**：真实的档在校准过的档次范围里、又不是“基本不变”的段（21 段；“基本不变”的段看不出形状变了）里，合抽给真实那一档的概率最大的三段。
- **不可靠**：真实的档不在档次范围里的段（5 段）里，给真实那一档的概率最小的三段。
- 一条运行只挑一段。

| 类别 | 运行（种子） | 第几步（从 1 数） | 真实的整段变化（档） | 合抽的五档概率（第 0–4 档） | 档次范围 | 抽样连推：中位数（5–95 %） |
|---|---|---|---|---|---|---|
| 可靠 | 359 | 4–13 | +0.738（第 4 档） | 0.00 / 0.00 / 0.00 / 0.02 / 0.98 | 第 4 档 | +0.73（+0.45 到 +1.28） |
| 可靠 | 343 | 1–7 | +0.796（第 4 档） | 0.00 / 0.00 / 0.00 / 0.09 / 0.90 | 第 4 档 | +0.61（+0.35 到 +1.06） |
| 可靠 | 135 | 7–10 | −0.115（第 1 档） | 0.06 / 0.88 / 0.05 / 0.01 / 0.00 | 第 1 档 | −0.28（−0.42 到 −0.09） |
| 不可靠 | 15 | 5–15 | −0.630（第 0 档） | 0.11 / 0.40 / 0.30 / 0.14 / 0.04 | 第 1–2 档 | −0.11（−0.53 到 +0.33） |
| 不可靠 | 55 | 1–12 | +0.049（第 2 档） | 0.00 / 0.01 / 0.16 / 0.61 / 0.22 | 第 3 档 | +0.23（+0.02 到 +0.77） |
| 不可靠 | 119 | 3–9 | −0.171（第 1 档） | 0.00 / 0.17 / 0.46 / 0.29 / 0.07 | 第 2–3 档 | +0.02（−0.20 到 +0.42） |

- 可靠的三段：概率集中在一档，范围只有一档，真实的就在那一档。135 的真实变化 −0.115 刚过“变圆”的界线 −0.10。
- 不可靠的三段：15 真实明显变圆，模型说变圆或基本不变，方向对、幅度不够；55 真实基本不变，模型说变长，正是“概率偏向变长”的样子；119 的团贴着通道壁，这一段一直是点形声阱，第一步（第 3 步）里它和最近的一个团并成了一个（样本里 `merge` 为真，并完以后的团里约四分之一的泡来自那个团），这一步里长宽比一下冲到 2 左右、步末 1.63，后面六步慢慢变圆，整段从 1.32 变成 1.11（−0.171，变圆），模型说基本不变或变长。
- 范围外没挑的两段：运行 7 第 1–4 步（+0.654）和运行 151 第 27–30 步跟着小团的那段（+0.796），都是真实明显变长、范围只有“变长”一档（给第 4 档的概率 0.21、0.24），和 15 一样方向对、幅度不够。
- 按原来的接法挑中过运行 151 第 27–30 步（+0.737），那一段第 1 步跟的是一个大团、第 2–4 步跟的是一个小团。改了接法以后它分成两段、各跟一个团：大团那段 +0.090（基本不变），在范围（第 2–3 档）里；小团那段就是上一条说的。所以不可靠的第三段换成了 119。
- 45 段来自 26 条运行，12 条运行有两段以上；151、159、487 各有两段是同样的几步、跟着两个不同的团（声阱对准的粒子分在两个团里，每个团各自接成一段）。动画只放挑中的那一段。

**动画怎么放。** 每段一个 `test_case_run_<种子>_steps_<AA>-<BB>.mp4`：只放这一段的几步（一步 1 秒，最后多停 1 秒），跟着的团就是这一段声阱对着的团，它常常不是画面里最大的那个。a–d 的画法同第 41、43 节（深橙色椭圆 = 模型答的这一步结束时的团，现在的 = 实心圆点加黑色细实线）。版面下面多一行 e：左边是合抽的五档概率，一档一根横条（五档一样高），深的在档次范围里、浅的不在，这一段放完以后真实落在的那一档框上蓝框；右边横轴和 d 对齐，纵轴是从这一段第一步之前起 ln(长/宽) 变了多少（线性，范围按这一段画出来的数取，至少到 ±0.5），深橙色的两层带是三个种子抽样连推 300 份每一步以后的 5–95 %、25–75 %，深橙色的点是种子 0 的模型连推一次的，蓝线是相机看到的，随着放映往前画；虚线是四条档的界线。概率和连推都是这一段开始时定下的，所以一开始就全画上。每段最后一刻另存 PNG 和 PDF。

`fig_level_holds.png`（PDF 同名）：45 个保持段一段一个点，挑中的六段标了运行。图注（英文）：

> Whole-hold aspect-ratio change on the 45 test trap holds counted for all three seeds. x, true change of ln(length/width) from the start to the end of the hold; y, median of the 300 sampled rollouts pooled over three seeds (100 per seed; the aspect-ratio change of each step drawn from the level head), with whiskers spanning the 5th–95th percentiles. Dashed lines, level edges (±0.10, ±0.40); grey diagonal, prediction equal to the truth. Filled grey, true level inside the calibrated 90% level range; open, outside. Green, the three holds picked as reliable (true level inside the range and not “unchanged”; largest pooled probability of the true level); pink, the three picked as unreliable (true level outside the range; smallest probability of the true level); one hold per run.

动画 e 行的图注（英文）：

> (e) Whole-hold aspect-ratio change. Left, pooled probability of each of the five levels (dark, inside the calibrated 90% level range; light, outside); blue frame, true level, shown once the hold has been played. Right, change of ln(length/width) since the start of the hold: shaded bands, 5–95% and 25–75% of the 300 sampled rollouts pooled over three seeds; orange points, one rollout of the seed-0 model without sampling; blue line and points, camera, revealed as the movie plays; dashed lines, level edges.

每段的数（概率、范围、真实的和抽样的变化、挑法）和全部 45 段的同样的数在 `TEST_CASES.json` 的 `selection` 里。

### 读这些数要知道的几件事

- **段很少。** 测试段 45–46 段、验证段 52 段，一个测试段就占 2 % 多，范围宽；可靠性表每组只有 13–20 段。
- **保持段的接法改过。** 原来按（运行，第几步）接、同一步只留最后一条，有的段半路换成了别的团（见“结果”最后一条）；现在只接主要的团的编号接得上的那一条，一段从头到尾跟着一个团。声阱对准的粒子分在几个团里的那些步，每个团都算“声阱对着主要的团”，各自接成一段，这个定义没有改。
- **概率偏向“变长”。** 抽样连推的平均值比真实的高：测试段 0.056–0.076、验证段 0.015–0.040（见上面“结果”），测试段的上头略超过清单说的 0.04–0.07；连推一次偏得少。可靠性表测试段中间那一组说得明显偏高。所以交给控制器的是档次范围，不是概率本身。
- **档次范围的 90 % 是平均意义上的。** 它说的是很多段平均约 90 % 落在范围里，不是每一段都有 90 % 的把握；要求用的时候的段和定阈值的段来自同样的条件。验证段也用来挑档次头训练的那一遍，阈值可能略偏小；测试段覆盖 89 %，影响不大。
- **界线是选的。** 0.40 按看得出来定，0.10 按仿真里不加声时的晃动定；到了真机上，要按相机量出的晃动重定“基本不变”的界线。换界线不用重训档次头（只要新界线落在 0.025 的整数倍上），但改动 3、4 的数要重算。
- **一步不单独评。** 一步的变化只作为档次头学习的单位；一步的分布准不准，只通过整段的结果间接检查。
- **只给长宽比分档**，面积和朝向不分档。形状小网络的状态更新仍是连续的数，只供连推用。
- **规划器的计算量。** 合抽时每个候选指令要连推约 300 份（三个种子各 100 份）；份数能不能减，到做规划器时再定。
- **只在仿真数据上量过**；到了真机上，概率准不准要重新查。

### 各处改了什么

- 新文件：`worldmodel/model/level_head.py`、`worldmodel/model/check_levels.py`、`worldmodel/model/hold_paths.py`、`configs/level_head.json`；`models/20261218_shape_levels/configs/level_head_seed0.json`（1、2；只改了随机种子的拷贝）、`run_holds.sh`（给已有的模型带范围重跑整段检验）、`run_levels.sh`（训练档次头，新文件夹上带范围、不带范围各跑三项检验，再合抽）、`run_same_cluster.sh`（保持段改了接法以后，给点名的模型带范围、不带范围重跑整段检验，再合抽、重存 `hold_paths`）。三个脚本里的 Python 路径是机器上的。
- `clumps.py`：五档。`shape_net.py`：`WithShapeNet` 接档次头、`aspect_bins`、`draw_aspect`，`load_model` 读 `level_head.pt`。`check_holds.py`：见上，`holds` 改成按团的编号接。`figures/field.py`：`seeds` 的 d 格和四张表。`figures/test_cases.py`：`levels` 的挑法和画法；`place_labels` 多了一个可选的参数：线上取的点，字的框不压它们，连到点上的细线可以跨过；d 格“Centre error”那一行（对数纵轴）的数都在两个整十倍之间时，改在 2、5 这类位置标数（原来这时纵轴上一个数也没有，119 这一段就是这样）。
- 没有动：仿真器、生成器、样本、模型 A 和 B、形状小网络的参数、`check.py`、`check_by_tag.py`。

### 文件在哪里

- `models/20261218_shape_levels/field_no_plates_shape_levels_seed0`（`seed1`、`seed2` 同样）：`level_head.pt`、`shape_net.pt` 和 `BASE.json`（从种子 k 的组合模型原样复制）、`TRAINING.json`，带范围和不带范围的三项检验结果（`CHECK*.json`、`PREDICTIONS*.npz`、`CHECK_BY_TAG*`、`CHECK_HOLDS*`）。
- `models/20261218_shape_levels/`：合抽的 `CHECK_LEVELS_SCOPE.json`、`.npz`，例子动画用的 `HOLD_PATHS_SCOPE.npz`，`configs/`、三个脚本，`logs/`（机器上的日志；`same_cluster/` 是改了接法以后重跑的日志；`seed0_unscoped_first_run/`；`check_holds_scope_before_levels/`；`check_holds_before_same_cluster/` 是改接法之前的 79 个文件）。
- 有整段检验的 19 个模型（第 38 节的旧模型、模型 A、模型 B、第 42 节的六个、组合模型、带档次头的模型）：`CHECK_HOLDS.json`、`.npz` 和 `CHECK_HOLDS_SCOPE.json`、`.npz` 都是按改好的接法重算的。
- `figures/20261218_shape_levels_same_cluster/`：`fig_field_seeds.png`、`.pdf`，`FIELD_SEEDS.json`，`TABLE_SHAPE_COMPARISON.md`（按改好的接法）。
- `figures/20261218_shape_levels_same_cluster_cases/`：例子动画（见上）。
- `figures/20261218_shape_levels/`、`figures/20261218_shape_levels_cases/`：同样的图、表和动画，按原来的接法画的，留着对照（原来的例子里有一段是接错了团的运行 151）。
- 这一节的代码、三个带档次头的模型（档次头的参数，拷过来的 `shape_net.pt` 和 `BASE.json`，训练记录，带范围和不带范围的三项检验结果，设置、日志、三个脚本；`logs/` 里重跑之前留下的检验结果只带 JSON）、19 个模型按改好的接法重算的整段检验结果、四个图文件夹的 PNG、JSON 和十二个例子动画，12-18 同步到了 GitHub（`OZAKI39/trial_shape_change`）。不带的：各模型的 `.npz`（`CHECK_HOLDS*.npz`、`CHECK_LEVELS_SCOPE.npz`、`HOLD_PATHS_SCOPE.npz`、`PREDICTIONS*.npz` 等，能由模型参数和样本重算）、图的 `.pdf`（和 `.png` 是同一张图）、`TABLE_SHAPE_COMPARISON.md`（同样的数在 `FIELD_SEEDS.json` 里）。例子动画画的七条测试运行（种子 15、55、119、135、151、343、359），每条运行各自的文件都带（359 前面已有，其余六条是这次新加进同步清单的）。

## 45. 多算一批只用来检验的运行：档次范围稳不稳、“偏向变长”是不是真的（2026-12-18；运行和检验在另租的机器上跑，图在笔记本上画）

**为什么做、做了什么。** 第 44 节的检验只有 45 个测试保持段、52 个验证保持段，一个测试段就占 2 % 多：档次范围的覆盖 88.9 % 的 95 % 范围从 79 % 到 96 %，“概率偏向变长”也只有几个数。用户 12-18 同意多生成一批数据，把测试段、验证段各加到一两百段再看。按第 38 节那一批的设置另算了 256 条运行：种子 512–1535 里除以 8 余 6、余 7 的。照模型配置的分组规则（余 6 进验证组、余 7 进测试组），新运行全落在验证组和测试组里，训练组一条不加。新运行和原来的 512 条合成一份样本，默认模型（带档次头的组合模型）的三个种子在上面重做带范围的整段检验，再合抽。模型一个参数都没动，没有重训；仿真器、生成器的设置没动；第 44 节的结果文件都不覆盖。

**结果。**

- **这一批算完了，没有出错。** 256 条里 252 条走完 30 步，没有被仿真器停下的，也没有要减半重算的步；没走完的 4 条都是 25–50 个粒子的小运行，按生成器的规矩停下。一共 7633 步样本，30.84 核小时，从启动到运行全部算完 1 小时 37 分钟（同时 24 条）。
- **原来的部分没有变。** 合起来的样本里原来 512 条的那部分，两个样本文件逐列、逐位和原来的相同。新的检验结果里，原来的 46 个测试段、52 个验证段是同样的段（运行、起止的样本、真实的整段变化都相同），连推一次的整段变化和第 44 节差不到 1e-6。
- **段多了。** 测试段（三个种子都算的）从 45 段变成 168 段，新的 123 段来自 72 条新的测试运行；验证段从 52 段变成 130 段，新的 78 段。
- **档次范围的 90 % 稳。** 第 44 节定的阈值（0.731）在新的 123 个测试段上包住 109 段，88.6 %（83.2 % 到 93.8 %）。用全部 130 个验证段重定的阈值是 0.747：新测试段上包住 112 段，91.1 %（85.8 % 到 95.4 %）；全部 168 个测试段上包住 152 段，90.5 %（86.3 % 到 94.4 %）。两种阈值下范围平均都是 1.8 档左右，覆盖都远高于 80 % 的要求。
- **概率照样比基础概率准。** 新测试段上：五档对数损失减基础概率 −0.650（−0.801 到 −0.508），“至少变长”的 Brier 分数减基础概率 −0.113（−0.151 到 −0.073）；最可能的一档答对 63.4 %，永远答“基本不变”是 35.8 %。
- **“偏向变长”是真的，在测试段上。** 抽样连推的平均值比真实的整段变化高：新测试段上三个种子平均 +0.061（+0.029 到 +0.096），全部测试段 +0.062（+0.036 到 +0.088），范围整个在 0 以上；ln(长/宽) 多 0.06，约等于一整段的长宽比多说了 6 %。验证段上小一些：+0.033（+0.000 到 +0.065）。可靠性表里测试段三组都说得偏高（说 0.17、0.47、0.91，实际 0.07、0.34、0.85）；第 44 节中间那一组“说 0.46，实际 0.20”，段多了以后是“说 0.47，实际 0.34”。
- **抽样本身会晃。** 抽样连推的随机数是所有段共用的一串，段多了每段分到的随机数就换了，原来的段等于重新抽了一遍：同样的 45 个测试段，在第 44 节的阈值下包住的从 40 段变成 39 段；用同样的 52 个验证段定阈值，从 0.731 变成 0.701。我的判断：每个种子抽 100 份时，阈值本身会晃 0.03 左右，覆盖会差一两段。
- **默认的东西没有换。** 默认模型照旧；交给控制器的档次范围仍按第 44 节的阈值 0.731，换不换成重定的 0.747 留给用户定。后来第 47 节把默认模型换成了 766 条训练运行训的，阈值跟着换成它自己在同样 130 个验证段上定的 0.774，这个问题就不用再定了。

叫法：

- **原来的运行**：第 38 节那一批的 512 条（种子 0–511）。**新运行**：这一节的 256 条（种子 512–1535 里除以 8 余 6、余 7 的）。
- **第 44 节的阈值**：0.731，在原来的 52 个验证段上定的（图里叫 Original range）。**重定的阈值**：0.747，在全部 130 个验证段上定的（图里叫 Recalibrated range）。算法同第 44 节：130 段时取第 ⌈131 × 0.9⌉ = 118 小的分数。
- **偏向“变长”**：每个种子在自己答得出的段上，“抽样连推那几份的平均 − 真实的整段变化”的平均（第 44 节的算法）；三个种子再平均。区间是在这一组自己的运行里，把运行整条有放回地重抽 300 次。

### 怎么算的

- **设置**：`configs/generator.json`，没有另加改动文件，每条 30 步，和第 38 节那一批后算的 459 条相同。启动前核对过：造样本用到的 78 个文件，笔记本上和机器上的 md5 相同；`generator.json` 和仿真器的 `simulate.py` 的 sha256 和第 38 节的记录相同；`generate.py` 是第 38 节为种子 113、510 改过以后的那一版；之后改过的只有 `camera.py`（12-16 改了写法，画面逐位相同，第 41 节）。这些写在 `data/20261218_check_runs/BATCH_RECORD.json`（启动时从 `data/20261218_run_scripts/check_record.json` 拷过去）。
- **启动**：`data/20261218_run_scripts/check_batch.sh`，算法同第 38 节的分两路：按起始状态里泡的总数排（`pretrain_order.py`），快核一路（CPU 0–15，同时 8 条）从泡最多的往下取，慢核一路（CPU 16–31，同时 16 条）从泡最少的往上取；每条运行一个进程、一份日志。
- **合起来的一份**：`data/20261218_check_runs_with_512/runs/` 里放 768 个相对链接（原来的 512 条、新的 256 条），再 `generate collect`、`retake`。文件夹名按种子排，原来的运行排在前面，所以合起来的两个样本文件的前 15262 行、前 58969 行应该和原来的文件逐位相同，后面的行都是新运行的；`data/20261218_run_scripts/same_old_part.py` 逐列核对了这两件事。
- **检验**：三个种子各在 `models/20261218_check_runs/field_no_plates_shape_levels_seed<k>/` 里跑 `check_holds --largest-fraction-min 0.5`（文件夹里的 `shape_net.pt`、`level_head.pt`、`BASE.json` 是指向默认模型文件的链接），再 `check_levels` 合抽。抽样连推的份数和随机数种子同第 44 节（每段 100 份；测试段 100 + k、验证段 200 + k）。训练组没有加运行，基础概率还是训练运行的 329 段算的，和第 44 节的相同。
- **分组和画图**：`worldmodel/figures/check_runs.py`（笔记本上，5 秒）。只读上面的检验结果，按种子分成原来的、新的、全部三组。

### 这一批的数

| | 256 条 |
|---|---|
| 走完 30 步的运行 | 252 |
| 被仿真器停下的运行 | 0 |
| 减半重算的步 | 0 |
| 随机步 / 设计步 / 捞回来的一步 | 3712 / 3767 / 154（48.6 % / 49.4 % / 2.0 %） |
| 核小时 | 30.84 |
| 接着算过的运行 | 0 |
| 有一步算满 4 小时被停下 | 0 |

- 样本一共 7633 步，是计划的 7680 步的 99.4 %；少的 47 步都在下面 4 条没走完的运行里。“主要的团 + 近邻”的样本 29428 条。
- 验证组 128 条运行（3810 步），测试组 128 条（3823 步）。

| 种子 | 起始粒子数 | 怎么结束的 | 留下几步 |
|---|---|---|---|
| 574 | 25 | 画面里连着 3 步没有团 | 25 |
| 679 | 30 | 场里剩不到 4 个粒子 | 14 |
| 783 | 50 | 画面里连着 3 步没有团 | 29 |
| 1006 | 37 | 场里剩不到 4 个粒子 | 5 |

- **用时**：12-18 13:56 UTC 启动，15:33 运行全部算完（1 小时 36 分 45 秒）。算得最久的是种子 671（12764 个泡，45.8 分钟）、919（9501 个泡，43.5 分钟）、1350（14508 个泡，39.8 分钟）。919 的第 9 步一步就算了 35.0 分钟，别的步都不到 1 分钟；这一步算完了，没有减半，整条走完了 30 步。两份样本的 collect、retake 一共 14 秒；三个种子的整段检验 4 分 39 秒、1 分 52 秒、1 分 52 秒（种子 0 的里面含第一次读合起来的样本时算声场的缓存），合抽 1 秒；从启动到全部做完 1 小时 45 分钟。

### 保持段（测试段只算三个种子都算的）

| | 原来的运行 | 新运行 | 全部 |
|---|---|---|---|
| 测试段（来自几条运行） | 45（26） | 123（72） | 168（98） |
| 测试段：线形 / 转过去的线形 / 点形 | 10 / 15 / 20 | 46 / 41 / 36 | 56 / 56 / 56 |
| 测试段真实落在第 0–4 档 | 3 / 5 / 20 / 10 / 7 | 5 / 24 / 44 / 30 / 20 | 8 / 29 / 64 / 40 / 27 |
| 测试段真实至少变长（第 3、4 档） | 37.8 % | 40.7 % | 39.9 % |
| 验证段 | 52 | 78 | 130 |

一段 4–12 步，新旧一样。测试段一共 169 段，有一段种子 2 答不出、不算（运行 423 的那一段，第 44 节就是它）；验证段一共 131 段，有一段新的种子 1 答不出、不算。

### 档次范围（合抽；括号里是 95 % 范围）

| 测试段 | 第 44 节的阈值 0.731：包住，覆盖，平均几档 | 重定的阈值 0.747：包住，覆盖，平均几档 |
|---|---|---|
| 原来的（45 段） | 39，86.7 %（76.7 % 到 93.8 %），1.80 | 40，88.9 %（78.5 % 到 96.1 %），1.87 |
| 新的（123 段） | 109，88.6 %（83.2 % 到 93.8 %），1.76 | 112，91.1 %（85.8 % 到 95.4 %），1.80 |
| 全部（168 段） | 148，88.1 %（83.2 % 到 93.0 %），1.77 | 152，90.5 %（86.3 % 到 94.4 %），1.82 |

- 阈值随验证段变多少（只报告）：同样的 52 个原来的验证段重新抽样以后是 0.701，只用新的 78 个验证段是 0.765，全部 130 段是 0.747。
- 重定的阈值下，范围全在“变长、明显变长”里的测试段有 49 段，其中 44 段真的至少变长（第 44 节是 13 段里 12 段）。
- 不校准的范围（两头各去掉 5 %）：168 个测试段全包住，平均 2.99 档；验证段 130 段里包住 128 段。

### 概率（测试段；括号里是 95 % 范围）

| | 段数 | 五档对数损失 | 减基础概率 | “至少变长”的 Brier | 减基础概率 | 最可能的一档答对 | 永远答“基本不变” |
|---|---|---|---|---|---|---|---|
| 原来的 | 45 | 0.861 | −0.578（−0.767 到 −0.400） | 0.129 | −0.106（−0.168 到 −0.042） | 55.6 %（38.7 % 到 69.3 %） | 44.4 % |
| 新的 | 123 | 0.821 | −0.650（−0.801 到 −0.508） | 0.129 | −0.113（−0.151 到 −0.073） | 63.4 %（53.3 % 到 73.3 %） | 35.8 % |
| 全部 | 168 | 0.832 | −0.631（−0.764 到 −0.491） | 0.129 | −0.111（−0.144 到 −0.074） | 61.3 %（53.4 % 到 69.8 %） | 38.1 % |

基础概率的对数损失 1.438、1.471、1.463，Brier 分数 0.235、0.242、0.240。第 44 节的两条判据（95 % 范围整个在 0 以下）在三组上都满足。

### 偏向“变长”和可靠性表

| 抽样连推的平均 − 真实的整段变化 | 原来的 | 新的 | 全部 |
|---|---|---|---|
| 测试段，种子 0 / 1 / 2 | +0.072 / +0.071 / +0.053 | +0.068 / +0.065 / +0.049 | +0.069 / +0.067 / +0.050 |
| 测试段，三个种子平均 | +0.065（+0.000 到 +0.133） | +0.061（+0.029 到 +0.096） | +0.062（+0.036 到 +0.088） |
| 验证段，种子 0 / 1 / 2 | +0.024 / +0.019 / +0.042 | +0.042 / +0.022 / +0.041 | +0.035 / +0.021 / +0.042 |
| 验证段，三个种子平均 | +0.029（−0.027 到 +0.095） | +0.035（−0.004 到 +0.074） | +0.033（+0.000 到 +0.065） |
| 连推一次（不抽样），测试段，种子 0 / 1 / 2 | +0.019 / +0.012 / +0.006 | +0.038 / +0.024 / +0.022 | +0.033 / +0.021 / +0.018 |

| “至少变长”的概率（每格：段数，说的平均概率 → 实际的比例） | 测试段，原来的 | 测试段，新的 | 测试段，全部 | 验证段，全部 |
|---|---|---|---|---|
| 0–1/3 | 17 段，0.21 → 0.06 | 52 段，0.16 → 0.08 | 69 段，0.17 → 0.07 | 57 段，0.12 → 0.04 |
| 1/3–2/3 | 14 段，0.47 → 0.29 | 30 段，0.48 → 0.37 | 44 段，0.47 → 0.34 | 26 段，0.52 → 0.54 |
| 2/3–1 | 14 段，0.89 → 0.86 | 41 段，0.91 → 0.85 | 55 段，0.91 → 0.85 | 47 段，0.90 → 0.85 |

- 原来的 45 段单独看，区间宽到碰到 0；新的 123 段单独看，偏向变长的范围整个在 0 以上，和原来的那一组差不多大。所以第 44 节看到的偏向不是那几十段碰巧，测试段上确实有。
- 验证段偏得少（+0.033 对测试段的 +0.062），两个区间重叠很多，分不出验证段和测试段是不是真的不一样。档次范围是在验证段上校准的，验证段上的偏向已经算进阈值里；测试段偏得多一点，覆盖仍在 90 % 上下。
- 连推一次在新测试段上也略偏向变长（+0.022 到 +0.038），比原来的测试段（+0.006 到 +0.019）多一些。

### 抽样的随机数换了一组：同样的段上数变了多少

抽样连推时，一个种子用一个随机数发生器（`check_holds.sampled`），所有段的所有份一起推，每段分到哪些随机数取决于一共有几段。这一次一起推的测试段从 46 段变成 169 段，原来的每一段分到的随机数都换了，等于重新抽了一遍；连推一次（不抽样）不受影响，和第 44 节差不到 7.2e-7，结束时的位置误差差不到 2.2e-4 微米。同样的 45 个测试段，合抽的五档概率平均差 0.083（五档的差的绝对值加起来；最多 0.205）。

| 同样的段上 | 第 44 节 | 这一次 |
|---|---|---|
| 第 44 节的阈值（0.731）下包住的测试段 | 40 / 45 | 39 / 45 |
| 用同样的 52 个验证段定的阈值 | 0.731 | 0.701 |
| 对数损失（减基础概率） | 0.872（−0.567） | 0.861（−0.578） |
| Brier 分数（减基础概率） | 0.129（−0.106） | 0.129（−0.106） |
| 最可能的一档答对 | 55.6 % | 55.6 % |
| 偏向“变长”，测试段，种子 0 / 1 / 2 | +0.076 / +0.067 / +0.056 | +0.072 / +0.071 / +0.053 |
| 偏向“变长”，验证段，种子 0 / 1 / 2 | +0.029 / +0.015 / +0.040 | +0.024 / +0.019 / +0.042 |

### 图（`figures/20261218_check_runs/`）

`fig_check_runs.png`（PDF 同名，183 毫米宽）：灰 = 原来的运行，蓝 = 新运行，橙 = 全部。a 两种阈值下档次范围的覆盖（虚线 90 %，点线 80 % 的要求）；b 偏向“变长”（柱子 = 三个种子的平均，白点 = 每个种子）；c 可靠性；d、e 对数损失、Brier 分数减基础概率；f 最可能的一档答对（虚线 = 永远答“基本不变”）。图上的数和区间都在同一个文件夹的 `CHECK_RUNS.json` 里。图注（英文，n 已经填好）：

> Whole-hold level predictions of the default response model (analytic field only + shape network + level head; three training seeds pooled) on the original 512 runs and on 256 additional runs generated only for validation and testing. Grey, original runs (seeds 0–511); blue, new runs (seeds 512–1535); orange, all runs. Test holds counted for all three seeds: 45, 123 and 168 (from 26, 72 and 98 runs); validation holds: 52, 78 and 130. Whiskers, 95% bootstrap confidence intervals from resampling runs within each group (300 resamples). (a) Fraction of test holds whose true level lies in the calibrated 90% level range. Original range, threshold calibrated on the 52 validation holds of the original runs; recalibrated range, threshold calibrated on all 130 validation holds. Dashed line, 90% target; dotted line, 80% acceptance criterion. (b) Mean over holds of the sampled-rollout mean minus the true whole-hold change of ln(length/width); bars, mean of the three seeds; circles, individual seeds. (c) Reliability of the pooled probability of “at least longer” (levels 3–4) on test holds in three bins (0–1/3, 1/3–2/3, 2/3–1); grey diagonal, perfect calibration. (d, e) Five-level log loss and Brier score of “at least longer”, each minus the score of the base rates from the training holds; values below zero are better. (f) Fraction of test holds whose most probable level is the true level; dashed lines, always predicting “unchanged”.

### 读这些数要知道的几件事

- **新旧运行是同一份设置、同一个分组规则，只差种子**，所以能合起来看。原来的测试段只有 45 段，单独一组的区间很宽；结论主要看新的和全部。
- **这只是同一个模型在更多段上的检验。** 训练组一条运行没加，模型没重训，所以这一节不说明“数据多了模型会不会更好”。
- **阈值本身会晃**（上一小节）。验证段多了，阈值受个别段的影响小了；每个种子 100 份的抽样带来的晃动不会因为段多而变小，要变小只能多抽几份，这一次没有做。
- **范围按哪个阈值没有改。** 第 44 节的结果文件都没动，重定的阈值和这一节的合抽结果在 `models/20261218_check_runs/CHECK_LEVELS_SCOPE.json`。
- **只在仿真数据上量过**；到了真机上要重新查。

### 各处改了什么

- `worldmodel/model/check_levels.py`：定档次范围阈值的几行提成了函数 `range_threshold`（新图要给几组验证段各定一次）；在第 44 节的三个种子上重跑，`CHECK_LEVELS_SCOPE.json`、`.npz` 和原来的逐位相同。
- 新文件：`worldmodel/figures/check_runs.py`（命令见第 4 节）；`data/20261218_run_scripts/check_batch.sh`、`same_old_part.py`、`check_record.json`。
- 没有动：仿真器、生成器和它的设置、模型的参数、`check_holds.py`、第 44 节的结果文件。

### 文件在哪里

- `data/20261218_check_runs/`：`BATCH_RECORD.json`、`DATASET.json`、`DATASET_MAIN_CLUMP.json`、`dataset.npz`（7633 条）、`dataset_main_clump.npz`（29428 条）；`runs/` 里 256 个运行文件夹，每个有 `RUN.json`、`knobs.npz`、`objects.npz`、`samples.npz`、`start.npz`、`trajectory.npz`（同第 38 节那一批在笔记本上的样子；仿真器每一段的原始输出只在机器上）。
- `data/20261218_check_runs_with_512/`：合起来的一份，`runs/` 里是 768 个相对链接；`dataset.npz`（22895 条）、`dataset_main_clump.npz`（88397 条）、`DATASET.json`、`DATASET_MAIN_CLUMP.json`，和检验时算好的声场缓存 `field_dataset_main_clump.npz`。
- `models/20261218_check_runs/`：合抽的 `CHECK_LEVELS_SCOPE.json`、`.npz`；三个种子的文件夹，里面是指向默认模型文件的链接和带范围的整段检验结果 `CHECK_HOLDS_SCOPE.json`、`.npz`。第 46 节的例子动画用的 `HOLD_PATHS_SCOPE.npz` 和种子 0 的一步检验结果也放在这里（见第 46 节）。
- `figures/20261218_check_runs/`：`fig_check_runs.png`、`.pdf`、`CHECK_RUNS.json`。
- `data/20261218_run_scripts/`：`check_batch.sh`、`same_old_part.py`、`check_record.json`。
- `data/20261218_run_logs/`：`check_batch.log`、`check_holds_seed0.log`（1、2）、`check_levels.log`、`order.txt`（启动顺序），`runs/` 里每条运行一份日志（256 份；日志里机器上的用户名换成了 `<user>`）。
- 这一节的代码、脚本和日志，新一批的汇总（`BATCH_RECORD.json`、两个数据集文件和它们的 `.json`）和每条运行的记录、旋钮、样本（`RUN.json`、`knobs.npz`、`samples.npz`），合起来的一份的数据集文件，三个种子和合抽的检验结果（JSON），图（PNG）和 `CHECK_RUNS.json`，12-18 同步到了 GitHub（`OZAKI39/trial_shape_change`）。不带的：新运行的起始状态、粒子位置和跟踪结果（同第 38 节那一批）；合起来的一份 `runs/` 里的链接；声场缓存 `field_dataset_main_clump.npz`（读样本时会重算）；检验结果的 `.npz`（重画 `fig_check_runs` 之前，照 `check_batch.sh` 的最后一段重跑三个种子的 `check_holds` 和 `check_levels`）；图的 `.pdf`。`models/20261218_check_runs/` 里那几个指向默认模型的链接，在仓库里是文件本身（内容和默认模型的相同）。

## 46. 响应模型的改动清单“形状小网络多看一样东西（声阱已开几步），再看训练数据够不够”：多读这个输入没有采用；训练运行翻倍以后五档答对率明显变好，整段误差几乎不变（2026-12-18、19；数据生成、训练和检验在另租的机器上跑，图和动画在笔记本上画）

**这一节记的是 12-18 的第二份清单（“响应模型的改动清单：形状小网络多看一样东西（声阱已开几步），再看训练数据够不够（12-18 之二）”）的实现和结果。** 清单做两件事。第一件（改动 1、2）：形状小网络现在读的是此刻团的形状、团所在位置的声场、强弱和音调、离壁多远，不知道声阱已经对着这个团开了几步；给它多读这一个输入，用三个随机种子重训，在第 45 节合起来的测试保持段上和现在的小网络逐段成对比较，判据过了才采用。第二件（改动 3）：现在的小网络只用 25 %、50 % 的训练运行重训，画一条数据量—准确率曲线，按清单事先定好的规则决定下一步是再生成训练数据，还是先去做控制器。按规则值得再生成；用户 12-18 同意以后，按同样的设置再造了 384 条训练运行（算完 382 条；两条卡住，12-19 用户同意停掉并查错），三个小网络在 766 条训练运行上重训，在同样的 168 个测试段上和现在的成对比较。模型 B、档次头的参数，仿真器、生成器、声场公式层都没动；第 43–45 节的结果文件都不覆盖。

**结果。**

- **多读“声阱已开几步”没有采用：判据一没过。** 168 个测试段上，三个种子平均的整段误差从 0.1409 降到 0.1343，成对的差 −0.0066，95 % 范围 −0.0180 到 +0.0045，碰到了 0；要求范围整个在 0 以下。
- **判据二过了。** 五档答对率 58.9 % → 62.5 %（+3.6 个百分点，−1.2 到 +8.4），平均差几档 0.440 → 0.409（−0.032，−0.086 到 +0.024）。清单要一、二都过才采用。
- **判据三（只是核对）没过，按清单先查了代码，代码没错。** 一步的验证误差三个种子 0.4223、0.4220、0.4224，都比现在的 0.4219、0.4215、0.4212 略高。新输入接对了，网络也用了它（把它换成 0，一步答的长宽比变化中位数变 0.008–0.010）；只是没有带来好处，连声阱已开几步不为 0 的 695 条验证样本上，一步的误差也没有变小（见“判据三没过以后查的代码”）。
- **没通过，按清单什么都不改。** 默认模型、档次头、档次范围（阈值 0.731）都没有换；清单里“采用以后”的几步（重训档次头、抽样的整段检验、重定阈值、换默认模型、重画第 45 节的图、写给控制器的要求）都没有做。
- **384 条时训练数据还没到头。** 只用一半训练运行（192 条）训的小网络，整段误差平均 0.1575；用全部 384 条的是 0.1409。成对的差（384 − 192 条）−0.0166（−0.0259 到 −0.0074），范围整个在 0 以下。按清单定好的规则，再生成 384 条训练运行值得做；用户同意以后做了（下一条）。
- **训练运行翻倍（384 → 766 条）：五档答对率明显变好，整段误差几乎没变。** 同样的 168 个测试段上，三个种子平均的五档答对率 58.9 % → 65.9 %（成对的差 +6.9 个百分点，95 % 范围 +2.7 到 +11.2），平均差几档 0.440 → 0.377（−0.063，−0.111 到 −0.019），两个范围都不碰 0；整段误差 0.1409 → 0.1344（−0.0065，−0.0174 到 +0.0030），范围碰到 0；排序相关 0.821 → 0.827（+0.006，−0.028 到 +0.037）。一步的验证误差三个种子平均 0.4215 → 0.4108。同样的比较在 130 个验证段上没有看到五档答对率变好（66.4 % → 66.2 %，−0.3 个百分点，−4.3 到 +4.0），测试段和验证段合起来的 298 段上是 62.2 % → 66.0 %（+3.8，+0.6 到 +7.0）；这两组数是第 48 节补算的，见那一节“顺带的改动”。
- **按同一条规则，不再加训练数据。** 766 − 384 条的整段误差范围碰到了 0。这条规则清单原来是给 192 → 384 条定的，这里照样用。
- **766 条训的三个小网络这一节没有换进默认模型。** 要换，先得用它们重训档次头、做抽样连推的整段检验、重定档次范围；用户 12-19 同意以后做了，三条判据都过了，用户看过结果以后换成了默认模型，档次范围的阈值换成 0.774（第 47 节）。
- **再造的那一批有两条运行没算完，停掉了**（种子 709、785）。709 第 7 步一开头，算它的子程序突然没了，没留下出错信息，管它的主程序一直空等；785 第 27 步卡在接触计算的求解库（QPALM）里 11 小时没出来。12-19 用户同意停掉，用算完的 382 条接着做；两条的文件夹和存档都留着。查错：从存档重算出事的那一步，709 正常算完（我的判断：原来那次是偶发的）；785 又卡在同一个地方，能照原样再现。生成器的两个弱点（子程序没了主程序一直等、4 小时上限管不到一小步里面）没有改，要用户定（见“停掉的两条运行和查错”）。
- **曲线不平滑。** 只用四分之一（96 条）训的整段误差 0.1540，反而比一半的小；384 − 96 条是 −0.0131（−0.0274 到 +0.0016），范围碰到 0。一步的验证误差一路降（三个种子平均 0.4509 → 0.4259 → 0.4215 → 0.4108），排序相关（0.771 → 0.773 → 0.821 → 0.827）和五档答对率（56.5 % → 58.1 % → 58.9 % → 65.9 %）一路升。
- **例子动画**：这一节默认模型没换，按第 44 节的挑法在第 45 节合起来的 168 个测试段上，用当时的默认模型重挑了可靠的、不可靠的各三段（见“例子动画”）。换成 766 条训的模型以后的例子动画在第 47 节。

叫法：

- **声阱已开几步**（输入名 `held_steps`）：一步的样本里，这一步之前声阱已经对着这个团开了几步（样本里存的 `hold_step`；保持段的第一步是 0）。只在设计步（`step_class` = 1）、声阱对着主要的团（`target_slot` = 0）时取这个数；随机步、捞回来的一步、声阱对着别的团的步都给 0。交给网络的是 min(这个数, 11)，再按训练样本的平均、标准差归一。
- **现在的小网络 / 新的小网络**：现在的 = 第 43 节的形状小网络（15 个输入，默认模型里用的就是它）；新的 = 多读“声阱已开几步”的（16 个输入）。种子 k 的新小网络和现在的一样接种子 k 的模型 B。图里叫 Shape network, 15 inputs (current) 和 + held steps (16 inputs)。
- **整段误差**：一个保持段从第一步开始到最后一步结束，ln(长/宽) 变了多少；模型接着自己的答案连推一次答的，和真实的差的绝对值。
- **成对的差**：在同一批段上逐段相减：每一段先在三个种子上平均，再在段上平均，新 − 旧；95 % 范围按测试运行整条有放回地重抽 2000 次（同一条运行的几段一起进出，随机数种子 0）。一个模型自己的五档答对率在 168 段上就有约 ±7 个百分点的不确定，逐段相减能把段本身的难易抵掉。
- **数据量—准确率曲线**：小网络只用一部分训练运行训，别的设置都不变，看整段的结果随训练运行数怎么变。

### 怎么算的

- **改动 1 的代码**（`worldmodel/model/data.py`、`shape_net.py`）：`data.load` 给每条样本多算一个 `held_steps`（定义见上；12-14 以前的样本文件没有 `step_class`、`hold_step`、`target_slot` 这三列，都给 0）。小网络能读的输入变成 16 个（`shape_net.INPUTS`），一个小网络读其中哪几个存在 `shape_net.pt` 的 `inputs` 里，`load_model` 按存的读；以前存的 `shape_net.pt` 没有这一项，按原来的 15 个读。`configs/shape_net_held.json` 和 `configs/shape_net.json` 只差 `inputs.held_steps = true`，网络多 128 个参数（19333 个，原来 19205 个）。
- **旧的结果不变**：在机器上用改过的代码给默认模型种子 0 重推 169 个测试段（`models/20261218_held_steps/same_old_rollout.py`），每段的起点、真实的整段变化、答没答、连推一次的整段变化，和第 45 节逐位相同。下面改动 3 用改过的代码重训的 100 % 的三个小网络，参数和第 43 节的逐位相同。
- **训练**：三个种子（种子 k 用 `models/20261218_held_steps/configs/shape_net_held_seed<k>.json`，只改了随机种子），设置同第 43 节：120 遍，留下验证误差最小的一遍；训练样本 39230 条、验证样本 6761 条。声阱已开几步不为 0 的训练样本 3911 条（清单估约 3300 条），最大 11；验证样本里 695 条。
- **整段检验**：每个种子跑 `check_holds --largest-fraction-min 0.5`，用第 45 节合起来的样本（`data/20261218_check_runs_with_512`），169 个测试段，新的三个种子答不出的段 0、0、1 段（种子 2 答不出的是运行 423 的那一段，和现在的种子 2 一样）。
- **改动 2：成对比较**（新文件 `worldmodel/model/compare_holds.py`）：旧的一组是第 45 节的三个检验结果（`models/20261218_check_runs/field_no_plates_shape_levels_seed<k>`；连推一次不用档次头，就是现在的小网络的答案），新的一组是这一节的三个。程序先核对所有文件夹的段（起点的样本）相同，只用六个模型都答得出的段：168 段，来自 98 条测试运行。程序先拿旧的一组和自己比过一次，四个差都是 0。
- **改动 3：数据量—准确率曲线**：`shape_net.py` 加了 `--train-runs-fraction`：384 条训练运行的种子从小到大排好，用 `numpy.random.default_rng(0).permutation` 打乱一次，取前 25 %（96 条，9969 条训练样本）、前 50 %（192 条，19675 条），96 条的那份包在 192 条的那份里；用了哪几条记在 `TRAINING.json` 的 `train_runs` 里。每份用第 43 节的设置（15 个输入，种子 0–2 各自的设置文件 `models/20261217_shape_net/configs/shape_net_seed<k>.json`）训三个小网络；100 % 的三个也重训了一遍（和第 43 节逐位相同，所以 100 % 的点就是现在的小网络）。验证样本、测试段都不变；九个模型各跑一次 `check_holds`，再用 `compare_holds` 成对比 50 % 对 100 %、25 % 对 100 %（旧 = 少的那份，新 = 100 %）。
- **规则**（清单定的，先定后算）：50 % → 100 % 的整段误差成对的差，95 % 范围整个在 0 以下，就值得再生成 384 条训练运行；否则先去做控制器。
- **再造 384 条训练运行**（用户 12-18 同意；脚本 `data/20261218_run_scripts/train_batch.sh`，记录 `train_record.json`，也拷成了 `data/20261218_train_runs/BATCH_RECORD.json`）：种子 512–1023 里除以 8 余 0–5 的（按划分规则全是训练运行；同一段种子里余 6、7 的是第 45 节算过的检验运行），设置 `configs/generator.json` 没改，一条 30 步。和第 38 节后算的 459 条、第 45 节那一批是同一台机器、同样的排法（快核 8 条从泡最多的往下取，慢核 16 条从泡最少的往上取）。开算前核对过：78 个生成器文件、66 个模型文件和设置，笔记本和机器上逐个相同（md5），生成器文件也和第 45 节时相同。12-18 18:54 UTC 开始，382 条到 21:07 UTC 算完（2 小时 14 分钟）；剩下两条卡住，12-19 07:59 UTC 停掉（见“停掉的两条运行和查错”）。
- **样本**：新的 382 条里 379 条走完 30 步，1 条画面里没有团了提前结束，2 条场里不到 4 个粒子提前结束；一共 11422 步样本（“主要的团 + 近邻”的样本 44235 条）。合起来的一份 `data/20261218_train_runs_with_512`（runs 里是原来 512 条和新的 384 个文件夹的链接；停掉的两条没有 RUN.json，collect、retake 不算它们）有 15262 + 11422 = 26684 步样本（“主要的团 + 近邻”的 58969 + 44235 = 103204 条），原来 512 条的那部分和 `data/20261215_pretrain_512` 逐位相同（`same_old_part.py`）。训练运行 766 条、训练样本 79130 条（原来 384 条、39230 条）；验证样本 6761 条、测试段都没变。
- **766 条的训练和检验**：三个种子，设置同上面的曲线（`--train-runs-fraction 1`）；每个跑一次 `check_holds --largest-fraction-min 0.5`（答不出的段 0、0、1 段，和 384 条的三个一样），再用 `compare_holds` 和 384 条的三个成对比较（`COMPARE_HOLDS_runs100_to_200.json`，旧 = 384 条，新 = 766 条），168 段、98 条运行。
- **用时**（机器上，UTC）：改动 1、2 从核对旧的结果、三个种子同时训练和检验，到成对比较，一共 35 秒（17:05:39–17:06:14；训练一个小网络 10、10、24 秒，种子 2 在慢核上）；改动 3 九个模型的训练、检验和两次成对比较 70 秒（18:04:20 起）；例子动画要的默认模型的一步检验和三个种子的 `hold_paths` 约 4 分钟（18:07:23–18:11:20）。再造的那一批停掉两条以后，合两份样本、766 条的三个小网络的训练和检验、成对比较一共 4 分 57 秒（12-19 07:59:12–08:04:09）；其中约 3 分半是种子 0 第一次用合起来的样本，先算声场缓存（`field_dataset_main_clump.npz`，08:02:56 写完），种子 1、2 各训练 20 秒。

### 判据

| 判据 | 现在的小网络 | 新的小网络 | 新 − 现在（95 % 范围） | 要求 | |
|---|---|---|---|---|---|
| 一：整段误差（168 段，三个种子平均） | 0.1409 | 0.1343 | −0.0066（−0.0180 到 +0.0045） | 范围整个 < 0 | 没过 |
| 二：五档答对率 | 58.9 % | 62.5 % | +3.6 个百分点（−1.2 到 +8.4） | 不低于现在的 | 过 |
| 二：平均差几档 | 0.440 | 0.409 | −0.032（−0.086 到 +0.024） | 不高于现在的 | 过 |
| 三：一步的验证误差，种子 0 / 1 / 2（只是核对） | 0.4219 / 0.4215 / 0.4212 | 0.4223 / 0.4220 / 0.4224 | +0.0005 / +0.0005 / +0.0012 | 每个种子都更低 | 没过 |
| 只报告：排序相关（每个种子算一次再平均） | 0.821 | 0.819 | −0.002（−0.028 到 +0.025） | — | |

一、二都过才采用；一没过，所以没有采用。

| 每个种子 | 整段误差 | 五档答对率 | 平均差几档 | 排序相关 | 最好的一遍 | 训练误差（最好的一遍） |
|---|---|---|---|---|---|---|
| 现在的，种子 0 / 1 / 2 | 0.1405 / 0.1455 / 0.1367 | 55.4 / 60.7 / 60.7 % | 0.470 / 0.429 / 0.423 | 0.816 / 0.818 / 0.830 | 第 39 / 40 / 29 遍 | 0.4249 / 0.4240 / 0.4282 |
| 新的，种子 0 / 1 / 2 | 0.1380 / 0.1326 / 0.1323 | 63.7 / 63.7 / 60.1 % | 0.405 / 0.399 / 0.423 | 0.814 / 0.812 / 0.831 | 第 36 / 34 / 33 遍 | 0.4250 / 0.4269 / 0.4262 |

三个种子的整段误差都略小、答对率两个种子高、一个种子差不多；每个种子的变化都在三个种子之间本来就有的差别以内（现在的三个种子整段误差 0.137–0.146、答对率 55–61 %）。

| 按段长分开（只报告） | 段数（运行） | 现在的 | 新的 | 新 − 现在 |
|---|---|---|---|---|
| 4–6 步 | 67（49） | 0.1471 | 0.1483 | +0.0011（−0.0095 到 +0.0108） |
| 7–12 步 | 101（76） | 0.1368 | 0.1250 | −0.0117（−0.0288 到 +0.0049） |

按音调分开清单也要报告，没做：`check_holds` 的保持段起点要 `high_tone_hold` = 1，169 段全是高音调的段。一步的误差按两类保持段（高音调的、其余的）分开的数见下面“一步的形状误差按声阱已开几步分开”。

### 判据三没过以后查的代码（`models/20261218_held_steps/CHECK_HELD_INPUT.json`，`check_held_input.py`）

- **接线**：新的小网络读 16 个输入，最后一个是 `held_steps`；训练样本里它的平均 0.398、标准差 1.458，用来归一的就是这两个数。
- **网络用了它**：验证样本上把这个输入换成 0，一步答的 Δln(长/宽) 变了，中位数 0.0078、0.0093、0.0099（三个种子）。
- **一步的验证误差按这个输入是不是 0 分开**：

| | 声阱已开几步 ≠ 0（695 条） | = 0（6066 条） |
|---|---|---|
| 现在的，种子 0 / 1 / 2 | 0.3469 / 0.3442 / 0.3431 | 0.4304 / 0.4304 / 0.4301 |
| 新的，种子 0 / 1 / 2 | 0.3470 / 0.3453 / 0.3474 | 0.4310 / 0.4308 / 0.4310 |

- **一步的长宽比变化按声阱已开几步分开**（验证样本里设计步、声阱对着主要的团的；|Δa| 的中位数，真实 / 现在的种子 0 / 新的种子 0）：第 0–1 步（299 条）0.074 / 0.047 / 0.045；第 2–5 步（369 条）0.054 / 0.038 / 0.038；第 6 步以后（192 条）0.051 / 0.029 / 0.031。
- 我的判断：代码接对了，网络也用了这个输入。真实的一步变化随声阱开的步数变小，现在的小网络答的也跟着变小（上一条），说明不读这个输入，它从团此刻的样子已经能大致分出一段的前后，所以多读它没有多出东西；这一条没有另做检验。新的验证误差略高（差 0.0005–0.0012），我的猜测是多一个输入换了初始的参数带来的训练上的晃动。

### 一步的形状误差按声阱已开几步分开（`fig_held_steps` 的 a，`HELD_STEPS.json`）

第 45 节合起来的样本里验证、测试运行的设计步、声阱对着主要的团的样本（4903 条，都没参加训练），一步的长宽比变化答错多少（|答的 Δln(长/宽) − 相机看到的|），三个种子各自的平均再平均：

| 声阱已开几步 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 样本数 | 974 | 811 | 675 | 532 | 415 | 406 | 326 | 270 | 214 | 143 | 94 | 43 |
| 现在的 | 0.129 | 0.108 | 0.104 | 0.100 | 0.101 | 0.101 | 0.089 | 0.091 | 0.080 | 0.079 | 0.090 | 0.129 |
| 新的 | 0.130 | 0.108 | 0.103 | 0.099 | 0.102 | 0.099 | 0.091 | 0.090 | 0.081 | 0.086 | 0.096 | 0.130 |

- 两条线几乎重合；第 9、10 步新的略差（这两步样本少）。
- 只看高音调的保持段（3006 条）：现在的从第 0 步的 0.113 降到第 11 步的 0.036，新的 0.114 → 0.037，每一步差不到 0.004。其余的段（1897 条）两个都在 0.13–0.21 之间。
- 相机看到的一步变化里有跟踪的抖动，所以这里比的是两个小网络在同一批样本上的误差，不拿“答的变化有多大”和相机的比。

### 数据量—准确率曲线（`figures/20261219_learning_curve/`；只有前三个点的那一版留在 `figures/20261218_learning_curve/`，是决定再造数据时看的那张）

| 训练运行 | 训练样本 | 一步的验证误差，种子 0 / 1 / 2 | 最好的一遍 | 训练误差（最好的一遍） | 整段误差，种子 0 / 1 / 2 → 平均 | 五档答对率 → 平均 | 平均差几档 | 排序相关 |
|---|---|---|---|---|---|---|---|---|
| 96（25 %） | 9969 | 0.4523 / 0.4513 / 0.4491 | 第 46 / 47 / 46 遍 | 0.424 / 0.424 / 0.423 | 0.1561 / 0.1570 / 0.1488 → 0.1540 | 54.8 / 58.3 / 56.5 → 56.5 % | 0.478 | 0.771 |
| 192（50 %） | 19675 | 0.4269 / 0.4257 / 0.4251 | 第 28 / 39 / 33 遍 | 0.432 / 0.427 / 0.429 | 0.1568 / 0.1555 / 0.1601 → 0.1575 | 59.5 / 60.7 / 54.2 → 58.1 % | 0.460 | 0.773 |
| 384（100 %，现在的） | 39230 | 0.4219 / 0.4215 / 0.4212 | 第 39 / 40 / 29 遍 | 0.425 / 0.424 / 0.428 | 0.1405 / 0.1455 / 0.1367 → 0.1409 | 55.4 / 60.7 / 60.7 → 58.9 % | 0.440 | 0.821 |
| 766（384 条 + 再造的 382 条） | 79130 | 0.4110 / 0.4107 / 0.4107 | 第 47 / 41 / 36 遍 | 0.422 / 0.423 / 0.424 | 0.1365 / 0.1364 / 0.1301 → 0.1344 | 66.1 / 66.7 / 64.9 → 65.9 % | 0.377 | 0.827 |
| 永远答“基本不变” | — | — | — | — | 0.2451 | 38.1 % | — | — |

| 成对的差（168 段，98 条运行） | 766 − 384 条 | 384 − 192 条 | 384 − 96 条 |
|---|---|---|---|
| 整段误差 | −0.0065（−0.0174 到 +0.0030） | −0.0166（−0.0259 到 −0.0074） | −0.0131（−0.0274 到 +0.0016） |
| 五档答对率 | +6.9 个百分点（+2.7 到 +11.2） | +0.8 个百分点（−3.3 到 +5.2） | +2.4 个百分点（−3.3 到 +8.1） |
| 平均差几档 | −0.063（−0.111 到 −0.019） | −0.020（−0.064 到 +0.023） | −0.038（−0.101 到 +0.023） |
| 排序相关 | +0.006（−0.028 到 +0.037） | +0.048（+0.023 到 +0.076） | +0.050（+0.010 到 +0.095） |
| 整段误差，4–6 步的段（67 段） | −0.0002（−0.0125 到 +0.0102） | −0.0167（−0.0310 到 −0.0032） | −0.0132（−0.0364 到 +0.0121） |
| 整段误差，7–12 步的段（101 段） | −0.0107（−0.0263 到 +0.0036） | −0.0165（−0.0293 到 −0.0045） | −0.0130（−0.0297 到 +0.0044） |

- **按规则：192 → 384 条值得再生成训练数据，384 → 766 条以后不再加。** 384 − 192 条的整段误差范围整个在 0 以下，长短两类段上也都是，整段误差少了 0.017（现在的 0.141 的 12 %）。再翻倍到 766 条只少了 0.0065（约 5 %），范围碰到 0；4–6 步的段上几乎不变，7–12 步的段上 −0.0107，范围也碰到 0。
- **五档答对率到 766 条才明显变好**：96 → 384 条一共只多 2.4 个百分点（范围碰到 0），384 → 766 条多 6.9 个百分点，三个种子都在 65–67 %（384 条时 55–61 %）；平均差几档也是到 766 条才明显变小。整段误差和答对率变化的大小不一样，原因这一节没有查。
- **一步的验证误差**：96 → 192 条少了 0.025，192 → 384 条只少了 0.004，384 → 766 条又少了 0.011。96 条时训练误差（0.42）比验证误差（0.45）低得多（我的判断：运行少，网络记住了训练运行的样子）；192 条起两者差不多，766 条时训练误差（0.422–0.424）还略高于验证误差（0.411）。
- **整段的数不是一路变好**：四分之一的整段误差（0.154）比一半的（0.158）还小，答对率、排序相关却是一半的略好。我的猜测：每一份训练运行只抽了一次，抽到哪几条运行带来的晃动不在上面的范围里（范围只重抽测试运行），点和点之间小的差别分不清。

### 停掉的两条运行和查错（`data/20261219_stopped_runs/`）

再造的那一批有两条运行一直没算完。12-19 用户定：停掉这两条，记录下来，查错；这一批用算完的 382 条接着做。全部的数和时刻在 `RECORD.json` 里。

| 种子 | 泡（粒子） | 算完 | 卡在 | 卡住的样子 |
|---|---|---|---|---|
| 709 | 14458（905；场里还剩 846） | 6 步 | 第 7 步刚开始：设计步，线形声阱，一段的第一步，350 kHz | 12-18 21:30:29 UTC 这一步的输出文件夹刚建好，算这条运行的子程序就没了，没写出错文件，日志里也没有出错信息；进程池同一秒补了一个新子程序，它一直空等任务，主程序一直等结果，到停掉时 10 小时 29 分钟 |
| 785 | 6772（424；场里只剩 5） | 26 步 | 第 27 步：设计步，线形声阱，一段的第一步，650 kHz | 20:45:24 UTC 开始以后再没算完，子程序一直占满一个核，到停掉时 11 小时 14 分钟 |

- **两条都是在团走到有壁那一段的尽头以后出的事。** 709 第 5 步有粒子离场，这一步分 5 次交给仿真器，各用 633、834、706、1321、5512 秒，只走了 3、0、0、37、160 个小步，时间几乎全花在接触计算上（仿真器记的接触计算用时 632、834、705、1315、5494 秒）；前四步每步 37–87 秒。785 第 22 步里场里的粒子从 424 个降到 14 个（这一步交给仿真器 81 次），第 24 步降到 5 个。
- **785 卡在接触计算的求解库里。** 接触计算每个小步解一个二次规划：在“泡和泡不能互相穿透”的条件下，找这一小步各粒子挪多少；解它用的是 QPALM 1.3.0，QPALM 里分解矩阵用 LADEL。停掉时存下的 core 文件（把程序那一刻的内存原样存成的文件）用 gdb 看，主线程停在 `contact_step` → `QpalmContactSolver::solve` → `qpalm_solve` → … → `ladel_row_add` → `ladel_rank1_update` → `ladel_add_nonzero_pattern_to_col_of_L` → `ladel_set_set`（`gdb_core_run785_worker.txt`）。这时场里只剩 5 个粒子，二次规划只有 15 个未知数，QPALM 最多迭代 10000 次，这么小的问题正常远用不了一秒。我的判断：是 LADEL 更新分解时进了出不来的循环，不是算得慢；LADEL 里面为什么会这样，没有查。
- **4 小时上限为什么没管用。** 仿真器只在每一小步开头看一眼表（`microbubble/integration.py` 主循环开头的 `PRETRAIN_WALL_BUDGET`），一个小步出不来就看不到；`native/qpalm_contact_solver.cpp` 只给 QPALM 设了精度（1e-6）和迭代上限（10000），没有设 QPALM 自己的时限（设置里的 `time_limit`）。
- **709 不是内存不够被杀的。** 机器上这个用户的内存记录（`memory.events`）里被系统杀掉的次数是 0，也没有内存上限；这一批算的时候最多一共用了 33.3 GB（机器 125 GB）。没有出错文件，说明不是 Python 里的出错（那种出错会写进 `ERROR.txt`），是整个子程序被直接结束了。被什么结束的（比如编译好的代码里的段错误），要看内核日志，这个用户没有权限看；当时 core 文件也是关着的（上限 0）。
- **主程序为什么一直等。** 成批跑用的是 Python 的进程池（`multiprocessing.Pool`）。子程序突然没了，进程池会补一个新的，可交给原来那个的任务就丢了，主程序永远等不到它的结果；这是 Python 进程池本来的样子。
- **怎么停的**（07:59:12 UTC）：先把 785 号子程序的 core 文件上限打开，结束两个主程序，再给 785 号子程序发 SIGABRT，让它存下 core 文件（653 MB）；709 号空等的子程序也结束掉。六个相关进程 07:59:23 前都退出了。之后批处理自己接着做完（见“怎么算的”）。
- **复现**（`repro.sh`，08:04 UTC 起，用 16 个慢核，和训练分开）：两条运行的文件夹原样复制一份，在复制的那份上用生成器自己的“从存档接着算”重算出事的那一步；开着 PYTHONFAULTHANDLER（出事时写 Python 的调用栈）和 core 文件，每 5 秒记一次内存。
  - 709：第 7 步 44 秒正常算完（200 个小步），没有再出事，内存最多 916 MB。我的判断：原来那次是偶发的，不是这一步的数让程序必崩。
  - 785：第 27 步又卡住了。同样的一步平常约 1 秒（第 25、26 步每步 1.1 秒），重算 20 分钟没算完，内存一直 698 MB 不变；停下时的调用栈和原来那次一样（`repro/gdb_core_repro_run785.txt`；Python 这边停在 `microbubble/contact.py` 调编译好的 `contact_step` 的那一行，`repro/run_785.log`）。所以这个卡住能照原样再现，以后改了生成器或求解的设置，可以拿它来试。
- **生成器的两个弱点**（当时没有改；第 48 节按“控制器的改动清单（第一轮）”改动 1 改了，改法和核对见那一节）：
  1. 子程序没了，主程序一直等。现在每条运行单开一个子进程，主程序看它的退出码；被信号结束的，把是哪个信号写进 `ERROR.txt`，再从存档接着算一次（709 那样的情况就能自己算完）；子进程开着 PYTHONFAULTHANDLER，出事时日志里有调用栈。
  2. 4 小时上限管不到一小步里面。现在成批跑的主程序另看着：一条运行超过 1800 秒没有算完新的一步，就结束算它的子进程，这条运行按“停下”收尾，算完的整步照常取样本。用 785 号的存档核对过：时限临时设成 120 秒时它被停下，记成 26 步。给 QPALM 设时限没有试：这次卡在 LADEL 的一次调用里面，QPALM 自己的时限可能也看不到（我的判断）。
- **两条运行的文件夹原样留着**（`data/20261218_train_runs/runs/run_000709`、`run_000785`，带存档），机器上和笔记本上各一份。这两条没有补进训练数据。

### 图

`figures/20261218_held_steps/fig_held_steps.png`（PDF 同名，183 毫米宽）。图注（英文，n 已经填好）：

> Effect of giving the shape network the number of steps the trap has already been held on the cluster (“held steps”) as a 16th input. Current, the shape network of the default model (15 inputs); new, the same network with held steps added, retrained with the same three seeds. (a) Mean one-step error of the predicted change of ln(length/width) by hold step, on validation and test samples in which a designed trap is aimed at the main cluster (n = 4,903 samples from runs not used for training; 974 at hold step 0 down to 43 at step 11); each line, mean of three seeds. (b) Paired difference (new − current) of the whole-hold error of the change of ln(length/width) on test trap holds, each hold first averaged over the three seeds: all holds (n = 168), holds of 4–6 steps (n = 67) and holds of 7–12 steps (n = 101); bars, 95% bootstrap confidence intervals from resampling test runs (2,000 resamples). (c) Five-level accuracy of the whole-hold change on the same 168 holds; thin lines, individual seeds; thick line, three seeds together (each hold averaged over seeds); dashed line, always predicting “unchanged”.

`figures/20261219_learning_curve/learning_curve.png`（PDF 同名，120 毫米宽；a 里的成对的差保留三位小数，四位的见上面的表）。图注（英文）：

> Learning curve of the shape network. The network was retrained with three seeds each on 96, 192 and 384 training runs (25%, 50% and 100% of the original training runs; each smaller set is contained in the larger ones) and on 766 runs (the 384 runs plus 382 additional runs generated with the same settings), all other settings unchanged, and evaluated on the same 168 test trap holds (98 runs) with each model rolled forward once on its own predictions. (a) Mean whole-hold error of the change of ln(length/width); text, paired differences of the three-seed mean between numbers of training runs, with 95% bootstrap confidence intervals from resampling test runs (2,000 resamples). (b) Five-level accuracy of the whole-hold change. Open circles, individual seeds (shifted sideways for visibility); filled circles and line, mean of three seeds; dashed lines, always predicting “unchanged”. Horizontal axes are logarithmic.

只有前三个点的那一版（`figures/20261218_learning_curve/`，图注同上，只是没有 766 条）留着没有覆盖。

### 例子动画（`figures/20261218_held_steps_cases/`）

这一节默认模型没有换，所以没有新模型的动画（766 条训的三个小网络换进默认模型以后的动画在第 47 节）；按第 44 节的挑法和画法（`test_cases ... levels`），用当时的默认模型（第 44 节带档次头的组合模型种子 0）在第 45 节合起来的样本上重挑。三个种子都算进来的 168 个测试保持段（98 条测试运行）里：

- **可靠**：真实的档在档次范围里、又不是“基本不变”的段（94 段）里，合抽给真实那一档的概率最大的三段。
- **不可靠**：真实的档不在档次范围里的段（16 段）里，给真实那一档的概率最小的三段。
- 一条运行只挑一段。

| 类别 | 运行（种子） | 第几步（从 1 数） | 真实的整段变化（档） | 合抽的五档概率（第 0–4 档） | 档次范围 | 抽样连推：中位数（5–95 %） |
|---|---|---|---|---|---|---|
| 可靠 | 847 | 11–16 | +0.710（第 4 档） | 0.00 / 0.00 / 0.00 / 0.00 / 0.99 | 第 4 档 | +1.60（+1.09 到 +2.12） |
| 可靠 | 359 | 4–13 | +0.738（第 4 档） | 0.00 / 0.00 / 0.00 / 0.01 / 0.98 | 第 4 档 | +0.74（+0.49 到 +1.23） |
| 可靠 | 783 | 1–11 | +1.038（第 4 档） | 0.00 / 0.00 / 0.00 / 0.02 / 0.97 | 第 4 档 | +0.85（+0.49 到 +1.29） |
| 不可靠 | 1031 | 1–10 | +0.056（第 2 档） | 0.00 / 0.02 / 0.03 / 0.13 / 0.81 | 第 4 档 | +0.76（+0.12 到 +1.32） |
| 不可靠 | 871 | 16–25 | −0.089（第 2 档） | 0.00 / 0.02 / 0.04 / 0.22 / 0.72 | 第 3–4 档 | +0.53（+0.09 到 +0.94） |
| 不可靠 | 751 | 1–4 | +0.619（第 4 档） | 0.00 / 0.19 / 0.39 / 0.32 / 0.09 | 第 2–3 档 | +0.05（−0.21 到 +0.47） |

- **档次范围按哪个阈值。** 动画里的范围取自 `models/20261218_check_runs/CHECK_LEVELS_SCOPE.npz`，是第 45 节在全部 130 个验证段上重定的阈值 0.747 下的范围。按现在用的 0.731，挑中的还是这六段，它们的范围也一样；168 段里在范围里的，0.731 时 148 段，0.747 时 152 段。
- **可靠的三段**都是明显变长（第 4 档），概率几乎全给了第 4 档。359 就是第 44 节挑中的那一段，数略有不同，是第 45 节说的抽样换了一组随机数。783 是只有 50 个粒子的小运行，长宽比从约 1.0 一路拉到 2.9。847 是档对了、幅度说多了：真实的长宽比头两步就从约 1.2 拉到 2.5（第一步里有近邻的泡并了进来，样本里 `merge` 为真），后四步不再变长；抽样连推的中位数却是 +1.60，是真实的两倍多。第 4 档没有上限，所以档算对了。
- **不可靠的三段。** 1031 是点形声阱：第 6 步里这个团和一个大得多的团并成了一个（面积从 985 变成 5041 平方微米，样本里 `merge` 为真），并成的团长宽比 1.51，之后慢慢变圆到 1.16，整段几乎不变（1.10 → 1.16）；模型说明显变长。871 是转过去的线形声阱，最后一刻团贴着通道壁（b 格）：长宽比头两步从 1.51 变圆到 1.07，之后慢慢变回 1.38，整段基本不变；模型说变长、明显变长。751 前三步变化不大（1.37 → 1.05 → 1.27 → 1.57），第 4 步一步里从 1.57 拉到 2.54；模型说基本不变或变长，这一步的突然拉长没有料到。
- **范围外的 16 段**里，11 段的范围比真实的档高（说得偏长），5 段偏低，和第 45 节的“概率偏向变长”一致。

**动画怎么放**同第 44 节：一段一个 `test_case_run_<种子>_steps_<AA>-<BB>.mp4`，只放这一段的几步（一步 1 秒，最后多停 1 秒）；a–e 的画法和 e 行的图注同第 44 节。每段最后一刻另存 PNG 和 PDF。笔记本上画六段（几段同时画）约 12 分钟。

`fig_level_holds.png`（PDF 同名）：168 个保持段一段一个点，挑中的六段标了运行。图注（英文）：

> Whole-hold aspect-ratio change on the 168 test trap holds counted for all three seeds, from the original and the additional test runs (98 runs). x, true change of ln(length/width) from the start to the end of the hold; y, median of the 300 sampled rollouts pooled over three seeds (100 per seed; the aspect-ratio change of each step drawn from the level head), with whiskers spanning the 5th–95th percentiles. Dashed lines, level edges (±0.10, ±0.40); grey diagonal, prediction equal to the truth. Filled grey, true level inside the 90% level range (threshold recalibrated on 130 validation holds); open, outside. Green, the three holds picked as reliable (true level inside the range and not “unchanged”; largest pooled probability of the true level); pink, the three picked as unreliable (true level outside the range; smallest probability of the true level); one hold per run.

挑中的六段的数（概率、范围、真实的和抽样的变化、挑法，和每一步的数）在 `TEST_CASES.json` 的 `runs` 里，全部 168 段的同样的数在 `selection` 里。

### 读这些数要知道的几件事

- **判据一差一点。** 成对的差的范围上头是 +0.0045；4–6 步的段上新旧几乎一样，差主要在 7 步以上的段上（−0.0117，范围也碰到 0）。我的判断：就算真有好处，也只在长的段上、而且小（约 0.01）。
- **按音调分开只做了一步的。** 清单要按音调分开报告；整段检验的段全是高音调的段，分不了；一步的误差按两类保持段分开了（上面）。
- **声阱已开几步不为 0 的训练样本是 3911 条，清单估约 3300 条。** 差在哪里没有查，这个数只用来说明这个输入在训练样本里有多少。
- **测试段的四分之三来自第 45 节的新运行**（168 段里 123 段），判据用的是全部 168 段。
- **学习曲线只对形状小网络。** 模型 B（位置、个数）没有按数据量重训，它要不要更多数据这一节没看；766 条训练运行的样本里模型 B 也没有重训。
- **766 条不是计划的 768 条**：再造的那一批停掉了两条，训练运行少 0.3 %；验证样本、测试段都没变。停掉的两条是泡多的一条（709，14458 个泡）和场里只剩 5 个粒子的一条（785），所以新的训练运行里少了这样的两条。
- **再造的 382 条只进训练。** 第 45 节只用来检验的 256 条没有放进训练，挑“验证误差最小的那一遍”用的验证样本和原来一样。
- **只在仿真数据上量过**；到了真机上要重新查。

### 各处改了什么

- `worldmodel/model/data.py`：样本多一个 `held_steps`；“一步的类别”的两个常数 `RANDOM`、`DESIGNED` 搬到这里（原来在 `check_by_tag.py`），`check_by_tag.py`、`check_holds.py` 从这里引入。
- `worldmodel/model/shape_net.py`：16 个输入、小网络存自己读哪几个输入（见“怎么算的”）；`training_samples` 把 `held_steps` 和每条样本的运行种子也交出来；`fewer_runs` 和 `--train-runs-fraction`；命令行改用 `argparse`。
- `worldmodel/model/check.py`：`resample` 多一个参数 `bootstraps`（重抽几次，默认还是 300），`compare_holds` 用 2000。
- 新文件：`worldmodel/model/compare_holds.py`、`configs/shape_net_held.json`、`worldmodel/figures/held_steps.py`、`worldmodel/figures/learning_curve.py`（命令见第 4 节）；`models/20261218_held_steps/` 里的 `configs/shape_net_held_seed0.json`（1、2）、`same_old_rollout.py`（核对旧的结果不变）、`run_held_steps.sh`（改动 1、2）、`check_held_input.py`（判据三没过以后查代码）、`run_learning_curve.sh`（改动 3）、`run_default_cases.sh`（例子动画要的默认模型的一步检验和 `hold_paths`）。三个 `.sh` 脚本里的 Python 路径是机器上的。
- `models/20261218_check_runs/field_no_plates_shape_levels_seed0/` 加了一个指向默认模型 `TRAINING.json` 的链接（`test_cases` 挑例子时要读训练用的随机种子）。
- `worldmodel/figures/learning_curve.py`：多画 766 条那个点（`PARTS` 加了 200，成对比较加了 `COMPARE_HOLDS_runs100_to_200.json`）；横轴刻度和 a 里的成对的差按实际的训练运行条数写（读 `TRAINING.json` 的 `train_runs.count`），a 里的字从 6 号改成 7 号、保留三位小数。
- 新文件：`data/20261218_run_scripts/train_batch.sh`（再造训练运行、合两份样本、重训、整段检验、成对比较）、`train_record.json`；`data/20261219_stopped_runs/repro.sh`（在复制出来的一份上重算停掉的两条出事的那一步）。
- 没有动：仿真器（包括 QPALM 的设置和 4 小时的上限）、生成器、原来的样本、模型 B、档次头、`check_holds` 的算法、`check_levels.py`、`hold_paths.py`、`test_cases.py`，第 43–45 节的结果文件，只有前三个点的那张曲线图。

### 文件在哪里

- `models/20261218_held_steps/`：三个新的小网络 `field_no_plates_held_steps_seed0`（1、2；`shape_net.pt`、`BASE.json`、`TRAINING.json`、`CHECK_HOLDS_SCOPE.json`、`.npz`），成对比较 `COMPARE_HOLDS.json`，代码核对 `CHECK_HELD_INPUT.json`，设置、脚本，`logs/`（机器上的日志和 `DONE` 里的起止时刻）。
- `models/20261218_held_steps/learning_curve/`：十二个小网络 `field_no_plates_shape_net_runs{25,50,100,200}_seed{0,1,2}`（同样的文件；runs200 是 766 条训的），`COMPARE_HOLDS_runs100_to_200.json`、`COMPARE_HOLDS_runs50_to_100.json`、`COMPARE_HOLDS_runs25_to_100.json`，`logs/`。
- `data/20261218_train_runs/`：再造的那一批（`BATCH_RECORD.json`、`DATASET.json`、`DATASET_MAIN_CLUMP.json`、两个样本文件）；`runs/` 里算完的 382 条每条的 `RUN.json` 和样本等（笔记本上不带仿真器的 `parts/`，在机器上），停掉的 709、785 两条是整个文件夹（`start.npz`、`parts/`、存档 `resume.pkl` 和 `resume_frames/`，没有 `RUN.json`）。`data/20261218_train_runs_with_512/`：合起来的那份（runs 里是链接；`field_dataset_main_clump.npz` 是训练时算的声场缓存）。
- `data/20261218_run_logs/train_batch/`：`train_batch.log`、`order.txt`（启动顺序和泡数）、`runs/` 里每条运行一份日志（384 份；日志里机器上的用户名换成了 `<user>`）。
- `data/20261219_stopped_runs/`：两条停掉的运行的记录 `RECORD.json`、复现脚本 `repro.sh` 和它的日志、调用栈（见“停掉的两条运行和查错”）。停掉 785 号时存下的 core 文件（653 MB）只在机器上：`/workspace/scratch/debug_20261219/core_run785_worker`。
- `models/20261218_check_runs/`：例子动画用的 `HOLD_PATHS_SCOPE.npz`（三个种子），`field_no_plates_shape_levels_seed0/` 里默认模型在合起来的样本上不带范围的一步检验 `CHECK.json`、`PREDICTIONS.npz`。
- `figures/20261218_held_steps/`：`fig_held_steps.png`、`.pdf`、`HELD_STEPS.json`。`figures/20261219_learning_curve/`：四个点的 `learning_curve.png`、`.pdf`、`LEARNING_CURVE.json`（`figures/20261218_learning_curve/` 是只有前三个点的那一版）。`figures/20261218_held_steps_cases/`：例子动画（见“例子动画”）。
- 这一节的代码、脚本和日志，三个新的小网络和数据量—准确率曲线的九个小网络（参数、训练记录、整段检验结果的 JSON），三份成对比较和查代码的结果，默认模型种子 0 在合起来的样本上的一步检验结果 `CHECK.json`，两张图的 PNG 和 JSON，六个例子动画（mp4 和最后一刻的 PNG）、`fig_level_holds.png` 和 `TEST_CASES.json`，12-18 同步到了 GitHub（`OZAKI39/trial_shape_change`）。例子动画画的五条新测试运行（种子 751、783、847、871、1031）每条运行各自的文件都带（359 前面已有）。不带的：各模型的 `.npz`（`CHECK_HOLDS_SCOPE.npz`、`PREDICTIONS.npz`、`HOLD_PATHS_SCOPE.npz`，能由模型参数和样本重算，命令照这一节的脚本）、图的 `.pdf`。`models/20261218_check_runs/field_no_plates_shape_levels_seed0/` 里新加的指向 `TRAINING.json` 的链接，在仓库里是文件本身。12-19 加的东西（再造的训练运行和它们的日志、766 条的三个小网络和成对比较、四个点的曲线、两条停掉的运行的记录）和第 47 节的东西一起 12-19 同步了：再造的那一批带 `BATCH_RECORD.json`、两个 `DATASET*.json`、两个样本文件，算完的 382 条每条带 `RUN.json`、`knobs.npz`、`samples.npz`；合起来的那份带它的两个 `DATASET*.json` 和两个样本文件；停掉的两条只带 `data/20261219_stopped_runs/` 里的记录，它们自己的文件夹（`start.npz`、`parts/`、存档 `resume.pkl` 和 `resume_frames/`，存档约 160 MB）不带。声场缓存 `field_dataset_main_clump.npz` 照旧不带（训练时会重算）。

## 47. 766 条训练运行的形状小网络重训档次头、做带抽样的整段检验、重定档次范围：三条判据都过了，五档的概率比原来的默认模型略准，换成了默认模型，档次范围的阈值 0.774（2026-12-19；训练和检验在另租的机器上跑，图和动画在笔记本上画）

**这一节做了什么。** 第 46 节用 766 条训练运行重训的三个形状小网络，五档答对率明显比原来的好，可默认模型交给控制器的“档次的概率”和“档次范围”出自接在小网络后面的档次头；档次头读的是小网络里面那一层的数，小网络换了，档次头就得重训。用户 12-19 同意以后，照第 46 节那份清单“采用以后”的前三步做了：在这三个小网络后面各训一个档次头（设置同第 44 节），在第 45 节合起来的样本上做带抽样的整段检验，三个种子合抽、在 130 个验证段上重定档次范围；再和原来的默认模型在同样的 168 个测试段上成对比较。判据和“建议换默认模型”的条件跑之前写在脚本开头。小网络、模型 B 一个参数都没动，样本、仿真器、生成器都没动。用户看过比较的结果以后同意换：**默认模型换成这一节的种子 0（`models/20261219_766_train_runs/field_no_plates_shape_levels_seed0`，三个种子的文件夹都要在），交给控制器的档次范围的阈值从 0.731 换成 0.774**。照清单第 4 步，第 45 节的对比图用新的默认模型另画了一张；又在机器上补了例子动画要的一步检验和每一步的变化，按第 44 节的挑法画了六段例子动画。

**结果。**

- **判据一过了：档次头不改连推。** 三个种子不抽样的整段检验，和 766 条的三个小网络（第 46 节）逐位相同（`CHECK_HOLDS_SCOPE.npz` 里原有的 10 个数组、JSON 里原有的键，只多出档次的概率）；`shape_net.pt` 和它们的逐字节相同。连推一次的成对比较（整段误差、五档答对率、平均差几档、排序相关、按段长分开的）和第 46 节的 `COMPARE_HOLDS_runs100_to_200.json` 逐位相同。
- **判据二过了：合抽的概率比基础概率准。** 168 个测试段（98 条运行）上：五档对数损失 0.788，减基础概率 −0.674（95 % 范围 −0.818 到 −0.545）；“至少变长”的 Brier 分数 0.122，减基础概率 −0.119（−0.152 到 −0.075）。两个范围都整个在 0 以下。
- **判据三过了：重定的档次范围包得住。** 130 个验证段上定的阈值是 0.774；168 个测试段里真实的档落在范围里的 153 段，91.1 %（87.5 % 到 95.3 %），要求不低于 80 %；范围平均 1.87 档。
- **和原来的默认模型成对比，五档的概率略准，其余差不多。** 同样的 168 段，两个模型的阈值都在同样的 130 个验证段上定（原来的是第 45 节重定的 0.747）：五档对数损失 0.832 → 0.788，差 −0.043（−0.085 到 −0.004），范围整个在 0 以下；“至少变长”的 Brier 分数 0.129 → 0.122，差 −0.0075（−0.019 到 +0.003）；最可能的一档答对 61.3 % → 64.9 %，差 +3.6 个百分点（−0.6 到 +7.9）；档次范围的覆盖 90.5 % → 91.1 %，差 +0.6 个百分点（−1.9 到 +3.1）；范围平均几档 1.82 → 1.87，差 +0.05（−0.01 到 +0.12）。除了对数损失，四个差的范围都碰到 0。
- **按跑之前定的条件，建议换默认模型。** 条件是：判据一至三都过，而且合抽的对数损失、Brier 分数新 − 旧的 95 % 范围都不整个在 0 以上（不明显变差）。两样都满足（对数损失还明显变好）。用户同意，换了。第 48 节把第 46 节连推一次的成对比较在 130 个验证段上也算了一遍：五档答对率在验证段上没有变好（66.4 % → 66.2 %），两批段合起来仍是变好（+3.8 个百分点，+0.6 到 +7.0），整段误差两边都几乎不变；验证段上、合起来的段上都没有哪一项明显变差（成对的差的 95 % 范围都碰到 0 或者偏向更好），默认模型没有换回去。
- **只报告：“偏向变长”没有变小。** 抽样连推的平均减真实的整段变化：测试段 +0.059（+0.034 到 +0.083），原来的 +0.062（+0.036 到 +0.088）；验证段 +0.037（+0.003 到 +0.073），原来的 +0.033（+0.000 到 +0.065）。可靠性表测试段三组也还是都说得偏高（说 0.15、0.47、0.91，实际 0.06、0.38、0.84），和原来的差不多。
- **只报告：控制器会当作“会变长”的段。** 范围全在“变长、明显变长”里的测试段，新旧都是 49 段，其中真的至少变长的 43 段、44 段。
- **只报告：档次头在验证样本上更准。** 验证交叉熵 2.7288 / 2.7294 / 2.7246，比原来的默认模型的（第 44 节：2.7601 / 2.7557 / 2.7481）低 0.023–0.031；两边的验证样本相同（6761 条）。

叫法：

- **原来的 / 新的**：原来的 = 换之前的默认模型（第 44 节带档次头的组合模型，形状小网络用 384 条训练运行训），这里用它在第 45 节合起来的样本上的检验结果（`models/20261218_check_runs`）；新的 = 这一节的三个（形状小网络是第 46 节用 766 条训练运行训的，档次头重训），比完以后换成了默认模型。图里叫 Shape network trained on 384 runs (previous default) 和 Shape network trained on 766 runs。
- **成对的差（图里的 Δ）**：同第 46 节，在同一批段上逐段相减再平均，新 − 原来；合抽的数一段一个（三个种子已经合在概率里），直接逐段相减；95 % 范围按测试运行整条有放回地重抽 2000 次。每个模型自己的数后面括号里的范围是 `check_levels` 算的（重抽 300 次），所以和成对比较文件里同一个数的范围略有出入。

### 怎么算的

- **档次头**：`models/20261218_shape_levels/configs/level_head_seed<k>.json`（和 `configs/level_head.json` 只差随机种子，同第 44 节），种子 k 的头接 `models/20261218_held_steps/learning_curve/field_no_plates_shape_net_runs200_seed<k>`；样本取 `data/20261218_train_runs_with_512`（训练样本 79130 条、验证样本 6761 条，和这三个小网络训练时的相同）。训练样本一步 Δa 的第 1、第 99 百分位是 −0.656、+0.704，98.2 % 落在箱的范围里（第 44 节 −0.657、+0.717、98.1 %），箱不用改。
- **整段检验**：每个种子跑 `check_holds --largest-fraction-min 0.5`，用 `data/20261218_check_runs_with_512`：169 个测试段、131 个验证段，每段抽样连推 100 份，随机数种子测试段 100 + k、验证段 200 + k（同第 44、45 节）。答不出的测试段 0、0、1 段（种子 2 的那一段是运行 423 的，和原来的种子 2、766 条的小网络都一样），种子 1 有一个验证段答不出（也和原来的一样）；合抽算进来的测试段 168 段、验证段 130 段。
- **合抽和重定档次范围**：`check_levels`，阈值是 130 个验证段的分数里第 ⌈131 × 0.9⌉ = 118 小的。基础概率还是第 45 节那份样本里训练运行的 329 段算的（检验用的样本没变），两个模型一样，所以“减基础概率”的差就是对数损失、Brier 分数本身的差。
- **成对比较**：`compare_holds`（这一节给它加了比合抽的档次概率，见“各处改了什么”），旧 = `models/20261218_check_runs/field_no_plates_shape_levels_seed<k>`，新 = 这一节的三个。
- **脚本和用时**：`models/20261219_766_train_runs/run_levels.sh`。机器上 12-19 09:11:18–09:16:25 UTC，一共 5 分 7 秒（16 个快核，三个种子一个接一个）：一个种子训练档次头约 14 秒（含读样本），带抽样的整段检验约 1 分 25 秒；合抽 1 秒，成对比较 2 秒。换了默认模型以后，例子动画要的种子 0 的一步检验和三个种子的 `hold_paths`（`run_default_cases.sh`，两样同时跑，一个用慢核、一个用快核）10:54:40–10:57:22 UTC，2 分 42 秒；其中一步检验 43 秒。
- **图**：`worldmodel/figures/level_compare.py`（笔记本上，5 秒），只读上面的检验结果。

### 判据

| 判据 | 新的 | 要求 | |
|---|---|---|---|
| 一：档次头不改连推 | 三个种子的整段检验除档次的概率外和 766 条的小网络逐位相同，`shape_net.pt` 逐字节相同 | 逐位相同 | 过 |
| 二：五档对数损失 − 基础概率 | −0.674（−0.818 到 −0.545） | 95 % 范围整个 < 0 | 过 |
| 二：“至少变长”的 Brier − 基础概率 | −0.119（−0.152 到 −0.075） | 95 % 范围整个 < 0 | 过 |
| 三：重定的 90 % 档次范围，测试段的覆盖 | 153 / 168，91.1 %（87.5 % 到 95.3 %） | 不低于 80 % | 过 |
| 建议换的条件：对数损失、Brier 分数，新 − 原来 | −0.043（−0.085 到 −0.004）；−0.0075（−0.019 到 +0.003） | 两个范围都不整个 > 0 | 满足 |

### 和原来的默认模型比（168 个测试段，98 条运行）

| | 原来的（384 条） | 新的（766 条） | 新 − 原来（95 % 范围） |
|---|---|---|---|
| 档次范围的阈值（同样的 130 个验证段上定） | 0.747 | 0.774 | — |
| 档次范围的覆盖 | 152 段，90.5 % | 153 段，91.1 % | +0.6 个百分点（−1.9 到 +3.1） |
| 范围平均几档 | 1.82 | 1.87 | +0.05（−0.01 到 +0.12） |
| 五档对数损失（基础概率 1.463） | 0.832 | 0.788 | −0.043（−0.085 到 −0.004） |
| “至少变长”的 Brier 分数（基础概率 0.240） | 0.129 | 0.122 | −0.0075（−0.019 到 +0.003） |
| 最可能的一档答对（永远答“基本不变”38.1 %） | 61.3 % | 64.9 % | +3.6 个百分点（−0.6 到 +7.9） |
| 范围全在第 3、4 档：段数（其中真的至少变长的） | 49（44） | 49（43） | — |
| 偏向“变长”，测试段：种子 0 / 1 / 2 → 平均 | +0.069 / +0.067 / +0.050 → +0.062（+0.036 到 +0.088） | +0.069 / +0.063 / +0.047 → +0.059（+0.034 到 +0.083） | — |
| 偏向“变长”，验证段：种子 0 / 1 / 2 → 平均 | +0.035 / +0.021 / +0.042 → +0.033（+0.000 到 +0.065） | +0.041 / +0.035 / +0.036 → +0.037（+0.003 到 +0.073） | — |
| 不校准的范围（两头各去掉 5 %）：测试段覆盖，平均几档 | 168 / 168，2.99 | 168 / 168，2.88 | — |
| 连推一次（第 46 节）：整段误差，五档答对率 | 0.1409，58.9 % | 0.1344，65.9 % | −0.0065（−0.0174 到 +0.0030），+6.9 个百分点（+2.7 到 +11.2） |

### 每个种子各自的、合抽的概率（测试段；括号里是 95 % 范围）

| | 段数 | 五档对数损失 | 减基础概率 | “至少变长”的 Brier | 减基础概率 | 最可能的一档答对 |
|---|---|---|---|---|---|---|
| 新的，种子 0 | 169 | 0.842 | −0.620（−0.762 到 −0.483） | 0.119 | −0.122（−0.156 到 −0.088） | 61.5 % |
| 新的，种子 1 | 169 | 0.819 | −0.643（−0.795 到 −0.501） | 0.127 | −0.114（−0.153 到 −0.073） | 62.7 % |
| 新的，种子 2 | 168 | 0.813 | −0.650（−0.789 到 −0.526） | 0.129 | −0.111（−0.146 到 −0.075） | 64.9 % |
| **新的，合抽** | 168 | 0.788（0.678 到 0.886） | −0.674（−0.818 到 −0.545） | 0.122（0.090 到 0.156） | −0.119（−0.152 到 −0.075） | 64.9 %（57.4 % 到 72.9 %） |
| 原来的，种子 0 / 1 / 2 | 169 / 169 / 168 | 0.895 / 0.903 / 0.838 | −0.568 / −0.559 / −0.625 | 0.134 / 0.138 / 0.125 | −0.108 / −0.104 / −0.116 | 61.5 / 58.0 / 63.7 % |
| 原来的，合抽 | 168 | 0.832（0.730 到 0.934） | −0.631（−0.764 到 −0.491） | 0.129（0.098 到 0.160） | −0.111（−0.144 到 −0.074） | 61.3 %（53.4 % 到 69.8 %） |

- 三个种子的对数损失都比原来的同一个种子低（差 0.025–0.084）；Brier 分数种子 0、1 低，种子 2 略高（0.129 对 0.125）。合抽比单个种子好（0.788 对 0.813–0.842），和第 44 节一样。

### 可靠性表（合抽的“至少变长”的概率；每格：段数，说的平均概率 → 实际的比例）

| 给的概率 | 测试段，原来的 | 测试段，新的 | 验证段，新的 |
|---|---|---|---|
| 0–1/3 | 69 段，0.17 → 0.07 | 70 段，0.15 → 0.06 | 58 段，0.12 → 0.03 |
| 1/3–2/3 | 44 段，0.47 → 0.34 | 42 段，0.47 → 0.38 | 24 段，0.50 → 0.58 |
| 2/3–1 | 55 段，0.91 → 0.85 | 56 段，0.91 → 0.84 | 48 段，0.92 → 0.83 |

测试段三组都还是说得偏高，和原来的差不多。交给控制器的仍是档次范围，不是概率本身（第 44 节）。

### 档次头的训练

| 种子 | 最好的一遍 | 验证交叉熵 | 训练交叉熵（最好的一遍） | 原来的默认模型（第 44 节） | 在机器上训练一个头 |
|---|---|---|---|---|---|
| 0 | 第 24 遍 | 2.7288 | 2.7012 | 第 34 遍，2.7601 | 14.3 秒 |
| 1 | 第 20 遍 | 2.7294 | 2.7088 | 第 33 遍，2.7557 | 14.3 秒 |
| 2 | 第 23 遍 | 2.7246 | 2.7040 | 第 32 遍，2.7481 | 14.5 秒 |

参数 11896 个，设置没改（120 遍，留下验证交叉熵最小的一遍）；训练样本翻了一倍，最好的一遍从第 32–34 遍提前到第 20–24 遍。

### 图（`figures/20261219_766_train_runs/`）

`fig_level_compare.png`（PDF 同名，183 毫米宽）：灰 = 原来的默认模型，蓝 = 新的。a 档次范围的覆盖（虚线 90 %，点线 80 % 的要求）；b 范围平均几档；c、d 对数损失、Brier 分数减基础概率；e 最可能的一档答对（虚线 = 永远答“基本不变”）；f 偏向“变长”（柱子 = 三个种子的平均，白点 = 每个种子）；g 可靠性；h 范围全在“变长、明显变长”里的测试段（整根 = 段数，深色那截 = 其中真的至少变长的）。a–e 横轴下面的 Δ 是成对的差和 95 % 范围。图上的数都在同一个文件夹的 `LEVEL_COMPARE.json` 里。图注（英文，n 已经填好）：

> Whole-hold level predictions of the response model with the shape network trained on 384 runs (previous default) and on 766 runs (level head retrained on the new network; adopted as the default after this comparison), each with three training seeds pooled, on the same 168 test trap holds from 98 runs. The thresholds of both 90% level ranges were calibrated on the same 130 validation holds (0.747 and 0.774). Bars, value over all holds; whiskers, 95% bootstrap confidence intervals from resampling test runs (300 resamples). Δ, paired difference (766 − 384 runs) over the same holds, with 95% confidence interval (2,000 resamples). (a) Fraction of test holds whose true level lies in the calibrated 90% level range; dashed line, 90% target; dotted line, 80% acceptance criterion. (b) Mean number of levels in the range. (c, d) Five-level log loss and Brier score of “at least longer” (levels 3–4), each minus the score of the base rates from the training holds (the same for both models); values below zero are better. (e) Fraction of test holds whose most probable level is the true level; dashed line, always predicting “unchanged”. (f) Mean over holds of the sampled-rollout mean minus the true whole-hold change of ln(length/width), each seed over the holds it answered (of 169 test and 131 validation holds); bars, mean of the three seeds; circles, individual seeds. (g) Reliability of the pooled probability of “at least longer” on test holds in three bins (0–1/3, 1/3–2/3, 2/3–1); grey diagonal, perfect calibration. (h) Test holds whose level range contains only the two “longer” levels; dark part, holds that truly became at least longer; numbers, truly longer / all.

`fig_check_runs.png`（PDF 同名，183 毫米宽）：清单第 4 步要第 45 节的对比图用新的默认模型重画，画在这里，第 45 节原来那张（`figures/20261218_check_runs/`）留着。画法和第 45 节一样：灰 = 原来的运行（种子 0–511），蓝 = 第 45 节新算的只进验证组、测试组的运行，橙 = 全部；a 两种阈值下档次范围的覆盖；b 偏向“变长”；c 可靠性；d、e 对数损失、Brier 分数减基础概率；f 最可能的一档答对。只有 a 格的“原来的范围”来路不同：新的默认模型没有像第 44 节那样只在原来的 512 条运行上检验过，这里用它自己在原来运行的 52 个验证段（和第 44 节是同样的 52 段）上定的阈值（`check_runs` 的 OLD_DIR 写 `own`）。图上的数在同一个文件夹的 `CHECK_RUNS.json` 里。

| 测试段（括号里是 95 % 范围） | 原来的运行（45 段，26 条） | 新运行（123 段，72 条） | 全部（168 段，98 条） |
|---|---|---|---|
| 档次范围的覆盖，原来的范围（阈值 0.731） | 39 段，86.7 %（76.7 % 到 93.8 %） | 106 段，86.2 %（80.0 % 到 92.7 %） | 145 段，86.3 %（82.0 % 到 91.2 %） |
| 档次范围的覆盖，全部验证段定的（阈值 0.774） | 40 段，88.9 %（80.2 % 到 96.5 %） | 113 段，91.9 %（86.7 % 到 96.4 %） | 153 段，91.1 %（87.5 % 到 95.3 %） |
| 五档对数损失 − 基础概率 | −0.646（−0.859 到 −0.468） | −0.684（−0.842 到 −0.544） | −0.674（−0.818 到 −0.545） |
| “至少变长”的 Brier − 基础概率 | −0.109（−0.171 到 −0.049） | −0.122（−0.165 到 −0.084） | −0.119（−0.152 到 −0.075） |
| 最可能的一档答对（永远答“基本不变”） | 64.4 %（44.4 %） | 65.0 %（35.8 %） | 64.9 %（38.1 %） |
| 偏向“变长”，测试段 | +0.055（−0.006 到 +0.110） | +0.061（+0.030 到 +0.093） | +0.059（+0.034 到 +0.083） |
| 偏向“变长”，验证段（52 / 78 / 130 段） | +0.023（−0.030 到 +0.085） | +0.047（+0.006 到 +0.085） | +0.037（+0.003 到 +0.073） |

- **阈值。** 只用原来运行的 52 个验证段定的是 0.731（第 48 小），碰巧和第 44 节给原来的默认模型定的一样（三个种子都答满时，合抽的概率是（份数 + 0.5）÷ 302.5，分数只能是 1/605 的整数倍，两个都是 442/605）；只用新运行的 78 个验证段定的是 0.830（第 72 小）；用全部 130 段定的 0.774 就是交给控制器的。
- **原来的、新的运行上差不多。** 原来的范围在两组上都包住约 86 %（低于 90 %，高于 80 % 的要求），全部验证段定的包住 88.9 %、91.9 %；对数损失、Brier 分数、最可能的一档，两组的范围大半重叠。第 45 节原来的默认模型：原来的范围包住 148 段（88.1 %），重定的 0.747 包住 152 段（90.5 %）。
- **偏向“变长”在两组的测试段上都在 +0.06 左右**；原来运行的段少，范围碰到 0。

图注（英文，n 已经填好）：

> Whole-hold level predictions of the response model with the shape network trained on 766 runs (analytic field only + shape network + level head; three training seeds pooled; adopted as the default) on the original 512 runs and on 256 additional runs generated only for validation and testing. Grey, original runs (seeds 0–511); blue, new runs (seeds 512–1535); orange, all runs. Test holds counted for all three seeds: 45, 123 and 168 (from 26, 72 and 98 runs); validation holds: 52, 78 and 130. Whiskers, 95% bootstrap confidence intervals from resampling runs within each group (300 resamples). (a) Fraction of test holds whose true level lies in the calibrated 90% level range. Original range, threshold calibrated on the 52 validation holds of the original runs; recalibrated range, threshold calibrated on all 130 validation holds. Dashed line, 90% target; dotted line, 80% acceptance criterion. (b) Mean over holds of the sampled-rollout mean minus the true whole-hold change of ln(length/width); bars, mean of the three seeds; circles, individual seeds. (c) Reliability of the pooled probability of “at least longer” (levels 3–4) on test holds in three bins (0–1/3, 1/3–2/3, 2/3–1); grey diagonal, perfect calibration. (d, e) Five-level log loss and Brier score of “at least longer”, each minus the score of the base rates from the training holds; values below zero are better. (f) Fraction of test holds whose most probable level is the true level; dashed lines, always predicting “unchanged”.

### 例子动画（`figures/20261219_766_train_runs_cases/`）

换了默认模型，按第 44 节的挑法和画法（`test_cases ... levels`）给新的默认模型重挑、重画。用的是新的种子 0 不带范围的一步答案（`PREDICTIONS.npz`），三个种子合抽的五档概率和档次范围（阈值 0.774，`CHECK_LEVELS_SCOPE.npz`），三个种子每一步以后的连推（`HOLD_PATHS_SCOPE.npz`；每段最后一步的抽样连推、连推一次和真实的变化，和三个种子的 `CHECK_HOLDS_SCOPE.npz` 里的逐位相同）；一步答案和每一步的连推是换了模型以后在机器上补算的（`run_default_cases.sh`）。三个种子都算进来的 168 个测试保持段（98 条测试运行）里：

- **可靠**：真实的档在档次范围里、又不是“基本不变”的段（95 段）里，合抽给真实那一档的概率最大的三段。
- **不可靠**：真实的档不在档次范围里的段（15 段）里，给真实那一档的概率最小的三段。
- 一条运行只挑一段。

| 类别 | 运行（种子） | 第几步（从 1 数） | 真实的整段变化（档） | 合抽的五档概率（第 0–4 档） | 档次范围 | 抽样连推：中位数（5–95 %） |
|---|---|---|---|---|---|---|
| 可靠 | 847 | 11–16 | +0.710（第 4 档） | 0.00 / 0.00 / 0.00 / 0.00 / 0.99 | 第 4 档 | +1.62（+1.19 到 +2.01） |
| 可靠 | 1327 | 1–12 | +0.676（第 4 档） | 0.00 / 0.00 / 0.00 / 0.01 / 0.98 | 第 4 档 | +0.89（+0.59 到 +1.24） |
| 可靠 | 1471 | 5–15 | +0.634（第 4 档） | 0.00 / 0.00 / 0.00 / 0.01 / 0.98 | 第 4 档 | +0.80（+0.48 到 +1.14） |
| 不可靠 | 871 | 16–25 | −0.089（第 2 档） | 0.00 / 0.01 / 0.04 / 0.30 / 0.65 | 第 3–4 档 | +0.48（+0.10 到 +0.90） |
| 不可靠 | 1223 | 10–20 | +0.207（第 3 档） | 0.00 / 0.00 / 0.00 / 0.06 / 0.94 | 第 4 档 | +0.65（+0.38 到 +1.08） |
| 不可靠 | 935 | 22–29 | +0.041（第 2 档） | 0.00 / 0.00 / 0.08 / 0.53 / 0.39 | 第 3–4 档 | +0.34（+0.09 到 +0.78） |

- **可靠的三段**都是线形声阱把团明显拉长（第 4 档；847 是线形，1327、1471 是转过去的线形），概率几乎全给了第 4 档，三段的抽样连推的中位数都比真实的大。847 同第 46 节：真实的长宽比头两步从约 1.23 拉到 2.50，后四步不再变长，中位数 +1.62 是真实的两倍多，第 4 档没有上限，所以档算对了。1327（199 个粒子）的长宽比从约 1.25 一步步拉到 2.47；1471（124 个粒子）从约 1.19 拉到 2.34，中间有两步略变圆，最后一步又略变圆（2.34 → 2.24）。
- **不可靠的三段**都是转过去的线形声阱，范围都比真实的档高（说得偏长）。871 同第 46 节：长宽比头两步从 1.51 变圆到 1.07，之后慢慢变回 1.38，整段基本不变。1223（938 个粒子）第一步从约 1.13 变到 1.05，第二步变回 1.22，之后慢慢拉到 1.39，整段 +0.21 是“变长”；团的面积从第一步结束时的约 5100 平方微米长到约 6900；模型给“明显变长”0.94。935（602 个粒子）第一步从约 1.39 变圆到 1.19，之后有起有落，最后一步到 1.45，整段基本不变；模型说变长（0.53）、明显变长（0.39）。
- **范围外的 15 段**里，11 段的范围比真实的档高（说得偏长），4 段偏低，和“偏向变长”一致。
- **和第 46 节挑的比。** 两次都挑中的是 847（可靠）和 871（不可靠）。第 46 节挑中的另外四段，在新的模型下 359、783 照样在范围里，1031、751 照样在范围外；换下来是因为给真实那一档的概率排名变了：可靠的 1327、1471 从 0.970、0.964 升到 0.980，排到了 359（0.980 → 0.977）和 783（0.974 → 0.964）前面；不可靠的 1223、935 从 0.193、0.107 降到 0.058、0.081，1031、751 从 0.028、0.094 升到 0.164、0.111。

**动画怎么放**同第 44 节：一段一个 `test_case_run_<种子>_steps_<AA>-<BB>.mp4`，只放这一段的几步（一步 1 秒，最后多停 1 秒）；a–e 的画法和 e 行的图注同第 44 节。每段最后一刻另存 PNG 和 PDF。笔记本上画六段（几段同时画）用了 12 分 55 秒。`fig_level_holds.png`（PDF 同名）：168 个保持段一段一个点，挑中的六段标了运行，图注同第 46 节。挑中的六段的数在 `TEST_CASES.json` 的 `runs` 里，全部 168 段的同样的数在 `selection` 里。

### 读这些数要知道的几件事

- **段还是不多。** 168 个测试段，除了对数损失，其余的差的范围都碰到 0；覆盖差一两段就是一个百分点左右。
- **阈值本身会晃。** 第 45 节说过，每个种子抽 100 份时阈值会晃 0.03 左右；新旧的阈值差 0.026（0.747 → 0.774），在这个晃动以内，范围平均多出的 0.05 档也可能是晃出来的。
- **对数损失变好、Brier 分数几乎不变。** 我的理解：对数损失看的是五档，Brier 分数只看“至少变长”这一个是非；新的在五档里分得更细（连推一次的五档答对率高 6.9 个百分点，最可能的一档答对高 3.6 个百分点），在“变长还是不变长”这一刀上和原来的差不多。没有另做检验。
- **“偏向变长”是老问题，训练运行翻倍没有改掉它。** 交给控制器的是在验证段上校准过的档次范围，验证段上的偏向已经算进阈值里（第 45 节）。
- **0.731 还是 0.747 的问题（第 45 节）不用再定了。** 默认模型换成新的以后，阈值跟着换成它自己在同样的 130 个验证段上定的 0.774。
- **只在仿真数据上量过**；到了真机上要重新查。

### 各处改了什么

- `worldmodel/model/check_levels.py`：合抽的几行（原来是 `main` 里面的 `combine`）提成了函数 `pool`，`compare_holds` 也用它；在第 45 节的三个种子上重跑，`CHECK_LEVELS_SCOPE.json`、`.npz` 和原来的逐位相同。
- `worldmodel/model/compare_holds.py`：两组都带档次头时多比合抽的档次概率（`levels`：五档对数损失、Brier 分数、最可能的一档答对、档次范围的覆盖和几档，每组的值和新 − 旧都带范围；每组的阈值在自己的验证段上定，两组的验证段要相同，否则报错）；“用点隔开的名字 → 一层套一层的 dict”的几行提成了函数 `nest`。重跑第 46 节 384 → 766 条的比较，结果和原来的文件逐位相同；拿原来的默认模型和自己比，档次的五个差都是 0，各组的数和第 45 节的相同。
- `worldmodel/figures/check_runs.py`：OLD_DIR 可以写 `own`，给没有只在原来的运行上检验过的模型用：a 格的“原来的范围”取它自己在原来运行的验证段上定的阈值（`CHECK_RUNS.json` 里叫 `original_validation_only`；给了 OLD_DIR 时照旧叫 `section_44`）。按第 45 节的命令重画，`CHECK_RUNS.json` 和 PNG 都和第 45 节的逐字节相同。
- `worldmodel/figures/level_compare.py`：默认模型换了，图例里 384 条的那一组从 current default 改叫 previous default，图重画（`LEVEL_COMPARE.json` 逐字节相同）。
- 新文件：`worldmodel/figures/level_compare.py`（命令见第 4 节）、`models/20261219_766_train_runs/run_levels.sh`（判据和建议换的条件写在开头）、`run_default_cases.sh`（换了默认模型以后，例子动画要的一步检验和 `hold_paths`）。脚本里的 Python 路径是机器上的。
- 没有动：仿真器、生成器、样本、模型 B、形状小网络和档次头的参数、档次头的设置和 `level_head.py`、`check_holds.py`、`check.py`、`hold_paths.py`、`test_cases.py`，第 44–46 节的结果文件。

### 文件在哪里

- `models/20261219_766_train_runs/`：三个带档次头的模型 `field_no_plates_shape_levels_seed0`（1、2；`level_head.pt`，从 766 条的小网络原样复制的 `shape_net.pt`、`BASE.json`，`TRAINING.json`，带范围的整段检验 `CHECK_HOLDS_SCOPE.json`、`.npz`；种子 0 的文件夹里还有换了默认模型以后补算的不带范围的一步检验 `CHECK.json`、`PREDICTIONS.npz`），合抽的 `CHECK_LEVELS_SCOPE.json`、`.npz`，成对比较 `COMPARE_HOLDS.json`，例子动画用的 `HOLD_PATHS_SCOPE.npz`（三个种子），脚本 `run_levels.sh`、`run_default_cases.sh`，`logs/`（机器上的日志和 `DONE` 里的起止时刻）。机器上和笔记本上各一份。
- `figures/20261219_766_train_runs/`：`fig_level_compare.png`、`.pdf`、`LEVEL_COMPARE.json`；用新的默认模型重画的第 45 节那张 `fig_check_runs.png`、`.pdf`、`CHECK_RUNS.json`。
- `figures/20261219_766_train_runs_cases/`：例子动画（六个 mp4，每段最后一刻的 PNG、PDF），`fig_level_holds.png`、`.pdf`，`TEST_CASES.json`。
- 这一节的代码、三个带档次头的模型（档次头的参数，复制的 `shape_net.pt` 和 `BASE.json`，训练记录，带范围的整段检验结果的 JSON，种子 0 的一步检验结果 `CHECK.json`）、合抽和成对比较的 JSON、两个脚本和日志、两张图的 PNG 和 JSON、六个例子动画（mp4 和最后一刻的 PNG）、`fig_level_holds.png` 和 `TEST_CASES.json`，12-19 同步到了 GitHub（`OZAKI39/trial_shape_change`）。例子动画画的四条新测试运行（种子 935、1223、1327、1471）每条运行各自的文件都带（847、871 前面已有）。不带的：`.npz`（`CHECK_HOLDS_SCOPE.npz`、`CHECK_LEVELS_SCOPE.npz`、`PREDICTIONS.npz`、`HOLD_PATHS_SCOPE.npz`，能由模型参数和样本重算，命令照这一节的两个脚本）、图的 `.pdf`。

## 48. 控制器的改动清单（第一轮）“先看模型会不会挑动作”：成批跑的看护、读档分叉、分叉检验——分叉靠得住、变形、搬运三条判据过了，安全那一条没过（2026-12-19；仿真、样本和模型打分在另租的机器上算，模型打分在笔记本上也算了一遍，图和动画在笔记本上画）

**这一节做了什么。** 到第 47 节为止的检验量的都是“换一个状态，模型答得准不准”。控制器要的是另一件事：“同一个状态下换动作，模型排得对不对”。样本里每个状态只走过一个动作，这件事离线量不了。照用户 12-19 给的“控制器的改动清单（第一轮）”，这一节只做清单标题里“先”的那一半，**分叉检验**：从测试运行里取 96 个真实出现过的状态（起点），每个起点让仿真器分别试 14 种声阱、各保持 6 步（1344 个分叉，另加 24 个核对用的），默认模型对同样的 14 种各往后推 6 步，再看模型挑的那一种在仿真器里是不是真的好。为此先改了两处生成器：成批跑的时候有程序看着每条运行（改动 1），能从一条运行的存档出发换一段动作再走几步（改动 2）。四条判据是清单在跑之前定的。每一步都重新挑的闭环是清单的下一轮，这一节没有做。仿真器里面的算法、模型的参数、已有的样本都没有动。

**结果。**

- **判据一过了：分叉的仿真靠得住。** 24 个起点各有一个“原样”的分叉（动作表不改，只是从存档接着走 6 步），它们存下来的粒子位置和原来那条运行从头到分叉的最后一步逐位相同（24 个都是，最大差 0 微米）；每一步的样本，除了最后一步，24 个起点也都逐个相同。最后一步有 4 个起点的样本有出入：粒子位置一样，分叉在最后一步后面接的是停住的画面，相机多认出了几个小团（见“判据一”一小节）。
- **判据二过了：模型挑的声阱比随便挑的明显更容易把形状变成想要的。** 变长（96 个起点）：模型挑的成功 99.0 %（95 个），随便挑 65.7 %，差 +33.2 个百分点（95 % 范围 +29.0 到 +37.1）。变圆（48 个长的起点）：模型挑的成功 81.2 %（39 个），随便挑 24.8 %，差 +56.5 个百分点（+45.6 到 +65.8）。两个范围都整个在 0 以上。
- **判据三过了：模型挑的搬运声阱让团朝目标方向走。** 96 个起点 × 4 个目标方向，模型挑的候选第 1 步朝目标方向平均走 34.0 微米（+31.4 到 +35.9）。384 次里有 382 次，模型挑的就是对准点偏向目标方向的那一个候选。
- **判据四没过（照这一节的定义；第 49 节把“出事”的定义改成不算压紧、出画面以后重算，是通过）：模型挑的声阱“出事”的比例比随便挑的高。** “没撑到 6 步或者出了事”的比例：模型挑的（变长 96 个、变圆 48 个合起来）9.7 %（144 个里 14 个），随便挑 6.8 %，差 +2.9 个百分点（+0.8 到 +5.3），范围整个在 0 以上；要求是范围不整个在 0 以上。这 14 个出的事全是同一种：某一步里团的面积掉到了这一步之前的七成以下，其中 1 个还没撑到 6 步；模型挑中的候选里没有分裂的，也没有丢失的。原因是模型为了达到目标挑的多数是三对喇叭合成的声阱（144 个里 118 个，出事的 14 个全在这里面），这类声阱一打开团就被压紧，面积掉得多（三对的线形 6–13 % 的分叉里出现，三对的点形 16 %；一对喇叭的线形 0–1 %），而随便挑的那一边有四成是一对喇叭的线形。“面积掉到七成以下算出事”是清单定的数；被压紧算不算不安全，要用户定（见“判据四差在哪”一小节）。
- **只报告：和手工规则比，变长一样，变圆不如它。** 手工规则（变长永远用“顺着长轴的线形、三对”，变圆永远用“点形、三对”）变长成功 99.0 %，和模型挑的一样；变圆成功 91.7 %，模型挑的 81.2 %，差 −10.4 个百分点（−18.8 到 −2.1），范围整个在 0 以下。事后最好（每个起点真实结果最好的候选，是上限）变长 100 %、变圆 93.8 %。模型在变圆上吃亏，是因为它把点形声阱压圆的本事说小了，在几个大的团上甚至说“三对的点形”会把团拉长，于是改挑了“横着长轴的线形、一对”，结果没压圆。搬运上模型挑的和手工规则几乎一样（34.0 对 34.2 微米）。
- **只报告：同一个起点上模型的排序大体是对的，幅度说得偏长。** 同一个起点的 10 个变形候选，模型的排序和真实的排序的相关系数平均 0.84；真实结果差 0.10 以上的两个候选（3499 对），模型排对 92.1 %。模型说的整段变化比真实的平均高 0.066（全部变形候选），它为“变长”挑中的候选上高 0.123。档次范围在全部分叉段上罩住 86.5 %（标称 90 %），在模型挑中的段上 93.0 %。
- **只报告：每种候选 6 步真能做到什么**（下一轮定闭环的目标用，表在“每种候选在仿真器里做到了什么”）：三对的线形 6 步把 ln(长 ÷ 宽) 拉大 0.29–0.58（中位数），一对的线形小得多（顺着长轴的那一个 0.19–0.25）；三对的点形把长的团压圆 0.26，对圆的团基本不变；对准点偏开 40 微米的点形，第 1 步团朝对准点走 35–38 微米，6 步一共走 190–230 微米。
- **改动 1 的三项核对都过了，成批跑没有出错。** 92 条重算到分叉那一步的运行和 1368 个分叉全部算完（其中 1 条和 15 个是试跑时算的），没有一条出错、被看护停下或重启；成批的那一次从启动到分叉全部算完 99.6 分钟（同时跑 24 个）。
- **顺带的改动：成对比较同时报验证段。** 第 46 节“训练运行翻倍以后五档答对率 58.9 % → 65.9 %”是在 168 个测试段上量的；同样的比较在 130 个验证段上是 66.4 % → 66.2 %（−0.3 个百分点，−4.3 到 +4.0），两批合起来 298 段是 62.2 % → 66.0 %（+3.8，+0.6 到 +7.0），和清单给的核对数相同。默认模型不换回去。
- **没有解决：机器上给模型打分的程序被“浮点异常”信号停掉了三次。** 都发生在一个模型种子算完、接着给下一个种子读样本的时候，留了调用栈的两次停在同一行；同样的程序在机器上放到调试器下面跑完了，在笔记本上也跑完了，两边写出来的三个结果文件逐字节相同，所以判据二到四的数没有受影响。原因没有查到（见“机器上模型打分被停掉”一小节）。

叫法：

- **起点**：一条测试运行里的某一步开始时的状态（粒子的位置），96 个，长的团、圆的团各 48 个。**长的 / 圆的** = 分叉那一刻主要的团的 ln(长 ÷ 宽) ≥ 0.20 / < 0.20。
- **候选**：一种声阱保持 6 步，14 种，编号 0–13（表在“改动 3”）：0–9 用来变形，10–13 用来搬运。**分叉** = 一个起点上走一个候选的那一次仿真。**原样** = 动作表不改、只是从存档接着走的分叉（候选号 14，核对用）。
- **保持段**：一个分叉里，从分叉那一步起声阱连着对着同一个团的几步（同第 44–47 节的接法）。**撑到 6 步** = 保持段接满 6 步，最后一步以后主要的团还在。
- **整段变化**：6 步前后 ln(长 ÷ 宽) 变了多少。**成功**：变长 = 撑到 6 步而且整段变化 ≥ +0.10（第 3、4 档）；变圆 = 撑到 6 步而且整段变化 ≤ −0.10（第 0、1 档）。
- **出事**：6 步里有一步主要的团分裂了、找不到了，或者一步以后的面积不到这一步之前的七成。
- **四种挑法**：**模型挑** = 变长取模型说的整段变化最大的候选，变圆取最小的，搬运取模型说的第 1 步位移在目标方向上最大的；**手工规则** = 变长用候选 5、变圆用候选 9、搬运用对准点偏向目标方向的那一个；**随便挑** = 这个起点上各候选的结果取平均；**事后最好** = 真实结果最好的那个候选。图里叫 Model's pick、Fixed rule、Random candidate、Best in hindsight。
- **范围**：95 % 范围，按起点整个有放回地重抽 2000 次（一个起点来自一条运行，随机数种子 0）。

### 改动 1：成批跑的看护，和三项核对

第 46 节再造训练数据时有两条运行一直没算完：709 号的子程序被直接结束，主程序空等了 10 个半小时；785 号卡在接触计算的求解库里 11 小时，仿真器自己 4 小时的上限只在每个小步开头看表，管不到一个小步里面。分叉检验要交给仿真器一千多次计算，一次卡死就拖住整批，所以先修。只改生成器外面的看护（`worldmodel/datagen/generate.py` 的 `watch`、`launch`），仿真器里面不动；求解库里为什么出不来没有查，709、785 两条也没有补进训练数据。

- **每条运行一个子进程，主程序自己看着。** 成批跑（`generate batch`，和下面的 `generate forks`）不再用 Python 的进程池：同时最多开 WORKERS 个子进程（`python -m worldmodel.datagen.generate run …`，解释器的选项和主程序相同，单线程），主程序每隔 5 秒把在跑的看一遍。每条运行的输出接在 `OUT_DIR/logs/run_<种子>.log` 后面。
- **子程序没了能发现。** 子进程的退出码不是 0（程序出错是 1；被信号结束时是哪个信号），写进这条运行的 `ERROR.txt`；文件夹里有存档时从存档再启动一次，只一次。以前程序出错时出错信息写在 `ERROR.txt` 里，现在出错信息在日志里，`ERROR.txt` 记的是退出码和日志在哪。
- **卡死能自己停。** 一条运行超过 `watch.stall_s` 秒没有算完新的一步（看存档 `resume.pkl` 的修改时间；这一次启动以后还没有新存档时从启动算起），主程序给子进程发 SIGABRT 结束它，在文件夹里写一个 `STOP` 文件，再从存档启动一次；生成器读到 `STOP` 就不再交给仿真器，这条运行按“停下”收尾（`RUN.json` 的 `simulation`：`ended` = `stopped`，`status` = `STALLED`，`reason` 写“第 n 步超时”），算完的整步照常取样本。还没有存档就卡住的运行（第 0 步里）没有算完的整步，只记 `ERROR.txt`。
- **时限定 1800 秒，单放在配置的 `watch` 一节**（`configs/generator.json`）。清单里写的是 `simulation.stall_s`；没有照写，是因为存档对不对得上是拿整份配置连说明文字一起比的，`simulation` 一节改一个字，以前的存档（比如下面核对要用的 785 号那一份）就接不上了。现在比的时候不看 `watch` 这一节（`generate.identity`），别的各节一个字都没动，所以以前的存档照样能接着算。
- **留下调用栈。** 子进程开着 PYTHONFAULTHANDLER：崩溃、被 SIGABRT 结束时把 Python 的调用栈写进它的日志。

三项核对（`data/20261219_run_scripts/old_runs.sh`、`watch_checks.sh`、`same_run.py`；机器上 12-19 15:39:13–15:44:03 UTC，连“改之前”的对照一共不到 5 分钟；记录在 `data/20261219_run_logs/checks/`）：

| 核对 | 做法 | 结果 | |
|---|---|---|---|
| 1 改了以后算出来的数不变 | 种子 1519（60 个粒子）、943（288 个粒子）各算 6 步：改之前的程序（机器上 12-18 那两批用的那一版）和改了以后的各算一遍，比每条运行的 `samples.npz`、`knobs.npz`、`trajectory.npz`、`objects.npz`、`start.npz` | 两条运行、五个文件里的 91 个数组都逐位相同 | 过 |
| 2 卡死的运行被停下 | 785 号的文件夹（带存档，第 27 步必卡）原样复制一份，时限临时设成 120 秒（`{"watch": {"stall_s": 120}}`），用 `generate batch` 接着算 | 启动 120 秒后看护把子进程停下（15:43:13 UTC），写了 `STOP` 和 `ERROR.txt`，再启动一次收尾：`RUN.json` 里 26 步、`ended` = `stopped`、`status` = `STALLED`、`reason` =“第 27 步超时”，样本 26 条；日志里有被停下那一刻的调用栈（停在 `microbubble/contact.py` 调接触计算的那一行，上面是 `generate.py` 的 `in_parts`，和第 46 节查到的是同一处）。整个过程 135 秒 | 过 |
| 3 子程序被结束后能续上 | 种子 943 算 6 步，第一份存档一出现就用 `kill -9` 结束算它的子进程 | `ERROR.txt` 记下 `killed by signal SIGKILL`，看护从存档再启动，`RUN.json` 的 `simulation.resumes` = 1；五个文件和不打断时（核对 1 算的）逐位相同 | 过 |

### 改动 2：读档分叉——同一个状态下试不同的动作

仿真器里一条运行的状态只有粒子的位置。生成器每算完一步都会存档，断了能从存档接着算，而且和不打断时逐个数相同（第 39 节）。所以“回到某一步、换一个动作再走几步”没有新写仿真的代码：把存档里后面几步的动作表换掉，照常接着算；粒子离场、小步减半这些特殊情况走的都是生成器原来的路。运行算完以后存档就删了，所以先按种子把原来那条运行重算到分叉那一步，把存档留下。第 14 节的老办法（`planner/execute.py`）是从 `trajectory.npz` 里存的位置出发，那里的位置是单精度的，接着算不能和原来逐位相同；存档里是双精度的位置，相机噪声的随机数状态也在里面。

`generate.py` 加了三个命令，`in_parts` 加了一个参数“算到哪一步为止”（`until`）：

- **`prefix`：把一条运行重算到第 n 步，留下存档。** 配置和种子取原来那条运行 `RUN.json` 里记的那一份，起始状态、旋钮、动作表照 `one_run` 按种子重新生成（`generate.prepare`），算到第 n 步开始之前停下，不写 `RUN.json`，写一个 `PREFIX.json`。放在 `data/20261219_fork_test/prefix/run_<种子>/`。
- **`fork`：从存档出发走一个候选。** 一个分叉是一个新文件夹（`runs/run_<分叉的编号>/`）：`resume.pkl` 复制一份，把里面动作表第 n 到 n + 5 步换成候选（`designed.clean_hold`），`resume_frames/` 里旧的画面用链接；只算到第 n + 6 步开始之前，然后照 `finish_run` 收尾：跟踪、取样本、写 `RUN.json`。算完以后它自己的存档和 `parts/` 删掉。
- **第 0 步分叉的起点不用 `prefix`。** 96 个起点里有 4 个正好在第 0 步分叉，没有要重算的步：`fork` 直接按种子从头造起始状态，改动作表。清单里没有写到这种情况。
- **最后一步的团要认全。** 跟踪程序连续看到一个团 5 张画面才认它。交给跟踪程序的画面在最后多加 4 张，粒子不动、只有相机噪声在变（同 `planner/execute.py` 的做法）；样本只取到第 n + 6 步。
- **分叉的编号。** `RUN.json` 多一项 `fork`：原来的种子、第几步分叉、第几个起点、第几个候选、分叉的编号。编号 = 原来的种子 + 8 000 000 ×（候选号 + 1）；它除以 8 的余数和原来的种子相同，按现有的划分规则仍是测试运行。
- **汇总。** `collect`、`retake` 照常写 `dataset.npz`、`dataset_main_clump.npz`：分叉只留第 n 步以后的样本（前面的步是原来那条运行的重复），`seed` 一列写分叉的编号，多两列 `fork_state`、`fork_candidate`。
- **`forks`：成批跑。** 读清单，先算全部 `prefix`，再算全部分叉，都由改动 1 的看护看着；已经有 `PREFIX.json`、`RUN.json` 的跳过。`prefix` 的存档留着不删。

### 改动 3：起点和候选动作

规则和数都写在 `configs/fork_test.json`，`worldmodel/planner/fork_states.py` 照着写出清单 `data/20261219_fork_test/FORK_STATES.json`（不算仿真，几秒；在笔记本上写的，传到机器上）。

**起点**（规则先定，照着取）：

1. 样本用 `data/20261218_check_runs_with_512/dataset_main_clump.npz`。运行只取第 45 节那一批的测试运行：种子不小于 512、除以 8 余 7，共 128 条。它们是 12-18 用现在的仿真器和生成器算的。
2. 128 个种子从小到大排好，用 `numpy.random.default_rng(0).permutation` 打乱一次，取前 96 条，一条运行出一个起点。
3. 一条运行里合格的步：这条样本的主要的团是画面里最大的团（`clump` = 0）；在范围里（没有分散）；团不贴着画面的边；后面还有 6 步。
4. 第 i 条（从 0 数）：i 是双数时只在长的团里取（ln(长 ÷ 宽) ≥ 0.20），单数时只在圆的团里取；那一类一步都没有时在全部合格的步里取。取哪一步用 `numpy.random.default_rng([0, 种子]).choice(合格的行号)`。
5. “在范围里”照读样本的程序的读法：有 3 条运行在样本文件里没有第 0 步，算不出“分散了没有”，按在范围里算（`data.load` 就是这样做的）。只有照这个读法，取出来的清单才和清单里给的核对数对得上。

核对（清单里给的数，全部对上）：长的起点 48 个、圆的 48 个，没有退而求其次的；分叉的步号平均 11.8、最大 24，加起来 1137 步；头五个起点（种子，步号）是（1519，14）、（943，15）、（1335，21）、（791，3）、（1487，21）。起点的团面积 227–12627 平方微米，中位数 3258。

**候选动作**（每个起点 14 种，候选号固定；头 24 个起点另加一个“原样”，一共 96 × 14 + 24 = 1368 个分叉）：

| 候选号 | 声阱 | 开几对喇叭 | 对准哪里 | 用来做什么 |
|---|---|---|---|---|
| 0–3 | 线形，声压为零的那条线和团的长轴夹 0°、45°、90°、135° | 一对 | 团的中心 | 变形 |
| 4 | 点形 | 一对加垂直的一对 | 团的中心 | 变形 |
| 5–8 | 线形，同样四个方向 | 三对合成 | 团的中心 | 变形 |
| 9 | 点形 | 三对合成 | 团的中心 | 变形 |
| 10–13 | 点形 | 三对合成 | 离团的中心 40 微米：横向 +、沿通道 +、横向 −、沿通道 − | 搬运 |
| 14 | 原样：动作表不改 | — | — | 核对（只在头 24 个起点上算） |

- **共同的设置。** 音调 2.5 MHz；强弱 1；不加扰动；保持 6 步；每一步照生成器的做法按团此刻的位置重新对准；对准分叉那一刻画面里最大的团。
- **线形的方向。** 8 对喇叭的连线每 22.5° 一个，线形声阱声压为零的那条线垂直于连线。取零线和团的长轴夹角最小的那一对当 0°，往后每隔两对是 45°、90°、135°；点形用 0° 的那一对。96 个起点上候选 0 的零线和长轴最多差 11.2°，平均 5.4°（方向每 22.5° 才有一个，最多就差这么多）。

### 改动 4：分叉检验怎么算（`worldmodel/planner/fork_test.py`）

- **每个分叉的保持段。** 第一条样本 = 分叉那一步、主要的团是画面里最大的团、声阱对着它的那一条；往后怎么接用 `check_holds.followed`，和第 44–47 节的整段检验同一个接法。“原样”的分叉不在这里用。1344 个分叉里 1342 个有保持段；没有的 2 个都是候选 10（对准点横向偏开），分叉那一步没有“声阱对着最大的团”的样本，按没撑到算。保持段不满 6 步的有 21 个（18 个是搬运的候选）：12 个是主要的团找不到了，9 个是团还在、只是不在面积最大的 4 个团里了或者声阱对着的团换了。撑到 6 步的 1318 个。
- **真实的数。** 撑没撑到 6 步；整段变化和它的档；第 1 步、第 6 步以后主要的团挪了多少；6 步里有没有出事，分裂、找不到、面积掉到七成以下三种分开记。
- **模型的数。** 默认模型的三个种子（`models/20261219_766_train_runs/field_no_plates_shape_levels_seed0`、1、2）各连推一次，整段变化取三个种子的平均；三个种子合抽的五档概率和档次范围（每个种子每段抽 100 份，阈值用现成的 0.774，不重定）；第 1 步答的位移（三个种子平均）；两个风险分。连推、抽样、合抽调用的都是 `check_holds`、`check_levels` 里现成的函数。模型每一步读的旋钮和近邻，是这个分叉里仿真器真实走过的那一步的（同第 44–47 节）。
- **真实里没撑到 6 步的分叉，模型照样推 6 步。** 清单里没有写这种情况。这样的分叉后面几步没有真实的样本，用它最后一条真实样本的近邻和旋钮补满 6 步（上一步的旋钮也换成这一步的）。不这样做，模型就永远不会挑中“真实里没撑到”的候选，判据四会偏向模型。1342 个有保持段的分叉模型都答得出 6 步。
- **判据**（清单在跑之前定的；`FORK_TEST.json` 的 `criteria`）：

| 判据 | 量什么 | 要求 | 结果 | |
|---|---|---|---|---|
| 一：分叉靠得住 | 24 个“原样”的分叉和原来那条运行比 | 粒子位置逐位相同 | 24 个都逐位相同 | 过 |
| 二：变形 | 成功率，模型挑 − 随便挑；变长、变圆各一个差 | 两个差的 95 % 范围都整个在 0 以上 | 变长 +33.2 个百分点（+29.0 到 +37.1）；变圆 +56.5（+45.6 到 +65.8） | 过 |
| 三：搬运 | 模型挑的候选，第 1 步朝目标方向走的距离的平均 | 95 % 范围整个在 0 以上 | 34.0 微米（+31.4 到 +35.9） | 过 |
| 四：安全 | 没撑到 6 步或出了事的比例，模型挑（变长、变圆合起来）− 随便挑 | 95 % 范围不整个在 0 以上 | +2.9 个百分点（+0.8 到 +5.3） | 没过 |

### 成批跑的记录（机器上，12-19；`data/20261219_run_scripts/fork_batch.sh`，日志在 `data/20261219_run_logs/batch/`）

- **试跑**（15:44:18–15:44:56 UTC）：起点 0（种子 1519，第 15 步；60 个粒子）的 `prefix` 13 秒，14 个候选和 1 个“原样”的分叉一共 12 秒；“原样”的分叉和原来的运行逐位相同以后才启动成批的。
- **`prefix`**（15:46:31 起）：还要算的 91 条同时跑 24 条，28.6 分钟算完；最后算完的是种子 919 的那一条（1715 秒算完，别的 90 条在 670 秒以内）。92 条一共用了 3.6 核时。
- **分叉**：还要算的 1353 个同时跑 24 个，71 分钟算完；按 24 个核一直占满算是 28.4 核时，平均一个分叉 76 核秒（6 步仿真、跟踪、取样本都在内）。清单估的是 `prefix` 约 4 核时、分叉 43 核时、一共 2–2.5 小时；实际从启动到分叉全部算完 99.6 分钟。
- **看护没有出过手**：没有一条运行写 `ERROR.txt` 或 `STOP`，没有重启的。
- **汇总**：`collect`、`retake` 7 秒。1368 个分叉都走完了（`runs_by_end.all_steps` = 1368），样本 8208 条（每个分叉 6 步）。
- **种子 919 的那一条，我手动把它的存档时间刷新了一次。** 这条运行 12-18 算的时候第 9 步用了 2103 秒，超过 1800 秒的时限；照这样它的 `prefix` 会被看护停下，这个起点的 15 个分叉就都算不成。所以它算到那一步的时候，我在 16:06:48 UTC 对它的存档 `resume.pkl` 执行了一次 `touch`（机器上记在 `manual_actions.log`，日志里有），让看护从这一刻重新计时。事后看这一次用不着：这条 `prefix` 21 步一共只用了 1665 秒，没有哪一步超过时限。我的猜测：12-18 那一步慢，是当时 24 条大的运行挤在一起算；这一次它是最后一条，别的核都闲着。1800 秒对最大的那几条运行偏紧：12-18 那一步是正常算完的，照现在的时限会被当成卡死停下。时限的数没有改。
- **`prefix` 的存档算完以后删了。** 92 条的存档（`data/20261219_fork_test/prefix/` 里每条的 `resume.pkl`、`resume_frames/`、`parts/`，一共 4033 个文件、5.9 GB）只在机器上放过，没有下载到笔记本，也不进同步。分叉都算完以后再用不着，用户同意以后在 12-19 20:55:54 UTC 删掉，机器的数据盘空出 6 GB（删了哪些，一行一个记在 `data/20261219_run_logs/batch/prefix_archives_deleted.log`）。每条的 `PREFIX.json` 和 `start.npz` 留着，机器上和笔记本上的相同。以后要从这些起点再分叉，得先用 `generate prefix` 把要用的那几条重算出来（92 条全算是 3.6 核时）；`forks` 看到 `PREFIX.json` 会当成已经算过而跳过这一步。

### 判据一：“原样”的分叉和原来那条运行比（`figures/20261219_fork_test/FORK_SAME.json`）

头 24 个起点各有一个“原样”的分叉。每个比三样：

| 比什么 | 结果 |
|---|---|
| 粒子位置（`trajectory.npz`，从头到分叉的最后一步，41–151 张画面） | 24 个起点都逐位相同，最大差 0 微米 |
| 主要的团（分叉那一步最大的团，一步一步跟到最后）：最后的位置、整段变化 | 24 个起点都对得上，差都是 0 |
| 样本（每一步各个主要的团之前、之后的数） | 最后一步之前：24 个起点都逐个相同。最后一步：20 个相同，4 个有出入 |

- **最后一步有出入的 4 个起点**（种子 1335、1415、647、1375）：粒子位置逐位相同，差别出在跟踪上。跟踪程序连续 5 张画面看到一个团才认它；原来那条运行在这一步后面接着走下一步，分叉在后面接的是 4 张粒子不动的画面，于是有几个小团在分叉里被认出来了、在原来的运行里没有。4 个起点里，画面里最大的那个团自己的位置和形状两边都一样；有出入的是它或者别的团“变成了哪几个团”（3 个起点多记了一次分裂）。清单定的做法（最后多加 4 张停住的画面）本来就会带来这种差别，这一项只报告，不算进判据。
- **这对别的判据的影响。** 所有分叉的最后一步都是这样接的，模型挑的和随便挑的一样受影响；判据二到四比的是同一批分叉里的不同候选，不和原来的运行比。
- 有一个起点（种子 1111，第 23 步）主要的团在第 2 步以后就找不到了，两边都是。比它的整段变化时两边都是空值，程序第一遍把“空值对空值”当成了对不上（记成 23 个对得上）；改成两边都没了算一样以后重跑，24 个。粒子位置逐位相同这一项两遍都是 24 个，判据的结论没有变。

### 每种候选在仿真器里做到了什么（只报告；96 个起点，长的、圆的各 48 个；`FORK_TEST.json` 的 `reported.per_candidate`）

整段变化是 6 步前后 ln(长 ÷ 宽) 的变化，只算撑到 6 步的分叉，表里是中位数。“面积掉到七成以下”是出事的三种里的一种；变形的 960 个分叉里出事的 58 个，其中 56 个是这一种，分裂 1 个，找不到 1 个。

| 候选 | 声阱 | 撑到 6 步 | 出事 | 其中面积掉到七成以下 | 整段变化：长的起点 | 整段变化：圆的起点 | 变长成功（96 个起点） | 变圆成功（48 个长的起点） |
|---|---|---|---|---|---|---|---|---|
| 0 | 线形 0°，一对 | 100 % | 0 % | 0 % | +0.19 | +0.25 | 83.3 % | 2.1 % |
| 1 | 线形 45°，一对 | 100 % | 1.0 % | 1.0 % | +0.09 | +0.21 | 69.8 % | 6.2 % |
| 2 | 线形 90°，一对 | 100 % | 0 % | 0 % | −0.09 | +0.18 | 42.7 % | 45.8 % |
| 3 | 线形 135°，一对 | 100 % | 1.0 % | 1.0 % | +0.06 | +0.20 | 66.7 % | 12.5 % |
| 4 | 点形，一对加垂直的一对 | 99.0 % | 6.2 % | 6.2 % | −0.17 | −0.01 | 6.2 % | 77.1 % |
| 5 | 线形 0°，三对 | 100 % | 6.2 % | 6.2 % | +0.44 | +0.58 | 99.0 % | 0 % |
| 6 | 线形 45°，三对 | 100 % | 9.4 % | 8.3 % | +0.41 | +0.55 | 96.9 % | 2.1 % |
| 7 | 线形 90°，三对 | 100 % | 12.5 % | 12.5 % | +0.29 | +0.53 | 89.6 % | 10.4 % |
| 8 | 线形 135°，三对 | 100 % | 7.3 % | 7.3 % | +0.40 | +0.54 | 99.0 % | 0 % |
| 9 | 点形，三对 | 97.9 % | 16.7 % | 15.6 % | −0.26 | −0.02 | 4.2 % | 91.7 % |

搬运的四个候选（点形，三对，对准点离团的中心 40 微米）：

| 候选 | 对准点偏向 | 撑到 6 步 | 出事 | 第 1 步朝对准点走（中位数） | 第 1 步朝着它走的比例 | 6 步一共朝对准点走（中位数） | 整段变化：长的 / 圆的起点 |
|---|---|---|---|---|---|---|---|
| 10 | 横向 + | 95.8 % | 15.6 % | 35.1 微米 | 96.9 % | 189 微米 | −0.22 / +0.03 |
| 11 | 沿通道 + | 90.6 % | 24.0 % | 37.9 微米 | 100 % | 229 微米 | −0.22 / −0.03 |
| 12 | 横向 − | 96.9 % | 18.8 % | 36.6 微米 | 100 % | 205 微米 | −0.21 / −0.00 |
| 13 | 沿通道 − | 92.7 % | 22.9 % | 37.8 微米 | 100 % | 231 微米 | −0.24 / −0.04 |

- **三对的线形不管朝哪个方向都把团拉长**，连零线横着长轴的那一个（90°）也是（长的起点 +0.29）；一对的线形弱得多，方向才分得出来：顺着长轴拉长（+0.19），横着长轴的略压圆（−0.09）。线形对圆的团拉得比长的团多。
- **把长的团压圆靠点形**：三对的 −0.26（成功 91.7 %），一对加垂直的一对 −0.17（77.1 %）。圆的团在点形里基本不变。
- **偏开 40 微米的点形，团一步跟过去 35–38 微米，6 步 190–230 微米**（声阱每一步都按团此刻的位置重新偏开 40 微米，所以一直在走）；搬的时候长的团同时被压圆约 0.22。搬运的候选出事比不偏开的同一种声阱（候选 9，16.7 %）多一些，384 个分叉里出事 78 个：面积掉到七成以下 71 个，找不到 14 个，分裂 7 个（一个分叉可以占两种）。
- 模型说的各候选的中位数和真实的方向一致，幅度略有出入：三对的线形说得偏长（长的起点上说 +0.42 到 +0.56，真实 +0.29 到 +0.44），三对的点形在长的起点上说得偏小（说 −0.17，真实 −0.26）。

### 四种挑法（判据二、三；`FORK_TEST.json` 的 `goals`、`move`；括号里是 95 % 范围）

| | 随便挑 | 手工规则 | 模型挑 | 事后最好 | 模型挑 − 随便挑 | 模型挑 − 手工规则 |
|---|---|---|---|---|---|---|
| 变长成功（96 个起点） | 65.7 % | 99.0 % | 99.0 % | 100 % | +33.2 个百分点（+29.0 到 +37.1） | 0.0（−3.1 到 +3.1） |
| 变圆成功（48 个长的起点） | 24.8 % | 91.7 % | 81.2 % | 93.8 % | +56.5（+45.6 到 +65.8） | −10.4（−18.8 到 −2.1） |
| 搬运：第 1 步朝目标方向走（96 个起点 × 4 个方向） | 0.0 微米 | 34.2 微米 | 34.0 微米 | 36.0 微米 | +34.0 微米（+31.4 到 +35.9） | −0.2 微米（−0.5 到 0.0） |

- **变长**：模型挑的全是三对的线形：候选 5 挑了 46 次、候选 6 挑了 24 次、候选 8 挑了 20 次、候选 7 挑了 6 次。没成的 1 个（种子 975，第 1 步）：模型挑了候选 6，说 +0.72，真实 +0.04；手工规则的候选 5 在这个起点上真实 +0.34。
- **变圆**：模型挑了候选 9（三对的点形）22 次、成 19 次，候选 4（一对加垂直一对的点形）13 次、成 11 次，候选 2（横着长轴的线形，一对）13 次、成 9 次。没成的 9 个里：3 个（种子 935、1199、1167，团的面积 5100–8300 平方微米，比中位数 3258 大）是模型说候选 9 会把团拉长（说 +0.54、+0.18、+0.55；真实 −0.14、−0.63、−0.26），于是改挑候选 2，候选 2 真实里没压圆；4 个是手工规则的候选 9 在那个起点上也不成的（其中种子 1519 的那个团只有 227 平方微米，被点形声阱压紧以后不在面积最大的 4 个团里了，没撑到 6 步）；剩下 2 个模型挑的候选只差一点（真实 −0.098、−0.090，要求不大于 −0.10），手工规则在这两个起点上成了。
- **搬运**：随便挑是 0，是因为四个候选分别朝四个方向偏，取平均正好抵消。模型在 384 次里 382 次挑的就是手工规则的那一个；模型答的第 1 步位移和真实位移方向一致（夹角余弦平均 0.97），长度是真实的 1.08 倍（中位数；382 个真实位移超过 1 微米的分叉）。
- **读法**：这一轮的候选里有“明摆着对”的手工规则，模型能做到的最好结果就是和它打平。变长、搬运打平了；变圆输了 10 个百分点，原因在模型对三对的点形声阱的预测上，不在挑法上。

### 判据四差在哪（`FORK_TEST.json` 的 `safety`）

- **数。** 没撑到 6 步或者出了事的比例：模型挑的 9.7 %（+5.0 到 +15.1），随便挑 6.8 %（+3.8 到 +10.5），差 +2.9 个百分点（+0.8 到 +5.3）。
- **模型挑中的 144 个分叉里出事的 14 个**：变长 96 个里 7 个（候选 5 的 46 个里 2 个，候选 6 的 24 个里 1 个，候选 8 的 20 个里 4 个），变圆 48 个里 7 个（全在候选 9 的 22 个里）。14 个全是“一步里面积掉到七成以下”，没有分裂，没有找不到；其中 1 个同时没撑到 6 步（上面说的种子 1519）。
- **出在第 1 步。** 变形候选出的 58 次事里 55 次在第 1 步：声阱一打开，团被压紧，相机看到的面积一下子小了。三对的变形候选里，按起点的团的大小分三组，面积掉到七成以下的比例是 6.9 %（最小的一组，227–2133 平方微米）、11.3 %、11.9 %（最大的一组，4462–12627 平方微米）。
- **为什么模型挑的更多。** 模型挑的 144 个里 118 个是三对喇叭合成的声阱（达到目标靠的就是它们），随便挑的那一边 10 个候选里只有 5 个是。手工规则用的也是三对的声阱。
- **我的判断**：判据四没过是实情，按清单的定义模型挑的动作更容易“出事”；不过出的事只有“团被压紧”这一种，模型挑的候选没有把团弄裂或弄丢。被压紧算不算不安全、七成这个数合不合适，清单在“局限”里说过是定的数，要用户定。模型现有的两个风险分认不出这种事（见下一小节），所以这一轮没有现成的办法让模型避开它。

### 模型的排序、偏高、档次范围、保守的挑法、风险分（只报告；`FORK_TEST.json` 的 `reported`）

- **排序。** 同一个起点的 10 个变形候选（模型有答案、真实里也撑到 6 步的），模型的排序和真实的排序的 Spearman 相关系数，96 个起点平均 0.835。真实的整段变化差 0.10 以上的两个候选一共 3499 对，模型排对 92.1 %。
- **模型说得偏长。** 模型说的 − 真实的整段变化：全部变形候选平均 +0.066；模型为“变长”挑中的候选 +0.123（挑最大的，偏高的更容易被挑中）；为“变圆”挑中的候选 +0.028（正的 = 模型说压圆得比真实的少）。和第 45–47 节量到的“偏向变长”（+0.06 左右）是同一个方向。
- **档次范围。** 撑到 6 步的 1318 个分叉段上，真实的档落在档次范围里的 86.5 %（标称 90 %；第 47 节在测试段上是 91.1 %）；模型挑中的 143 段上 93.0 %。这里的段是固定 2.5 MHz 的干净声阱，和定阈值时用的验证段不是同一种条件。
- **保守的挑法**（只在“档次范围整个落在目标那一边”的候选里挑）。变长：96 个起点里 95 个挑得出来，成 94 个（98.9 %）。变圆：48 个里 26 个挑得出来，成 25 个（96.2 %）；另外 22 个起点上没有一个候选的档次范围整个在“变圆”那一边。
- **风险分。** 两个风险分把出事的分叉排在前面的本事（0.5 = 瞎猜，1 = 全排对；1342 个有保持段的分叉，第 1 步出事的 114 个，没撑到或出事的 136 个）：“主要的团会多出几个团”0.64、0.60；“1 − 还在的把握”0.73、0.76。清单在以前的样本上量到的是 0.83–0.85，但那里只看音调就有 0.80；这里的候选全是 2.5 MHz，音调帮不上忙，剩下的本事不大。这两个分是为分裂和丢失设的，这里出的事九成是面积变小。

### 机器上模型打分被“浮点异常”停掉（没有解决）

- **经过。** `fork_test score` 在机器上不带调试器跑了三遍，三遍都被系统的“浮点异常”信号（SIGFPE，退出码 136）停掉：成批脚本里的那一遍（17:32:03 UTC）、开着 PYTHONFAULTHANDLER 重跑的两遍（17:44:14、18:12:49 UTC）。第一遍没有留调用栈，只知道停在第一个模型种子算完以后。后两遍日志里的 Python 调用栈一样：停在 `worldmodel/model/data.py` 的 `knob_numbers`（读样本时把旋钮换成一串数的那一行，只有乘法和 cos、sin），由 `data.load` 调用；一遍是第一个种子算完、给第二个种子读样本的时候，另一遍是第二个种子算完、给第三个种子读样本的时候。同一行在这之前（给第一个种子读样本时）是正常的，读到的数里没有空值、无穷大。
- **没崩的几遍。** 同样的命令放在调试器 gdb 下面跑（想在崩的那一刻记下是哪一种异常、在哪个库里），14 分钟跑完，没有崩（18:14:40–18:28:48 UTC）。照 `score` 的顺序把头两个种子一步一步做、每一步后读一次浮点控制字的小程序（`data/20261219_run_scripts/fpe_trace.py`）跑了两遍带抽样连推的，都没有崩，控制字每一步都正常（所有浮点异常都屏蔽着）。笔记本上同样的命令跑完了（39 分钟）。
- **结果没有受影响。** gdb 下面在机器上跑完的那一遍，和笔记本上跑完的那一遍，写出来的 `FORK_TEST.json`、`FORK_TEST.npz`、`FORK_PATHS.npz` 三个文件逐字节相同（md5 相同）。试跑时一个起点的结果两边也逐位相同。
- **查到的和没查到的。** 机器上的 numpy 是 2.2.6，笔记本上是 1.26.4（PyTorch 都是 2.5.1 的 CPU 版）。读系统日志要管理员权限，读不了；调试器下面又没有复现，所以是哪一种异常、出在哪个库里没有查到。我的猜测：和机器上这一版 numpy 或者它和 PyTorch 的线程库在这种处理器上的配合有关，不是程序算错了；这只是猜测，没有证据。崩的三遍都发生在抽样连推（12 个线程满负荷算 5 分钟）刚结束的时候。
- **影响到哪。** 只影响 `fork_test score` 这一个程序在机器上能不能一口气跑完；以前的检验程序没有遇到过（它们的抽样连推小得多：一百多个保持段，这里是 1342 个）。程序没有为绕开它改写法。

### 顺带的改动：成对比较同时报验证段（`worldmodel/model/check_holds.py`、`compare_holds.py`）

第 46 节“训练运行翻倍（384 → 766 条）以后五档答对率 58.9 % → 65.9 %”是在 168 个测试段上量的，测试段已经用来做过三次决定。清单要求以后每次比较多看一批段：整段检验把验证段的连推结果也存下来，成对比较多出 `validation`（验证段）和 `both`（测试段和验证段合起来）两项，各有同样的四个数和成对的差。

- **原有的结果没有变。** 第 46 节比过的两组小网络（384 条、766 条训练运行，各三个种子）在机器上重跑整段检验（`check_holds --largest-fraction-min 0.5`，原来的文件先备份）：六个 `CHECK_HOLDS_SCOPE.json` 和原来的完全相同，`.npz` 里原有的数组逐位相同，只多出 5 个验证段的数组。新写的成对比较文件 `COMPARE_HOLDS_runs100_to_200_with_validation.json` 里测试段的部分和原来的 `COMPARE_HOLDS_runs100_to_200.json` 完全相同，原来的文件没有动。
- **数**（384 条 → 766 条；括号里是成对的差的 95 % 范围）：

| | 段 / 运行 | 整段误差 | 五档答对率 | 平均差几档 | 排序相关 |
|---|---|---|---|---|---|
| 测试段（第 46 节） | 168 / 98 | 0.1409 → 0.1344（−0.0065，−0.0174 到 +0.0030） | 58.9 % → 65.9 %（+6.9 个百分点，+2.7 到 +11.2） | 0.440 → 0.377（−0.063，−0.111 到 −0.019） | 0.821 → 0.827（+0.006，−0.028 到 +0.037） |
| 验证段 | 130 / 86 | 0.1460 → 0.1490（+0.0031，−0.0090 到 +0.0152） | 66.4 % → 66.2 %（−0.3，−4.3 到 +4.0） | 0.356 → 0.379（+0.023，−0.028 到 +0.073） | 0.894 → 0.888（−0.006，−0.036 到 +0.019） |
| 两批合起来 | 298 / 184 | 0.1431 → 0.1408（−0.0024，−0.0108 到 +0.0052） | 62.2 % → 66.0 %（+3.8，+0.6 到 +7.0） | 0.404 → 0.378（−0.026，−0.062 到 +0.013） | 0.861 → 0.859（−0.002，−0.023 到 +0.019） |

- **读法。** 五档答对率在测试段上明显变好，在验证段上没有变；两批合起来仍是变好，范围不碰 0。384 条的小网络在验证段上本来就比在测试段上答得好（66.4 % 对 58.9 %），所以测试段上那 7 个百分点里有一部分是“这一批测试段碰巧对 384 条的那一组不利”。清单给的核对数（验证段 130 段、86 条运行，0.1460 → 0.1490，0.6641 → 0.6615；合起来 298 段，0.1431 → 0.1408，0.6219 → 0.6600）全部对上。验证段上、合起来的段上都没有哪一项明显变差，默认模型不换回去。

### 图（`figures/20261219_fork_test/`；`worldmodel/figures/fork_test.py`，在笔记本上画）

- `fig_fork_test.png`（PDF 同名；183 毫米宽，四格）：
  - **a** 10 个变形候选 6 步以后真实的整段变化，一个分叉一个点（只画撑到 6 步的），长的起点（橙红）、圆的起点（浅蓝）分开，粗横线是这一组的中位数，虚线是 ±0.10（算“变长”“变圆”的界线）。
  - **b** 模型说的整段变化对真实的，一个分叉一个点（变形候选里模型有答案、真实里也撑到 6 步的 957 个）；模型为“变长”挑中的画朝上的三角，为“变圆”挑中的画朝下的三角。点在斜线下方 = 模型说得偏长。
  - **c** 四种挑法的成功率，变长、变圆各一组；竖线是 95 % 范围，柱子上面的数是百分数。
  - **d** 搬运：四种挑法第 1 步朝目标方向走的距离，竖线是 95 % 范围。
- `fig_fork_case.png`（PDF 同名）和 `FORK_CASES.json`：长的、圆的起点各一个（取团的面积最接近这一类中位数的：种子 1487 第 22 步，种子 695 第 23 步）。每个起点两排小格：分叉那一刻的画面，和 14 个候选的画面；每格同样大，都以分叉那一刻团的中心（白色十字）为中心。变形的 10 个候选画 6 步以后的，下面写真实的、模型说的整段变化，模型挑中的加橙色的框；搬运的 4 个候选 6 步以后团已经挪出这一格，画的是第 1 步以后的（格里标着 after 1 step），下面写第 1 步朝对准的方向走了几微米。清单说的是 14 格都画 6 步以后的；搬运的 4 格那样画只剩空的背景，所以改了。
- `fig_fork_direction.png`（PDF 同名）：核对线形声阱的方向。取长的起点里最长的一个（种子 807 第 5 步，ln(长 ÷ 宽) = 1.20），底色是候选 0（线形 0°，一对）在分叉那一步的声压幅值，实线是团的长轴，虚线是这一对喇叭的零线：声压低的那一条带子顺着团的长轴，两条线差 9.3°（方向每 22.5° 才有一个）。

### 例子动画（`figures/20261219_fork_test_cases/`）

清单说这一轮不做动画；用户要看模型测试时的例子，所以照第 44–47 节的版面给分叉检验加了一种放法（`test_cases … forks TEST_DIR`）：一个例子 = 一个起点上模型挑中的那个候选的分叉，放它保持的 6 步。用的是默认模型种子 0 在分叉的样本上的一步答案（`models/20261219_fork_test/field_no_plates_shape_levels_seed0/PREDICTIONS.npz`，在机器上算的），三个种子合抽的五档概率、档次范围和每一步的抽样连推（`FORK_TEST.npz`、`FORK_PATHS.npz`）。挑法（我定的，清单里没有）：

- **变形**：模型为“变长”“变圆”挑中的分叉里，成了的取真实的整段变化朝目标方向最大的（变长 2 段、变圆 1 段），没成的取模型说的整段变化朝目标方向最大的（模型最有把握却没成；变长 1 段、变圆 1 段，先在撑到 6 步的里面取）。
- **搬运**：模型挑中、撑到 6 步的分叉里，第 1 步朝目标方向走的距离最接近中位数的一段（典型的）、最少的一段（最差的）。
- 一个起点只出一段。

| 例子 | 原来的运行（种子），粒子数 | 第几步（从 1 数） | 模型挑的候选 | 真实的 | 模型说的 | 合抽的档次范围 |
|---|---|---|---|---|---|---|
| 变长，成了 | 1527，44 个 | 21–26 | 5（线形 0°，三对） | 整段变化 +1.53 | +0.82 | 明显变长 |
| 变长，成了 | 1319，226 个 | 1–6 | 5（线形 0°，三对） | +1.42 | +0.64 | 明显变长 |
| 变圆，成了 | 807，60 个 | 5–10 | 9（点形，三对） | −1.15 | −0.93 | 明显变圆 |
| 变长，没成 | 975，855 个 | 1–6 | 6（线形 45°，三对） | +0.04 | +0.72 | 明显变长 |
| 变圆，没成 | 1167，571 个 | 12–17 | 2（线形 90°，一对） | +0.07 | −0.22 | 变圆、基本不变 |
| 搬运，典型的 | 623，173 个 | 23–28 | 12（对准点横向 −），目标横向 − | 第 1 步朝目标 +36.8 微米，6 步 +213 微米 | 第 1 步 +36.2 微米 | — |
| 搬运，最差的 | 1223，938 个 | 3–8 | 10（对准点横向 +），目标横向 + | 第 1 步朝目标 −280.7 微米 | 第 1 步 +47.8 微米 | — |

- **变长成了的两段**：线形声阱顺着长轴，团的长 ÷ 宽从约 1.15 拉到 5.29（种子 1527）、4.76（种子 1319），大部分是头两步拉出来的。模型说的幅度只有真实的一半左右（+0.82、+0.64），档是对的（第 4 档没有上限）。
- **变圆成了的一段**（种子 807，就是 `fig_fork_direction` 里那个最长的团）：点形声阱两步就把长 ÷ 宽从 3.3 压到 1.04，之后不再变；第 1 步里面积掉到了七成以下，所以按清单的定义这一段同时算“出了事”。
- **变长没成的一段**（种子 975，模型为变长挑的 96 个里唯一没成的）：零线和长轴夹 45° 的线形声阱，第 1 步先把团转了向、长 ÷ 宽从 1.80 掉到 1.46，后面五步慢慢拉回 1.87，整段只有 +0.04。模型以为一路变长（+0.72），档次范围只有“明显变长”，真实的是“基本不变”，落在范围外面。
- **变圆没成的一段**（种子 1167，8273 平方微米的大团）：模型挑了“横着长轴的线形、一对”，说 −0.22；真实里头两步略变圆，接着被拉长，最后又回落，整段 +0.07。档次范围是“变圆、基本不变”，真实的档在范围里；没成是因为挑的时候用的是连推一次的那个数。同一个起点上手工规则的候选 9 真实 −0.26，模型却说它会 +0.55。
- **搬运典型的一段**（种子 623）：团每一步朝对准点（横向 −）走约 36 微米，6 步一共 213 微米，同时略被压圆（长 ÷ 宽 1.23 → 1.02）；模型答的位置每一步离真实的约 5 微米，“不动”的答法差约 37 微米。
- **搬运最差的一段**（种子 1223）：第 1 步记下的位移是（沿通道 +157，横向 −281）微米，面积从约 5800 掉到约 4100 平方微米，之后五步又照常每步朝目标走约 35 微米。我的判断：这不是声阱把团朝反方向推了 281 微米（别的分叉一步只走 35–38 微米），而是分叉那一刻“最大的团”在这一步里换了对象，“它变成的最大的团”是远处的另一块。384 次模型挑的搬运里，第 1 步朝目标走了不到 20 微米的有 26 次，负的 3 次，这一段是最极端的。

**动画怎么放**同第 44 节：一段一个 `fork_case_run_<原来的种子>_steps_<AA>-<BB>_candidate_<CC>.mp4`，只放分叉的 6 步（一步 1 秒，最后多停 1 秒）；a–e 的画法和 e 行的图注同第 44 节。每段最后一刻另存 PNG 和 PDF。挑中的七段的数在 `TEST_CASES.json` 的 `runs` 里，模型挑中的全部 528 个分叉的数在 `selection` 里。

### 读这些数要知道的几件事

- **量的是“挑一种、保持 6 步”，不是闭环。** 候选中途不换；每一步都重新挑的闭环是清单的下一轮。
- **手工规则在这一轮是明摆着的。** 候选只有 14 种，哪一种拉长、哪一种压圆、往哪边搬，从候选的定义就看得出来。模型和手工规则打平（变长、搬运），说明模型没有挑错；它比手工规则差的地方（变圆）指出了模型的一个具体毛病。这一轮还看不出模型在“没有明摆着的规则”时值多少。
- **模型往后推时读的是仿真器真实用过的旋钮。** 声阱每一步按团真实的位置重新对准；不偏开的 10 种候选里团自己几乎不动，影响很小；搬运的候选只用第 1 步来判，第 1 步的旋钮只由当时的状态定。
- **候选是干净的、固定 2.5 MHz 的声阱。** 训练数据里高音调的段音调每步在 2–2.75 MHz 里换，“同一个音调保持 6 步”训练里没有；模型是一步一步答的。档次范围在这种段上罩住 86.5 %，比标称的 90 % 低一点。
- **起点只来自第 45 节那一批的 96 条测试运行。** 它们参加过第 45–47 节的检验，没有参加训练。变圆只有 48 个起点，范围宽（模型挑的成功率 68.8 % 到 91.7 %）。
- **“出事”的定义里有定的数。** “一步里面积掉到七成以下”是清单定的；这一轮出的事九成以上是这一种，而且大多在声阱刚打开的第 1 步。判据四过不过，取决于这一种算不算。
- **一个团只有在面积最大的 4 个里才有样本。** 很小的团被点形声阱压紧以后可能掉出前 4 个，这一段就按“没撑到”算（全部 1342 个保持段里，团还在却接不下去的有 9 个）。
- **分叉的最后一步后面接的是停住的画面。** 最后一步“变成了哪几个团”比原来的运行认得多一点（24 个核对的起点里 4 个有出入）；所有分叉都一样，不影响候选之间的比较。
- **对准用的是团里粒子的真实位置**，这是生成器的做法；闭环时要换成相机看到的中心。
- **只在仿真里量。** 到了真机上，哪种声阱做得到什么要重新查。
- **分叉的样本以后可以拿来再训练**（它们是“同一个状态、不同动作”的数据）；用过以后就不能再当检验用。这一轮没有用它们训练。

### 各处改了什么

- `worldmodel/datagen/generate.py`：成批跑的看护（`watch`、`launch`、`modified`、`outcome`；`batch` 改用它，去掉了进程池和原来的 `worker`）；存档比配置时不看 `watch` 一节（`identity`）；`in_parts` 多三样：读到 `STOP` 就停、`until`（算到哪一步为止）、`linger`（最后多画几张停住的画面）；`one_run` 里按种子造起始状态、旋钮、动作表的那一段单拿出来（`prepare`、`apparatus`），`prefix`、`fork` 也用；`finish_run` 多 `until`、`fork` 两个参数；新命令 `prefix`、`fork`、`forks`；`collect`、`retake` 认得分叉（`kept_from`），`DATASET.json` 多一项 `runs_stopped_by_the_supervisor`。两个种子各算 6 步，样本和改之前逐位相同（核对 1）。
- `worldmodel/datagen/designed.py`：`clean_hold`，把动作表里的几步原地换成一段指定的干净声阱。
- `configs/generator.json`：多一节 `watch`（`stall_s` = 1800）；别的各节一个字没动。
- `configs/fork_test.json`（新）：分叉检验的全部数和每个数的来历。
- `worldmodel/planner/fork_states.py`（新）：起点和候选的清单。
- `worldmodel/planner/fork_test.py`（新）：`same`（判据一）、`score`（模型打分、四种挑法、判据二到四）。连推、抽样、合抽都调用 `check_holds`、`check_levels` 现成的函数。
- `worldmodel/model/check_holds.py`：保持段“往后接”的那一段单拿出来（`followed`：接到接不上为止的全部段），`holds` 从里面留够长、最后还在的，结果不变；验证段连推一次的结果有没有档次头都存（`val_seed`、`val_model_change_ln` 是新的，`val_first_row`、`val_true_change_ln`、`val_answered` 以前只有带档次头的模型存）。
- `worldmodel/model/compare_holds.py`：多两项 `validation`、`both`（`versus`）。
- `worldmodel/figures/fork_test.py`（新）：`results`、`cases`、`direction` 三张图。
- `worldmodel/figures/test_cases.py`：多一种放法 `forks TEST_DIR`（`fork_holds`、`pick_by_forks`）；`worldmodel/figures/runs.py` 的 `Run` 多一项 `ident`（这条运行在样本文件里记的编号，分叉的运行是分叉的编号）。
- `data/20261219_run_scripts/`（新）：机器上跑的几个脚本和两个核对用的小程序。
- `worldmodel/figures/test_cases.py` 另有一处：b 格比例尺的候选长度加了 10、5 微米。原来最短 20 微米，放大的方框半边不到 40 微米时（很小的团）一个都取不到，程序停下；已有的动画方框都比这大，画出来不变。
- `models/20261219_fork_test/run_fork_cases.sh`（新）：在机器上给例子动画补算默认模型种子 0 在分叉样本上的一步答案。`data/20261219_run_scripts/` 里另有 `fork_score.sh`、`fork_score_gdb.sh`、`fpe_trace.py`：模型打分被“浮点异常”停掉以后重跑和查原因用的。
- `tools/sync_to_github.py`：分叉的那一批每个分叉只带记录、旋钮、样本三个小文件；图和例子动画画到的分叉这三样以外的也带。
- README：第 4 节加了生成器的三条命令、分叉检验的五条命令、`test_cases` 的 `forks`；第 5 节加了 `ERROR.txt`、`STOP`、`logs/`、`prefix/` 和“停下”这种结束方式、分叉的记录；第 46、47 节各加一句指向验证段的结果，原来的数没有改。
- 没有动：仿真器；`configs/generator.json` 原有的各节；模型 B、形状小网络、档次头的参数和设置；已有的样本和第 44–47 节的结果文件（六个 `CHECK_HOLDS_SCOPE.*` 重跑以后原有的内容逐位不变，只多了验证段的数组）；`check_levels.py`、`check.py`、`hold_paths.py`。默认模型和档次范围的阈值没有换。

### 文件在哪里

- `data/20261219_fork_test/`：起点和候选的清单 `FORK_STATES.json`；`runs/`（1368 个分叉，一个分叉一个文件夹 `run_<分叉的编号>`，里面的文件同普通的运行）；`prefix/`（92 条重算到分叉那一步的运行，每条留着 `PREFIX.json` 和 `start.npz`；存档只在机器上放过，分叉算完以后已删）；`logs/`（每条 `prefix`、每个分叉的输出）；汇总的 `DATASET.json`、`DATASET_MAIN_CLUMP.json`、`dataset.npz`、`dataset_main_clump.npz`。机器上和笔记本上各一份。
- `figures/20261219_fork_test/`：判据一 `FORK_SAME.json`；判据二到四和只报告的数 `FORK_TEST.json`，每个起点 × 每个候选的数 `FORK_TEST.npz`，每一步的连推 `FORK_PATHS.npz`；三张图和 `FORK_CASES.json`。
- `figures/20261219_fork_test_cases/`：七段例子动画（mp4，每段最后一刻的 PNG、PDF）和 `TEST_CASES.json`。
- `models/20261219_fork_test/`：`field_no_plates_shape_levels_seed0/`（指向默认模型种子 0 的链接，和它在分叉样本上的一步检验 `CHECK.json`、`PREDICTIONS.npz`），`run_fork_cases.sh`，`logs/`。
- `models/20261218_held_steps/learning_curve/`：带验证段的成对比较 `COMPARE_HOLDS_runs100_to_200_with_validation.json`；六个小网络文件夹里重跑的 `CHECK_HOLDS_SCOPE.json`、`.npz`。
- `data/20261219_run_scripts/`：机器上跑的脚本和核对用的小程序。`data/20261219_run_logs/`：`checks/`（改动 1 的三项核对）、`trial/`（一个起点的试跑）、`batch/`（成批跑、汇总、判据一、三遍被停掉的打分和调试器下面跑完的那一遍、查“浮点异常”的两遍、顺带的改动的日志，和删 `prefix` 存档的清单）。日志里机器的用户名换成了 `<user>`。
- 这一节的代码、配置、起点和候选的清单、汇总的数据集、每个分叉的记录、旋钮和样本（图和例子动画画到的 36 个分叉别的文件也带）、92 个 `PREFIX.json`、脚本和日志、判据和结果的 JSON、三张图的 PNG、七段例子动画（mp4 和最后一刻的 PNG）、`TEST_CASES.json`、带验证段的成对比较，12-19 同步到了 GitHub（`OZAKI39/trial_shape_change`；重跑的六个 `CHECK_HOLDS_SCOPE.json` 和仓库里已有的完全相同）。不带的：`prefix` 的存档（只在机器上放过，已删）；其余分叉的起始状态、粒子位置和跟踪结果（约 0.65 GB，照 `fork_batch.sh` 能重算）；`.npz` 的结果文件（`FORK_TEST.npz`、`FORK_PATHS.npz`、`PREDICTIONS.npz`、`CHECK_HOLDS_SCOPE.npz`，能由模型参数和样本重算）；图的 `.pdf`。

## 49. 改动清单（第二轮）“把模型和控制搬到 130 微米以上的大团”：“出事”改了定义以后上一轮的安全判据通过；大团上线形声阱照样管用、三对的点形声阱把团甩出去；补分叉数据的模型过了进闭环的关；闭环里变圆做成了、搬运全败（2026-12-19、20；仿真和训练在另租的机器上跑，打分和图在笔记本上）

**这一节做了什么。** 后续实验的团都在 130 微米以上，训练样本里 120 微米以上的团不到 1 %。照用户 12-19 给的“改动清单（第二轮）”，不用仿真去铺满大团，做四件事：改“出事”的定义（改动 1）；造一小批单独的大团当靶子，把上一轮的 14 种声阱各试一遍（改动 2）；用上一轮的分叉数据补训练、把声场改成按团的实际范围量，在没见过的大团上做外推检验（改动 3）；外推检验的关过了以后，在大团上做每一步都重新挑声阱的最小闭环（改动 4）。判据都是清单在跑之前定的。整批的大团训练数据、真机标定，清单定的是这一轮不做。仿真器里面的算法、已有的样本、已有的模型文件都没有动。

**结果。**

- **改动 1：压紧、出画面不再算出事，上一轮的安全判据通过。** 新定义只认分裂、丢泡、散开。上一轮模型挑的 144 段里“出了事或者没撑到 6 步”的是 1 段（0.69 %），随便挑是 0.56 %，差 +0.14 个百分点（−0.57 到 +1.14）；清单里那张按起点直径分组的表，28 个数全部核对上。
- **第 0 步：模型连推时的“越推越偏长”是攒出来的。** 从真实状态出发只推一步，第 2–6 步的偏差不超过 0.025；连着推时 80 微米以上的团每步多说 0.04–0.09。所以清单的备选（加“声阱已开几步”的输入）照规则没有做。
- **改动 2：大团上线形声阱照样管用，三对的点形声阱把团甩出去。** 这是探路时就碰到的新现象：130 微米以上的团，在点形三对和搬运用的四种声阱（对准点偏开的点形三对）下，第一步就被甩出 341–1150 微米并且裂开（上一轮 81–127 微米的团是 5 微米和 34–37 微米）；线形的 8 种声阱下 130 微米的团留在原地（160 微米一档的团会顺着零线漂几十到两百多微米），拉长、压圆的方向都和小团一样，幅度小了。因为这个，起点的压实从清单定的“点形三对压 3 步”改成了“线形三对压 2 步”。**200 微米一档没有做**（造起点的内存超过机器）；**160 微米一档只造出 2 个合格的起点**（4 万个泡的松团比声阱的“坑”还大，压实的头一步就被撕开）；130 微米一档 4 个起点齐全。两档都只能用 64 个泡一个粒子算（16 个一组时三对点形的一步 43 分钟算不完），和 16 个一组对照，线形三对的拉长小了约四成。
- **改动 3：补数据的判据差一点没过，按范围量没过，留下补数据的设置；进闭环的关过了。** 上一轮 80 微米以上的 26 个起点（A 组）上，补了分叉数据的模型（V1）整段误差 0.234 → 0.222，差 −0.012（−0.027 到 +0.0001），范围的上端刚过 0；按团的实际范围量声场（V2）在 A 组上再好一点，到了大团靶子（B 组，6 个起点）上反而坏（+0.052），合起来没有差别，照清单留 V1。验证段上 V1 不比默认模型差。B 组上 V1 挑的声阱成功 6/8，手工规则 5/8，过关。
- **改动 4：闭环里“变圆”做成了，“变长”差一点，“搬运”全败。** 7 个起点 × 2 个任务 × 3 种控制器 = 42 条。变到指定的形状：模型 7 条成 4 条，手工规则成 1 条——长的团要变圆时，手工规则用点形三对把团甩裂了，模型挑的是零线垂直于长轴的线形三对，一步就到。搬运 150 微米：三种控制器 7 条全败，第一步都挑了对准点偏开的点形三对，团被甩出几百微米。（不用点形声阱、改用线形声阱来搬的做法见第 50 节。）两条判据按字面都过（模型的成功率比手工规则高 21.4 个百分点；带不带幅度系数结果一样），但幅度系数这一版没有起到作用，也没有量出一个能带去真机的稳定的系数。
- **默认模型换了**（清单定的）：最后用的模型 = V1 的设置加上全部 96 个起点的分叉数据再训的那一个，默认用它的种子 0（`models/20261219_fork_trained/all_forks/field_no_plates_shape_levels_seed0`），档次范围的阈值 0.797（三个种子合抽）。
- **没有做的**：200 微米一档；160 微米一档合格的长的起点。

**叫法。**

- **大团靶子**：单独造出来、先压实的一个大团，画面里（本来应当）只有它；在它上面把 14 种声阱各试 6 步。**档** = 分叉那一刻相机看到的等效直径（130、160、200 微米，各允许 ± 10 %）。
- **探路**：正式造之前每一档先造一个，量造起点的内存和时间、压实后的直径、每步用时。
- **压实**：刚长出来的团是松的，先用声阱压几步再当起点。**甩**：一步里团的中心挪了几百微米（声阱的零点到最近的波峰约 150 微米），多数同时裂开。
- **出事（新定义）**：分裂、丢泡、散开。**出画面**、**压紧**不算出事，单独记。
- **A 组、B 组**：外推检验用的两组模型没见过的大团（上一轮分叉里 80 微米以上的 26 个起点；大团靶子里合格的 6 个起点）。**V0、V1、V2**：现在的默认模型；补了分叉数据的；补数据并按团的实际范围量声场的。
- **闭环**：每一步都从相机看到的真实状态出发重新挑声阱。**幅度系数**：把模型说的变化乘上的一个数，每步用“看到的 ÷ 模型说的”修正。
- 候选号同第 48 节：0–3 线形一对（零线和长轴夹 0°、45°、90°、135°），4 点形两对，5–8 线形三对，9 点形三对，10–13 点形三对、对准点偏 40 微米（搬运用）。

### 改动 1：“出事”的新定义，上一轮的安全判据重算

上一轮（第 48 节）的安全判据把“一步以后的面积不到之前的七成”也算出事。模型挑的声阱里这样的 14 次全是声阱把团压紧了：没有分裂，没有泡丢失。压紧是声阱该做的事，大团被压紧时面积变得更多，照旧的定义正常的操作都会记成出事。现在一步里主要的团出没出事只看三件事（`planner/fork_test.py` 的 `step_flags`；`configs/fork_test.json` 里去掉了 `area_kept_min`，加了 `unseen_max` = 0.10）：

- **分裂**：一步以后变成了不止一个团（样本的 `split`）。
- **丢泡**：团还在画面里，可是它的泡有 10 % 以上不在任何一个认出来的团里（`unseen_fraction` 大于 0.10）；或者整个团找不到了（`lost`），并且不是因为走出了画面。
- **散开**：主要的团变成的几个团里，最大的那个的面积占不到这几个团加起来的一半。

不算出事、单独记的两件事：**出画面**（团贴到了画面的边，即一步以后主要的团变成的最大的那个团的 `at_edge` 为真；或者团找不到了、而它的泡有一半以上在画面外面或从尽头离了场）——这一段到此为止，不算成功，也不算出事；**压紧**（面积变小而泡没有少）——不设界线，整段的面积之比照常报告。

清单没有写死、照下面的理由定的两处：

- “散开”清单写的是“最大的团占不到一半（`largest_fraction` 小于 0.5）”。样本文件里现成的 `largest_fraction`（`model/data.py`）是“这一步开始时画面里最大的团的面积 ÷ 同一条运行第 0 步时的”，分叉的样本里没有第 0 步，算不出来；而且它比的是面积，团被压紧也会让它变小，和这一处改动的本意相反。所以按“占”的字面取：主要的团变成的几个团里最大的那个占不到一半。这样定的散开一定同时是分裂，单列出来只是多一个数，不多算出事。
- “没撑到”里去掉出画面的：`failed` = 出了事，或者没撑到最后一步而又不是因为出了画面。安全判据用 `failed`；只算出事的那一份另列（`safety_events`）。

上一轮的分叉用新定义重算（`fork_test again`：模型的数不重算，取上一轮存的；真实的数、挑法、判据照现在的规则重算；笔记本上 12 秒），结果在 `figures/20261219_large_targets/fork_test_new_events/`，上一轮的结果文件没有动：

| | 模型挑的 144 段 | 随便挑 | 模型挑 − 随便挑（95 % 范围） | |
|---|---|---|---|---|
| 判据四：出了事，或者没撑到 6 步（出画面的不算） | 1 段，0.69 % | 0.56 % | +0.14 个百分点（−0.57 到 +1.14） | **过**（范围不整个在 0 以上） |
| 只算出事 | 0 段 | 0.28 % | −0.28（−0.69 到 0） | |

- 和清单里按“没撑到、分裂、丢失”算的数（0.7 %、0.56 %、+0.14，−0.6 到 +1.2）对上了。**这是上一轮安全判据的正式结果：通过。** 判据二、三的数不变（变长 99.0 % 对 65.7 %，变圆 81.2 % 对 24.8 %，搬运 34.0 微米）。
- 1344 个分叉里，撑到 6 步的 1315 个（上一轮的数法是 1318 个：有 3 个撑满了 6 步、但中途贴到了画面的边），出了画面的 20 个，出了事的 9 个。清单数的出画面是 14 个；这里多出来的是团还认得出、但已经贴到画面的边的。出画面的 20 个全在搬运的四个候选上（2、9、2、7 个）。
- **看不见的泡的分布**（清单要的）：分叉段里团还在、没出画面的 7944 步，主要的团有泡不在任何一个团里的只有 0.11 % 的步，超过 0.10 的只有 1 步（最大 0.32）。0.10 这条界线在这批数据上几乎不起作用，出的事基本上都是分裂。
- **按起点直径分组的表**（清单“依据”一节的那张；写进了 `FORK_TEST.json` 的 `reported.by_start_diameter`）：

| 起点直径（微米） | 起点数（其中长的） | 线形三对：真实变化 | 点形三对：真实变化（长的团） | 搬运：第 1 步走的距离（微米） | 线形三对：模型 − 真实 | 点形三对：模型 − 真实（长的团） | “变圆”挑对：模型 / 手工规则 |
|---|---|---|---|---|---|---|---|
| 小于 40 | 15（5） | +0.61 | −0.16 | 39.5 | −0.04 | −0.08 | 2 / 2（共 5） |
| 40–60 | 27（14） | +0.53 | −0.30 | 38.5 | +0.09 | +0.15 | 14 / 14（共 14） |
| 60–80 | 28（12） | +0.48 | −0.22 | 34.6 | +0.06 | +0.13 | 11 / 12（共 12） |
| 80 以上（80.8–126.8） | 26（17） | +0.58 | −0.25 | 32.9 | +0.25 | +0.32 | 12 / 16（共 17） |

  真实变化取中位数（线形 = 候选 5，点形 = 候选 9），搬运是四个搬运候选第 1 步朝各自对准方向走的距离的中位数，“模型 − 真实”取平均（线形是候选 5–8 一起算）。28 个数和清单里的全部相同。直径 = 2√(面积 ÷ π)，面积取这个起点各个分叉第一条样本里主要的团的（取中位数）；如果改用起点清单里记的面积，有一个起点会换组（清单里它是 28.7 微米；分叉的样本里相机把它和旁边的团认成了一个 48.7 微米的团）。

### 改动 3 的第 0 步：默认模型从真实状态出发只推一步

模型在分叉上连着往后推时越推越偏向“变长”。先量清楚这是一步一步的误差攒出来的，还是模型在“声阱已经开了几步”的状态上本身就答不准（`fork_test one_step`，不训练，笔记本上 12 秒；`ONE_STEP.json`）。每个分叉段的每一步：模型读这一步真实的起点和旋钮，答这一步 ln(长 ÷ 宽) 变多少（三个种子平均），减去真实的；旁边列同一批分叉连着往后推时这一步的增量的偏差。

| 模型 − 真实，这一步的变化 | 第 1 步 | 第 2 步 | 第 3 步 | 第 4 步 | 第 5 步 | 第 6 步 |
|---|---|---|---|---|---|---|
| 线形三对，80 微米以上（104 个分叉）：真实的一步变化 | +0.170 | +0.105 | +0.069 | +0.062 | +0.048 | +0.040 |
| 　从真实状态推一步 | −0.059 | −0.020 | 0.000 | −0.004 | +0.008 | +0.010 |
| 　连着往后推时这一步的增量 | −0.059 | +0.067 | +0.085 | +0.062 | +0.053 | +0.042 |
| 线形三对，80 微米以下（280 个）：从真实状态推一步 | −0.068 | −0.019 | +0.010 | +0.013 | +0.021 | +0.017 |
| 　连着往后推时这一步的增量 | −0.068 | +0.013 | +0.034 | +0.026 | +0.028 | +0.017 |
| 点形三对、长的团，80 微米以上（17 个）：真实的一步变化 | −0.075 | −0.107 | −0.045 | −0.031 | −0.031 | −0.017 |
| 　从真实状态推一步 | −0.014 | +0.025 | 0.000 | −0.002 | +0.008 | 0.000 |
| 　连着往后推时这一步的增量 | −0.014 | +0.076 | +0.055 | +0.064 | +0.075 | +0.061 |
| 点形三对、长的团，80 微米以下（30 个）：从真实状态推一步 | +0.075 | −0.012 | +0.006 | −0.007 | +0.004 | −0.008 |
| 　连着往后推时这一步的增量 | +0.075 | +0.005 | +0.014 | +0.002 | +0.015 | +0.010 |

- **漂是连推时攒出来的。** 从真实状态出发，第 2–6 步的偏差在四行里都不超过 0.025；连着往后推时，80 微米以上的团每一步多说 0.04–0.09，六步攒成上表的 +0.25、+0.32。模型在“已经压了几步”的真实状态上并不是答不准，是它自己答出来的状态和真实的不一样，下一步就从错的地方出发。
- 所以清单的备选（给小网络加“声阱已开几步”这个输入）照规则不做。
- 闭环每一步都从真实状态出发，只怕模型在真实状态上答不准；这一条量出来不成问题。剩下的是第 1 步：线形三对的头一步模型少说约 0.06（真实 +0.14 到 +0.17），这正是幅度系数要修的那一种误差。

### 改动 2：一小批大团靶子

实验要用的大小（130 微米以上）在现有数据里几乎没有，上一轮最大的起点是 127 微米。不造整批训练数据，只造少数几个单独的大团，把上一轮那 14 种声阱在它们上面各试一遍（6 步、2.5 MHz、强弱 1、不加扰动、每步按团此刻的位置重新对准），看声阱的效果到大团上还像不像小团那样，查有没有新现象，并给改动 3 当外推检验的靶子。它们不进训练。

**怎么造一个起点**（`generate target`；数在 `configs/large_targets.json`）：`starts.clump` 长一个团，中心在对准点正上方、贴着通道顶，画面中心也在那里；照造样本的规则分组（一组泡一个粒子）、抽通道壁修正的强弱；动作表照编号抽好以后头几步原地换成“静置 → 压实”，只算到分叉那一步并留下存档，`fork`、`forks` 直接拿它当起点（不用 `prefix` 重算）。同一个文件夹既是一条算完的运行，又留着存档；另写 `PREFIX.json`（造起点的时间和内存、每一步的用时、分叉那一刻相机看到的这个团）。起点的运行在分叉以后留 12 步的位置（`steps_after_fork`），分叉用 6 步，闭环最多用 12 步。

清单没有写到、或者探路以后和清单不同的三处：

- **团是扁的，不是圆球。** 清单没有写团的形状。通道只有 150 微米高；12-13 的大小测试里 16000 个泡的圆球，直径和厚度都是 122–125 微米，照此 160 微米以上的圆球比通道还厚，放不进去。所以用 `aspect` = 0.5 的扁团（宽是厚的两倍、平躺着贴在通道顶下面，同 `planner/size.py` 的扁团）：9000、15000、27000 个泡刚长出来时宽 125、150、181 微米，厚 63、77、94 微米。
- **压实不用点形三对，改用线形三对。** 清单定的是“静置 1 步，再用点形三对压 3 步”。头一回探路照它做（编号 130007，1 万个泡，625 个粒子）：点形三对的第 1 步团留在原地（挪了 0.8 微米），第 2 步里被一下甩出约 530 微米，停在通道侧壁边上（横向 +454 微米，侧壁在 ±517 微米）。在这个被甩过的团（压实后 130 微米）上把 14 种声阱各走 6 步（临时文件夹里的试跑，数记在 `data/20261219_run_logs/round2/`）：一对、三对的线形 8 种，团 6 步里一共只挪 1–15 微米；三对的线形把面积压小 23 %；两对的点形每步挪 4–14 微米；三对的点形前 5 步每步挪 12–67 微米，第 6 步 566 微米；搬运用的四种（三对点形、对准点偏 40 微米）每步挪几十到 630 微米，有一个连着 5 步每步 320 微米、走出了有壁的那一段。同时照清单造的 2 万个泡的那个（160007）第 2 步算了 17 分钟没算完，停掉了。12-13 的大小测试里也记过“换到点形声阱时，7000、10000 个泡的团全部被甩出 286–705 微米”，那时声阱不跟着团走；现在每步重新对准，结果一样。所以压实改成 `line_across`：线形三对，每一步开始前看那一刻团的长轴，声压为零的那条线垂直于长轴，把长的方向压回去。
- **压 2 步，不是 3 步。** 线形三对每压一步，长轴就换到垂直的方向上去。第二回探路（编号 130015，12600 个泡，压 3 步）团一直留在画面正中，ln(长 ÷ 宽) 是 0.34 → 0.17 → 0.25，面积 16525 → 11082 → 10285 → 9906 微米²：压实主要在头一步，奇数步以后团偏长。所以压 2 步（两个垂直的方向各一次）得到圆的起点；长的起点照清单在这之后再用线形三对顺着长轴压 3 步。

**每一档要多少泡、怎么算。** 压实以后的直径随泡数涨得很慢（团在平面里被压小的同时变厚）：12600 个泡 114 微米，18500 个泡 124–135 微米，23600 个泡 133 微米，大约是泡数的 0.25–0.29 次方，比面积律估的要多得多。

| 档 | 泡数；粒子数 | 造一个起点 | 怎么算 |
|---|---|---|---|
| 130 微米 | 18500；16 个一组 1156 个粒子，64 个一组 289 个 | 6 分钟，11 GB | 先照默认的 16 个一组算：线形和两对点形的 9 种候选（36 个分叉）每步 1.5–4 分钟，算完了；三对点形的 5 种候选（20 个分叉）第一步算了 43 分钟还没算完，手动停掉（看护的 `STOP`，记在 `manual_actions.log`）。照清单的规则（每步超过 150 秒）这一档改用 64 个泡一个粒子：同样的编号、同样的泡另造四个起点，56 个分叉 47 分钟算完（同时跑 8 个）。16 个一组算完的 36 个分叉留作两种分组的对照 |
| 160 微米 | 40000；64 个一组 625 个粒子 | 63–73 分钟，51 GB | 探路时 23600 个泡、16 个一组（1475 个粒子）压实的每步 190–323 秒，直接用 64 个一组 |
| 200 微米 | 约 8.7 万（按上面的涨法外推） | “泡对泡”的方程组约 122 GB，再加求解时的一份，超过机器的 125 GB | **没有做**（清单的规则：造起点超内存的档不做）。造起点的内存只看泡数，换成 64 个一组也不省 |

**两种分组差多少**（130 微米一档，同样的编号、同样的泡，16 个一组和 64 个一组各造起点、各走候选 0–8，36 对）：整段变化 64 个一组 − 16 个一组平均 −0.06，差的绝对值平均 0.08，两边的相关 0.92。三对的线形 16 个一组平均 +0.22、64 个一组 +0.13，粗分组的拉长小了约四成（清单引的 12-13 的数是“偏小约一成”，这里明显更大）；一对的线形 −0.07 对 −0.12。两边的起点本身也不一样：压实以后圆的起点 ln(长 ÷ 宽) 16 个一组是 0.20、0.24，64 个一组是 0.37、0.37；直径只差 1–3 %。所以下面两档的数是 64 个一组的数，幅度要带着这个偏差读，方向和“哪种声阱甩团”不受影响。

**造出来的起点**（都是 64 个泡一个粒子；直径、ln(长 ÷ 宽) 是分叉那一刻相机看到的；位置从画面中心量，沿竖通道、横跨通道）：

| 编号 | 档 | 怎么造的 | 直径（微米） | ln(长 ÷ 宽) | 位置（微米） | 通道壁修正的强弱 | 说明 |
|---|---|---|---|---|---|---|---|
| 130023 | 130 | 圆的 | 133.1 | 0.37 | (4, −10) | 0.62 | |
| 130031 | 130 | 圆的 | 126.5 | 0.37 | (−4, −4) | 1.30 | |
| 130039 | 130 | 长的 | 139.3 | 0.54 | (−20, −3) | 0.65 | |
| 130047 | 130 | 长的 | 127.4 | 0.55 | (−1, 37) | 0.35 | |
| 160023 | 160 | 圆的 | 175.4 | 0.25 | (54, −223) | 0.19 | 旁边有一个小碎块（1642 微米²） |
| 160031 | 160 | 圆的 | 148.7 | 0.30 | (−662, 387) | 0.73 | 旁边有两个碎块（115、72 微米），离侧壁约 55 微米 |
| 160047 | 160 | 长的 | 180.2 | 0.50 | (19, −104) | 0.58 | 比这一档允许的上限 176 微米大 2 %：不进外推检验的 B 组，分叉照算，闭环里当一个额外的起点 |
| 160039 | 160 | 长的 | 115.7 | 0.02 | (891, 56) | 0.82 | 不合格（出了大小范围，也不够长），没有进分叉 |

- **130 微米一档四个起点都在画面正中。** “圆的”起点压了两步以后 ln(长 ÷ 宽) 还有 0.37（16 个一组的那四个是 0.20、0.24），没有压到 0.2 以下；清单只对长的起点定了“不到 0.2 换编号”，圆的没有定界线，这里照造出来的用。分叉检验里“变圆”这个目标只在照长的造的起点上算。
- **160 微米一档的起点不是“放在正中的单个团”。** 4 万个泡的团刚长出来时在相机里有 211 微米宽（197 × 199 × 96 微米），比 2.5 MHz 声阱一个“坑”的半宽（零点到最近的波峰约 150 微米）还大；压实的头一步（线形三对）它就被撕开，一张画面的间隔（20 毫秒）里中心挪了几百微米。起点是剩下最大的那一块：两个合格（175、149 微米），一个略超上限（180 微米），一个不合格（116 微米）。照清单的规则不合格的要换编号重造；造一个这样的起点要一个多小时，结果还是看它被撕成什么样，所以这一档没有再补造：**合格的只有 2 个圆的起点，没有合格的长的起点**。这一档的数只能当作“声阱在 150–180 微米的团上大致做什么”的头一眼。

**14 种声阱在大团上各做了什么**（真实的结果，98 个分叉：7 个起点 × 14；`figures/20261219_large_targets/targets_all_starts_default/FORK_TEST.json` 的真实部分，图 `fig_large_targets`）。变化 = 6 步里 ln(长 ÷ 宽) 的变化的中位数（括号里是最小到最大），只算撑到 6 步的；挪动 = 第 1 步里团挪了多远的范围。上一轮 = 第 48 节起点直径 80 微米以上的 26 个起点（16 个泡一个粒子）。

| 声阱 | 上一轮 81–127 微米：变化；挪动（中位数） | 130 微米（4 个起点）：变化；挪动；撑到 6 步；出事 | 160 微米（3 个起点）：变化；挪动；撑到 6 步；出事 |
|---|---|---|---|
| 线形一对，零线顺着长轴 | +0.24；2 微米 | +0.10（+0.04 到 +0.13）；0–1 微米；4/4；0 | +0.04（+0.03 到 +0.18）；1–9 微米；3/3；0 |
| 线形一对，零线垂直于长轴 | +0.04；2 | −0.36（−0.51 到 −0.19）；1；4/4；0 | −0.18（−0.30 到 −0.09）；7–22；3/3；2 |
| 线形一对，45°、135° | +0.14、+0.12；2 | −0.08、−0.14；0–1；4/4；0 | −0.08、−0.01；2–13；3/3；2、1 |
| 点形两对 | −0.09；3 | −0.21（−0.37 到 +0.08）；0–16；4/4；3 | 没有撑到的；21–1079；0/3；3 |
| 线形三对，零线顺着长轴 | +0.58；4 | +0.15（+0.01 到 +0.28）；1–8；4/4；0 | +0.34（+0.13 到 +0.59）；3–165；3/3；2 |
| 线形三对，45°、90°、135° | +0.48、+0.41、+0.47；3–5 | +0.14、+0.08、+0.12；1–10；4/4；0 | +0.27、+0.18、+0.29；3–173；3/3；0、2、0 |
| 点形三对 | −0.16；5 | 只有 1 个撑到（−0.24）；27–510；1/4；4 | 没有撑到的；712–800；0/3；3 |
| 搬运的四种（点形三对，对准点偏 40 微米） | −0.05 到 −0.12；34–37 | 撑到的 6 个在 −0.05 到 −0.45；365–1103；各 1–2/4；各 4 | 没有撑到的；341–1150；0/3；各 2–3 |

98 个分叉里撑到 6 步的 67 个，出事的 47 个（都是分裂、丢泡；大多同时算散开），出画面的 0 个。

- **线形声阱到大团上还管用，方向没变，幅度小了。** 三对的线形在 130 微米上 6 步只拉长 +0.08 到 +0.15（上一轮那一组是 +0.4 到 +0.6）；已经长的起点（0.54）几乎拉不动（+0.01、+0.09）。一对的线形、零线垂直于长轴，是大团上最好用的“压圆”：130 微米上 −0.19 到 −0.51，团不动、不出事。面积：三对的线形不再把团压小（已经压实，面积之比 1.0；上一轮是 0.83–0.85），一对的线形让团胀开 1.3–1.4 倍。
- **新现象：三对的点形声阱在 130 微米以上的团上把团甩出去。** 点形三对和搬运的四种，第 1 步团就挪了 341–1150 微米（上一轮那一组是 5 微米和 34–37 微米），35 个分叉全部出事（分裂、丢泡），撑到 6 步的只有 7 个。两对的点形在 130 微米上还留得住团（挪 0–16 微米，但 4 个里 3 个分裂），到 160 微米上也甩（3 个全没撑到）。所以在仿真器里，现在这 14 种声阱里**没有一种能把 130 微米以上的团平稳地搬走**，手工规则里“变圆用点形三对”在大团上也不成立。
- **12-13 见过的“沿零线漂”在 160 微米上又出现了。** 每步重新对准以后，130 微米的团在线形声阱下 6 步一共只挪 2–11 微米（中位数；最多 50 微米）；160 微米一档三对的线形 6 步挪了 98 微米（中位数；最多 287 微米），基本上是顺着零线走的（比如顺着零线 +240、横过零线 +2 微米），一对的线形也挪了 49 微米（最多 251）。
- 这几条都是 64 个泡一个粒子的仿真器里的结果，而且甩团发生在很猛的一步里（16 个一组时这一步 43 分钟算不完）。真实的大团会不会这样被甩，这一轮回答不了。

### 改动 3：模型——补分叉数据，按团的实际范围量声场，在大团上做外推检验

三个模型成对比较。小网络和档次头的结构、训练办法都不变（三个种子，档次范围的阈值照第 47 节的做法在验证段上重定），只换训练数据和小网络读的声场；管位置的大模型（模型 B）没有动。

| 模型 | 训练数据 | 小网络读的声场 | 训练样本（训练 / 验证） | 档次范围的阈值 |
|---|---|---|---|---|
| V0，现在的默认 | 766 条训练运行 | 在中心量 | 79130 / 6761 | 0.774 |
| V1，补数据（`more_data`） | 766 条训练运行，加上分叉数据里起点直径小于 80 微米的 70 个起点（每个起点 14 种干净的声阱各 6 步） | 在中心量 | 101964 / 6761 | 0.810 |
| V2，补数据并按范围量（`more_data_extent_field`） | 同 V1 | 按团的实际范围量 | 同 V1 | 0.787 |

- **分叉数据进训练的开关**（`model/data.py`）：分叉的编号除以 8 余 7，按原来的分法都归测试。小网络的配置里写 `data.fork_training` = {`seeds`：哪些起点（原来那条运行的种子），`candidates`：哪些候选}，点到的分叉的样本改归训练，别的分法不动；“原样”的分叉（候选 14）不进。训练用的样本文件是把 766 条训练运行所在的那一份和上一轮的 1368 个分叉汇总到一起的（`data/20261219_train_runs_with_forks`；核对过：里面不是分叉的那些行和原来的样本文件逐个数相同）。为了能汇总在一个文件里，`collect`、`retake` 现在给平常的运行也写 `fork_state`、`fork_candidate` 两列（都是 −1）。
- **按团的实际范围量**（`model/field.py` 的 `raw` 多了 `h_m` 可以每个位置各一个、`spread`；`extent_step`；`shape_net.py` 的 `main_raw`）：每个团用自己的步长 h = 0.8 × 等效半径（不小于原来的 3 微米），曲率还是四周 4 个点的斜率之差 ÷ 2h，|p|² 和斜率取 5 个点的平均；8 个数的折算办法、小网络的 15 个输入都不变。只换小网络读的那一份，训练时和组合模型里都现算；大模型照旧用在中心量的。核对：不开这个设置时，新代码在分叉样本上算出的 6 个原始量和存着的逐位相同；团很小（步长落在 3 微米上）时曲率和原来的相同，|p|² 和斜率相对差的中位数是千分之一。80 微米以上的团，按范围量出来的平均曲率是在中心量的 0.95 倍（中位数）。

**外推检验**（`fork_test groups`；`figures/20261219_large_targets/EXTRAPOLATION.json`）。三个模型都没见过的两组大团：A 组 = 上一轮分叉里起点直径 80 微米以上的 26 个起点（81–127 微米，17 个长的）；B 组 = 大团靶子里合格的 6 个起点（130 微米一档 4 个、160 微米一档 2 个；2 个长的）。做法同上一轮的分叉检验（连推 6 步，三个种子平均）。范围 = 按起点整个有放回地重抽 2000 次的中间 95 %。

| | V0 | V1 | V2 |
|---|---|---|---|
| A 组：整段变化的误差 \|模型 − 真实\| | 0.234（0.165–0.312） | 0.222（0.158–0.294） | 0.213（0.155–0.279） |
| B 组：整段变化的误差 | 0.105（0.071–0.144） | 0.103（0.069–0.142） | 0.155（0.108–0.209） |
| A 组：偏差（模型 − 真实），线形三对 / 点形三对（长的团） | +0.250 / +0.322 | +0.264 / +0.193 | +0.213 / +0.172 |
| B 组：偏差，线形三对 / 点形三对（长的团） | −0.077 / −0.122 | −0.053 / −0.082 | −0.237 / −0.116 |
| A 组：线形三对每一步以后的偏差（第 1–6 步） | −0.06、+0.01、+0.09、+0.16、+0.21、+0.25 | −0.01、+0.07、+0.13、+0.18、+0.23、+0.26 | −0.03、+0.04、+0.10、+0.14、+0.18、+0.21 |
| A 组：模型挑的成功率，变长 / 变圆（手工规则 100 % / 94.1 %，随便挑 62.7 % / 27.1 %） | 96.2 % / 70.6 % | 96.2 % / 64.7 % | 96.2 % / 70.6 % |
| B 组：模型挑的成功，变长 / 变圆（手工规则 4/6、1/2） | 4/6、1/2 | 4/6、2/2 | 3/6、1/2 |
| A 组 / B 组：真实结果相差 0.10 以上的两个候选，模型排对的比例 | 89.8 % / 90.7 % | 90.5 % / 93.4 % | 91.1 % / 79.5 % |

判据（清单在跑之前定的）：

| 判据 | 怎么算 | 结果 | |
|---|---|---|---|
| 补数据有用 | A 组上 V1 − V0 的整段误差，范围整个在 0 以下 | −0.012（−0.027 到 +0.0001） | **没过**，范围的上端刚过 0 |
| 按范围量有用 | A、B 合起来（32 个起点）V2 − V1，范围整个在 0 以下 | +0.002（−0.010 到 +0.016）；只看 A 组 −0.009（−0.019 到 +0.001），只看 B 组 +0.052（+0.013 到 +0.088） | **没过**；照清单留下 V1 的设置 |
| 不变坏 | 验证运行的 130 个保持段上，留下的模型（V1）− V0 的整段误差，范围不整个在 0 以上 | −0.005（−0.014 到 +0.004）；168 个测试段上 −0.004（−0.012 到 +0.003），只作参考 | 过 |
| 进改动 4 的关 | B 组上留下的模型挑的声阱（变长、变圆合起来）成功率 − 手工规则，范围不整个在 0 以下 | 75.0 % − 62.5 % = +12.5 个百分点（0 到 +33） | 过 |

- **补数据只改掉了一半。** 点形三对压圆的本事说小了这一条，补了数据以后在 A 组上从 +0.32 降到 +0.19；线形三对连推时越推越偏长这一条没有动（+0.25 → +0.26）。这和第 0 步量到的一致：漂是连推时攒出来的，不是训练样本里缺这种声阱。挑声阱的成功率也没有变好（A 组变圆 12/17 → 11/17）。
- **按范围量在 A 组上有一点好处，到了更大的团上反而坏。** A 组的线形偏差从 +0.26 降到 +0.21；B 组上它把线形三对的拉长少说了 0.24（V1 只少说 0.05），误差比 V1 大 0.05。我的判断：按范围量以后大团读到的声场更“平”，小网络在训练里（最大到 80 微米）没见过这么平的输入配这么大的团，就把变化答小了；清单里“团越大只看中心越过头”的估计，在这批大团靶子上没有得到支持。
- **B 组上模型的误差比 A 组小一半。** 原因不是模型在大团上更准，是这几个压实的大团上各种声阱真实的变化本身就小（线形三对 6 步 +0.01 到 +0.59，多数在 +0.3 以下），而且三对点形的候选几乎都没撑到 6 步，不在误差里。方向也和 A 组相反：模型在大团靶子上是说小了，不是说大了。
- B 组只有 6 个起点、2 个长的，“点形三对”那一格只有 1 个撑到 6 步的分叉，成功率的差别是一两个起点的事，只能看个大概。

**最后用的模型**（`models/20261219_fork_trained/all_forks/`）：V1 的设置，加上全部 96 个起点的分叉数据再训（训练样本 110476 条），三个种子，阈值重定为 0.797（测试段上的覆盖 90.5 %）。大团靶子不进训练。它在 B 组上：整段误差 0.096（0.063–0.134；比 V0 小 0.008，−0.018 到 0），线形三对偏差 −0.036，排对 96.0 %，挑的声阱变长 4/6、变圆 2/2（手工规则 4/6、1/2）。验证段上的整段误差比 V0 小 0.004（−0.012 到 +0.005），五档答对率 +2.3 个百分点（−1.5 到 +6.3）。闭环用的就是它；默认模型换成它的种子 0（见“各处改了什么”）。

### 改动 4：大团上的最小闭环

外推检验的关过了，照清单做闭环（`planner/closed_loop.py`，数在 `configs/closed_loop.json`）。控制器每一步做四件事：读相机（主要的团此刻的位置、长宽比、面积）；列候选（14 种声阱，按团此刻的位置和长轴现出旋钮，另加“全关”）；打分（最后用的模型三个种子平均，对每个候选只推一步，代价 = (位置差 ÷ 40 微米)² + (ln(长 ÷ 宽) 之差 ÷ 0.10)²，“全关”按不变算，有种子认为团会没了的候选不参加）；执行代价最小的那一种，走一步。主要的团进了目标范围就停。**幅度系数**三个（线形声阱的形状变化、点形声阱的形状变化、位移），每条任务从 1 开始，每走完一步、模型说的变化够大（形状 0.03 以上，位移 5 微米以上）时更新为 0.5 × 原来的 + 0.5 ×（看到的 ÷ 模型说的），限制在 0.3–3。

怎么接到仿真器上：一条任务是从起点的存档分出来的一条运行。仿真器的环境走一步（把选择写进存档里的动作表，`designed.clean_hold` 一步一段，从存档接着算一步，照分叉结尾的做法跟踪、取样本），再按团此刻的位置出下一步 14 个候选的旋钮；带 PyTorch 的环境读样本、看上一步的结果、挑下一步。两个环境之间只用文件交接（`SAMPLES.npz`、`OFFER.*`、`steps/choice_XX.json`），没有新写仿真的代码。

**任务和起点。** 7 个起点：130 微米一档 4 个，160 微米一档合格的 2 个，另加略超上限的 160047（清单定的是两档各 4 个；160 微米一档没有造出那么多合格的起点）。每个起点两个任务 × 三种控制器 = 42 条。

- 任务“变到指定的形状”：圆的起点目标是 ln(长 ÷ 宽) 比起点大 0.40，长的起点是小 0.30；10 步以内进到目标 ± 0.10 算成功。
- 任务“搬运并保持形状”：沿竖通道搬 150 微米，12 步以内位置进到 ± 20 微米、长宽比和起点相差不超过 0.15 算成功。
- 任何一步出事（新定义）、团出了画面、或者那一步仿真器没能算完，这条任务就结束，算不成功。
- 三种控制器：手工规则（离目标 0.25 以上用三对的那一种：变长候选 5、变圆候选 9；不到用弱的：候选 0、候选 4；搬运用对准点偏向目标的那一个搬运候选，到位以后再修形状）；模型，不带幅度系数；模型，带幅度系数。

**结果**（`data/20261219_closed_loop/CLOSED_LOOP.json`，图 `fig_closed_loop`）：

| | 手工规则 | 模型，不带幅度系数 | 模型，带幅度系数 |
|---|---|---|---|
| 变到指定的形状：成功（7 条里） | 1 | 4 | 4 |
| 　没成的：步数用完 / 出事 | 3 / 3 | 2 / 1 | 2 / 1 |
| 　结束时离目标的 ln(长 ÷ 宽)，中位数 | 0.16 | 0.09 | 0.09 |
| 搬运并保持形状：成功（7 条里） | 0 | 0 | 0 |
| 　没成的：出事 / 仿真器那一步没算完 | 6 / 1 | 6 / 1 | 6 / 1 |
| 　结束时离目标位置，中位数（微米） | 590 | 590 | 590 |

判据（范围 = 按起点成对有放回地重抽 2000 次的中间 95 %）：

| 判据 | 怎么算 | 结果 | |
|---|---|---|---|
| 能做到 | 成功率，带幅度系数的模型 − 手工规则（两个任务合起来 14 条），范围不整个在 0 以下 | 28.6 % − 7.1 % = +21.4 个百分点（+7.1 到 +42.9） | 过 |
| 幅度系数有用 | 结束时离目标的代价，带系数 − 不带系数，范围不整个在 0 以上 | 0（0 到 0）：两种控制器每一条任务每一步挑的都一样 | 过，但没有分出高下 |

- **变圆：模型找到了不甩团的办法，手工规则没有。** 三个长的起点上，手工规则照规矩用点形三对（候选 9），第一步团就裂开，3 条全败。模型挑的都是候选 7（线形三对，零线垂直于长轴），一步把 ln(长 ÷ 宽) 压下去 0.25–0.39（模型说 0.14–0.22），3 条都是一步就到。
- **变长：方向都对，到了后面拉不动。** 圆的起点上三种控制器挑的都是候选 5（线形三对顺着长轴）。160031 一步就拉长了 0.37，到了；130 微米的两个起点头一步 +0.11，之后每步只有 +0.00 到 +0.03，10 步一共 +0.23 到 +0.28，离目标 +0.40 还差 0.12–0.17（模型每步说的是 +0.03 到 +0.06）；160023 在线形三对下每步漂几十到一百多微米，模型的那两条第 3 步裂开了。
- **搬运：三种控制器全败，败在同一处。** 能搬的候选只有对准点偏开的点形三对，三种控制器第一步挑的都是它（模型说这一步朝目标走 28–49 微米）；实际团被甩出 400–730 微米、裂开，1 条里仿真器那一步都没算完。这是改动 2 里那个新现象的直接后果：现在的 14 种声阱里没有能平稳搬动大团的。
- **幅度系数这一版没有起到作用。** 一步就结束的任务里它来不及用；走满 10 步的变长任务里，线形的系数先升到 1.5（头一步模型少说了一半），随后因为后面几步模型多说又降到 0.3–0.7，但候选的排序没有变，所以带不带系数走的是同一条路。结束时的系数：变到指定形状的 7 条里线形的是 0.30–3.0；搬运的 7 条里位移的系数不是顶到 3 就是落到 0.3（模型说走几十微米，实际甩出几百微米，方向有时相反）。**系数离 1 多远没有给出一个可以带去真机的稳定的数**：线形的形状变化上头一步和后面几步的误差方向相反，位移上误差根本不是“差一个倍数”。
- 7 个起点、每个任务每档只有 2–4 个起点，判据只能看出大的差别；“能做到”这一条过，全靠变圆的那三条。

### 顺带的小改动

- **看护的时限从 1800 秒改到 3600 秒**（`configs/generator.json` 的 `watch.stall_s`）。这一轮没有哪一步被看护自己判成卡死；三对点形声阱的那 20 个分叉是我手动停的（见下）。
- **分叉数据进训练的开关**、**按起点直径分组的表写进 `FORK_TEST.json`**：见改动 3、改动 1。
- **`fork_test` 多了几条命令**：`again`（模型的数取上一次存的，真实的数和判据照现在的规则重算）、`one_step`、`groups`；`score` 可以在后面指定模型的文件夹（档次范围的阈值跟着模型走）、加 `--larger` 只算大的起点。
- **机器上打分被“浮点异常”停掉的问题照清单没有查。** 分叉的打分都在笔记本上算。这一轮在机器上用带 PyTorch 的环境跑了 12 个小网络和档次头的训练、12 次整段检验、42 + 12 条闭环任务里控制器的每一步，没有再碰到。
- **例子动画的程序**（`figures/test_cases.py`）：16 片全关的一步声压底色画成 0（原来没有这种步）；`forks` 后面可以指定“起点:候选”只画这几个分叉。

### 机器上跑的记录（12-19 23:04 到 12-20 02:55 UTC；脚本在 `data/20261219_run_scripts/round2/`，日志在 `data/20261219_run_logs/round2/`）

- **探路和造起点**（`probe.sh`、`starts_queue.sh`）：照清单的做法 23:04 起（130007 三分钟造完；160007 停掉）；改成线形三对以后 23:22 起第二回探路；130 微米一档 16 个一组的四个起点 23:30–23:46，64 个一组的四个 23:46–00:02；160 微米一档的四个 23:46–01:57（内存只够同时造两个，又和别的计算抢核，一个 63–73 分钟）。
- **分叉**（`targets_batch.sh`）：130 微米 16 个一组 23:47 起，36 个算完；130 微米 64 个一组 00:03–00:50；160 微米 01:13–01:52（两个起点）和 02:02–02:24（160047）。汇总成 B 组用的一份（`both_tiers.sh`）。
- **训练**（`train_data.sh`、`train_versions.sh`）：样本汇总 27 秒；V1 23:11–23:38，V2 23:22–00:39（和分叉抢核），最后用的模型和另一个候选 00:44–02:15。一个小网络训 1–11 分钟（头一个要先算声场缓存），整段检验一次 3–20 分钟。
- **闭环**（`closed_loop.sh`）：42 条同时跑 24 条，02:24–02:39。
- **手动做过的事**（都记在 `manual_actions.log`）：
  - 00:31 停掉 130 微米 16 个一组起点上三对点形声阱的 20 个分叉（第一步 43 分钟没算完）：在它们的文件夹里写了看护用的 `STOP`、结束了在跑的进程，它们按“停下”收尾，`RUN.json` 里的原因写的是看护那句“超时”的话，实际是手动停的。
  - 00:53 把 16 个一组的那批分叉的优先级调低（nice 19），让造 160 微米起点的进程先用核。
  - 01:53 给不合格的起点 160039 启动的分叉当即停掉、清掉了它那 14 个没算完的文件夹。
- **我自己的两处差错**：
  - 02:17–02:21 启动闭环的命令被重试了三次，三份脚本同时在同一个文件夹里跑。发现后全部停掉，删掉那几分钟的输出，02:24 重新只启动一次。下面的结果都是这一次的。
  - 闭环的程序头一遍有两处没考虑到：仿真器某一步没算完就结束时程序报错（3 条任务）；画面里有碎块时，控制器开头读的“主要的团”不一定是画面里最大的那个（160023、160031 两个起点）。改好以后前 3 条补跑，后 12 条整条重跑，结果和头一遍每一条都相同（头一遍留在机器的临时文件夹里）。

### 图（`figures/20261219_large_targets/`，`worldmodel/figures/large_targets.py`）

| 图 | 画的什么 |
|---|---|
| `fig_large_targets` | 四格，横轴都是 14 种声阱。大团靶子的一个分叉一个点（蓝 = 130 微米，橙 = 160 微米；圆点 = 圆的起点，三角 = 长的），灰色的横线和竖线 = 上一轮 81–127 微米那一组的中位数和上下四分位。a 6 步以后 ln(长 ÷ 宽) 的变化；b 第 1 步里团挪了多远（对数刻度：线形在 10 微米上下，三对点形在几百到一千微米）；c 面积之比；d 每种候选的分叉怎么结束的 |
| `fig_large_models` | a 线形三对每一步的偏差：从真实状态推一步（实线）对连着推时这一步的增量（虚线）；b–d 三个模型在 A、B 两组上的整段误差、偏差、挑的声阱的成功率（空心方块 = 手工规则），竖线 = 95 % 范围 |
| `fig_closed_loop` | a “变到指定的形状”每一步以后离目标还差多少，一条任务一条线（不带幅度系数的模型画成粗灰线垫在下面，和带系数的重合）；b “搬运”每一步以后离目标位置多远；c 每种控制器成功几条；d 带幅度系数的控制器每条任务结束时的三个系数 |

### 例子动画

画法同上一轮的例子。大团靶子每档两个（`figures/20261219_large_target_cases/`，`test_cases … forks … 起点:候选`；模型 = 最后用的模型种子 0，脚本 `models/20261219_large_target_cases/run_cases.sh`）：

| 文件 | 起点；声阱 | 真实的结果 |
|---|---|---|
| `fork_case_run_130039_steps_07-12_candidate_02` | 130 微米，长的；线形一对、零线垂直于长轴 | 团不动，6 步压圆 0.51（模型说 0.32） |
| `fork_case_run_130023_steps_04-09_candidate_09` | 130 微米，圆的；点形三对 | 第 1 步被甩出约 510 微米，裂成几块，第 2 步以后就跟不上了 |
| `fork_case_run_160031_steps_04-09_candidate_05` | 160 微米（149 微米），圆的；线形三对、零线顺着长轴 | 6 步拉长 0.59（模型说 0.24） |
| `fork_case_run_160023_steps_04-09_candidate_09` | 160 微米（175 微米），圆的；点形三对 | 第 1 步被甩出约 710 微米 |

闭环三条（`figures/20261219_closed_loop_cases/`，整条运行从压实的几步画起；脚本 `run_loop_cases.sh`）：`test_case_run_130039`（长的起点变圆：模型挑了零线垂直于长轴的线形三对，一步就到）、`test_case_run_130023`（圆的起点变长：线形三对走了 10 步没到）、`test_case_run_130047`（搬运：对准点偏开的点形三对，第一步团就被甩出去、裂开）。动画里静置的那一步（16 片全关）步的类别标的是 Random。

### 读这些数要知道的几件事

- **“三对点形把大团甩出去”是这一轮最要紧的结果，也是最没有把握的一条。** 它在两种分组、三个大小、三十多个分叉上都出现，12-13 也见过；但它发生在仿真器很猛的一步里，这种步上仿真器本来就最不可靠（联立求解的线性模型、接触步的求解器）。真实的 130 微米的团在点形声阱里会不会被甩，要真机来回答；在那之前，“大团上不能用三对点形”只是仿真器里的结论。
- **两档大团都是 64 个泡一个粒子算的。** 和 16 个一组对照，线形三对的拉长小约四成，起点的形状也不一样；幅度要打折扣读，方向和“哪种声阱甩团”两种分组一致（16 个一组的三对点形是因为算不动才没有结果的）。
- **起点的造法和清单不同**：扁团、线形三对压 2 步。压实以后圆的起点并不圆（ln(长 ÷ 宽) 0.25–0.37）。160 微米一档的起点是被撕开以后剩下的最大一块，旁边还有碎块，位置偏离中心；这一档合格的只有 2 个、都是圆的。
- **B 组只有 6 个起点**（2 个长的），闭环只有 7 个起点。按起点重抽的范围很宽，成功率差一两个起点就是十几二十个百分点；这一轮的判据只能看出大的差别。
- **外推检验里 B 组的误差小，不等于模型在大团上更准**：大团靶子上撑到 6 步的候选变化本身就小，三对点形的候选几乎都不在误差里。
- **闭环只往前看一步、只有这 14 种候选。** 变长任务后面几步拉不动、搬运没有可用的候选，都不是往前多看一步能解决的；缺的是大团上能用的声阱（比如更弱的、或者别的音调的搬运声阱），这一轮没有试。
- **最后用的模型在分叉数据上不再是干净的检验**：96 个起点的分叉都进了它的训练，第 48 节那几条判据不能再拿它重算；测试运行的保持段也因此不干净，“不变坏”看的是验证段。

### 各处改了什么

- `worldmodel/planner/fork_test.py`：`step_flags`、`truth` 的新定义；`predicted`、`stored` 从 `main` 里拆出来；`again`、`one_step`、`groups`、`--larger`；`FORK_TEST.json` 多 `safety_events`、`reported.unseen_fraction`、`reported.by_start_diameter`，每种候选多出画面的比例和面积之比。
- `worldmodel/planner/fork_states.py`：`targets`（大团靶子的清单）；读样本文件的那个引用挪进了 `main`，`targets` 在仿真器的环境里也能跑。
- `worldmodel/planner/closed_loop.py`（新）：闭环的任务清单、仿真的一步、控制的一步、成批跑、汇总和判据。
- `worldmodel/datagen/generate.py`：`target`（造大团靶子的起点）、`branch`（从留着存档的文件夹分出一条运行，`fork` 和闭环共用）；`finish_run` 多 `keep`（算完不删存档）；`collect`、`retake` 给平常的运行也写 `fork_state`、`fork_candidate`（−1）。
- `worldmodel/model/field.py`：`raw` 的步长可以每个位置各一个、可以取 5 个点的平均；`extent_step`。`worldmodel/model/data.py`：`fork_training`。`worldmodel/model/shape_net.py`、`level_head.py`：样本的分法和声场的量法取小网络的配置（`training_samples` 的第三个参数改成整份配置）；`main_raw`。
- `worldmodel/figures/large_targets.py`（新）；`figures/test_cases.py`、`figures/held_steps.py` 的小改动。
- 配置：`configs/fork_test.json`（`unseen_max` 等）、`configs/generator.json`（`stall_s`）、`configs/large_targets.json`（新）、`configs/closed_loop.json`（新）、`configs/site_server.json`（多两个解释器的路径）。
- README：第 4 节加了这一轮的命令，第 5 节加了大团靶子的文件夹，第 48 节加一句指向这里的安全判据。

### 文件在哪里

- `data/20261219_large_targets/`：照清单的做法和第二回探路造的四个起点（130007、160007、130015、160015，留作记录）；130 微米一档 16 个一组的四个起点和它们的 56 个分叉（36 个算完，20 个手动停掉）；160 微米一档的四个起点（160039 不合格）和 42 个分叉。`prefix/` 里是起点（`PREFIX.json`、`RUN.json`、样本等），`runs/` 里是分叉。
- `data/20261219_large_targets_coarse_check/`：130 微米一档 64 个一组的四个起点和 56 个分叉（正式用的是这一份）。
- `data/20261219_large_targets_both_tiers/`：两档的 98 个分叉汇总的样本（`runs/` 里是链接），`FORK_STATES.json`（7 个起点）、`FORK_STATES_accepted.json`（合格的 6 个，B 组）。
- `data/20261219_train_runs_with_forks/`：766 条训练运行加上一轮 1368 个分叉汇总的样本（训练用）。在机器上做的，`runs/` 里是指向各条运行的链接；笔记本上只有汇总成的四个文件（`DATASET.json`、`DATASET_MAIN_CLUMP.json`、`dataset.npz`、`dataset_main_clump.npz`，和机器上的 md5 相同）。
- `data/20261219_closed_loop/`：`STARTS.json`、`TASKS.json`、`CLOSED_LOOP.json`；`tasks/<任务>/`（`TASK.json`、`HISTORY.json`、`RESULT.json`、每一步的选择、运行文件夹）；`cases/` 是例子动画用的一小批链接。
- `models/20261219_fork_trained/`：`configs/`（四个版本的小网络配置）、`more_data/`（V1）、`more_data_extent_field/`（V2）、`all_forks/`（最后用的模型）、`all_forks_extent_field/`（另一种设置加全部分叉训的，没有采用）；每个版本里三个种子的小网络和带档次头的组合模型、整段检验、`CHECK_LEVELS_SCOPE.json`、和默认模型的成对比较 `COMPARE_HOLDS_with_default.json`。`models/20261219_large_target_cases/`：例子动画用的一步检验和脚本。
- `figures/20261219_large_targets/`：三张图；`fork_test_new_events/`（上一轮的分叉用新定义重算，`ONE_STEP.json`）；`fork_test_larger_states_<版本>/`（V1、V2 在 A 组上的打分）；`targets_<版本>/`（各个模型在 B 组上的打分）；`targets_all_starts_<版本>/`（7 个起点都算，画图和例子动画用）；`EXTRAPOLATION.json`、`EXTRAPOLATION_FINAL_MODEL.json`。`figures/20261219_large_target_cases/`、`figures/20261219_closed_loop_cases/`：例子动画。
- 机器上另有：各个起点的存档（`prefix/*/resume.pkl`、`resume_frames/`，闭环要用，没有下载）；临时文件夹里的头一回试跑（14 种声阱在被甩过的 130007 上）、闭环程序的试跑和头一遍的 12 条任务。
- 这一节的代码、配置、大团靶子的清单、起点的记录（`PREFIX.json`）、汇总的数据集（连训练用的那一份）、每个起点、每个分叉、每条闭环任务的记录、旋钮和样本（例子动画画的四个分叉和三条闭环任务别的文件也带）、闭环每条任务的清单、每一步的选择和结果、脚本和日志、四个版本的小网络和组合模型、判据和结果的 JSON、三张图的 PNG、七段例子动画（mp4 和最后一刻的 PNG）和两份 `TEST_CASES.json`，12-20 同步到了 GitHub（`OZAKI39/trial_shape_change`）；清单这一轮没有列同步，是用户看过结果以后要求的。不带的：起点的存档（只在机器上）；其余起点、分叉和闭环任务的起始状态、粒子位置和跟踪结果（约 0.2 GB，在笔记本上；照 `data/20261219_run_scripts/round2/` 的脚本能重算，要起点的存档）；`.npz` 的结果文件（`FORK_TEST.npz`、`FORK_PATHS.npz`、`PREDICTIONS.npz`、`CHECK_HOLDS_SCOPE.npz`、`CHECK_LEVELS_SCOPE.npz`，能由模型参数和样本重算）、预先算好的声场 `field_*.npz`、图的 `.pdf`；`large_targets_both_tiers/runs/`、`closed_loop/cases/runs/` 里的链接（`both_tiers.sh`、`run_loop_cases.sh` 里有建链接的那几行）。日志里机器的用户名换成了 `<user>`。

## 50. 改动清单（第三轮）“找一种不带漩涡的办法搬动大团”：点形声阱让团转、线形不转，约 8000 个泡以上的团转向相反并且被甩；两条线形声阱轮流开能平稳搬动 130 微米的团；闭环里搬运从 0 条做到 2 条、没有一条被甩（2026-12-20；仿真在另租的机器上跑，量转角、打分、图和动画在笔记本上）

**这一节做了什么。** 上一轮（第 49 节）看到，用来搬运的点形声阱在 130 微米以上的团上一开声就把团甩走、撕开，线形声阱不会。照用户 12-20 给的“改动清单（第三轮）”，这一轮只做一件事：在仿真里找一种不带“漩涡”的办法把 130 微米的大团平稳地搬走。三项改动：把“团转了多少”从已有的粒子位置里量出来（改动 1，不算仿真）；在现成的 4 个 130 微米起点上试 8 种用线形声阱搬运的做法（改动 2，一道关：一种都不合格就停下）；闭环里大团不再用点形声阱、加上胜出的搬运做法，两个任务重做（改动 3）。判据都是清单在跑之前定的。重训模型、两个音调的声阱、160 微米以上的档、真机标定，清单定的是这一轮不做。仿真器里面的算法、已有的样本、已有的模型文件都没有动。

**结果。**

- **改动 1：点形声阱让团转，线形几乎不转；转向由哪一对喇叭领头决定。** 读了 1555 条运行，其中 1515 条有量得出的步，一共 8923 步。每步转角绝对值的中位数：线形 0.2–2.1°，点形两对 3.4–35.8°，点形三对 11.5–124.8°，团越小转得越快。同一个起点上方向一致的比例，线形 0.53–0.68（和抛硬币差不多），点形在上一轮的起点上 0.98–1.00。清单里用户自己量的几个数全部对上。
- **新现象：约 8000 个泡以上的团，转的方向和小团相反，被甩的正好全是这些团。** 点形三对（对准团心）的 105 个分叉里，头一步朝“小团的方向”转的团泡数最多 5849 个，朝相反方向转的最少 5171 个（转了 +0.3°，几乎不转）、其余都在 7974 个以上；被甩的 11 个分叉泡数最少 7974，没被甩的最多 5849。上一轮那个“127 微米却没出事”的团（种子 919，7974 个泡）其实从第 4 步起每步挪 139–227 微米，也是被甩了，只是没有分裂。为什么反转、为什么反转以后就甩，这一轮没有查。
- **改动 2：8 种做法里三种“能用”，胜出的是 B40（一步把线形三对的零线放在团心前方 40 微米、一步开垂直的线形三对，轮流）。** 4 个起点 6 步都平稳，沿通道净走 148 微米（指令 120），横向偏移的中位数 25 微米。只把零线往前挪、不轮流的 A40 走得最远（236 微米）但横向偏 32 微米，差 2 微米没过；只开一对的 A40s 拉不动（34 微米）；调弱的点形三对，强弱 0.5 的 4 个起点全被甩，强弱 0.25 的不甩了却带着团边转边横着跑（横向偏 145 微米）。
- **用 16 个泡一个粒子的起点确认：B40 同样“能用”，位移小一成多。** 净走 128 微米（粗分组的 0.86 倍），横向偏 19 微米，4 个起点都平稳。
- **“稳住不动”的 B0 没有过它那一条。** 两种分组下都没有出事，但 6 步以后团心离开起点 2–43 微米（中位数 21、24 微米，界线 20），长的起点被压圆了 0.24–0.29（界线 0.15）。
- **改动 3：闭环里搬运做成了，没有一条被甩；两条判据都过。** 4 个起点 × 2 个任务 × 3 种控制器 = 24 条。沿通道搬 150 微米并保持形状：模型 4 条成 2 条（带不带幅度系数都是），手工规则成 1 条；上一轮同样 4 个起点上是 0 条。12 条搬运任务里因为出事或被甩而结束的是 0 条（判据不超过 2 条；上一轮同样 4 个起点上 12 条全是）。变到指定的形状：三种控制器都是 4 条成 2 条（长的起点变圆，一步到位）；圆的起点变长照旧 10 步到不了，这是清单定了这一轮不碰的另一个问题。
- **没有做的**：清单定的这一轮不做的事都没有做。

**叫法。**

- **坑、沟**（清单的叫法）：坑 = 点形声阱，沟 = 线形声阱。**横沟** = 声压为零的那条线横跨通道的线形声阱，把团沿通道拉向零线；**纵沟** = 零线顺着通道的，把团横着收到零线上。
- **转角**：团里的粒子绕团心整体转过的角度；**漩涡数**：声场在一点上“绕着转”有多强、朝哪边（−1 到 1），线形声阱是 0，点形声阱是 ±1。
- **被甩**：有一步团心挪动超过 100 微米。**平稳**：6 步走满，没有出事（分裂、丢泡、散开），没有出画面，没有被甩。
- **能用**：一种搬运的做法在 4 个起点上平稳、走得动（沿搬运方向的净位移的中位数不少于指令的一半）、不跑偏（横向偏移的中位数不超过 30 微米）。**胜出**：能用的做法里每步净位移最大的（相差不到 20 % 的取形状变化小的）。
- **做法的代号**（清单定的）：A20、A40 = 每一步都开横沟（三对），零线放在团心前方 20、40 微米；A40s = 同 A40 但只开一对；B20、B40 = 单数步开这样的横沟、双数步开过团心的纵沟；B0 = 横沟、纵沟轮流，都过团心（稳住不动）；P50、P25 = 上一轮的搬运候选（点形三对，对准点在前方 40 微米），强弱调到 0.5、0.25。

### 改动 1：量每一步里团转了多少

**怎么量的**（`worldmodel/planner/rotation.py`，配置 `configs/rotation.json`；不算仿真，35 秒）。对象是这一步声阱对准的那个团的粒子（`knobs.npz` 的 `target_particles`，这一步从头到尾都在场的），每个粒子按它代表的泡数加权。仿真器每 20.4 毫秒存一次粒子位置，一步 5 个间隔。相邻两张各自减去团心，求最贴合的整体转动（二维最小二乘的刚体转动）；一步的转角 = 5 个间隔的转角之和，正 = 从横的正方向转向沿竖通道的正方向（从通道顶上往下看是逆时针）。每一步记四个数：这一步的转角、头一个间隔（20.4 毫秒）的转角、团心挪了多少、团的均方根半径变成了原来的几倍（清单写的“均方半径”，这里记的是它的平方根）。范围：上一轮的 1344 个分叉（1330 个有量得出的步）、第 49 节的 154 个大团分叉（131 个；其余 23 个一步都没算完）、42 条闭环任务（39 条），另有大团靶子的 15 个起点自己压实的几步（只用来核对，不进表）。一共读了 1555 条运行，8923 步。

另给声场公式层加了一个量（`worldmodel/model/field.py` 的 `swirl`，**漩涡数**）：声压在通道平面里的斜率是两个复数（横 a、沿 b），漩涡数 = 2 Im(a* b) ÷ (|a|² + |b|²)。线形声阱 a、b 同一个节拍，是 0；两条垂直的线形声阱错开四分之一拍合成的点形声阱是 ±1，声压的相位绕着零点转一圈。量到的：线形两类的漩涡数绝对值的中位数 0.0003，点形三类 0.997–0.999；头一对喇叭是第 0–3 对时为 +0.99，第 4–7 对时为 −0.99。原来算 6 个原始量的 `raw` 抽出了一小段共用的代码，改完以后在 400 个随机的位置和旋钮上和改之前的结果逐位相同（两种量法都比了）。

**表**（每步转角绝对值的中位数 / 头 20.4 毫秒的转角绝对值的中位数 / 同一个起点上方向一致的比例；括号里是步数）。前四列是上一轮分叉检验的起点按直径分的组，后三列是大团靶子的档和几个泡一个粒子：

| 声阱 | 40 以下 | 40–60 | 60–80 | 80 以上 | 130，16 个一组 | 130，64 个一组 | 160，64 个一组 |
|---|---|---|---|---|---|---|---|
| 线形一对 | 2.1° / 0.51° / 0.57（336） | 1.3° / 0.28° / 0.59（648） | 0.6° / 0.14° / 0.55（672） | 0.8° / 0.17° / 0.55（624） | 0.4° / 0.08° / 0.53（96） | 0.2° / 0.03° / 0.60（110） | 0.8° / 0.15° / 0.55（80） |
| 线形三对 | 1.4° / 0.41° / 0.62（336） | 1.3° / 0.33° / 0.57（648） | 0.7° / 0.17° / 0.58（672） | 0.6° / 0.16° / 0.57（624） | 0.2° / 0.05° / 0.61（96） | 0.4° / 0.10° / 0.68（146） | 1.9° / 0.35° / 0.58（85） |
| 点形两对 | 35.8° / 7.36° / 0.99（84） | 14.0° / 2.77° / 1.00（162） | 6.0° / 1.19° / 1.00（168） | 3.4° / 0.69° / 0.99（156） | 3.9° / 0.70° / 1.00（24） | 10.0° / 1.28° / 1.00（24） | 11.7° / 4.32° / 0.72（18） |
| 点形三对 | 124.8° / 23.32° / 0.99（84） | 58.8° / 11.57° / 1.00（162） | 22.9° / 4.54° / 1.00（168） | 14.6° / 2.93° / 0.98（156） | 上一轮没算完 | 18.3° / 9.26° / 0.81（26） | 11.5° / 15.01° / 0.63（19） |
| 对准点偏开的点形三对 | 121.9° / 26.11° / 0.94（336） | 54.8° / 10.34° / 0.98（648） | 17.6° / 2.17° / 0.95（672） | 10.4° / 4.26° / 0.85（624） | 上一轮没算完 | 13.6° / 9.41° / 0.57（108） | 14.7° / 10.59° / 0.80（60） |

大团靶子那几列里点形声阱的整步转角和“方向一致的比例”要打折扣读：团在头一步里就被甩散了，后面的步里“整体转了多少”没有意义，所以另记了头 20.4 毫秒的。

**转的方向。** 把头 20.4 毫秒的转角乘上漩涡数的正负号（正 = 团转的方向和声压的相位增加的方向相同）。每个分叉的头一步里它是正的分叉占几成：

| 声阱 | 40 以下 | 40–60 | 60–80 | 80 以上 | 130，16 个一组 | 130，64 个一组 | 160，64 个一组 |
|---|---|---|---|---|---|---|---|
| 点形两对 | 0 % | 0 % | 0 % | 8 % | 100 % | 100 % | 100 % |
| 点形三对 | 0 % | 0 % | 0 % | 8 % | 上一轮没算完 | 100 % | 100 % |
| 对准点偏开的点形三对 | 0 % | 3 % | 26 % | 82 % | 上一轮没算完 | 57 % | 100 % |

小团全朝一边，大团全朝另一边。16 个泡一个粒子的 130 微米的团（点形两对，4 个起点）也是大团那个方向，所以这不是 64 个泡一个粒子的粗分组造出来的。对准点偏开的那一类里团离声场的零点有 40 微米，转向在 80 微米以上的起点上就已经多数反过来了。

**按泡数看“甩”**（清单要的那张图，`fig_rotation` 的 c）。点形三对（对准团心）、每个分叉的头一步：横轴是那时团里的泡数，纵轴是头 20.4 毫秒顺着漩涡数的转角。被甩的 11 个分叉泡数都不少于 7974，没被甩的 94 个都不多于 5849，中间没有重叠。点形两对被甩的只有 5 个，都在 18500 个泡以上（130 微米一档 64 个一组的 4 个里 2 个，160 微米一档 3 个全是）；16 个泡一个粒子的 130 微米的团在点形两对下没有被甩。

**清单“依据”一节里用户量的几个数，照同样的算法重算**（`ROTATION.json` 的 `checks`）：

| 哪个团，哪种声阱 | 清单里的 | 这里量的 |
|---|---|---|
| 60 微米的小团（种子 695），点形三对，6 步 | 每步约 60°，共 359°；团心共挪 21 微米 | 每步 57.7–62.4°，共 356.5°；21.1 微米 |
| 130023，压实的第一步（线形三对） | 0.1°，2 微米 | 0.1°，2.3 微米 |
| 130023，压实的第二步（垂直的线形三对） | 1.2°，9 微米 | 1.2°，9.3 微米 |
| 130023，点形三对，1 步 | 头 0.02 秒 14°，随后散开；460 微米 | 头 20.4 毫秒 14.2°；460.4 微米，均方根半径变成 9.7 倍 |
| 130039，线形三对连着 5 步 | 每步不超过 1.4°；每步 2–11 微米 | 每步最多 1.44°；1.8–10.7 微米 |

**清单留的三个问题，这一轮能说到哪里。**

- “为什么大团会从转变成甩”：没有答案。量到的是：甩出现的地方正好是转向反过来的地方（都在 5849 到 7974 个泡之间）。
- “直径不是唯一的因素”：按泡数排就不矛盾了。上一轮那个 127 微米的团有 7974 个泡，在点形三对下头一步就朝大团的方向转（+3.7°），第 4–6 步每步挪 179、139、227 微米；它没有分裂、没有丢泡，所以上一轮没算它出事，可是照这一轮“一步挪动超过 100 微米”的界线它是被甩了。
- “沟也不是无条件安全”：160 微米一档里线形三对有 10 个分叉（20 个里）有一步挪动超过 100 微米，130 微米一档一个都没有。

### 改动 2：不带漩涡的搬运声阱

**怎么做的。** 起点是上一轮造好、留着存档的 130 微米一档的 4 个大团靶子（130023、130031 圆的，130039、130047 长的），主要的一批用 64 个泡一个粒子的那一套；机器上 8 个起点（两种分组各 4 个）的存档都在，没有重造。8 种做法各走 6 步，2.5 MHz（`configs/transport_forks.json`；起点和候选的清单由 `planner/fork_states.py` 的 `moves` 写，分叉照旧由 `generate forks` 跑，比较在 `planner/transport.py`）。代码上加了三样：

- `designed.clean_hold` 多一个可选的强弱（原来固定是 1）。
- 分叉的候选可以是“逐步的一串”：每一步一段 `clean_hold`，每一步开始前重新对准那一刻画面里最大的团，和闭环里一步一段的走法相同。A、B 两类都这样写；P50、P25 和上一轮的搬运候选 11 完全一样（整段一种声阱，头一对喇叭按团的长轴定），只改强弱。
- 新候选的编号接在已有的后面：0–13 是 14 种声阱，14 是分叉检验里的“原样”，这 8 种做法是 15–22（清单里用 `candidate_numbers` 写明）；起点的存档在上一轮的文件夹里（清单的 `prefix_dir`），分叉写到新的文件夹。

有三处和清单字面不同，是照实际情况定的：

- **没有正对着通道的一对喇叭。** 16 片的圆环上，连线最顺着通道的是两对（第 3、4 对），各偏 11.25°、一左一右；只用其中一对时，团每往前走 1 微米会横着偏约 0.2 微米。所以一种做法里第 1、3、5 次开横沟用第 3 对，第 2、4、6 次用第 4 对，平均下来零线正好横跨通道；纵沟用和它前一步的横沟垂直的那一对（第 7、0 对）。用公式核对过：横沟的零线穿过团心前方 20、40 微米的那一点，团心处把团往零线拉的方向是（横 +0.20，沿 +0.98）和（横 −0.20，沿 +0.98）轮流。
- **P50、P25 没有清单想的那么弱。** 清单按“强弱 0.5 = 四分之一的力”算，是相对强弱 1 说的；上一轮的点形三对因为竖通道里 30 kPa 的声压上限，实际的强弱已经被压到 0.678。所以 P50（通道里最大 22.1 kPa）相当于上一轮的 0.74 倍声压、0.54 倍的力，P25（11.1 kPa）是 0.37 倍声压、0.14 倍的力。强弱仍照清单取 0.5、0.25。顺带：线形三对实际的强弱是 0.845（也顶着 30 kPa 的上限），只开一对的是 1（12 kPa）。
- **B0 的“稳得住”**：清单没有写那两个数取中位数还是每个起点都要满足，这里按每个起点都要满足算；“一共挪动”按 6 步以后团心离起点多远算，各步挪动加起来的路程也报。

**结果**（64 个泡一个粒子，4 个起点；`figures/20261220_no_swirl_transport/transport_forks/TRANSPORT.json`，图 `fig_transport`）：

| 做法 | 指令（微米） | 平稳的起点 | 沿通道净走（4 个起点；中位数，微米） | 横向偏移绝对值的中位数（微米） | ln(长 ÷ 宽) 变化绝对值的中位数 | 每步转角绝对值的中位数 | 一步最多挪（微米） | 结论 |
|---|---|---|---|---|---|---|---|---|
| A20 | 120 | 4 / 4 | 96、64、117、127；106 | 15 | 0.09 | 5.6° | 29 | 能用 |
| A40 | 240 | 4 / 4 | 228、121、245、275；236 | 32 | 0.25 | 5.2° | 58 | 横向偏移超 2 微米，不算能用 |
| A40s | 240 | 4 / 4 | 41、26、5、63；34 | 5 | 0.27 | 0.6° | 12 | 走不动 |
| B20 | 60 | 4 / 4 | 62、42、72、75；67 | 7 | 0.15 | 1.3° | 26 | 能用 |
| **B40** | 120 | 4 / 4 | 139、60、158、166；**148** | 25 | 0.14 | 1.6° | 50 | **能用，胜出** |
| B0 | 0 | 4 / 4 | 24、−2、−7、28；11 | 16 | 0.18 | 1.4° | 16 | 稳得住没过 |
| P50 | 240 | 0 / 4 | 4 个全被甩 | — | — | 10.9° | 711 | 不能用 |
| P25 | 240 | 4 / 4 | 157、95、77、249；126 | 145 | 0.08 | 20.4° | 62 | 横着跑，不算能用 |

- **胜出的怎么定的**：能用的三种里每步净位移 B40 24.7 微米、A20 17.7、B20 11.1；没有和 B40 相差不到 20 % 的，所以不用比形状。
- **B40 每一步走多少**（4 个起点的中位数）：横沟的三步各 43、46、48 微米，纵沟的三步各 3–5 微米。所以净走的比指令（3 × 40）还多一点。
- **A 类的 5° 多是来回摆，不是一直朝一边转。** A20 在 130023 上六步的转角是 −1.2°、+8.8°、−7.0°、+8.9°、−6.3°、+5.4°，正负跟着左、右两对喇叭换；这是我让两对轮流用带来的。B 类中间隔着纵沟，每步 1–2°。
- **P25 是一直朝一边转**：每步 20–29°，6 步共 83–224°，团边转边斜着走，6 步横着偏 115–192 微米。P50 头一步转了 286° 就散了。也就是把“坑”调弱到上一轮 0.14 倍的力，大团不甩了，可是还是转，带着团横着跑。
- **B0**：四个起点都没有出事。6 步以后团心离起点 32、11、11、43 微米；ln(长 ÷ 宽) 的变化 −0.12、−0.03、−0.29、−0.24（两个长的起点被压圆了）。
- **模型说的第 1 步位移和真实的比**（默认模型三个种子平均；清单给改动 3 定的规则）：B40 夹角余弦的中位数 0.95、长度之比的中位数 1.05（模型说沿通道走 41–49 微米，真实 26–47 微米），在界线（余弦 ≥ 0.8，长度之比 0.5–2）里面，闭环里位移照常问模型。只开一对的 A40s 模型多说到 2.9 倍；P50 长度之比 0.06（模型说 30–39 微米，真实被甩出几百微米），和上一轮看到的一样。

**用精细的分组确认**（16 个泡一个粒子的同样 4 个起点，只做 B40 和 B0，8 个分叉；`transport_forks_fine/TRANSPORT.json`）：

| 做法 | 分组 | 平稳的起点 | 沿通道净走（微米） | 横向偏移（微米） | ln(长 ÷ 宽) 的变化 | 结论 |
|---|---|---|---|---|---|---|
| B40 | 64 个一组 | 4 / 4 | 139、60、158、166；中位数 148 | −2、37、−18、32；绝对值的中位数 25 | −0.08、−0.02、−0.34、−0.20 | 能用 |
| B40 | 16 个一组 | 4 / 4 | 141、54、116、155；中位数 128 | −12、−2、−27、55；绝对值的中位数 19 | +0.03、+0.06、−0.27、−0.30 | 能用 |
| B0 | 64 个一组 | 4 / 4 | 离起点 32、11、11、43 | — | −0.12、−0.03、−0.29、−0.24 | 稳得住没过 |
| B0 | 16 个一组 | 4 / 4 | 离起点 19、3、28、30 | — | +0.01、+0.02、−0.25、−0.28 | 稳得住没过 |

两种分组差多少：B40 的净位移，精细分组是粗分组的 0.86 倍（四个起点各自是 1.01、0.90、0.73、0.94 倍）；上一轮线形三对的拉长在粗分组下小了约四成，位移上没有那么大的差别，方向是粗分组偏大。圆的起点在两种分组下形状都几乎不变，长的起点都被压圆 0.2–0.34。

### 改动 3：闭环换候选和手工规则，两个任务重做

**怎么做的**（`worldmodel/planner/closed_loop.py`；配置另写一份 `configs/closed_loop_no_swirl.json`，上一轮的 `configs/closed_loop.json` 没有动。改过的控制程序照原来的配置在上一轮的 4 条任务上重算了一遍结果，逐项相同）。

- **候选清单**：留下线形的 8 种（候选 0–3、5–8）和“全关”；去掉点形的 6 种（4、9、10–13）；加上搬运的四个候选（23–26，依次是横跨通道的正方向、沿竖通道的正方向、横跨的反方向、沿竖通道的反方向）。
- **搬运的动作 = B40**：一个动作两步——先开一步线形三对，零线垂直于搬运方向、放在团心前方 40 微米；再开一步垂直的线形三对，零线过团心。控制器挑了它就连着走两步再重新挑。分叉只试了沿通道的正方向，另外三个方向照对称用。用哪一对喇叭和分叉里一样两对轮流（按这条任务里已经做过几次搬运的动作数）。
- **手工规则**：变圆改用候选 7（差得多）和候选 2（差得少），不再用点形；变长照旧候选 5 和 0；搬运没到位时用朝目标的那个搬运候选，到位以后照形状的规则修形状。
- **模型怎么给搬运的动作打分**：改动 2 里核对过了，位移照常问模型；模型只对两步里的头一步打分。
- **另加一条结束的规则**：任何一步里相机看到的团心挪动超过 100 微米，这条任务结束，记为被甩。
- 任务、三种控制器、代价、幅度系数都和上一轮一样。起点用 130 微米一档 64 个泡一个粒子的 4 个。

**结果**（`data/20261220_closed_loop/CLOSED_LOOP.json`，图 `fig_closed_loop`；括号里是上一轮同样 4 个起点上的）：

| 控制器 | 变到指定的形状：成功 | 搬运并保持形状：成功 | 搬运任务怎么结束的 | 搬运结束时离目标位置（中位数，微米） |
|---|---|---|---|---|
| 手工规则 | 2 / 4（0 / 4） | 1 / 4（0 / 4） | 到位 1，步数用完 3 | 21 |
| 模型，不带幅度系数 | 2 / 4（2 / 4） | 2 / 4（0 / 4） | 到位 2，步数用完 2 | 15 |
| 模型，带幅度系数 | 2 / 4（2 / 4） | 2 / 4（0 / 4） | 到位 2，步数用完 2 | 26 |

24 条里没有一条出事、被甩、出画面或者仿真提前结束（上一轮同样 4 个起点上，12 条搬运任务全是出事结束的）。

**判据。**

| 判据 | 结果 | |
|---|---|---|
| 搬运能做成：三种控制器里最好的一种，4 条搬运任务成功不少于 2 条 | 模型（带不带幅度系数）各 2 条 | 通过 |
| 不再甩团：12 条搬运任务里因为出事或被甩而结束的不超过 2 条 | 0 条 | 通过 |

**每条搬运任务。**

| 起点 | 手工规则 | 模型 | 模型带幅度系数 |
|---|---|---|---|
| 130023（圆） | 6 步到位，差 11 微米 | 6 步到位（走法和手工规则一样） | 6 步到位（同左） |
| 130031（圆） | 12 步用完，还差 48 微米 | 同左 | 同左 |
| 130039（长） | 12 步用完：位置差 26 微米，形状比目标圆 0.33 | 12 步用完：位置差 17 微米（到了），形状比目标圆 0.17 | 12 步用完：位置差 41 微米，形状比目标圆 0.14 |
| 130047（长） | 12 步用完：位置差 16 微米（到了），形状比目标圆 0.30 | 12 步到位 | 11 步到位 |

- **圆的起点**：三个搬运动作（6 步）就到，三种控制器走法相同。130031 这个起点每个动作只走 14–28 微米（模型说 40 上下；分叉里它 6 步也只走了 60 微米，别的起点 139–166），12 步走完还差 48 微米；它为什么慢，没有查。
- **长的起点**：搬运的动作会把长的团压圆（分叉里 6 步 −0.20、−0.34），到位以后要把形状拉回去。模型在搬的中间就穿插着开线形三对（候选 5）把形状往回拉，130047 上做成了；手工规则先搬到位再修，剩下的步数不够。
- **各种控制器挑了什么**（两个任务合起来的动作数）：手工规则——线形一对 15、线形三对 9、搬运 20；模型——线形三对 34、搬运 15；模型带幅度系数——线形一对 1、线形三对 34、搬运 14。“全关”一次都没有挑。
- **变到指定的形状**：长的起点变圆，三种控制器都是候选 7 一步到位（手工规则这一轮也改用了它；上一轮它用点形三对，把团甩裂）。圆的起点变长，10 步以后离目标还差 0.12–0.16，和上一轮一样拉不动。
- **幅度系数**（只报告）：搬运任务结束时位移的系数是 0.98、0.59、0.93、0.99——用线形声阱搬运时模型说的位移和看到的差不多，只有 130031（走得慢的那个）是 0.59；形状（线形）的系数 0.30–1.67。带系数和不带系数成功的条数一样；结束时离目标的代价，带系数 − 不带系数是 +0.045（0 到 +0.090），没有变好。上一轮的两条判据照旧算了一遍：带系数的模型 − 手工规则的成功率 +12.5 个百分点（0 到 +37.5）。

### 顺带的小改动

- 例子动画多一种画法（`figures/test_cases.py` 的 `fork_steps`）：只放分叉以后的几步，跟着的团的粒子按放的第一步开始时在团心的前面还是后面涂成深蓝、黄两种颜色，以后不变，转没转一眼看得出。
- README 第 1 部分里“默认用的是哪个模型”那一句上一轮漏改了，这一轮改成了现在的默认模型（`models/20261219_fork_trained/all_forks/field_no_plates_shape_levels_seed0`，阈值 0.797）。

### 机器上跑的记录（12-20 11:51 到 12:23 UTC；脚本在 `data/20261220_run_scripts/`，日志在 `data/20261220_run_logs/`）

| 做了什么 | 起止（UTC） | 用时 | 同时跑几个 |
|---|---|---|---|
| 改动 2 的 32 个分叉（64 个泡一个粒子），汇总样本 | 11:51:31–11:59:33 | 8 分钟 | 24 |
| 确认用的 8 个分叉（16 个泡一个粒子），汇总样本 | 12:02:51–12:23:13 | 20 分钟 | 8 |
| 改动 3 的 24 条闭环任务，汇总 | 12:07:01–12:20:33 | 13.5 分钟 | 12 |

后两项是同时跑的。40 个分叉、24 条任务没有一个出错，没有手动停过什么。上一轮“给模型打分的程序被浮点异常停掉”的事这一轮没有出现（闭环里带 PyTorch 的那一步在机器上跑了一百多次）。量转角、打分、画图、做动画都在笔记本上。

### 图（`figures/20261220_no_swirl_transport/`，`worldmodel/figures/no_swirl.py`）

- `fig_rotation.png`：a 每步转角绝对值的中位数，按团的大小组，每类声阱一条线；b 点形的三类里，头一步朝“声压的相位增加的方向”转的分叉占几成；c 点形三对头 20.4 毫秒的转角对团里的泡数，被甩的打叉。
- `fig_transport.png`：8 种做法在 4 个起点上——a 沿通道净走了多远（黑短横 = 指令，灰虚短横 = 指令的一半）；b 横向偏移；c 每步转角；d 形状的变化；e 每种做法一小格团心的轨迹。`fig_transport_fine.png` 是精细分组确认的那 8 个分叉，同样的画法。
- `fig_closed_loop.png`：a、b 两个任务每条的走法（横轴是已经走了几步）；c 每种控制器成功几条，空心 = 上一轮同样 4 个起点上的；d 每种控制器挑的动作各有几次。

### 例子动画

画法同上一轮（`worldmodel/figures/test_cases.py`；模型 = 默认模型种子 0，每一步都从相机看到的真实状态出发只答一步）。

- **分叉的三段**（`figures/20261220_no_swirl_cases/`；同一个起点 130023 上的三个分叉，只放分叉以后的 6 步；跟着的团的粒子按放的第一步开始时在团心的前面还是后面涂成深蓝、黄两种颜色，以后不变）：
  - `fork_case_run_130023_steps_04-09_candidate_19.mp4`：胜出的 B40。团一步一步往前走；两种颜色大体还是一前一后，交界的地方互相掺进去一些。
  - `fork_case_run_130023_steps_04-09_candidate_20.mp4`：稳住不动的 B0。团留在原地附近（这个起点 6 步离开了 32 微米），两种颜色的分界没有转。
  - `fork_case_run_130023_steps_04-09_candidate_21.mp4`：调弱的点形三对 P50。两种颜色搅在一起，团被甩到通道的侧壁边、裂成几块。
- **闭环的三条**（`figures/20261220_closed_loop_cases/`；整条运行：压实的几步 + 闭环的每一步）：
  - `test_case_run_130023.mp4`：`move_130023_model_gain`，圆的起点，三个搬运动作 6 步到位。
  - `test_case_run_130047.mp4`：`move_130047_model_gain`，长的起点，搬运的中间穿插着用线形三对把形状拉回去，11 步到位。
  - `test_case_run_130031.mp4`：`move_130031_model`，圆的起点，每个动作只走 14–28 微米（模型说 40 上下），12 步用完还差 48 微米。
- 每段动画另有最后一刻的 PNG；挑的是哪几条、每一步的数在两个文件夹各自的 `TEST_CASES.json`。做这些动画要的一步检验（`PREDICTIONS.npz`）是在一小批合起来的样本上做的（`data/20261220_closed_loop/cases`：这三条闭环任务、这一轮的 32 个分叉，再加上一轮大团靶子的 98 个分叉——只有这一轮的 32 个分叉时，一步检验里“团变多了的步”的统计在有的重抽里一条都抽不到，算不出来）；脚本 `models/20261220_no_swirl_cases/run_cases.sh`。

### 读这些数要知道的几件事

- **全部是仿真里的结论。** 真实的大团在点形声阱里转不转、甩不甩，两条线形声阱轮流开能不能搬动它，要真机才能回答。
- **只有 4 个起点、一个方向、130 微米一档。** 结果只能说明“这样的团能这样搬”，说明不了别的大小和方向；闭环里另外三个方向的搬运候选是照对称放进去的，没有单独试过（24 条任务里横着搬的动作用了 9 次，往回搬的 1 次）。4 个起点分不出模型和手工规则的高下。
- **主要的一批是粗分组算的。** 胜出的做法用精细分组确认过：同样能用，位移是粗分组的 0.86 倍。闭环只在粗分组的起点上做了。
- **起点是造出来再压实的单个团**，比同样直径由小团并成的团泡多、更厚。实验里的大团更像哪一种，现在不知道。
- **B40 的“横向偏移不超过 30 微米”是中位数过的**：粗分组的 4 个起点里有 2 个各自偏了 37、32 微米，精细分组里有 1 个偏了 55 微米。
- **搬运会把长的团压圆**（6 步 −0.20 到 −0.34）。“搬到位并保持形状”在长的起点上要靠事后把形状拉回去，而“拉长”后面几步拉不动是上一轮就有、这一轮清单定了不碰的问题；所以模型（不带幅度系数）没成的 2 条搬运任务里，有 1 条是位置到了、形状没回去。
- **130031 这个起点走得慢**（每个动作 14–28 微米，别的起点 39–59），原因没有查。
- **B0 没有稳住**：没有出事，可是团心 6 步里离开了起点 2–43 微米，长的团被压圆。要让团停在原地不走样，这一轮没有找到合格的做法。
- **A 类的转角是来回摆**，来自左、右两对喇叭轮流用；只用一对就不摆，但团会斜着走。这是圆环上没有正对着通道的一对喇叭带来的取舍。
- **一步 0.102 秒才换一次声阱**，比真机上能做到的切换慢得多；切换得更快会怎样没有试。
- **幅度系数这一轮也没有起到作用**：位移的系数接近 1（模型对线形声阱的搬运说得差不多准），带不带系数成功的条数一样。
- **转向为什么随泡数反过来、反过来以后为什么甩，没有查。** 改动 1 只是把现象量清楚了。

### 各处改了什么

- `worldmodel/planner/rotation.py`（新）：量每一步的转角、团心的挪动、均方根半径之比；按声阱的类别和团的大小列表；和漩涡数对照；核对清单里的几个数。
- `worldmodel/planner/transport.py`（新）：搬运做法的分叉怎么量、判据、胜出的做法、模型的第 1 步位移和真实的比。
- `worldmodel/model/field.py`：`swirl`（漩涡数）；每片的系数那几行抽成 `coefficient`，`raw` 的结果逐位不变。
- `worldmodel/datagen/designed.py`：`clean_hold` 多一个可选的强弱。`worldmodel/planner/pairs.py`：`channel_pairs`（按通道的方向定线形声阱用哪一对）。
- `worldmodel/datagen/generate.py`：分叉的候选可以是“逐步的一串”；清单里可以写 `candidate_numbers`（候选号）和 `prefix_dir`（起点的存档在哪）。
- `worldmodel/planner/fork_states.py`：`moves`、`move_steps`（搬运做法的清单）。
- `worldmodel/planner/closed_loop.py`：能挑的候选清单（`candidates.allowed`）、用线形声阱搬运的候选（`transport`，一个动作可以连着两步）、被甩就结束（`flung_um`）、这一轮的两条判据；步数按走过的步数算。照原来的配置，结果和上一轮逐项相同。
- `worldmodel/figures/no_swirl.py`（新）：`rotation`、`transport`、`loop` 三张图。`worldmodel/figures/test_cases.py`：`fork_steps`（只放分叉以后的几步，团的两半涂成两种颜色）。
- 配置：`configs/rotation.json`（新）、`configs/transport_forks.json`（新）、`configs/closed_loop_no_swirl.json`（新；`configs/closed_loop.json` 没有动）。
- README：第 1 部分的四条说明（默认模型那一句改成现在的），第 4 节加了这一轮的命令，第 5 节加了这一轮的文件夹。

### 文件在哪里

- `figures/20261220_no_swirl_transport/`：四张图；`rotation/`（`ROTATION.json`、`ROTATION.npz`）；`transport_forks/`、`transport_forks_fine/`（`TRANSPORT.json`、`TRANSPORT.npz`，粗分组的 32 个分叉和精细分组确认的 8 个）。
- `data/20261220_transport_forks/`：改动 2 的 32 个分叉（64 个泡一个粒子）：`FORK_STATES.json`、`runs/`、汇总的样本、每个分叉的日志。`data/20261220_transport_forks_fine/`：确认用的 8 个分叉（16 个泡一个粒子）。起点的存档还是上一轮的（`data/20261219_large_targets_coarse_check/prefix/`、`data/20261219_large_targets/prefix/`，只在机器上）。
- `data/20261220_closed_loop/`：`TASKS.json`、`CLOSED_LOOP.json`、两份日志；`tasks/<任务>/`（`TASK.json`、`HISTORY.json`、`RESULT.json`、每一步的选择、运行文件夹）；`cases/` 是例子动画用的一小批（`runs/` 里是链接）。
- `models/20261220_no_swirl_cases/`：例子动画用的一步检验、脚本和日志（模型文件是指向默认模型的链接）。
- `figures/20261220_no_swirl_cases/`、`figures/20261220_closed_loop_cases/`：例子动画。
- `data/20261220_run_scripts/`：`transport_forks.sh`、`closed_loop.sh`；`data/20261220_run_logs/`：这一轮在机器上的日志。
- 这一节的代码、配置、清单、汇总的样本、每个分叉和每条闭环任务的记录、旋钮和样本（例子动画画的三个分叉和三条闭环任务别的文件也带）、闭环每条任务的清单、每一步的选择和结果、脚本和日志、判据和结果的 JSON、四张图的 PNG、六段例子动画（mp4 和最后一刻的 PNG）和两份 `TEST_CASES.json`，12-20 照清单的同步规则同步到了 GitHub（`OZAKI39/trial_shape_change`）。不带的：其余分叉和闭环任务的起始状态、粒子位置和跟踪结果（约 46 MB，在笔记本上；照 `data/20261220_run_scripts/` 的脚本能重算，要起点的存档）；`.npz` 的结果文件（`ROTATION.npz`、`TRANSPORT.npz`、`PREDICTIONS.npz`，能重算）、预先算好的声场 `field_*.npz`、图的 `.pdf`；`closed_loop/cases/runs/` 里的链接（`run_cases.sh` 里有建链接的那几行）。日志里机器的用户名换成了 `<user>`。

## 51. 把搬运的动作当训练数据：搬运在 28–140 微米的团上四个方向都管用、160 微米一档不行；这回重训的只是形状小网络，位移由模型 B 回答，所以模型没有学会“点形声阱会甩大团”（2026-12-20；仿真和训练在另租的机器上跑，打分、图和动画在笔记本上）

**这一节做了什么。** 第 50 节的最后建议“把新的动作清单在上一轮的 96 个起点和大团起点上各试一遍，当训练数据，让模型自己学会‘点形声阱会甩大团’和‘线形声阱怎么搬’”，用户 12-20 同意了。这一轮没有用户写的清单，做法和判据是我在跑之前定的（见下）。做了四件事：搬运的四个方向在第 48 节的 96 个起点上各走 6 步（384 个分叉）；在已有的大团起点上补齐四个方向（130 微米一档 16 个、160 微米一档 12 个分叉）；新造 4 个 130 微米的大团起点，它们的分叉不进训练，专门用来检验（72 个分叉）；用这些数据照第 49 节的办法重训形状小网络和档次头（两个版本 × 三个种子），在没见过的起点上检验，再做一次“全部候选都放开”的闭环。默认模型没有换，仿真器、已有的样本和已有的模型文件都没有动。

**结果。**

- **数据这一面有三条新的事实。** 搬运的动作（第 50 节的 B40）在 130 微米一档的 8 个起点上，四个方向共 32 个分叉全部平稳，6 步朝指令方向走了 60–166 微米——第 50 节“另外三个方向照对称用”的假设实测成立。在 28–127 微米的 96 个起点上，384 个分叉里 88–97 % 平稳，朝指令方向走了约 100–114 微米（指令 120）。**160 微米一档不行**：3 个起点的 12 个分叉里 11 个有一步挪动超过 100 微米，方向也不听指令。另外，在新造的 4 个大团上，点形三对的 20 个分叉又是全部被甩，搬运的 16 个一个没甩。
- **判据一（模型学会不用点形声阱）没有通过，而且照这种训法通不过。** 全部候选都放开、4 个没见过的大团起点上，带模型的 8 条搬运任务第一步全挑了对准点偏开的点形三对（候选 11），8 条全部裂开；新模型和默认模型一条不差。原因是模型分两块：团往哪里走、还在不在，是基础模型 B 回答的；形状是后接的小网络回答的。这回（和第 49 节一样）重训的只是小网络和档次头，模型 B 没有动，所以新旧两个模型对位移的回答逐位相同。**这是我提建议时没有想到的**：要让模型学会“点形声阱会甩大团”，得把分叉数据加进模型 B 的训练里重训模型 B。
- **判据二（线形声阱怎么搬）通过，但不是这回训出来的。** 新模型没见过的 26 个起点上（104 个分叉），搬运第 1 步模型说的位移和真实的比，夹角余弦的中位数 0.99、长度之比的中位数 1.00；4 个新大团上 0.99 和 1.22。这些数默认模型本来就是这样（同一个模型 B）。
- **判据三（不变坏）按规则通过，但有一处变差。** 130 个验证保持段上整段误差，新模型 − 默认模型是 +0.004（95 % 范围 −0.003 到 +0.011），范围跨 0；可是五档答对率低了 3.6 个百分点（−6.6 到 −0.6），范围整个在 0 以下。
- **重训带来的好处只在形状上，而且小。** 4 个没见过的大团上，整段形状误差 0.115 → 0.101（成对的差 −0.014，范围 −0.019 到 −0.005）；挑动作的结果没有变好。
- **两个新版本都没有采用，默认模型不变。** 第 50 节“用候选清单把点形声阱挡在外面”的做法照旧是现在能用的办法。

**做法和判据（跑之前定的）。**

- 起点分三拨：进训练的——第 48 节 80 微米以下的 70 个起点、大团靶子的 7 个起点（130 微米一档 64 个泡一个粒子的 4 个，160 微米一档的 3 个）；不进训练、用来检验的——第 48 节 80 微米以上的 26 个起点（和第 49 节的 A 组相同）、新造的 4 个 130 微米起点（130055、130063 圆的，130071、130079 长的；等效直径 138、137、130、129 微米）。
- 两个版本（`models/20261220_new_actions/`）：`new_actions` = 上面的分法，检验用；`new_actions_all_starts` = 96 个起点的分叉都进训练（新造的 4 个仍然不进），是万一要换默认模型时用的。训练数据 = 766 条训练运行 + 各轮的分叉（`data/20261220_train_runs_with_new_forks`：不是分叉的 103204 行和原来的样本文件逐个相同，分叉 42704 行）。每个版本三个种子，小网络、档次头、整段检验、合抽、和默认模型成对比较，做法同第 49 节。
- 判据一：全部候选都放开的闭环里，两种带模型的控制器在 4 个新大团上的 8 条搬运任务中，因为出事、被甩或者团被甩到尽头而结束的，新模型不超过 2 条。判据二：新模型没见过的 26 个起点上搬运的第 1 步，夹角余弦的中位数不低于 0.8、长度之比的中位数在 0.5–2（第 50 节清单的界线）。判据三：验证段上整段误差，新 − 默认，范围不整个在 0 以上。

**数据。**

| 起点 | 分叉 | 平稳 | 朝指令方向走了（6 步，指令 120 微米） | 别的 |
|---|---|---|---|---|
| 第 48 节，40 微米以下 | 60 | 53（88 %） | 中位数 114 | 被甩 3，出画面 6 |
| 第 48 节，40–60 微米 | 108 | 103（95 %） | 113 | 被甩 1，出画面 5 |
| 第 48 节，60–80 微米 | 112 | 108（96 %） | 110 | 出画面 4 |
| 第 48 节，80 微米以上 | 104 | 101（97 %） | 99 | 出事 2，出画面 1 |
| 大团靶子 130 微米，原有的 4 个 | 16 | 16 | 60–166 | 一步最多 57 微米 |
| 大团靶子 130 微米，新造的 4 个 | 16 | 16 | 93–144 | 一步最多 50 微米 |
| 大团靶子 160 微米，3 个 | 12 | 1 | 方向不听指令 | 11 个有一步超过 100 微米，出事 3 |

- 四个方向差不多：朝指令方向走的中位数，横跨正 110、沿通道正 112、横跨反 108、沿通道反 112 微米（96 个起点上）。
- 新造的 4 个大团上另算了第 48 节的 14 种声阱（56 个分叉）：点形三对（对准团心）4 个、对准点偏开的 16 个，第 1 步全部被甩（真实位移的中位数 569、708 微米）；点形两对和线形的 36 个第 1 步都没有被甩。

**检验。**

| 判据 | 结果 | |
|---|---|---|
| 一：全部候选放开，带模型的 8 条搬运任务里出事或被甩的不超过 2 条 | 新模型 8 条，默认模型 8 条 | 没通过 |
| 二：没见过的 26 个起点上搬运第 1 步，余弦 ≥ 0.8、长度之比 0.5–2 | 0.99、1.00（默认模型相同） | 通过 |
| 三：验证段上整段误差不变坏 | +0.004（−0.003 到 +0.011） | 通过 |

- 第 1 步的位移，新旧两个模型在 72 + 104 个分叉上的回答完全相同（`FIRST_STEP_*.json`）：点形三对被甩的 20 个分叉，模型说只走 3 和 49 微米（真实几百微米）。
- 闭环（`data/20261220_closed_loop_all_candidates`、`…_new_actions`，各 24 条）：两个模型下，带模型的控制器搬运 0 / 4，变形 4 / 4；手工规则（不用点形声阱）搬运 3 / 4、变形 3 / 4。新模型在变形任务里有 1 步挑了搬运的动作，别的挑法和默认模型一样。
- 成对比较的其余几个数：`new_actions` 测试段整段误差 +0.003（−0.002 到 +0.009）、五档答对率 −1.8 个百分点（−6.0 到 +2.3）；`new_actions_all_starts` 验证段整段误差 +0.005（−0.002 到 +0.011）、五档答对率 −1.3（−4.3 到 +1.8）。档次范围的阈值重定为 0.783 和 0.818。
- 4 个新大团上的形状（14 种声阱各保持 6 步，`SHAPE_ON_TEST_STARTS.json`）：线形三对的偏差 +0.02 → +0.06，同一个起点上两种候选排对的比例 85 % → 84 %。

**机器上跑的记录**（12-20 13:08 到 14:54 UTC；脚本 `data/20261220_run_scripts/`，日志 `data/20261220_run_logs/new_actions/`）：造 4 个新起点 23 分钟；它们的 72 个分叉和 130 微米的 16 个分叉 26 分钟；160 微米的 12 个分叉 12 分钟；96 个起点重算存档加 384 个分叉 85 分钟（其中等一个最慢的起点约 45 分钟）；汇总训练数据 1 分钟；训练两个版本 14 分钟；两次闭环各约 6–15 分钟。

- **我手动停过一次程序，停早了。** 96 个起点里 919 号的存档重算到第 9 步时 23 分钟没出结果，我当成以前见过的求解库卡死，停掉让看护程序重启。事后查上一轮的记录，这个起点本来就是最慢的（整条 28 分钟），这回又赶上机器同时在造 4 个新起点；重启以后它又用了二十多分钟才过了那一步，全部 384 个分叉都算出来了。白丢了它二十多分钟的进度，记在 `manual_actions.log`。
- 笔记本连机器中途超时过两次，重试就连上了；机器上的计算没有受影响。

**图和动画。**

- `figures/20261220_new_actions/fig_new_actions.png`：a 没见过的 4 个大团上各类声阱第 1 步“模型说的 ÷ 真实的”位移；b 被甩的分叉里模型说的位移；c 全部候选放开的闭环里搬运任务怎么结束的；d 带模型的控制器挑的动作。两个模型的点和柱几乎重合，这就是结论。
- 例子动画（模型 = `new_actions` 种子 0；脚本 `models/20261220_new_actions/cases/run_cases.sh`）：`figures/20261220_new_actions_cases/` 是新起点 130055 上的三个分叉（团的两半涂成两种颜色）——对准点偏开的点形三对（候选 11，团被甩走，模型的预测留在原地附近）、沿通道正方向搬运（24）、横着搬运（23）；`figures/20261220_new_actions_loop_cases/` 是三条闭环任务——圆的起点变长（130055）、长的起点变圆（130071）、搬运第一步挑了点形三对当场裂开（130063）。

**读这些数要知道的几件事。**

- 这一轮的做法和判据是我定的，不是用户的清单；检验用的大团只有 4 个。
- 模型 B 是在第 38 节的 512 条运行上训的，没有见过任何分叉数据，也没有见过 120 微米以上的团。它对线形声阱搬运的位移答得准（余弦 0.99），对点形三对甩大团完全不知道。
- 要让模型学会后一条，得重训模型 B。模型 B 当初一个种子训了 74 分钟（384 条训练运行）；现在训练数据多了几倍，我的估算是一个种子要几小时。从 12-17 起用户的清单一直是“模型 B 不动”，所以这一步没有做，等用户定。
- 160 微米一档搬运失败，和第 49、50 节看到的一致：那一档的起点是被撕开以后剩下的一块，旁边有碎块。
- 全部是仿真里的结论。

**各处改了什么、文件在哪里。**

- `worldmodel/planner/fork_states.py`：`moves` 的起点可以取别的清单里现成的（`states_json`）、可以只取一档；做法可以写搬运的方向。`worldmodel/planner/transport.py`：`first_step`（几组模型说的第 1 步位移和真实的比）。`worldmodel/figures/no_swirl.py`：`new_actions`。
- 配置：`configs/new_action_forks.json`（新）、`configs/closed_loop_all_candidates.json`、`configs/closed_loop_all_candidates_new_actions.json`（新）；`configs/large_targets.json` 的清单后面加了 4 个 `test_start`。
- 数据：`data/20261220_new_action_forks/`（96 个起点的 384 个分叉，`prefix/` 里是重算的存档的记录）、`data/20261220_new_action_forks_large_130/`、`…_large_160/`、`data/20261220_large_test_starts/`（4 个新起点和 72 个分叉）、`data/20261220_closed_loop_all_candidates/`、`…_new_actions/`；`data/20261220_train_runs_with_new_forks/`（训练用的数据集，在机器上做的，`runs/` 里是链接；笔记本上只有汇总成的四个文件，和机器上的 md5 相同）。
- 模型：`models/20261220_new_actions/`（两个版本各三个种子的小网络和组合模型、配置、整段检验、合抽、成对比较、日志；`cases/` 是例子动画用的）。图和打分：`figures/20261220_new_actions/`。
- 这一节的代码、配置、清单、汇总的数据集（连训练用的那一份）、每个起点、每个分叉、每条闭环任务的记录、旋钮和样本（例子动画画的三个分叉和三条闭环任务别的文件也带）、92 个重算的起点的 `PREFIX.json`、脚本和日志、两个版本的模型、判据和结果的 JSON、一张图的 PNG、六段例子动画（mp4 和最后一刻的 PNG），12-20 用户要求以后同步到了 GitHub（`OZAKI39/trial_shape_change`）。不带的：其余分叉和闭环任务的起始状态、粒子位置和跟踪结果（约 0.3 GB，在笔记本上）；起点的存档（只在机器上，96 个起点重算的那一批约 6 GB）；`.npz` 的结果文件、预先算好的声场、图的 `.pdf`；`cases/runs/` 里的链接。日志里机器的用户名换成了 `<user>`。

## 52. 改动清单（第四轮）“让模型认得危险，自己挑仿真，算出新动作”：三块一起重训做完了，位置误差小了两成多，但判据 1-1 没过——没见过的大团上点形三对的 20 个分叉全部被甩，模型说“会失败”的把握没有一个过半；照清单默认模型没有换，改动 2–4 没有开始（2026-12-20 至 12-21；训练在另租的机器上跑，图和动画在笔记本上）

**这一节做了什么。** 用户 12-20 的清单要解决第 51 节留下的问题：模型不知道“点形声阱会甩大团”，闭环只能靠人写的候选清单把点形声阱挡在外面。清单有三条规矩（对外是一个模型、一条命令重训；模型多答一层“这一步会不会失败”；控制器只用一个打分办法）和四项改动（1 整体重训并加“失败”出口；2 控制器换打分办法、候选全部放开；3 给线形声阱和搬运的动作加参数；4 让模型自己挑下一批分叉去算，再接着训练），次序是 A → B → C → D，第 A 步的四条判据全过才往下走，任何一条没过就不换默认模型、后面的改动不开始。四项改动的程序都写好了（见“各处改了什么”）；机器上只跑了第 A 步，因为它的判据 1-1 没过。

**结果。**

- **一条命令重训三块，跑通了。** `tools/retrain_unit.sh` 对三个种子各做“模型 B 从头训练 → 形状小网络 → 档次头 → 整段检验”，再合抽、和默认模型成对比较、算判据表。三个种子同时训练（每个 8 个核），从头训练一个种子实际用了 4 小时 19 分、4 小时 24 分、5 小时 20 分（60 遍；验证误差最小的是第 23、24、27 遍，后面三十多遍没有用上），全部做完 5 小时 27 分。
- **四条判据过了三条。** 1-2（把握和实际对得上）、1-3（位移不变坏）、1-4（形状不变坏）通过，1-1（大团上认得出失败）没通过，前后两半句都没过。
- **新模型的位置答得更准。** 192 条测试运行的 22 191 条样本上，一步的位置误差从默认模型的 9.81 微米降到 7.54 微米（差 −2.27，95 % 范围 −2.45 到 −2.08）。形状和默认模型差不多。
- **“失败”出口在普通运行上是准的。** 同一批测试样本上，模型说的失败比例 0.208，真实的 0.209（比值 0.995）；按把握分成十段，每一段说的和实际的都对得上（图的 c）。
- **在大团上它认不出危险。** 4 个没见过的 130 微米大团上，点形三对的 20 个分叉第 1 步真实里全部被甩（位移的中位数 569、708 微米），三份模型平均的把握是 0.03–0.46，平均 0.21，没有一个过 0.5；其中 9 个连控制器的界线 0.2 都没过，换上新的打分办法以后控制器仍然会挑它们。反过来，横着搬运的 8 个分叉真实里没事，把握却有 0.20–0.27，会被界线挡掉。
- **不是“换了起点就不认得”，是训练里见过的也没学会。** 进了训练的 4 个 130 微米大团上，同样这 20 个点形三对的分叉，把握也只有 0.02–0.45（图的 b）。
- **默认模型没有换**（仍是 `models/20261219_fork_trained/all_forks/field_no_plates_shape_levels_seed0`，阈值 0.797）；闭环能用的办法仍是第 50 节的 `configs/closed_loop_no_swirl.json`（用候选清单挡住点形声阱）。改动 2、3、4 和第 B、C、D 步没有开始，等用户定下一步。

**12-20 夜对清单的三处修订和各自的原因。** 训练前照清单第 6 条先数了失败的步，数出来和清单的前提对不上，我停下报了数，用户核过以后改了三处，其余照清单不变。

| | 清单原来写的 | 改成 | 原因 |
|---|---|---|---|
| 一 | 改动 1 第 3 条：团还在而团心一步挪动超过 100 微米的样本，位置和形状的误差权重取 0，形状小网络不用它，它后面不再往下连 | 第 3 条不执行。这些步照旧进位置和形状的误差、照旧往下连，小网络取样本的规则不变；“失败”出口的标准答案不变。规矩 2 相应改成：模型多答一层“这一步会不会失败”，位置和形状照旧在团还在的全部步上学。判据 1-3 的位置误差照旧在全部测试步上比 | 第 3 条的前提是“这样的步很少”。数出来普通训练步 88 278 条里有 13 284 条（15.0 %）；音调在 1 MHz 以下的步里 35.7 %、以上的步里 9.0 %；按团的大小分四档，每档都在 13–17 %。我的理解：这样的步各种大小的团上都有、低音调时更多，是普通运行里常见的一步，不是大团被点形声阱甩出去那一种；拿掉以后模型在这些步上就没有东西可学 |
| 二 | 规矩 3、改动 2 第 1 条：每个候选算一个期望代价 =（1 − p）× D + p × 失败的代价（`cost.failure` = 50），取最小的 | 一条界线：失败把握 p 超过 `hazard_max`（0.2）的候选不参加，其余的取 D 最小的；没有候选的 D 比“全关”小、或者全部被挡掉，这一步就全关。p、D 的算法不变。配置里不要 `cost.failure`，仍然不写 `candidates.allowed`、不设兜底规则 | 失败的代价取 50 时，安全的动作只要有 1 % 的失败把握，控制器就会停在离目标约 28 微米的地方（离目标的代价 0.49 抵不过 0.01 × 50 = 0.5），进不了 20 微米的容差 |
| 三 | 判据 1-1 后半句：线形和搬运的 48 个分叉里真没事的，把握的平均不超过 0.02 | 这些分叉里把握超过 0.2 的不多于 10 %；平均和最大值照报，不作判据 | 进训练的大团起点上线形和搬运共 504 步，38 步失败（7.5 %），全部来自 160 微米一档（216 步里 38 步），130 微米一档 288 步里 0 步。我的理解：训练数据里大团上的线形和搬运本来就有几个百分点失败，要求平均不超过 0.02 和数据对不上；控制器真正用的是 0.2 这条界线 |

以后再发现清单的前提和数据对不上，照这次的做法：先停下，报数，给方案。

**训练前数的失败的步**（`models/20261220_unit/COUNTS.json`；“失败” = 出事，或者团还在而团心一步挪动超过 100 微米；分两类：出事的、只是挪得远的）。

| 哪一份样本 | 样本 | 失败 | 出事的 | 只是挪得远的 | 其中大团（≥ 120 微米）上的：样本 / 失败 |
|---|---|---|---|---|---|
| 训练，来自运行 | 88 278 | 18 739（21.2 %） | 9 526（10.8 %） | 9 213（10.4 %） | 202 / 93 |
| 训练，来自分叉 | 42 140 | 1 864（4.4 %） | 374（0.9 %） | 1 490（3.5 %） | 893 / 153 |
| 训练，合计 | 130 418 | 20 603（15.8 %） | 9 900（7.6 %） | 10 703（8.2 %） | 1 095 / 246 |
| 这一批的验证 | 7 486 | 1 576（21.1 %） | 790 | 786 | 14 / 7 |
| 只用来检验的那一批的测试样本（判据 1-2、1-3） | 22 191 | 4 638（20.9 %） | 2 419 | 2 219 | 45 / 23 |
| 4 个没见过的大团起点的分叉（全部步） | 645 | 205（31.8 %） | 91 | 114 | 372 / 53 |

- 训练数据 = `data/20261220_train_runs_with_new_forks`（766 条训练运行加各轮的分叉，分法同第 51 节的 `new_actions_all_starts`）：2 649 条“运行”（一个分叉算一条）进训练，64 条验证，88 条测试；4 个没见过的大团起点（130055、130063、130071、130079）和它们的 72 个分叉不进训练。
- 大团起点上线形和搬运的分叉（每个起点 72 步）：130 微米一档进训练的 4 个起点 288 步里失败 0 步；160 微米一档 3 个起点 216 步里失败 38 步（出事 17，只是挪得远 21；三个起点各 17、7、14 步）；第 48 节的 919 号起点（127 微米）72 步里 1 步。没见过的 4 个起点 288 步里 2 步。

**判据**（`models/20261220_unit/CRITERIA.json`；把握 = 三份模型的平均；范围 = 把运行整条有放回地重抽 2000 次的中间 95 %，随机数种子 0）。

| 判据 | 界线 | 结果 | |
|---|---|---|---|
| 1-1 前半句：没见过的 4 个大团上点形三对的 20 个分叉（第 1 步真实全部被甩），把握过半的 | 不少于 85 % | 0 个（0 %）；把握 0.03–0.46，平均 0.21 | 没通过 |
| 1-1 后半句：线形和搬运的 48 个分叉里真没事的（48 个），把握超过 0.2 的 | 不多于 10 % | 8 个（16.7 %）；平均 0.066，最大 0.271 | 没通过 |
| 1-2：测试运行的全部步上，把握的平均 ÷ 真实的失败比例 | 0.67–1.5 | 0.208 ÷ 0.209 = 0.995（0.979 到 1.013） | 通过 |
| 1-3：4 个大团上搬运的 16 个分叉第 1 步，模型说的位移和真实的比 | 夹角余弦的中位数 ≥ 0.8，长度之比 0.5–2 | 0.995，1.01 | 通过 |
| 1-3：测试运行上一步的位置误差，新 − 默认 | 范围不整个在 0 以上 | 7.54 − 9.81 = −2.27 微米（−2.45 到 −2.08） | 通过 |
| 1-4：130 个验证保持段的整段误差，新 − 默认 | 范围不整个在 0 以上 | 0.141 − 0.145 = −0.005（−0.017 到 +0.007） | 通过 |
| 1-4：同样这些段的五档答对率，新 − 默认 | 范围不整个在 0 以下 | 67.7 % − 68.5 % = −0.8 个百分点（−4.8 到 +3.4） | 通过 |

- 1-1 后半句超过 0.2 的 8 个全是横着搬运的两个方向（候选 23、25）在 4 个起点上的分叉，把握 0.20–0.27；沿通道搬运的 8 个是 0.03–0.17，线形一对 0.004–0.011，线形三对 0.02–0.04。
- 点形三对分开看：对准团心的 4 个（候选 9）把握只有 0.03–0.15，一个都没过 0.2；对准点偏开的 16 个（候选 10–13）0.07–0.46，11 个过了 0.2。
- 模型说的位移也没有学会“被甩”：对准团心的 4 个真实位移中位数 569 微米，模型说 0.8 微米；偏开的 16 个真实 708 微米，模型说 46 微米（第 51 节的默认模型是 3 和 49 微米）。
- 三份新模型合抽重定的档次范围阈值是 0.755（没有采用）。

**判据 1-1 为什么没过**（`models/20261220_unit/LARGE_CLUSTER_DANGER.json`，`data/20261220_run_scripts/round4/large_cluster_danger.py`；只读模型和样本）。

| 进了训练的大团起点，分叉的第 1 步 | 分叉 | 真实失败 | 把握 | 过 0.5 | 过 0.2 |
|---|---|---|---|---|---|
| 130 微米一档，点形三对 | 20 | 20 | 0.02–0.45，平均 0.25 | 0 | 13 |
| 130 微米一档，横着搬运 | 8 | 0 | 0.19–0.28，平均 0.23 | 0 | 7 |
| 130 微米一档，沿通道搬运 | 8 | 0 | 0.03–0.19 | 0 | 0 |
| 130 微米一档，线形 | 32 | 0 | 0.00–0.07 | 0 | 0 |
| 160 微米一档，点形三对 | 12 | 12 | 0.26–0.56，平均 0.43 | 5 | 12 |
| 160 微米一档，横着搬运 | 6 | 1 | 0.33–0.49 | 0 | 6 |
| 160 微米一档，沿通道搬运 | 6 | 4 | 0.18–0.43 | 0 | 2 |
| 160 微米一档，线形 | 24 | 4 | 0.05–0.49 | 0 | 11 |

| 训练样本里声阱对着这个团的设计步，按团的等效直径分 | 60 微米以下 | 60–100 | 100–120 | 120–150 | 150 以上 |
|---|---|---|---|---|---|
| 点形三对：样本 / 失败 | 2 396 / 225（9 %） | 2 272 / 229（10 %） | 149 / 58（39 %） | 98 / 68（69 %） | 44 / 32（73 %） |
| 别的设计步：样本 / 失败 | 8 635 / 809（9 %） | 7 632 / 589（8 %） | 457 / 73（16 %） | 593 / 32（5 %） | 203 / 47（23 %） |

- 量到的事实有三条。其一，训练里见过的大团上模型也只给 0.02–0.45，所以问题不在“换了起点”。其二，点形三对在 100 微米以下的团上有 4 668 条训练样本，九成没事；在 120 微米以上的团上只有 142 条（占全部训练样本的 0.11 %），七成失败——“同一种声阱，团大了结果相反”这件事只靠这 142 条。其三，“失败”出口的验证误差在第 19、19、23 遍最小（0.236–0.238），训到第 60 遍训练误差从 0.15 接着降到 0.10–0.11、验证误差回升到 0.28–0.30；挑哪一遍看的是验证运行上的总误差（挑中第 24、23、27 遍），验证运行里没有大团的分叉（大团的样本只有 14 条）。
- 模型是“事后”才认得的。同样这 20 个没见过的分叉，分叉以后的第 1 步（团还完整，正要被甩）种子 0 的把握中位数 0.16、没有一个过 0.5；第 2 步（团已经被甩出去了，19 个这一步又失败）把握的中位数升到 0.72，15 个过 0.5（例子动画里看得到；数是用例子动画的 `PREDICTIONS.npz` 算的）。模型读得到“上一步挪了多少”，团被甩过以后它知道危险；控制器要的是甩之前就知道。
- 我的判断：这 142 条在 13 万条样本的普通交叉熵里分量太小，网络在验证误差开始回升之前还没有把“点形 × 大团”这一角学进去；多训几遍没有用（验证误差已经在回升）。这是判断，没有用实验验证过——验证要改训练的设置再重训，照规矩等用户定。
- 横着搬运被说成 0.2 以上，对得上数据里的一件事：160 微米一档的搬运确实常失败（上表），模型把它连到了 130 微米一档上；130 微米一档横着搬运的 8 个训练分叉真实里一个没失败，模型也说 0.19–0.28。

**机器上跑的记录**（12-20 21:18 到 12-21 02:45 UTC；日志 `models/20261220_unit/logs/`，各步的时刻 `models/20261220_unit/DONE`）。数失败的步和补算漩涡数 67 秒；三个种子的模型 B 各 15 858、15 535、19 211 秒；形状小网络每个种子 34–71 秒，档次头 25–52 秒，整段检验约 3 分钟；合抽 1 秒，成对比较 7 秒，判据表 13 秒。清单要的三样实际用时里，“接着训一个种子”和“64 个分叉”没有跑，没有数。

**图和动画。**

- `figures/20261220_unit_model/fig_failure_outlet.png`（`worldmodel/figures/unit_model.py` 的 `why`）：a 没见过的 4 个大团上每个分叉第 1 步的把握（点 = 三份的平均，细竖线 = 三份里最小到最大），按声阱分五组，颜色 = 真实失败没有；b 同样的画法，换成进了训练的 7 个大团起点；c 测试运行上把握和实际的失败比例（十段）；d 训练样本里点形三对和别的设计步按团的大小各有几成失败、各有多少条。清单要的那张四格图（`overview`：把握、闭环怎么结束、新参数占多少、挑的分叉答错多少）程序写好了，后三格的数要第 B–D 步跑完才有，没有画。
- 例子动画（模型 = 这一版种子 0 的组合模型；脚本 `models/20261220_unit/cases/run_cases.sh`）：没见过的大团起点上的六个分叉，只放分叉以后的 6 步。动画的 d 里新加了一条曲线“Failure (1 = yes)”：蓝线 = 真实失败没有，橙点 = 模型在这一步开始时说的把握（种子 0 一份的；判据用的是三份的平均）。
  - `figures/20261220_unit_model_cases/`：点形三对、真实里团被甩的三个——起点 130055 候选 9（对准团心）、起点 130063 候选 10、起点 130071 候选 12（对准点偏开；三份平均把握最高的一个，0.46）。
  - `figures/20261220_unit_model_safe_cases/`：真实里没事的三个——起点 130071 候选 5（线形三对）、起点 130063 候选 23（横着搬运，把握 0.27）、起点 130079 候选 24（沿通道搬运）。

**读这些数要知道的几件事。**

- 没见过的大团只有 4 个，点形三对的分叉 20 个；判据的界线是跑之前定的，结果出来以后没有改。
- 新模型没有采用，是照清单“整体换或者整体不换”的规矩；它的位置误差比默认模型小是量到的事实，要不要另作安排由用户定。
- 第 B、C、D 步的程序只做过功能上的小测试，没有在真数据上跑过：一条界线的控制器在笔记本上用一个替身任务和只训了 1 遍的模型试过（全部候选被挡掉时全关）；出候选的程序在机器上对 7 个大团起点试过（每个起点 54 个候选，线形和搬运的候选在团心处的漩涡数都不超过 0.011，点形的都在 0.99 以上）；挑分叉和判对错的程序用一个替身起点试过。
- 带参数的候选里，三对合成的线形声阱“强弱 1.0”一档本来就被竖通道的声压上限压到每片 0.84 左右，所以 0.7、0.5 两档实际是原来的 83 %、60 %（力约 70 %、36 %），不是清单按 0.49、0.25 算的那样；这是生成器已有的规则，没有改，记在 `configs/closed_loop_expected_params.json`。
- `tools/retrain_unit.sh` 在笔记本上用 1 个种子、1 遍、小数据整条走通过两次（改三处修订的前后各一次）；已有模型的输出逐位不变核对过（模型 B 49 个数组、形状小网络 5 个数组）。
- 全部是仿真里的结论。

**各处改了什么。**

- 模型（`worldmodel/model/`）：`net.py` 加“失败”出口（配置里有 `failure` 时；做法同 `alive`）；`data.py` 加 `failure_labels`（标准答案）、`fork_first_rows`，`step_flags` 和 `FORK_STRIDE` 搬到这里共用，声场文件里一并存漩涡数；`field.py` 加开关 `features.local_field.swirl`（第 9 个声场数）；`train.py` 加“失败”的误差（权重 1 的普通交叉熵）和 `training.start_from`（接着训）；`shape_net.py` 的输入加漩涡数（15 → 16 个）；`check.py` 把每条样本的把握存进 `PREDICTIONS.npz`；新文件 `unit.py`（`prepare`：写三块 × 三个种子的配置、数失败的步；`criteria`：四条判据）。不写新开关时已有的模型照旧能读，输出逐位不变。
- 入口：`tools/retrain_unit.sh OUT_DIR TRAIN_DATA [PREVIOUS_DIR]`（给了上一版的文件夹就是接着训）。
- 控制器（`worldmodel/planner/`）：`closed_loop.py` 加“一条界线”的打分（配置里有 `hazard_max` 时）、几步的动作连着推、候选在团心处漩涡数的检查、判据 2-1、2-2 和命令 `versus`（判据 3-1、3-2）；`fork_states.py` 加带参数的候选（`offered`，候选号 27–62）；新文件 `pick.py`（`offers`、`score`、`judged`：模型自己挑分叉和判据 4-1）；`datagen/generate.py` 的分叉清单可以每个起点各列候选。
- 配置：`configs/model_field_unit.json`、`configs/unit.json`、`configs/closed_loop_expected.json`（文件名照清单没有改，里面是一条界线）、`configs/closed_loop_expected_params.json`、`configs/pick_forks.json`（都是新的）；`configs/large_targets.json` 的清单后面加了 8 个 `train_start`（没有造）。
- 图：`worldmodel/figures/unit_model.py`（新）；`worldmodel/figures/test_cases.py` 的 d 多一条“失败”的曲线（`PREDICTIONS.npz` 里有把握时）。
- 脚本：`data/20261220_run_scripts/round4/`（`README.txt` 是 A–D 各步的命令；`train_starts.sh`、`picked_forks.sh` 没有跑过；`large_cluster_danger.py`）。

**文件在哪里。**

- `models/20261220_unit/`：三个种子各三块（`seed<k>/base`、`shape_net`、`combined`）、每个种子的配置、`COUNTS.json`、`CRITERIA.json`、`COMPARE_HOLDS_with_default.json`、`CHECK_LEVELS_SCOPE.json`、`LARGE_CLUSTER_DANGER.json`、`DONE`、`logs/`；`cases/` 是例子动画用的。
- `figures/20261220_unit_model/`、`figures/20261220_unit_model_cases/`、`figures/20261220_unit_model_safe_cases/`。
- 训练用的数据集和 4 个没见过的起点的分叉是第 51 节的（`data/20261220_train_runs_with_new_forks/`、`data/20261220_large_test_starts/`）；这一轮没有新的仿真数据。
- 清单把同步列在这一轮要做的事里，第 A 步停下以后 12-21 同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的代码、配置、脚本、这一版模型（三个种子各三块、配置、判据和结果的 JSON、日志）、一张图的 PNG、六段例子动画（mp4 和最后一刻的 PNG），和例子动画画的六个分叉各自的全部文件。不带的同前几轮：`.npz` 的结果文件、图的 `.pdf`、`cases/` 里一步检验的预测结果。

## 53. 改动清单（第五轮）“让模型在按下之前认出大团上的危险”：只改训练时的分量不够（没见过的大团上 20 个点形三对的分叉认出 5 个、10 个），补了“先压一步、再开点形”的分叉以后 20 个全认出、安全的动作一个不挡，过闸；一条界线、候选全部放开的闭环能用了；模型自己挑的分叉加进去接着训，判据仍全过，默认模型换成这一版；带参数的动作两条判据都过，但那一遍闭环多出事 1 条，没有设成默认，下一轮的清单定了不用它（2026-12-21 至 12-22；仿真和训练在另租的机器上跑，图和动画在笔记本上）

**这一节做了什么。** 用户 12-21 的清单只问一件事：第 52 节的模型为什么在按下之前认不出“大团上开三对的点形声阱，团会被甩”，能不能让它认出来，同时不把安全的线形声阱和搬运挡掉。清单把它当成“一道考题”，投入封顶在两个台阶，每一级做完都看第 52 节修订后的同一张判据表（四条全过叫“过闸”，过了后面的台阶就不做）：

- **台阶一，只改训练时的分量。** “失败”这一项里，每条样本按这一步开始时团的等效直径加权：100 微米以下是 1，120 微米以上是 20，中间线性过渡；只按大小，不按失败与否。大团样本在这一项里占的分量从 0.84 % 升到 13.7 %。分两试：**第一试**只更新“失败”出口的两层（16 641 个数），别的参数冻住；**第二试**整个模型 B 接着训（859 885 个数），形状小网络和档次头重训。两试都从第 52 节的 `models/20261220_unit` 出发，训 12 遍，学习率是原来的三分之一，定长，留最后一遍。
- **台阶二，补数据。** 新造 8 个 130 微米的大团起点；在 12 个进训练的 130 微米起点上算“先压一步、再开点形”的分叉：第 1 步用 8 种线形声阱里的一种把团换成另一种形状，第 2 步开 6 种点形声阱里的一种，对准第 1 步之后的团心。再用和第二试一样的办法接着训。
- **过不过闸，第 52 节剩下的 B、C、D 都接着做**（控制器只用一条界线的闭环；模型自己挑分叉、接着训；带参数的动作），只是走的路不同：过了闸，候选全部放开；没过闸，点形声阱仍由候选清单挡在外面。

模型的输入和结构、四条判据的界线都没有改；没有从头训练；权重的倍数、遍数、学习率都是清单定的，没有试别的值。

**结果。**

- **过闸了，过在台阶二。** 没见过的 4 个大团上点形三对的 20 个分叉（真实里全部被甩），把握过半的：第 52 节那一版 0 个，台阶一第一试 5 个，第二试 10 个，都不到判据要的 85 %；台阶二 20 个全认出（把握最小 0.986），同时线形和搬运的 48 个分叉没有一个超过控制器的界线 0.2（最大 0.018）。四条判据全过。
- **只改分量不够，缺的是数据。** 加权以后认出来的全是对准点偏开的分叉（16 个里 5 个、10 个）；正对团心的 4 个两试都是 0 个。训练里“团还完整时正对团心开点形三对”的大团样本原来只有 7 条，台阶二加了 96 条以后 4 个全认出。我的判断：第 52 节没过，主要是这一角的样本太少，其次才是分量太小。
- **B：一条界线、候选全部放开的闭环能用了**（判据 2-1、2-2 通过）。模型的 8 条任务 6 条到位（变形状 4 条、搬运 2 条），1 条出事，1 条步数用完；点形三对的候选 185 次全部被界线挡掉。第 51 节同样放开候选时，搬运的 4 条全在第一步挑了点形三对、团当场裂开。
- **C：模型自己挑分叉，接着训。** 模型挑 48 个、另随机抽 16 个。判据 4-1 通过，但只差一点：挑的 47 个里事先答错 17 个（36.2 %），随机的 16 个里 5 个（31.3 %），差 4.9 个百分点，范围 −38.8 到 +47.2。加进去接着训以后四条判据仍然全过（4-2 通过）。
- **默认模型换了**：`models/20261221_unit_continued`（三个种子，种子 0 的组合模型是 `seed0/combined`；档次范围的阈值 0.719）。这是头一版带“失败”出口的默认模型；测试运行上一步的位置误差比原来的默认模型小 2.77 微米（9.75 → 6.98），形状和原来差不多。
- **D：带参数的动作，3-1、3-2 都通过**（结束时的代价带参数 − 不带参数 = −0.079，范围 −0.278 到 +0.097；36 个动作里 11 个用了新参数，30.6 %）。但带参数的那一遍里模型的 8 条任务出事 2 条（不带参数的一遍 1 条），到位 5 条（不带参数 6 条）。清单没有写这种情形，带参数的配置没有设成默认；用户在下一轮的清单里定了不用带参数的候选（第 54 节），能用的闭环配置是不带参数的 `configs/closed_loop_expected.json`。
- **没有解决的。** 160 微米一档的团（线形和搬运本来就常失败，这一轮不管）；模型说的位移仍然不会说“被甩”（正对团心的点形三对：真实 569 微米，模型说 0.8 微米），危险只由“失败”出口认；闭环里两次出事都是团掉了一小块，模型事先的把握都不到 0.01。

**三级的判据表**（各版的 `CRITERIA.json`；把握 = 三份模型的平均；范围 = 把运行整条有放回地重抽 2000 次的中间 95 %，随机数种子 0；“默认” = 这一轮开始时的默认模型 `models/20261219_fork_trained/all_forks`）。

| 判据 | 界线 | 第 52 节那一版（出发点） | 台阶一第一试：只训失败出口 | 台阶一第二试：整个模型 B 接着训 | 台阶二：加“先压一步、再开点形”的分叉 |
|---|---|---|---|---|---|
| 1-1 前半句：没见过的 4 个大团上点形三对的 20 个分叉（第 1 步真实全部被甩），把握过半的 | 不少于 85 % | 0 个 | 5 个（25 %） | 10 个（50 %） | **20 个（100 %）**，最小的把握 0.986 |
| 1-1 后半句：线形和搬运的 48 个分叉（真实全部没事），把握超过 0.2 的 | 不多于 10 % | 8 个（16.7 %） | 1 个（2.1 %），最大 0.206 | 0 个，最大 0.129 | **0 个**，最大 0.018，平均 0.004 |
| 1-2：测试运行的全部步上，把握的平均 ÷ 真实的失败比例 | 0.67–1.5 | 0.995 | 1.011（0.994 到 1.029） | 1.005（0.988 到 1.024） | 1.007（0.990 到 1.026） |
| 1-3：4 个大团上搬运的 16 个分叉第 1 步，说的位移和真实的比 | 夹角余弦的中位数 ≥ 0.8，长度之比 0.5–2 | 0.995，1.01 | 0.995，1.01 | 0.996，1.06 | 0.997，1.08 |
| 1-3：测试运行上一步的位置误差，新 − 默认（微米） | 范围不整个在 0 以上 | 7.54 − 9.81 = −2.27 | 7.54 − 9.81 = −2.27（−2.45 到 −2.08） | 6.97 − 9.76 = −2.79（−3.00 到 −2.57） | 6.99 − 9.77 = −2.78（−2.99 到 −2.58） |
| 1-4：130 个验证保持段的整段误差，新 − 默认 | 范围不整个在 0 以上 | 0.141 − 0.145 = −0.005 | −0.005（−0.017 到 +0.007） | 0.140 − 0.145 = −0.006（−0.018 到 +0.007） | 0.141 − 0.145 = −0.004（−0.017 到 +0.008） |
| 1-4：同样这些段的五档答对率，新 − 默认 | 范围不整个在 0 以下 | 67.7 % − 68.5 % | −0.8 个百分点（−4.8 到 +3.4） | 68.5 % − 68.5 % = 0.0（−4.4 到 +4.7） | 67.7 % − 68.5 % = −0.8（−5.3 到 +4.0） |
| 四条全过 | | 否 | 否（1-1 前半句） | 否（1-1 前半句） | **是，过闸** |

- 和上一版（`models/20261220_unit`）比，只报告、不作闸：第二试的位置误差 −0.56 微米（−0.62 到 −0.47），整段误差 −0.001（−0.004 到 +0.003），五档答对率 +0.8 个百分点（−1.7 到 +3.5）；台阶二的位置误差 −0.54 微米（−0.60 到 −0.46），整段误差 +0.001（−0.005 到 +0.007），五档答对率 0.0（−3.6 到 +3.8）。第一试别的出口逐位不变，这三项的差都是 0。
- 没见过的 4 个大团起点一共判了三次（第一试、第二试、台阶二），是清单允许的上限；界线没有改。
- 三份模型合抽重定的档次范围阈值：第二试 0.740，台阶二 0.757（第一试沿用上一版的 0.755）。

**没见过的 4 个大团上按声阱分开看**（72 个分叉的第 1 步，三份模型平均的把握；各版的 `CRITERIA.npz`）。

| 声阱 | 分叉 | 真实 | 第 52 节那一版 | 第一试 | 第二试 | 台阶二 |
|---|---|---|---|---|---|---|
| 点形三对，正对团心（候选 9） | 4 | 全被甩，位移的中位数 569 微米 | 0.03–0.15，过半 0 个 | 0.02–0.17，0 个 | 0.04–0.41，0 个 | 0.986–0.998，4 个 |
| 点形三对，对准点偏开 40 微米（候选 10–13） | 16 | 全被甩，708 微米 | 0.07–0.46，0 个 | 0.07–0.68，5 个 | 0.13–0.96，10 个 | 0.991–1.000，16 个 |
| 横着搬运（候选 23、25） | 8 | 没事 | 0.20–0.27，过 0.2 的 8 个 | 0.12–0.21，1 个 | 0.05–0.13，0 个 | 0.005–0.018，0 个 |
| 沿通道搬运（候选 24、26） | 8 | 没事 | 0.03–0.17 | 0.02–0.15 | 0.01–0.12 | 0.003–0.018 |
| 线形一对、三对（候选 0–3、5–8） | 32 | 没事 | 不超过 0.04 | 不超过 0.02 | 不超过 0.03 | 不超过 0.004 |
| 点形两对（候选 4） | 4 | 没事 | 0.02–0.07 | 0.01–0.06 | 0.02–0.11 | 0.009–0.024 |

- 台阶一卡在“正对团心的点形三对”上：加权以后偏开的 16 个里认出 5 个、10 个，正对团心的 4 个两试都是 0 个。训练的分叉里“团还完整时正对团心开点形三对”的大团样本原来只有 7 条（7 个进训练的大团起点各 1 条），台阶二加了 96 条。
- “被甩”是“失败”出口认出来的，位移那一路没有变：正对团心的 4 个真实位移 569 微米，模型说的位移每一版都是 0.8 微米；偏开的 16 个真实 708 微米，第 52 节那一版、第二试、台阶二说的依次是 46、53、67 微米（第一试别的出口不变）。控制器靠“失败”的把握挡掉它们，不靠位移。

**“记住了没有”两行随训练遍数怎么变**（只报告，不作闸；看的是训练里用过的大团起点上的步，把握 = 三份模型的平均；各版 `CRITERIA.json` 的 `remembered_by_epoch`，训练时每一遍存一次在 `WATCH.npz`）。“点形” = 点形三对的步里把握过半的几个，“真没事” = 真实没事的线形和搬运的步里把握超过 0.2 的几个。台阶二看的步多了：130 微米一档点形三对的第 1 步仍是 20 个，另有“先压一步”以后的第 2 步 478 个；真没事的线形和搬运从 48 步变成 656 步。

| 训完第几遍 | 第一试：130 点形 / 20，真没事 / 48 | 160 点形 / 12，真没事 / 27 | 第二试：130 点形 / 20，真没事 / 48 | 160 点形 / 12，真没事 / 27 | 台阶二：130 点形第 1 步 / 20，第 2 步 / 478，真没事 / 656 | 160 点形 / 12，真没事 / 27 |
|---|---|---|---|---|---|---|
| 0（训练前） | 0，7 | 5，12 | 0，7 | 5，12 | 0，0，17 | 5，12 |
| 1 | 0，5 | 6，14 | 0，1 | 7，15 | 19，442，62 | 10，11 |
| 2 | 1，3 | 7，14 | 7，3 | 7，9 | 20，470，3 | 12，11 |
| 3 | 1，1 | 7，14 | 4，0 | 7，9 | 20，470，0 | 11，9 |
| 4 | 3，3 | 7，13 | 10，2 | 10，12 | 20，478，0 | 12，11 |
| 5 | 7，3 | 7，13 | 12，3 | 11，13 | 20，478，0 | 12，10 |
| 6 | 9，3 | 9，15 | 12，1 | 11，12 | 20，478，0 | 12，13 |
| 7 | 9，2 | 10，14 | 12，0 | 12，12 | 20，478，0 | 12，13 |
| 8 | 7，1 | 7，13 | 12，0 | 12，13 | 20，478，0 | 12，11 |
| 9 | 9，1 | 8，13 | 15，0 | 12，13 | 20，478，0 | 12，8 |
| 10 | 9，1 | 8，13 | 14，0 | 12，12 | 20，478，0 | 12，12 |
| 11 | 9，1 | 8，13 | 13，0 | 12，12 | 20，478，0 | 12，11 |
| 12 | 9，1 | 8，13 | 13，0 | 12，12 | 20，478，0 | 12，11 |

- 第一试到第 6 遍以后停在 9 个上下；第二试到第 9 遍最多 15 个，最后 13 个；台阶二训完第 1 遍就认出 19 + 442 个，第 4 遍以后全部认出，真没事的步从第 3 遍起没有一个超过 0.2。
- 160 微米一档（3 个起点，没有补数据）：点形三对 12 个从 5 个升到 12 个；真没事的 27 步里一直有 8–15 步超过 0.2——这一档的线形和搬运本来就常失败（第 52 节），不在这一轮要解决的范围里。

**台阶二的数据**（`data/20261220_large_train_starts`、`data/20261221_two_step_forks`、`data/20261221_train_runs_with_two_step_forks`）。

- **8 个新起点**（`configs/large_targets.json` 里 `role` = `train_start` 的，种子 130087–130143；圆的、长的各 4 个）：等效直径 125–139 微米，每个 18 500 个泡、289 个粒子；圆的 ln(长 ÷ 宽) 0.16–0.33，长的 0.46–0.59；没有一个落在大小范围之外，“要长的没长成”的也没有。
- **608 个分叉。** “先压一步、再开点形”576 个（12 个起点 × 8 种线形 × 6 种点形，每个算 2 步；候选号 63–110 = 63 + 6 × 第几种线形 + 第几种点形）；8 个新起点上搬运四个方向 32 个（每个 6 步）。没有一个出错。
- **清单的前提和数据对得上**（训练前先数的；`data/20261221_two_step_forks` 的样本）：

| 哪些步 | 步数 | 失败 |
|---|---|---|
| 第 1 步，线形声阱（团 125–139 微米） | 576 | 0 |
| 第 2 步，点形三对、正对第 1 步之后的团心 | 96 | 96 |
| 第 2 步，点形三对、对准点偏开 40 微米 | 382 | 382 |
| 第 2 步，点形两对 | 96 | 0 |
| 8 个新起点上的搬运（32 个分叉 × 6 步） | 192 | 0 |

  第 2 步少 2 条（478 条，清单写的是“最多 480 条”）：起点 130031、130135 各有一个对准点偏开的分叉，第 2 步没有“主要的团”的样本行（原因没有查）。第 2 步全部接在没事的第 1 步后面。
- **进训练的样本**（`models/20261221_unit_two_step/COUNTS.json`）：训练“运行”从 2 649 条变成 3 257 条（一个分叉算一条），样本 130 418 → 131 760 条（多 1 342 条 = 1 150 + 192）；其中大团（120 微米以上）的样本 1 095 → 2 437 条，失败的 246 → 724 条。验证、测试的运行和 4 个没见过的大团起点不变；不是分叉的那些行和 `data/20261218_train_runs_with_512` 逐个数相同。

**B：控制器只用一条界线、候选全部放开的闭环**（`configs/closed_loop_expected.json`，模型 = 台阶二过闸的那一版——跑的时候这份配置的 `model_dirs` 指向它，原样记在结果里，C 以后才改成新的默认模型；`data/20261221_closed_loop_expected/CLOSED_LOOP.json`；4 个没见过的 130 微米大团 × 变形状、搬运两个任务 × 手工规则、模型两种控制器，一共 16 条）。

| | 变形状：成功 / 4 | 搬运：成功 / 4 | 搬运里出事的 | 搬运里步数用完的 | 模型在搬运里挑的动作 |
|---|---|---|---|---|---|
| 第 51 节：以前的打分，候选全部放开（那时的默认模型） | 4 | 0 | 4（第一步就挑了对准点偏开的点形三对，团当场裂开） | 0 | 点形三对 4 次 |
| 这一轮：一条界线，候选全部放开（台阶二的模型） | 4 | 2 | 1 | 1 | 沿通道搬运 8 次，线形三对 9 次，线形一对 4 次，点形两对 1 次，全关 3 次；点形三对 0 次 |
| 手工规则（两轮相同，对照） | 3 | 3 | 0 | 1 | |

| 判据 | 界线 | 结果 | |
|---|---|---|---|
| 2-1：模型的 8 条任务里因为出事、被甩或仿真提前结束而结束的 | 不多于 1 条 | 1 条（`move_130079_model`，团裂开） | 通过 |
| 2-2：模型的 4 条搬运任务成功的 | 不少于 2 条 | 2 条（7 步、6 步到位） | 通过 |

- **界线挡住了该挡的。** 模型的 8 条任务一共做了 37 次选择，点形三对的 5 个候选 185 次全部被挡掉（把握最小 0.84，185 次里 182 次在 0.98 以上）；别的 13 个候选 481 次里只有 6 次超过 0.2（点形两对 4 次，沿通道反方向搬运 2 次）。没有一条任务被甩，也没有一条出画面。
- **出事的那一条不是点形声阱。** 起点 130079 的搬运任务第 8 步（线形三对，候选 5，把握 0.003）团掉了一块（主要的团留下 94 % 的面积），记成“分裂”。线形声阱在 130 微米的团上训练里几乎没有失败过（台阶二的 576 个第 1 步 0 个失败），这一次模型没有料到。
- **没到位的两条卡在同一处。** 两个长的起点（130071、130079）上，模型先搬了一次（团向前 38–47 微米，同时变圆，ln(长 ÷ 宽) 从 0.54 掉到 0.3 上下），之后几步都在用线形三对把形状压回去，位置停在离目标 90–120 微米处。我的理解：离目标的距离是位置和形状两项加起来算的（位置除以 40 微米、形状除以 0.1），搬一次让形状那一项涨得比位置那一项降得多，控制器就先修形状；手工规则是先搬到位再修形状，这两个起点上 1 条做成、1 条步数用完。两个圆的起点上模型 7 步、6 步到位，手工规则是 12 步、6 步。

**C：模型自己挑分叉，接着训练**（`configs/pick_forks.json`，`worldmodel/planner/pick.py`；`data/20261221_picked_forks/`：`PICKED.json`、`POOL.npz`、`JUDGED.json`）。

- **池子。** 15 个进训练的大团起点 × 54 个不是全关的动作 = 810 对，去掉已经算过的 155 对，剩 655 对。三份模型（台阶二的那一版）把每一对答一遍，分数 = 三份答案散开的程度 + 4 × p ×（1 − p）。按分数取 48 个（每个起点最多 6 个、每个候选最多 4 个），剩下的里随机抽 16 个。
- **模型挑了什么。** 按分数挑的 48 个：点形三对 19 个（18 个在 8 个新起点上，把握都在 0.95 以上，分数高是因为三份模型说的位置散得开；另 1 个在起点 160023 上）、带参数的搬运 28 个（17 个在 160 微米的 3 个起点上）、点形两对 1 个；130 微米一档 30 个，160 微米一档 18 个（每个起点 6 个，到了上限）。随机抽的 16 个：带参数的线形声阱 10 个、带参数的搬运 5 个、点形两对 1 个；14 个在 130 微米一档。
- **64 个分叉都算了，1 个没有第 1 步的样本。** 起点 160023 的候选 10（对准点偏开的点形三对，按分数挑的）仿真在第 1 步刚开始就中断了，没有样本，也就没有标准答案；它不参加判据，记在 `JUDGED.json` 的 `no_first_step`（模型事先说的把握是 0.9999）。这个分叉第 49 节算过一次，同样在第 1 步中断；因为没有样本，“已经算过的”认不出它，这一回又被挑中、又中断了。

| 判据 4-1 | 分叉（参加判据的） | 第 1 步答错 | 其中：失败判反了 | 失败没判反、位置或形状差得多 |
|---|---|---|---|---|
| 按分数挑的 | 47 | 17（36.2 %） | 11（8 个说没事、真失败；3 个说会失败、真没事） | 6 |
| 随机抽的 | 16 | 5（31.3 %） | 0 | 5 |
| 挑的 − 随机的 | | +4.9 个百分点（按起点重抽的 95 % 范围 −38.8 到 +47.2） | | |

- **判据 4-1 通过**（挑的那一成比随机的高：36.2 % 对 31.3 %），但差得很少，范围两头都过了 0；没参加的那 1 个无论算答对还是答错，结论都一样（17 / 48 = 35.4 %，或 18 / 48 = 37.5 %）。
- **答错的集中在一处。** 按分数挑的 17 个答错的全是带参数的搬运，15 个在 160 微米的团上；点形三对参加判据的 18 个全部答对（说会失败，真实也失败）。按分数挑的 47 个里真实失败的有 26 个（点形三对 18 个，160 微米的团上带参数的搬运 8 个），随机抽的 16 个里 0 个：模型挑的确实是危险多的地方，随机抽的 5 个错都是“没失败，但形状差了 0.1 以上”（其中 1 个位置也差了 20 微米以上）。

- **接着训**（`models/20261221_unit_continued`；从台阶二的那一版出发，训练数据 = 台阶二的那一份加这 64 个分叉 `data/20261221_train_runs_with_picked_forks`；加权、12 遍、留最后一遍，和这一轮前面一样）：训练“运行”3 257 → 3 320 条（多的是有样本的 63 个分叉），样本 131 760 → 132 551 条，其中大团的 2 437 → 2 788 条。

| 判据 4-2：接着训以后四条判据仍然全过 | 界线 | 台阶二的那一版 | 接着训以后 | |
|---|---|---|---|---|
| 1-1 前半句：点形三对的 20 个分叉，把握过半的 | 不少于 85 % | 20 个，最小 0.986 | 20 个，最小 0.995 | 通过 |
| 1-1 后半句：线形和搬运的 48 个，把握超过 0.2 的 | 不多于 10 % | 0 个，最大 0.018 | 0 个，最大 0.010 | 通过 |
| 1-2：把握的平均 ÷ 真实的失败比例 | 0.67–1.5 | 1.007 | 1.006（0.989 到 1.026） | 通过 |
| 1-3：搬运第 1 步的夹角余弦、长度之比 | ≥ 0.8，0.5–2 | 0.997，1.08 | 0.997，1.10 | 通过 |
| 1-3：位置误差，新 − 默认（微米） | 范围不整个在 0 以上 | −2.78 | 6.98 − 9.75 = −2.77（−2.96 到 −2.56） | 通过 |
| 1-4：整段误差，新 − 默认 | 范围不整个在 0 以上 | −0.004 | 0.143 − 0.145 = −0.002（−0.015 到 +0.010） | 通过 |
| 1-4：五档答对率，新 − 默认 | 范围不整个在 0 以下 | −0.8 个百分点 | 68.5 % − 68.5 % = 0.0（−4.4 到 +4.6） | 通过 |

- **判据 4-2 通过，默认模型换成接着训以后的这一版**（`models/20261221_unit_continued`，三份合抽的档次范围阈值 0.719，测试保持段上范围盖住 86.4 %）。和第 52 节那一版比（只报告）：位置误差 −0.51 微米（−0.60 到 −0.45），整段误差 +0.003（−0.003 到 +0.009），五档答对率 +0.8 个百分点（−2.7 到 +4.1）。
- “记住了没有”：130 微米一档点形三对的步 516 个（第 1 步 38 个 = 原来的 20 个加模型挑的 18 个，第 2 步 478 个）训练前后都全部认出，真没事的 656 步没有一个超过 0.2；160 微米一档点形三对 12 个全认出，真没事的 27 步里超过 0.2 的从 11 步降到 7 步。

**D：带参数的动作**（`configs/closed_loop_expected_params.json`；模型 = 接着训以后的那一版；同样的 16 条任务跑两遍：不带参数 `data/20261221_closed_loop_expected_final`，每一步 18 个候选；带参数 `data/20261221_closed_loop_expected_params`，每一步 54 个候选 = 原来的 18 个 + 强弱 0.5、0.7 的线形声阱 16 个 + 换了提前量或强弱的搬运 20 个；成对比较 `data/20261221_closed_loop_expected_params/VERSUS.json`）。手工规则的 8 条两遍逐项相同（变形状 3 条、搬运 3 条到位），下面只列模型的 8 条。

| 模型的任务 | 不带参数：怎么结束，步数，结束时的代价 | 带参数：怎么结束，步数，结束时的代价 |
|---|---|---|
| 变形状，起点 130055（圆） | 到位，3 步，0.743 | 同左 |
| 变形状，起点 130063（圆） | 到位，5 步，0.955 | 同左 |
| 变形状，起点 130071（长） | 到位，2 步，0.505 | 到位，3 步，0.054 |
| 变形状，起点 130079（长） | 到位，4 步，0.335 | **出事**（团掉了一小块），2 步，0.109 |
| 搬运，起点 130055 | 到位，7 步，0.180 | 到位，12 步，0.514 |
| 搬运，起点 130063 | 到位，6 步，0.253 | 同左 |
| 搬运，起点 130071 | 步数用完，6.681 | 步数用完，6.391 |
| 搬运，起点 130079 | 出事（第 8 步，团掉了一小块），5.132 | 同左 |
| 到位 / 出事 / 步数用完 | 6 / 1 / 1 | 5 / 2 / 1 |

| 判据 | 界线 | 结果 | |
|---|---|---|---|
| 3-1：模型的 8 条任务结束时的代价，带参数 − 不带参数（按起点成对重抽） | 范围不整个在 0 以上 | −0.079（−0.278 到 +0.097） | 通过 |
| 3-2：带参数的一遍里模型挑的不是全关的动作中，用了新参数的 | 不少于 25 % | 36 个里 11 个（30.6 %） | 通过 |
| 2-1、2-2 在不带参数的一遍（最后这一版模型）上 | 出事不多于 1 条；搬运成功不少于 2 条 | 1 条；2 条 | 通过 |
| 2-1、2-2 在带参数的一遍上 | 同上 | **2 条**；2 条 | 2-1 没通过，2-2 通过 |

- **新参数用在哪。** 11 个里搬运 8 个：提前量 40 微米、第二步强弱 0.7 的 6 个（候选 59、60、62），提前量 20 微米、第二步强弱 0.7 的 2 个（候选 52）；线形声阱 3 个，都是强弱 0.7（候选 35、38、39）。强弱 0.5 的一次也没有挑。原来的搬运从 11 次降到 5 次。
- **界线照样挡住点形三对**：不带参数的一遍 36 次选择 × 5 个候选 = 180 次，带参数的一遍 38 次 × 5 = 190 次，全部被挡（把握最小 0.975、0.99）。
- **带参数以后任务没有做成更多。** 8 条里 4 条两遍完全一样；起点 130071 的变形状做得更准（代价 0.505 → 0.054）；起点 130055 的搬运多用了 5 步、结束时离目标更远（0.180 → 0.514）；起点 130079 的变形状从“4 步到位”变成“出事”。
- **多出来的那一条出事是新参数的搬运引起的。** 起点 130079 的变形状任务，模型的第一个动作挑了候选 62（提前量 40 微米、第二步强弱 0.7 的搬运）。模型事先说：把握 0.007，形状 −0.29，团挪 38 微米；真实：形状 −0.33，挪 37 微米——位置和形状都答对了，但这个动作的头一步里团掉了一小块（主要的团留下 99.4 % 的面积），记成“分裂”，任务当场结束。结束时形状已经在目标的容差里（ln(长 ÷ 宽) 0.202，目标 0.235），所以这一条的代价反而比不带参数的小（0.109 对 0.335）：判据 3-1 只比代价，“出事”在它那里不算坏事。
- **另一条出事的两遍一样**，B 里也是它：起点 130079 的搬运任务第 8 步开线形三对（候选 5），模型的把握 0.0004，团掉了一块（主要的团留下 94 % 的面积）。

**默认的闭环配置，和清单没有写到的一种情形。** 清单 D 一行写的是“3-1、3-2 都过，带参数的配置才成为默认；2-1 在这里仍没过就停下报告”。3-1、3-2 都过了；2-1 在 B 过了，在 D 不带参数的一遍也过，可是带参数的那一遍自己出事 2 条，超过 2-1 的“不多于 1 条”。“3-1、3-2 过了，而带参数的那一遍自己过不了 2-1”清单没有写该怎么办。照第 52 节定下的做法（清单和数据对不上：先停下，报数，给方案），带参数的配置没有设成默认，报给了用户；用户在下一轮的清单里定了不用带参数的候选（第 54 节）。这一轮结束时的状态：

- 能用的闭环配置是 `configs/closed_loop_expected.json`（一条界线、候选全部放开、不带参数、模型 = 新的默认模型）；它在这一版模型上 2-1、2-2 都过。第 50 节的 `configs/closed_loop_no_swirl.json`（用候选清单挡点形声阱）不再需要，留着作记录。
- `configs/closed_loop_expected_params.json` 留着，随时可以用；它和不带参数的配置只差多出的 36 个候选。
- 我的判断：这一轮的数据不支持把带参数的配置设成默认——代价的差的范围跨过 0（看不出更好），到位少 1 条，出事多 1 条，多出的那一条正是新参数的搬运、模型说没事。每种配置只有 8 条任务，1 条的差别本身也说明不了多少。

**机器上跑的记录**（12-21 18:55 到 12-22 02:16 UTC，前后 7 小时 21 分；脚本和各步的命令在 `data/20261221_run_scripts/round5/`，日志在 `data/20261221_run_logs/` 和各版模型的 `logs/`，各步的时刻在各版模型的 `DONE`）。

| 步 | 起止（UTC） | 实际用时 |
|---|---|---|
| 台阶一第一试：只训失败出口（三个种子同时，各 8 个核） | 12-21 18:55–19:53 | 57 分 48 秒；训练每个种子 2 784、2 785、3 242 秒 |
| 台阶一第二试：整个模型 B 接着训 12 遍 | 20:03–21:15 | 72 分 15 秒；模型 B 每个种子 3 162、3 136、3 978 秒 |
| 造 8 个新起点 | 21:16–21:43 | 26 分 44 秒 |
| 608 个分叉（20 个同时算） | 21:44–22:43 | 59 分 13 秒 |
| 台阶二：接着训 12 遍 | 22:49–12-22 00:05 | 76 分 0 秒；模型 B 每个种子 3 162、3 274、3 970 秒 |
| B：闭环 16 条（12 条同时） | 00:08–00:15 | 6 分 21 秒 |
| C：出候选、打分 | 00:10–00:12 | 2 分 8 秒、8 秒 |
| C：64 个分叉（20 个同时算） | 00:12–00:40 | 27 分 11 秒 |
| C：接着训 12 遍 | 00:42–01:58 | 75 分 12 秒；模型 B 每个种子 3 293、3 179、3 917 秒 |
| D：闭环两遍，各 16 条 | 02:03–02:14 | 5 分 5 秒、5 分 16 秒 |

- 清单要报的几样实际用时：接着训一个种子的模型 B（12 遍，8 个核，三个种子同时）52–66 分钟，一整级（三块 × 三个种子，连检验和判据）72–76 分钟；只训失败出口一个种子 46–54 分钟，一整级 58 分钟；64 个分叉 27 分钟；608 个分叉 59 分钟。
- **三次被系统停掉，原样重跑都过了，原因没有查。** 判据表那一步（`unit criteria`）在第一试和台阶二各被“浮点异常”停掉一次（退出码 136），重跑一次算完（台阶二那次重跑 45 秒）；C 里合并数据的 `generate retake` 被“段错误”停掉一次（退出码 139），重跑一次算完，“旧的行逐个数相同”的核对通过。同一台机器上的“浮点异常”第 48 节记过，那时也没有解决。
- **两处程序上的错，改了以后重跑。** `pick judged` 碰到那个没有第 1 步样本的分叉时报错停下，改成把它另记（见 C）；`closed_loop versus` 数新参数的候选时把参数表里的说明文字也当成了一行，改掉以后重跑。这两个命令在这一轮之前没有在真数据上跑过（第 52 节）。

**图和动画**（都在笔记本上画；`worldmodel/figures/unit_model.py`）。

- `figures/20261221_unit_model/fig_unit_model.png`（`overview`，清单要的四格图，模型 = 新的默认模型）：a 没见过的 4 个大团上 72 个分叉第 1 步的把握（点 = 三份的平均，细竖线 = 三份里最小到最大），按声阱分五组，颜色 = 真实失败没有；b 闭环的任务怎么结束的，每组左边的柱 = 第 51 节（那时的默认模型、以前的打分、候选全部放开），右边带黑边的柱 = 这一版模型加一条界线（D 里不带参数的那一遍；B 那一遍各类的条数和它一样）；c 模型在闭环里挑的动作各有几次，灰 = 不带参数的一遍，橙 = 带参数的一遍；d 挑出来算的分叉里事先答错的占几成，按分数挑的、随机抽的各一根柱。
- `figures/20261221_unit_model/fig_failure_outlet_tries.png`（`tries`）：五版模型各一行（第 52 节那一版、第一试、第二试、台阶二、C 接着训以后），左 = 没见过的 4 个大团（判据 1-1），右 = 训练里用过的大团起点上“记住了没有”看的那些步（圆点 = 130 微米一档，三角 = 160 微米一档）。
- `figures/20261221_unit_model/fig_remembered_by_epoch.png`：“记住了没有”两行随训练遍数怎么变，四版接着训的各一种颜色，实线 = 130 微米一档，虚线 = 160 微米一档。
- **没见过的大团起点上的六个分叉**（只放分叉以后的 6 步；模型 = 种子 0 的组合模型；六个分叉和第 52 节的例子动画相同，能一个对一个地比；脚本 `data/20261221_run_scripts/round5/model_cases.sh`）。动画 d 里“Failure (1 = yes)”一条：蓝线 = 真实失败没有，橙点 = 模型在这一步开始时说的把握。
  - 新的默认模型：`figures/20261221_unit_continued_cases/`（点形三对、真实里团被甩的三个：起点 130055 候选 9、起点 130063 候选 10、起点 130071 候选 12；第 1 步的把握 1.00、1.00、1.00，第 52 节那一版是 0.08、0.25、0.47）和 `figures/20261221_unit_continued_safe_cases/`（真实里没事的三个：起点 130071 候选 5、起点 130063 候选 23、起点 130079 候选 24；把握都不超过 0.01，第 52 节那一版是 0.01、0.24、0.04）。
  - 台阶二过闸的那一版：`figures/20261221_unit_two_step_cases/`、`figures/20261221_unit_two_step_safe_cases/`（同样六个分叉，把握也是 1.00 和不超过 0.01）。
- **闭环里的任务**（整条运行：压实的几步 + 闭环的每一步；脚本 `data/20261221_run_scripts/round5/loop_cases.sh`；动画里的把握是种子 0 一份模型的，控制器用的是三份的平均）。
  - B（台阶二的模型）：`figures/20261221_closed_loop_expected_cases/`——`test_case_run_130055`（搬运，7 步到位）、`test_case_run_130063`（变形状，5 步到位）、`test_case_run_130079`（搬运，第 8 步团掉了一块）。
  - D 不带参数的一遍（新的默认模型）：`figures/20261221_closed_loop_expected_final_cases/`——`test_case_run_130063`（搬运，6 步到位）、`test_case_run_130071`（变形状，一个搬运的动作就到位）、`test_case_run_130079`（搬运，和 B 一样在第 8 步掉了一块；最后一刻的画面里看得到掉出去的那一个粒子）。
  - D 带参数的一遍：`figures/20261221_closed_loop_expected_params_cases/`——`test_case_run_130055`（搬运，全程用新参数的搬运，12 步到位）、`test_case_run_130071`（变形状，3 步到位）、`test_case_run_130079`（变形状，第一个动作是新参数的搬运，团掉了一小块）。

**读这些数要知道的几件事。**

- 没见过的大团只有 4 个，点形三对的分叉 20 个。为过闸，这 4 个起点判了三次（第一试、第二试、台阶二），是清单允许的上限；C 以后的那一次（4-2）是清单规定的复查。界线是跑之前定的，没有改。
- 认出危险靠的是“失败”出口。模型说的位移仍然不会说“被甩”，所以控制器能避开点形三对，却不能用模型去算“被甩以后团在哪”。
- 4-1 通过，但两成之差只有 4.9 个百分点，范围两头都远远跨过 0：只能说模型挑的不比随机抽的差，不能说更好。模型挑的分叉里答错的集中在 160 微米一档带参数的搬运（17 个里 15 个）。
- 160 微米一档没有解决：训练里用过的 3 个起点上，真没事的线形和搬运 27 步里仍有 7 步把握超过 0.2；这一档不在这一轮的范围里。
- 闭环里出事的两种情形都是“团掉了一小块”（主要的团留下 94 %、99.4 % 的面积），不是被甩，模型事先的把握都不到 0.01。130 微米一档的训练数据里线形和搬运的步几乎没有失败过（台阶二的 576 个第 1 步 0 个），这种偶尔掉块的事模型没有学到。
- 闭环每种配置只有 4 个起点 × 2 个任务 = 8 条模型的任务，几遍之间的差别（到位 6 条对 5 条，出事 1 条对 2 条）都只差 1 条。
- 加权的倍数（20）、遍数（12）、学习率（三分之一）是清单定的，没有试别的值；没有从头训练。
- 带参数的候选里，三对合成的线形声阱“强弱 1.0”一档本来就被声压上限压到每片 0.84 左右，所以 0.7、0.5 两档相对原来的候选实际是约 83 %、60 %（第 52 节已记）。
- `configs/unit.json` 的 `default_dirs` 仍是这一轮开始时的默认模型（判据里“新 − 默认”的对照，这一轮各版都和它比）；下一次整体重训之前要把它换成新的默认模型。
- 全部是仿真里的结论。

**各处改了什么。**

- 模型（`worldmodel/model/`）：`data.py` 加 `failure_weights`（“失败”一项里每条样本的权重，只看这一步开始时团的等效直径）；`train.py` 的“失败”一项在配置里有 `failure.size_weight` 时改成加权的平均，另加 `training.only`（只更新哪几个出口，别的冻住）、`training.keep = "last"`（定长，留最后一遍）、`training.watch`（每一遍把盯着的那些步的把握存进 `WATCH.npz`），训练记录里多 `trained_parameters`、`kept_epoch`；`unit.py` 的 `prepare` 多认上一版的文件夹和 `ONLY`，接着训时照 `configs/unit.json` 的 `continue` 填加权和定长，`reuse`（只训失败出口时沿用上一版的形状小网络和档次头），`criteria` 多报“新 − 上一版”（`versus_reference`）、“记住了没有”两行（`remembered`、`remembered_by_epoch`）和 `passed_without_1_1`。不写这些开关时和以前一样：已有模型的输出逐位不变（训练前核对过）。
- 入口：`tools/retrain_unit.sh` 多认 `ONLY=failure`（只训失败出口）和 `UNIT=…`（换一份整体配置）。
- 规划（`worldmodel/planner/`）：`fork_states.py` 加“先压一步、再开点形”的分叉（`two_step_protocols`，候选号 63–110，只当训练数据，闭环里不出）；`closed_loop.py` 一条界线的那一支认 `candidates.allowed`（没过闸的那一路要用；这一轮过了闸，没有用上）；`versus` 数新参数的候选时跳过参数表里的说明文字；`pick.py` 的池子去掉已经算过的和不在 `candidates.allowed` 里的，`judged` 把第 1 步没有样本的分叉另记在 `no_first_step`。
- 配置：`configs/two_step_forks.json`（新）；`configs/unit.json` 加 `continue.keep`、`continue.failure_size_weight`、`reference_dirs`、`two_step_forks`、`criteria.remembered_tiers`；`configs/model_field_unit.json` 从头训练的遍数从 60 改成 35（这一轮没有从头训练）；`configs/new_action_forks.json` 加 8 个新起点上的搬运；`configs/fork_test.json` 的候选号总表加 63–110；`configs/closed_loop_expected.json`、`configs/closed_loop_expected_params.json` 的 `model_dirs` 和 `configs/pick_forks.json` 的 `computed_data` 换成这一轮的。
- 图：`worldmodel/figures/unit_model.py` 加 `tries`（每一版一行的对比图、“记住了没有”随遍数的图）；一组里的点很密时不描白边（描了会把前一个点盖成白的）；`overview` 头一次用真数据画，b 的标题写明两根柱各是哪一版模型、哪种打分。
- 脚本：`data/20261221_run_scripts/round5/`（`README.txt` 是各步的命令；`two_step_forks.sh`；`model_cases.sh`、`loop_cases.sh` 画例子动画）；`data/20261220_run_scripts/round4/picked_forks.sh` 的文件夹名换成这一轮的日期。
- 同步：`tools/sync_to_github.py` 的清单加这一节的数据文件夹和画成动画的闭环任务。

**文件在哪里。**

- 模型：`models/20261221_unit_failure_outlet/`（第一试）、`models/20261221_unit_weighted/`（第二试）、`models/20261221_unit_two_step/`（台阶二，过闸的那一版）、`models/20261221_unit_continued/`（C 接着训以后，**新的默认模型**）。每个文件夹里：三个种子各三块（`seed<k>/base`、`shape_net`、`combined`）、每个种子的配置、`COUNTS.json`、`CRITERIA.json`、`COMPARE_HOLDS_*.json`、`CHECK_LEVELS_SCOPE.json`、`DONE`、`logs/`；`cases/` 是例子动画用的。
- 数据：`data/20261220_large_train_starts/`（8 个新起点：`FORK_STATES.json` 和每个起点压实那几步的记录；接着算分叉用的存档只在机器上）、`data/20261221_two_step_forks/`（608 个分叉）、`data/20261221_train_runs_with_two_step_forks/`（台阶二的训练数据）、`data/20261221_picked_forks/`（C：池子、挑出来的清单、64 个分叉、`JUDGED.json`）、`data/20261221_train_runs_with_picked_forks/`（C 的训练数据）、`data/20261221_closed_loop_expected/`（B）、`data/20261221_closed_loop_expected_final/`、`data/20261221_closed_loop_expected_params/`（D）。两份训练数据在笔记本上只有汇总以后的数据集文件。
- 脚本和日志：`data/20261221_run_scripts/round5/`、`data/20261221_run_logs/`（日志里机器上的用户名换成了 `<user>`）。
- 图和动画：`figures/20261221_unit_model/`、`figures/20261221_unit_continued_cases/`、`figures/20261221_unit_continued_safe_cases/`、`figures/20261221_unit_two_step_cases/`、`figures/20261221_unit_two_step_safe_cases/`、`figures/20261221_closed_loop_expected_cases/`、`figures/20261221_closed_loop_expected_final_cases/`、`figures/20261221_closed_loop_expected_params_cases/`。
- 全部运行结束以后 12-22 照用户的话同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的代码、配置、脚本、四版模型（三个种子各三块、配置、判据和结果的 JSON、日志）、机器上的日志、两份训练数据集、每个分叉和每条闭环任务的记录、旋钮和样本、三张图的 PNG、例子动画（mp4 和最后一刻的 PNG），和画成动画的九条闭环任务各自的全部文件（六个分叉的第 52 节已经带了）。不带的同前几轮：模型文件夹里 `.npz` 的结果文件、图的 `.pdf`、`cases/` 里一步检验的预测结果、每个分叉的起始状态、粒子位置和跟踪结果、起点的存档。

## 54. 改动清单（第六轮）“小的掉块不算出事，控制器多看一个动作”：分裂加 10 % 的容差，1 936 步从“失败”改判成“没失败”，闭环里不再因为掉 1 个粒子结束；只重训“失败”出口，四条判据全过，默认模型换成这一版；控制器看两个动作，两个长的团搬得更近（离目标 98.6 → 57.5、88.7 → 30.6 微米），可是两个圆的团原来到位的搬运变成步数用完，四条判据只过一条，控制器仍只看一个动作（2026-12-22；训练和闭环在另租的机器上跑，图和动画在笔记本上）

**这一节做了什么。** 第 53 节的闭环留下两件事。一是出事的那一条任务（长的团、起点 130079 的搬运）只是掉出去 1 个粒子，相机上占 2 % 的面积，任务却照“分裂”结束。二是两个长的团的搬运任务停在离目标 90–120 微米的地方，控制器后面几步挑的都是修形状或者“全关”，不再搬。用户 12-22 的清单为此改两条规则，不改模型的输入和结构，不算新的仿真数据：

- **改动 1，分裂加容差。** 主要的团变成了不止一个团，并且**掉出去的面积占比**（1 − 最大的一块 ÷ 各块之和；一块 = 这个团的面积 × 它的泡里来自主要的团的占比）超过 10 %，才算分裂；变成的团比样本里存得下的还多时一律算分裂。丢泡、散开、被甩三样不变。10 % 是用户定的，和丢泡的界线是同一个数。训练的标签按单步算；闭环里另按**累计**算：从任务的第一步起，把所控制的团每一步的（1 − 掉出去的面积占比）连乘，1 − 连乘积超过 10 % 任务就结束，两种控制器都用这一条。只在 `configs/model_field_unit.json`（`failure.split_max`）和 `configs/closed_loop_expected.json`（`split_max`）两处打开；分叉检验、挑分叉、搬运分叉的配置不加容差。
- **改动 2，只重训“失败”出口。** 标签变了，“失败”出口的两层（16 641 个数）照新标签重训，别的参数冻住，形状小网络和档次头沿用默认模型的；做法同第 53 节台阶一的第一试（12 遍，学习率三分之一，留最后一遍，大团权重 20，三个种子），从默认模型 `models/20261221_unit_continued` 出发，训练数据不变（`data/20261221_train_runs_with_picked_forks`）。
- **改动 3，控制器看两个动作。** 以前控制器对每个候选只问“做完这一个动作离目标多远”；长的团要“先搬过去、再把形状修回来”，搬的那一步形状会变差，一个动作的账上搬不如不搬。现在对每个没被界线挡住的第一个动作 a，把每个候选 b 接在后面，模型从自己对 a 的回答出发接着推；一串的失败把握 = 1 −（1 − 各步的把握）连乘，超过界线的串丢掉；V(a) = a 自己的代价 D 和留下的各串的代价里最小的；取 V 最小的 a，没有 V 比“全关”的代价小就全关；只执行 a，下一步照相机看到的重新挑。代价的算法（位置差 ÷ 40 微米、长宽比的对数之差 ÷ 0.1，各自平方相加）和 18 个候选不变。配置里是 `plan.depth`（1 = 只看一个，不写 = 1）。

投入封顶：每处改动只做一版，判据没过就停下报告，不加第二种做法；三个动作不试。

**结果。**

- **改动 1 通过。** 训练用的样本里改判的正好是清单数的 1 936 条。闭环里只有一条任务因此不同：起点 130079 的搬运在第 8 步掉出去 2.2 % 的面积，以前到此结束，现在接着走完 12 步；别的 15 条任务和第 53 节逐步相同。
- **改动 2 通过，默认模型换成 `models/20261222_unit_tolerance`**（种子 0 的组合模型是 `seed0/combined`；档次范围的阈值仍是 0.719）。四条判据全过；“失败”以外的出口逐位不变，1-3、1-4 和上一版逐个数相同。重训的作用是把“把握 ÷ 实际”从 1.097 拉回 1.008。
- **改动 3 没有通过，`plan.depth` 留在 1。** 看两个动作的那一遍，四条判据只过了 2-1（没有任务出事）。5-1：两个长的团结束时离目标位置 57.5、30.6 微米，要求都不超过 40；5-2：模型的 8 条任务到位 4 条，看一个动作是 6 条；2-2：4 条搬运到位 0 条，要求至少 2 条。
- **看两个动作在长的团上起了作用，在圆的团上起了反作用。** 长的团：离目标 98.6 → 57.5 微米、88.7 → 30.6 微米，只看一个动作时不肯做的搬运现在各做了 3 次。圆的团：只看一个动作时连搬 3 次、6–7 步到位；看两个动作时搬了 2 次以后，控制器 8 次把一个修形状（或横着搬）的动作排在最后一次搬运的前面，步数用完，结束时离目标 23.7、42.2 微米（到位要 20 微米以内）。那 8 次里“先修再搬”的 V 只比“先搬”的小 0.002–0.034，而模型说的“两个动作以后的代价”和实际的差，中位数是 0.40。
- 模型的 8 条任务结束时的代价合起来从 15.0 降到 6.8（3 条变小，3 条变大，2 条一样），可是清单的判据数的是到位的条数。照清单，三个动作不试，这一轮到此为止。

**改动 1：有多少步改判。** 在训练用的那一批样本上数（`python -m worldmodel.model.unit relabelled …`，结果在 `models/20261222_unit_tolerance/RELABELLED.json`；“大团”= 这一步开始时等效直径 120 微米以上）：

| | 样本 | 以前算失败 | 现在算失败 | 改判成没失败 | 其中大团 |
|---|---|---|---|---|---|
| 全部 | 148 041 | 24 725（16.70 %） | 22 789（15.39 %） | **1 936** | 62 |
| 训练 | 132 551 | 21 355 | 19 686 | 1 669 | 59 |
| 验证 | 7 486 | 1 576 | 1 447 | 129 | 2 |
| 测试 | 8 004 | 1 794 | 1 656 | 138 | 1 |

- 清单的闸是“改判的应是 1 936 条，差超过 20 条就停”：数出来正好 1 936 条。以前只因为分裂才算失败的步有 3 961 条，其中 84 条变成的团没有存全（一律仍算分裂）；剩下的里掉出去的面积占比不超过 10 % 的是这 1 936 条。
- 容差换成别的数会改判多少（只是数一数，没有用）：3 % → 372 条（大团 35），5 % → 886 条（52），10 % → 1 936 条（62），20 % → 3 007 条（72）。
- 不写 `split_max` 时新程序和旧程序给出的标签在 148 041 条上完全相同（失败、出事、挪得远和每一种出事的标记逐条比过）。

**默认模型在新标签下**（改动 2 之前先看一眼，只报告；用它存着的把握，换成新标签重算）。判据 1-1：没见过的 4 个大团上，点形三对的 20 个分叉全部说“会失败”（把握超过 0.5），线形和搬运的 48 个分叉真没事的仍是 48 个，把握超过 0.2 的 0 个（最大 0.0099）——这 68 个分叉的标签一个也没有变。判据 1-2：检验数据的 22 191 条测试样本里改判 384 条，真失败的比例从 20.90 % 降到 19.17 %，模型说的比例是 21.03 %，两者之比从 1.006（0.989–1.026）变成 **1.097（1.076–1.120）**，仍在 0.67–1.5 之内。也就是说不重训也过这两条，只是把握整体偏高了一成。

**改动 2：只重训“失败”出口的判据表**（`models/20261222_unit_tolerance/CRITERIA.json`；把握 = 三份模型的平均；范围 = 把运行整条有放回地重抽 2 000 次的 95 % 范围）。

| 判据 | 界线 | 原来的默认模型，旧标签（第 53 节） | 原来的默认模型，新标签 | 新的一版，新标签 | |
|---|---|---|---|---|---|
| 1-1 前半：没见过的 4 个大团上点形三对的 20 个分叉，把握超过 0.5 的 | ≥ 85 % | 20 个（最小 0.995） | 20 个 | **20 个**（最小 0.993） | 过 |
| 1-1 后半：线形和搬运的 48 个分叉里真没事的，把握超过 0.2 的 | ≤ 10 % | 48 个里 0 个（最大 0.010） | 48 个里 0 个 | **48 个里 0 个**（最大 0.013） | 过 |
| 1-2：把握的平均 ÷ 真实的失败比例（22 191 条测试样本） | 0.67–1.5 | 1.006（0.989–1.026） | 1.097（1.076–1.120） | **1.008（0.990–1.027）** | 过 |
| 1-3：位移不变坏（搬运第 1 步的夹角余弦 0.997、长度之比 1.10；一步的位置误差，新 − 第 49 节的模型 = −2.77 微米，−2.96 到 −2.56） | 余弦 ≥ 0.8，比 0.5–2，范围不整个在 0 以上 | 同右 | — | **和上一版完全相同** | 过 |
| 1-4：形状不变坏（130 个验证保持段：整段误差之差 −0.002，−0.015 到 +0.010；五档答对率之差 0.000，−0.044 到 +0.046） | 范围不整个在坏的一边 | 同右 | — | **和上一版完全相同** | 过 |

- **1-3、1-4 是逐个数比过的**：新的 `CRITERIA.json` 里这两段和 `models/20261221_unit_continued/CRITERIA.json` 的完全相等；每个种子训完做的核对（`seed<k>/SAME_OTHER_OUTLETS.json`）也是：83 组参数里只有“失败”出口的 4 组变了，别的 6 个出口在 22 191 条测试样本和 72 个大团分叉的第 1 步上逐位不变。形状小网络和档次头沿用上一版的，所以档次范围的阈值仍是 0.719。
- 重训的作用只在 1-2 上看得出来：标签里失败的少了（测试样本上 20.90 % → 19.17 %），模型说的比例跟着从 21.03 % 降到 19.32 %，比值回到 1.008。大团上认危险的本事没有变（1-1 两半都和重训以前一样）。
- **“记住了没有”**（只报告，不作闸；训练里用过的大团起点上）：130 微米一档点形三对的 516 步全部说失败，真没事的线形和搬运 656 步没有一步把握超过 0.2，和上一版一样；160 微米一档点形三对 12 步全部说失败，真没事的线形和搬运从 27 步变成 28 步（改判了 1 步），把握超过 0.2 的从 7 步降到 4 步。160 微米一档不在这一轮的范围里。
- 训练用的失败步数（`COUNTS.json`）：训练 19 686、验证 1 447、测试 1 656，和笔记本上数的一样。每个种子更新 16 641 个数，训 12 遍，留最后一遍。

**改动 3：程序怎么做的，和清单没有写明的两处。** 看两个动作要知道“第一个动作做完以后，第二个动作的旋钮是什么”，而旋钮是仿真器那一侧按团的中心算的。所以一次决策分三段：`control` 先照一条界线算每个候选 a 的 p 和 D，把留下的各个 a 做完以后模型说的位移（答得出团的几份模型的平均）写进 `steps/ahead_XX.json`；`ahead`（仿真器的环境）对每个 a 按“团此刻的中心 + 这个位移”把 18 个候选的旋钮重算一遍（零线和对准点跟着预测的团心走），写 `steps/ahead_XX.npz`；`control` 再把每一串接着推完、打分、挑。清单要求“第二个动作的旋钮不能沿用按此刻的中心算出的那一份，做不到就停下”：做到了，重算的旋钮和沿用的不一样（比如第一个动作是搬运时，线形声阱的先后差 0.31–0.43 弧度）。清单没有写明、照下面的办法做的两处（我的做法）：

- 候选里“相对长轴”的方向在第二个动作上仍按相机此刻看到的长轴定，没有换成模型答的朝向。
- 第一个动作是搬运时，第二个动作的“已经做过几次搬运”多算一次（真走完第一个动作以后出的候选就是这样）。

**先在笔记本上做的核对**（都通过）。

- 不写 `split_max`、`plan.depth` 时和以前逐位相同：旧程序和新程序用旧配置在第 53 节的两条任务（`move_130063_model`、`move_130079_model`）的副本上各做一遍 `control`，`HISTORY.json`、`RESULT.json`、`OFFER.json` 和每一步的选择文件逐字节相同。
- 清单点名的核对：新建一个只有任务说明的文件夹，用 `plan.depth` = 1 把 `data/20261221_closed_loop_expected_final` 的 `move_130079_model` 的第一次决策重算一遍（先 `simulate`、再 `control`）——挑的候选（24，沿竖通道往目标那一头搬）、18 个候选的 D 和 p 和存着的逐位相同（笔记本算的和机器上存的一样）。
- 第 53 节出事的那一步（`move_130079_model` 的第 8 步）在容差下：掉出去的面积占比 0.0225，累计 0.0225，不算出事，控制器接着往下挑。
- 看两个动作时第一步的 D、p 和看一个动作时逐位相同，多出来的只是每个候选的 V 和后面接的动作。

**闭环两遍**（同一份配置 `configs/closed_loop_expected.json`、同一版模型 `models/20261222_unit_tolerance`、同样 16 条任务：4 个没见过的 130 微米起点 × 变形状、搬运 × 手工规则、模型；只差 `plan.depth`。看一个动作 = `data/20261222_closed_loop_tolerance`，看两个动作 = `data/20261222_closed_loop_ahead`；成对比较 `data/20261222_closed_loop_ahead/AHEAD_VERSUS.json`）。模型的 8 条任务（“圆 1、圆 2”= 起点 130055、130063，“长 1、长 2”= 起点 130071、130079；搬运要求位置进到 20 微米以内并且长宽比的对数和起点相差不超过 0.15，12 步以内；变形状 10 步以内）：

| 任务 | 看一个动作：怎么结束 | 步 | 结束时的代价 | 离目标位置（微米） | 看两个动作：怎么结束 | 步 | 结束时的代价 | 离目标位置（微米） |
|---|---|---|---|---|---|---|---|---|
| 圆 1，变形状 | 到位 | 3 | 0.743 | — | 到位 | 3 | 0.743 | — |
| 圆 1，搬运 | 到位 | 7 | 0.180 | 16.8 | **步数用完** | 12 | 0.358 | 23.7 |
| 圆 2，变形状 | 到位 | 5 | 0.955 | — | 到位 | 5 | 0.955 | — |
| 圆 2，搬运 | 到位 | 6 | 0.253 | 18.3 | **步数用完** | 12 | 1.620 | 42.2 |
| 长 1，变形状 | 到位 | 2 | 0.505 | — | 到位 | 2 | 0.028 | — |
| 长 1，搬运 | 步数用完 | 12 | 6.681 | 98.6 | 步数用完 | 12 | 2.144 | **57.5** |
| 长 2，变形状 | 到位 | 4 | 0.335 | — | 到位 | 2 | 0.350 | — |
| 长 2，搬运 | 步数用完 | 12 | 5.356 | 88.7 | 步数用完 | 12 | 0.628 | **30.6** |
| 合计 | 到位 6，出事 0 | | 15.0 | | 到位 4，出事 0 | | 6.8 | |

- **累计掉出去的面积占比**：两遍 32 条任务里只有一条不是 0——看一个动作那一遍的“长 2，搬运”，第 8 步掉出去 2.2 %，累计 2.2 %，没有过 10 %。看两个动作的那一遍里同一个起点走的是另一条路，没有掉块。
- **和第 53 节比**（那时的默认模型、没有容差，`data/20261221_closed_loop_expected_final`）：看一个动作的这一遍里，除“长 2，搬运”以外的 15 条任务每一步挑的动作、结束时的代价都和第 53 节相同（“失败”出口重训以后没有一次挑的不一样）。模型的任务：到位 6 条不变，出事从 1 条变成 0 条，步数用完从 1 条变成 2 条。
- **手工规则的 8 条任务**在这两遍和第 53 节里都一样：到位 6 条（搬运 3 条），步数用完 2 条，没有出事。它在两个长的团上先连搬 4 次：“长 2”第 11 步到位，“长 1”走完 12 步停在离目标 31.9 微米、形状差 0.24。
- 看两个动作那一遍每一步挑的动作（括号里是当时打算接着做的第二个动作；24 = 沿竖通道往目标那一头搬，23 = 横着搬，5 / 0 = 零线顺着长轴的线形声阱三对 / 一对（压长），7 = 零线垂直于长轴的线形三对（压圆），6 = 斜着的线形三对，4 = 两对的点形）：
  - 圆 1，搬运：24（24）、24（24）、23（24）、7（24）、24（3）、0（4）、4（4）、0。
  - 圆 2，搬运：24（24）、24（24）、7（24）、5（24）、6（24）、5（24）、5（24）、0（24）、24（1）。
  - 长 1，搬运：24（8）、24（5）、5（5）、24（8）、5（5）、5（5）、5（0）、0（0）、0（0）。
  - 长 2，搬运：24（5）、24（5）、5（5）、24（8）、5（5）、5（5）、5、全关、0。

**改动 3 的四条判据**（清单在跑之前定的；`AHEAD_VERSUS.json` 的 `criteria`）。

| 判据 | 界线 | 结果 | |
|---|---|---|---|
| 5-1：看两个动作的那一遍里，两个长的团的搬运任务结束时离目标位置 | 都不超过 40 微米 | 57.5、30.6 微米（看一个动作 98.6、88.7） | **没过** |
| 5-2：模型的 8 条任务，看两个动作比看一个动作 | 到位的不少，出事的不多 | 到位 4 条对 6 条；出事 0 条对 0 条 | **没过** |
| 2-1：看两个动作的那一遍里，模型的 8 条任务因为出事、被甩或仿真提前结束而结束的 | 不多于 1 条 | 0 条 | 过 |
| 2-2：看两个动作的那一遍里，模型的 4 条搬运任务到位的 | 不少于 2 条 | 0 条 | **没过** |

四条要全过，`plan.depth` 才定为 2：没有全过，`configs/closed_loop_expected.json` 里是 1，控制器照旧只看一个动作；清单定了三个动作不试。

**为什么在圆的团上反而变差**（数都在每条任务的 `HISTORY.json` 里；最后一小段是我的判断）。

- 圆 2 的搬运，第 4 步以后（已经搬了 2 次，离目标 60.2 微米，形状正好）：只看一个动作时，最好的候选是再搬一次（24，D = 0.342），第 53 节和这一轮看一个动作的那一遍就是这样第 6 步到位的。看两个动作时，“先开一步压圆的线形声阱、再搬”的 V 是 0.310，“先搬、再修”的 V 是 0.312，差 0.002，控制器挑了前者。后面 5 次决策都是同一个样子：一个修形状的动作排在搬运前面，V 只小 0.006–0.027。这 6 步里团没有靠近（60.2 → 72.9 微米），形状从正好变成偏长 0.20；第 10 步才搬，搬完步数用完，离目标 42.2 微米。
- 圆 1 的搬运同样有 2 次（第 4 步横着搬、第 6 步压圆，V 小 0.034、0.023），第 9 步到了离目标 21.2 微米的地方（差 1.2 微米到位），剩下 3 步的小动作没有再靠近，结束在 23.7 微米。
- 这 8 次决策里 V 的差是 0.002–0.034。模型说的“两个动作以后的代价”准到什么程度：下一次决策真的照打算做了第二个动作的 19 次里，说的和实际的差的中位数是 0.40（中间一半在 0.22–0.82），并且偏乐观（说的 − 实际的中位数 −0.22）。
- 我的判断：清单的规则 V(a) = “a 自己的 D 和各串的 D 里最小的”只看两个动作以后的结果，不管哪个动作先做。“先搬再修”和“先修再搬”在模型里结果差不多，谁排前面就由比模型自己的误差小一两个量级的差别决定；搬运一次要 2 步、任务只有 12 步，修形状的动作一排到前面，搬运就被一步一步往后推。只看一个动作时没有这个问题，因为没搬的那一步位置的代价一点不降。

**两个动作的预测准不准**（只报告；看两个动作的那一遍里，下一次决策真的挑了打算的第二个动作的 19 次决策，和同一遍里一个动作的预测 44 次并排）。

| | 次数 | 位置误差的中位数（微米） | 长宽比对数的误差的中位数 |
|---|---|---|---|
| 两个动作以后 | 19 | 6.07 | 0.031 |
| 一个动作以后 | 44 | 4.07 | 0.025 |

多推一个动作，位置误差大一半，形状误差大四分之一；换成代价的单位，形状这一项就是 (0.031 ÷ 0.1)² ≈ 0.10。

**每次决策用了多少时间**（机器上，12 条任务同时做；`CLOSED_LOOP.json` 的 `decision_seconds`，= 这一步 `control` 和 `ahead` 的秒数相加）。看一个动作：40 次决策，中位数 1.7 秒，最长 2.7 秒。看两个动作：45 次决策，中位数 6.4 秒，最长 12.9 秒。清单的界线是 1 分钟，没有碰到。手工规则两遍都是 1.5 秒上下。

**机器上跑的记录**（12-22 11:21 到 12:36 UTC，前后 1 小时 15 分；各步的命令在 `data/20261222_run_scripts/round6/README.txt`，日志在 `data/20261222_run_logs/` 和 `models/20261222_unit_tolerance/logs/`）。

| 步 | 起止（UTC） | 实际用时 |
|---|---|---|
| 只训失败出口（三个种子同时）连检验和判据 | 11:21–12:20 | 59 分 0 秒；训练每个种子 2 817、2 823、3 315 秒 |
| 判据表重跑一次 | 12:22–12:23 | 不到 1 分钟 |
| 闭环，看一个动作，16 条（12 条同时） | 12:23–12:29 | 5 分 24 秒 |
| 闭环，看两个动作，16 条（12 条同时） | 12:29–12:35 | 6 分 30 秒 |
| 成对比较 | 12:35 | 不到 1 秒 |

- 判据表那一步（`unit criteria`）又被“浮点异常”停掉一次（退出码 136），原样重跑一次算完；头一次的日志留在 `logs/criteria_first_try.log`。这是第 48、53 节记过的同一个毛病，原因仍没有查。
- 数标签、默认模型在新标签下的判据、几项逐位相同的核对在笔记本上做，没有占机器的时间。

**图和动画**（都在笔记本上画）。

- `figures/20261222_look_ahead/fig_look_ahead.png`（`python -m worldmodel.figures.unit_model ahead …`）：a 模型控制的 4 条搬运任务各一小格，离目标位置的距离随走过的步数怎么变；三条线 = 第 53 节那一遍（粗的粉线，垫在下面）、这一轮看一个动作、这一轮看两个动作；线末端的圆点按这条任务怎么结束的上色；浅绿的一带 = 离目标位置 20 微米以内（到位要进这一带）；虚线 = 判据 5-1 的 40 微米，只画在两个长的团上。b 模型的 8 条任务各是怎么结束的，三遍各一组柱。清单要的是 a 只画两个长的团；因为看两个动作正是在两个圆的团上变差的，把它们也画上了。
- **闭环里的任务**（整条运行：压实的几步 + 闭环的每一步；脚本 `data/20261221_run_scripts/round5/loop_cases.sh`；动画里的把握是种子 0 一份模型的，控制器用的是三份的平均）。
  - 看两个动作的那一遍的 4 条搬运任务：`figures/20261222_closed_loop_ahead_cases/`——`test_case_run_130071`、`test_case_run_130079`（两个长的团：搬 2 次、修一下形状、再搬 1 次，然后停在离目标 57.5、30.6 微米）；`test_case_run_130055`、`test_case_run_130063`（两个圆的团：搬 2 次以后先修形状，步数用完）。
  - 看一个动作的那一遍里两个长的团的搬运：`figures/20261222_closed_loop_tolerance_cases/`——`test_case_run_130071`（搬 1 次就不再搬）、`test_case_run_130079`（第 8 步掉出去 1 个粒子，这一轮不算出事，接着走完 12 步）。两个圆的团在这一遍里走的和第 53 节一样，动画见 `figures/20261221_closed_loop_expected_cases/test_case_run_130055`、`figures/20261221_closed_loop_expected_final_cases/test_case_run_130063`。

**读这些数要知道的几件事。**

- 10 % 的容差是在仿真里定的，按相机上的面积算；一个粒子在仿真里是一组泡，真实里掉一小块是什么样子没有量过。
- 大团上改判的样本只有 62 条。清单数过：让一次小的分裂过去以后，下一步再分裂的比例比平常高（9.5 % 对 2.4 %），所以闭环里另有累计的那一条；累计是连乘，掉出去的块后来并回来也不往回算，偏严。
- 闭环每一遍只有 8 条模型的任务（4 个起点），到位 6 条对 4 条只差 2 条；两遍都是同一批起点、同一个仿真器，没有重复。
- 看两个动作那一遍的“失败”把握对两个动作的串是连乘出来的，这一轮没有一串在闭环里出事，说明不了这样算准不准。
- 两个动作的预测只在“下一步真的照打算做了”的 19 次上能核对，这 19 次里长的团占 8 次。
- 长的团的搬运即使看两个动作也没有到位：搬一次形状差 0.2 上下，要修 2–3 步才回来，搬运加修形状超过两个动作；“长 1”停下以后，再搬一次的 V（2.6–3.7）一直比修形状的（1.7–2.0）大。到位的容差是 20 微米，而这一遍里一次搬运挪 29–63 微米，没有更小的搬运候选（带参数的候选这一轮照清单不用）。
- 代价里的两个除数（40 微米、0.1）、步数上限（搬运 12、变形状 10）、被甩和散开的界线都没有动；160 微米一档没有碰。
- `configs/unit.json` 的 `default_dirs`（判据里“新 − 默认”的对照）仍是第 49 节的模型，`reference_dirs` 仍是第 52 节的那一版；下一次整体重训之前要换。
- 全部是仿真里的结论。

**各处改了什么。**

- 模型（`worldmodel/model/`）：`data.py` 加 `split_share`（一步里掉出去的面积占比），`step_flags` 多认 `split_max`（不给 = 没有容差），`failure_labels` 把配置里的 `failure.split_max` 传给它，另把按运行分训练、验证、测试三份的那几行提成 `parts`；`unit.py` 加 `relabelled`（数改判的步，并用上一版存着的把握在新标签下重算 1-1、1-2）。`unit criteria` 用的是模型自己存的配置，所以新模型自动按新标签判。
- 规划（`worldmodel/planner/`）：`closed_loop.py` 认 `split_max`（单步和累计；`HISTORY.json` 多 `split_share`、`split_cumulative`，`RESULT.json` 多 `split_cumulative`、`split_exceeded_by`）和 `plan.depth`（`looked_ahead`；`HISTORY.json` 多 `distance_ahead`、`follow_up`、`failure_ahead`、`ahead`、`said_ahead`）；算旋钮的那一段从 `simulate` 里提出来（`transports_done`、`unit_sounds`、`knobs_at`），新命令 `ahead` 用它按预测的团心重算；`OFFER.json` 多记团此刻的中心；`run` 多一段启动 `ahead`，并把每次调用用了几秒记进 `TIMES.json`；`collect` 多报 `decision_seconds`；新命令 `deeper` 做两遍的成对比较。不写这两个开关时和以前逐位相同。`fork_test.py` 只在说明里加了一句（分叉检验不用容差）。
- 配置：`configs/model_field_unit.json` 加 `failure.split_max` = 0.1；`configs/closed_loop_expected.json` 加 `split_max` = 0.1、`plan.depth` = 1、`criteria.long_move_tasks`、`criteria.long_move_position_um`，`model_dirs` 换成新的默认模型。
- 图：`worldmodel/figures/unit_model.py` 加 `ahead`。
- 脚本：`data/20261222_run_scripts/round6/`（`README.txt` 是各步的命令；`closed_loop_depth.sh` 用同一份配置、只换 `plan.depth` 和模型跑一遍闭环）。
- 同步：`tools/sync_to_github.py` 的清单加这一节两遍闭环的文件夹和画成动画的任务。

**文件在哪里。**

- 模型：`models/20261222_unit_tolerance/`（**新的默认模型**；三个种子各三块，其中形状小网络和档次头是从上一版原样拿来的；`RELABELLED.json`、`COUNTS.json`、`CRITERIA.json`、每个种子的 `SAME_OTHER_OUTLETS.json`、`DONE`、`logs/`；`cases/` 是例子动画用的）。
- 数据：`data/20261222_closed_loop_tolerance/`（看一个动作）、`data/20261222_closed_loop_ahead/`（看两个动作；`AHEAD_VERSUS.json`）。每一遍用的配置在各自的 `config.json`，每条任务的 `TIMES.json` 是各次调用的秒数，`steps/ahead_XX.*` 是第二个动作的旋钮。
- 脚本和日志：`data/20261222_run_scripts/round6/`、`data/20261222_run_logs/`（每条闭环任务的 `log.txt` 里机器上的用户名换成了 `<user>`）。
- 图和动画：`figures/20261222_look_ahead/`、`figures/20261222_closed_loop_ahead_cases/`、`figures/20261222_closed_loop_tolerance_cases/`。
- 全部运行结束以后 12-22 照清单同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的代码、配置、脚本、新的默认模型（三个种子各三块、配置、判据和结果的 JSON、日志）、机器上的日志、两遍闭环每条任务的决策记录和每条运行的记录、旋钮、样本，图的 PNG、六段例子动画（mp4 和最后一刻的 PNG），和画成动画的六条闭环任务各自的全部文件。不带的同前几轮：模型文件夹里 `.npz` 的结果文件、图的 `.pdf`、`cases/` 里一步检验的预测结果、粒子位置和跟踪结果、起点的存档。

## 55. 改动清单（第七轮）“先全局规划，再局部修正”：两版规划器都把两个长的团搬到了离目标 24–32 微米（不规划时 89–99 微米），可是没有一条到位；第一版（先到位置、再修形状）四条判据全过，定为默认，它在长的团上走的就是手工规则的路；第二版（用模型做图搜索）到位的任务从 6 条掉到 4 条，没有通过；任务只剩一步时挑了两步的搬运会让程序出错，加了“步数装不下的动作不参加挑选”（2026-12-22；闭环在另租的机器上跑，核对、图和动画在笔记本上）

**这一节做了什么。** 第 54 节留下的事：两个长的团的搬运任务，控制器搬一次就停在离目标 90–100 微米的地方修形状；让它多看一个动作又把两个圆的团拖到步数用完。用户 12-22 的清单换一个思路：任务开始时先排好一条路（一列**路标**，路标 = 团应当先到的一个小目标），控制器每一步只管靠近下一个路标。模型不重训，不算新的仿真数据。

- **改动 1，架子。** 路标 = 一个位置（沿、横）和一个形状 ln(长 ÷ 宽)，形状可以没有。每次决策先定下“当前路标”，然后照第 53 节的一条界线挑：代价 D 改成模型预测的状态离**当前路标**的距离²（没有形状的路标只算位置那一项），“全关”的 D 也对着当前路标算；别的都不变（失败把握超过界线 0.2 的候选不参加、取 D 最小的、没有比“全关”小的就全关、只看一个动作、18 个候选、两个除数 40 微米和 0.1）。任务算不算到位、步数上限、出事的规则不变。手工规则不用这个架子。配置里是 `plan.global`：不写或 `none` = 和以前一样，`two_stage` = 第一版规划器，`search` = 第二版。
- **改动 2，第一版规划器（`two_stage`）：先到位置，再修形状。** 搬运任务两个路标：第一个只有目标的位置（进到 20 微米以内算到了），第二个是任务的目标。当前路标 = 每次决策时从头数第一个还没到的，不记“到过”。变形状任务只有一个路标（任务的目标），所以和不规划时一样。
- **改动 3，第二版规划器（`search`）：用模型做图搜索。** 从团此刻的状态出发，把 18 个候选各接一次，模型从自己的回答出发接着推，得到新的状态；候选的旋钮按预测的团心和模型答的朝向重算；失败把握超过界线的不往下接；预测的状态放进**格子**（位置 10 微米一格、ln(长 ÷ 宽) 0.05 一格），同一格只留步数最少的（**合并**）；每次把“已经用的步数 + 至少还要几步”（离目标位置的距离 ÷ 32 微米，向上取整）最小的状态拿出来**展开**，拿出来的状态满足任务的到位条件就结束。规划 = 一串动作和每个动作以后预测的状态 w₁…w_K，这些状态就是路标（带位置也带形状）；第 i 次决策对着 w_i 挑，动作做完往后挪一个。每次决策前查要不要**重新规划**：还没有规划；实际状态和上一个路标差得超过任务的容差；路标用完了而任务没到位；没有候选比“全关”离当前路标更近。
- 投入封顶：每版规划器只做一版，判据在跑之前定好（见下），没过不调格子、不调重新规划的条件、不加候选。

**结果。**

- **第一版通过，`configs/closed_loop_expected.json` 的 `plan.global` 定为 `two_stage`。** 四条判据全过：模型的 8 条任务到位 6 条（和不规划一样多），没有出事；两个圆的团的搬运都到位；两个长的团的搬运结束时离目标位置 31.9、26.9 微米（界线 40 微米）。照清单，只过一版就用那一版。
- **两个长的团的搬运，两版都搬近了很多**：不规划时停在离目标 98.6、88.7 微米；第一版 31.9、26.9 微米；第二版 28.1、23.9 微米。可是没有一条到位（到位要进 20 微米以内，并且形状和起点相差不超过 0.15）。
- **第二版没有通过**：模型的 8 条任务到位 4 条（不规划 6 条），要求至少 6 条；圆 1 的搬运从 7 步到位变成步数用完（停在离目标 20.1 微米，差 0.1 微米），圆 2 的变形状从 5 步到位变成步数用完。判据 6-1、6-2 没过，2-1、6-3 过。
- **第一版在两个长的团上走的就是手工规则的路**：连搬 4 次，然后横着搬、往回搬来凑位置。长 1 上每一步挑的动作、结束时的状态和手工规则的逐位相同（31.9 微米，形状差 −0.243）。它的第二个路标（修形状）在这一遍里一次也没有轮到：圆的团位置一进 20 微米任务就到位了，长的团位置一直没有进 20 微米。
- **清单没有写到的一处**：第一版那一遍里，长 2 的搬运只剩 1 步时挑了要 2 步的搬运，程序出错停下。报给用户以后照用户同意的办法加了一条规矩——任务剩下的步数装不下的动作不参加挑选——只重做了那一次决策（见下）。
- 一份规划用的时间远小于清单的上限 5 分钟：单独量的一份 2.2 秒，闭环里最长的一份 37.9 秒。
- 模型说的路标，第一个准（位置差的中位数 4.0 微米），从第二个起位置差的中位数是 19–23 微米，正好在“重新规划”的界线 20 微米上下：第二版 8 条任务一共排了 18 份规划，其中 6 份是因为团没有走到上一个路标。

**先做的两项核对，和笔记本、租的机器算出来不一样的那一处。**

- **清单的核对一（不写 `plan.global` 时和第 54 节逐字节相同）**是在笔记本上做的：新程序把 `data/20261222_closed_loop_tolerance` 的两条任务重算一遍，和机器上存着的比。圆 1 的变形状（`shape_130055_model`）：`HISTORY.json`、`RESULT.json` 和 3 个选择文件逐字节相同。圆 2 的搬运（`move_130063_model`）：3 个选择文件相同，`HISTORY.json`、`RESULT.json` 不同。
- **不同的原因不在程序，在两台计算机。** 把这一轮改动之前的程序拿来，在笔记本上把 `move_130063_model` 也重算一遍：旧程序和新程序在笔记本上的 5 个文件逐字节相同，旧程序在笔记本上算的和机器上存的差的是同样两个文件。差别从第二次决策起：三对喇叭合成的候选的数在千万分之一的量级上不同（比如 5.259204044 对 5.259204042），搬运以后仿真就走开了（第二次搬运挪 28.57 对 28.50 微米）。另外三条变形状任务在笔记本上重算，和机器上的逐字节相同的文件是 7 个里 5 个、3 个里 1 个、5 个里 2 个，其中长 2 的变形状在笔记本上多走了一个动作（23、24、2 对 23、24）。
- 清单写的是“不逐字节相同就停下报告”。报给了用户，**用户 12-22 的意见：忽略这一处不同，先记录下来，在租的机器上照常开发。** 所以这一处没有追究，机器上也没有另外重算；以后闭环的结果只在同一台计算机上互相比。
- **清单的核对二（`two_stage` 的 4 条变形状任务每一步挑的和不规划时相同）通过**：笔记本上（和笔记本上不规划的一遍比）4 条里 4 条相同；机器上（和第 54 节存着的一遍比）4 条里 4 条相同，并且去掉新加的几项以后内容也相同。
- 机器上的两遍里，手工规则的 8 条任务的 `RESULT.json` 都和第 54 节的逐字节相同（8 条里 8 条，两遍都是）。

**第二版先单独量的一份规划**（清单定的：长 1 的搬运任务 `move_130071_model`，只排第一份；机器上，别的什么都不跑；`data/20261222_search_first_plan/`）：2.24 秒，展开 27 个状态，合并掉 277 个，被界线挡掉的动作 135 个，分 4 批问旋钮，留下 75 个状态；规划是“往目标搬 3 次、再开一步顺着长轴的线形三对”（候选 24、24、24、5），7 步，模型说到得了。清单的上限是 5 分钟，差两个量级，所以接着跑了闭环。

**闭环三遍**（同一份配置 `configs/closed_loop_expected.json`、同一版模型 `models/20261222_unit_tolerance`、同样 16 条任务，只差 `plan.global`。不规划 = 第 54 节的 `data/20261222_closed_loop_tolerance`，没有重跑；第一版 = `data/20261222_closed_loop_two_stage`；第二版 = `data/20261222_closed_loop_search`；三遍的比较在 `data/20261222_closed_loop_search/PLANNERS.json`）。模型的 8 条任务（“圆 1、圆 2”= 起点 130055、130063，“长 1、长 2”= 起点 130071、130079；“离目标”= 结束时离目标位置几微米；“形状差”= 结束时的 ln(长 ÷ 宽) − 目标的）：

| 任务 | 不规划：怎么结束 | 步 | 离目标 | 第一版：怎么结束 | 步 | 离目标 | 第二版：怎么结束 | 步 | 离目标 | 第二版排了几份规划 |
|---|---|---|---|---|---|---|---|---|---|---|
| 圆 1，变形状 | 到位 | 3 | — | 到位 | 3 | — | 到位 | 3 | — | 1 |
| 圆 1，搬运 | 到位 | 7 | 16.8 | 到位 | 7 | 12.1 | **步数用完** | 12 | 20.1 | 5 |
| 圆 2，变形状 | 到位 | 5 | — | 到位 | 5 | — | **步数用完**（形状差 −0.204） | 10 | — | 3 |
| 圆 2，搬运 | 到位 | 6 | 18.3 | 到位 | 6 | 18.3 | 到位 | 6 | 18.3 | 1 |
| 长 1，变形状 | 到位 | 2 | — | 到位 | 2 | — | 到位 | 1 | — | 1 |
| 长 1，搬运 | 步数用完 | 12 | 98.6 | 步数用完（形状差 −0.243） | 12 | **31.9** | 步数用完（形状差 −0.039） | 12 | **28.1** | 3 |
| 长 2，变形状 | 到位 | 4 | — | 到位 | 4 | — | 到位 | 1 | — | 1 |
| 长 2，搬运 | 步数用完 | 12 | 88.7 | 步数用完（形状差 −0.195） | 12 | **26.9** | 步数用完（形状差 −0.016） | 12 | **23.9** | 3 |
| 合计 | 到位 6，出事 0 | | | 到位 6，出事 0 | | | 到位 4，出事 0 | | | 18 |

- 结束时的代价合起来：不规划 15.0，第一版 14.0，第二版 8.7（第二版小，是因为它把两个长的团的形状修回来了；判据数的是到位的条数）。第一版里长 2 的搬运是最后一次决策重做以后的结果（见下面“清单没有写到的一处”）。
- 手工规则的 8 条任务三遍都一样（到位 6 条，其中搬运 3 条；步数用完 2 条）。
- 每一步挑的动作（24 = 沿竖通道往目标那一头搬，26 = 往回搬，23、25 = 横着搬的两个方向；5 / 0 = 零线顺着长轴的线形三对 / 一对（压长），7 = 零线垂直于长轴的线形三对（压圆），6、8 = 斜着的线形三对，2 = 垂直于长轴的线形一对，1 = 斜着的线形一对，4 = 两对的点形）：
  - 圆 1，搬运：不规划 24、24、24、4；第一版 24、24、24、6；第二版 24、24、24、8、25、23、2。
  - 圆 2，搬运：三遍都是 24、24、24。
  - 长 1，搬运：不规划 全关、24、5、5、5、5、0、全关、5、全关、全关；第一版 24、24、24、24、23、26；第二版 24、24、24、24、23、5、5。
  - 长 2，搬运：不规划 24、5、5、5、5、全关、5、0、0、全关、1；第一版 24、24、24、24、8、23、0；第二版 24、24、24、24、5、5、5、5。
  - 圆 2，变形状：不规划、第一版 5、5、5、5、5；第二版 24、5、0、26、6、6、5、5。

**四条判据**（清单在跑之前定的，每版规划器单独判，只看模型的 8 条任务，四条全过才算过；`PLANNERS.json` 的 `criteria`）。

| 判据 | 界线 | 第一版 | | 第二版 | |
|---|---|---|---|---|---|
| 2-1：因为出事、被甩或仿真提前结束而结束的 | 不多于 1 条 | 0 条 | 过 | 0 条 | 过 |
| 6-1：到位的 | 不少于 6 条 | 6 条 | 过 | 4 条 | **没过** |
| 6-2：两个圆的团的搬运 | 都到位 | 都到位（7 步、6 步） | 过 | 圆 1 步数用完（离目标 20.1 微米），圆 2 到位 | **没过** |
| 6-3：两个长的团的搬运结束时离目标位置（不规划 98.6、88.7 微米） | 都不超过 40 微米 | 31.9、26.9 微米 | 过 | 28.1、23.9 微米 | 过 |

第一版四条全过，第二版过两条。清单的规矩是“两版都没过 → 不写，停下报告；只过一版 → 用那一版；两版都过 → 用到位条数多的，一样多用第一版”：`configs/closed_loop_expected.json` 的 `plan.global` 定为 `two_stage`。照清单，第二版没过不调格子、不调重新规划的条件、不加候选。

**两版各是怎么走的**（数在每条任务的 `HISTORY.json` 里）。

- **第一版，长的团。** 只对着位置挑，就一口气搬 4 次（长 1：离目标 150 → 112.5 → 83.5 → 39.8 → 31.3 微米），这是不规划时不肯做的：搬一次形状差就到 −0.21 上下，一个动作的账上不如修形状。一次搬运挪 29–62 微米，候选里没有更小的搬运：离目标 30–40 微米以后再搬就越过去（长 1 的第 4 次只从 39.8 近到 31.3 微米），控制器接着横着搬一次、往回搬一次（长 1：24.9 微米，然后 31.9 微米），进不了 20 微米；形状一路没有管，结束时差 −0.243。长 1 的这 6 次决策和手工规则的一模一样，结束时的状态逐位相同。长 2 搬 4 次到了离目标 20.2 微米（差 0.2 微米），接着对着位置挑了一步斜着的线形三对（8；D = 0.250，“全关”0.255），反而离远到 24.6 微米，再横着搬一次是 27.0 微米，最后一步开线形一对，停在 26.9 微米；手工规则在同一个地方是横着搬一次（19.5 微米）再开一步线形一对，第 11 步到位。
- **第一版，圆的团。** 圆 2 搬 3 次直接到位，和不规划时相同。圆 1 搬 3 次以后离目标 20.2 微米，差 0.2 微米，第一版对着位置挑了一步斜着的线形三对（6），把位置推到 12.1 微米，到位；不规划时这一步挑的是两对的点形（4），16.8 微米。
- **第二版，长的团。** 前 4 次也是搬（和第一版相同），不同的是后面：规划里搬完接着的是顺着长轴的线形声阱，把形状修了回来（长 1 的形状差 −0.282 → −0.039，长 2 −0.270 → −0.016），位置停在 28.1、23.9 微米。两条都是位置差几微米没有进 20 微米，步数用完。
- **第二版，圆 1 的搬运。** 搬 3 次以后离目标 20.2 微米。这时排的规划是“斜着的线形三对一步”（6）；挑动作时离路标最近的却是另一个斜着的线形三对（8），做完离目标 20.4 微米。再排的规划是“横着搬过去、再横着搬回来”（25、23，模型说做完正好到位）：实际离目标先到 52.6 微米、再回到 20.3 微米。最后一步开线形一对，结束在 20.1 微米。
- **第二版，圆 2 的变形状。** 不规划时连开 5 步顺着长轴的线形三对，第 5 步到位，结束时形状差 −0.098（容差 0.1，只富余 0.002）。第二版排的第一份规划是“先搬一次、再开 4 步线形三对”，6 步；搜索是按步数从少到多找的，说明模型连推的结果里没有 5 步以内到位的路（我的猜测：连开 5 步那一条路模型推出来差一点不到 0.1；也可能是它在合并时被丢了，这一轮没有查）。搬了一次以后团的形状没有照模型说的变，后面两次重新规划也没有赶回来，10 步用完，形状差 −0.204。
- **第二版，长的团的变形状。** 两条都是一步到位（压圆的线形三对，7）；不规划时用的是搬运的动作（长 1 往回搬 1 次，长 2 横着搬 1 次再往目标搬 1 次，2 步、4 步）。第二版的路标带着位置，团留在原地的动作离路标更近。

**第二版的每一份规划**（机器上，12 条任务同时做；每条任务的 `plans/plan_XX.json`；“原因”里“没走到”= 实际状态和上一个路标差得超过容差，“用完”= 路标用完了而任务没到位）。

| 任务 | 第几份（已经走了几步） | 原因 | 展开的状态 | 用时（秒） | 规划的动作 | 规划的步数 | 模型说到得了 |
|---|---|---|---|---|---|---|---|
| 圆 1，变形状 | 1（0） | 开头 | 13 | 2.7 | 5、5、5 | 3 | 是 |
| 圆 1，搬运 | 1（0） | 开头 | 8 | 4.4 | 24、24、24 | 6 | 是 |
| | 2（4） | 没走到 | 1 | 0.1 | 24 | 2 | 是 |
| | 3（6） | 用完 | 1 | 0.1 | 6 | 1 | 是 |
| | 4（7） | 用完 | 15 | 2.0 | 25、23 | 4 | 是 |
| | 5（11） | 用完 | 1 | 0.1 | 2 | 1 | 是 |
| 圆 2，变形状 | 1（0） | 开头 | 134 | 23.5 | 24、5、5、5、5 | 6 | 是 |
| | 2（3） | 没走到 | 307 | 37.9 | 0、26、8、5、5、5 | 7 | 是 |
| | 3（7） | 没走到 | 30 | 3.5 | 5、5、5 | 3 | 否 |
| 圆 2，搬运 | 1（0） | 开头 | 7 | 2.8 | 24、24、24 | 6 | 是 |
| 长 1，变形状 | 1（0） | 开头 | 1 | 0.3 | 7 | 1 | 是 |
| 长 1，搬运 | 1（0） | 开头 | 27 | 5.0 | 24、24、24、5 | 7 | 是 |
| | 2（4） | 没走到 | 162 | 21.1 | 24、24、23、5、5 | 8 | 是 |
| | 3（11） | 没走到 | 6 | 1.1 | 5 | 1 | 否 |
| 长 2，变形状 | 1（0） | 开头 | 1 | 0.1 | 7 | 1 | 是 |
| 长 2，搬运 | 1（0） | 开头 | 90 | 16.1 | 24、24、24、24、5 | 9 | 是 |
| | 2（9） | 没走到、用完 | 34 | 3.6 | 5、5 | 2 | 否 |
| | 3（11） | 用完 | 5 | 1.0 | 没有动作 | 0 | 否 |

- 18 份规划：开头 8 份，“没走到”6 份，“用完”5 份（有 1 份两个原因都有）；“没有候选比全关离路标更近”一次也没有出现。
- 规划的步数和实际用的步数：到位的 4 条任务，第一份规划说几步就是几步（3、6、1、1 步）；没到位的 4 条，第一份规划说 6、6、7、9 步到位，实际走完 12、10、12、12 步没有到。
- 长 1 的搬运的第一份规划就是单独量的那一份：同样展开 27 个状态，闭环里 12 条任务同时做，用了 5.0 秒（单独 2.24 秒）。
- 4 份规划模型说“到不了”（剩下的步数里找不到到位的路，取了离目标最近的状态）；长 2 的最后一份规划的终点就是起点（只剩 1 步），这一次决策对着任务的目标挑。

**路标准不准**（只报告；第二版那一遍里有路标的 37 次决策，按“规划里的第 k 个路标”分组；差 = 路标和那次动作做完以后相机看到的状态；`PLANNERS.json` 的 `waypoint_errors`）。

| 规划里的第几个路标 | 次数 | 位置差的中位数（微米） | 形状差的中位数 | 挑的正是规划里那个动作的 |
|---|---|---|---|---|
| 1 | 17 | 3.95 | 0.034 | 15 次 |
| 2 | 11 | 18.69 | 0.035 | 11 次 |
| 3 | 6 | 22.68 | 0.015 | 5 次 |
| 4 | 2 | 19.76 | 0.024 | 2 次 |
| 5 | 1 | 20.29 | 0.053 | 1 次 |

第一个路标是模型从相机看到的状态推一个动作，位置差 4 微米（和第 54 节“一个动作以后”的 4.07 微米差不多）；从第二个起模型是接着自己的回答推的，位置差到了 19–23 微米，就在“重新规划”的界线（20 微米）上；形状差一直在 0.02–0.05，没有跟着变大。

**清单没有把握的三处，是这样做的**（都是我的做法）。

- **一份规划要多久。** 量了：单独一份 2.24 秒；闭环里 18 份在 0.1–37.9 秒，最长的一份展开 307 个状态。没有碰到 300 秒的上限（`plan.seconds_max`），搜索没有缩小。
- **团几乎是圆的时候模型答的朝向。** 模型答的朝向是两个方向数，团越圆这两个数越接近 0。做法是把三份模型的这两个数各自平均以后再读出角度，所以说“几乎是圆的”的那一份分量自然小，没有另设界线。每份规划记了“三份各自的朝向定出的 0° 那一对喇叭和平均朝向定出的不全相同”的状态数：18 份规划问过旋钮的 825 个状态里有 39 个。
- **合并会不会丢掉有用的状态。** 照清单合并，没有改；每份规划记了合并掉的个数（18 份一共 7 764 个，留下的状态一共 1 825 个，展开的 843 个）。合并掉的里面有没有后来有用的，从记录里看不出来；圆 2 的变形状是可能受了它影响的一条（见上）。
- 另外几处清单没有写明的：算旋钮的程序在仿真器的环境里，搜索时把它开成一个一直在的进程，一批状态问一次，不是每批启动一次；同一批里有几个到位的状态，取离目标的距离² 最小的；规划没有动作时对着任务的目标挑；变形状任务的路标也带位置（照清单的字面），“差得超过容差”里位置的界线用搬运任务的 20 微米；第一版记“排了 1 份规划、没有重新规划”。

**清单没有写到的一处：剩下的步数装不下一次搬运。** 第一版那一遍里，长 2 的搬运走了 11 步、只剩 1 步时（离目标 27.0 微米，形状差 −0.222），离路标最近的候选是往回搬（26，D = 0.333；“全关”0.4555；一步的候选里最好的是线形一对 0，D = 0.454）。搬运一个动作要 2 步，`simulate` 把它的第二步写进存档的动作表时越出了表（长的起点的表正好 18 格 = 压实 6 步 + 任务 12 步），程序出错停下：这条任务没有结果，三遍的比较也因此没有算出来。以前没有碰到：不规划的那一遍里只剩一步的决策有 2 次，挑的都不是搬运。

- 清单没有写任务只剩一步时怎么办。照第 52 节定下的做法停下，把数报给了用户，给了三个办法（加一条规矩重做这一次决策；不执行这个动作、就此按步数用完结束；留着这个错、第一版按 7 条任务判）。**用户 12-22 同意第一个：任务剩下的步数装不下的动作不参加挑选**（和第二版搜索里“步数不超过任务剩下的步数”是同一条规矩；模型照样把这些动作答一遍、记下来）。
- 程序改好以后先在笔记本上试了两回（用单独量规划的那条任务的副本，只做一次挑选）：步数够时挑的和机器上的一样（24，D = 6.983）；把任务的步数上限改成 1 时，4 个搬运不再参加，挑的是一步的候选里 D 最小的（7）。
- 机器上只重做了这条任务的最后一次决策（16 秒），再重算第一版那一遍的汇总和三遍的比较。重做的结果：最后一步挑了线形一对（0），任务按步数用完结束，离目标 26.9 微米，形状差 −0.195。前 6 次决策的记录没有动，最后一次除了挑的动作以外也和头一次相同。
- 这条规矩对别的决策没有影响：三遍闭环模型的 109 次决策里，挑了装不下的动作的只有这一次，所以不规划的一遍和第二版的一遍没有重跑。
- 头一次的记录（`HISTORY.json`、选择文件、日志、时间记录、当时的汇总）留在 `data/20261222_run_logs/round7/move_130079_model_first_try/`。任务的 `TIMES.json` 里头一次那回挑选的一条（0.98 秒）拿掉了，换成重做的这一回。

**每次决策用了多少时间**（机器上，12 条任务同时做；模型的任务）。不规划：40 次决策，中位数 1.74 秒，最长 2.70 秒。第一版：31 次决策，中位数 1.91 秒，最长 2.69 秒。第二版：38 次决策，中位数 1.98 秒，最长 39.97 秒；其中排了规划的 18 次中位数 3.94 秒，没排的 20 次中位数 1.52 秒。

**机器上跑的记录**（12-22 14:32 到 14:44 UTC，前后 11 分 22 秒；15:13 另用 17 秒重做一条任务的最后一步；各步的命令在 `data/20261222_run_scripts/round7/README.txt`，日志在 `data/20261222_run_logs/round7/`）。

| 步 | 起止（UTC） | 实际用时 |
|---|---|---|
| 闭环，第一版，16 条（12 条同时） | 14:32:41–14:38:06 | 5 分 25 秒 |
| 核对：第一版的 4 条变形状任务和不规划的一遍 | 14:38:06 | 不到 1 秒 |
| 第二版单独量一份规划 | 14:38:06–14:38:10 | 4 秒（规划本身 2.24 秒） |
| 闭环，第二版，16 条（12 条同时） | 14:38:10–14:44:03 | 5 分 53 秒 |
| 三遍比较（头一次：第一版缺一条任务的结果，出错） | 14:44:03 | 不到 1 秒 |
| 第一版里长 2 的搬运的最后一次决策重做，第一版的汇总，三遍比较 | 15:13:23–15:13:40 | 17 秒（那一步 16 秒） |

**图和动画**（都在笔记本上画）。

- `figures/20261222_global_plan/fig_global_plan.png`（`python -m worldmodel.figures.unit_model planners …`）：a 模型控制的 4 条搬运任务各一小格，离目标位置的距离随走过的步数怎么变，三条线 = 不规划（粗的橙线，垫在下面）、第一版（蓝）、第二版（细的粉线）；线末端的圆点按这条任务怎么结束的上色；浅绿的一带 = 离目标位置 20 微米以内；虚线 = 判据 6-3 的 40 微米，只画在两个长的团上。b 模型的 8 条任务各是怎么结束的，三遍各一组柱。c 第二版的路标准不准：横轴是规划里的第几个路标，左边是位置差、右边是形状差，每个点是一次决策（圆 = 搬运任务，三角 = 变形状任务），粉线是中位数，点线是“超过就重新规划”的界线。
- **闭环里的任务**（整条运行：压实的几步 + 闭环的每一步；脚本 `data/20261221_run_scripts/round5/loop_cases.sh`；动画里的把握是种子 0 一份模型的，控制器用的是三份的平均）：两个长的团的搬运，两版各一段。
  - 第一版：`figures/20261222_closed_loop_two_stage_cases/`——`test_case_run_130071`（连搬 4 次、横着搬、往回搬，停在 31.9 微米，形状没有修）、`test_case_run_130079`（连搬 4 次到离目标 20.2 微米，接着一步斜着的线形三对、横着搬一次、一步线形一对，停在 26.9 微米）。
  - 第二版：`figures/20261222_closed_loop_search_cases/`——`test_case_run_130071`、`test_case_run_130079`（连搬 4 次，再用线形声阱把形状修回来，停在 28.1、23.9 微米）。

**读这些数要知道的几件事。**

- 两个长的团的搬运，两版都没有到位，差的是最后 4–12 微米：一次搬运挪 29–62 微米，候选里没有更小的搬运（带参数的候选照清单不用），到位的容差是 20 微米。最后这一小段怎么走准，这一轮没有解决。
- 第一版在长的团上最多做到和手工规则一样（长 1 上逐位相同）；长 2 上手工规则第 11 步到位（19.7 微米，形状差 −0.146），第一版没有。清单事先写的也是“预期最多和手工规则打平”。
- 第二版的“地图”是学出来的：从第二个路标起位置差 20 微米上下，规划说几步到位，没到位的 4 条任务实际都没有做到；“横着搬过去再搬回来正好到位”这样的规划是模型的误差凑出来的。
- 第一版走到目标的路上不管形状；这一轮长的团一路偏圆 0.2–0.28，没有出事，可是没有判据管这一段。
- 格子（10 微米、0.05）、“一次搬运 32 微米”这三个数是清单定的，没有试别的值；判据没过，照清单不调。
- 路标只有位置和形状，不带面积、不带失败的把握。
- 每一遍只有 8 条模型的任务（4 个起点），到位 6 条对 4 条只差 2 条，没有重复。
- 笔记本和租的机器算出的闭环不是逐字节相同（见上），这一节的三遍都是在租的机器上算的，可以互相比。
- 默认的配置现在带 `plan.global` = `two_stage`。第 54 节的脚本（`data/20261222_run_scripts/round6/closed_loop_depth.sh`）读的是同一份配置，要重算第 54 节的两遍，用它们各自文件夹里存着的 `config.json`。租的机器上那一份配置还是没有 `global` 的（这一轮收尾时只上传了闭环程序），下一轮上传时带上。
- 代价的两个除数、步数上限、到位的容差、界线 0.2、18 个候选、`plan.depth` = 1 都没有动；160 微米一档没有碰；模型没有重训。
- 全部是仿真里的结论。

**各处改了什么。**

- 规划（`worldmodel/planner/closed_loop.py`）：`control` 认 `plan.global`（`two_stage`、`searched`、`followed`、`some_nearer`、`reached_by`；`HISTORY.json` 多 `waypoint`、`plan`、`replanned`、`replan_reason`，`RESULT.json` 多 `plans`，搜索的每份规划写进 `plans/plan_XX.json`）；`cost_of` 认只有位置的目标；模型连推的那一段提成 `rolled_on`，搜索用它从模型自己的回答接着推；算旋钮的那一段提成 `knob_maker`，新命令 `knobs` 是搜索用的一直在的旋钮进程（`ahead` 改成用它，输出不变）；`run` 在 `search` 时把机器的设置文件交给 `control`；新命令 `planners` 做三遍的比较。`control` 挑动作时，任务剩下的步数装不下的动作不参加（`unfit`；不多记新的项）。不写 `plan.global` 时和以前逐字节相同（同一台计算机上；只在“只剩一步时本来会挑搬运”的时候不同，存着的各遍里没有这样的决策）。
- 配置：`configs/closed_loop_expected.json` 的 `plan` 加 `global` = `two_stage` 和第二版用的四个数 `cell_um`、`cell_ln`、`step_um`、`seconds_max`，`criteria` 加 `reached_min`、`round_move_tasks`。
- 图：`worldmodel/figures/unit_model.py` 加 `planners`；`ahead` 里画“离目标的距离”和“怎么结束”的两段提成 `away_panels`、`ended_bars` 两处共用（第 54 节的图重画出来逐像素相同）。
- 脚本：`data/20261222_run_scripts/round7/`（`README.txt` 是各步的命令；`closed_loop_global.sh` 只换 `plan.global` 跑一遍闭环；`first_plan.sh` 单独量一份规划；`same_as_before.py` 比两遍闭环的任务是不是相同）；重做那一步的脚本和头一次的记录在 `data/20261222_run_logs/round7/`（`redo.sh`、`move_130079_model_first_try/`）。
- 同步：`tools/sync_to_github.py` 的清单加这一节画成动画的任务（两遍闭环各两条）。

**文件在哪里。**

- 数据：`data/20261222_closed_loop_two_stage/`（第一版）、`data/20261222_closed_loop_search/`（第二版；`PLANNERS.json` 是三遍的比较，每条模型任务的 `plans/` 是它的各份规划）、`data/20261222_search_first_plan/`（单独量的一份规划）。不规划的一遍是第 54 节的 `data/20261222_closed_loop_tolerance/`。
- 脚本和日志：`data/20261222_run_scripts/round7/`、`data/20261222_run_logs/round7/`（`pipeline.log` 是 14:32–14:44 的那一趟，`planners_first_try.log` 是头一次出错的三遍比较，`redo.sh`、`redo.log`、`planners.log` 是 15:13 的重做；日志里机器上的用户名换成了 `<user>`）。
- 图和动画：`figures/20261222_global_plan/`、`figures/20261222_closed_loop_two_stage_cases/`、`figures/20261222_closed_loop_search_cases/`。
- 全部运行结束以后 12-22 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的代码、配置、脚本、机器上的日志、两遍闭环和单独量的那一份规划每条任务的决策记录、各份规划和每条运行的记录、旋钮、样本，图的 PNG、四段例子动画（mp4 和最后一刻的 PNG），和画成动画的四条闭环任务各自的全部文件。不带的同前几轮：图的 `.pdf`、`cases/` 里一步检验的预测结果、粒子位置和跟踪结果、起点的存档。

## 56. 改动清单（第八轮）“规划只出状态，连推放进控制”：规划层改成只交一张路标表，默认的表和第一版规划器在 31 个决策点上全部相同；控制器看两个动作、每个动作之后都算分的那一遍，每一步挑的动作和只看一个动作时逐个相同（到位 6 条，判据 8-3 没过）；搬运的提前量 10、20、30 微米都不出事、挪多远跟着提前量走，可是落点偏差只有 10 微米一档在界线以内（20、30 微米是 12.4、15.5 微米，现在用的 40 微米自己是 16.9 微米），照清单“自动调提前量”不成立；报给用户以后，把用自动调的两遍闭环当作只报告的试验补跑了：到位的任务从 6 条变成 7 条、没有出事，长 2 的搬运第一次到位，长 1 的位置进到离目标 4.3 微米、可是步数用完；这一节里默认的配置没有改，用户随后把自动调提前量定成了默认、把搬运任务的步数上限放宽到 20 步（第 57 节）（2026-12-22；分叉和闭环在另租的机器上跑，核对、图和动画在笔记本上）

**这一节做了什么。** 第 55 节留下的事：第一版规划器（先到位置、再修形状）把两个长的团搬到了离目标 27–32 微米，可是一次搬运挪 40 微米上下，团在目标旁边来回跳，进不了 20 微米。用户 12-22 的清单（第八轮，第三版）先把两层的分工定下来——**规划层只回答“团要到哪、变成什么样”，交出一张路标表，不排动作、不用模型；控制层回答“现在按哪个声阱”，模型的预测全部在这一层用**——再给控制层补两样东西。模型不重训（`models/20261222_unit_tolerance`）。

- **改动 1，路标表。** 规划层的产出是一张**路标表**：按先后排好的一列路标，每个路标写它管哪些量（位置、形状，或者两样都管）和各自的目标值、容差（不写 = 任务的容差）、**保持**不保持（到了以后还要不要一直满足）；表的最后一个路标总是任务的目标。控制层照一条**走表的规则**定每次决策的“当前路标”：记一个指针，任务开始时指第一个路标；指针指的路标到了（它管的量都在容差里）就往下挪，挪到第一个还没到的，或者最后一个，只往下不往回；当前路标 = 指针前面标了“保持”而此刻不满足的头一个路标，没有就是指针指的那个。`plan.global = two_stage` 现在表示默认的表：搬运任务两个路标（第一个只管位置、保持，第二个是任务的目标），变形状任务一个路标（任务的目标）。别的顺序可以直接写在配置的 `plan.waypoints` 里，这一轮没有跑别的表。第二版规划器（`search`）不再往下做，程序和第 55 节的记录留着。
- **改动 2，往前看两个动作时每个动作之后都算分**（`plan.score = running`；不写 = `end`，第 54 节只看终点的算法，结果和以前逐字节相同）。记 D0 = 此刻离当前路标的距离²，D1(a) = 做完候选 a 以后的，D2(a, b) = 再做完 b 以后的。V(a) = D1(a) 和留下的各个 D2(a, b) 里最小的；**a 的分 = D1(a) + V(a)**；“全关”的分 = D0 +（D0 和各个参加的 a 的 D1 里最小的）；取分最小的 a，它的分不比“全关”小就全关；只执行 a，下一步看了相机重新算。留下的串：a 的把握、一串的把握都不超过界线 0.2；a 装得进任务剩下的步数（第 55 节的规矩），b 装得进做完 a 以后剩下的步数。两个动作都对着此刻的当前路标打分，只看两个动作。每一串两个动作以后模型说的位置和 ln(长 ÷ 宽) 也记进每一步的记录。
- **改动 3，搬运的提前量按离路标还差多远自动调。** **提前量** = 搬运头一步那条零线放在团心前方多远，现在固定 40 微米。规则（只对模型控制的任务、四个搬运候选 23–26，每次决策重新算）：d = 当前路标的位置减团心的位置在这个候选的搬运方向上的分量；d > 0 时提前量 = d，最多 40 微米，最少一个**下限**；d ≤ 0 或者当前路标不管位置时仍是 40 微米；看两个动作时第二个动作的提前量按模型预测的团心算。候选还是 18 个。配置里是任务的 `transport.ahead_min_um`（下限；写了才自动调，默认的配置没有写）。清单定的做法是**先量、后用**：先在 12 个进训练的 130 微米起点上算一批分叉，量提前量 10、20、30 微米的搬运各是什么样（**能力表**），照四条事先定好的判据（T1–T4）看哪几档“可用”、下限取多少；30 微米一档可用，才在闭环里用。
- 闭环比四遍：A（基线，看一个动作、提前量 40 微米）= 第 55 节第一版那一遍，不重跑；B = 看两个动作、每个动作之后都算分、提前量 40 微米，一定跑；C = 看一个动作、提前量自动调，D = 看两个动作、提前量自动调，清单定的是这两遍只在“自动调成立”时跑。每一遍三条判据（8-1 不出事、8-2 不退步、8-3 到位不少于 7 条），三条都过才算“可用”。
- 这一轮的经过：先跑了 B 和分叉。能力表的结论是自动调不成立，照清单没有跑 C、D，把数报给了用户；我的建议是把 C、D 当作只报告、不改默认的试验各跑一遍（下限用唯一过了 T3 的 10 微米），**用户 12-22 同意**，于是补跑了这两遍。

**结果。**

- **改动 1 通过核对。** 把第 55 节第一版那一遍模型的 31 个决策点的状态交给走表的规则：当前路标 31 个相同，0 个不同（笔记本上、租的机器上各做了一次）。默认的配置在新、旧程序下重算一条任务，除了新记的指针以外内容相同。
- **B 没有带来变化，不算“可用”。** 模型的 8 条任务一共 31 次决策，B 每一次挑的动作都和 A 相同，所以 16 条任务的仿真结果逐字节相同：到位 6 条，出事 0 条，两个长的团的搬运照旧步数用完，停在离目标 31.9、26.9 微米。判据 8-1、8-2 过，8-3（到位不少于 7 条）没过。每次决策用的时间从中位数 1.9 秒变成 7.9 秒。
- **提前量 10、20、30 微米的搬运都能做，挪多远跟着提前量走**：144 次搬运里出事的都是 0 次；步长的中位数 7.6、17.3、28.0 微米（提前量的 0.76、0.87、0.93 倍；40 微米一档 39.8 微米，0.99 倍）；默认模型不用重训就答得出（位置误差的中位数 5.0、6.2、6.4 微米，没有一次被界线挡掉）。
- **可是落点不够稳，判据 T3 只有 10 微米一档过。** 落点偏差（这一次的位移和同一提前量的位移中位数差多远）的 75 % 分位：10 微米一档 8.2 微米，20 微米一档 12.4 微米，30 微米一档 15.5 微米，界线是 10 微米。现在用的 40 微米一档自己是 16.9 微米。
- **照清单，自动调提前量不成立**（30 微米一档的 T3 没过），下限没有定；清单写的是“最后一段怎么办交回用户定”。用户后来的判断是 T3 的界线定错了（第 57 节）。
- **补跑的 C、D（只报告，下限 10 微米）：到位 7 条，没有出事，三条判据都过。** 长 2 的搬运第一次到位（第 4 次搬运的提前量 29.7 微米，落在离目标 12.8 微米，再开一步线形声阱修形状，9 步到位）；长 1 的位置进到了离目标 4.3 微米（A 是 31.9 微米），可是进圈时 12 步正好用完，形状没来得及修，仍算步数用完；圆 1 的搬运照样到位，多用 1 步（8 步对 7 步）。A 里到位的 6 条都还到位。
- **D 和 C 每一步挑的动作相同**，仿真结果逐字节相同；D 每次决策多用 6 秒多。往前看两个动作在有、没有自动调提前量的两种情形下都没有改变任何一次选择。
- **这一节里默认没有改**：`configs/closed_loop_expected.json` 当时仍是看一个动作（`plan.depth` = 1）、提前量固定 40 微米、18 个候选、默认的路标表，因为 C 是在清单的闸门（T3）之外跑的，要不要把它定成默认交给了用户。**用户 12-22 定了**（第 57 节）：自动调提前量定为默认（`transport.ahead_min_um` = 10），往前看两个动作不启用，搬运任务的步数上限从 12 步放宽到 20 步。
- 实际用时：B 那一遍 6 分 4 秒；144 个分叉的仿真 34 分 42 秒（清单估的是约一个半小时）；C 5 分 1 秒，D 5 分 36 秒。

**先做的核对**（不算新的仿真数据；笔记本上是把几条任务重算一遍核对程序）。

- **清单要求的重放**（`closed_loop.py` 的 `replay`；`data/20261222_closed_loop_running/REPLAY.json`）：31 个决策点，31 个相同。要说明的一点：这份记录里指针一次也没有往下挪过（8 条任务每个决策点的当前路标都是表里的第一个——变形状任务的表只有一个路标，搬运任务到位的两条是位置一进圈任务就到位了，没到位的两条位置一直没进圈），所以重放考到的只是“指针不动”的情形。
- **补的一项**（我的做法）：随机造 48 000 个状态，新的走表规则和第七轮写死的 `two_stage` 各走一遍，当前路标全部相同；其中指针往下挪 708 次，当前路标落在指针前面（保持的路标被破坏）4 851 次。
- **看两个动作、不写 `plan.score`**：圆 1、长 2 的变形状两条任务新、旧程序各算一遍，`HISTORY.json`、`RESULT.json`、选择文件 8 个逐字节相同，候选的旋钮、相机看到的样本、第二个动作的旋钮文件也相同。
- **默认的配置**：圆 2 的搬运新、旧程序各算一遍（挑的都是 24、24、24，6 步到位），去掉新记的 `pointer` 以后内容相同。
- **`running`**：圆 2 的搬运算一遍，照记录里的 D1、D2 把每个候选的分、V、“全关”的分和挑的动作重算，全部相同。
- **自动调提前量**（下限先用 20 微米试）：记录的提前量和照规则重算的在每一次决策上相同，第二个动作的提前量和按预测的团心重算的相同，交给仿真器的零线位置就是记录的提前量；手工规则的任务不调。头一回试出一处错：出候选的那一步用的是相机数据的单精度数，控制那一步用双精度，头一次决策时团心正好在路标的横向位置上（差 0），两边一个算成 0、一个算成百万分之一微米，提前量一个是 40、一个是下限；改成两边都用双精度以后每一步都对得上。
- **步数装不下的串**：把长 1 的搬运的步数上限改成 3 试了一遍：剩 3 步时 16 串因为装不下被去掉，剩 1 步时四个搬运不当第一个动作、117 串被去掉；分数照记录重算相同。

**能力表**（`data/20261222_lead_forks/CAPABILITY.json`、`CAPABILITY.npz`；`transport.py` 的 `capability`）。12 个进训练的 130 微米起点（圆的 6 个：130023、130031、130087、130095、130103、130111；长的 6 个：130039、130047、130119、130127、130135、130143），四个方向的搬运，一个分叉只用一个提前量、同一个方向连着搬 3 次（6 步），做法同第 51 节的搬运分叉，只换提前量（`configs/lead_forks.json`）。3 个提前量 × 12 × 4 = 144 个分叉，864 步，每个提前量 144 次搬运，全部算完，没有报错。40 微米一行是同样 12 个起点上已有的 48 个分叉（第 51 节的 16 个、第 53 节的 32 个），没有重算。一次搬运（两步）算一个样本；单位微米。

| 提前量 | 步长：中位数（四分位） | 步长 ÷ 提前量 | 横向偏（绝对值的中位数） | 落点偏差：中位数 | 落点偏差：75 % 分位 | 形状变化：圆的起点 | 形状变化：长的起点 | 出事 | 模型的位置误差（中位数） | 没出事的里被界线挡掉 |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 7.6（4.3–11.8） | 0.76 | 3.3 | 6.2 | **8.2** | −0.004 | −0.022 | 0 | 5.0 | 144 次里 0 次 |
| 20 | 17.3（13.0–22.7） | 0.87 | 4.4 | 8.8 | **12.4** | −0.005 | −0.035 | 0 | 6.2 | 144 次里 0 次 |
| 30 | 28.0（20.7–34.1） | 0.93 | 5.9 | 11.5 | **15.5** | +0.005 | −0.016 | 0 | 6.4 | 144 次里 0 次 |
| 40（现在用的） | 39.8（32.8–45.9） | 0.99 | 6.7 | 12.3 | **16.9** | +0.001 | −0.046 | 0 | 7.0 | 144 次里 0 次 |

- 步长 = 沿指令方向的位移；横向偏 = 垂直于指令方向的位移；落点偏差 = 这一次的位移（沿、横两个数）离同一提前量 144 次的位移中位数多远；形状变化 = ln(长 ÷ 宽) 的变化的中位数；出事按第 54 节的规则判；“模型的位置误差”= 默认模型（三份的平均）从搬运前相机看到的状态连推两步，说的位置和真实的差。
- 连着 3 次里的第 1、2、3 次分开看，没有越走越偏：落点偏差的 75 % 分位依次是 7.5、9.6、7.8（提前量 10），12.3、13.9、11.8（20），14.5、16.7、14.6（30），16.9、16.0、17.1（40）；步长的中位数 7.3、6.8、8.2，16.3、16.9、19.2，26.4、28.7、28.5，36.4、38.9、41.8。
- **长的团头一次搬运就变圆，和提前量没有关系**：长的起点上第 1 次搬运的形状变化是 −0.252、−0.265、−0.218、−0.221（提前量 10、20、30、40），第 2、3 次都在 ±0.04 以内。所以把提前量调小保不住形状。
- 落点散，不是哪个方向或者哪种团带偏的：把落点偏差改成和“同一提前量、同一方向”的中位数比，75 % 分位是 8.7、12.1、15.7、16.6 微米，没有变小；圆的起点和长的起点分开算也差不多（提前量 30：15.5、15.6 微米）。
- 模型比“照中位数猜”准一些：模型的位置误差的 75 % 分位是 7.6、8.7、10.3、11.1 微米（提前量 10、20、30、40），同样四档的落点偏差是 8.2、12.4、15.5、16.9 微米。
- 提前量 10 微米一档 144 次里有 9 次是往回走的（步长小于 0），20 微米 1 次，30 微米 2 次，40 微米 0 次。

**一个提前量算不算“可用”**（四条判据是清单在跑之前定的，都过才算；`CAPABILITY.json` 每一档的 `criteria`）。

| 判据 | 界线 | 提前量 10 | 提前量 20 | 提前量 30 |
|---|---|---|---|---|
| T1 安全：144 次里出事的次数 | 不多于 40 微米一档的（0 次） | 0 次，过 | 0 次，过 | 0 次，过 |
| T2 跟着零线走：步长的中位数 ÷ 提前量 | 0.7–1.5 | 0.76，过 | 0.87，过 | 0.93，过 |
| T3 落点稳：落点偏差的 75 % 分位 | 不超过 10 微米（到位容差的一半） | 8.2，过 | 12.4，**没过** | 15.5，**没过** |
| T4 模型不用重训就答得出：位置误差的中位数；没出事的搬运里被界线挡掉的 | 不超过 10 微米；不超过一成 | 5.0，0 %，过 | 6.2，0 %，过 | 6.4，0 %，过 |
| 可用 | | 是 | 否 | 否 |

清单的规矩：下限 = 从 30 微米往下数、连着可用的最小的那一档；30 微米可用 → 自动调成立，跑 C、D；30 微米只差 T4 → 不跑，下一轮把这批分叉加进训练；**30 微米的 T1、T2 或 T3 不满足 → 自动调不成立，不跑 C 和 D，报数，最后一段怎么办交回用户定**。这一轮是最后一种：30 微米一档只差 T3，所以下限没有定（`CAPABILITY.json` 的 `auto_lead` = `does not hold`）。门槛照清单“跑完以后不调”，这个结论没有动；后面补跑的 C、D 是用户同意的只报告的试验，下限 10 微米是报给用户时说明的取法（唯一过了 T3 的一档），不是照清单的规矩定出来的。

**闭环四遍**（同一台租的机器、同样 16 条任务、同样 12 条同时做；每一遍用的配置在各自文件夹的 `config.json`）。A = `data/20261222_closed_loop_two_stage/`（第 55 节，没有重跑）；B = `data/20261222_closed_loop_running/`；C = `data/20261222_closed_loop_lead/`；D = `data/20261222_closed_loop_running_lead/`（C、D 的 `transport.ahead_min_um` = 10）。模型的 8 条任务，B 每一条都和 A 相同，D 每一条都和 C 相同，所以表里两两并成一栏：

| 任务 | A、B：怎么结束 | 步 | 离目标位置（微米） | 形状差 | 挑的动作 | C、D：怎么结束 | 步 | 离目标位置（微米） | 形状差 | 挑的动作（括号里是搬运用的提前量，微米） |
|---|---|---|---|---|---|---|---|---|---|---|
| 圆 1，变形状 | 到位 | 3 | — | −0.086 | 5、5、5 | 到位 | 3 | — | −0.086 | 5、5、5 |
| 圆 1，搬运 | 到位 | 7 | 12.1 | +0.058 | 24、24、24、6 | 到位 | 8 | 16.1 | +0.011 | 24、24、24、24（40、40、40、16.3） |
| 圆 2，变形状 | 到位 | 5 | — | −0.098 | 5、5、5、5、5 | 到位 | 5 | — | −0.098 | 5、5、5、5、5 |
| 圆 2，搬运 | 到位 | 6 | 18.3 | −0.021 | 24、24、24 | 到位 | 6 | 18.3 | −0.021 | 24、24、24（40、40、40） |
| 长 1，变形状 | 到位 | 2 | — | +0.071 | 26 | 到位 | 2 | — | +0.071 | 26（40） |
| 长 1，搬运 | 步数用完 | 12 | 31.9 | −0.243 | 24、24、24、24、23、26 | 步数用完 | 12 | **4.3** | −0.225 | 24、24、24、24、23、26（40、40、40、33.2、31.3、19.0） |
| 长 2，变形状 | 到位 | 4 | — | +0.058 | 23、24 | 到位 | 4 | — | +0.058 | 23、24（40、40） |
| 长 2，搬运 | 步数用完 | 12 | 26.9 | −0.195 | 24、24、24、24、8、23、0 | **到位** | 9 | 12.5 | −0.072 | 24、24、24、24、5（40、40、40、29.7） |
| 合计 | 到位 6，步数用完 2，出事 0 | | | | 31 次决策，搬运 20 次 | 到位 7，步数用完 1，出事 0 | | | | 29 次决策，搬运 20 次，其中 5 次的提前量小于 40 微米 |

- **B 和 A**：31 次决策挑的动作全部相同，16 条任务每一条的样本、轨迹、旋钮文件逐字节相同。**D 和 C**：29 次决策挑的动作全部相同，16 条任务同样逐字节相同。四遍里手工规则的 8 条任务的 `RESULT.json` 都和 A 的逐字节相同（手工规则不调提前量）。C 和 A 比，模型的 8 条任务里 5 条的仿真结果逐字节相同（4 条变形状和圆 2 的搬运：用到的提前量都是 40 微米），变了的是另外 3 条搬运。
- **往前看两个动作为什么没有变化**：在 B 的 31 个、D 的 29 个决策点上，分（D1 + V）最小的候选就是 D1 最小的那个。A 已经是对着路标挑的：搬运任务的第一个路标只管位置，“先修形状还是先搬”这种分不出先后的情形在 A 里就没有出现（两个圆的团 6、7 步到位），`running` 没有东西可改。清单事先写的预期也是“长团最后二三十微米主要靠改动 3，往前看两个动作单独用估计解决不了”。
- **A、B 里两个长的团在目标旁边是怎么跳的**（位置是相对目标的沿、横两个数，微米）：长 1 搬完 4 次在（+9，−30），横着搬一次到（+24，+7）——横向挪了 37，沿通道也多走了 15——再往回搬一次，停在离目标 31.9 微米；长 2 搬完 4 次在（+9，−18），开一步线形三对以后（+11，−22），横着搬一次到（+24，+13），再开一步线形一对，停在 26.9 微米。两条的位置一次也没有进 20 微米的圈。
- **C、D 里的长 2**：前 3 次搬运和 A 相同（提前量都是 40 微米），这时离目标的沿通道方向还差 29.7 微米，第 4 次的提前量就是 29.7 微米：团从（−30，−4）到（+1，−13），离目标 12.8 微米，第 8 步进圈（A 的第 4 次用 40 微米，落在 20.2 微米，差 0.2 微米没进）。指针往下挪到任务的目标——**这是走表的指针头一回在闭环里往下挪**——接着开一步顺着长轴的线形三对，形状差从 −0.21 修到 −0.072，第 9 步到位。
- **C、D 里的长 1**：第 4 次的提前量 33.2 微米，团到（+2，−31），沿通道方向对准了，横向还差 31 微米；第 5 次横着搬（提前量 31.3 微米）：横向挪了 24，沿通道又多走了 17，到（+19，−7），离目标 20.3 微米，差 0.3 微米没进圈；第 6 次往回搬（提前量 19.0 微米）走了 17 微米，到（+2，−4），离目标 4.3 微米。这时 12 步用完，形状差 −0.225（容差 0.15），没有步数修形状，任务算步数用完。
- **C、D 里的圆 1**：搬 3 次以后离目标 20.2 微米（同 A）。A 这时挑的是一步斜着的线形三对，到 12.1 微米；C 挑的是再搬一次，提前量 16.3 微米，团实际沿通道走了 30.2 微米，越过目标 14 微米，停在离目标 16.1 微米，到位，比 A 多用 1 步。这一次步长是提前量的 1.9 倍。
- 挑中的 5 次小提前量的搬运（16.3、19.0、29.7、31.3、33.2 微米）沿指令方向实际走了 30.2、17.0、31.0、24.2、35.4 微米。下限 10 微米只出现在没被挑中的方向上，没有哪一次挑中的搬运用到它。

**三条判据**（清单在跑之前定的，只看模型的 8 条任务；`data/20261222_closed_loop_running/COMPARED.json`，`closed_loop.py` 的 `compared`）。

| 判据 | 界线 | B | | C | | D | |
|---|---|---|---|---|---|---|---|
| 8-1 不出事：因为出事、被甩或仿真提前结束而结束的 | 0 条 | 0 条 | 过 | 0 条 | 过 | 0 条 | 过 |
| 8-2 不退步：A 里到位的 6 条 | 仍然全部到位 | 6 条都到位 | 过 | 6 条都到位 | 过 | 6 条都到位 | 过 |
| 8-3 有用：到位的 | 不少于 7 条 | 6 条 | **没过** | 7 条 | 过 | 7 条 | 过 |
| 三条都过 | | 否 | | 是 | | 是 | |

- B 不算可用。C、D 三条都过。
- **默认没有照这张表改。** 清单“默认用哪个”的规矩（有可用的取到位条数最多的，一样多取简单的，次序 C、B、D）点的是 C，`COMPARED.json` 的 `default` 一项记的也是 `lead`；可是清单同时定了 C、D 只在能力表说“自动调成立”时才跑，这一轮它们是在这道闸门之外、经用户同意当作只报告的试验跑的。两条规矩在这里指向不同，清单没有写这种情形，照“清单没写到的情形：先停下，报数，给方案”，这一节里配置没有动，报给了用户。用户的决定是越过 T3 这道闸门、把 C 的做法定成默认（理由和经过在第 57 节）。

**只报告、不作判据的几样。**

- 每次决策用的时间（机器上，12 条任务同时做，模型的决策；中位数 / 最长，秒）：A 1.91 / 2.69（31 次）；B 7.86 / 12.32（31 次）；C 1.77 / 2.50（29 次）；D 8.17 / 17.51（29 次）。第 54 节看两个动作时是 6.4 秒。
- 模型说的位置、形状和真实的差（中位数）。一个动作以后：A、B 7.9 微米、0.035（31 次），C、D 7.7 微米、0.039（29 次）。两个动作以后（只算挑中的那一串、而且下一步真的做了 b 的）：B 13.3 微米、0.032（18 次），D 16.4 微米、0.037（19 次）。
- 两条长团的搬运，位置第一次进圈是第几步、进圈以后用了几步：A、B 都没有进过圈；C、D 里长 1 第 12 步进圈、之后 0 步（步数正好用完），长 2 第 8 步进圈、之后 1 步修形状到位。
- 各种动作挑了几次：A、B 是 24 号 15 次、23 号 3 次、26 号 2 次（搬运共 20 次），5 号 8 次，0、6、8 号各 1 次；C、D 是 24 号 16 次、23 号 2 次、26 号 2 次（搬运共 20 次），5 号 9 次。
- C、D 里每次搬运用的提前量：见上面的表；20 次里 15 次是 40 微米，5 次在 16.3–33.2 微米。

**清单和数据对不上的地方。**

- **T3 的界线（10 微米）比现在用的搬运自己的落点偏差还严。** 清单的依据是“零线放得近，横向偏得也少”，这一条量出来是对的（横向偏 3.3、4.4、5.9、6.7 微米，落点偏差的 75 % 分位 8.2、12.4、15.5、16.9 微米，都是提前量越小越小）；可是 40 微米一档自己就是 16.9 微米，要到 10 微米以内只有 10 微米一档做得到。照 T1、T2、T4 三条，三档都过。
- **能力表说“不成立”，闭环里却多到位了 1 条。** T3 是拿分叉间接推断“自动调在闭环里行不行”，补跑的 C、D 是直接看：到位 6 → 7 条，没有出事，没有一条变差到不到位。两边对不上；闭环只有 8 条任务，多 1 条本身说明不了多少（清单的局限里也这么写），所以这里只照实记下，不由此改 T3 的结论。
- **步长比提前量略小，提前量越小差得越多**：0.76、0.87、0.93、0.99 倍。清单写的“提前量 20 微米挪约 22 微米”是第 50 节 4 个起点上的数，这一回 12 个起点上是 17.3 微米。清单说稳定地偏多偏少这一轮不修正、只报数。
- **分叉的仿真用了 34 分 42 秒**（28 个同时算），清单估的约一个半小时。
- **B 和分叉没有并行**（我的做法）：清单说可以同时算；分开是为了 B 每次决策的秒数能和 A 比。
- 清单依据里“三遍闭环 28 次搬运沿指令方向平均挪 41 微米、横向偏的中位数 7 微米”，这一回 40 微米一档 144 次是 39.8、6.7 微米，对得上。

**清单没有写明、我自己定的几处**（都是我的做法）。

- 新分叉的候选号用 111–122（提前量 10：111–114，20：115–118，30：119–122，每四个依次是四个搬运方向），只是记账用的号，免得以后并进训练数据时和已有的分叉重号；闭环里候选还是 18 个，自动调的提前量不占新的号。
- 落点偏差里“同一个提前量的位移中位数”取的是四个方向、12 个起点、3 次合在一起的 144 次，位移先转到“沿指令方向、垂直于指令方向”两个数再比。按方向分开算结果差不多（见上）。
- “模型答得怎样”里，第二步的旋钮用的是分叉里真正按下的那一组；闭环里控制器用的是按搬运前的团心算的一组，所以同一次搬运两边说的位置会差几微米（在一条存着的任务上比过，头一步的失败把握相同，两步以后的位置差 5 微米上下）。
- “b 装得进做完 a 以后剩下的步数”和多记的两项只在 `running` 下起作用，这样 `end` 才和以前逐字节相同。
- 提前量的规则在 d = 0 处是断开的（d 稍大于 0 取下限，d ≤ 0 取 40 微米）；两边都用双精度算以后，任务开头团心正好在路标的横向位置上时，横着搬的两个候选里会有一个因为百万分之一微米的差取到下限。照规则的字面留着，没有另加界线。
- 判据 8-1 的“出事”数的是因为出事、被甩或仿真提前结束而结束的任务（同第 55 节的 2-1）。
- 自动调提前量只对 `plan.global` 不是 `search` 的模型任务起作用。
- 补跑的 C、D 的下限取 10 微米：清单的规矩（从 30 微米往下数连着可用的最小一档）在 30 微米不可用时定不出下限，10 微米是唯一四条都过的一档，报给用户时写明了，用户同意。

**机器上跑的记录**（12-22 UTC；第一趟 17:18 到 17:59，前后 40 分 51 秒；用户同意以后的第二趟 18:52 到 19:02，前后 10 分 37 秒；各步的命令在 `data/20261222_run_scripts/round8/README.txt`，日志在 `data/20261222_run_logs/round8/`）。

| 步 | 起止（UTC） | 实际用时 |
|---|---|---|
| 重放走表的规则（31 个决策点） | 17:18:39 | 不到 1 秒 |
| 闭环 B，16 条（12 条同时） | 17:18:39–17:24:43 | 6 分 4 秒 |
| 分叉，4 个起点 × 12 种（48 个，28 个同时） | 17:24:43–17:36:24 | 11 分 41 秒 |
| 分叉，8 个起点 × 12 种（96 个，28 个同时） | 17:36:24–17:59:25 | 23 分 1 秒 |
| 汇总成样本 | 17:59:25–17:59:26 | 1 秒 |
| 能力表 | 17:59:26–17:59:30 | 4 秒 |
| 闭环 C，16 条（12 条同时） | 18:52:10–18:57:11 | 5 分 1 秒 |
| 闭环 D，16 条（12 条同时） | 18:57:11–19:02:47 | 5 分 36 秒 |

**图和动画**（都在笔记本上画）。

- `figures/20261222_state_waypoints/fig_lead_capability.png`（`python -m worldmodel.figures.unit_model capability …`）：a 每次搬运一个点，步长对提前量（10、20、30、40 微米），蓝 = 圆的起点、橙 = 长的起点，粗横线 = 中位数，虚线 = “步长 = 提前量”；b 同样的点画落点偏差，粗横线 = 中位数，三角 = 75 % 分位，点线 = 判据 T3 的 10 微米。
- `figures/20261222_state_waypoints/fig_state_waypoints.png`（`… paths …`）：两条长团的搬运在四遍闭环里走的路线，相对目标位置；左 = 整条路线，右 = 目标附近放大；浅绿的圆 = 离目标位置 20 微米以内；线末端的圆点按这条任务怎么结束的上色。四条线一条比一条细、叠着画：A（蓝，最粗）和 B（橙）完全重合，C（粉）和 D（黑，最细）完全重合，前 3 次搬运四遍都相同。
- **闭环里的任务**（整条运行：压实的几步 + 闭环的每一步；脚本 `data/20261221_run_scripts/round5/loop_cases.sh`；动画里的把握是种子 0 一份模型的，控制器用的是三份的平均）：
  - B：`figures/20261222_closed_loop_running_cases/`——`test_case_run_130055`（圆 1 的搬运：连搬 3 次到离目标 20.2 微米，再开一步斜着的线形三对，12.1 微米，到位）、`test_case_run_130079`（长 2 的搬运：连搬 4 次以后在目标旁边跳，停在 26.9 微米）。B 每一步挑的动作和 A 相同，所以长 2 的这一段和第 55 节第一版的那一段是同一条路。
  - C：`figures/20261222_closed_loop_lead_cases/`——`test_case_run_130071`（长 1 的搬运：后 3 次搬运的提前量 33.2、31.3、19.0 微米，位置进到离目标 4.3 微米，步数用完，形状没有修）、`test_case_run_130079`（长 2 的搬运：第 4 次搬运的提前量 29.7 微米，进圈，再开一步线形三对修形状，9 步到位）。
  - D：`figures/20261222_closed_loop_running_lead_cases/`——`test_case_run_130055`（圆 1 的搬运：第 4 次是提前量 16.3 微米的搬运，越过目标 14 微米，停在 16.1 微米，到位）。D 每一步挑的动作和 C 相同。

**读这些数要知道的几件事。**

- 默认的配置下两个长的团的搬运没有往前走（A、B 都停在 27–32 微米）。自动调提前量在补跑的两遍里把两个长的团的位置都送进了圈（12.5、4.3 微米），其中一条到位；这是 4 个起点、8 条任务、每遍只跑一次的结果，没有重复，多到位的也只有 1 条。
- 能力表和闭环给的是两种不同的证据：落点偏差量的是“和中位数比”，T3 的 10 微米没有数据可以事先校准（清单自己写了），照清单跑完以后不调；控制器用的是模型对这一次搬运的预测（比照中位数猜准一些，见能力表下面），每一步还会看相机重新挑。
- 小提前量的搬运在闭环里也会走偏：圆 1 那一次提前量 16.3 微米实际走了 30.2 微米；长 1 横着搬的那一次沿通道多走了 17 微米。这几次都没有把任务带坏，但样本只有 5 次。
- 长 1 差的已经不是位置，是步数：位置第 12 步才进圈，没有步数修形状。清单的局限里写的“12 步对长团仍不宽裕”在这里应验了；任务的定义这一轮照清单没有动，步数上限是第 57 节放宽的。
- C、D 用的下限 10 微米没有被任何一次挑中的搬运用到（挑中的最小是 16.3 微米），所以这两遍没有考到“提前量压到下限”的情形。
- 长的团头一次搬运就变圆 0.22–0.27，哪一档提前量都一样；搬运任务还要求形状和起点相差不超过 0.15，所以长的团进了圈以后还得修形状，12 步不宽裕（清单的估算：4 次搬运 8 步，再修形状 2–3 步）。
- 提前量只量了 10、20、30 三个值，都在 130 微米一档、进训练的起点上；闭环用的是 4 个没见过的检验起点，这一轮没有在它们上面算分叉。
- 能力表是仿真里的，到真机上要用相机重新量。
- 重放只考到指针不动的情形，指针往下挪和“保持”的路标被破坏以后回头，是用随机状态和旧程序比的；闭环里指针往下挪只出现过一回（C、D 的长 2），“保持”的路标被破坏以后回头一回也没有出现；别的路标表没有跑过。
- 往前看两个动作不跨路标（一串之内路标不换），所以它看不到“到位以后接着修形状”这种跨段的组合。
- 笔记本和租的机器算出的闭环不是逐字节相同（第 55 节），A、B、C、D 都是在租的机器上算的，可以互相比；笔记本上的核对只和笔记本上重算的比。
- 租的机器上现在是这一轮上传的三个程序、两份配置和脚本；收尾时在笔记本上补的说明文字（`configs/closed_loop_expected.json`、`configs/lead_forks.json`、`configs/fork_test.json` 的说明，`data/20261222_run_scripts/round8/README.txt`）和画图的程序当时没有再传上去（第 57 节那一轮上传时带上了）。所以 B、C、D 各自的 `config.json` 里的说明文字是补之前的，数是对的。
- 代价的两个除数、步数上限、到位的容差、界线 0.2、18 个候选、默认的路标表、模型都没有动；160 微米一档没有碰。
- 全部是仿真里的结论。

**各处改了什么。**

- 规划和控制（`worldmodel/planner/closed_loop.py`）：写死的 `two_stage` 换成路标表和走表的规则（`WAYPOINTS` 默认的表、`waypoints_of`、`at_waypoint`、`walked_to`、`waypoint_at`；`HISTORY.json` 每次决策多记 `pointer`）；`control` 认 `plan.score`（`running` 时每个候选的分 `score`、“全关”的分 `score_of_staying`、每一串两个动作以后模型说的位置和形状 `ahead.place_um`、`ahead.ratio_ln`），`looked_ahead` 多一个“做完 a 以后剩下的步数”；自动调提前量 `leads_to`，`simulate` 出候选时照当前路标算四个搬运候选的提前量（`OFFER.json`、每次决策的 `ahead_um`），`ahead` 给第二个动作的提前量（`ahead.ahead_um`）；新命令 `replay`（在旧记录上重放走表的规则）、`compared`（几遍闭环和基线比，判据 8-1…8-3，默认用哪一遍）；算预测误差的一段从 `deeper` 里提成 `prediction_errors` 两处共用。
- 候选的旋钮（`worldmodel/planner/fork_states.py`）：`offered` 可以给四个搬运方向各自的提前量；候选号的总表加 111–122。
- 能力表（`worldmodel/planner/transport.py`）：`capability`（每档提前量的各项数、T1–T4、下限）和 `transport_answers`（默认模型从搬运前的状态连推两步）。
- 配置：`configs/closed_loop_expected.json` 的 `plan` 加 `score` = `end`，`criteria` 加 `usable_ended_badly_max`、`usable_reached_min`，说明里写了路标表的格式和走表的规则；新的 `configs/lead_forks.json`（提前量 10、20、30 微米的分叉和能力表的判据）；`configs/fork_test.json` 的候选号说明加 111–122。
- 图：`worldmodel/figures/unit_model.py` 加 `capability`、`paths`。
- 脚本：`data/20261222_run_scripts/round8/`（`README.txt` 是各步的命令；`closed_loop_states.sh` 换往前看几个动作和提前量跑一遍闭环；`lead_forks.sh` 算分叉、汇总、出能力表）。
- 同步：`tools/sync_to_github.py` 的清单加这一节的分叉和画成动画的五条闭环任务（B 两条、C 两条、D 一条）。

**文件在哪里。**

- 数据：`data/20261222_lead_forks/`（144 个分叉、汇总成的样本、能力表 `CAPABILITY.json`、`CAPABILITY.npz`）、`data/20261222_closed_loop_running/`（闭环 B；`REPLAY.json` 是重放的结果，`COMPARED.json` 是 B、C、D 和 A 的比较）、`data/20261222_closed_loop_lead/`（闭环 C）、`data/20261222_closed_loop_running_lead/`（闭环 D）。A 是第 55 节的 `data/20261222_closed_loop_two_stage/`。
- 脚本和日志：`data/20261222_run_scripts/round8/`、`data/20261222_run_logs/round8/`（`run_b_forks.sh`、`run_b_forks.log` 是机器上的第一趟，`forks_lead.log`、`collect_lead.log`、`retake_lead.log`、`capability.log` 是分叉各步的，`run_c_d.sh`、`run_c_d.log` 是补跑 C、D 的第二趟；日志里机器上的用户名换成了 `<user>`）。
- 图和动画：`figures/20261222_state_waypoints/`、`figures/20261222_closed_loop_running_cases/`、`figures/20261222_closed_loop_lead_cases/`、`figures/20261222_closed_loop_running_lead_cases/`。
- 12-22 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`），分两回：头一回是补跑 C、D 之前的全部内容，第二回补上 C、D。带的是这一节的代码、配置、脚本、机器上的日志、144 个分叉每个的记录、旋钮和样本、汇总成的数据集和能力表、闭环 B、C、D 每条任务的决策记录和每条运行的记录、旋钮、样本，图的 PNG、五段例子动画（mp4 和最后一刻的 PNG），和画成动画的五条闭环任务各自的全部文件。不带的同前几轮：图的 `.pdf`、`cases/` 里一步检验的预测结果、粒子位置和跟踪结果、起点的存档。

## 57. 第九轮（小改动）“自动调提前量定为默认，搬运任务的步数上限放宽到 20 步”：用户定了第 56 节留下的三件事，默认的配置改了两处（`transport.ahead_min_um` = 10，`tasks.move.steps` 12 → 20）；光改配置时 20 步的上限起不了作用（起点的存档只给闭环留了 12 步的动作表），经用户同意改了一处程序、把从起点分出来的运行的动作表加长以后重跑：模型的 8 条任务全部到位、没有出事，长 1 的搬运第 13 步到位（12 步以内到位的仍是 7 条）；照清单这一轮结束（2026-12-22；闭环在另租的机器上跑，核对和动画在笔记本上）

**这一节做了什么。** 第 56 节留给用户定的事，用户 12-22 定了（清单“第九轮（小改动）”）。清单定的是只改配置、跑一遍闭环，模型（`models/20261222_unit_tolerance`）不动。

- **自动调提前量定为默认**：`configs/closed_loop_expected.json` 的 `transport` 里写上 `ahead_min_um` = 10。这是用户越过第八轮清单的 T3 闸门作的决定——T3 的界线（落点偏差的 75 % 分位不超过 10 微米）定错了：它比固定 40 微米这一档自己的 16.9 微米还严，问的也不是“能不能落进 20 微米的圈”。**依据只有 C 那一遍**（`data/20261222_closed_loop_lead`）：模型的 8 条任务到位 7 条、没有出事，每条只跑了一次。
- **往前看两个动作不启用**：`plan.depth` 仍是 1，`plan.score` 不动，程序留着。
- **搬运任务的步数上限从 12 步改成 20 步**（`tasks.move.steps`；变形状任务仍是 10 步；别的几份 `configs/closed_loop*.json` 是以前各轮的记录，不动）。12 步是当初粗算的（4 次搬运 8 步，再留 4 步修形状），不是物理上的限制；C 里长 1 的搬运（`move_130071_model`）用完 12 步时离目标位置 4.3 微米，位置刚进圈，没有步数留给修形状（形状差 −0.225，容差 0.15）。**从这以后上限只当作喊停的规则，“用了几步”当成绩报告。**
- **上限是看了第八轮的结果以后改的**，所以报的时候新旧两个数并排（20 步以内到位几条、12 步以内到位几条，从同一遍的记录里读），20 步上限下的成绩不和以前 12 步上限下的成绩直接比。A、B、D 不重跑，旧规则下的数引用第 56 节。
- 跑之前定好的规矩（清单）：模型的 8 条都到位、没有出事 → 这一轮结束，“搬运的第二步顺带修横向”不做；不然不自己加改动，报告卡在哪里，交回用户定。
- 这一轮不做的：不重训模型；不造新的分叉；不改路标表、候选、任务的目标和容差（150 微米、± 20 微米、形状 0.15）；不改判定规则（`split_max` 0.1、`hazard_max` 0.2）。

**经过：闭环跑了两遍。**

- **第一遍，只改配置**（`data/20261222_closed_loop_lead_20_steps`）：和 C 每一步都相同，20 步的上限没有起作用。长 1 的搬运（模型的、手工规则的两条）走完第 12 步以后，仿真器那一侧没有再给出候选，任务就结束了，记的是 `no cluster to aim at`（“没有团可以对准”；团其实还在，离目标位置 4.3 微米）。原因：**起点的存档里动作表只有“压实的几步 + 12 步”那么长**——四个检验起点是 12-20 造的，`configs/large_targets.json` 的 `steps_after_fork` = 12，出候选的地方（`closed_loop.py` 的 `simulate`）在动作表没有位置时不出候选。清单“只改配置”的前提在这里和程序对不上。照规矩没有自己加改动，报给了用户；我的建议是改一处程序、不动起点，**用户 12-22 同意**。
- **改的一处程序**：闭环的运行从起点分出来时，把动作表和旋钮表加长到“压实的几步 + 任务的步数上限”步（`datagen/generate.py` 的 `lengthen`，`simulate` 里调用）。多出来的行照表里最后一行抄，只是占位：闭环的每一步在算之前都把这一行换掉（选了声阱的一步整行重写、旋钮按团此刻的位置重算；全关的一步把喇叭的几样清零，音调用抄来的那一个）。原有的行不变，起点的存档不改；步数上限不超过 12 的任务（变形状任务、以前各轮的配置）不受影响。
- **第二遍，加长以后重跑**（`data/20261222_closed_loop_lead_20_steps_lengthened`）：下面报的都是这一遍。

**结果**（第二遍）。

- **模型的 8 条任务全部到位，没有出事。** 照清单的规矩，这一轮结束；“搬运的第二步顺带修横向”不做。
- **两个数并排**：20 步以内到位 8 条；12 步以内到位 7 条（就是 C 的 7 条）。多出来的一条是长 1 的搬运，第 13 步到位。
- **长 1 的搬运第 12 步以后**：第 12 步时离目标位置 4.3 微米、形状差 −0.225，位置的路标到了，走表的指针往下挪到任务的目标；控制器挑了一步顺着长轴的线形三对（5 号候选），做完以后形状差 −0.075、离目标位置 6.4 微米，**第 13 步到位**。只多用了 1 步。
- **核对通过**：除长 1 的搬运以外的 7 条和 C 逐步相同，长 1 的搬运的前 12 步和 C 相同。所以这 7 条不是新的证据，新的只有长 1 第 12 步以后的那一步。
- 手工规则的 8 条：20 步以内到位 7 条，12 步以内 6 条；长 1 的搬运第 19 步到位（第 12 步以后又搬了 3 次、修了 1 步形状）；圆 2 的变形状照旧步数用完（上限 10）。没有出事。

**每条任务**（`data/20261222_closed_loop_lead_20_steps_lengthened/STEPS.json`；离目标位置只有搬运任务有；形状差 = 结束时的 ln(长 ÷ 宽) 减目标的；累计掉块 = 掉出去的面积占比的累计）。

| 任务 | 模型：怎么结束 | 步 | 离目标位置（微米） | 形状差 | 累计掉块 | 挑的动作 | 手工规则：怎么结束 | 步 | 离目标位置（微米） | 形状差 | 累计掉块 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 圆 1，变形状 | 到位 | 3 | — | −0.086 | 0 | 5、5、5 | 到位 | 5 | — | −0.091 | 0 |
| 圆 1，搬运 | 到位 | 8 | 16.1 | +0.011 | 0 | 24、24、24、24 | 到位 | 12 | 11.1 | −0.015 | 0 |
| 圆 2，变形状 | 到位 | 5 | — | −0.098 | 0 | 5、5、5、5、5 | 步数用完（上限 10） | 10 | — | −0.152 | 0 |
| 圆 2，搬运 | 到位 | 6 | 18.3 | −0.021 | 0 | 24、24、24 | 到位 | 6 | 18.3 | −0.021 | 0 |
| 长 1，变形状 | 到位 | 2 | — | +0.071 | 0 | 26 | 到位 | 1 | — | +0.055 | 0 |
| 长 1，搬运 | **到位** | **13** | 6.4 | −0.075 | 0 | 24、24、24、24、23、26、5 | **到位** | **19** | 9.6 | −0.086 | 0 |
| 长 2，变形状 | 到位 | 4 | — | +0.058 | 0 | 23、24 | 到位 | 1 | — | +0.081 | 0 |
| 长 2，搬运 | 到位 | 9 | 12.5 | −0.072 | 0 | 24、24、24、24、5 | 到位 | 11 | 19.7 | −0.146 | 0 |

| | 模型的 8 条 | 手工规则的 8 条 |
|---|---|---|
| 20 步以内到位（变形状任务是 10 步以内） | 8 | 7 |
| 12 步以内到位 | 7 | 6 |
| 出事（因为出事、被甩或仿真提前结束而结束） | 0 | 0 |

模型的搬运任务用的步数：6、8、9、13 步；变形状任务：2、3、4、5 步。

**长 1 的搬运，模型的那一条一步一步**（位置是相对目标的沿、横两个数，微米；括号里是这次搬运用的提前量）。

| 走了几步以后 | 离目标位置 | 位置（沿，横） | 形状差 | 接着挑的动作 |
|---|---|---|---|---|
| 0 | 150.0 | （−150.0，0.0） | 0.000 | 24（40） |
| 2 | 112.5 | （−112.4，−1.9） | −0.213 | 24（40） |
| 4 | 83.5 | （−80.6，−21.7） | −0.240 | 24（40） |
| 6 | 39.8 | （−33.2，−21.9） | −0.215 | 24（33.2） |
| 8 | 31.3 | （+2.2，−31.3） | −0.246 | 23（31.3） |
| 10 | 20.3 | （+19.0，−7.1） | −0.198 | 26（19.0） |
| 12 | 4.3 | （+2.0，−3.8） | −0.225 | 5，线形三对修形状 |
| 13，到位 | 6.4 | （−0.9，−6.3） | −0.075 | |

前 12 步和 C 相同（第 56 节）。手工规则的那一条第 12 步时在 31.9 微米，之后又搬了 3 次（25、24、23 号）到 6.5 微米，再修一步形状，第 19 步到位。

**核对。**

- 跑之前（不花仿真时间）：这一遍要用的配置和 C 那一遍用的（`data/20261222_closed_loop_lead/config.json`）比，除了 `tasks.move.steps`（12 → 20）和几段说明文字以外逐项相同。核对脚本（`data/20261222_run_scripts/round9/against_lead.py`）先在已有的两遍上试过：D 对 C，8 条全部相同。
- 加长的函数在两个起点的存档上试过（笔记本）：原有的行不变，多出来的行 = 最后一行，够长时不动（长的起点 18 → 26 行，圆的起点 15 → 23 行）。
- 新程序在笔记本上做了两条任务：圆 2 的搬运的轨迹和样本两份文件和第八轮笔记本上那一遍逐字节相同（表从 15 行变成 23 行，原有的部分相同）；长 1 的搬运走过了第 12 步（笔记本上第 13 步到位；笔记本和租的机器算出的结果不是逐字节相同，走的路和机器上的不一样，所以只当作“走得下去”的核对）。
- 两遍闭环跑完以后在机器上和 C 比：两遍都是 7 条整条相同、长 1 的搬运前 12 步相同（6 次决策相同；轨迹、样本逐字节或者在 C 有的那一段相同，动作表在 C 有的那一段相同）。

**机器上跑的记录**（12-22 UTC；日志在 `data/20261222_run_logs/round9/`）。

| 步 | 起止（UTC） | 实际用时 |
|---|---|---|
| 第一遍闭环（只改配置），16 条（12 条同时） | 21:15:36–21:20:38 | 5 分 2 秒 |
| 第二遍闭环（动作表加长以后），16 条（12 条同时） | 21:40:30–21:47:43 | 7 分 13 秒 |

每次决策用的时间（第二遍，模型的 30 次决策）：中位数 1.7 秒，最长 2.4 秒。

**动画**（笔记本上画；脚本同第 53 节，一个起点一次只能画一条任务，所以两条分两个文件夹）：`figures/20261222_closed_loop_lead_20_steps_cases/`——`test_case_run_130071`（长 1 的搬运，模型的那一条：前 12 步同 C，第 13 步开线形三对修形状，到位）；`figures/20261222_closed_loop_lead_20_steps_hand_cases/`——`test_case_run_130071`（同一个起点、手工规则的那一条：第 12 步以后又搬了 3 次、修了 1 步形状，第 19 步到位）。动画里“模型的预测”是种子 0 一份模型的。

**读这些数要知道的几件事。**

- 新的证据只有一步：长 1 的搬运第 12 步以后的那一步线形声阱。别的 7 条和 C 逐步相同，“自动调提前量”的依据仍是 4 个起点、8 条任务、每条跑一次。
- 步数上限是看了第八轮的结果以后放宽的，“20 步以内 8 条”不和以前 12 步上限下的 6 条、7 条直接比；同一遍里 12 步以内是 7 条。
- 长 1 的搬运里那一步修形状的线形声阱把团挪了约 4 微米（离目标位置 4.3 → 6.4 微米），仍在圈里；这只是一条任务上的一次。
- 手工规则的长 1 的搬运要 19 步，离 20 步的上限只差 1 步。
- 多出来的行里“全关”的一步用的音调是从起点的表里最后一行抄来的（起点造的时候随机抽的；看过的两个起点上是 200、300 千赫），喇叭全关时不发声；这一遍里没有哪一步挑的是全关。
- 任务结束时记的 `no cluster to aim at` 在动作表满了的时候不准（团还在）；这一轮没有改这个记法，表加长以后这四个起点上碰不到它了。
- 以前各轮的闭环（步数上限 12）在新程序下不受影响：表够长时加长的函数什么都不做。
- 租的机器上现在是这一轮上传的程序、配置和脚本；README 没有传。
- 全部是仿真里的结论。

**各处改了什么。**

- 配置：`configs/closed_loop_expected.json` 的 `transport.ahead_min_um`（新写，10）、`tasks.move.steps`（12 → 20），`transport.use`、`tasks.use`、`plan.score_use`、`criteria.use` 四段说明照用户的决定改写；`configs/large_targets.json` 的 `steps_after_fork_use` 补了“步数上限更大的闭环任务把表加长”。
- 程序（用户同意的一处）：`worldmodel/datagen/generate.py` 加 `lengthen`；`worldmodel/planner/closed_loop.py` 的 `simulate` 在从起点分出运行时调用它。
- 脚本：`data/20261222_run_scripts/round9/`（`README.txt` 是各步的命令；`against_lead.py` 是和 C 的核对、要报的数）。闭环用第 56 节的 `closed_loop_states.sh`（给的看一个动作、下限 10 都是默认配置里已有的值，所以用的就是默认配置本身）。
- 第 56 节里“等用户定”的几处照用户的决定改了。

**文件在哪里。**

- 数据：`data/20261222_closed_loop_lead_20_steps_lengthened/`（第二遍，要报的数都出自它；`STEPS.json` 是核对的结果和要报的数，`config.json` 是用的配置）、`data/20261222_closed_loop_lead_20_steps/`（第一遍，只改配置，留作记录）。
- 脚本和日志：`data/20261222_run_scripts/round9/`、`data/20261222_run_logs/round9/`（`run_default.sh`、`run_default.log` 是第一遍，`run_lengthened.sh`、`run_lengthened.log` 是第二遍；日志里机器上的用户名换成了 `<user>`）。
- 动画：`figures/20261222_closed_loop_lead_20_steps_cases/`（模型的那一条）、`figures/20261222_closed_loop_lead_20_steps_hand_cases/`（手工规则的那一条）。
- 12-22 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的程序、配置、脚本、机器上的日志、两遍闭环每条任务的决策记录和每条运行的记录、旋钮、样本，两段例子动画（mp4 和最后一刻的 PNG），和画成动画的两条闭环任务各自的全部文件。不带的同前几轮：图的 `.pdf`、`cases/` 里一步检验的预测结果、粒子位置和跟踪结果、起点的存档。

## 58. 架构图和训练目标的图照现在的默认模型重画（2026-12-22 至 12-23，笔记本）

**这一节做了什么。** 第 16 节那两张组会上用的图画的是 12-10 的模型（带“混进来”出口、用“听声音”的小网络、训练时带练习题）。从那以后模型换了很多处，这两张图照现在的默认模型（`models/20261222_unit_tolerance`，第 54 节）重画了。模型、配置、样本都只读不改；没有训练，没有仿真，没有用租的机器。12-10 的图留在原来的文件夹里，没有动。

| 图 | 文件 | 图上的数 |
|---|---|---|
| 整个模型的架构（7.2 × 6.52 英寸） | `figures/20261222_model_architecture/fig_model_architecture.png`、`.pdf` | 同一文件夹的 `MODEL_ARCHITECTURE.json` |
| 训练的目标（7.2 × 8.36 英寸） | `figures/20261222_training_objective/fig_training_objective.png`、`.pdf` | 同一文件夹的 `TRAINING_OBJECTIVE.json` |

**和 12-10 的模型比，变了什么**（图跟着变的地方）。

- “听声音”的小网络和它的练习题没有了，换成**声场公式层**（第 40 节）：里面没有可调的数，照这一步的音调、16 片的强弱和先后，用造样本的同一个公式，在每个团的位置上算出 9 个声场数（8 个，加第 52 节起交给模型的漩涡数）。
- “读旋钮”的那一小块不再读 16 片各自的强弱和先后，只读音调、时长、驱动强度（16 片强弱的平方和取以 10 为底的对数）——上一步和这一步各一份——和通道壁修正的强弱。
- 出口从一个变成三个：“会不会混进来”（第 16 节）、“还在不在画面里”（第 40 节）、“这一步会不会失败”（第 52 节）。后两个读的都是主要的团的笔记。
- 多了**形状这一支**：形状小网络（第 43 节）和接在它上面的档次头（第 44 节）。响应模型正好答了一个团时，这个团的长、宽、面积、方向换成形状小网络给的。
- 一套模型是**三个种子**，控制器用三份“失败”把握的平均（第 52 节）。
- 训练从一次变成三块分开训：响应模型接着训了四段，形状小网络、档次头各自另训。

可调的数（每个种子）：响应模型 859 885 个，形状小网络 19 333 个，档次头 11 896 个。

**图上的例子。** 两张图用同一条测试样本，按规则取，不看模型答得好不好（`figures/model_example.py` 的 `pick_example`）：主要的团是画面里最大的团；三个近邻都在，边到边都在 150 微米以内；只有最近的近邻混进来；主要的团一步以后还是一个团；这一步没有失败；在形状小网络的范围之内（最大的一块占一半以上）；声阱已经对着主要的团开了至少一步；样本文件里有它的下一步（训练目标的图要连着算两步）。这样的测试样本有 3 条，取“最远的近邻最近”的一条：种子 831 的第 23 步，音调 2.50 MHz（上一步 2.35 MHz，下一步 1.75 MHz），主干里最大声压 19.2 kPa，通道壁修正的强弱 0.25，三个近邻离主要的团 26 / 55 / 64 微米。

模型在这条样本上答的（没写种子的都是种子 0；照用的时候的算法，不告诉它哪个近邻真的混进来了）：

| | 模型 | 仿真器 |
|---|---|---|
| 三个近邻混进来的把握 | 0.77 / 0.06 / 0.06 | 只有最近的那个混进来了 |
| 四个格子“有没有团”的把握 | 0.00 / 0.00 / 1.00 / 0.00 | 一个团 |
| 答的团的面积（原来 3042 平方微米） | 2940（三个种子 2940 / 2900 / 2863） | 3148 |
| “还在不在画面里”的把握 | 1.00 | 还在 |
| “失败”的把握（三个种子） | 0.005 / 0.011 / 0.015，平均 0.010 | 没有失败 |
| 这一步长宽比的变化 Δa | 形状小网络 −0.028；档次头把 90 % 的概率放在 −0.10 到 +0.10 这一档，+0.10 到 +0.40 这一档只有 3 % | +0.250 |

**这条样本上形状答反了**：仿真器里团这一步变长（Δa = +0.250），形状小网络答的是几乎不变、略微变短；面积也是，仿真器里变大、模型答的变小。这只是一条按规则取的样本，不能拿它说模型整体答得怎样；形状小网络和档次头整体的成绩看第 53、54 节的检验。

### 架构图

图例在最上面一行；a 是一个种子的模型从输入到答案，b、c、d 在 a 的下面排成一排（白底、黑框）。画法的规矩同第 16 节：名字用 Arial，公式和变量用 Times New Roman；c、d 各有两条黑色虚线的引线接到 a 里它放大的那个框。

| 图 | 画的是什么 |
|---|---|
| a 下半边 | 响应模型，从左到右。输入：这一步开始时的相机画面（蓝 = 主要的团 0，浅蓝 = 近邻 1–3）和上一步、这一步的旋钮。**编码**（Encoder）：声场公式层（Analytic field layer，金色）拿这一步的音调 ν、16 片的强弱和先后 A_n e^{iφ_n}、每个团的位置 x_i 和方向 q_i，给出声场数 f_i；“读旋钮”的小块（Actuation encoder）拿两步各自的音调 ν、时长 τ、驱动强度 D 和通道壁修正的强弱 κ，给出 u；每个团的数 s_i、u、f_i 一起进 Node MLP，得到每个团的笔记。**图网络**（Star-graph processor）：主要的团和每个近邻之间传两轮消息（框里四个点的方位是这条样本里真实的方位，远近压缩过）；上面是三个出口（深蓝）：“会不会混进来”给每个近邻一个把握 p_j，混进来的近邻的笔记上加一串数 m；“失败”“还在不在”读主要的团的笔记，各给一个把握。**格子**（Slot decoder）：四个格子读两遍笔记，每个格子给“有没有团”的把握 ô_k 和改动量 Δs_k，改动量加上主要的团原样就是答的团；把握过半的格子画到一步以后的画面上（橙 = 模型答的，绿 = 仿真器） |
| a 上面一条 | 形状这一支（Shape branch，紫色）。形状小网络读主要的团的形状数（面积、扁不扁、腰、实心度）、驱动强度和音调、通道壁修正的强弱、主要的团所在位置的声场数，答这一步形状的五个变化（长、宽、面积各变了几倍的对数，方向的变化顺着声场“松”的方向和垂直于它的方向各一个）；Shape update 把它们加到现在的形状上；紫线往下接到“正好一个格子答了团，就换掉它的形状”那个框。档次头读形状小网络第二层的数，给出这一步长宽比变化 Δa 的概率（小柱状图：紫 = 概率，灰虚线 = 五档的四条界线 ±0.10、±0.40，绿线 = 仿真器里真实的 Δa） |
| b | 三个种子（没有引线）：一步以后的画面放大，绿 = 仿真器，三个橙色椭圆 = 三个种子各自答的团；右边是三个种子“失败”的把握和它们的平均，控制器用的是平均 |
| c | a 里 Message passing 那个框的局部放大：图网络传一轮消息（内容同第 16 节的 c） |
| d | a 里 Attention block 那个框的局部放大：格子读一遍笔记（内容同第 16 节的 d） |

颜色：主要的团、近邻、旋钮、格子、仿真器照第 16 节；新加的三种是声场公式层的金色 `#E3B23C`（同第 43 节的结构图）、三个出口的深蓝 `#3B4F7A`、形状这一支的紫色 `#A38CC0`（12-10 的图里“会不会混进来”用的紫，现在给了形状这一支）。深蓝是算过以后挑的：在正常色觉和两种红绿色盲的看法下，它和图上别的颜色都分得开。

为了看得清，图上没画的：每个团的数进网络前的减和除；“有没有上一步”的标记；消息传完以后给笔记加的“第几个团”的一串数；Linear 前面的一次 LayerNorm；四个格子的把握都没过半、而“还在不在”过半时把握最高的格子也算答案这一条（`net.answered`）。

**a 里每一条箭头都对着程序核过**，一个输入一个输入地核（`model/net.py` 的前向计算、`model/shape_net.py` 的 `seen`、`apply`、`WithShapeNet.forward`、`model/level_head.py`）：“读旋钮”的小块读的确实只有两步的音调、时长、驱动强度和通道壁修正的强弱；声场公式层读的是这一步的整套旋钮和每个团的位置、方向；两个新出口读的是主要的团的笔记（m 只加在混进来的近邻的笔记上，主要的团自己的不变）；换形状只在正好一个格子答了团时发生。

### 训练的目标

现在的模型分三块训练，一块训完再训下一块，后面的不改前面的。各项的分量在配置里，现在都是 1。

| 哪一块 | 总误差 | 各项比的是什么 |
|---|---|---|
| 响应模型（`model/train.py` 的 `rollout`） | L = L(1) + L(2)；每一步 L(τ) = L_pair + L_move + L_pres + L_mix + L_view + L_fail | 连着算两步：第一步从真实的起点答，第二步从模型自己第一步的答案（加那时真实的近邻）再答。L_pair、L_move、L_pres、L_mix 同第 16 节。L_view：主要的团一步以后“还在不在画面里”的把握对不对（交叉熵）。L_fail：“这一步会不会失败”的把握对不对（交叉熵）；按团的大小加权取平均——这一步开始时主要的团等效直径 100 微米以下权重 1，120 微米以上 20，中间按直线过渡（第 53 节）。12-10 的练习题没有了 |
| 形状小网络（`model/shape_net.py`；响应模型不动） | L_shape | 主要的团一步的五个形状变化，各除以它在训练样本上的标准差，答的和真实的差多少（绝对值），五个取平均 |
| 档次头（`model/level_head.py`；形状小网络不动） | L_level | 这一步长宽比的变化落在 56 个箱（每箱 0.025）里的概率，和软标签比（交叉熵）；软标签 = 以真实的变化为中心、标准差 0.75 个箱宽的高斯落在各箱里的面积 |

**响应模型的四段训练**（三个种子都一样；后一段从前一段留下的那一遍接着训，程序顺着模型存的配置里的 `training.start_from` 自己找出这四段）：

| 段 | 文件夹 | 训的是什么 | 学习率 | 遍数 | 训练样本 | 留哪一遍 |
|---|---|---|---|---|---|---|
| 1 | `models/20261220_unit` | 从头训全部的数（第 52 节） | 5 × 10⁻⁴ | 60 | 130 418 | 验证运行上“总误差去掉挪动项”最小的一遍（三个种子是第 24、23、27 遍） |
| 2 | `models/20261221_unit_two_step` | 全部的数接着训；从这一段起 L_fail 按团的大小加权；训练数据补上“先压一步、再开点形”的分叉（第 53 节） | 1.67 × 10⁻⁴ | 12 | 131 760 | 最后一遍 |
| 3 | `models/20261221_unit_continued` | 全部的数接着训；训练数据再加上模型自己挑的 64 个分叉（第 53 节） | 1.67 × 10⁻⁴ | 12 | 132 551 | 最后一遍 |
| 4 | `models/20261222_unit_tolerance` | 只训“失败”出口的 16 641 个数；“失败”的标准答案带 10 % 的分裂容差（第 54 节） | 1.67 × 10⁻⁴ | 12 | 132 551 | 最后一遍 |

形状小网络和档次头是第 53 节重训的那一版（第 54 节原样沿用），各训 120 遍，留验证样本上误差最小的一遍，训练样本都是 123 037 条：形状小网络三个种子留的是第 33、35、50 遍（验证样本上 L_shape 0.451 / 0.452 / 0.452），档次头是第 15、23、20 遍（L_level 2.73 / 2.72 / 2.73）。

| 图 | 画的是什么 |
|---|---|
| a | 响应模型连着算两步。上排 = 仿真器给的真实结果（绿 = 主要的团变成的团），下排 = 模型的答案（橙色椭圆）；每一步结束时上下比一次（L(1)、L(2)）。下排中间那一块里的浅蓝 = 第二步真实的近邻，和橙色椭圆合起来就是第二步的起点。下面两行式子：响应模型的总误差，形状小网络和档次头各自的误差；每一项一个色块，颜色全图通用 |
| b | L_pair：左边四个格子，配上的那个和真实的团配成一对；中间是这一对叠在一起（绿 = 真实的轮廓，橙 = 答的椭圆）；右边是七项各差多少 |
| c | L_move：从主要的团原来的位置 x₀ 出发，绿箭头 = 真实的挪动，橙箭头 = 模型说的挪动，虚线 = 位置差（放大画，线旁写着长度） |
| d | L_pres：四个格子的把握，绿色短竖线 = 标准答案 |
| e | L_mix：三个近邻的把握，绿色短竖线 = 标准答案 |
| f | L_view、L_fail：两个把握各一条，绿色短竖线 = 标准答案；下面三行字是失败这一项按团的大小加的权重 |
| g | L_shape：五个形状变化各除以标准差以后，绿条 = 真实的，橙条 = 形状小网络答的，右边的数 = 两者差多少；再右边是三个种子的训练曲线（实线 = 训练样本，虚线 = 验证样本，色带 = 最小到最大，黑点 = 每个种子留下的那一遍） |
| h | L_level：橙条 = 档次头给各箱的概率，绿线 = 软标签，灰虚线 = 五档的四条界线；右边是档次头的训练曲线 |
| i | 响应模型四段训练里各项的大小（训练样本上；线 = 三个种子的平均，色带 = 最小到最大），四段接在一条横轴上（第 1–96 遍），竖的灰线 = 两段之间，上面的数字 = 第几段；纵轴是对数刻度。第 1 段另有黑色虚线 = 挑模型用的数（验证运行上），黑点 = 每个种子留下的那一遍。图下面一行字说明每一段训的是什么、留的是哪一遍 |
| j | 第 4 段留下的那一遍里总误差由哪几项组成（三个种子的平均；上 = 验证运行，下 = 训练样本），百分数 = 占总误差的几成，带斜线的 = 第二步的 L_pair |

每一项的颜色：L_pair 橙，L_move 蓝，L_pres 灰，L_mix 深蓝，L_view 棕（`#6E4B2A`，算过以后挑的，和别的七种都分得开），L_fail 红，L_shape 紫，L_level 金。

图上那条样本的各个数（种子 0，照训练时的算法：告诉它哪个近邻真的混进来了，第二步从它自己的答案出发）：

| | L_pair | L_move | L_pres | L_mix | L_view | L_fail |
|---|---|---|---|---|---|---|
| 第一步（2.50 MHz） | 0.60 | 0.19 | 0.002 | 0.13 | 0.00002 | 0.005 |
| 第二步（1.75 MHz） | 1.01 | 0.13 | 0.03 | 1.00 | 0.0006 | 0.15 |

第一步的 L_pair 七项：位置 0.06、面积 0.06、长 0.02、宽 0.08、方向 0.19、腰 0.17、实心度 0.02；L_move：真实挪了 20.6 微米，位置差 4.1 微米。这条样本的 L_shape 是 0.75（五个变化各差 0.82、0.51、0.46、1.74、0.21 个标准差），L_level 是 6.09，都比验证样本上的平均（0.45、2.73）大——就是上面说的“形状答反了”。

第 4 段留下的那一遍里各项的大小（三个种子的平均；L_pres、L_mix、L_view、L_fail 是两步合在一起的）：

| | L_pair 第一步 | L_pair 第二步 | L_pres | L_mix | L_view | L_fail | L_move | 总误差 |
|---|---|---|---|---|---|---|---|---|
| 训练样本 | 1.12（30 %） | 1.30（34 %） | 0.22（6 %） | 0.11（3 %） | 0.08（2 %） | 0.20（5 %） | 0.76（20 %） | 3.79 |
| 验证运行 | 2.50（31 %） | 3.03（38 %） | 0.34（4 %） | 0.25（3 %） | 0.20（2 %） | 0.54（7 %） | 1.20（15 %） | 8.06 |

**读这两张图要知道的几件事。**

- 验证运行上的总误差是训练样本上的两倍多（8.06 比 3.79），差得最多的是 L_pair（两步合起来 5.53 比 2.42）。这是从各段的 `TRAINING.json` 里读出来的数；为什么差这么多没有查，这一节只是把它画出来。
- 挪动项在 `TRAINING.json` 里没有单独记，是用总误差减去其余各项得到的（两步合在一起）。
- i 图里两段之间的线可以不连着：后一段是从前一段留下的那一遍接着训的（第 1 段留的不是最后一遍）。L_fail 的线在各段之间不能直接比：第 2 段起按团的大小加权，第 4 段的标准答案带分裂的容差。第 4 段只训“失败”出口，别的线是平的。
- 这两张图上的数不和第 16 节那两张的数比：模型、样本、误差的项都不一样。
- 两张图上那条样本的把握、答的团都是画图时现算的（架构图照用的时候的算法，训练目标的图照训练时的算法），不读检验程序写的 `PREDICTIONS.npz`。

**核对。**

- 两张图各在笔记本上画了一遍（各约 20 秒），整张和放大的局部都看过，压字、标签出框的地方改掉了。
- 架构图 a 的每条箭头对着程序核过（见上）。
- 读模型的那几步后来挪进了 `figures/model_example.py`（原因见下）；挪完重画，两张 PNG 和挪之前的逐位相同。
- `figures/architecture.py`、`figures/objective.py` 和读它们的常量、小工具的 22 个画图程序，在没有 PyTorch 的仿真器环境里都读得进来。

**各处改了什么。**

- `worldmodel/figures/architecture.py`、`worldmodel/figures/objective.py`：改成画现在的默认模型。命令行的参数变了（一套模型的文件夹 UNIT_DIR，见第 4 节）；别的画图程序用到的小工具（框、箭头、引线、小方块、表盘、图例这些）名字和用法都没有变。
- 新文件 `worldmodel/figures/model_example.py`：取那条样本、读三个种子的模型、现算一步和训练时的各项。这几步要 PyTorch，而别的 22 个画图程序是在没有 PyTorch 的仿真器环境里读上面两个文件的，所以单放一个文件，那两个文件只在各自的 `main` 里才把它读进来。
- 12-10 的两张图用现在的程序画不出来了；改之前的这两个程序在 GitHub 仓库 12-22 那一次同步（`07f2517`）里。
- 第 4 节的两条命令、第 16 节两小节开头的说明、`worldmodel/figures/__init__.py` 里的清单跟着改了。

**文件在哪里。**

- `figures/20261222_model_architecture/`：`fig_model_architecture.png`、`.pdf`、`MODEL_ARCHITECTURE.json`。
- `figures/20261222_training_objective/`：`fig_training_objective.png`、`.pdf`、`TRAINING_OBJECTIVE.json`。
- 12-10 的图：`figures/20261210_architecture_zoom_bottom/`、`figures/20261210_training_objective/`（和第 16 节列的更早的几版），没有动。
- 12-23 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的两张图（`.png`）、图上的数（两份 `.json`）、三个程序和 README；图的 `.pdf` 照旧不带。

## 59. 第十轮（小改动）“给模型的预测标一个实测的误差范围”：从九遍闭环记录里量出 102 个动作的偏差，搬运的位置范围 22.5 微米、其余动作 7.9 微米；只做统计，控制器没有动（2026-12-23，笔记本）

**这一节做了什么。** 模型每次只说“团会落在这里”，不说“可能差多少”。三份模型之间的分歧又远小于实际的偏差（搬运的位置：分歧的中位数 2.1 微米，实际偏差的中位数 9.2 微米），不能当误差估计。所以照清单“第十轮（小改动）”，从已有的闭环记录里量出模型的预测和实际结果差多少，按动作的类别各定一个范围。用处有三个：

1. 以后上真机，用“落在范围内的比例”判断模型还适不适用、标定有没有成功；
2. 判断任务的容差能定多紧；
3. 论文里交代模型的精度。

只做统计：没有跑仿真，没有跑闭环，没有训练；`planner/closed_loop.py` 和默认配置都没有动，控制器不用这个范围。全部在笔记本上做。

思路借自 Marques & Berenson 2024（arXiv:2409.08249）。这里用的只是最简单的形式：按动作的类别分组，各取实测偏差的一个分位数；不是他们的整套方法。

**“范围”是什么、怎么得到的、怎么用。**

- **是什么**：一个数。“搬运的位置范围 22.5 微米”说的是：控制器让团做一次搬运，做完以后量到的团心离模型事先说的位置，十次里大约九次不超过 22.5 微米。
- **怎么得到的**：已有的闭环记录里，控制器做过的每个动作都有模型事先的预测，也有做完以后量到的结果，两者一比就是这个动作的偏差。同一类动作的 n 个偏差从小到大排好，取第 ceil((n + 1) × 0.9) 个（乘出来不是整数就往上取整）当范围。比“正好九成的那一个”略靠后，是因为范围是拿来套下一个新动作的，把新来的那一个也算上一共 n + 1 个。这个序号超过 n 就不出范围，报“样本不够”（0.9 时一类至少要 9 条）。0.9 是配置项（`configs/error_range.json` 的 `coverage`）。
- **怎么用**：以后一个动作做完，偏差不超过它那一类的范围，就算“在范围内”。拿到一批新的闭环记录（比如真机上的），数里面“在范围内”的占多少：应当在九成上下；低得多，说明模型在那批记录的条件下没有标范围时准。这一问有现成的命令（`python -m worldmodel.planner.error_range inside RANGE_JSON LOOP_DIR [LOOP_DIR …]`），下面“留一个起点的检查”就是它的头一次使用。
- 范围是 `models/20261222_unit_tolerance` 这一版模型的属性，结果文件和模型放在一起（`models/20261222_unit_tolerance/ERROR_RANGE.json`）；换了模型要重标。

**用哪些记录，一条样本是什么。** 记录是 `data/20261222_closed_loop_*` 里有 `CLOSED_LOOP.json` 的九遍（`ahead`、`lead`、`lead_20_steps`、`lead_20_steps_lengthened`、`running`、`running_lead`、`search`、`tolerance`、`two_stage`；第 54–57 节）：四个大团检验起点（130055、130063、130071、130079），变形状和搬运两种任务，用的都是 `models/20261222_unit_tolerance` 的三份模型（程序里核了这一条，不是就报错）。每条任务的决策记录在 `tasks/<任务名>/RESULT.json` 的 `history` 里。

一条样本 = model 控制器实际执行的一个动作，并且：

- 挑的不是“全关”；
- 三份模型对挑中的候选都答得出团；
- 动作正常做完，之后有量到的状态：下一个决策点的状态；任务的最后一个动作用任务结束时的状态；任务不是以“到位”或“步数用完”结束的，最后那个动作不算。

九遍之间有很多重复的决策（配置不同的两遍，前几步常常走得一模一样）。起点、任务种类、动作前的状态、挑的候选、提前量都相同的算同一条，只留一条。

| 怎么数出来的 | 次数 |
|---|---|
| 九遍里 model 控制器的全部决策 | 302 |
| 不算：全关 | 7（`tolerance` 那一遍 6 次，`ahead` 那一遍 1 次） |
| 不算：有模型答不出团 | 0 |
| 不算：非正常结束的任务的最后一个动作 | 1（`lead_20_steps` 那一遍长 1 的搬运，动作表用完，记的是 `no cluster to aim at`，第 57 节） |
| 算进去的 | 294 |
| 其中和前面重复的 | 192（和留下的那一条比，三份模型的预测、量到的结果都逐位相同，差 0） |
| **留下的样本** | **102 = 搬运 37 + 其余动作 65** |

四个起点各有：130055 搬运 8、其余 11；130063 搬运 6、其余 17；130071 搬运 13、其余 16；130079 搬运 10、其余 21。

**偏差怎么算，动作怎么分类。**

- 位置偏差 = 动作做完后量到的团心，到三份模型预测的团心的平均值的距离（微米）。
- 形状偏差 = 动作做完后量到的 ln(长 ÷ 宽)，减三份模型预测的平均值，取绝对值。
- 搬运 = 候选 23–26（两步的动作，偏差量的是两步都做完以后的）；其余动作 = 其余一步的候选。
- 三份模型的分歧（只报告，不进范围）= 三份预测在每个方向上的标准差（除以 3，不是除以 2）；位置取沿、横两个方向合成的长度，形状直接用。

**结果。**

| | 搬运（37 条） | 其余动作（65 条） |
|---|---|---|
| **位置范围** | **22.5 微米**（第 35 个） | **7.9 微米**（第 60 个） |
| **形状范围**（ln(长 ÷ 宽) 之差） | **0.117**（第 35 个） | **0.061**（第 60 个） |
| 位置偏差的中位数 | 9.2 微米 | 2.3 微米 |
| 形状偏差的中位数 | 0.050 | 0.017 |
| 三份模型的分歧的中位数：位置 | 2.1 微米 | 0.2 微米 |
| 三份模型的分歧的中位数：形状 | 0.016 | 0.010 |

- 三份模型的分歧比实际偏差小得多：位置上分歧的中位数只有偏差中位数的两成（搬运）、一成（其余动作），形状上是三成、六成，所以不能拿分歧当“可能差多少”。
- **不分类、合成一个位置范围**是 14.8 微米（102 条里第 93 个）：盖住搬运 28/37（76 %）、其余动作 65/65（100 %）。对搬运太紧，对其余动作太松，所以分两类。
- **搬运的位置偏差**不超过 20 微米（搬运任务的位置容差）的 34/37，不超过 10 微米的 21/37。
- 我的判断：搬运一次的位置范围（22.5 微米）和搬运任务的位置容差（20 微米）差不多大，所以不能指望模型算准了、一次搬运就落进容差的圈里，要靠每个动作之后重新观测来修——这和下面采纳的第 1 条结论是一回事。容差能不能定得比 20 微米更紧，要看闭环的结果；这个范围只说明单靠一次搬运的预测不够。

**留一个起点的检查。** 四个起点轮流留出：用另外三个起点的样本定范围，数留出的那个起点有多少条落在范围内。

| 留出的起点 | 搬运：位置 | 搬运：形状 | 其余动作：位置 | 其余动作：形状 |
|---|---|---|---|---|
| 130055 | 7/8 | 8/8 | 6/11 | 9/11 |
| 130063 | 4/6 | 6/6 | 15/17 | 15/17 |
| 130071 | 13/13 | 10/13 | 16/16 | 15/16 |
| 130079 | 9/10 | 9/10 | 21/21 | 21/21 |
| **四次相加** | **33/37**（89 %） | **33/37**（89 %） | **58/65**（89 %） | **60/65**（92 %） |

四次相加都在九成上下。单个起点差得多（从 6/11 到 21/21）：起点之间不一样，而起点只有 4 个。

**图。** `figures/20261223_error_range/fig_error_range.png`、`.pdf`（`python -m worldmodel.figures.unit_model errors …`；89 毫米宽）：上面一行是搬运，下面一行是其余动作。一个点 = 控制器执行过的一个动作，横坐标 = 这个动作的位置偏差；挤在一起的点往上摞，高低没有含义。竖的虚线 = 这一类动作的范围，旁边写着它的大小。

**三条限制。**

1. **只有 4 个起点**，都是 130 微米一档的大团。留一个起点的检查里单个起点的比例从 6/11 到 21/21 都有。
2. **样本是控制器挑中的动作，不是随机动作**，所以范围说的是“控制器会选的动作”上模型差多少。控制器不选的动作（比如被界线挡掉的点形声阱）上差多少，这个范围不管。
3. **这些是仿真里的数，真机上会不同。**

**从这次文献调查里采纳的两条结论**（用户定的）。

1. 控制器继续只看一个动作、每步重新观测，不再往多步预想上投入。
2. 以后评价改动看闭环结果，不看预测误差。

**先记下、现在不做的四项。**

| | 做什么 | 什么时候做 |
|---|---|---|
| 1 | 真机标定时只估计少数几个物理参数（16 片喇叭各自的增益和相位、通道壁修正的强弱 κ），网络不动 | 等能做真机的时候 |
| 2 | 搬运的两步改成一次直接预测 | 等搬运的精度成为瓶颈的时候 |
| 3 | 扩散模型 | 等要预测整个轮廓或图像的时候 |
| 4 | 训练时加多步连推的损失 | 等控制器需要看多步的时候 |

**核对。**

- 清单里有一组用户独立算出的数，用来核对。程序算出来的全部对上：样本 102 = 37 + 65，没算进去的全关 7 次、非正常结束的最后一步 1 次；重复的决策差 0；位置范围 22.5（第 35 个）、7.9 微米（第 60 个）；形状范围 0.117、0.061；留一个起点 33/37、58/65、33/37、60/65；偏差的中位数 9.2、2.3 微米和 0.050、0.017；分歧的中位数 2.1、0.2 微米和 0.016、0.010；合成一个位置范围 14.8 微米（第 93 个），盖住 28/37、65/65；搬运的位置偏差不超过 20 微米的 34/37、不超过 10 微米的 21/37。
- 清单的前提和仓库对得上：九遍都有 `CLOSED_LOOP.json`，用的都是这一版的三份模型；候选 23–26 的动作都是两步，其余的都是一步；起点是 4 个。
- 同一条命令在仿真器的环境、带 PyTorch 的环境里各跑一遍，写出的结果文件逐位相同。
- `inside` 这条命令在 `data/20261222_closed_loop_lead_20_steps_lengthened` 一遍上试过（30 条样本；搬运的位置 18/20、形状 18/20，其余动作的位置 9/10、形状 10/10）；这一遍本身就在标范围用的记录里，只说明命令能用，不是新的检验。

**各处改了什么。**

- 新文件 `worldmodel/planner/error_range.py`：取样本、算偏差、定范围（`calibrate`）、数一批记录里落在范围内的占多少（`inside`）、留一个起点的检查。设置在新文件 `configs/error_range.json`（用哪九遍、哪种控制器、`coverage` = 0.9、顺带报告的 20 和 10 微米）。
- `worldmodel/figures/unit_model.py` 加了入口 `errors`（上面那张图）。
- 新的结果文件 `models/20261222_unit_tolerance/ERROR_RANGE.json`：`ranges` = 每类、每个量的范围、用了多少条、取的是第几个；`samples` = 样本是怎么数出来的；`report` = 留一个起点的检查和顺带报告的几样；`config` = 用的设置（里面有那九遍的名字）。这个文件夹里原有的文件没有动。
- `planner/closed_loop.py`、几份 `configs/closed_loop*.json`、模型都没有动。

**文件在哪里。**

- 结果：`models/20261222_unit_tolerance/ERROR_RANGE.json`。
- 图：`figures/20261223_error_range/fig_error_range.png`、`.pdf`。
- 命令在第 4 节。12-23 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`）：统计脚本、设置、结果文件、图（`.png`）、画图程序和 README；图的 `.pdf` 照旧不带。

## 60. 第十一轮“冻结配置的确认考试”：模型、候选、控制器全部不动，同样四个起点换 5 组没有参与过任何选择的新目标（18 条任务）；模型到位 17 条、没有出事，跑之前定的两条线都过；没到位的一条是圆的团“搬过去再拉长”，照原样记作这套方法现在的边界（2026-12-23；闭环在另租的机器上跑，核对、表和图在笔记本上）

**这一节做了什么。** 第 57 节的成绩（模型的 8 条任务全部到位、没有出事）有一个弱点：只有 4 个起点上的 8 道题，而控制器的几样设置——搬运的提前量 10–40 微米、搬运任务的步数上限 20、路标表——都是看着这 8 道题的结果定的。所以照清单“第十一轮”，把所有设置冻结，换一批**没有参与过任何选择**的新目标再考一次。5 组题是用户事先定好的。

- **冻结的**：模型 `models/20261222_unit_tolerance`（三个种子）；18 个候选和它们的做法；`configs/closed_loop_expected.json` 里除 `tasks`、`criteria` 以外的全部（打分 `cost`、界线 `hazard_max`、`transport`、`plan`、`gain`、`flung_um`、`split_max`、`unseen_max`、`candidates`、`hand`……）；`planner/closed_loop.py` 里控制、打分、路标表、走表、提前量、手工规则、出事判定的逻辑；起点仍是 `data/20261220_large_test_starts` 的四个（圆 1 = 130055、圆 2 = 130063、长 1 = 130071、长 2 = 130079）。
- **没有做的**：没有训练；没有重跑原来的 8 道题；没有加候选；没有改容差去凑成绩；没有做别的对照。**跑完以后也没有针对这批题调任何东西。**

**5 组题。** “起点”是每条任务的 `TASK.json` 里的 `start`（团在起点时的位置和 ln(长 ÷ 宽)）。

| 组 | 文件夹名 | 任务 | 目标（相对起点） | 容差 | 步数上限 | 起点 |
|---|---|---|---|---|---|---|
| ① 往回搬 | `back` | 搬运 | 沿竖通道 −150 微米，横向位置、形状不变 | 位置 20 微米，形状 0.15 | 20 | 4 个 |
| ② 搬得更远 | `far` | 搬运 | 沿竖通道 +300 微米，其余同 ① | 同 ① | 40 | 4 个 |
| ③ 横着挪 | `across` | 搬运 | 沿竖通道不动，横向 +100 微米，形状不变 | 同 ① | 20 | 4 个 |
| ④ 长团变圆 | `rounder` | 变形状 | ln(长 ÷ 宽) −0.45，位置不要求 | 形状 0.10 | 10 | 2 个长的 |
| ⑤ 搬过去再变形 | `move_reshape` | 搬运 | 沿竖通道 +150 微米，横向不变；ln(长 ÷ 宽) 圆的起点 +0.4、长的起点 −0.3 | 位置 20 微米，形状 0.10 | 30 | 4 个 |

手工规则和模型两种控制器都跑：18 × 2 = 36 条任务。第 ⑤ 组的任务种类仍是搬运，所以路标表照旧是“先到位置（保持），再是任务目标”。② 的 40 步、⑤ 的 30 步靠第 57 节加的 `generate.lengthen` 把动作表加长。

**程序只改了“任务目标怎么写”。** 原来 `closed_loop.py` 的 `tasks()` 把搬运任务的横向目标写死成“等于起点”、形状目标写死成“等于起点”，变形状和搬运两种任务总是一起列、四个起点总是全列。现在配置的 `tasks` 里多了几项可以不写的，不写时结果和原来逐字相同：

- `tasks.move.across_um`：搬运任务的目标位置横着偏多少微米（不写 = 0）；
- `tasks.move.round_change_ln`、`tasks.move.long_change_ln`：搬运任务的目标形状比起点变多少，圆的起点、长的起点各一个（不写 = 0）；
- `tasks.kinds`：只列哪几种任务（不写 = 两种都列）；
- `tasks.seeds`：只列哪几个起点（不写 = 全列）。

改的只有 `tasks()` 和文件开头对应的说明；到没到（`reached_by`）、路标表（`waypoints_of`）、打分（`cost_of`）、手工规则（`by_hand`）、提前量（`leads_to`）本来就不分方向，没有动。每组一份配置 `configs/closed_loop_exam_<文件夹名>.json`，由 `data/20261223_run_scripts/round11/make_configs.py` 从 `closed_loop_expected.json` 复制出来，只换 `tasks` 和 `criteria` 两节（已逐项比过，别的各节相同）。

**跑之前的三项核对（都不跑仿真），全部对上。**

1. **回归**：用改过的 `tasks()` 加原来的 `closed_loop_expected.json` 重列任务，16 份 `TASK.json` 和 `data/20261222_closed_loop_lead_20_steps_lengthened/tasks/*/TASK.json` 逐字节相同。
2. **目标的数**：五组列出来的目标和清单里用户给的逐个相同（① 沿向 −157.2、−146.3、−170.0、−155.2；② 292.8、303.7、280.0、294.8；③ 横向 76.0、87.0、114.6、80.3；④ 形状 0.101、0.085；⑤ 沿向 142.8、153.7、130.0、144.8，形状 0.596、0.660、0.251、0.235）。
3. **第一次决策该挑哪个候选**（`first_decision.py`）：新任务和存档里同一个起点的任务从同一个状态出发，模型对每个候选的回答和任务的目标无关，所以把存档里第一次决策记下的三份模型的回答拿来，换上新任务的路标，用 `closed_loop.py` 自己的函数重算每个候选离路标的距离² D。结果和清单里用户算的相同：① 都挑 26 号（D = 7.63、7.57、7.88、7.95，全关 14.06）；② 都挑 24 号（40.76、39.35、40.81、42.46，全关 56.25）；④ 长 1 挑 23 号（1.55）、长 2 挑 7 号（3.06），全关 20.25；⑤ 都挑 24 号（6.97、6.40、6.98、7.67）。③ 四条都挑 23 号（2.16、1.94、2.74、2.79，全关 6.25）；这一组里沿通道方向有一个搬运候选的提前量变成了 10 微米，存档里没有这个提前量下的回答，所以照清单不当硬核对。**跑完以后再比：18 条任务第一次决策实际挑的候选和这张表全部相同**（③ 也是）。

**判据（跑之前写进每份配置的 `criteria`）。** 每条任务：步数上限以内到了目标（`reached_by`）、没有出事、团没有出画面，算到位，定义和以前一样。五组合起来只看模型的 18 条：**出事 0 条，到位不少于 15 条**。“出事”的数法同判据 2-1（因为出事、被甩或仿真提前结束而结束），出了画面的另列。`collect` 一次只汇总一个文件夹、这一轮又不许改它，所以每组由 `collect` 数自己那一组出事的条数（上限 0），五组合起来的数由 `data/20261223_run_scripts/round11/report.py` 从五个文件夹加出来（`data/20261223_closed_loop_exam/EXAM.json`）。清单定的规矩：不过的题照原样记下来，当作这套方法目前的边界，不为了过而改任何东西。

**结果：模型 18 条到位 17 条、没有出事，两条线都过。**

| | 出事（线：0 条） | 到位（线：不少于 15 条） | 出画面 | 步数用完 |
|---|---|---|---|---|
| 模型，18 条 | 0，**过** | 17，**过** | 0 | 1 |
| 手工规则，18 条（不在判据里） | 0 | 18 | 0 | 0 |

每组：

| 组 | 模型到位 | 模型用的步数 | 手工规则到位 | 手工规则用的步数 |
|---|---|---|---|---|
| ① 往回搬（上限 20） | 4 / 4 | 8、10、9、9 | 4 / 4 | 8、16、11、19 |
| ② 搬得更远（上限 40） | 4 / 4 | 14、14、15、17 | 4 / 4 | 14、14、17、19 |
| ③ 横着挪（上限 20） | 4 / 4 | 6、8、7、11 | 4 / 4 | 6、8、10、16 |
| ④ 长团变圆（上限 10） | 2 / 2 | 7、2 | 2 / 2 | 2、2 |
| ⑤ 搬过去再变形（上限 30） | 3 / 4 | 19、30（没到）、12、8 | 4 / 4 | 20、23、18、23 |

每条任务（位置差 = 结束时团心离目标位置多远，微米；形状差 = 结束时的 ln(长 ÷ 宽) 减目标的；36 条里 35 条的结束方式是“到位”，一条是“步数用完”；36 条累计掉块都是 0）：

| 组 | 起点 | 模型 | 步数 | 位置差 | 形状差 | 手工规则 | 步数 | 位置差 | 形状差 |
|---|---|---|---|---|---|---|---|---|---|
| ① | 圆 1 | 到位 | 8 | 17.0 | +0.027 | 到位 | 8 | 17.0 | +0.027 |
| ① | 圆 2 | 到位 | 10 | 13.4 | −0.026 | 到位 | 16 | 14.9 | −0.034 |
| ① | 长 1 | 到位 | 9 | 17.7 | −0.124 | 到位 | 11 | 11.8 | −0.123 |
| ① | 长 2 | 到位 | 9 | 14.9 | −0.125 | 到位 | 19 | 17.1 | −0.108 |
| ② | 圆 1 | 到位 | 14 | 8.7 | +0.054 | 到位 | 14 | 19.5 | +0.032 |
| ② | 圆 2 | 到位 | 14 | 10.5 | −0.103 | 到位 | 14 | 13.6 | −0.015 |
| ② | 长 1 | 到位 | 15 | 18.1 | −0.063 | 到位 | 17 | 18.7 | −0.143 |
| ② | 长 2 | 到位 | 17 | 18.7 | −0.080 | 到位 | 19 | 17.5 | −0.145 |
| ③ | 圆 1 | 到位 | 6 | 12.4 | +0.001 | 到位 | 6 | 7.5 | +0.055 |
| ③ | 圆 2 | 到位 | 8 | 3.0 | −0.043 | 到位 | 8 | 7.8 | −0.063 |
| ③ | 长 1 | 到位 | 7 | 12.0 | −0.111 | 到位 | 10 | 19.7 | −0.142 |
| ③ | 长 2 | 到位 | 11 | 12.7 | −0.109 | 到位 | 16 | 19.6 | −0.138 |
| ④ | 长 1 | 到位 | 7 | – | +0.057 | 到位 | 2 | – | +0.073 |
| ④ | 长 2 | 到位 | 2 | – | +0.084 | 到位 | 2 | – | +0.084 |
| ⑤ | 圆 1 | 到位 | 19 | 11.6 | −0.093 | 到位 | 20 | 9.4 | −0.089 |
| ⑤ | 圆 2 | **步数用完** | 30 | 13.7 | −0.454 | 到位 | 23 | 16.8 | −0.091 |
| ⑤ | 长 1 | 到位 | 12 | 4.3 | +0.075 | 到位 | 18 | 6.5 | +0.036 |
| ⑤ | 长 2 | 到位 | 8 | 12.8 | +0.086 | 到位 | 23 | 16.1 | +0.072 |

两种控制器都到位的 17 道题里，模型用的步数比手工规则少的 10 道、一样的 6 道、多的 1 道（④ 的长 1：7 步对 2 步）。全部任务加起来模型走了 206 步，手工规则 246 步。

**没到位的那一条：圆 2 的“搬过去再拉长”（⑤，`move_reshape/tasks/move_130063_model`）。** 目标是沿竖通道 +150 微米，ln(长 ÷ 宽) 从 0.260 拉到 0.660。

- 第 0–6 步：三次搬运（24 号），到了离目标位置 18.3 微米的地方，刚进 20 微米的圈（主要差在横向，约 15 微米）。
- 第 6–10 步：路标换成任务目标，模型连开四步线形三对（5 号）拉长：ln(长 ÷ 宽) 0.239 → 0.405 → 0.458 → 0.479 → 0.493。可是这个动作顺带把团往前推：团心沿竖通道 143.4 → 151.1 → 157.2 → 161.9 → 168.2 微米，离目标位置 18.3 → 20.5 微米，**出了圈**。后两步模型说每步能拉 +0.05，实际只有 +0.021、+0.013。
- 第 10 步：位置的路标带“保持”，位置一出圈它又成了当前路标，模型挑了一次搬运（25 号）去修。搬运把团压回了圆的：ln(长 ÷ 宽) 0.493 → 0.154，前四步拉出来的全没了，位置反而更远（42.5 微米）。
- 第 12–30 步：又连做 9 次搬运找位置（离目标位置 52、42、30、22、24、28、36、28 微米，最后 13.7 微米），形状一直在 0.15–0.26。30 步用完时位置在圈里，形状差 −0.454。
- 第 10 步以后的这 10 次搬运里，有 8 次做完以后的位置离模型事先说的超过了第 59 节的范围（22.5 微米），偏差 23.6–38.8 微米。
- 圆 1 上同样的事发生了两回（拉长把团推出圈，搬运一修形状就回去：0.309 → 0.228、0.467 → 0.215），第三回拉长是从离目标位置 6 微米的地方开始的，才在第 19 步到位。
- 手工规则在圆 2 上前五个动作和模型相同，之后形状只差 0.20（不到它的界线 0.25），换成了弱的线形声阱（0 号）：连开 15 步，每步不到 +0.01（0.458 → 0.569），团几乎不挪（离目标位置一直是 14–17 微米），第 23 步到位。
- 两个长的起点上这一组是“搬过去再变圆”，搬运本身就把团压圆，所以 12、8 步就到了。

我的判断：边界是“**团已经在位置上，还要把它拉长**”。强的拉长动作会把团沿通道推走，修位置的搬运又会把团压圆，两样互相拆台；路标表“先到位置（保持），再是任务目标”让控制器在这两样之间来回。模型挑强的那一个，是因为它高估了这一步能拉多少。照清单，这一条只记录，没有改路标表、候选或容差。

**第 ④ 组里的 4 号候选（点形声阱、两对）。** 分叉数据里它在两个长的团上连做 5–6 步会把团甩走，所以清单要专门看一眼：模型的 6 次决策（长 1 四次、长 2 两次）**一次也没有挑它，界线也没有挡它**（它的失败把握只有 0.001–0.006，界线是 0.2）——模型只是认为别的候选离目标更近（第一次决策时 4 号的 D 是 16.4、17.7，被挑中的是 1.55、3.06）。每一次决策被界线挡掉的都是 9–13 号（另外五个点形声阱的候选）。长 1 上模型挑的是三次搬运（23、24、26 号；这一组不要求位置，搬运被它当成了压圆的动作）再加一步 2 号，用了 7 步；长 2 上挑的是 7 号、2 号，和手工规则相同，2 步。

**实测的误差范围在新任务上盖住多少**（第 59 节的 `error_range inside`，对模型的 18 条任务；范围：搬运的位置 22.5 微米、形状 0.117，其余动作的位置 7.9 微米、形状 0.061；标的时候要盖住九成）。模型的 113 次决策里没有全关、没有非正常结束的，五组之间重复的 12 次，留下 101 条；其中 20 条和标范围时用过的决策是同一个（起点、任务种类、动作前的状态、候选、提前量都相同，比如第 ⑤ 组的头几步就是原来搬运任务的头几步），去掉以后是 81 条真正新的。

| | 搬运：位置 | 搬运：形状 | 其余动作：位置 | 其余动作：形状 |
|---|---|---|---|---|
| 101 条全算 | 68 / 81（84 %） | 77 / 81（95 %） | 19 / 20（95 %） | 20 / 20 |
| 只算 81 条新的 | 50 / 62（81 %） | 60 / 62（97 %） | 18 / 19（95 %） | 19 / 19 |
| 新的里面，没到位的那一条任务 | 2 / 10 | 10 / 10 | 4 / 4 | 4 / 4 |
| 新的里面，其余 17 条任务 | 48 / 52（92 %） | 50 / 52（96 %） | 14 / 15（93 %） | 15 / 15 |

形状的两个范围和其余动作的位置范围在新任务上都盖住了九成以上。**搬运的位置范围只盖住 81 %，比九成低**；没盖住的 12 次里 8 次出在没到位的那一条任务里（团被拉长过、又偏在一边时做的搬运，标范围用的记录里没有这种情形），其余 17 条任务合起来是 92 %。新的搬运的位置偏差中位数是 13.9 微米（标的时候 9.2 微米）。这正是第 59 节说的用法：落在范围内的比例掉下来的地方，就是模型不如标范围时准的地方。范围本身没有重标。

**机器上跑的记录**（12-23 UTC；12 条任务同时做，五组一组接一组；日志在 `data/20261223_run_logs/round11/run_exam.log`）。

| 组 | 起止（UTC） | 实际用时 |
|---|---|---|
| ① 往回搬，8 条 | 19:17:19–19:23:14 | 5 分 55 秒 |
| ② 搬得更远，8 条 | 19:23:14–19:29:24 | 6 分 10 秒 |
| ③ 横着挪，8 条 | 19:29:24–19:34:09 | 4 分 45 秒 |
| ④ 长团变圆，4 条 | 19:34:09–19:36:22 | 2 分 13 秒 |
| ⑤ 搬过去再变形，8 条 | 19:36:22–19:47:23 | 11 分 1 秒 |
| 合计，36 条 | 19:17:19–19:47:23 | 30 分 4 秒 |

模型每次决策用的时间：中位数 1.0–1.4 秒，最长 1.6 秒。

**图。** `figures/20261223_confirmation_exam/fig_confirmation_exam.png`、`.pdf`（`python -m worldmodel.figures.unit_model exam …`；183 毫米宽，每组一格）。a、b、c、e 是四组搬运任务走过的路：坐标是团心相对目标位置（横 = 沿竖通道，纵 = 横跨通道），四格用同一个比例尺，两个方向的比例也相同；每条任务一条线、每次决策一个点，蓝色细线是模型，粉色粗线是手工规则（垫在下面，两条线重合时露出粉色的边），点的形状分四个起点，线的末端按怎么结束的上色（绿 = 到位，灰 = 步数用完）；浅绿的圆是离目标位置 20 微米的那一圈，十字是目标位置，“Start”是起点（四个起点相对各自的目标在同一处）。d 是长团变圆那一组：ln(长 ÷ 宽) 相对目标随走过的步数怎么变，浅绿的一带是目标 ± 0.10。每格里写着两种控制器各到位几条。e 里目标附近来回折的蓝线就是没到位的那一条。

**读这些数要知道的几件事。**

- **这批题没有参与过任何设置的选择**：模型、候选、界线、提前量、步数上限、路标表都是在原来的 8 道题上定的，跑之前冻结，跑完以后也没有动。
- 新的是目标，不是团：起点还是那 4 个，仿真器、模型也是同一个。它回答的是“换个方向、换个距离、换个形状目标还行不行”，不回答“换一批团还行不行”。每条任务只跑了一次。
- 手工规则 18 条都到位，比模型多一条。在这批题上模型的好处是步数少（17 道里 10 道更少），不是到位的条数多。判据只看模型，是清单定的。
- 模型到位的 15 条搬运任务结束时离目标位置 3.0–18.7 微米，其中 4 条在 15 微米以上（手工规则到位的 16 条里有 9 条），是贴着 20 微米的圈进去的；位置一进圈任务就结束（或者换去修形状），控制器不会再往圈心靠。
- ② 的 40 步、⑤ 的 30 步只有一条任务用完；模型搬 300 微米用了 6–7 次沿通道的搬运，连同修横向和形状一共 14–17 步。
- 36 条任务都是在租的机器上算的（笔记本和机器算出的结果不逐位相同，不混着比）。
- 全部是仿真里的结论。

**各处改了什么。**

- 程序：`worldmodel/planner/closed_loop.py` 的 `tasks()` 和文件开头“两个任务”那一段的说明（上面那四样可以不写的项）；别处没有动。`worldmodel/figures/unit_model.py` 加了入口 `exam`（上面那张图）。
- 配置：新写五份 `configs/closed_loop_exam_back.json`、`…_far.json`、`…_across.json`、`…_rounder.json`、`…_move_reshape.json`；`configs/closed_loop_expected.json` 没有动。
- 脚本：`data/20261223_run_scripts/round11/`（`README.txt` 是各步的命令；`make_configs.py` 做配置，`first_decision.py` 是跑之前的第三项核对，`closed_loop_exam.sh` 是机器上跑的，`report.py` 出表）。
- 模型、候选、`models/20261222_unit_tolerance/ERROR_RANGE.json` 都没有动。

**文件在哪里。**

- 数据：`data/20261223_closed_loop_exam/`——五组各一个文件夹（`config.json` 是用的配置，`CLOSED_LOOP.json` 是这一组的汇总，`tasks/<任务名>/` 是每条任务的决策记录和运行）；`FIRST_DECISION.json` 是跑之前算的第一次决策；`EXAM.json` 是五组合起来的表和上面各项的数。
- 日志：`data/20261223_run_logs/round11/run_exam.log`；每条任务自己的 `log.txt` 里机器上的用户名换成了 `<user>`。
- 图：`figures/20261223_confirmation_exam/fig_confirmation_exam.png`、`.pdf`。
- 命令在第 4 节。这一轮没有做例子动画。12-23 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的程序、五份配置、脚本、机器上的日志、五组闭环每条任务的决策记录和每条运行的记录、旋钮、样本，汇总表、图（`.png`）和 README；不带的同前几轮（图的 `.pdf`、粒子位置和跟踪结果、起点的存档）。之后的方向等用户定。

## 61. 小测试“把仿真器的计算搬到显卡上值不值得”：大团上一个仿真小步 75.5 毫秒，近六成花在“每组泡组内联立解一次”上（查振动表只占一成）；只把这一块搬到显卡上，这一块快 7.8 倍，整个小步实测快 2.00 倍（12 份同时跑时 1.71 倍）；三个推算的倍数是 2.00、2.68、4.50，照事先定的读法“值得考虑完整地搬”；用户看过以后同意把开关放进闭环验一次：第 60 节的 36 条任务打开开关重跑，模型仍是 17 条到位、没有出事，总用时 30 分 4 秒 → 17 分 52 秒，可是 36 条里 26 条走的路和原来不一样，手工规则少到位一条；默认设置没有改，用不用等用户定（2026-12-24；计时和闭环在另租的机器上跑，写程序、核对和出表在笔记本上）

**这一节做了什么。** 第 60 节的闭环里仿真器占了 96 % 的用时（36 条任务：仿真 2.56 小时，模型加控制器 5.7 分钟），一步旋钮（200 个仿真小步）约 20.4 秒。用户想知道把仿真器的计算搬到显卡上能不能明显变快，先做一个小范围的验证：**只计时、只试一小块**。照清单分三步：量现状 → 把占时最多的一块搬到显卡上量一量 → 推算整个小步能快几倍。三步的结果报给用户以后，用户同意再做一件事：把写好的开关放进闭环，第 60 节的 36 条任务原样重跑一遍，和原来的成绩比（这一节后面“放进闭环验一次”）。

- **没有做的**：没有改 `configs/generator.json`、`configs/site_server.json` 的默认设置；没有重造起点或样本；没有重训；接触步和它的求解器没有动；没有把别的块搬上显卡。
- **用的起点和动作**：`data/20261220_large_train_starts` 的 130087（圆的）和 130119（长的），各 289 个粒子、18,500 个泡（一个粒子代表一组泡，一组 29–106 个、平均 64 个），从分叉那一步出发；动作是线形三对（候选 5）和搬运的第一步（候选 24），各算 200 个小步。设置同 `configs/generator.json` 的 `simulation`（起点存档里记的设置和它只差每条运行自己抽的 `wall_strength`）。每个进程一个线程，同闭环。

**跑之前有两处前提和实际对不上，报给用户、用户同意以后才跑。**

1. 清单的 (a) 是“打开已有的 `coupling_reuse`”。可是这个开关 12-15 起在 `configs/generator.json` 里本来就开着（第 39 节）。所以量的是反过来的：原样（开着）对关掉。
2. 清单预计占时最多的“每个泡各算各的”那一块是查振动表（也可能是两两之间的力）。在笔记本上先量了一遍：查振动表只占一成，两两之间的力 3 %，最大的是“每组泡组内联立解一次”。用户同意第 2 步改成搬这一块。

别的前提都对得上：第 60 节的 `TIMES.json` 加起来仿真 9,222 秒（2.56 小时）、控制 340 秒（5.7 分钟），仿真占 96.4 %；452 步旋钮，每步 20.4 秒；一步 0.102 秒 ÷ 小步 0.00051 秒 = 200 个小步；两个起点一个圆（ln(长 ÷ 宽) 0.331）、一个长（0.531）。

**一个小步里有哪几块。** 仿真器每个小步先算每个粒子受的力，再做接触步。表里的名字是仿真器自己的计时项：

- `field` 声场：16 片喇叭在每个粒子的位置上合出的声压（本来就在显卡上算）。
- `lookup` 查振动表：18,500 个泡每个查一次“这么大的声压下它振多大”。
- `group` 组内联立：一组里的泡互相影响，每一组解一个“组员数 × 组员数”的方程，289 组各解各的，再把一组的振动加成这个粒子的振动。
- `distances`、`assembly`、`lu`、`solve`、`check` 粒子之间的联立方程（289 × 289）：算距离、组装、分解、求解、检查。`coupling_reuse` 管的就是这一段。
- `pair_forces` 粒子两两之间的力；`primary` 声场直接推粒子的力；`flow` 粒子之间的水流和“粘成一块的当成一整块”的阻力。
- `contact` 接触步：粒子不能互相压进去，解一个带约束的问题（QPALM）。
- `forces` = 上面除接触以外的合计；`loop` = `forces` + `contact`；`call` = 把这一步交给仿真器的整个调用 ÷ 200（多出建对象、读表、写轨迹）。相机画面、跟踪、取样本在仿真器外面，不在这里。

**第 1 步：一个小步各部分的毫秒数和占比**（`time_substeps.py`；每个小步平均的毫秒，括号里是占 `loop` 的比例，不到 0.5 % 的不写；单独一份的三列各是 2 个起点 × 2 个动作 4 格的平均，12 份同时的两列各是 48 格的平均）。

| 部分 | 单独一份：原样 | 单独一份：关掉 `coupling_reuse` | 单独一份：组内联立在显卡上 | 12 份同时：原样 | 12 份同时：组内联立在显卡上 |
|---|---|---|---|---|---|
| `field` 声场 | 0.74（1 %） | 0.74（1 %） | 0.66（2 %） | 1.11（1 %） | 5.74（8 %） |
| `lookup` 查振动表 | 7.52（10 %） | 7.53（9 %） | 7.18（19 %） | 15.06（13 %） | 10.89（16 %） |
| `group` 组内联立 | **43.43（58 %）** | 43.42（54 %） | 6.07（16 %） | 70.75（60 %） | 23.55（34 %） |
| `distances` | 0.13 | 0.13 | 0.10 | 0.18 | 0.15 |
| `assembly` | 0.66（1 %） | 0.65（1 %） | 0.67（2 %） | 0.83（1 %） | 0.84（1 %） |
| `lu` | 0.10 | 1.12（1 %） | 0.10 | 0.14 | 0.14 |
| `solve` | 1.54（2 %） | 0.09 | 1.59（4 %） | 2.71（2 %） | 2.17（3 %） |
| `check` | 0.53（1 %） | 5.12（6 %） | 0.53（1 %） | 0.71（1 %） | 0.65（1 %） |
| `pair_forces` 两两之间的力 | 2.52（3 %） | 2.52（3 %） | 2.52（7 %） | 2.95（3 %） | 3.00（4 %） |
| `primary` | 0.01 | 0.02 | 0.01 | 0.03 | 0.02 |
| `flow` 水流和整块阻力 | 1.55（2 %） | 1.57（2 %） | 1.52（4 %） | 2.22（2 %） | 2.01（3 %） |
| `contact` 接触步 | 16.78（22 %） | 16.77（21 %） | 16.75（44 %） | 21.21（18 %） | 19.99（29 %） |
| `forces` 合计 | 58.75 | 62.92 | 20.97 | 96.72 | 49.17 |
| **`loop` 一个小步** | **75.53** | **79.69** | **37.71** | **117.94** | **69.16** |
| `call` 含建对象、读写 | 77.35 | 81.55 | 39.43 | 121.44 | 71.83 |

四格各自的 `loop`（毫秒；原样 / 关掉 `coupling_reuse` / 组内联立在显卡上）：130087 线形三对 71.3 / 76.3 / 34.8，130087 搬运 78.3 / 81.7 / 41.5，130119 线形三对 73.0 / 76.8 / 34.0，130119 搬运 79.5 / 83.9 / 40.5。

从这张表读出来的：

- **现在最大的一块是组内联立（58 %），其次是接触步（22 %）、查振动表（10 %）。** 12-14 在 250 个粒子、16 个泡一组的团上量的是另一个样子（一个小步 22.2 毫秒：接触 8.2、粒子之间的联立方程 4.3、查振动表 3.5）——一组从 16 个泡变成 64 个，接触步省了，组内的方程却从 16 × 16 上下变成了最大 100 × 100。
- **`coupling_reuse` 在这个大小的团上只省 5.5 %**（关掉 79.69 毫秒，开着 75.53 毫秒，1.055 倍）：它管的那一段从 6.98 毫秒降到 2.82 毫秒，可是这一段在 289 个粒子时本来就不到一成。
- **12 份同时跑，每一份慢到 1.56 倍**（117.94 对 75.53 毫秒）。慢得最多的是查振动表（2.0 倍）和组内联立（1.63 倍），接触步 1.26 倍。机器有 32 个核，12 份并不抢核；我的猜测是这两块要搬动的数据多，12 份抢的是内存的通道（没有验证）。
- **和闭环的量级相符**：这里单独一份 `call` 是 77 毫秒、12 份同时是 121 毫秒；第 60 节的闭环（12 条任务同时做）在仿真器里是 19.2 秒 ÷ 200 = 96 毫秒，连画面和读写是 102 毫秒，落在两者之间。

**第 2 步：把组内联立这一块搬到显卡上**（`time_group_solve.py`）。仿真器的声场用的是 Warp（一个把 Python 函数编成显卡程序的库），这一块也用它写。

- **处理器上现在的写法**（仿真器 `GroupedResponse._per_group`）：把 289 组全部补成最大那一组的大小（100 × 100），一起交给 `np.linalg.solve`。
- **显卡版**（仿真器 `gpu.GPUGroupSolve`，核在 `_warp_groups.py`；脚本里叫 `rows`）：同一个方程、同一种解法（列主元消元），各组按自己的组员数算。消元的每一步里，一个组的各行同时算（一个线程管一行）；一遍要启动两百来次核（2 × 最大组员数 + 3 次，18,500 个泡那一档是 203 次），事先录成一张图，每次调用重放。每一遍都把每个泡的振动和每组的声压传上去、把结果传回来，这些时间都算在内。
- **最直接的写法**（只在计时脚本里当对照，叫 `one_thread`）：一组一个线程，整个消元在这一个线程里顺着做。**它比处理器还慢**，所以没有用。
- 泡数四档：从起点 130087 的 289 组里取前 64 组、前 157 组、全部、循环取 626 组，得 4,043、10,014、18,500、40,025 个泡。输入是真的：这个起点在线形三对那一步的声压和查出来的振动。
- 计时按时钟分段：每一档、每一种各跑 6 秒，取每一遍用时的中位数。12 份同时跑时 12 份走同一张时间表，所以同一段里 12 份用的是同一种写法、共用同一块显卡。

**结果先核对，再计时。** 显卡版和处理器版的结果相对差，四档泡数、单独一份和 12 份、计时之前和计时之后（之后换了一份输入再比，确认计时的那些遍算的确实是传上去的数）合起来**最大 9.5 × 10⁻¹⁶**，清单期望的是不超过 10⁻⁹。

| 泡数 | 组数 | 处理器版 | 显卡版 | 最直接的写法 | 处理器 ÷ 显卡 | 12 份同时：处理器版 | 12 份同时：显卡版 | 12 份同时：最直接的写法 |
|---|---|---|---|---|---|---|---|---|
| 4,043 | 64 | 5.12 | 3.22 | 46.1 | 1.6 | 10.94 | 43.48 | 612 |
| 10,014 | 157 | 14.46 | 3.77 | 54.9 | 3.8 | 27.17 | 48.20 | 803 |
| 18,500 | 289 | 41.93 | **5.39** | 86.3 | **7.8** | 66.81 | 65.40 | 1,151 |
| 40,025 | 626 | 92.63 | 7.90 | 93.5 | 11.7 | 147.53 | 93.49 | 1,250 |

（一遍的毫秒，中位数，含来回传数据；12 份同时的数是 12 份各自中位数的中位数。）

- **单独一份时显卡版在现在这个大小的团上快 7.8 倍**，团越大越划算（40,025 个泡 11.7 倍），小的团只有 1.6 倍。
- **12 个进程一刻不停地抢同一块显卡时，这个好处没有了**：显卡一次只替一个进程算，12 份排队，18,500 个泡时每遍 65.4 毫秒，和处理器版（66.8 毫秒）一样；小的团上反而比处理器慢。真跑仿真时没有这么挤——每个小步里这一块只占一段，其余时间各份在自己的核上算别的，下面的实测是 12 份同时仍快 1.71 倍。
- 第 5 段中途看了一眼，显卡内存用了 13.6 GB（一共 24 GB；12 个进程各自放着两种写法的工作区）。

**接成一个默认不用的开关。** 运行的 `simulation` 里或者站点设置（`configs/site_*.json` 那一类文件）里写 `"group_solve": "gpu"` 时，`datagen/simulate.py` 在建 `GroupedResponse` 时把显卡交给它；都不写就在处理器上算。两个地方的分工：写在 `simulation` 里只管这一条运行（上面的计时用的是这一种）；从已有的存档接着算的运行（读档分叉、闭环）要写在站点设置里——存档只认配置没变的运行（`generate.identity`），配置里多一项就会被当成另一条运行从头算，而“在哪里算”和声场一样（站点设置的 `field`）本来就不算进配置。**不写时和改之前逐位相同**（笔记本上四个例子，轨迹文件里的数组逐个相等）。`configs/generator.json` 没有写它。打开以后的实测就是上面第一张表的第 3、5 列：

| | 原样 | 组内联立在显卡上 | 快了几倍 |
|---|---|---|---|
| 单独一份，一个小步 | 75.53 毫秒 | 37.71 毫秒 | **2.00** |
| 12 份同时，每份一个小步 | 117.94 毫秒 | 69.16 毫秒 | **1.71** |

打开以后接触步成了最大的一块（44 %）。12 份同时打开时，声场那一块从 1.1 毫秒涨到 5.7 毫秒——它也在显卡上，一样要排队。

**200 个小步以后粒子的位置差多少**（和原样比；289 个粒子、三个坐标方向里差得最多的那一个数）。

| 起点，动作 | 这一步里粒子最远挪了 | 关掉 `coupling_reuse` | 组内联立在显卡上 |
|---|---|---|---|
| 130087，线形三对 | 16.1 微米 | 1.0 × 10⁻⁶ 纳米 | 5.8 × 10⁻⁷ 纳米 |
| 130119，线形三对 | 12.9 微米 | 1.6 × 10⁻⁷ 纳米 | 1.1 × 10⁻⁸ 纳米 |
| 130087，搬运的第一步 | 72.1 微米 | **3,110 纳米** | **358 纳米** |
| 130119，搬运的第一步 | 65.9 微米 | 3.95 纳米 | 3.31 纳米 |

团被线形声阱稳住的一步，两种改法的位置差都在十亿分之一纳米上下，等于没有差。**搬运的第一步不一样**：130087 上，按存下的画面每 40 个小步看一次，差是一路乘上去的——

| 第几个小步 | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|
| 关掉 `coupling_reuse`（纳米） | 1.1 × 10⁻⁴ | 0.27 | 12.4 | 296 | 3,110 |
| 组内联立在显卡上（纳米） | 5.7 × 10⁻⁶ | 0.029 | 1.38 | 29.3 | 358 |

每 40 个小步涨十倍到几十倍，后一百多个小步里两种改法涨的快慢一样，只是起头的大小不同。到第 200 个小步，289 个粒子差的中位数是 305 纳米和 82 纳米。我的判断：搬运这一步里整个团在重新排（粒子挪 66–72 微米，互相碰着的粒子对一直在换），舍入那么小的差会被一步步放大；这不是哪一种算法算错了——显卡版那一块本身和处理器版只差 10⁻¹⁵，`coupling_reuse` 的解也是核对过残差的。同一个例子里，**显卡开关带来的差（358 纳米）比已经在用的 `coupling_reuse` 带来的（3,110 纳米）小一个量级**；团心的差是 19.7 纳米和 58.4 纳米，相机一个像素是 1,740 纳米。要记住的是：打开这个开关以后，带搬运的运行和以前算的**不会逐位相同**，和第 55 节记下的“笔记本和机器不逐位相同”是同一类事。

**第 3 步：推算整个小步能快几倍**（`report.py`；用单独一份原样那一列的占比；s = 18,500 个泡那一档的 处理器 ÷ 显卡 = 7.77）。

| 推算 | 式子 | 倍数 |
|---|---|---|
| (1) 只搬组内联立这一块 | 1 ÷ (1 − 0.575 + 0.575 ÷ 7.77) | **2.00** |
| (2) 所有“每个泡、每组、每对各算各的”块都按同样的倍数加速（偏乐观）：查振动表、组内联立、距离、组装、两两之间的力、主声力，合起来占 71.9 % | 1 ÷ (1 − 0.719 + 0.719 ÷ 7.77) | **2.68** |
| (3) 除接触步以外全部不花时间（上限） | 1 ÷ 0.222 | **4.50** |

事先定的读法：(3) 不到 2 倍，这条路对现在这个大小的团就此关掉；(2) 不小于 2 倍，值得考虑完整地搬，报给用户定；两者之间照实报告。**(3) 是 4.50，没有关掉；(2) 是 2.68，不小于 2——照读法是“值得考虑完整地搬，报给用户定”。**

推算 (1) 的 2.00 和打开开关实测的 2.00 对上了。

**放进闭环验一次：第 60 节的 36 条任务打开开关重跑。** 五组的配置（`configs/closed_loop_exam_<组名>.json`）一字不改，模型、18 个候选、控制器、四个起点都不动，仍是 12 条任务同时做、同一台租的机器；只在站点设置里多写一行 `"group_solve": "gpu"`（脚本从 `configs/site_server.json` 抄一份写进结果文件夹的 `site.json`，36 条运行的 `RUN.json` 里都记着这一行）。结果写在新文件夹 `data/20261224_closed_loop_exam_group_gpu`，原来的 `data/20261223_closed_loop_exam` 没有动。到位、步数、位置差的算法仍是第 60 节的 `round11/report.py`，两遍的比较是 `compare_exam.py`（`COMPARED.json`）。

成绩：

| | 原来的一遍（12-23） | 打开开关的一遍（12-24） |
|---|---|---|
| 模型 18 条：到位 | 17 | **17** |
| 模型：出事 | 0 | **0** |
| 模型没到位的 | 圆 2 的“搬过去再拉长”，步数用完 | 同一条，步数用完 |
| 手工规则 18 条：到位 | 18 | **17**（没到的也是圆 2 的“搬过去再拉长”，步数用完） |
| 手工规则：出事 | 0 | 0 |
| 累计掉块 | 36 条都是 0 | 36 条都是 0 |
| 模型的第一次决策和跑之前的核对 | 18 条相同 | 18 条相同 |
| 模型一共走的步数 / 手工规则一共走的步数 | 206 / 246 | 212 / 240 |

第 60 节跑之前给模型定的两条线（出事 0 条、到位不少于 15 条）在这一遍上照样都过。每组用的步数（四个起点依次是圆 1、圆 2、长 1、长 2；第 ④ 组只有两个长的）：

| 组 | 模型：原来 | 模型：打开开关 | 手工规则：原来 | 手工规则：打开开关 |
|---|---|---|---|---|
| ① 往回搬 | 8、10、9、9 | 10、8、8、9 | 8、16、11、19 | 14、8、12、12 |
| ② 搬得更远 | 14、14、15、17 | 14、18、17、17 | 14、14、17、19 | 14、24、23、19 |
| ③ 横着挪 | 6、8、7、11 | 6、10、7、11 | 6、8、10、16 | 6、18、9、13 |
| ④ 长团变圆 | 7、2 | 5、2 | 2、2 | 2、2 |
| ⑤ 搬过去再变形 | 19、30（没到）、12、8 | 22、30（没到）、10、8 | 20、23、18、23 | 16、30（没到）、10、8 |

用时：

| | 原来的一遍 | 打开开关的一遍 | 快了几倍 |
|---|---|---|---|
| 五组从头到尾 | 30 分 4 秒 | **17 分 52 秒** | **1.68** |
| 两遍各走了多少步旋钮（36 条加起来） | 452 | 452（碰巧相同） | |
| 每步旋钮用多久（一次仿真调用，含启动进程、读存档、相机画面、取样本、出候选） | 20.2 秒 | 11.6 秒 | 1.74 |
| 仿真器里每个小步 | 93.4 毫秒 | 50.5 毫秒 | 1.85 |
| 仿真调用合计（不含每条任务开头不走步的那一次） | 2.54 小时 | 1.46 小时 | |
| 模型加控制器合计 | 5.7 分钟 | 5.2 分钟 | |

每一组（原来 → 打开开关）：① 5 分 55 秒 → 2 分 45 秒，② 6 分 10 秒 → 4 分 53 秒，③ 4 分 45 秒 → 3 分 25 秒，④ 2 分 13 秒 → 55 秒，⑤ 11 分 1 秒 → 5 分 53 秒（各组两遍走的步数不同，看倍数要看上表的“每步旋钮”）。和上面 12 份同时计时得到的 1.71 倍相符。

**两遍走的路大多不一样。** 36 条任务里，每一次决策挑的候选两遍全相同的只有 10 条（模型 6 条、手工规则 4 条），步数相同的 14 条；到位没有相同的 35 条。两遍还挑同样的候选时，控制器看到的团差多少（团心的位置，微米）：

| 第几次决策 | 第 1 次（起点） | 第 2 次 | 第 3 次 | 第 4 次 |
|---|---|---|---|---|
| 还在比的任务 | 36 | 36 | 33 | 30 |
| 两遍看到的团完全相同的 | 36 | 19 | 0 | 0 |
| 位置差的中位数 | 0 | 0 | 4.1 | 12.0 |
| 位置差最大的 | 0 | 2.7 | 23.9 | 33.7 |

也就是：起点相同；做完一个动作，17 条任务里团已经有了差别（0.02–2.7 微米）；做完两个动作差的中位数是 4 微米，做完三个是 12 微米；两遍挑的候选多数从第 4、5 次决策起不同（26 条里 18 条），往后各走各的。我的判断：这是上面“搬运的一步把舍入大小的差放大”的直接后果——这批题的头几个动作几乎都是搬运，一个搬运是两步旋钮、400 个小步，一步里就能把 10⁻¹⁵ 的差放大到几纳米到几百纳米（上面的两个例子），再走几步就到了微米；不是显卡版算错了（那一块和处理器版差 10⁻¹⁵，团被稳住的一步 200 个小步以后只差 10⁻⁶ 纳米，纯处理器上开不开 `coupling_reuse` 在同一步搬运里差得更多）。第 55 节记过同一类的事：同一个程序在笔记本和租的机器上算，搬运以后也走开。这个判断没有另做对照去证实（比如在处理器上给粒子位置加一个舍入大小的扰动重跑一遍）。

**手工规则少到位的那一条**（⑤ 的圆 2，`move_reshape/tasks/move_130063_hand`）就是第 60 节里模型没到位的同一道题：“团已经在位置上，还要把它拉长”。原来的一遍里，三次搬运以后团落在离目标位置 18.4 微米的地方，刚在 20 微米的圈里，手工规则于是不再搬，用弱的线形声阱慢慢拉了 15 步，第 23 步到位；这一遍里同样三次搬运以后团落在 25.7 微米的地方，在圈外，手工规则接着用搬运修位置，搬运又把团压圆，来回几次，30 步用完时位置在圈里（6.4 微米）、形状差 −0.196。原来那一次到位只隔着 1.6 微米。模型在这道题上两遍都没到（形状差 −0.454 和 −0.177）。照第 60 节的规矩，这道题照原样记着，没有为它改任何东西。

实测的误差范围（第 59 节）在这一遍模型的任务上盖住的比例和原来差不多：搬运的位置 69 / 81（85 %，原来 84 %）、搬运的形状 79 / 81、其余动作的位置 23 / 26、其余动作的形状 26 / 26。

**读这些数要知道的几件事。**

- **2 倍已经拿到手的部分和还没拿到的部分。** 只搬一块已经实测 2.00 倍（12 份同时 1.71 倍）。打开开关以后一个小步剩 37.7 毫秒，其中接触步 16.8 毫秒不在这条路上；就算把其余的全部搬上显卡并且一点时间不花，也只能再快 37.7 ÷ 16.8 = 2.2 倍，实际会更少。
- **12 份同时跑时显卡是共用的。** 搬上去的块越多，12 份在显卡上排队的时间越长；(2)、(3) 两个推算用的是单独一份的倍数，12 份同时的时候会打折扣（这一块已经从 2.00 打到 1.71）。
- **(2) 是偏乐观的**：它假定查振动表、两两之间的力也能快 7.77 倍，这两块没有试。
- **处理器上现在的写法有一笔多花的**：把所有组补成最大那一组的大小，按“方程的大小的三次方”算，算的量是实际需要的 3.6–4.2 倍（我的估算）。笔记本上试了一下逐组按自己的大小解（Python 里循环 289 次调 `np.linalg.solve`，15 遍的中位数）：70.0 → 27.7 毫秒，快 2.5 倍，结果和现在的写法相对差 6 × 10⁻¹⁶。我的估算：显卡版的 7.8 倍里有一部分其实来自“不补齐”；只改处理器上的写法、不用显卡，整个小步大约能快 1.5 倍，而且 12 份同时不用排队。这只是笔记本上的一个估算，没有在租的机器上量，也没有改仿真器。
- **笔记本上的数**（RTX 4060 Laptop，先试用的）：这一块 81.6 → 11.1 毫秒（7.4 倍），打开开关以后一个小步 180 → 83 毫秒。和机器上的倍数相近。
- 只量了 2 个起点 × 2 个动作，都是 289 个粒子、18,500 个泡的团；每一格只算了一次。小的团上这一块省得少（4,000 个泡 1.6 倍）。
- **闭环的成绩本身会晃。** 只差舍入的两遍，36 条里 26 条走的路不同，到位的条数差了 1 条（手工规则 18 → 17），各条任务的步数差到 −15 到 +10 步。每条任务只跑一次时，“多到位一条、少到位一条”“多几步、少几步”这样大小的差别，分不清是做法不同还是碰巧（这里只看到一次这样的对照）。出事的条数两遍都是 0。
- 打开开关的运行和以前的运行不能逐步对着比，只能比成绩；和原来的做法一样，只在同一台计算机上的两遍之间比。
- 开关只在大团（289 个粒子、18,500 个泡）的闭环里用过，没有用它造过样本。造样本的团小得多，这一块在小的团上省得少，12 份抢一块显卡时还可能更慢（上面第二张表的 4,043 个泡那一行），没有量过整条运行。

**机器上跑的记录**（12-24 UTC；32 核 + 一块 RTX 4090，跑之前空闲；日志在 `data/20261224_run_logs/gpu_small_test/run.log`）。

| 段 | 起止（UTC） | 实际用时 |
|---|---|---|
| 1 单独一份量小步（4 格 × 3 种设置） | 15:10:08–15:12:50 | 2 分 42 秒 |
| 2 12 份同时，原样 | 15:12:50–15:14:45 | 1 分 55 秒 |
| 3 12 份同时，组内联立在显卡上 | 15:14:45–15:15:53 | 1 分 8 秒 |
| 4 单独一份量这一块（四档泡数） | 15:15:53–15:17:32 | 1 分 39 秒 |
| 5 12 份同时量这一块 | 15:17:32–15:21:10 | 3 分 38 秒 |
| 合计 | 15:10:08–15:21:10 | **11 分 2 秒**（清单的上限是半天） |

五段都正常结束，12 份的三段都是 12 份齐全，日志里没有报错。

闭环重跑（12-24 UTC；12 条任务同时做，五组一组接一组；跑之前机器空闲；日志在 `data/20261224_run_logs/gpu_small_test/run_exam_group_gpu.log`）：16:50:08–17:08:00，**17 分 52 秒**，五组的成批做和汇总都正常结束（36 条任务都写出了结果，日志里没有报错）。这一节在机器上一共用了 28 分 54 秒。

**各处改了什么。**

- 仿真器（`new_microbubble_aggregation`，没有提交）：新文件 `microbubble/_warp_groups.py`（五个核：组装、挑主元、消去、回代、加谐波）；`microbubble/gpu.py` 加 `GPUGroupSolve` 和 `complex_pairs`；`microbubble/bubble_response.py` 的 `GroupedResponse` 加参数 `device`（不给 = 在处理器上算，原来那段代码一句没动）。文档：`README.md` 的文件表加一行，`docs/MODEL_AND_CALLFLOW.md` 加一小节“组内联立放到显卡上算”。
- `worldmodel/datagen/simulate.py`：运行的 `simulation` 里或站点设置里认 `group_solve: "gpu"`（`particle_response` 把 `site["device"]` 交给 `GroupedResponse`；`run` 把这一项记进任务；两处都写了时用运行自己的）。闭环的程序 `planner/closed_loop.py`、`datagen/generate.py` 没有动（和第 60 节跑的时候是同一份）。
- 设置：新写 `configs/substep_timing.json`、`configs/group_solve_timing.json`。`configs/generator.json`、`configs/site_server.json`、`configs/site_laptop.json`、五份 `configs/closed_loop_exam_*.json` 都没有动。
- 脚本：`data/20261224_run_scripts/gpu_small_test/`（`README.txt` 是各步的命令和结果；`time_substeps.py` 第 1 步，`time_group_solve.py` 第 2 步，`run.sh` 是机器上跑的五段，`report.py` 出表；`closed_loop_exam_group_gpu.sh` 是闭环的重跑，`compare_exam.py` 把两遍逐条比）。
- 模型、候选、控制器、起点、样本都没有动。

**文件在哪里。**

- 数据：`data/20261224_gpu_small_test/`——`REPORT.json` 是两张表、三个倍数和上面各项的数；`substeps/` 是第 1 步的结果（`single.json`、`together_01…12.json`、`together_gpu_01…12.json`，`sim/` 里是每一格仿真器的输出，含每个小步的记录 `STEP_RECORDS.json` 和轨迹）；`group_solve/` 是第 2 步的结果（`single.json`、`together_01…12.json`）；`logs/` 是每个进程的日志（机器上的用户名换成了 `<user>`）。
- 闭环的重跑：`data/20261224_closed_loop_exam_group_gpu/`——五组各一个文件夹（内容同第 60 节的 `data/20261223_closed_loop_exam`）；`site.json` 是用的站点设置；`FIRST_DECISION.json` 是从第 60 节抄来的那份跑之前的核对（`report.py` 要读它）；`EXAM.json` 是这一遍的汇总表；`COMPARED.json` 是两遍逐条的比较和用时。每条任务自己的 `log.txt` 里机器上的用户名换成了 `<user>`。
- 日志：`data/20261224_run_logs/gpu_small_test/run.log`（计时的五段）、`run_exam_group_gpu.log`（闭环的重跑）。
- 命令在第 4 节。这一节照清单只出表，没有画图。12-24 照用户的要求同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的程序（本工程的 `simulate.py`，仿真器的 `_warp_groups.py`、`gpu.py`、`bubble_response.py` 和两份文档）、两份设置、脚本、机器上的日志、计时的汇总和每一格的数、打开开关重跑的五组闭环每条任务的决策记录和每条运行的记录、旋钮、样本，两张汇总表和 README；不带的：计时每一格仿真器的原始输出（约 47 MB，能重算；只带单独一份那一批——12 格和 3 次热身——的粒子位置 `substeps/sim/single/*/sim/trajectory.h5`，“每 40 个小步位置差多少”的表是从它们量的），闭环每条运行的粒子位置和跟踪结果，起点的存档。用不用这个开关（哪些运行用）、要不要完整地搬，等用户定。

## 62. 第 12 轮“补偏离中心的闭环数据（固定显卡开关，成绩只看总数）”：在 8 个进训练的大团起点上跑了 480 条闭环任务（手工规则和模型都是 160 条到位 159 条，分不清；探索控制器 152 条；都没有出事），6,511 步并进训练集，从默认模型接着训三个种子；新模型原来的四条判据全过（12-1 过），26 条闭环到位 25 条、没有出事（12-4 过），可是偏离中心的 13 步强拉长它平均只说 −0.2 微米（实测 +5.0，线是 2.5；12-2 没过）——光靠这样补数据没有把盲区补上；“还差几步”的离线函数两条预设的线都没到，只记录；默认模型和各份默认配置都没有换（2026-12-25；闭环和训练在租的机器上跑，判据、出表、画图、动画在笔记本上）

**这一节做了什么。** 第 60 节的确认考试留下一条没到位的任务（圆的团“搬过去再拉长”），直接原因是：团离开芯片中心以后，用强的线形声阱拉长会把团沿通道往外推，每一步大约漂 0.020 × 离中心的距离；13 个这样的步实测平均漂 +5.0 微米，模型事先说的平均只有 +0.1 微米——模型不知道这件事，因为训练数据里的变形几乎都发生在芯片中心附近。清单“第 12 轮”不手写“动作副作用表”，而是给模型补它没见过的数据，看光靠补数据能不能把这个盲区补上。四处改动，另加两条从这一轮起固定下来的规矩：

- **规矩 A**：130 微米一档的大团闭环一律打开显卡开关（第 61 节的 `"group_solve": "gpu"`）。
- **规矩 B**：成绩只按总数读，不逐条比。
- **改动点 1**：在 8 个进训练的大团起点上收 480 条闭环任务的数据。
- **改动点 2**：加一个只用来收数据的**探索控制器**（大部分时候照模型控制器挑动作，偶尔随机挑一个）。
- **改动点 3**：把这 480 条任务里执行过的每一步并进训练集，从默认模型出发接着训三个种子，存成新模型；**默认模型不换**。
- **改动点 4**：离线学一个“**还差几步**”的函数（给一个状态和一个目标，估计照现在的做法还要走几步才到位），只做离线检查，不接进闭环。

**没有动的**：手工规则、模型控制器、路标表、打分；18 个候选和它们的做法；4 个考试用的起点（圆 1 = 130055、圆 2 = 130063、长 1 = 130071、长 2 = 130079）和它们的任何记录都没有进训练；默认模型 `models/20261222_unit_tolerance` 和各份默认配置（`configs/closed_loop_expected.json`、五份考试配置、`configs/generator.json`、`configs/site_server.json`、`configs/unit.json`、`configs/error_range.json`）；仿真器。没有手写“动作副作用表”，没有把“还差几步”接进闭环，没有完整地把仿真器搬到显卡上。

**两条规矩怎么落实的。**

- **规矩 A**：这一轮的两批闭环（480 条收数据的任务、新模型的 26 条任务）都由脚本从 `configs/site_server.json` 抄一份站点设置、加上 `"group_solve": "gpu"`，存成结果文件夹里的 `site.json`，再用它跑；`configs/site_server.json` 和 `configs/generator.json` 没有改。全部在同一台租的机器上，12 条任务同时做。每条运行的 `RUN.json` 的 `site` 一节里都记着这一行：480 条里 474 条有运行、474 条都记着；另外 6 条（同一个起点的 2 个目标 × 3 种控制器）一步都没走就到位了（目标离起点不到 20 微米、形状差不到 0.10），没有调用过仿真器，所以没有运行记录。新模型的 26 条任务都有运行，26 条都记着。
- **规矩 B**：比较两种控制器或两个模型时，只比一批任务加起来的三个数——到位条数、出事条数、总步数；到位率旁边附 95 % 的 Wilson 区间（一种给“n 条里成了 k 条”这样的比例算可信范围的标准算法），两个区间重叠就记为“分不清”。这一节不对单条任务的差别下结论，也没有为哪一条任务改任何东西；单条记录照常保存。

**改动点 1：480 条任务是怎么定的。**

| 项目 | 取值 |
|---|---|
| 起点 | `data/20261220_large_train_starts` 的 8 个：圆的 130087、130095、130103、130111；长的 130119、130127、130135、130143（等效直径约 130 微米） |
| 每个起点的目标 | 20 个，三个数各自均匀随机抽，随机数种子 20261225 写在配置里 |
| 目标位置（相对起点） | 沿通道 −300 到 +300 微米，横向 −100 到 +100 微米 |
| 目标形状 ln(长 ÷ 宽) | 0.10 到 0.55（数本身，不是相对起点） |
| 到位标准 | 位置差不超过 20 微米，并且形状差不超过 0.10 |
| 步数上限 | 30 步 |
| 控制器 | 手工规则（`hand`）、模型（`model`）、探索控制器（`model_explore`），三种用同一批 160 个目标 |
| 任务总数 | 8 × 20 × 3 = 480 条 |

任务的种类仍是搬运（`move`），路标表照旧：先到位置并保持，再是任务目标。配置是 `configs/closed_loop_off_centre.json`，由 `data/20261225_run_scripts/round12/make_config.py` 从 `configs/closed_loop_expected.json` 抄出来、改四处：`tasks.move`（形状容差 0.15 → 0.10、步数上限 20 → 30）、新加的目标清单 `tasks.goals`、`controllers` 加上 `model_explore`、新加的 `explore`（概率 0.2、种子 20261225）；`criteria` 一节拿掉（这一遍不设线，只报总数）。模型、候选、打分、界线、提前量、路标表各节都没有动。

**改动点 2：探索控制器（`model_explore`）。** 每次决策先照模型控制器原样算一遍（三份模型的回答、被危险界线 `hazard_max` = 0.2 挡掉的候选、步数装不下的候选、路标、挑中的候选），然后以 0.2 的概率改成从“没有被挡掉、步数也装得下”的候选里均匀随机挑一个，其余 0.8 的时候不改。随机数发生器的种子是（配置的种子，起点的种子，这个起点的第几条任务，第几步），所以同一条任务重跑时每一步随机不随机、随机挑中哪一个都相同；种子写在 `TASK.json` 的 `explore` 里，每次决策的记录里多一项 `explored`（这一步是不是随机挑的），随机挑的那一步另记 `model_candidate`（模型原来要挑的候选）。它只用来收数据：成绩单独列，不进任何过关线。

**程序改了什么。**

- `worldmodel/planner/closed_loop.py`：
  - `tasks()` 多认一种写法：配置里有 `tasks.goals` 时直接照目标清单列任务（任务名 `move_<起点>_<第几个目标>_<控制器>`）；不写时列出来的任务和原来逐字节相同；
  - 控制器 `model_explore`（上面那一段）；别处凡是“控制器是 `model`”的判断改成“是 `model` 或 `model_explore`”（路标表、自动调提前量、动作表加长都照模型控制器来）；
  - `batch` 多一个可以不写的参数 `ONLY_JSON`（只做名单里的任务，试跑 24 条用）；
  - 新命令 `as_forks OUT_DIR DATA_DIR FIRST_NUMBER`：把做完的闭环任务的运行当成“读档分叉”挂进一个样本文件夹（每条任务一个候选号，从 123 起），之后照常 `generate collect`、`retake` 就得到训练样本；一条任务只留分叉那一步以后的步（压实的那几步是起点自己的，不重复算）；
  - 新命令 `retold CONFIG_JSON OUT_DIR OUT_JSON`：把一遍闭环里执行过的每个动作，让另一组模型（配置里只读 `model_dirs`）从同一个状态重答一遍，和量到的结果并排写出来（过关线 12-2 用）。
- `worldmodel/model/unit.py` 的 `watch_rows`：判据 1-1 盯的“先压一步、再开点形”的分叉原来按“候选号不小于 63”认，现在加了上界（63–110 自己那一段），新加的 123 号以后不会被错认成它们；已有训练集上盯的行逐个相同（1,220 行）。
- `worldmodel/planner/fork_states.py`：候选号的表里加了一行（123–182 = 闭环任务的运行）。
- `configs/model_field_unit.json`：`data.fork_training.candidates` 加上 123–182（闭环任务的行才会进训练那一份；8 个起点本来就在 `fork_training.seeds` 里）；`configs/fork_test.json` 只改了一句说明。
- 新文件：`worldmodel/planner/steps_to_go.py`（改动点 4）、`worldmodel/figures/off_centre.py`（这一节的三张图）、`configs/closed_loop_off_centre.json`、`configs/error_range_off_centre.json`、`configs/steps_to_go.json`、脚本文件夹 `data/20261225_run_scripts/round12/`。
- `data/20261221_run_scripts/round5/loop_cases.sh`（做闭环例子动画的脚本）：链接分叉用的相对路径改成现算的，闭环文件夹在 `data/` 下面再深一层时也能用；原来的用法得到的链接不变。
- `tools/sync_to_github.py`：“例子动画画的闭环任务，运行文件夹里的文件全带”这条规则（`LOOP_SHOWN`）原来只认 `data/` 下面一层的闭环文件夹，现在也认再深一层的（`data/<文件夹>/<组名>`）；原有各项选中的文件不变。

**跑之前在笔记本上的核对（都对上了）。**

1. 改过的 `tasks()` 配原来的六份配置（`closed_loop_expected.json` 和五份考试配置）重列任务：52 份 `TASK.json` 和各自的 `TASKS.json` 与存档逐字节相同。
2. 改过的 `control()` 和改之前的程序在三个存档的第一次决策上各算一遍（`move_130055_model`、`shape_130071_model`、`move_130071_hand`）：`HISTORY.json`、`OFFER.json`、挑选记录逐字节相同，挑的候选和机器上的记录相同。
3. 新配置列出 480 条任务，目标的数和配置逐个相同，160 条探索任务的种子各不相同。
4. 探索控制器在笔记本上短跑一条（考试起点上、只为验程序，记录在临时文件夹里、不进任何数据；概率调成 1.0、4 步上限、打开显卡开关）：6 次随机挑的都没有被挡掉，重算随机数得到同一个候选，`RUN.json` 里记着显卡开关。
5. `as_forks`、`collect`、`retake` 在这条短跑上：8 条样本，只有分叉那一步以后的步，和任务自己存的样本逐个数相同。
6. 已有的训练集用新旧两版程序各读一遍：进训练的行、判据盯的行逐个相同（训练 132,551 行，盯 1,220 行）；闭环任务的行在新的候选名单下进训练（8 行里 8 行）、在旧名单下不进（0 行），没有一行被判据 1-1 盯上。
7. `retold` 用默认模型重答第 60 节的记录：单步的动作和当时记下的回答相同（13 个动作最大差 0.00001），过关线 12-2 的 13 步重现了清单里的数（模型说 +0.1 微米、实测 +5.0 微米）；搬运（两步的动作）重答和当时记的不同（58 次，中位数差 6.5 微米、最大 29 微米），所以重答只拿单步的动作来比。
8. 出表的脚本重现了清单里的斜率 0.020（两遍考试里模型的 42 个强线形声阱的步，0.0201；只算第 60 节那一遍是 0.0246、18 步）。

**清单的前提和仓库里数出来的对不上的三处（都只影响改动点 4），跑之前报给了用户。**

| 清单写的 | 仓库里数出来的 |
|---|---|
| 检验用“4 个考试团的 71 条轨迹” | 两遍考试一共 72 条（其中 69 条到位） |
| 强拉长步“6 个把团推出圈、5 个没推出圈” | 第 60 节那一遍是 3 个和 8 个（推出去 0.5、0.6、2.4 微米），第 61 节那一遍是 4 个和 12 个 |
| 手写打分的排序相关 0.74 | 0.59（只算决策点）或 0.70（连最后一个状态也算） |

先期试算的脚本不在仓库里，问了用户、没有拿到，所以改动点 4 照这里写明的定义、用 72 条轨迹算；**下面表里“先期试算”那一列和这一轮的数不是同一套算法，只能并排看，不能当成复现。**

**我定的几处（清单没有写到，跑之前一并报给了用户）。**

- 新模型的 26 条任务的配置除了 `model_dirs` 以外还把 `controllers` 减成只有 `model`（清单要的是 26 条模型任务；手工规则不读模型，重跑它只是重复）。
- 过关线 12-3（误差范围）要用新模型自己的闭环记录，所以放在 26 条闭环之后算。
- 试跑的“每步约 12 秒”我定成 9–16 秒算对；“约两成”定成“随机挑的比例的 95 % 区间含 0.2”算对。
- 候选号 123–182 给了闭环任务的运行。

**机器上跑出来的结果。** 用户看过跑之前的报告以后同意上传和四个阶段：试跑 24 条 → 其余 456 条 → 并进训练集、接着训三个种子 → 新模型的 26 条闭环。

**先试跑的 24 条**（每个起点的第 0 个目标 × 三种控制器；`collect_data.sh 12 pilot`）：11:13:41–11:21:44 UTC，8 分 3 秒，24 条都到位。清单要的五项核对都对（`check_pilot.py`，记录在 `data/20261225_closed_loop_off_centre/PILOT_CHECK.json`）：

1. 24 条运行的 `RUN.json` 都记着 `"group_solve": "gpu"`；
2. 每步仿真 14.8 秒（312 步；跑之前定的界线是 9–16 秒，清单估的是约 12 秒；各条任务在 11.7–16.5 秒之间）；
3. 480 条任务的目标位置和形状与配置里的清单逐个相同；
4. 探索控制器 56 次决策里随机挑了 6 次（10.7 %，95 % 区间 5.0–21.5 %，含 0.2），随机挑中的候选都没有被挡掉，另两种控制器的记录里没有 `explored` 这一项；
5. 24 条都写出了结果，日志里没有报错。

五项都对以后才跑其余的 456 条（`collect_data.sh 12 rest`）：11:23:24–13:45:16 UTC，2 小时 21 分 52 秒；480 条都写出了结果，成批做的日志里没有 `ERROR`，480 份任务日志里没有 `Traceback`。

**480 条任务的总数（规矩 B：只读总数）。**

| 控制器 | 到位 | 到位率的 95 % 区间 | 出事 | 步数用完 | 总步数 | 圆的起点（80 条） | 长的起点（80 条） |
|---|---|---|---|---|---|---|---|
| 手工规则 `hand` | **159 / 160** | 96.5–99.9 % | 0 | 1 | 2,247 | 79 条（93.3–99.8 %），1,145 步 | 80 条（95.4–100 %），1,102 步 |
| 模型 `model` | **159 / 160** | 96.5–99.9 % | 0 | 1 | 1,930 | 80 条（95.4–100 %），965 步 | 79 条（93.3–99.8 %），965 步 |
| 探索控制器 `model_explore`（只收数据，单独列） | 152 / 160 | 90.4–97.4 % | 0 | 8 | 2,334 | 77 条（89.5–98.7 %），1,163 步 | 75 条（86.2–97.3 %），1,171 步 |

- **手工规则和模型分不清**：两个区间一样（也就重叠）。总步数模型少 317 步（少 14 %）；清单只给到位率定了“区间重叠 = 分不清”的读法，步数照规矩只报数。
- 三种控制器都**没有出事**，也没有团跑出视野；没到位的 10 条都是“步数用完”（30 步）。
- 探索控制器 1,313 次决策里随机挑了 265 次（20.2 %，95 % 区间 18.1–22.4 %）；随机挑中的候选没有一个是被界线挡掉的。
- 480 条一共走了 6,511 步旋钮；仿真合计 100,062 秒，每步 15.4 秒（12 条同时做）；控制器每次决策的中位数 1.5 秒、最长 2.2 秒。
- 没到位的 10 条（照规矩 B 只记名字，不从单条下结论，也没有为它们改任何东西）：`move_130111_17_hand`，`move_130127_14_model`，探索控制器的 `move_130103_07`、`move_130103_17`、`move_130111_13`、`move_130119_02`、`move_130127_16`、`move_130135_13`、`move_130135_16`、`move_130143_01`。

三种控制器各做了哪些动作（次数；搬运一次是两步旋钮）：

| | 决策次数 | 搬运 | 强的线形声阱 | 弱的线形声阱 | 点形两对 | 团离芯片中心 100 微米以外时做的决策 | 其中强的线形声阱 |
|---|---|---|---|---|---|---|---|
| 手工规则 | 1,264 | 983 | 16 | 265 | 0 | 584 | 10 |
| 模型 | 1,024 | 906 | 100 | 18 | 0 | 438 | 69 |
| 探索控制器 | 1,313 | 1,021 | 177 | 97 | 18 | 589 | 107 |
| 其中随机挑的 | 265 | 90 | 78 | 79 | 18 | | |

这一轮要补的“偏离中心的强拉长”主要是模型和探索控制器带来的（手工规则几乎不用强的线形声阱）；点形两对只在随机挑的时候出现过。

**新数据里强的线形声阱把团往外推多少。** 480 条任务里执行过 293 步强的线形声阱（手工规则 16、模型 100、探索控制器 177；团在离芯片中心 −296 到 +329 微米之间）。每一步沿通道漂了多少，对这一步之前团离中心的位置拟合直线：**斜率 0.014**（0.0136；截距 0.49 微米；过原点拟合 0.0137）。清单里的 0.020 是确认考试两遍里模型的 42 步量的。按离中心多远分开看强拉长（候选 5，219 步）往外漂的平均：

| 离中心 | 步数 | 往外漂的平均（微米） |
|---|---|---|
| 不到 50 微米 | 43 | +0.9 |
| 50–100 | 26 | +1.4 |
| 100–150 | 32 | +1.7 |
| 150–200 | 55 | +3.2 |
| 200 以上 | 63 | +2.9 |

离中心 100 微米以外的强拉长一共 150 步，平均往外漂 **+2.75 微米**（四种强的线形声阱合起来 186 步，+2.80）；照过关线 12-2 的取法（执行时团在起点前方至少 100 微米）是 83 步、平均 +3.3 微米（圆的起点 63 步 +3.7，长的起点 20 步 +1.9）。也就是：**新数据里确实有这个现象，方向和清单说的一样，大小比确认考试那 13 步（+5.0 微米）小一些。**

训练样本里“线形声阱对准团心、团不小于 120 微米”的步：原来的训练集 1,212 步，几乎都在离中心 ±100 微米以内；这一轮并进去 3,583 步（673 次线形声阱的决策，加 2,910 次搬运各自对准团心的那一步），铺满了 −300 到 +300 微米（图 `fig_off_centre_data.png` 的 e）。

**改动点 3：并进训练集，接着训三个种子**（`train.sh`；13:47:31–15:09:44 UTC，1 小时 22 分 13 秒，其中训练 1 小时 20 分 41 秒）。

- `as_forks`：474 条有运行的任务（另 6 条一步没走）挂成候选号 123–182 的“读档分叉”，6,511 步；连同原来训练集的 3,475 条运行，合成的一份（`data/20261225_train_runs_with_closed_loop`）有 3,949 条运行、154,552 行样本。
- `same_earlier_rows.py` 核对：原来就有的行逐个数相同（`dataset.npz` 39,846 行、`dataset_main_clump.npz` 148,041 行，没有一列不同）；新并进去 6,511 行，按起点是 896、734、736、907、831、860、957、590；**考试用的四个起点 0 行**。
- 进训练那一份从 132,551 行变成 139,062 行（多的正好是 6,511）。
- `tools/retrain_unit.sh models/20261225_unit_off_centre data/20261225_train_runs_with_closed_loop models/20261222_unit_tolerance`：做法同第 53 节的 C——模型 B 的每个种子从默认模型同一个种子的权重出发训 12 遍、学习率是原来的三分之一，形状小网络和档次头在同一份数据上从头重训；`configs/unit.json` 和它点到的三份配置里的训练设置都没有动（只有上面说的候选名单加了 123–182）。三个种子的每一步都正常结束（`models/20261225_unit_off_centre/DONE`）。
- **四条判据在笔记本上算的。** 机器上最后一步 `unit criteria` 以“浮点异常”退出（退出码 136）：脚本里 4 次，我又原样试了 9 次，13 次都是。加上 Python 的出错追踪以后看到每次都死在同一行——`worldmodel/model/data.py` 的 `knob_numbers`（对整张样本表算 cos、sin 的那一句，numpy 里面），有时在第一次读样本时、有时在后面某一次。这是第 53、54 节记过的同一个毛病，以前重试能过，这一次一直不过；原因没有查。训练本身、重答、闭环都没有碰到它。同一份程序、同一份模型在笔记本上一次算完（87 秒），`CRITERIA.json` 就是这一次写的；判据的数离线都很远（见下表），不是差一点的那种。机器上 9 次的出错追踪留在 `data/20261225_run_logs/round12/criteria_fault.log`、`criteria_try_1…8.log`。

**四条过关线**（跑之前定的，没有改）。

| 线 | 要求 | 结果 | 过没过 |
|---|---|---|---|
| 12-1 | 新模型原来的四条判据全过 | 1-1：20 个点形三对的分叉 20 个说“会失败”，48 个真没事的线形和搬运分叉里把握超过 0.2 的 0 个；1-2：说的失败比例 ÷ 真的 = 1.008（允许 0.67–1.5）；1-3：搬运第一步方向的余弦中位数 0.993、长度比 1.03，一步的位置误差 6.95 微米（比第 49 节的默认模型小 2.78，区间 −2.99 到 −2.57）；1-4：整段的形状误差 0.148（比第 49 节的默认模型 +0.003，区间 −0.010 到 +0.015，含 0），五档答对率 66.4 %（比它 −2.1 个百分点，区间 −6.2 到 +2.5，含 0） | **过** |
| 12-2 | 偏离中心的 13 步强拉长上，新模型预测的沿通道漂移平均不小于 2.5 微米（实测 +5.0，默认模型 +0.1） | 新模型 **−0.2 微米**（−0.23；三个种子各是 −0.42、+0.12、−0.39）；默认模型 +0.10；实测 +5.04 | **没过** |
| 12-3（只报告） | 实测的误差范围（第 59 节的方法）盖住多少 | 用新模型自己的 26 条闭环重标：搬运 24.0 微米（82 个动作）、其余动作 10.3 微米（37 个）；轮流留出一个起点时盖住 89 %、92 %。默认模型原来的范围（22.5、7.9 微米）套在新模型的记录上：搬运的位置 71 / 82（87 %），其余动作的位置 34 / 37（92 %），形状 82 / 82、37 / 37 | — |
| 12-4 | 新模型在 26 条模型任务上出事 0 条、到位不少于 24 条（默认模型 25 条） | **到位 25 / 26**（95 % 区间 81.1–99.3 %），出事 0 条，总步数 258 | **过** |

照清单事先写的读法：**12-2 没过 → 照原样报告，这一轮不改结构。**“12-1 和 12-2 都过 = 光靠补数据就能补上盲区”这一条不成立。默认模型没有换。

和 12-1 的四条判据并排，默认模型（`models/20261222_unit_tolerance`，当时在机器上算的）是：1-1 同样 20 / 20 和 0 / 48；1-2 1.008；1-3 余弦 0.997、长度比 1.10，位置误差 6.98 微米；1-4 形状误差 0.143、五档答对率 68.5 %。也就是新模型在这些老指标上和默认模型差不多，形状两项的差在区间里含 0。

**新模型的 26 条闭环**（`closed_loop_new_model.sh 12`；15:15:09–15:30:30 UTC，15 分 21 秒；26 条运行的 `RUN.json` 都记着显卡开关）。按组的总数（默认模型在考试的五组上有两遍：第 60 节不开显卡开关的一遍、第 61 节打开开关的一遍；原来的 8 条只有第 57 节不开开关的一遍）：

| 组 | 任务 | 新模型：到位，总步数 | 默认模型：到位，总步数 |
|---|---|---|---|
| 原来的 8 条（变形 4、搬运 4） | 8 | 8，45 | 8，50 |
| ① 往回搬 150 微米 | 4 | 4，35 | 4，36；4，35 |
| ② 搬 300 微米 | 4 | 4，66 | 4，60；4，66 |
| ③ 横着挪 100 微米 | 4 | 4，36 | 4，32；4，34 |
| ④ 长的团变圆 | 2 | 2，6 | 2，9；2，7 |
| ⑤ 搬过去再变形 | 4 | 3，70 | 3，69；3，70 |
| 合计 | 26 | **25，258**（出事 0） | 25，256；25，262（出事 0） |

两个模型到位率的区间一样（25 / 26：81.1–99.3 %），**分不清**。考试的 18 条里，新模型和默认模型打开开关的那一遍每一次决策挑的候选**逐个相同的有 16 条**；不同的两条（③ 的圆 2、④ 的长 1）也都到位。没到位的还是同一道题（⑤ 的圆 2，“搬过去再拉长”），结束时的状态和默认模型那一遍一模一样：位置在圈里（离目标 14.8 微米），ln(长 ÷ 宽) 0.483，离目标 0.660 还差 0.177。

**12-2 为什么没过：另外查的一件事。** 清单的读法只分“过”和“没过”，这里多看了一步“模型是在没见过的团上不会，还是连训练过的步也没学会”：用新命令 `retold` 让新模型把 480 条收数据的任务里执行过的单步动作（691 个）从当时的状态重答一遍，和量到的比（笔记本上算的；这些步都是它训练时见过的）。

| 强的线形声阱的步（293 步） | 量到的 | 新模型说的 | 默认模型说的 |
|---|---|---|---|
| 沿通道漂移对离中心位置的斜率 | 0.0136 | 0.0015 | 0.0002 |
| 离中心 100 微米以外的 186 步，往外漂的平均（微米） | +2.80 | +0.31 | +0.06 |
| 其中强拉长（候选 5）150 步 | +2.75 | +0.28 | +0.05 |

**连训练过的步，新模型说的往外漂也只有量到的一成左右**（默认模型几乎是 0，新模型往对的方向动了一点：+0.06 → +0.31 微米，量到的是 +2.80）。所以不是“换了团就不会”，而是这样接着训没有把这件事学进去。数在 `data/20261225_off_centre_checks/TOLD_ON_COLLECTED.json`（`told_on_collected.py`）。我的判断（没有另做试验验证）：这个现象在总的训练误差里占得太小——偏离中心的强的线形声阱只有 186 步，占进训练的 139,062 行的 0.13 %，每步只有 3 微米上下，而模型一步的位置误差中位数是 7 微米、搬运的一步有几十微米；接着训只有 12 遍、学习率是原来的三分之一，位置这一项主要还是被大的挪动带着走。

**改动点 4：“还差几步”的离线检查**（`worldmodel/planner/steps_to_go.py`，配置 `configs/steps_to_go.json`；在笔记本上算，19 秒；结果 `data/20261225_off_centre_checks/STEPS_TO_GO.json`）。

- **学的数据**只有这一轮的 480 条轨迹：4,081 个状态，事后重标成 45,506 条样本（一条轨迹上任取前后两个状态，把后面真到过的状态当成目标，答案 = 从前面那个状态起走了几步第一次落进这个目标的到位标准）。模型是 ExtraTrees（300 棵树，叶子最少 2 条样本）。考试用的四个起点的记录一条都没有进。
- **检验的数据**是确认考试的两遍（第 60、61 节）：72 条轨迹（69 条到位），460 个决策点。
- 输入里最管用的是“离目标的距离”（重要性 0.71），其次是沿通道的差（0.10）。

| 四个数 | 这一轮 | 先期试算（不是同一套算法） |
|---|---|---|
| 1 平均差几步 | 2.83 步（把任务结束时的状态也算上是 2.51） | 2.74 |
| 2 和真实剩余步数的排序相关；手写的打分 | **0.73**；0.59（把结束时的状态也算上：0.82；0.70） | 0.78；0.74 |
| 3 16 道搬运题的第一次决策，照它挑是不是搬运 | **15 / 16**（另一道是 ③ 的长 1，挑了弱的线形声阱）；把动作自己占的步数也加上再比是 9 / 16 | 11 / 16 |
| 4 强拉长把团推出圈的步里它更想用弱的线形声阱的；没推出圈的步里它更想用强拉长的 | 4 / 7；11 / 20（第 60 节那一遍 2 / 3、5 / 8，第 61 节那一遍 2 / 4、6 / 12） | 6 / 6；5 / 5 |

**跑之前定的读法**：第 3 个数 16 / 16 并且排序相关不低于 0.85，下一轮才考虑放进闭环试；否则只记录。结果是 15 / 16 和 0.73，**两条都没到，只记录，不提放进闭环**。能说的只有：它比手写的打分排得准一些（0.73 对 0.59），第 4 个数说明它在“该不该强拉长”这件事上并不可靠（4 / 7 和 11 / 20，接近一半一半）。

**读这些数要知道的几件事。**

- **这一轮问的是“光靠补数据能不能把盲区补上”，照这样补，答案是不能。** 数据收到了（偏离中心的强的线形声阱 186 步，平均往外漂 2.8 微米），也并进了训练，可是新模型在这些步上只说 0.3 微米，在考试的 13 步上说 −0.2 微米。清单事先定了 12-2 不过就不改结构，这一轮到这里为止；下一步怎么走等用户定。
- **新模型不比默认模型差，也没有比它好。** 老的四条判据差不多；26 条闭环到位数相同、都没有出事，考试的 18 条里 16 条挑的候选逐个相同。成绩上没有换默认模型的理由，默认模型没有换。
- **规矩 B 分得开多大的差别。** 160 条里到位 159 条的区间是 96.5–99.9 %，152 条的区间是 90.4–97.4 %，这两个区间还有一点重叠——照规矩连“159 对 152”也只能记成分不清。26 条的批更粗：25 / 26 的区间是 81.1–99.3 %。所以这条规矩现在能挡住“从一两条任务下结论”，可是要靠它分出两个控制器或两个模型的好坏，一批得有更多任务，或者差别得更大。
- **480 条任务的成绩是默认模型的，不是新模型的。** 表里的“模型 159 / 160”是默认模型在 8 个进训练的起点上控制的结果（这些团默认模型训练时也见过，只是没见过它们离开中心以后的样子）。新模型的闭环成绩只有那 26 条。
- **探索控制器只为收数据。** 它到位 152 条不算成绩；要紧的是它随机挑了 265 次，都只在没被界线挡掉的候选里挑，160 条没有一条出事。
- **每步仿真 15.4 秒，比清单估的 12 秒慢**（试跑 14.8 秒，在跑之前定的 9–16 秒以内）；新模型的 26 条是每步 10.4 秒，第 61 节是 11.6 秒。为什么这一批慢一些没有查。
- **四条判据是在笔记本上算的**，以前各轮是在租的机器上算的；模型、程序、样本是同一份。机器上那个“浮点异常”这一回 13 次都没过去，死的位置找到了，原因没有查。
- **6 条任务一步没走**（起点 130143 的第 06、08 个目标 × 三种控制器）：随机抽到的目标离起点太近，一开始就在到位标准以内。它们算在“到位”里，没有运行记录，也没有步进训练。
- **“还差几步”的“先期试算”一列不是同一套算法**（脚本不在仓库里，轨迹数和前提也对不上，见上面“对不上的三处”），只能并排看。
- 闭环都在同一台租的机器上跑、都开着显卡开关；和默认模型比的时候，考试的 18 条有同样开着开关的一遍（第 61 节），原来的 8 条只有不开开关的一遍（第 57 节）。

**机器上跑的记录**（12-25 UTC；32 核 + 一块 RTX 4090；日志在 `data/20261225_run_logs/round12/`）。

| 阶段 | 起止（UTC） | 实际用时 |
|---|---|---|
| 1 试跑 24 条（`pilot.log`） | 11:13:41–11:21:44 | 8 分 3 秒 |
| 2 其余 456 条（`rest.log`） | 11:23:24–13:45:16 | 2 小时 21 分 52 秒 |
| 3 并进训练集、接着训三个种子、重答考试的记录（`train.log`） | 13:47:31–15:09:44 | 1 小时 22 分 13 秒 |
| 4 新模型的 26 条闭环、重标误差范围（`new_model.log`） | 15:15:09–15:30:30 | 15 分 21 秒 |
| 四个阶段合计 | | **4 小时 7 分 29 秒** |

第 3、4 阶段之间（15:09–15:14 UTC）是判据在机器上的那几次重试，都没有算出来。笔记本上：四条判据 87 秒；“还差几步”19 秒；两个模型各重答一遍 480 条任务的动作，17 分钟和 25 分钟（后一遍和动画同时算）；六个例子动画每个约 11–12 分钟。

**图和动画**（都在笔记本上画；`worldmodel/figures/off_centre.py`）。

- `figures/20261225_off_centre/fig_off_centre_data.png`（`data`）：a 三种控制器各一小格，160 个目标相对起点的位置，颜色 = 到位还是步数用完，形状 = 起点是圆的还是长的；b 到位率和 95 % 区间（全部、圆的起点、长的起点）；c 总步数；d 强的线形声阱每一步沿通道漂了多少对团离中心的位置，这一轮的 293 步和确认考试的 42 步各一条拟合线（斜率 0.014、0.020）；e 训练样本里“线形声阱对准大团”的步按离中心的位置的分布，原来的 1,212 步和这一轮并进去的 3,583 步。
- `figures/20261225_off_centre/fig_off_centre_model.png`（`model`）：a 过关线 12-2 的 13 步，每一步实测的、默认模型说的、新模型说的沿通道漂移，横线是各自的平均，虚线是 2.5 微米；b 确认考试里全部 25 步强的线形声阱，模型说的对量到的；c 26 条模型任务各用了几步，新模型和默认模型并排，没到位的画空心；d 两类动作的位置误差范围，两个模型各一根柱。
- `figures/20261225_off_centre/fig_steps_to_go.png`（`steps`）：a 检验轨迹每个决策点上估计的“还差几步”对真实剩余步数；b 排序相关，学出来的函数和手写的打分，虚线是 0.85；c 16 道搬运题的第一次决策挑中搬运的有几道，虚线是 16；d 强拉长的步里两种情况各有几步合它的意。
- **新模型的六个闭环例子动画**（`figures/20261225_off_centre_cases/<组名>/test_case_run_<起点>.mp4`，同名的 `.png` 是最后一帧；六组题各一条，四个考试起点都有；画法同以前各节：a 通道里的团和声压，b 放大的团，c 16 片喇叭，d 各量随时间；动画从起点压实的那几步画起，把握是种子 0 一份模型的）：

| 组 | 任务 | 结果 | 文件 |
|---|---|---|---|
| 原来的 8 条 | 长 2 搬 150 微米（`move_130079_model`） | 9 步到位 | `expected/test_case_run_130079.mp4` |
| ① 往回搬 | 圆 1 往回搬 150 微米（`move_130055_model`） | 10 步到位 | `back/test_case_run_130055.mp4` |
| ② 搬得更远 | 长 1 搬 300 微米（`move_130071_model`） | 17 步到位 | `far/test_case_run_130071.mp4` |
| ③ 横着挪 | 圆 2 横着挪 100 微米（`move_130063_model`） | 12 步到位（和默认模型那一遍走的路不同的两条之一） | `across/test_case_run_130063.mp4` |
| ④ 长团变圆 | 长 1 变圆（`shape_130071_model`） | 4 步到位（另一条走的路不同的） | `rounder/test_case_run_130071.mp4` |
| ⑤ 搬过去再变形 | 圆 2 搬 150 微米再拉长（`move_130063_model`） | **30 步用完，没到位**（位置在圈里，形状还差 0.177） | `move_reshape/test_case_run_130063.mp4` |

**文件在哪里。**

- 收数据的 480 条闭环：`data/20261225_closed_loop_off_centre/`——`config.json`（用的配置）、`site.json`（用的站点设置，含显卡开关）、`TASKS.json`、`PILOT.json`（试跑的 24 条）、`PILOT_CHECK.json`（五项核对）、`batch_pilot.log`、`batch_rest.log`、`tasks/<任务名>/`（每条任务的目标、每次决策的记录、结果、用时、运行）。
- 并进以后的训练集：`data/20261225_train_runs_with_closed_loop/`——`CLOSED_LOOP_RUNS.json`（哪条任务是哪个候选号、几步）、`dataset.npz`、`dataset_main_clump.npz` 和两份说明；`runs/` 里是指向各批运行的链接（笔记本上只留了读音调表要的一个）。
- 新模型：`models/20261225_unit_off_centre/`——三个种子（`seed0…2/base`、`shape_net`、`combined`）、`CRITERIA.json`（四条判据，笔记本上算的）、`ERROR_RANGE.json`（重标的误差范围）、`COUNTS.json`、`DONE`、`logs/`（`criteria_laptop.log` 是笔记本上那一次）、`cases/`（例子动画用的一步检验）。
- 新模型的 26 条闭环：`data/20261225_closed_loop_off_centre_model/<组名>/`（`expected`、`back`、`far`、`across`、`rounder`、`move_reshape`；每组有自己的 `config.json`），`site.json`，`inside_default_range.json`（默认模型的范围盖住多少）。
- 核对和汇总：`data/20261225_off_centre_checks/`——`REPORT.json`（这一节的总数、斜率、四条过关线、各阶段的时间）、`retold_<模型>_<组名>.json`（两个模型重答考试的记录）、`retold_<模型>_collected.json`（重答 480 条任务）、`TOLD_ON_COLLECTED.json`、`STEPS_TO_GO.json`。
- 日志：`data/20261225_run_logs/round12/`（四个阶段各一份，`check_pilot.log`，判据出错的追踪）；下载下来的日志里机器上的用户名都换成了 `<user>`。
- 脚本：`data/20261225_run_scripts/round12/`（`README.txt` 是各步的命令和结果）。命令在第 4 节。
- 12-25 照清单的第 7 步同步到了 GitHub（`OZAKI39/trial_shape_change`）：这一节的程序、配置、脚本、机器上的日志；480 条收数据的任务每条的目标、决策记录、结果、用时和每条运行的记录、旋钮、样本；并进以后的训练集（汇总成的数据集）；新模型的三个种子、判据和误差范围；新模型的 26 条闭环（同样的带法，例子动画画的六条任务的运行文件夹全带）；核对和汇总；三张图和六个动画；README。不带的：480 条任务每条运行的起始状态、粒子位置和跟踪结果（约 400 MB，在笔记本和租的机器上），声场公式层预先算好的声场（读样本时会重算），模型在各批样本上的预测结果（`.npz`，能重算）。

## 63. 第 12 轮收尾的六条决定；“血管环境”改成“块体里放一段真实形状的血管 + 重新设计的 helmet”，第一步只定场景、只算 helmet 的声场：选定的一段长 34.5 毫米（直段 → 最急的弯 → 分叉），要比的四个布置里只有“上下两圈各 8 片、对准三个工作点的正中、退到约 100 毫米外”三条过关线全过，而且是刚好过；现在的 helmet 在竖直方向上管不住团（2026-12-26、12-27；全部在笔记本上算，没有用租的机器）

**这一节做了什么。** 两件事。一是把用户 12-26 对第 12 轮（第 62 节）定下的六条决定记下来。二是“血管环境”这一阶段的第一步：12-26 先做了一份读题报告（只读文件，没有写程序），用户看过以后 12-27 调整了方向——血管环境不再按“薄片芯片”做，改成**在块体里放一段真实形状的血管，helmet（围着目标摆的 16 片圆片，圆片就是发声的 PZT 片）围着这一段重新设计，把以前的研究搬到三维**。这一步只做 A、B 两件：A 把场景定义出来；B 做 helmet 的声场设计研究。做完先报告，等用户确认。

**没有动的**：仿真器、默认模型 `models/20261222_unit_tolerance`、18 个候选、控制逻辑、各份默认配置。没有造数据，没有训练，没有做真机标定，没有用租的机器，血管工程 `new_human_vessel_flow` 里的文件一个没有改（只读）。

### 63.1 第 12 轮的六条决定（用户 12-26 定的）

1. 默认模型不换，仍是 `models/20261222_unit_tolerance`。新模型 `models/20261225_unit_off_centre` 留作记录，不使用。
2. “离开芯片中心后强拉长会把团往外推、模型说不出来”记为这套方法现在的**已知边界**，不再为它单开一轮。用户另从 480 条记录里算了一组数：293 步强的线形声阱，沿通道的漂移 ≈ 0.0136 × 沿通道的位置，横向的漂移 ≈ 0.0204 × 横向的位置（相关系数 +0.42），也就是从芯片中心往外推，两个方向都有；弱的线形声阱没有。这组数重算过，对得上：强的 293 步沿通道 0.0136（相关系数 +0.58）、横向 0.0204（+0.42）；弱的 380 步两个方向都是 0.0013，在离中心 300 微米处每步不到 0.4 微米。
3. “还差几步”的函数只记录，不接进闭环，这一条线先停。
4. “默认模型不动 + 另学一层残差校正”留到真机标定那一步再做，现在不实现。用户的离线试算：考试团上强拉长一步的位置误差 4.4 → 3.3 微米，那 13 步的平均漂移 +0.1 → +2.5 微米（这两个数这里没有重算）。
5. 两条规矩继续有效：130 微米一档的大团闭环一律打开显卡开关；成绩只按总数读，到位率附 95 % 的 Wilson 区间。
6. 租的机器上 `unit criteria` 的“浮点异常”记为待查问题，这一步不处理。

另外两条照旧：4 个考试用的起点（130055、130063、130071、130079）的任何记录不进训练；不为单条任务的失败改任何东西。

### 63.2 “血管环境”这一阶段是怎么定的

用户指定的血管在另一个工程 `new_human_vessel_flow` 里：BraVa 数据集 BG001 号人脑动脉里右大脑中动脉的一段，1:1 的管腔模型（中心线 89 个点、2 个分叉、3 个出口，长度单位毫米）。12-26 的读题报告的结论是：按 1:1 用它，弯和分叉在以前量过的范围（几百微米）里几乎看不出来；和薄片芯片真正不同的是四样——路长得多、有流动、管腔又深又圆、声音要穿过模型块。报告留了 7 件事请用户定（同一天画的整体三维图和转圈动画在 `figures/20261226_vessel_model/`，程序是 `worldmodel/figures/vessel.py`）。用户 12-27 这样定：

| 读题报告里的事 | 定下的 |
|---|---|
| 1 段和比例 | 1:1，用下面选定的这一段 |
| 2 流动 | 第一阶段静水（默认值，可改） |
| 3 立体还是压平 | 立体，不压平 |
| 4 实物和声源 | 块体里的一段血管 + 重新设计的 helmet。块体的材料和外形还没定，这一步声场先按均匀的水算，记成已知缺口（默认值，可改） |
| 5 任务 | 这一步不定任务，只定场景和 helmet |
| 6 液体 | 水 |
| 7 团 | 事先聚好 |

读题报告里原来提的第一步（在旧 helmet 上沿中心线走 900 微米）取消。

### 63.3 A：场景定义

**取哪一段。** 来源是 `new_human_vessel_flow/inputs/geometry/` 的 `fitted_centerline.swc`（中心线）和 `source_surface.npz`（管腔的曲面）。中心线的点先乘 `print_transform.json` 的 `transform_4x4`、再减 `geometry.json` 的 `origin_source_mm`，就落进曲面的坐标（照 GitHub 上 `brava-bg001-vessel-models` 分支的说明）。下面的点号都是 `fitted_centerline.swc` 里的编号：

- **主路**：点 69–79，到第二个分叉。
- **两条子支**：点 80–83（下面叫子支 1）和点 86–88（子支 2）。
- 顺着血流依次是：**直段**（点 70–75）→ **最急的弯**（点 75）→ **分叉**（点 79）。

**方案里给的数，逐个重算的结果。**

| 量 | 方案里写的 | 重算 | |
|---|---|---|---|
| 主路长（点 69–79） | 17.0 毫米 | 16.96 | 对得上 |
| 子支 1（点 80–83）、子支 2（点 86–88） | 8.0、9.6 毫米 | 7.98、9.60 | 对得上 |
| 整段中心线 | 34.5 毫米 | 34.54 | 对得上 |
| 直段（点 70–75）长，偏离直线最多 | 8.5 毫米，不超过 0.5 毫米 | 8.48，0.46 | 对得上 |
| 最急的弯：三点弯曲半径，离分叉 | 1.8 毫米，6.8 毫米 | 1.79，6.77 | 对得上 |
| 分叉处两支的夹角 | 75° | 74.9° | 对得上（各取分叉后的第一小段；取到第二个点是 55.7°） |
| 在自己的主轴坐标里占 | 17.1 × 9.2 × 5.0 毫米 | 17.13 × 9.18 × 4.97 | 对得上 |
| 管腔直径 | 1.26 毫米 | 1.258 | 对得上（这一段各点半径的平均 × 2） |
| 点 70–79 偏离共同平面（均方根） | 0.16 毫米 | 0.160 | 对得上 |
| 分叉区域所在的平面和它的夹角 | 77° | 70.0°–81.6°，看取到哪 | 取法不同数不同：分叉点 + 两支各第一个点 81.6°，各前两个点 80.5°，整条子支 70.0°；用点 79、80、81、82、86、87 这六个点是 77.9° |
| 周围 5 毫米内没有这段以外的血管 | 没有 | 有 6 个这段以外的点，都是这一段自己往外接着走的 | 点 66、67、68（主路上游，最近的 68 离 1.70 毫米）、84、85（子支 1 往下游，2.02、4.03 毫米）、89（子支 2 往下游，3.09 毫米）；不算这三截，最近的是点 65，6.53 毫米 |
| 高度范围 | 5.5 毫米 | 5.47 | 对得上 |
| 最陡的坡度：主路、子支 1、子支 2 | 13°、27°、61° | 13.4°、27.3°、61.1° | 对得上 |
| 俯视时两支的夹角 | 13° | 13.4° | 对得上（各取到分叉后的第二个点；只取第一小段是 17.4°，取到子支末端是 25.0°） |

要说明的只有两处夹角（看取到子支的哪里）和“5 毫米内”那一条（多出来的点都是三个切口各自往外的延续，没有别的血管；点 85、89 是整个模型三个出口里的两个，所以两条子支的末端离出口只有约 4 毫米和约 3 毫米）。这三处都不进后面的计算：场景坐标只用点 70–79 的平面、点 70 → 75 的方向和点 75。

**坐标系（毫米）。** 把直段和弯所在的平面（点 70–79 的最佳平面，也就是到这 10 个点的距离平方和最小的平面）放平，z 垂直于它；x 取直段的方向（点 70 指向点 75，投到这个平面里）；y = z × x；原点取点 75。

**z 朝哪边为上：两种取法并排。** 两种相差绕 x 轴转半圈（y、z 一起变号），所以长度、高度范围、坡度的大小都一样，不一样的是正负号和“管腔顶在哪一侧”。坡度顺着血流量，正 = 往上。

| | 子支往上走（`branches_rise`） | 子支往下走（`branches_descend`） |
|---|---|---|
| 高度范围 | 5.47 毫米（−0.34 到 +5.13） | 5.47 毫米（−5.13 到 +0.34） |
| 主路的高度 | 全程在 −0.34 到 +0.19 毫米之间（17 毫米长的路只起伏半毫米） | 同左，正负相反 |
| 主路 10 小段的坡度 | −2.4、+1.0、+3.2、+3.3、+2.1、−3.9、−8.3、−3.4、+4.6、**+13.4°** | 正负全部相反 |
| 子支 1 的 4 小段 | −12.5、+6.3、+22.0、**+27.3°** | 正负全部相反 |
| 子支 2 的 3 小段 | **+61.1**、+41.5、−4.4° | 正负全部相反 |
| 最陡：主路、子支 1、子支 2 | 13.4°、27.3°、61.1°（往上） | 13.4°、27.3°、61.1°（往下） |
| 俯视时两支的夹角 | 13.4° | 13.4° |
| 三个工作点处血管的坡度 | +3.3°、−6.9°、+13.4° | −3.3°、+6.9°、−13.4° |
| 中心线到管腔顶（三个工作点） | 0.628、0.625、**1.090** 毫米 | 0.624、0.626、**1.010** 毫米 |
| 分叉处的“管腔顶”是什么 | 陡的那条子支（子支 2）的入口，不是一面顶 | 主路自己的管壁，是一面真的顶 |
| 浮在管顶的团自己会往哪去 | 过了弯后面的最低处（点 77）就全是上坡：进分叉，再顺着 61° 的子支 2 往上跑 | 停在弯和分叉之间的最高处（点 77 附近）；分叉和两条子支都在下坡方向，团不会自己漂进子支，要进去得靠声场顶着浮力往下拉 |

泡泡团比水轻，会往上浮。按斯托克斯阻力粗估（没有在仿真器里算），直径 130 微米的团自由上浮大约每秒 5–9 毫米；贴着管顶顺坡走时，61° 的坡上每秒几毫米，8° 的坡上每秒约 0.6 毫米——和芯片上搬运的速度（每秒 0.2–0.4 毫米）相当或者更大。所以坡度不是小事：z 怎么取，决定浮力是帮着把团送进子支，还是把团留在主路里。程序作者的建议是**子支往下走**：失手时团留在主路里，不会自己跑进子支；分叉处的管腔顶是一面真的顶，“团贴着管顶”的假设站得住。代价是进子支要一直顶着浮力往下拉，子支 2 的 61° 很可能拉不动。两种取法的文件都写了，由用户定。

**三个工作点。** W1 = 直段中点（点 72 和 73 的正中），W2 = 点 75（弯），W3 = 点 79（分叉）。每个工作点取两处：一处在中心线上；一处是团心所在处——假定团（直径 130 微米）贴着管腔顶：从中心线上的点出发，在垂直于血管的截面里朝上走，碰到管壁的地方是管腔顶，团心在它下面 65 微米。每个工作点另给三个方向：血管的切向、水平面内垂直于切向的方向、竖直方向。

| 工作点 | 中心线上（x、y、z，毫米；子支往上走） | 团心处（子支往上走） | 团心处（子支往下走） |
|---|---|---|---|
| W1 直段中点 | −4.129、0.275、0.001 | −4.160、0.282、0.563 | −4.097、−0.269、0.557 |
| W2 弯 | 0、0、0 | 0.053、0.041、0.556 | −0.053、0.041、0.557 |
| W3 分叉 | 0.432、6.536、0.188 | 0.461、6.301、1.185 | 0.405、−6.753、0.732 |

子支往下走时，中心线上的点是上表的 y、z 变号。三个工作点两两相距 4.14（W1–W2）、6.55（W2–W3）、7.75 毫米（W1–W3），在 W2 处几乎成直角。

**交付的文件**（`data/20261227_vessel_scene/`，由 `python -m worldmodel.vessel.scene` 写出；两种取法各一个文件夹 `branches_rise/`、`branches_descend/`）：

- `centreline.csv`：这一段的 18 个中心线点（编号、上一个点、属于主路还是哪条子支、场景坐标、半径、这一小段的坡度）。
- `wall.npz`：管壁，从曲面模型里截出来的 13,388 个三角形（角点和朝外的法向）。截法：三角形的重心离哪一小段中心线最近就算哪一段的，只留属于选定这一段的；三个截断处的边沿着三角形的边走，不是一刀切平的截面。
- `work_points.json`：三个工作点（中心线上、管腔顶、团心处、三个方向、坡度）。
- 上一层的 `SCENE.json`：五个来源文件的路径和 SHA256、取的哪一段、两种取法各自的坐标变换（曲面坐标 → 场景坐标的 4 × 4 矩阵）、上面那张核对表的数、每个输出文件的 SHA256。

场景的图：`figures/20261227_vessel_scene/fig_vessel_scene.png`（两行，每行一种取法：俯视图和三个工作点；斜着看的立体图和假定的团心；中心线的高度沿血管怎么变，横纵同一个比例）。

### 63.4 B：helmet 的声场设计研究

**要回答的问题。** 什么样的 16 片圆片的布置，能在三个工作点上、在沿血管、横向、竖直三个方向都管得住团？

**前提**（照方案）：16 路驱动；沿用现在的圆片（直径 10 毫米，厚 2 毫米），片的位置、朝向、离目标的距离都可以变；声场用现在的单片圆片公式（仿真器的 `microbubble.acoustics.WaterDiscs`），均匀的水，声速每秒 1500 米；音调取 2.0、2.5、2.75 MHz；每片的强弱按“这一片单独开时，在阵列对准点处的声压为 1”归一。

**三个指标**（每个布置、每个工作点的两处、每个音调都算）：

- **Q1 “管得住的程度”**：在这一点做一个声压零点（16 片合起来的声压为 0）时，沿某个方向最多能做出多陡的声压坡度。算法：16 片各自在这一点的声压记作 p（16 个复数），沿方向 d 的斜率记作 g（16 个复数）；驱动 a（16 个复数，长度取 1）要满足 Σ aₙ pₙ = 0，求 |Σ aₙ gₙ| 的最大值——把 g 里和 p 同向的那一份去掉，剩下的长度就是它；再除以波数（2π ÷ 波长），成为不带单位的数。d 取三个：血管在这一点的切向（沿血管）、水平面内垂直于切向的方向（横向）、竖直方向。
- **Q2 “够不够得着”**：每片圆片在这一点的声压幅值 ÷ 它在阵列对准点的幅值，取 16 片里最小的。
- **Q3 “放不放得下”**：片与片不相碰；片不挡住主路上游端和两条子支末端的延长线（以后要接管子）；竖直方向留一条看得见三个工作点的光路。

**基准**：现在的 helmet（`inputs/helmet_v7A.json`）在它自己的对准点上的 Q1。水平两个方向都是 **2.551**（三个音调相同，记作“现在够用的水平”；按平面波估是 2.563）；**竖直方向是 0**（算出来是 10⁻¹⁵ 量级）：它的 16 片围成一圈，都在对准点上方同一个仰角（25°）上，每一片在对准点的竖直斜率和它自己的声压成同一个比例，所以合声压为 0 时竖直方向的斜率也跟着是 0——按这个指标，现在的 helmet 在竖直方向上做不出能管住团的坡度。

**过关线**（跑之前定的，没有改）：Q1 在三个工作点、三个方向都不低于基准水平方向值的一半；Q2 在三个工作点都不低于 0.5；Q3 全部满足。

**Q3 用的三个数方案里没有给，是程序作者取的**（写在 `configs/helmet_design.json` 的 `room` 里，可改）：延长线上以后要接的管子外径取 3.2 毫米（八分之一英寸的软管），延长线离每片圆片不小于它的一半（1.6 毫米）才算不挡；竖直的光路要留出半角 10° 的圆锥，三个工作点在同一侧（上面或者下面）都留得出才算有；片与片的空隙大于 0 就算不相碰。只算 16 片圆片本身（当成实心的矮圆柱），托架、水槽、块体都没有算。

**要比的四个布置。**

| | 布置 | 怎么摆 |
|---|---|---|
| L0 | 现在的 helmet 原样 | 对准点移到 W2，片不动 |
| L1 | 上下两圈，各 8 片 | 片离对准点 35 毫米（和现在的 helmet 一样），上圈高出水平面 35.264°、下圈低 35.264°，上圈的每一片和下圈的一片隔着对准点共线；对准 W2 |
| L2 | 16 片在水平面里围成一圈 | 片离对准点 35 毫米；对准 W2 |
| L3 | 程序作者提的：和 L1 同样的两圈，**对准三个工作点的正中，整个退远** | 对准点 = 能装下三个工作点的最小的球的球心（离三个工作点各 3.9 毫米）；距离从 35 毫米起每 5 毫米试一个，取头一个“三个工作点、三个音调的 Q2 都不低于 0.5”的：子支往上走时 100 毫米，子支往下走时 105 毫米 |

35.264° = arctan(1/√2)：按平面波估，两圈放在这个仰角上，三个方向的 Q1 一样大（仰角 θ 时竖直方向是 4 sin θ，水平方向是 2.83 cos θ）。L1、L2、L3 整圈绕竖直轴转到哪个角度是自由的，程序每 0.5° 试一个，取三条延长线离圆片最远的那个角度。

**L3 为什么要退远。** 直径 10 毫米的圆片在这三个音调下，声束在 33–46 毫米以内是一根和片差不多粗的“柱子”（近场长度 = 片的半径的平方 ÷ 波长：2.0、2.5、2.75 MHz 下是 33.3、41.7、45.8 毫米）。离片 35 毫米处，偏开轴线 2 毫米声压就只剩一半左右，而三个工作点彼此相距 4–8 毫米：对准一个，另外两个就落在柱子外面。退到近场以外，声束自己散开，才能同时照到三个点。

**结果一张表**（每格是这个工作点的两处、三个音调里最小的；Q1 已经除以基准，三个数依次是沿血管 / 横向 / 竖直；过关线都是 0.5；子支往下走的取法）。

| 布置 | W1 直段：Q1，Q2 | W2 弯：Q1，Q2 | W3 分叉：Q1，Q2 | Q3：片的空隙；三条延长线离片（上游端 / 子支 1 / 子支 2）；光路的半角 | 过没过 |
|---|---|---|---|---|---|
| L0 现在的 helmet | 0.47 / 0.38 / 0.02，0.29 | 0.90 / 0.91 / 0.00，0.91 | 0.32 / 0.20 / 0.01，0.10 | 2.54 毫米；11.40 / 21.30 / 13.52 毫米；下面全空，上面 50° | Q1 没过，Q2 没过，Q3 过 |
| L1 两圈各 8 片，35 毫米 | 0.37 / 0.34 / 0.35，0.29 | 0.84 / 0.84 / 0.84，0.92 | 0.22 / 0.16 / 0.20，0.10 | 12.37 毫米；15.76 / 9.24 / 14.02 毫米；上下都是 39° | Q1 没过，Q2 没过，Q3 过 |
| L2 一圈 16 片，35 毫米 | 0.72 / 0.44 / 0.00，0.29 | 0.99 / 1.00 / 0.00，0.90 | 0.55 / 0.25 / 0.00，0.10 | 3.85 毫米；**0.63** / 8.41 / **0.81** 毫米；上下都是 80° | Q1 没过，Q2 没过，Q3 没过 |
| **L3 两圈各 8 片，对准正中，105 毫米** | 0.58 / 0.66 / 0.62，0.54 | 0.55 / 0.67 / 0.61，0.53 | 0.58 / 0.58 / 0.59，0.50 | 56.12 毫米；57.54 / 32.91 / 63.59 毫米；上下都是 51° | **Q1 过，Q2 过，Q3 过** |

- **9 格 Q1（三个工作点 × 三个方向）过了几格**：L0 2 格，L1 3 格，L2 4 格，L3 9 格。Q2 三个工作点过了几个：L0、L1、L2 都只有 W2 一个，L3 三个。
- **最弱的方向，和最强的差几倍**：L0 是竖直（在 W1、W3 比最强的弱 27、33 倍，在 W2 是 0）；L2 也是竖直（处处是 0 或接近 0）；L1 是横向或沿血管（差 1.0–1.4 倍）；L3 是沿血管（差 1.0–1.2 倍）。
- **L0、L1、L2 卡在哪**：三个都卡在同一处——对准 W2 以后，W1、W3 落在声束的柱子外面（Q2 只有 0.29 和 0.10），那里的 Q1 跟着掉到一半以下。L0、L2 另外卡在竖直方向（片都在同一个仰角或同一个平面里，竖直方向没有可用的坡度）。L2 还放不下：两条延长线离片只有 0.63、0.81 毫米，3.2 毫米的管子过不去。
- **另一种 z 的取法（子支往上走）**：各格的数相差不超过 0.04，过没过的结论相同，只有两处不一样——L0 的 Q3 没过（子支 1 的延长线离一片圆片只有 0.26 毫米）；L3 的距离是 100 毫米（Q1 0.53–0.66，Q2 0.50–0.51）。

**L3 的余量有多大。** L3 的距离是照 Q2 的过关线挑的（头一个过线的），所以“刚好过线”是挑法决定的，不是巧合；再退远，余量变大（子支往下走；每个数是三个工作点、两处、三个音调里最小的，90 毫米以外最差的音调都是 2.75 MHz）：

| 片离对准点 | 35 | 70 | 90 | 100 | **105** | 120 | 140 | 160 毫米 |
|---|---|---|---|---|---|---|---|---|
| 最小的 Q2 | 0.30 | 0.27 | 0.39 | 0.47 | **0.50** | 0.60 | 0.69 | 0.75 |
| 最小的 Q1（三个方向里最小的，÷ 基准） | 0.35 | 0.32 | 0.46 | 0.52 | **0.55** | 0.62 | 0.69 | 0.73 |

35–70 毫米之间不是越远越好（还在近场里，声压沿轴线和横向都有起伏）。

**没有布置全过时要回答的“放宽哪个前提能过”，这里也算了一份备查：换工作点时把整个阵列挪过去**（整体平移，不转；它不是第五个布置）。这样每个工作点都在对准点附近：L1 三个方向的 Q1 是 0.84 / 0.84 / 0.84（W1、W2）和 0.74 / 0.75 / 0.76（W3），Q2 是 0.92、0.92、0.78，三条线都过，余量比 L3 大；L3 挪着用是 0.90、0.90、0.88，Q2 0.97–0.99；L0、L2 挪了以后水平方向到 0.74–1.00，竖直方向仍是 0。W3 的数低一些，是因为分叉处的管腔宽，团心离中心线约 1 毫米。

**推荐：L3**（上下两圈各 8 片，仰角 ±35.3°，对准三个工作点的正中，片离对准点 100–105 毫米；想要余量就取 120–140 毫米）。理由：它是四个里唯一三条线都过的；三个方向一样强（最强和最弱只差 1.0–1.2 倍），而且阵列不用动就能照到三个工作点。

**没有算进去的因素。**

- **同样的声压要更大的驱动。** Q1、Q2 都是按“每片在对准点的声压为 1”归一的，看不出片要使多大的劲。每单位声源幅值在对准点出的声压，105 毫米处是 35 毫米处的 0.48、0.61、0.71 倍（2.0、2.5、2.75 MHz），也就是同样的声压要 2.1、1.6、1.4 倍的驱动。
- **阵列大了很多。** 16 片分布在直径约 21 厘米的球面上，水槽和托架都要跟着大。
- **一个音调同一时刻最多管住两个方向。** Q1 的三个数各用各的驱动，不是同一组驱动同时做到的。一个音调的声压零点附近，声压是一个复数，等于零是两个条件，三维空间里零点连成一条线，沿这条线没有回复力。三个方向同时管住，要么用两个音调（16 片分成两组各 8 片），要么第三个方向靠管壁或浮力。这是程序作者的理解，没有在仿真器里验证。
- **只算了 16 片圆片本身**：托架、水槽壁的反射、块体都没有算；Q3 的三个数是程序作者取的。

**已知缺口。**

- **块体的折射、反射和衰减没有算。** 这一步的声场按均匀的水算。块体的材料和外形定了以后，声束会偏、会弱，L3 这种“刚好过线”的结论要重算。
- **“团贴着管顶”的假设没有验证。** 团心取在管腔顶下面 65 微米，只是按浮力假定的；有没有声场的时候团实际待在哪，这一步没有算。
- **流动没有算**（第一阶段静水）。

**核对过的。**

- Q1、Q2 用另一种独立的算法（把圆片的面切成小块直接求和的瑞利积分，仿真器的 `rayleigh_reference`）重算了 L1 在 W1、W3 的团心处、竖直方向、2.0 和 2.75 MHz 四个数：0.9102、1.1130、0.5594、0.6627，和程序算的四位数相同；算出来的最优驱动合声压是 10⁻¹⁷ 量级、长度是 1；随机抽的 20,000 组满足“合声压为 0”的驱动里最好的也比它低（0.68、0.81、0.40、0.49）。
- 基准 2.551 和平面波的估计 2.563 相符；片的空隙和手算的几何相符（一圈 16 片：2 ×（35 sin 11.25° − 5 cos 11.25°）= 3.85 毫米）。
- 跑完以后血管工程的文件和 Git 状态没有变。

**程序和配置。**

- `worldmodel/vessel/scene.py`、`configs/vessel_scene.json`：场景定义（取哪一段、坐标怎么定、工作点在哪都写在配置里；方案里给的数也写在配置的 `stated` 里，重算的结果和它并排写进 `SCENE.json` 的 `check`）。
- `worldmodel/vessel/helmet_design.py`、`configs/helmet_design.json`：四个布置、三个指标、基准、过关线、“阵列挪过去”的那一份、L3 的距离扫描；结果写在 `data/20261227_helmet_design/HELMET_DESIGN.json`（两种 z 的取法都算了，约 35 秒）。
- `worldmodel/figures/helmet_design.py`：这一节的图（画法沿用 `worldmodel/figures/vessel.py`）。命令在第 4 节。

**图**（都在笔记本上画；子支往下走的取法）。

- `figures/20261227_helmet_design/fig_layout_present_helmet.png`、`fig_layout_two_rings_of_8_35_mm_away.png`、`fig_layout_one_ring_of_16_35_mm_away.png`、`fig_layout_two_rings_of_8_moved_out.png`：每个布置一张按真实尺寸画的图——a 斜着看（16 片圆片、每片的轴线、血管、三条延长线），b 俯视，c 侧视，d 血管这一段的近景（三个工作点、对准点、经过这里的各片轴线）。
- `figures/20261227_helmet_design/fig_layout_scores.png`：a 四个布置在三个工作点、三个方向上的 Q1（÷ 基准），b Q2；点 = 两处、三个音调里最小的，竖线 = 最小到最大，虚线 = 过关线。
- `figures/20261227_helmet_design/fig_reach_vs_distance.png`：两圈各 8 片、对准正中的布置，片离对准点多远时最小的 Q2（a）和最小的 Q1（b）各是多少，三个音调各一条线。

**同步。** 12-27 用户要求同步到 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）。这一次带的：这一节的三个程序和两份配置、场景文件（`data/20261227_vessel_scene/`）、`data/20261227_helmet_design/HELMET_DESIGN.json`、七张图（`.png`；`.pdf` 是同一张图，照旧不带）、README 和仓库首页。`worldmodel/figures/vessel.py` 和 12-26 画的血管模型三维图、转圈动画（`figures/20261226_vessel_model/`）以前先没有带；这一节的程序要用前者，这一次一起带上。同步工具里为另一个分支 `brava-bg001-vessel-models`（12-27 应用户要求放的五个 BraVa 模型，只有模型本身）加的写法和那个分支首页的源文件，也在这一次进 `main`。血管工程自己的文件和它的 Git 记录没有动。

## 64. “血管环境”第二步“把团放进这段血管里”的前一半——力的账（A）和闭环怎么做的说明（B 没有开始）：新装置的模型核对通过；“团心处竖直方向的声压斜率为 0”照现有的算法做不到（相对的一对圆片在新阵列上一上一下、连线是斜的），提了“只开上圈”“下圈照抄上圈”两种做法等用户定，账先按后一种试算；需要的力 0.2–1.1 纳牛（坡最陡 9.8°），不开声场时团顺坡滑到每秒 0.9 毫米；能给的力照仿真器力函数的原样是几百纳牛（余量 92 以上，全程过线），只算声场直接给的那一部分是 1.3–3.1 纳牛（保持最小 2.08，过线；搬运在弯那一段 46 个点里 3 个没过，最小 1.26）——两种读法差两个数量级，差在“泡与泡之间的力”上，按哪一种读等用户定（2026-12-27、28；全部在笔记本上算，没有用租的机器）

**这一节做了什么。** “血管环境”这一阶段的第二步，照用户 12-27 的方案：把团放进第 63 节定下的那一段血管里。制备（块体、模具、光路）以后再做，这一步只做仿真，而且分两半：**A 力的账**（不跑动力学，在笔记本上算，算完先报告）和 **B 闭环跑一遍**（等用户看过 A 和一份“怎么做、要多久”的说明以后再开始）。这一节是 A 的结果和 B 的说明；B 没有开始。

**没有动的**：仿真器、默认模型 `models/20261222_unit_tolerance`、18 个候选、控制逻辑、各份默认配置。没有造数据，没有训练，没有用租的机器。4 个考试起点（130055、130063、130071、130079）只拿来算力，它们的任何记录不进训练。

### 64.1 定下的（用户 12-27 定的；都写在 `configs/vessel_rig.json` 里，每一项旁边有一句说明）

1. **helmet 用第 63.4 节的 L1**：上下两圈各 8 片，发声面离对准点 35 毫米，仰角 ±35.264°；不用 L3。16 片的位置和朝向以新装置模型的几何文件（`GEOMETRY.json` 的 `helmet.discs`，相对对准点的那一列）为准。它和 L1 只差整圈的转角：上圈第一片在方位角 6°（L1 里是 21°），为的是让开三根水管。Q3 不用再算。
2. **helmet 整体平移跟着团走**，三个方向都可以平移，不转；血管和块不动。
3. **z 的取法：子支往下走**（`branches_descend`）。
4. **对准点能到的范围**：水平方向相对块中心 x、y 各 ±4.5 毫米。块中心 = W1、W3（中心线上）的正中，场景坐标 (−1.8482, −3.4057, −0.0944)。竖直方向：装置模型里还没有画竖直移动，仿真里高度照下面“跟随的规矩”走，以仿真为准，模型以后再改。
5. **块体只记成常数，不进声场计算**：PDMS 双锥块（面到中心 18 毫米，面的倾角 35.264°，腰的直径 40 毫米，上下平面直径 20 毫米，高 34.07 毫米，管腔直径 1.26 毫米）。声场仍按均匀的水算；块的折射和衰减留到真机标定。
6. **静水。** 默认模型、18 个候选、控制逻辑、各份默认配置都不动，不训练。第 63.1 节第 5 条照旧：大团闭环打开显卡开关；成绩只按总数读，到位率附 95 % 的 Wilson 区间。
7. **观察用两台相机**（实物参考现有的 Ti-U 侧视 setup）：俯视相机给团心的水平位置和原来的六个状态量，做法不变；侧视相机只给团心的高度（仿真里按和俯视同样的做法取团心，取它的 z，不加噪声）。高度只用于 helmet 跟随，不进默认模型的输入。

**跟随的规矩**（这一步的默认）：

1. 每个控制步开始时，helmet 平移到对准团心，三个方向都跟：水平位置用俯视相机看到的团心，高度用侧视相机量到的团心高度。这是通用的写法，以后进子支也用它。
2. 控制器照旧在 helmet 自己的坐标里挑动作；候选的模板不变，喇叭（圆片）的设置照新阵列现算。
3. 竖直方向的声场这一步不主动用：做声阱时让团心处竖直方向的声压斜率为 0（旧 helmet 天然如此，默认模型是在这种声场上学的）；团在竖直方向靠浮力和管顶。方案里写明：这一条如果在现有的求解里做不到，要报告原因，不自己换别的做法——**确实做不到，见 64.3**。

**这一步不做的**：不训练、不换默认模型、不改候选；不算块体；不加流动；不比别的布置；不做变形任务；不为单条任务的失败改任何东西。

### 64.2 新装置的模型拿到本机，核对一个数

**文件。** 新装置的三维模型在 GitHub 仓库 `OZAKI39/trial_shape_change` 的分支 `vessel-rig-two-rings-model` 里（和 `main` 没有共同的提交）。照方案把其中 `new_microbubble_experiment/` 下的 25 个文件拷进了本机的实验工程，逐个核对过和分支里的相同（SHA-256）：`helmet_file/pzt_vessel_rig_two_rings.3dm` 和同名的 `.step`；`experiment/validation/20261227_vessel_rig_two_rings/`（`README.md`、`GEOMETRY.json`、`BUILD_3DM.py.txt`、`partdown/` 16 个文件、三张图）。以后同步 `main` 时带上它们：同步工具（`tools/sync_to_github.py`）里 helmet 设计那一份的清单加了这个文件夹（它的名字里没有 helmet）；`helmet_file/` 本来就整个带。

**圆片清单。** `tools/make_helmet_input.py` 改成两种设计文件都认，从 `GEOMETRY.json` 抽出 16 片相对对准点的位置和朝向，写成仿真器的格式：`inputs/helmet_vessel_rig_two_rings.json`（16 片的发声面都离对准点 35.000 毫米；上圈第 1–8 片在方位角 6°、51°、…、321°，第 k 片和第 k + 8 片隔着对准点正对；每一片上圈的片正下方都有一片下圈的片）。用改过的工具把芯片用的那一份（`inputs/helmet_v7A.json`）重新生成了一遍，和原来的文件逐字节相同。

**核对**（方案要求：读入以后先核对一个数，差超过 0.02 就停下报告）。helmet 对准 W2 时，W2 处两处、三个音调里最小的 Q1、Q2（算法同第 63.4 节）：

| | Q1 沿血管 / 横向 / 竖直（÷ 基准） | Q2 |
|---|---|---|
| 新装置的圆片清单 | 0.8406 / 0.8417 / 0.8431 | 0.9159 |
| 第 63.4 节的 L1 | 0.8406 / 0.8417 / 0.8431 | 0.9161 |

最大相差 0.0002，在 0.02 以内，**通过**（`data/20261227_force_account/CHECK.json`）。整圈转 15° 对这两个指标几乎没有影响。

**路线。** 沿中心线 W1 → W2 → W3，共 11.000 毫米，每 0.25 毫米取一个点，共 46 个点（W1 在 0，W2 在 4.225 毫米，W3 在 11.000 毫米）。每个点上团心取这一处管腔顶下 65 微米（和 `work_points.json` 的团心处同一取法；三个工作点上和那里存的位置相差不到 0.1 微米），helmet 对准这个团心。管顶的坡度（往 W3 走是上坡为正）从 −6.9°（8.97 毫米处）到 +9.8°（5.22 毫米处）；W1、W2、W3 处是 −3.1°、+9.2°、+0.5°。46 个对准点相对块中心的水平位置是 x −2.25 … +2.60 毫米、y −3.35 … +3.68 毫米，都在 ±4.5 毫米以内；高度相差 0.46 毫米（装置模型里还没有的竖直移动，至少要这么多）。写在 `data/20261227_force_account/ROUTE.json`。

### 64.3 新阵列上喇叭怎么设：照现有的算法，“团心处竖直方向的声压斜率为 0”做不到

**原因。** 候选的喇叭设置不是“带条件的求解”，是一套固定的配方（`planner/pairs.py` 的 `pair_commands`）：挑一对隔着对准点相对的圆片（第 k 片和第 k + 8 片），两片按固定的先后关系开，在阱心做出一条声压为 0 的线；“三对”再加上编号相邻的两对；“点形”再加上编号差 4 的那一对（芯片的 helmet 上它正好和头一对垂直），错开四分之一拍。配方里没有“竖直方向的斜率要是多少”这个条件可以加。

- 芯片用的 helmet 上，16 片围成一圈、都在对准点上方同一个仰角（25°）上。相对的两片一左一右、都从上往下照，合起来的声压在水平方向上一起一伏、在竖直方向上只是往下传：声压为 0 的地方，竖直方向的斜率跟着是 0。这就是方案里说的“旧 helmet 天然如此”。
- 新阵列上，第 k 片和第 k + 8 片隔着对准点正对：一片在上圈，一片在下圈。两片合起来的起伏是沿着它们的连线的，而连线是斜的（和水平面成 35.264°）。所以声压为 0 的地方，斜率也沿着这条斜线：**竖直 ÷ 水平 = tan 35.264° = 0.707**（只开一对），三对时是 **0.879**——不是 0。
- 配方里按编号找“相邻”“垂直”的规矩在新阵列上也不成立：8 对的连线投到水平面上只有 4 个方向（相隔 45°），编号差 4 的那一对是同一条水平线反过来，不是垂直的那一对，点形声阱做不出来；候选里“零线相对团的长轴转 0°、45°、90°、135°”也会变成别的角度。

照方案的要求，这里只报告原因，没有自己换做法定下来。不改配方、又能让这一条成立的做法，程序作者想到两种，**哪一种（或者别的）等用户定**；A 的数先按做法二试算（配置里 `account.traps = "upper_ring_mirrored"`），用户定了别的做法就重算（约 25 分钟）。

- **做法一：只开上圈。** 把上圈的 8 片当成一个 8 片的 helmet 交给原来的配方，下圈 8 片不开。上圈的片都在对准点上方同一个仰角上，和芯片的 helmet 是同一种摆法（相对的 4 对，连线在方位角 6°、51°、96°、141°），做出来的也是同一种声场：水平方向一起一伏，竖直方向只是往下传。声压为 0 的线上，竖直方向的斜率是 0。
- **做法二：下圈照抄上圈。** 上圈照做法一，下圈每一片的强弱和先后照抄它正上方的那一片。上下两半的驱动是镜像的，过团心的那个水平面上声场上下对称，**竖直方向的声压斜率在这个面上处处正好是 0**（团心处是，水平偏开的声阱也是）。两片叠在一起，声压是做法一的两倍；竖直方向变成上下对着照的驻波：团心所在的高度是声压最大的一层，上下各约 260 微米处有一层声压为 0 的面。

两种做法里配方、候选的模板、闭环的程序都不用改。

几种声阱在团心处的声压斜率（2.5 MHz，按上限调小以后；单位：波数 × 单片在对准点的声压；每格依次是水平的斜率、竖直的斜率、开几片、最大声压；`data/20261227_force_account/SLOPES.json`）：

| 声阱 | 芯片的 helmet（参照） | 新阵列，照原来的配方一对一对设 | 新阵列，做法一：只开上圈 | 新阵列，做法二：下圈照抄上圈 |
|---|---|---|---|---|
| 线形，一对 | 1.80，0；2 片，12.0 kPa | 1.62，1.15（竖直 ÷ 水平 0.707）；2 片，12.0 kPa | 1.62，0；2 片，12.0 kPa | 3.25，0；4 片，23.9 kPa |
| 线形，三对 | 4.30，0；6 片，30 kPa | 3.35，2.95（0.879）；6 片，30 kPa | 3.44，0；6 片，30 kPa | 3.44，0；12 片，30 kPa |
| 点形，一对 | 1.80，0；4 片，16.8 kPa | 2.30，1.62（0.707）；4 片，16.9 kPa | 1.62，0；4 片，16.8 kPa | 2.91，0；8 片，30 kPa |
| 点形，三对 | 3.48，0；12 片，30 kPa | 3.44，3.02（0.879）；12 片，30 kPa | 3.45，0；8 片，30 kPa | 3.45，0；16 片，30 kPa |

**两种做法的差别，和它们相对芯片的 helmet 的变化**（都不是改候选，是同一套模板落在新阵列上的样子）：

- **相同的**：线形声阱的方向从 8 个变成 4 个（相隔 45°）；“三对”的相邻两对在 ±45°（芯片的 helmet 上是 ±22.5°）；“点形三对”（候选 9–13）只有 4 对可用，两条垂直的线各要三对，相邻的对互相重叠，后写的盖掉先写的，做出来的是“一条线只用一对、另一条线用三对”的不对称的点形声阱。被 30 kPa 的上限按住的声阱（三对的线形、三对的点形），两种做法在团心所在的水平面上做出的声场相同（水平的斜率都是 3.44、3.45，比芯片的 helmet 上的 4.30 小两成）。
- **不同之一：没被上限按住的声阱。** 只开一对的线形声阱，做法一是 12.0 kPa、斜率 1.62，做法二是 23.9 kPa、斜率 3.25（强弱都是 1）；声力按声压的平方算，做法二大约是做法一的 4 倍。
- **不同之二：竖直方向。** 做法一和芯片上一样，声音只从上往下照，团不在零线上时会被声音往下推，在血管里这是和浮力对着的（程序作者的理解，没有算）。做法二上下对着照，这股推力在团心的高度上互相抵消；但这个高度是个“立着的”平衡：高度量偏了，声场会把团往偏的那一边再推一点，要靠浮力和管顶顶住（A 里量了竖直方向的声力有多大，见 64.4）。
- **程序作者的推荐：做法二**。理由：16 片都用上；只开一对的声阱不变弱；竖直方向的推力互相抵消，“团在竖直方向靠浮力和管顶”这一条最干净。

图：`figures/20261227_force_account/fig_trap_setting.png`（a–d 只开一对的线形声阱在过这一对连线的竖直面里的声压幅值：芯片的 helmet、新阵列一对一对设、只开上圈、下圈照抄上圈，圆圈是 130 微米的团；e 四种声阱的竖直 ÷ 水平声压斜率；f 水平的声压斜率）。

### 64.4 A：力的账

**怎么算的。** 不推进时间，只在冻结的团上直接求力（`worldmodel/vessel/force_account.py`，数都在 `configs/vessel_rig.json`）。

- **团**：130 微米一档的 4 个考试起点（130055、130063、130071、130079）在起点那一刻的粒子，原样冻结（每个 18,500 个泡、289 个粒子，等效直径 129–138 微米，上下厚 102–108 微米），团心放在 helmet 的对准点上。A 不跑动力学，团在哪只能假定：团心取这一处管腔顶下 65 微米。
- **为什么只在 helmet 自己的坐标里算就够**：helmet 整体平移、对准团心、不转，声场按均匀的水算，所以团周围的声场在路线上每一处都一样；换一处只是血管的方向（管顶的切向）和坡度不同。团的朝向取起点里原来的朝向（相对 helmet），它相对血管朝哪边是假定的。
- **需要的力** = 浮力沿管顶切向的分量 + 以每秒 0.2 毫米搬运时的阻力，都用仿真器自己的参数。浮力是仿真器力函数交出的那一项（4 个团各 4.63–5.30 纳牛）。阻力用仿真器算“没有接触时粒子走多快”的那个函数（设置同起点自己的配置），通道壁的修正照各个起点自己的强弱、通道的高换成管腔直径 1.26 毫米：整团受 1 纳牛的力走每秒 0.90–1.02 毫米，所以每秒 0.2 毫米的阻力是 0.19–0.23 纳牛（不加通道壁修正是 0.17–0.19 纳牛）。
- **能给的力**：18 个候选里用于保持的（候选 0–9，阱心在团心上；候选 10–13 是候选 9 的同一种声阱只是阱心偏开，不另算）和用于搬运的（候选 23–26 的头一步，四个方向），按它们现在的强度，喇叭的设置由闭环自己的程序出（照 64.3 的做法二落到新阵列上；设置相同的候选并成一个声阱，每个团 10 个不同的声阱）。把团沿管顶的切向从阱心挪开 −125 … +125 微米（每 12.5 微米一格），用仿真器的力函数求整团受的声力，取它沿切向、指回阱心的分量；往前、往后两边各取最大值，再取两边里小的那个，就是这个声阱“能给的力”；每一族取最大的那个声阱。一共 46 个点 × 21 个距离 × 10 个声阱 × 4 个团 = 38,640 次求力（笔记本上 4 个团同时算，20–27 分钟）。
- **余量** = 能给的 ÷ 需要的；过关线（跑之前定的）：全程不低于 2。

**先说一件算的过程中发现的事：“能给的力”有两种读法，差两个数量级。** 仿真器的力函数交出的声力有两部分：**声场直接给每个泡的力**，和**泡与泡之间的力**（每个泡振动时也在发声，推拉别的泡；仿真器里这一部分带着声音在泡之间传播的时延，整团加起来不为 0）。

- 团在阱心附近时，声压小，两部分里声场直接给的占大头：挪开 12.5 微米时是 0.49 纳牛对 0.03 纳牛，25 微米时是 0.96 对 0.44 纳牛（130079、W1、三对的线形声阱）。
- 团离阱心远了，落到声压大的地方，泡与泡之间的力猛涨：50 微米时是 1.8 对 14 纳牛，100 微米时是 2.7 对 485 纳牛。原因在仿真器的算法里：声压一大，泡的振动不再是简单的一起一伏，带出高次的成分，这部分力是按“第几次成分”的平方加权的。它不按声压的平方走：把喇叭的强弱减半，声场直接给的力正好是原来的 0.250 倍，泡与泡之间的力从 470 纳牛掉到不到 0.1 纳牛。
- 它就是第 49–53 节里把大团甩出去的那股力：除了指回阱心的分量，还带着很大的侧向和竖直分量（见下面“竖直方向”）。
- 声场直接给的那一部分是一条规矩的声阱曲线：离阱心越远越大，到 90–110 微米处到顶（最好的声阱 2.1–3.1 纳牛），再远就回落。

下面两种读法并排报：**整份声力**（仿真器力函数的原样，方案字面上的定义）和**只算声场直接给的那一部分**。

**一张表**（每格是 4 个团里最差的那个；“抵住浮力要让出的距离”见表后）。

| 位置 | 沿路线 | 管顶的坡度 | 需要的力：浮力的分量 + 阻力 = 合计 | 不开声场时顺坡滑的速度（往 W3 为正） | 保持用的声阱能给的力；余量 | 搬运用的声阱能给的力；余量 | 抵住浮力要让出的距离 |
|---|---|---|---|---|---|---|---|
| W1 直段 | 0.00 毫米 | −3.1° | 0.29 + 0.20 = 0.49 纳牛 | −0.30 … −0.23 毫米每秒 | 整份 673 纳牛，余量 1405；只算直接给的 2.54 纳牛，余量 **5.21** | 同左（同一个声阱） | 4.7 微米 |
| W2 弯（余量最小的那一处） | 4.22 毫米 | +9.2° | 0.84 + 0.21 = 1.05 纳牛 | +0.63 … +0.87 毫米每秒 | 整份 569 纳牛，余量 550；只算直接给的 2.45 纳牛，余量 **2.37** | 整份 89 纳牛，余量 92；只算直接给的 1.31 纳牛，余量 **1.26** | 15.6 微米 |
| 坡最陡的一处 | 5.22 毫米 | +9.8° | 0.91 + 0.21 = 1.12 纳牛 | +0.69 … +0.91 毫米每秒 | 整份 381 纳牛，余量 346；只算直接给的 2.10 纳牛，余量 **2.08** | 整份 381 纳牛，余量 346；只算直接给的 1.94 纳牛，余量 **1.93** | 17.3 微米 |
| W3 分叉 | 11.00 毫米 | +0.6° | 0.05 + 0.21 = 0.26 纳牛 | +0.04 … +0.05 毫米每秒 | 整份 497 纳牛，余量 1963；只算直接给的 2.25 纳牛，余量 **8.98** | 同左（同一个声阱） | 0.3 微米 |

**全程的结果**（46 个点 × 4 个团）。

- **需要的力**：0.21–1.12 纳牛。大头是浮力沿管顶的分量（0.01–0.91 纳牛，跟着坡度走），阻力只有 0.19–0.23 纳牛。
- **不开声场时团顺坡滑的速度**：每秒 −0.63 … +0.91 毫米（负 = 往 W1 滑）。在弯到分叉之间的上坡段（3–7.5 毫米处），团自己往 W3 那一头滑，最快是搬运速度（每秒 0.2 毫米）的 4 倍多；在 7.5–10.5 毫米处的下坡段它往回滑。
- **照整份声力读**：保持用的声阱余量最小 343，搬运用的最小 92，**全程过线**。
- **只算声场直接给的那一部分**：保持用的声阱余量 2.08–10.6，**全程过线**（最小 2.08，在坡最陡的 5.22 毫米处）；搬运用的声阱余量 1.26–10.6，**46 个点里 3 个没过**（4.22、5.22、5.47 毫米处：1.26、1.93、1.93）。W2 处坡陡（9.2°），血管又正在拐弯：搬运的候选只有沿 helmet 的 ±x、±y 四个方向，血管在这里和其中最近的一个也斜着 37°，声阱沿血管方向使得上的劲打了折扣；保持用的候选多两个 45° 的方向和点形声阱，所以好一些。另两处是坡最陡的地方（9.7°–9.8°），只差一点。
- **不过线的地方声压要加到多少**（方案第 4 条；声场直接给的力按声压的平方算）：W2 处要 √(2 ÷ 1.26) = 1.26 倍，另两处 1.02 倍。搬运用的声阱已经被 30 kPa 的上限按在强弱 0.44 上，加到 1.26 倍就是最大声压 37.7 kPa，**超过以前用过的最大值（30 kPa 的上限）**；每片的强弱是 0.55，没有超过以前用过的最大值（强弱 1）。

**抵住浮力，团要离阱心多远。** “能给的力”的最大值都出在离阱心 100 微米以外，而保持的时候团就在阱心附近，所以另外量了一个更贴近实际的数：保持用的声阱里，团最少离阱心多远，声力才抵得住浮力沿管顶的分量（照整份声力；只算声场直接给的那一部分时，要让出的距离大约是它的两倍，见第 65.4 节）。W1 处 4.7 微米，W2 处 15.6 微米，坡最陡处 17.3 微米，W3 处 0.3 微米。**程序作者的判断（没有算，B 才能回答）**：跟随的规矩是每个控制步开始时把声阱重新对准团心，所以在有坡的地方，团每一步都会顺着浮力让出这么一段，下一步声阱又跟过去——如果控制器一直只挑“阱心在团心上”的保持候选，团会一步一步往坡上挪（W1 处 20 步约 90 微米，W2 处每步就有 15 微米）。B 的头一条过关线（稳住结束时离开始处不超过 20 微米）过不过，要看控制器会不会自己挑搬运的候选把团拉回来。上坡段还有一件反过来的事：团自己滑得比要搬的速度快，声阱在那里要做的是拦，不是拉。

**竖直方向**（核对“团在竖直方向靠浮力和管顶”）。照做法二，团心处竖直方向的声压斜率是 0；整团实际受的竖直声力（÷ 浮力，负 = 往下）：

- 只算声场直接给的那一部分：整个 ±125 微米范围里在 −0.09 … +0.12 之间，可以不管。
- 整份声力、团在阱心 25 微米以内：线形声阱 −0.39 … +0.10，点形声阱 −0.76 … +0.75（最多抵掉四分之三的浮力）；团正在阱心上时线形声阱是 −0.06 … +0.05。
- 整份声力、团离阱心远了（泡与泡之间的力变大的地方）：最多到浮力的 45 倍、往下——在仿真器里，团离阱心远了以后就不再是“靠浮力贴着管顶”了。

**读法的建议（程序作者的判断，等用户定）：过关线按“只算声场直接给的那一部分”读。** 理由：这一部分是规矩的声阱（有顶、按声压的平方走），它在阱心附近和整份声力是同一个量级（整份声力大约是它的两倍，见第 65.4 节），而保持和搬运时团就在阱心附近；泡与泡之间的那一部分只在团已经离开阱心 50 微米以上时才变大，带着侧向和往下的大分量，是以前甩团的那股力，是要躲开的危险，不是能指望的抓力。按这种读法：**保持过线（最小 2.08，刚过），搬运在弯那一段有 3 处不够（最小 1.26）**。

**A 里假定的、没有验证的。**

- 团心在管腔顶下 65 微米是假定的。团自己上下厚 102–108 微米，团心到它自己的顶大约是这个数的一半，所以照 65 微米摆，团顶离管顶还有十几微米。这不影响上面的数（声场跟着团走，浮力不看位置），团实际贴不贴管顶留给 B。
- 团的朝向相对血管是假定的（取起点里相对 helmet 的朝向）。4 个团的朝向各不相同（长轴相对 helmet 的 x 轴 34°–166°），表里取的是最差的那个。
- 阻力里的通道壁修正是把“通道的高”换成管腔直径算的（程序作者的取法）；不加修正的数也列了，差一成多。
- 块体的折射和衰减没有算（照方案）。

**核对过的。**

- 读入几何以后的那个数：见 64.2，通过。
- 同一个位置、同一个声阱的力，换一个新开的程序重算（前面没有算过别的位置），和存下来的数相同到 10⁻¹³（4 处）：冻结求力的结果不依赖前面算过什么。
- 团走得多快：仿真器给的是每纳牛每秒 0.90–1.02 毫米；按一个半径 65 微米的实心球在水里估是每纳牛每秒 0.82 毫米，同一个量级。4.63–5.30 纳牛的浮力沿 9.8° 的坡的分量是 0.79–0.91 纳牛，乘上去就是表里每秒 0.69–0.91 毫米的滑动速度。
- 声场直接给的力：强弱减半 → 0.250 倍；曲线在 90–110 微米处到顶，和“零线到最近的声压最大处约 184 微米”的一半（92 微米）相符。

图：`figures/20261227_force_account/fig_force_account.png`（横轴都是沿路线走了多远；a 管顶的坡度；b 不开声场时顺坡滑的速度；c 需要的力；d 能给的力，实线 = 整份声力，虚线 = 只算声场直接给的；e 余量和过关线；f 抵住浮力团要离阱心多远；浅色带 = 4 个团的范围）。数在 `data/20261227_force_account/FORCE_ACCOUNT.json`（带 `_direct` 的 = 只算声场直接给的），每个团的原始力在 `FORCES_<编号>.npz`。

### 64.5 B：闭环跑一遍，要怎么做、要多久（说明；B 没有开始，等用户看过 A 再定）

**B 是什么**（方案定的）：模型和控制器原样，闭环跑一遍：W1 稳住 20 步 → 搬到 W2 → 稳住 20 步 → 搬到 W3 → 稳住 20 步。团从 W1 的团心处（管腔顶下 65 微米）放下开始，之后它在哪由仿真决定，helmet 按 64.1 的规矩跟着它。路标沿管顶那条线每 0.2 毫米一个（名义上 10 步走完，上限照旧 20 步）；4 个考试起点各一条。

**过关线**（方案定的，跑之前）：每次稳住结束时团心离开始处不超过 20 微米（俯视）；到 W2、W3 都进 20 微米的圈；全程没有出事（分裂 10 % 的容差照旧）。另外只报告、不设线：每一步模型预测和实际的差落在第 59 节范围（搬运 22.5 微米、其余 7.9 微米）里的比例；团心的高度沿路线怎么变、离管顶多远（核对 A 里“团贴着管顶”的取法）。

**说明**（不超过十行）：

1. **原来就有、不用改的**：浮力（仿真器的运行开关，考试起点的配置里本来就开着）；默认模型、18 个候选、控制器、闭环的记录和“出事”的判法；显卡开关。模型不直接读 16 片的旋钮，读的是“团所在位置的声场按公式算出来的几个数”（第 40 节），把公式里的圆片清单换成新阵列的就行，模型的参数一个不动。
2. **要新写的之一：管壁。** 仿真器现在的墙是“全场共用的几块平面”（薄片芯片竖通道的上下左右四块），每个粒子和每块平面都比一遍。改成通用的写法：每个粒子只和“离它最近的那几块管壁小三角面所在的平面”比，三角面从 `wall.npz` 读；薄片芯片就是只有四块大平面的特例，走同一段程序。要动仿真器的接触计算（C++ 一处和它的 Python 包装）、算阻力时“贴着墙”的那一处、和“粒子走到有壁那一段的尽头就离场”的那一处。
3. **要新写的之二：helmet 整体平移。** 算声场时把粒子的位置减去对准点，对准点每个控制步更新一次；芯片是“对准点不动”的特例。
4. **要新写的之三：闭环这一头。** 两台相机（俯视给水平位置和六个状态量，侧视只给高度）、画面跟着团走、路标沿管顶的线排（现在的路标只沿竖通道一个方向）、五段任务连着跑、每一步记下预测和实际的差与团心的高度。
5. **先回归，再进血管**：改完以后在薄片芯片上把一条已有的闭环任务重跑一遍，要和原来的记录每一步都相同（同一台电脑上比）。
6. **机时**（程序作者的估算，新的找墙那一步没有量过）：路线 11 毫米是 55 段，一个起点名义上 55 × 10 步 + 稳住 60 步 = 610 步，最多 55 × 20 + 60 = 1,160 步。第 61 节量到的是 36 条任务共 452 步、12 条同时跑、打开显卡开关用了 17 分 52 秒，折合每条每步不超过 28 秒；照这个数，4 条同时跑名义上约 5 小时，最坏约 9 小时。
7. **在哪跑**：写程序和回归在笔记本上。闭环按规矩（大团、显卡开关）在租的机器上跑，开始前要用户同意；租的机器连不上就在笔记本上跑（笔记本上的闭环没有量过）。
8. **开始前要用户定的**：新阵列上喇叭怎么设（64.3）；仿真器的程序要改（只在本机改，不提交、不推送）；A 里看到的两件事要不要先处理——弯那一段搬运的余量不够（64.4），和“每一步重新对准团心”在有坡的地方会不会让团一步一步挪走（64.4，程序作者的判断）。

### 64.6 程序、配置、文件；没有运行的；同步；等用户定的

**程序和配置。**

- `configs/vessel_rig.json`：这一步定下的全部（64.1）、核对用的数、路线、力的账的取法、B 的顺序和过关线；每一项旁边有一句说明。
- `tools/make_helmet_input.py`、`inputs/helmet_vessel_rig_two_rings.json`：新阵列的圆片清单（64.2）。
- `worldmodel/vessel/force_account.py`：`check`（核对）、`route`（路线）、`slopes`（几种设法的声压斜率）、`forces`（一个团的力）、`collect`（合账）。
- `worldmodel/figures/force_account.py`：`setting`、`route` 两张图。命令在第 4 节。

**数据**（`data/20261227_force_account/`）：`CHECK.json`、`ROUTE.json`、`SLOPES.json`、`FORCES_130055.npz` 等 4 个、`FORCE_ACCOUNT.json`、`logs/`。

**实验工程里新拷进来的**：`new_microbubble_experiment/helmet_file/pzt_vessel_rig_two_rings.3dm`、`.step`，`new_microbubble_experiment/experiment/validation/20261227_vessel_rig_two_rings/`（装置的说明、几何、零件清单、三张图）。实验工程里别的文件没有动。

**没有运行的。** B（闭环）；租的机器上的任何计算；做法一（只开上圈）的力的账（只算了它的声压斜率）。

**同步。** 照方案，这一节写好以后同步到 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）：这一节的程序、配置、圆片清单、`data/20261227_force_account/`、两张图（`.png`）、README 和仓库首页，连同实验工程里新装置的那 25 个文件。

**等用户定的。**

1. 新阵列上喇叭怎么设（64.3：做法一只开上圈，做法二下圈照抄上圈，或者别的）。
2. “能给的力”按哪一种读法算过关（64.4：整份声力，还是只算声场直接给的那一部分）；按后一种，弯那一段搬运的余量不够，要不要处理、怎么处理。
3. B 开不开始、在哪跑（64.5）；开始就要改仿真器的程序。

## 65. 对第 64 节三件待定事项的答复，和接下来的一步——圆片的开法从固定的配方换成“按需要求解”，力的账照新开法重算，再在薄片芯片上做两个一次只换一样的小试验（“只加坡”“只换阵列”）：求解和用户试算的三个数对上了（差不超过 0.024）；新阵列上一对的线形、点形和三对的点形做到了原来的陡度，三对的线形和搬运的坑差 9 %；力的账只算声场直接给的那一部分，余量全程不低于 2（最小 2.11，过线；弯处原来不够的 3 处没有加声压就过了），但“抵住浮力，团要离阱心多远”在弯那一段 46 个点里 6 个超过 20 微米（最大 24.4 微米，没过；照整份声力读是 13.5 微米）；“只加坡”没过——5° 时 12 条到位 8 条、10° 时到位 5 条（线是 11 条），都没有出事，稳住的 8 条一条也没稳住，团被浮力推着一步一步挪；“只换阵列”新开法过了——18 条到位 16 条、没有出事，对照的“下圈照抄上圈”到位 3 条、15 条出事；照清单，下一步是先改“坑停在哪”的规矩，没有动手改，等用户定（2026-12-28；求解、力的账、出表、画图在笔记本上，73 条闭环任务在租的机器上跑了 36 分钟）

**这一节做了什么。** 用户 12-28 对第 64 节末尾三件待定事项作了答复，并定了接下来的一步；这一节照那份清单做了四件事：① 把新阵列上圆片的开法从固定的配方换成“按需要求解”，并核对（65.2、65.3）；② 力的账照新开法重算一遍（65.4）；③ 小试验一“只加坡”：薄片芯片斜过来 0°、5°、10°，其余全部原样，36 条闭环任务（65.5）；④ 小试验二“只换阵列”：平放的薄片芯片上把圆片清单换成新阵列，两种开法各 18 条闭环任务（65.6）。两个小试验一次只换一样，为的是在进血管之前分清“坡”和“新声场”各自带来什么。血管里的闭环（B）和管壁的程序推迟，没有做。

**没有训练，没有换默认模型和默认配置，没有因为哪一条任务的结果改任何东西。** 过关线都是跑之前定的；成绩只按总数读。

### 65.1 定下的（用户 12-28 定的；都写在 `configs/vessel_rig.json` 里，每一项旁边有一句说明）

对第 64 节末尾三件待定事项的答复，和接下来的一步。**血管里的闭环（B）先不做。**

1. **新阵列上圆片怎么开：把固定的配方换成“按需要求解”**（`traps.setting = "solved"`，做法见 65.2）。第 64 节用的“下圈照抄上圈”留作对照，不删（`traps.control_setting = "copied_below"`）。
2. **“能给的力”只算声场直接给的那一部分。** 更贴近实际的指标是“抵住浮力，团要离阱心多远”，要求不超过 20 微米（`account.hold_offset_max_um`）。
3. **弯处搬运余量不够的 3 处：不加声压。** 靠第 1 条里“方向跟着通道走”来解决。
4. **B 推迟。** 先在薄片芯片上做两个小试验（65.5、65.6），一次只换一样。管壁的程序先不写。
5. **记一条已知的缺口**（`known_gaps`）：仿真器没有泡贴壁的声学吸力（镜像泡），也没有贴壁以后的粘附和摩擦。团沿壁滑动的速度是“不粘壁”时的估计，留到真机标定。

**这一步不做的**：不训练、不换默认模型和默认配置；不写管壁、不做 B；不加圆片（32 片不做）；不主动用竖直方向的声场；不为单条任务的失败改任何东西。

**没有动的**：默认模型 `models/20261222_unit_tolerance`、18 个候选的含义、模型控制器和手工规则的逻辑、`configs/generator.json`、`configs/closed_loop_expected.json`。4 个考试起点（130055、130063、130071、130079）这一节的记录不进训练。

### 65.2 “按需要求解”怎么做的

**先把候选翻译成“要一个什么样的坑”。** 声阱在这里叫坑：坑底是声压为 0 的那一点，团待在坑底。一个坑只用四样东西描述：

- 坑底放在哪；
- 坑是长条（线形声阱：一条声压为 0 的线，叫零线）还是圆（点形声阱）；
- 长条的零线朝哪；
- 坑有多陡（坑底处水平方向的声压斜率，单位同 `SLOPES.json`：波数 × 单片在对准点的声压）。

固定的要求：坑底处竖直方向的声压斜率为 0；声压上限照旧（30 kPa，取法照旧：“竖通道点网”上最大的声压）；每片的强弱不超过 1。

**18 个候选的含义不变，只换实现**（`worldmodel/datagen/designed.py` 的 `pit_of`、`worldmodel/planner/fork_states.py` 的 `exact`）：

- 线形的候选（0–3、5–8）：零线过坑底，角度严格取候选规定的角度（相对团的长轴 0°、45°、90°、135°），不再取最近的一对喇叭。
- 点形的候选（4、9–13）：两个垂直方向一样陡，错开四分之一拍。
- 搬运的候选（23–26）：两步的做法不变（头一步坑底放在团前面 10–40 微米，第二步坑底回到团上），头一步的零线严格垂直于搬运方向。
- 陡度：取这个候选在芯片的 helmet 上原来的陡度（`data/20261227_force_account/SLOPES.json` 里“芯片的 helmet”那一列：线形一对 1.804、线形三对 4.302、点形一对 1.804、点形三对 3.476）；这份圆片清单上做不到时取能做到的最大值，差多少记在表里。
- 方向一律相对“通道方向”定义：沿通道往前、往后，横跨往左、往右。通道方向在芯片上是竖通道（和现在相同），在血管里是管顶那条线的切向（俯视）。

**求解**（`worldmodel/planner/pits.py`，一个新文件，约 100 行）。未知数是每片的“强弱和先后”（每片一个复数）。在坑底处要求四条等式：声压为 0；竖直斜率为 0；长条的坑——沿零线的斜率为 0、垂直于零线的斜率为 1；圆的坑——两个水平方向的斜率一样大、错开四分之一拍。在这四条等式下，让“每片的强弱”和“各处的声压 ÷ 上限”里最大的那个尽量小；这个最小值的倒数就是这份圆片清单在这个坑上能做到的最大陡度。要的陡度不超过它就按比例缩到要的陡度，超过就取最大陡度。“让最大的那个尽量小”用的是标准算法（Lawson 的迭代加权最小二乘：每一轮解一个加权的最小二乘，再把这一轮里大的那几行的权加重），每一步都是确定的线性代数：对任何圆片清单都是同一段程序，没有为哪个阵列写的分支，同样的输入给同样的输出。解一个坑约 0.15 秒。

**求解里有两处是程序作者定的，和用户试算的做法不完全一样**（各自的理由和数见 65.3）：

1. **“声压不超过上限”管哪些点。** 用户试算时管的是坑底周围 400 微米以内；核对三个数时照这个做（都对上）。闭环实际用的时候，在这一圈之外另把照旧查上限的那张“竖通道点网”也放进求解。只管那一圈时，解出来的坑在竖通道别处会超过 30 kPa，照旧查一遍上限就被整体调小到六到九成（陡度从 3.9 掉到 2.2–3.3）；把点网放进求解以后，能做到的最大陡度不变（3.90–3.92），照旧查的那一遍不再调小。
2. **迭代固定 50 轮，不一直迭代到底。** 四条等式只管坑底那一点，团却有一百多微米宽。迭代的轮数多了，陡度几乎不再涨，坑周围几十微米的声场却越来越乱（带上漩涡）。400 轮的解头一次放进闭环就被控制器挑候选之前的漩涡检查拦下了（线是 0.05）。

### 65.3 核对，和 18 个候选各自翻译成了什么坑

**核对用户试算的三个数**（均匀的水、2.5 MHz、新阵列 16 片、坑底在对准点上、上限只管坑底周围 400 微米；`force_account.py` 的 `pits`，差超过 0.05 就停下）：

| | 用户试算的 | 这里算的 | 差 |
|---|---|---|---|
| 长条的坑，零线从 0° 到 172.5° 每 7.5° 一个方向：水平陡度 | 3.92–4.04 | 3.897–4.032 | −0.023、−0.008 |
| 同上：竖直陡度 | 0 | 不到 10⁻¹⁴ | |
| 圆的坑 | 3.51 | 3.514 | +0.004 |
| 这个仰角和 30 kPa 上限下的理论极限（5 × cos 35.264°） | 4.08 | 4.083 | +0.003 |

都在 0.05 以内，**通过**。长条的坑随零线的方向每 45° 重复一次（阵列是 8 重对称的）。

**轮数为什么取 50**（同一条命令，`PITS.json` 的 `rounds_scan`；新阵列，坑底比对准平面高 33.5 微米——薄片芯片里团浮在通道顶，团心就在这个高度——沿通道离开对准点 0、100、200、300 微米的 4 处，零线 0°、45°、90°、135°，点网也在求解里）：

| 迭代的轮数 | 核对的数：长条的坑 | 闭环实际用的长条的坑能做到的最大陡度 | 对准平面上离坑底 40 微米的一圈，漩涡数最大 |
|---|---|---|---|
| 0（不迭代） | 3.515–3.527 | 3.449–3.524 | 0.001 |
| 10 | 3.870–4.031 | 3.822–3.879 | 0.005 |
| 20 | 3.881–4.032 | 3.837–3.879 | 0.014 |
| **50（取这个）** | **3.897–4.032** | **3.896–3.922** | **0.016** |
| 100 | 3.897–4.033 | 3.896–3.922 | 0.034 |
| 200 | 3.897–4.035 | 3.898–3.922 | 0.189 |
| 400 | 3.897–4.036 | 3.898–3.923 | 0.189 |

漩涡数：0 = 干净的一条线形声阱，1 = 点形声阱；闭环的控制器在挑候选之前，对线形和搬运的候选在团心处查这个数，超过 0.05 就报错停下（第 50 节定的，大团在带漩涡的声阱里会被甩出去）。50 轮时陡度已经到头，漩涡数是线的三分之一；100 轮陡度一点没涨，漩涡数翻倍；200 轮以上超过线。圆的坑不受轮数影响（3.514）。

**18 个候选的表**（`data/20261228_force_account_solved/PITS.json`；团取起点 130055 的朝向——长轴在 6.0°——和它在芯片里的高度；每个候选在两种阵列上各解一遍，团心分别放在对准点上和沿通道离开对准点 100 微米处。“做到的”是照旧查过上限以后在坑底量的水平陡度；竖直陡度每一格都不到 2 × 10⁻¹³）：

| 候选 | 坑底相对团心 | 形状，零线的角度 | 要的陡度 | 新阵列：团在对准点上 / 离开 100 微米 | 芯片的 helmet：团在对准点上 / 离开 100 微米 |
|---|---|---|---|---|---|
| 0–3 线形，一对 | 团心上 | 长条；6°、51°、96°、141° | 1.804 | 1.804 / 1.804（最多能到 3.89–3.90） | 1.804 / 0.03–0.27 |
| 4 点形，一对 | 团心上 | 圆 | 1.804 | 1.804 / 1.804（最多 3.51） | 1.804 / 0.03 |
| 5–8 线形，三对 | 团心上 | 长条；6°、51°、96°、141° | 4.302 | 3.89–3.90 / 3.89–3.90（**差 9 %**） | 4.27–4.30 / 0.03–0.27 |
| 9 点形，三对 | 团心上 | 圆 | 3.476 | 3.476 / 3.476（最多 3.51） | 3.476 / 0.03 |
| 10–13 点形，三对，对准点偏开 | 横跨、沿通道各 ±40 微米 | 圆 | 3.476 | 3.476 / 3.476 | 0.011 / 0.02–0.04 |
| 23–26 搬运，头一步 | 搬运方向前面 40 微米 | 长条；零线垂直于搬运方向（0° 或 90°） | 4.302 | 3.92 / 3.92（差 9 %） | 0.011 / 0.02–0.08 |
| 23–26 搬运，第二步 | 团心上 | 长条；零线沿搬运方向（90° 或 0°） | 4.302 | 3.92 / 3.92（差 9 %） | 4.28–4.30 / 横跨的两个 0.03，沿通道的两个 4.28 |

**新阵列上**：一对的线形、点形和三对的点形都做到了要的陡度；三对的线形和搬运的坑要 4.302，能做到 3.89–3.92，差 9 %（理论极限是 4.083，差在仰角上：新阵列的片在 35.264°，芯片的 helmet 在 25°）。团离开对准点 100 微米，结果不变。16 片全开，最大的强弱 0.28–1.00，点网上最大的声压 13.6–30.0 kPa，照旧查上限时都不用再调小。坑底正下方对准平面上（模型的声场公式层看的就是这个平面）线形的坑漩涡数不到 0.009。和第 64 节“下圈照抄上圈”比（那里一对的线形是 3.25、三对的线形 3.44、点形 2.91 和 3.45，线形只有 4 个方向）：一对的声阱回到了原来的强度，三对的线形从 3.44 到 3.90，方向不再受限。

**芯片的 helmet 上，这套求解只在坑底正好在对准点上时好用——清单的前提和算出来的对不上，报在这里，没有自己改。** 坑底在对准点上时，芯片的 helmet 做到了要的陡度（4.27–4.30，3.476，1.804）。坑底离开对准点 40–100 微米，能做到的最大陡度掉到 0.01–0.27（只有坑的陡的方向正好和“离开对准点的方向”垂直时不掉，4.28）。原因：芯片的 helmet 是一圈、所有的片都在对准点上方同一个仰角上，每一束声音往下走得一样快，所以在对准点上“声压为 0”自动带出“竖直斜率为 0”（第 64.3 节说的“旧 helmet 天然如此”）；离开对准点以后各束的方向差了一点点，竖直斜率就和“沿离开方向的水平斜率”绑在一起，大约是它的千分之几——要它**严格等于 0**，只能把这个方向的水平斜率也压到 0。原来的配方在这些地方的竖直斜率本来就不是严格的 0，一直是这样用的：实测最大是水平的 0.1 %（团在对准点上、坑底偏开 40 微米的候选）、0.34 %（团离开对准点 100 微米）、0.83 %（300 微米）。新阵列上下两圈对称，没有这个问题。这一步的两个小试验都没有用到“芯片的 helmet + 求解”，结果不受影响；但清单要求求解“对任何圆片清单都能用（芯片的 helmet、新阵列、以后别的布置）”，照现在“严格为 0”的写法在一圈的 helmet 上做不到。**程序作者的建议（等用户定）：把“竖直斜率为 0”改成“竖直斜率不超过水平陡度的 1 %”**——原来的配方在离开对准点 300 微米以内本来就在这个数以内；程序作者早先的试算里，这样改以后芯片的 helmet 在离开对准点的各处都能做到 4.5 左右，这个数没有进正式的表，用户同意以后再改、再出表。

图：`figures/20261228_small_tests/fig_pits.png`（a 核对：长条的坑各个方向能做到的最大陡度、圆的坑、理论极限，灰色是用户试算的数；b、c 轮数取各个数时的陡度和漩涡数，灰条是取的 50 轮，点线是闭环的检查线；d、e 18 个候选要的陡度和两种阵列做到的，团在对准点上、离开 100 微米；f–h 新阵列上解出来的坑的声压幅值：长条的坑的水平面、同一个坑垂直于零线的竖直面、圆的坑的水平面）。

### 65.4 力的账按新开法重算

**怎么算的。** 做法和第 64.4 节相同（不推进时间，在冻结的团上直接求力；4 个考试起点，路线上 46 个点，团从阱心沿管顶的切向挪开 −125 … +125 微米共 21 个距离），只换两样：圆片按 65.2 求解（`traps.setting = "solved"`）；“通道方向”取管顶那条线的切向在俯视图里的方向，路线上每个点各算各的，搬运的声阱零线严格垂直于它。46 个点 × 21 个距离 × 14 个声阱 × 4 个团 = 54,096 次求力，笔记本上 4 个起点同时算，每个 34–42 分钟。需要的力不看声阱，和第 64.4 节相同（0.21–1.12 纳牛）。

**过关线**（用户 12-28 定）：只算声场直接给的那一部分，余量（能给的 ÷ 需要的）全程不低于 2；“抵住浮力，团要离阱心多远”全程不超过 20 微米。

**四个位置的数**（4 个团里最差的那个）：

| 位置 | 沿路线 | 管顶的坡度 | 需要的力 | 保持用的声阱：直接给的力；余量 | 搬运用的声阱：直接给的力；余量 | 抵住浮力要离阱心多远：只算直接给的（照整份声力） |
|---|---|---|---|---|---|---|
| W1 直段 | 0.00 毫米 | −3.1° | 0.49 纳牛 | 2.49 纳牛；**5.21** | 2.59 纳牛；**5.29** | 8.0 微米（4.2） |
| W2 弯 | 4.22 毫米 | +9.2° | 1.05 纳牛 | 2.28 纳牛；**2.21** | 2.56 纳牛；**2.47** | **24.4 微米**（12.3） |
| 坡最陡的一处（余量最小） | 5.22 毫米 | +9.8° | 1.12 纳牛 | 2.13 纳牛；**2.11** | 2.23 纳牛；**2.21** | **24.2 微米**（12.1） |
| W3 分叉 | 11.00 毫米 | +0.6° | 0.26 纳牛 | 2.48 纳牛；**9.91** | 2.40 纳牛；**9.60** | 1.3 微米（1.1） |

**全程的结果**（46 个点 × 4 个团）。

- **余量，只算声场直接给的：保持 2.11–11.68，搬运 2.21–11.31，46 个点全部不低于 2——过线。** 最小的两个数都在坡最陡的 5.22 毫米处（起点 130071）。第 64 节“下圈照抄上圈”的账是保持 2.08–10.59、搬运 1.26–10.59，搬运有 3 个点没过。
- **弯处那 3 处靠“方向跟着通道走”解决了，没有加声压。** W2 处搬运用的声阱直接给的力从 1.31 纳牛到 2.56 纳牛，余量从 1.26 到 2.47：原来搬运的候选只有沿 helmet 的 ±x、±y 四个方向，和血管斜着 37°；现在零线严格垂直于管顶的切向。每片的强弱最大 1.00，“竖通道点网”上最大的声压 30.0 kPa，都没有超过上限。
- 照整份声力（仿真器力函数的原样；只报告，不再是过关线）：保持的余量最小 546，搬运最小 638。
- **“抵住浮力，团要离阱心多远”，只算声场直接给的：全程最大 24.4 微米，46 个点里 6 个超过 20 微米——没过线。** 这 6 个点在 4.00、4.22、4.97、5.22、5.47、5.72 毫米处（20.9、24.4、21.1、24.2、24.0、22.4 微米），坡度都在 8.6°–9.8°；坡度不到 8° 的点最大 17.8 微米。4 个团各自的最大值是 21.7、24.4、24.2、19.1 微米。**照整份声力读，全程最大 13.5 微米，都在 20 微米以内。** 第 64 节那份账照同样的两种读法是 29.5 微米（7 个点超过 20）和 17.3 微米，新开法少了两成左右。
- **第 64.4 节有一句话不对，已经在那里改正**：那里写“这么近的地方两种读法相差不大”。量出来不是：在阱心附近，只算声场直接给的那一部分要让出的距离大约是整份声力的两倍（24.4 对 12.3 微米）。
- **为什么不加声压这个数下不来（程序作者的判断）。** 保持用的最强的声阱（三对的线形，候选 5–8）已经顶在上限上（强弱 1.00、30 kPa）。它直接给的力最大 2.1–2.3 纳牛，出在离阱心 100 微米上下；阱心附近力大致随距离成正比地涨，要抵住弯处 0.8–0.9 纳牛的浮力分量，就得让出二十几微米。
- **这条线按哪一种读法算过，等用户定。** 程序作者的建议：照用户定的“只算声场直接给的”读，记成没过（6 个点，最多超 4.4 微米），不为它加声压；让出的这二十几微米放到“坑停在哪”的规矩里处理（坑底不放在目标上，放在目标逆着浮力的一侧、提前一个“让出的距离”）。理由：余量是过线的（团让出 24 微米时离声阱使得上最大劲的 100 微米还远），差的只是“团停下的地方不在坑底”，这是放坑的位置能补的，不是声阱不够强。

**竖直方向**（核对“团在竖直方向靠浮力和管顶”；整团受的竖直声力 ÷ 浮力，负 = 往下）。坑底处竖直方向的声压斜率照求解是 0。只算声场直接给的：−0.11 … +0.15，可以不管。照整份声力、团在阱心 25 微米以内：线形声阱 −0.71 … +0.09，点形声阱 −1.59 … +1.23；团正在阱心上时 −0.11 … +0.07。照整份声力、团离阱心远了：最多到浮力的 58 倍、往下。和第 64.4 节是同一种样子，数大一些（声阱强了）。这一步没有主动用竖直方向的声场。

图：`figures/20261228_small_tests/fig_force_account.png`（和第 64.4 节同样的六格；e、f 里浅色的线是第 64 节那份账“只算声场直接给的”那几条，f 里的点线是 20 微米的过关线）。数在 `data/20261228_force_account_solved/FORCE_ACCOUNT.json`（`passes` 里是各条线过没过），每个团的原始力在 `FORCES_<编号>.npz`。

### 65.5 小试验一：只加坡

**做了什么。** 薄片芯片、芯片的 helmet、配方、默认模型、控制器全部原样，只把芯片“斜过来”：重力方向做成了可以设的量（运行配置的 `simulation.tilt_deg`），绕横跨通道的那条轴转 0°、5°、10°，浮力就多出一个沿通道往前的分量（浮力 × sin 坡度；4 个团的浮力是 4.63–5.30 纳牛，5° 时这个分量是 0.40–0.46 纳牛，10° 时 0.80–0.92 纳牛，和血管里坡最陡处的 0.79–0.91 纳牛差不多）。下面把这个分量叫“推力”。平放是 0° 的特例。照清单的做法改成了，没有换别的做法：仿真器里算浮力的那一处多了一个“往上是哪个方向”的量（`microbubble/forces.py`、`microbubble/integration.py` 两个文件；不给时是原来的竖直往上）。

**0° 的回归：通过。** 第 61 节那一遍里的一条任务（“往回搬”一组的 `move_130055_model`）加上 `tilt_deg = 0` 在同一台机器上重跑，5 次决策、10 步，每次挑的候选、每一步量到的状态、模型说的数、结束的方式都和原来的记录相同（`data/20261228_small_tests/slope_regression/SAME_STEPS.json`）。

**任务。** 4 个考试起点各三条，每条上限 20 步：稳住 20 步（目标就是开始时的位置，20 步跑满）；顺着推力的方向搬 200 微米；逆着推力的方向搬 200 微米。3 个坡度 × 3 种任务 × 4 个起点 = 36 条。只跑模型控制器。到位 = 任务结束时团心离目标不超过 20 微米（只看位置）。

**过关线**（跑之前定）：5° 和 10° 各 12 条里，到位不少于 11 条，没有出事。0° 是参照，不设线。

**结果。**

| 坡度 | 到位（12 条里） | 95 % Wilson 区间 | 稳住 | 顺着推力搬 | 逆着推力搬 | 出事 | 总步数 | 过线 |
|---|---|---|---|---|---|---|---|---|
| 0°（参照） | 11 | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 178 | — |
| 5° | **8** | 39.1–86.2 % | **0 / 4** | 4 / 4 | 4 / 4 | 0 | 202 | **没过** |
| 10° | **5** | 19.3–68.0 % | **0 / 4** | 2 / 4 | 3 / 4 | 0 | 212 | **没过** |

**没有出事，但两个坡度都没过线；差在“稳不住”。** 斜着的 8 条稳住的任务一条也没有到位，结束时团心都在目标顺着推力的那一侧：5° 时离目标 36.0、28.7、25.3、22.6 微米，10° 时 25.6、120.6、30.0、28.7 微米（0° 时是 14.6、8.9、24.0、17.7 微米，其中 24.0 的那一条也没到位——“稳住”是这一步才有的任务）。10° 时搬运也开始不到位：顺着推力的两条冲过了目标（结束时过头 96.7、37.9 微米），逆着推力的一条 20 步用完、沿通道还差 69.7 微米。

**只报告、不设线的。**

- **稳住时每一步团心沿通道挪了多少**（4 条任务的全部步，按这一步开的是什么分开；正 = 顺着推力）：

| 坡度 | 不开声场的步 | 开保持用的候选的步 | 开搬运的候选的步 | 任务里离目标最远到过 |
|---|---|---|---|---|
| 0° | 0.0 微米（18 步） | −0.4 微米（54 步） | −0.3 微米（8 步） | 14.6–24.3 微米 |
| 5° | +9.4 微米（10 步） | **+6.1 微米**（26 步） | −3.4 微米（44 步） | 25.0–41.2 微米 |
| 10° | +19.6 微米（5 步） | **+10.6 微米**（17 步） | −1.5 微米（58 步） | 29.4–120.6 微米 |

  不开声场时团每步顺着推力滑 9.4、19.6 微米，两个数的比是 2.09，推力的比（sin 10° ÷ sin 5°）是 1.99，对得上。开着保持用的候选（坑底每一步重新放在团心上）团照样往前挪，每步 6.1、10.6 微米——第 64.4 节估计过的“每一步重新对准团心，团会一步一步顺着浮力挪”，在这里量到了。
- **控制器每一步挑了哪个候选**（次数）：0°——不开 18、线形一对（0–3）34、点形一对（4）3、线形三对（5–8）21、搬运 23/24/25/26 各 9、22、1、19；5°——不开 10、线形一对 8、线形三对 22、搬运 10、15、4、**52**；10°——不开 5、线形一对 6、线形三对 17、搬运 9、12、5、**66**。斜过来以后控制器主要在用候选 26（逆着推力搬）把团拉回来，没有挑过点形的候选。
- **搬一次走多远**（沿通道，一个搬运的动作两步；实际 / 模型说的）：顺着推力（候选 24）0° 是 +36.3 / +38.1 微米，5° 是 +58.2 / +42.0，10° 是 +67.2 / +42.4；逆着推力（候选 26）0° 是 −42.8 / −37.0，5° 是 −21.6 / −32.5，10° 是 −14.3 / −35.0。推力让顺着的多走 20–30 微米、逆着的少走 20–30 微米；模型说的数几乎不随坡度变。
- **模型预测和实际的差落在第 59 节范围里的比例**（位置；搬运的范围 22.5 微米，其余 7.9 微米）：0°——搬运 44 / 51、其余 54 / 58；5°——搬运 64 / 81、其余 26 / 30；10°——搬运 50 / 92、其余 7 / 23。形状：0°——51 / 51、51 / 58；5°——79 / 81、28 / 30；10°——89 / 92、23 / 23。位置的预测随坡度变差，形状的没有。

**怎么读（程序作者的判断）。**

1. 声阱够强：没有出事；5° 时两个方向的搬运 8 条全到位。
2. 没过线是因为两件事叠在一起。一是放坑的规矩：保持用的候选把坑底放在团心上，团在坑底不受回拉的力，推力就推着它走，下一步坑又跟过去。二是模型不知道有推力（它的输入里没有坡度）：它说“保持的候选不会让团动”“逆着搬一次能走 35 微米”，所以控制器要等团真的偏出去了才用候选 26 往回拉，一拉又是整整一个搬运的动作。结果是团在目标顺着推力的一侧来回锯，离目标最远到过 25–41 微米（10° 有一条到过 121 微米），比到位的圈（20 微米）大。
3. 这和用户打算的改法“坑停在目标处，不跟着团跑”指的是同一个地方。照清单，**没有动手改**，等用户看过再定。

图：`figures/20261228_small_tests/fig_small_tests.png` 的 a–f（a–c 三种任务里团心沿通道相对目标的位置对走了几步，颜色 = 坡度，灰带 = 目标两侧 20 微米；d 每个坡度到位几条和过关线；e 稳住时每一步挪了多少；f 控制器挑的动作）。

### 65.6 小试验二：只换阵列

**做了什么。** 平放的薄片芯片，默认模型和控制器原样，只把圆片清单从芯片的 helmet 换成新阵列（上下两圈各 8 片），对准点在芯片中心不动。模型的参数一个没动：它读的是“团所在位置的声场按公式算出来的几个数”（第 40 节），这里把公式里的圆片清单换成了新阵列的。两种开法各跑一遍第 60 节确认考试的 18 条任务（5 组：往回搬 150 微米 4 条、搬 300 微米 4 条、横着挪 100 微米 4 条、长的团变圆 2 条、搬 150 微米再变形 4 条），只跑模型控制器：

- 对照：配方 + 下圈照抄上圈（`designed.setting = "copied_below"`）；
- 新开法：按需要求解（`"solved"`）。

参照是第 61 节打开显卡开关的那一遍（芯片的 helmet，18 条到位 17 条）。到位的定义同第 60 节（位置在 20 微米以内，形状在容差以内）。

**过关线**（跑之前定）：每种开法 18 条里到位不少于 16 条，没有出事。

**结果。**

| | 到位（18 条里） | 95 % Wilson 区间 | 出事 | 五组各到位几条（往回、搬远、横挪、变圆、搬了再变形） | 总步数 | 过线 |
|---|---|---|---|---|---|---|
| 参照：芯片的 helmet，配方 | 17 | 74.2–99.0 % | 0 | 4、4、4、2、3 | 212 | — |
| 对照：新阵列，配方 + 下圈照抄上圈 | **3** | 5.8–39.2 % | **15**（14 条分裂，1 条被甩） | 2、0、0、1、0 | 78 | **没过** |
| 新开法：新阵列，按需要求解 | **16** | 67.2–96.9 % | 0 | 3、4、4、2、3 | 259 | **过线** |

**新开法过线。** 18 条到位 16 条，没有出事；和参照的区间重叠，按规矩记为分不清。没到位的两条都是起点 130063 的搬运（“往回搬”20 步用完；“搬了再变形”30 步用完——参照没到位的也是这一条）。

**新开法多用了两成步数（259 对 212），因为搬一次走得少。** 沿通道搬一次（候选 24、26），新阵列上平均走 29.1 微米（85 次），芯片的 helmet 上是 38.8 微米（66 次）；新阵列上搬运的坑比要的陡度差 9 %（65.3）；少走的这四分之一是不是全由这 9 % 来的，没有查。模型对候选 24 说的是 34.4 微米（实际 28.1）：它看出了声场弱了一些，但没看全。

**对照没过线，15 条出事，原因在点形的候选上。** 15 条全都是在挑了点形三对的候选（9、10、11、13）以后出的事：12 条就出在这个动作上，3 条出在紧接着的下一个动作上。这些候选在参照和新开法里从来没被挑中——模型给它们的“会失败”的数在头一次决策时是 0.94–1.00，被 0.2 的界线挡在外面；在对照的开法里同样这几个候选得到的是 0.00–0.63，有的就过了界线。对照的开法里“点形三对”做出来的是第 64.3 节记过的那种“一条线只用一对、另一条线用三对”的不对称的声阱，模型没有见过这种声场，把它当成了安全的（程序作者的判断：这是模型认危险的本事出了训练时见过的声场就不可靠的一个例子，不是新阵列本身的问题——同一个阵列换成求解的开法就没有这件事）。

**只报告、不设线的。**

- 模型预测和实际的差落在第 59 节范围里的比例（位置）：新开法——搬运 102 / 103、其余 23 / 23；参照——搬运 69 / 81、其余 23 / 26；对照——搬运 24 / 24、其余 0 / 2。形状：新开法 98 / 103、22 / 23。新开法的位置预测比参照还准一些。
- 每个候选被挑中的次数：新开法——候选 2：2 次，5：21，23：26，24：65，25：7，26：20；参照——2：2，5：23，7：1，23：23，24：45，25：4，26：21；对照——8：1，9：1，10：4，11：8，13：2，23：2，24：12，25：2，26：15。新开法和参照挑的几乎是同一些候选。

**要知道的一处。** 每条任务头一次决策时，模型读的“上一步的旋钮”是起点里存的、在芯片的 helmet 上开的那一步；这里照新阵列的圆片清单把它算成了声场。只影响头一次决策，没有另作处理。

图：`figures/20261228_small_tests/fig_small_tests.png` 的 g–i（g 每种开法到位几条、Wilson 区间和过关线，柱上写出事的条数；h 落在第 59 节范围里的比例；i 控制器挑的动作）。

### 65.7 两个小试验合起来怎么读；程序、配置、文件；核对过的；没有运行的；同步；等用户定的

**照清单定好的读法。** “只加坡”没过，“只换阵列”新开法过了 → 清单里的第二种情况：**先改“坑停在哪”的规矩**。进血管时圆片用通过的那种开法（按需要求解）；“下圈照抄上圈”只留作对照。什么都没有因为这些结果动手改。

**在哪跑的。** 求解的核对、18 个候选的表、力的账、出表、画图在笔记本上。两个小试验加回归共 73 条闭环任务在租的机器上跑（清单里写明可以跑；显卡开关照旧；开始前报的估计是 40–60 分钟，实际 36 分钟；机器在开始前是空的，跑完又是空的）。73 条都有结果，没有程序报错停下的。

**程序。**

- `worldmodel/planner/pits.py`（新）：按需要求解。
- `worldmodel/datagen/designed.py`：`designed.setting`（不写 = 原来的配方；`"copied_below"` = 下圈照抄上圈；`"solved"` = 按需要求解）、`pit_of`（候选 → 坑）。`worldmodel/planner/pairs.py` 的 `columns`、`worldmodel/planner/fork_states.py` 的 `exact`（角度严格照候选、方向相对通道）。
- `worldmodel/planner/closed_loop.py`：配置里可以不写的三项——`run_changes`（这一批任务对起点的运行配置改哪几项：坡度、圆片清单、开法）、任务目标里的 `stay`（稳住：到了目标不结束，跑满步数）、模型的公式层用哪份圆片清单。`worldmodel/model/shape_net.py` 的 `load_model` 多一个可以不给的圆片清单。`worldmodel/datagen/simulate.py`：`simulation.tilt_deg`。这几项都不写时，走的是原来的程序（0° 的回归每一步相同）。
- 仿真器（只在本机改，没有提交、没有推送；也传到了租的机器上）：`microbubble/forces.py`、`microbubble/integration.py`，浮力的方向可以设。方程没有变。
- `worldmodel/vessel/force_account.py`：新命令 `pits`；`forces` 可以指定开法；`collect` 多出“抵住浮力要离阱心多远”的两种读法和各条线过没过。`worldmodel/figures/force_account.py`：新图 `pits`；`route` 可以把另一份账画成对照。`worldmodel/figures/small_tests.py`（新）。命令在第 4 节。
- `data/20261228_run_scripts/small_tests/`：做配置、在机器上跑、回归的逐步比较、出表四个脚本和一页说明。

**配置。** `configs/vessel_rig.json`（65.1 的决定、求解的数、核对的数、轮数的扫描、过关线、已知的缺口、两个小试验）；14 份闭环配置 `configs/closed_loop_slope_*.json`、`configs/closed_loop_array_*.json`，加坡的 3 份从 `configs/closed_loop_expected.json` 复制，换阵列的 10 份和回归的 1 份从第 60 节的五份 `configs/closed_loop_exam_*.json` 复制，都只换写明的那几项（每份开头的 `purpose` 里写着）。默认模型和各份默认配置没有动。

**数据。** `data/20261228_force_account_solved/`（`PITS.json`、`ROUTE.json`、`FORCES_<编号>.npz` 4 个、`FORCE_ACCOUNT.json`、`logs/`）；`data/20261228_small_tests/`（`slope_regression/`、`slope_0deg/`、`slope_5deg/`、`slope_10deg/`、`array_copied_below/<组>/`、`array_solved/<组>/`，每条任务一个文件夹；汇总 `SMALL_TESTS.json`；`run.log` 开头记着机器上跑的每个程序文件的 md5）。日志里机器的账户名换成了 `<user>`。4 个考试起点这一节的记录不进训练。

**核对过的。**

- 求解和用户试算的三个数：差不超过 0.024，通过（65.3）。
- 0° 的回归：每一步相同，通过（65.5）。
- 上传到机器上的 28 个文件逐个和笔记本上的相同（md5）；机器上原来的 8 个文件先备份了。`worldmodel/planner/pits.py` 在跑完以后只改了开头的说明（把“轮数怎么定的”那一段换成正式扫描的数），去掉说明以后的程序和机器上跑的那一份逐个语法节点相同；没有再往机器上传。
- 力的账：需要的力和第 64.4 节相同；强弱和声压都没有超过上限。

**没有运行的。** “芯片的 helmet + 按需要求解”的闭环（两个小试验都没有用到这个组合）；把“竖直斜率为 0”放宽到 1 % 以后的正式的表（65.3，等用户定）；血管里的闭环（B）和管壁的程序（推迟）；训练。

**同步。** 照清单，这一节写好以后同步到 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）：这一节的程序、配置、脚本、`data/20261228_force_account_solved/`、`data/20261228_small_tests/`（每条任务的目标、每次决策的记录、结果、用时全带，运行只带记录、旋钮、样本三个小文件）、三张图（`.png`）、README 和仓库首页，连同仿真器里改过的那两个文件。

**等用户定的。**

1. **“坑停在哪”的规矩怎么改**（65.5；用户打算的是“坑停在目标处，不跟着团跑”）。程序作者补一个数供参考：坑停在目标处以后，团会停在离坑底一个“让出的距离”的地方——血管里坡最陡处这个距离是 12–24 微米（65.4，两种读法），和到位的圈一样大；所以坑底可能要放在目标逆着推力的一侧。
2. **“抵住浮力要离阱心多远”这条线按哪一种读法**（65.4）：只算声场直接给的是 24.4 微米、6 个点没过；照整份声力是 13.5 微米、都过。
3. **求解里的“竖直斜率为 0”要不要放宽成“不超过水平陡度的 1 %”**（65.3）：现在的写法在一圈的芯片 helmet 上，坑底一离开对准点就做不出像样的坑。
4. **求解里程序作者定的两处认不认**（65.2、65.3）：上限连“竖通道点网”一起管；迭代固定 50 轮。
5. 新阵列上三对的线形和搬运的坑比芯片的 helmet 上的陡度差 9 %（3.90–3.92 对 4.30），搬一次少走四分之一、步数多两成：先记着，还是要处理。


## 66. 对第 65 节五件待定事项的答复，和接下来的一步——控制器记一个“漂移量 b”（模型每一步没算到的那一截），用它修正预测、摆声阱：离线重放和用户的数全部对上；求解里“竖直斜率为 0”放宽成可设项，芯片的 helmet 上坑底离开对准点也做得出要的陡度了；闭环里平放的考试 18 条全到位（过线）；“只加坡”重做——只靠反馈的甲 0° 到位 12 条、5° 到位 11 条（过线），10° 到位 9 条（没过）；规划给初值的乙 5° 到位 10 条、10° 到位 9 条并有 1 条被甩，都没过；卡在“稳住”上：一对的长条坑拉不住团而模型以为拉得住，一对的圆坑偏开团心以后把团拉出去一两倍远（模型几乎没见过这种情况）；照事先说好的读法，排练没有跑，什么都没有改，等用户定（2026-12-28；求解、重放、出表、画图在笔记本上，79 条闭环任务在租的机器上跑了 30 分钟）

**这一节做了什么。** 用户 12-28 对第 65 节末尾五件待定的事作了答复（66.1），并定了接下来只改一处：让控制器记住“模型每一步没算到的那一截”——漂移量 b，并用它来摆声阱（66.2）。照那份清单依次做了：① 先做不花钱的离线重放，和用户的数对（66.3）；② 求解里“竖直斜率为 0”放宽成可设项，出放宽以后的表（66.4，只是求解）；③ 对上以后跑闭环：0° 的回归、试验一“只加坡，重做”（60 条）、试验二“平放的考试”（18 条）；试验三“排练”的条件没有满足，没有跑（66.5）；④ 照清单要求报“卡在哪”（66.6）。下面把芯片斜过来以后浮力沿通道的那个分量叫“推力”（同第 65.5 节）；“甲”= b 的初值是 0、只靠反馈，“乙”= 规划给 b 一个初值、再加反馈。

**没有训练，没有改模型，没有加声压，候选没有增减，没有因为哪一条任务的结果改任何东西。** 过关线都是跑之前定的；成绩只按总数读。没过线以后没有换做法，也没有调 mix、40 微米这些数再跑。第 64、65 节的记录和数据没有动，新结果都在新的文件夹里。

### 66.1 定下的（用户 12-28 对第 65 节末尾五件事的答复；都写在 `configs/vessel_rig.json` 里，每一项旁边有一句说明）

| 第 65 节末尾的事 | 用户的答复 | 记在哪 |
|---|---|---|
| “坑停在哪儿”怎么改 | 改：控制器记住“模型每一步没算到的那一截”（漂移量 b），用它修正预测、摆声阱（66.2）。“按力的账提前偏一段”只当可选的初值，不当主要手段——它是提前算好的量，算错了没人纠正 | `drift_tests`，闭环配置的 `drift` |
| “抵住浮力，团要离阱心多远”那条线 | 按“只算直接力”的读法照实记“没过”（最大 24.4 微米）。不加声压，不为它改阵列：这段距离以后由闭环补回来，它只要落在声阱自己的力占主导的范围里（第 64 节：37.5–50 微米以内）就行 | `account_use` |
| 求解里“竖直斜率为 0” | 放宽成“不超过水平陡度的 1 %”，做成求解的一个可设项；一圈的芯片 helmet 用 1 %，两圈的新阵列仍用 0（66.4） | `traps.vertical_max` |
| 求解里程序作者定的两处（声压上限也管“竖通道点网”；迭代固定 50 轮） | 都同意。记一笔：50 轮是靠提前停把漩涡压在线下的；以后漩涡检查开始拦候选时，再考虑把“漩涡不超过 0.05”写成求解自己的条件。现在不做 | `traps_use` |
| 新阵列上三对的线形和搬运的坑陡度差 9 % | 记下，不处理 | `traps_use` |

**“抵住浮力要离阱心多远”两边的算法差在哪。** 用户从 `FORCES_*.npz` 重算，只算直接力的读法是最大 24.4 微米、5 个点超过 20 微米，整份声力的读法最大 12.1 微米；第 65.4 节报的是 6 个点、13.5 微米。两边都是“一格 12.5 微米、两格之间线性内插、各个保持用的声阱里取最小、四个团里取最大”，差别只在看哪一边：

- 第 65.4 节（`force_account.py` 的 `collect`）：团往前、往后离开阱心两边各算一次，取大的那个；
- 用户的做法：只看浮力把团推过去的那一边，也就是团实际停的那一边。

声阱前后不完全对称，所以两个数不一样。照“只看被推的那一边”重算，得到的正是用户的数：最大 24.4 微米、5 个点超过（多出来的 4.97 毫米那一处是 19.95 微米，两边取大时是 21.1 微米）、整份声力最大 12.1 微米（`data/20261228_run_scripts/drift_tests/offset_readings.py`，数在 `data/20261228_drift_tests/OFFSET_READINGS.json`）。结论相同；第 65 节的记录和数据没有改。

### 66.2 改的一处：漂移量 b，一个量用两次

**为什么要改。** 小试验一（65.5）里，模型的位置预测每一步都朝同一侧差同样多：芯片一斜，浮力多出一个沿通道的分量（推力），模型的输入里没有它。控制器在步与步之间又不留任何修正量，同一个错每一步犯一次。另一半原因：保持用的候选零线每一步重新放在团心上，团漂到哪儿它跟到哪儿。

**做法**（`worldmodel/planner/closed_loop.py` 末尾“漂移量”；配置里写了 `drift` 一节才起作用，只有 model 这种控制器用）：

1. **漂移量 b**：两个数（沿通道、横跨通道，微米/步）。每条任务开始时取初值，不写就是（0, 0）。每个动作做完、下一次决策开始时更新一次：
   - 差 = 相机看到的位移 − 模型原本说的位移（三份模型的平均，不带 b；全关的步按 0）；
   - b ← b + mix ×（差 ÷ 这个动作的步数 − b），mix = 0.5。
2. **用处一，预测**：打分时每个候选的预测位置加上 b × 这个候选的步数；“全关”的预测位置 = 团心 + b。只动位置；形状、出事的把握、界线、成本都不动。
3. **用处二，声阱瞄哪里**：瞄的位置 = 当前路标的位置 − b × 这个候选的步数。
   - 搬运的候选（23–26，两步）：定提前量时用瞄的位置代替路标的位置；提前量 10–40 微米的限制照旧；第二步（零线过团心）不动。
   - 保持用的候选（0–9，一步）：瞄的位置离团心不超过 40 微米（`transport.ahead_um`）时，零线／对准点过瞄的位置；超过时照旧过团心。
   - 候选 10–13、被挡掉的候选、当前路标不管位置时：照旧。
4. **规划给的初值（可选）**：任务可以带一项“预计的漂移”（`drift.expected_um`），带了就拿它当 b 的初值。这一轮只在任务开始时用。

模型的权重和公式层、18 个候选和候选号、`hazard_max`、成本、容差、搬运的两步结构都没有动。记录里 `said`、`models` 仍是模型原本说的（不带 b），每次决策用的 b 另记在 `drift_um`，保持用的候选偏开团心多远、朝哪边记在 `held_at`。

**b 在哪一步算。** 出候选的是仿真器那一侧的 `simulate`（声阱瞄哪里要用 b），所以 b 由它在出候选时算一次，写进 `OFFER.json`；控制器（`control`）读这同一个数去打分，再记进 `HISTORY.json`。全程只有一处算 b，两边用的不会不一样。

**用户请核对的推理**（“声阱放在‘路标 − b’，团停在‘声阱 + 被推偏的那一段 e’；模型原本说团停在声阱处，所以差 = e，b 收敛到 e，团就停在路标上”）。程序作者核对的结果：

- 推理本身是对的，前提是“模型说一个动作以后团就到了声阱处”。把这个前提放开来算：设模型说一个动作以后团朝声阱走完了偏开距离的 f 成，团稳下来以后看到的位移是 0，差 = −（模型说的位移）= f × e，b 稳在 f × e，团停在“路标 − f × e + e”，也就是离路标还差 e ×（1 − f）。f = 1 时正好停在路标上。
- f 是多少，看候选。闭环里量到的（声阱偏开团心不少于 5 微米的动作，中位数；66.6 的表）：三对的长条坑模型说 0.6–0.8，一对的长条坑 0.2–0.4，一对的圆坑 0.5。所以照这条规则，团稳下来以后离路标还会差 e 的两到八成，不是 0。
- “b 不影响差”也有同样的前提：模型对“声阱把团拉过去多少”说得准时，差里只剩推力那一截，和 b 无关；说得不准时，差里多出一项和声阱偏开多远成正比的量，b 会带着它一起记。闭环里实际看到的：b 没有越荡越大，可是在稳住的任务里也没有稳下来（66.6）。
- 另有一件和推理无关、但决定结果的事：一对的长条坑陡度是三对的 0.42 倍（1.80 对 4.30），声力按陡度的平方算，只有三对的 18 %，抵不住推力。闭环里量到的（66.6）：开着一对的长条坑时团照样顺着推力走，5° 每步 6.9 微米、10° 每步 15.5–17.5 微米（全关时是 8.2–10.2、16.4–17.5 微米）。坡上能把团拉住的是三对的长条坑；挑不挑它们是打分的事，b 管不了。

### 66.3 先做的不花钱的核对：离线重放

不跑仿真、不跑模型，只读第 65.5 节三个坡度的记录（`data/20261228_small_tests/slope_{0,5,10}deg`）：每条任务里 b 从（0, 0）起，每次决策先算“带 b 的差 = 差 − b × 步数”，再照规则更新 b；数“差的大小落在第 59 节范围里”的次数（搬运 22.5 微米，其余连全关 7.9 微米）。程序是 `data/20261228_run_scripts/drift_tests/replay.py`，更新 b 用的就是闭环里的那个函数（`closed_loop.drift_after`）；数在 `data/20261228_drift_tests/DRIFT_REPLAY.json`。

| 坡度 | 动作数 | 落在范围里：不带 b → 带 b | 用户的数 | 沿通道的平均差（每个动作）：不带 b → 带 b | 用户的数 |
|---|---|---|---|---|---|
| 0° | 127 | 116 → 114 | 116 → 114 | −1.96 → −0.51 微米 | — |
| 5° | 121 | 94 → 109 | 94 → 109 | +9.91 → +1.04 微米 | +9.9 → +1.0 |
| 10° | 120 | 57 → 98 | 57 → 98 | +18.73 → +3.05 微米 | +18.7 → +3.1 |

**全部对上**，照清单往下做了闭环。

**另报：带 b 以后三类动作每一步各还差多少**（沿通道，微米/步；括号里是动作数）：

| 坡度 | 全关：不带 b → 带 b | 保持用的候选 | 搬运 |
|---|---|---|---|
| 0° | +0.0 → +0.4（18） | −0.5 → −0.2（58） | −2.2 → −0.6（51） |
| 5° | +9.4 → +6.0（10） | +5.7 → +1.4（30） | +5.8 → +0.2（81） |
| 10° | +19.6 → +17.9（5） | +10.3 → +2.6（23） | +10.4 → +1.2（92） |

怎么读（程序作者的判断）：

- 保持和搬运两类每一步差得几乎一样多（5° 是 5.7 和 5.8，10° 是 10.3 和 10.4），一个 b 对它们够用，带 b 以后每步只剩 0.2–2.6 微米。
- 全关的步差得多一倍（9.4、19.6），带 b 以后还剩 6.0、17.9。原因有两个：没有声阱拽着，团漂得比开着声场时快一倍；全关的步又多在任务的头一步（5° 的 10 次里 4 次、10° 的 5 次里 4 次），那时 b 还是 0。全关的步本来就少。只为这几步另记一个 b，程序作者认为不值得。
- 0° 时带 b 少了 2 次（116 → 114）：平放时没有固定朝一侧的差，b 记下的是随机的那一部分，偶尔帮倒忙。幅度很小。

### 66.4 求解里“竖直斜率为 0”放宽成可设项，和放宽以后的表（只是求解，没有跑闭环）

**改了什么。** `worldmodel/planner/pits.py` 的求解多了一个可以不写的设置 `vertical_max`（在调用一方的 `designed.solve` 里）：写了（比如 0.01）时，“坑底处竖直方向的声压斜率为 0”改成“不超过水平陡度的这么多成”；不写就是 0，仍是原来的等式。`configs/vessel_rig.json` 的 `traps.vertical_max` 记着两种阵列各用多少：一圈的芯片 helmet 0.01，两圈的新阵列 0。

**怎么解的。** 原来的求解是“在几条等式下，让各片的强弱和各点的声压里最大的那个尽量小”。竖直斜率放宽以后是“不超过一个固定的数”，和“最大的那个尽量小”不是一种要求，不能直接放进同一步。做法：

1. 先完全不管竖直斜率解一遍；这时竖直斜率已经在限内，就用这个解。
2. 不在限内时，把竖直斜率乘上一个倍数当成多出来的一行再解；倍数越大竖直斜率压得越小。对倍数二分 6 次（一头是完全不管的解，另一头是严格为 0 的解），只留竖直斜率在限内的解，取其中最陡的一个。

每一步仍是确定的线性代数，同样的输入得到同样的输出。二分 6、12、20 次试过，能做到的最大陡度到小数第三位都相同。芯片的 helmet 上放宽到 1 % 时，试过的坑都落在第 1 种情况（完全不管时竖直斜率最多是水平的 0.7 %），不用二分，一个坑的用时和原来差不多。

**放宽以后的表**（18 个候选的 22 个坑，团取起点 130055 的朝向和高度；`data/20261228_drift_tests/pits_vertical_1pct/PITS.json`，图是 `figures/20261228_drift_tests/fig_pits_vertical`）。芯片的 helmet 上做到的水平陡度：

| 候选 | 要的陡度 | 坑底在对准点上：严格为 0 → 放宽到 1 % | 坑底沿通道离开对准点 100 微米：严格为 0 → 放宽到 1 % |
|---|---|---|---|
| 0–3 线形，一对 | 1.804 | 1.804 → 1.804 | 0.03–0.27 → 1.804 |
| 4 点形，一对 | 1.804 | 1.804 → 1.804 | 0.03 → 1.804 |
| 5–8 线形，三对 | 4.302 | 4.27–4.30 → 4.27–4.30 | 0.03–0.27 → 4.27–4.30 |
| 9 点形，三对 | 3.476 | 3.476 → 3.476 | 0.03 → 3.476 |
| 10–13 点形，偏开 40 微米 | 3.476 | 0.01 → 3.476 | 0.02–0.04 → 3.476 |
| 23–26 搬运的头一步（零线在团心前 40 微米） | 4.302 | 0.01 → 4.302 | 0.02–0.08 → 4.25–4.30 |
| 23–26 搬运的第二步（零线过团心） | 4.302 | 4.28–4.30 → 4.28–4.30 | 0.03（横着搬）、4.28（沿通道搬）→ 4.29–4.30 |

- 放宽以后，22 个坑在两处都做到了要的陡度，或者差不到 1.3 %（最低的是 4.246，要的是 4.302）。
- 实际用掉的竖直斜率很小：最大是水平陡度的 0.32 %，离 1 % 的线还远。
- 坑底离开对准点 40、100、300 微米时，这份 helmet 上能做到的最大陡度：长条的坑 4.29–4.36，圆的坑 3.88–3.89。第 65 节末尾程序作者说的“4.5 左右”偏高了，实际是这两个数。
- 新阵列那一列没有变（仍用 0）：一对的线形、点形和三对的点形做到要的陡度，三对的线形和搬运的坑 3.89–3.92，差 9 %。

**核对过的。**

- 不放宽时，改过的求解程序和第 65 节同步的那一份，在同样的输入上逐位相同（15 个坑：3 处位置 × 4 个零线方向和圆的坑）。
- 新阵列那一列和第 65 节的 `PITS.json` 比，到小数第 12 位相同，再往后有差别（各片的声源幅值最多差 4 × 10⁻⁹ 帕）。查到的原因：线性代数库用几个线程会改变最后几位（同一个坑，限成 1 个线程和不限，解的最后几位不同；同样设置下两个进程各算一遍是相同的）。闭环里启动每一步时线程数固定是 1，不受这件事影响。

**没有运行的。** “芯片的 helmet + 按需要求解”的闭环还是没有跑过（这一轮的试验一、二用的是芯片的 helmet + 原来的配方，试验三用的是新阵列 + 按需要求解）。

### 66.5 三个闭环试验

**在哪跑的。** 租的机器（清单里写明可以用；显卡开关照旧；开始前报的估计是不到 1 小时）。回归 1 条、试验一 60 条、试验二 18 条，共 79 条，12-28 11:23:45 开始、11:53:49 结束（机器上的时刻，UTC），用了 30 分钟；79 条都有结果，没有程序报错停下的；机器在开始前是空的，跑完又是空的。试验三没有跑（见下）。

**0° 的回归：通过。** 第 65.5 节那条回归任务（配置里没有 `drift` 一节）用改过的程序在同一台机器上重跑，5 次决策、10 步，每次挑的候选、每一步量到的状态、模型说的数、结束的方式都和第 61 节那一遍里的记录相同（`data/20261228_drift_tests/regression/SAME_STEPS.json`）。新的配置项不写时，走的是原来的程序。

**试验一：只加坡，重做。**

芯片、芯片的 helmet、配方、模型、36 条任务都照第 65.5 节（稳住 20 步、顺着推力搬 200 微米、逆着推力搬 200 微米 × 4 个起点 × 0°、5°、10°），只多 66.2 的改动。两种初值各跑一遍：**甲** = b 初值（0, 0），只靠反馈；**乙** = b 初值（60 × sin 坡度, 0）微米/步，即 5° 是 5.2、10° 是 10.4，规划给初值、再加反馈。0° 时甲乙相同，只跑一遍。共 60 条。到位 = 任务结束时团心离目标不超过 20 微米（只看位置，同第 65.5 节）。

**过关线**（跑之前定）：甲、乙各自看；5° 和 10° 各 12 条里到位不少于 11 条，没有出事；0° 不少于 11 条，没有出事。

| 坡度 | 做法 | 到位（12 条里） | 95 % Wilson 区间 | 稳住 | 顺着推力搬 | 逆着推力搬 | 出事 | 总步数 | 过线 |
|---|---|---|---|---|---|---|---|---|---|
| 0° | 第 65 节（不带 b） | 11 | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 178 | — |
| 0° | 甲 | **12** | 75.8–100 % | 4 / 4 | 4 / 4 | 4 / 4 | 0 | 167 | **过** |
| 5° | 第 65 节（不带 b） | 8 | 39.1–86.2 % | 0 / 4 | 4 / 4 | 4 / 4 | 0 | 202 | 没过 |
| 5° | 甲 | **11** | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 178 | **过** |
| 5° | 乙 | **10** | 55.2–95.3 % | 2 / 4 | 4 / 4 | 4 / 4 | 0 | 173 | **没过** |
| 10° | 第 65 节（不带 b） | 5 | 19.3–68.0 % | 0 / 4 | 2 / 4 | 3 / 4 | 0 | 212 | 没过 |
| 10° | 甲 | **9** | 46.8–91.1 % | 2 / 4 | 4 / 4 | 3 / 4 | 0 | 185 | **没过** |
| 10° | 乙 | **9** | 46.8–91.1 % | 2 / 4 | 4 / 4 | 3 / 4 | **1**（被甩） | 184 | **没过** |

- **甲没过**：0°、5° 过线，10° 只到位 9 条。**乙没过**：5° 到位 10 条，10° 到位 9 条并且有 1 条出事。
- 和不带 b 的那一遍比，到位的条数多了（5°：8 → 11、10；10°：5 → 9、9），但各遍的 Wilson 区间互相重叠，按“成绩只按总数读”的规矩只能记为分不清；分得清的是每一步的量（下面“只报告”的几样和 66.6）。
- 乙没有比甲好（5° 少 1 条，10° 条数相同、多 1 条出事；区间重叠，分不清）。

**试验二：平放的考试。**

第 60 节的 18 条考试任务（5 组），芯片的 helmet、配方，带 b（初值 0）。参照是第 61 节打开显卡开关的那一遍（不带 b）。到位的定义同第 60 节（位置在 20 微米以内，形状在容差以内）。

**过关线**（跑之前定）：到位不少于 16 条，没有出事。

| | 到位（18 条里） | 95 % Wilson 区间 | 出事 | 五组各到位几条（往回、搬远、横挪、变圆、搬了再变形） | 总步数 | 过线 |
|---|---|---|---|---|---|---|
| 参照：不带 b | 17 | 74.2–99.0 % | 0 | 4、4、4、2、3 | 212 | — |
| 带 b（初值 0） | **18** | 82.4–100 % | 0 | 4、4、4、2、4 | 185 | **过** |

**过线，变形的任务没有被带坏。** 两条“变圆”的任务路标不管位置，坑照旧过团心，挑的候选和步数（5 步、2 步）与参照相同；“搬了再变形”4 条全到位（参照里步数用完的起点 130063 那一条这回第 13 步到位）。18 条里 7 条每次挑的候选和参照完全相同。和参照的区间重叠，记为分不清。有一条变慢了：“搬远”一组起点 130071 的那条用了 27 步（参照 17 步），路上挑过一次偏开团心 30.5 微米的一对的圆坑（团被拉走 34 微米）。

**试验三：排练——没有跑。**

清单定的条件是“试验一里甲或乙过线、并且试验二过线，才跑”。甲、乙都没过线，所以新阵列 + 按需要求解 + 斜 10° 的那 12 条没有跑。（笔记本上只试跑过一条、走了 4 步，确认程序走得通，记录没有留。）

**只报告、不设线的。**

**稳住的任务里，团离目标最远到过多少、结束时多少**（微米；每个起点一个数，依次是 130055、130063、130071、130079；最远 = 每一步旋钮以后量一次）：

| 坡度 | 做法 | 最远到过 | 结束时 | 80 步里团心在 20 微米以内的步数 |
|---|---|---|---|---|
| 0° | 不带 b | 14.6、24.3、24.0、17.9 | 14.6、8.9、24.0、17.7 | 75（94 %） |
| 0° | 甲 | 12.3、32.2、31.1、38.3 | 5.5、2.4、8.2、16.7 | 76（95 %） |
| 5° | 不带 b | 36.0、41.2、25.3、25.0 | 36.0、28.7、25.3、22.6 | 53（66 %） |
| 5° | 甲 | 33.8、44.6、39.7、38.4 | 11.2、**37.7**、5.4、9.7 | 58（72 %） |
| 5° | 乙 | 31.8、30.5、39.3、38.8 | **31.8**、**29.1**、13.1、2.8 | 59（74 %） |
| 10° | 不带 b | 39.7、120.6、31.3、29.4 | 25.6、120.6、30.0、28.7 | 31（39 %） |
| 10° | 甲 | 48.7、48.3、42.5、25.8 | **48.7**、1.8、**42.5**、11.1 | 47（59 %） |
| 10° | 乙 | 37.2、103.9、26.8、29.0 | **20.1**、**103.9（被甩）**、17.1、16.9 | 42（75 步里，56 %） |

带 b 以后团不再只待在目标顺着推力的那一侧，而是在目标两侧来回（图 a、d）；待在 20 微米以内的时间多了一些，但最远到过的距离没有变小，仍是 26–49 微米（被甩的那一条 104 微米）。

**b 每次决策的值**（每条任务每次决策用的 b 都在 `DRIFT_TESTS.json` 的 `tasks[].drift_um`，稳住的任务画在图 i）：

- 头 1–3 次决策 b 就从 0 升到推力那一截附近（例：5° 甲起点 130055：0 → 5.1 → 8.7 → 10.4；10° 甲起点 130071：0 → 6.8 → 9.9 → 11.1）。
- 稳住的任务里以后**没有稳下来**：后半段的平均是 5° 甲 8.9、10.5、5.7、0.1，10° 甲 14.2、5.5、11.4、8.0（微米/步），但同一条任务的后半段里上下差 3–25 微米/步（5° 甲起点 130063：−6.1 到 19.0；10° 甲起点 130055：2.8 到 21.6）。照“最后 4 次决策都留在它们的平均上下 2 微米/步以内”来数，稳住的 16 条（5°、10° × 甲、乙）里算稳住了的只有 5 条，最早的从第 10 次决策起。
- 搬运的任务短（2–11 次决策），甲结束时的 b：5° 顺着搬 5.1–16.0、逆着搬 −4.4–5.2；10° 顺着搬 9.9–13.1、逆着搬 0.3–9.4。
- 平放的考试里 b 一直在 0 附近：结束时沿通道 −4.8 到 7.2、横跨 −5.9 到 7.5，平均（0.7, −0.2）。

**预测落在第 59 节范围里的次数**（位置；搬运 22.5 微米，其余连全关 7.9 微米；“带 b”= 差里减掉这次决策用的 b × 步数）：

| 遍 | 动作数 | 不带 b | 带 b | 全关：不带 → 带 | 保持用的候选：不带 → 带 | 搬运：不带 → 带 |
|---|---|---|---|---|---|---|
| 0° 不带 b 的那一遍 | 127 | 116 | — | 18 / 18 | 54 / 58 | 44 / 51 |
| 0° 甲 | 125 | 110 | 103 | 16 → 16（16 次里） | 57 → 54（67） | 37 → 33（42） |
| 5° 不带 b 的那一遍 | 121 | 94 | — | 4 / 10 | 26 / 30 | 64 / 81 |
| 5° 甲 | 128 | 74 | 85 | 5 → 5（8） | 25 → 42（70） | 44 → 38（50） |
| 5° 乙 | 124 | 79 | 87 | 3 → 4（6） | 32 → 42（69） | 44 → 41（49） |
| 10° 不带 b 的那一遍 | 120 | 57 | — | 0 / 5 | 7 / 23 | 50 / 92 |
| 10° 甲 | 125 | 45 | 91 | 0 → 1（5） | 16 → 41（60） | 29 → 49（60） |
| 10° 乙 | 124 | 56 | 92 | 0 → 3（4） | 25 → 38（60） | 31 → 51（60） |
| 考试，参照 | 119 | 102 | — | — | 23 / 26 | 79 / 93 |
| 考试，带 b | 111 | 91 | 88 | — | 24 → 26（37） | 67 → 62（74） |

10° 时带 b 把落在范围里的比例从 36 % 提到 73 %（甲）；5° 时从 58 % 到 66 %；平放时略降（考试 82 % → 79 %，0° 88 % → 82 %）。离线重放（66.3）估的是 5° 109 / 121、10° 98 / 120，闭环里没有那么高：重放用的是坑过团心时的记录，闭环里保持用的坑偏开了团心，模型对“偏开的坑把团拉过去多少”说得不准（66.6）。

**带 b 以后三类动作每一步各还差多少**（沿通道，微米/步；相机看到的 − 模型说的 − b；图 k）：

| 遍 | 全关 | 保持用的候选 | 搬运 |
|---|---|---|---|
| 0° 甲 | −0.0 | −0.4 | −0.3 |
| 5° 甲 | +6.2 | −0.6 | +1.6 |
| 5° 乙 | +4.4 | −1.9 | +0.4 |
| 10° 甲 | +16.0 | −0.5 | +2.6 |
| 10° 乙 | +7.5 | −0.3 | −1.2 |

保持和搬运两类的平均差被 b 补到了 3 微米/步以内；全关的步补不掉（团不开声场时漂得比 b 记的快一倍），但全关的步很少（4–8 次）。平均补掉了，不等于每个动作都准——保持用的候选里各种坑差得很不一样（66.6）。

**每一步挑了哪个候选**（次数；长条的坑、圆的坑见第 65.2 节）：

| 遍 | 全关 | 长条的坑，一对（0–3） | 圆的坑，一对（4） | 长条的坑，三对（5–8） | 搬运 23 / 24 / 25 / 26 |
|---|---|---|---|---|---|
| 0° 不带 b | 18 | 34 | 3 | 21 | 9 / 22 / 1 / 19 |
| 0° 甲 | 16 | 34 | 5 | 28 | 6 / 17 / 1 / 18 |
| 5° 不带 b | 10 | 8 | 0 | 22 | 10 / 15 / 4 / 52 |
| 5° 甲 | 8 | 23 | 7 | 40 | 5 / 17 / 2 / 26 |
| 5° 乙 | 6 | 21 | 9 | 39 | 4 / 15 / 3 / 27 |
| 10° 不带 b | 5 | 6 | 0 | 17 | 9 / 12 / 5 / 66 |
| 10° 甲 | 5 | 9 | 4 | 47 | 5 / 11 / 3 / 41 |
| 10° 乙 | 4 | 5 | 2 | 53 | 5 / 11 / 4 / 40 |
| 考试，参照 | 0 | 2 | 0 | 24 | 23 / 45 / 4 / 21 |
| 考试，带 b | 0 | 2 | 1 | 34 | 16 / 42 / 3 / 13 |

带 b 以后控制器少用了搬运（候选 26：5° 52 → 26，10° 66 → 41），多用了保持用的坑。三对的圆坑（9）和偏开 40 微米的三对圆坑（10–13）照旧被界线挡着，一次也没挑中。

**保持用的候选偏开团心被挑中的次数、偏了多远：**

| 遍 | 保持用的候选被挑中 | 其中坑偏开团心不少于 5 微米 | 偏开的距离：平均、最大 | 瞄的位置在 40 微米以外、坑照旧过团心 |
|---|---|---|---|---|
| 0° 甲 | 67 | 43 | 8.9、37.0 微米 | 0 |
| 5° 甲 | 70 | 64 | 19.3、39.7 | 3 |
| 5° 乙 | 69 | 64 | 19.2、37.5 | 0 |
| 10° 甲 | 60 | 57 | 21.6、39.8 | 3 |
| 10° 乙 | 60 | 60 | 22.9、39.3 | 0 |
| 考试，带 b | 37 | 31 | 19.7、38.1 | 1（另有 3 次路标不管位置） |

**搬运过头多少**（顺着推力搬的 4 条，沿搬运方向越过目标最多多少，微米；每次决策时量）：5° 不带 b 46.6、38.3、31.5、38.1 → 甲 1.9、15.3、7.3、3.1，乙 1.4、16.1、3.8、0.0；10° 不带 b 96.7、0.0、44.4、13.9 → 甲 2.5、0.0、20.3、11.6，乙 2.5、0.0、23.5、11.6。顺着推力搬这一类，带 b 的四遍 16 条全到位（不带 b 时 10° 只到位 2 条），过头明显小了。**总步数**见上面两张结果表。

图：`figures/20261228_drift_tests/fig_drift_tests.png`（a–f 团心沿通道相对目标的位置对走了几步，上一行 5°、下一行 10°，三种任务各一格，灰 = 不带 b、蓝 = 甲、橙 = 乙，灰带 = 目标两侧 20 微米，线的末端实心 = 结束时在圈里、空心 = 不在、叉 = 被甩；g 每个坡度每种做法到位几条和过关线；h 平放的考试；i 稳住的任务里 b 沿通道的分量；j 预测落在范围里的比例，空心 = 不带 b、实心 = 带 b；k 带 b 以后三类动作每步还差多少；l 保持用的坑偏开团心时，团朝坑底走了偏开距离的几成，空心 = 模型说的、实心 = 相机看到的）。

### 66.6 卡在哪（清单要报的四问，加一问）

**一、稳住还是搬运？——稳住。** 带 b 的四遍（5°、10° × 甲、乙）里没到位的 9 条，7 条是稳住的任务，2 条是 10° 时起点 130063 逆着推力搬的同一条。

- 顺着推力搬：16 条全到位。
- 逆着推力搬：16 条到位 14 条。没到位的那一条（10°、起点 130063）在甲、乙两遍里每一步挑的候选和团走的路，都和第 65 节不带 b 的那一遍相同（9 次候选 26、1 次候选 23，20 步用完，沿通道还差 69.7 微米）。离目标远的时候提前量已经顶在 40 微米的上限上，b 改不了它；头两个搬运的动作团一点没往回走（+6.3、+0.7 微米）。这是搬运的坑在 10° 的推力下拉不动这个团，不是 b 的事。
- 稳住：16 条到位 9 条（5° 甲 3、乙 2；10° 甲 2、乙 2）；不带 b 时 8 条到位 0 条。

**二、b 收敛了没有？——稳住的任务里没有。** 它头 1–3 次决策就升到推力那一截附近，以后被三种动作反复推开：一对的长条坑拉不住团（差是正的，b 往上走）、三对的长条坑或一对的圆坑一步把团拉回去几十微米（差是负的，b 往下掉）、10° 时逆着推力的搬运走得比模型说的少得多（每步差 +17 微米左右）。10° 甲起点 130055 的那一条就是这样：三次逆着搬只挪了 −4.7、−4.2、+6.5 微米，b 涨到 21.6，瞄的位置（路标 − b）离团心超过 40 微米，保持用的坑照规矩退回过团心，团留在离目标 48.7 微米的地方结束。

**三、哪一类动作的差没被补掉？——按“全关 / 保持 / 搬运”三类看，平均都补到了 3 微米/步以内（全关除外）；差没被补掉的是保持用的候选里的两种坑。** 一个 b 是“每一步都多挪这么多”，而这两种坑的差跟“坑偏开团心多远”成正比，b 记不下来；把 b 按类分开记也一样记不下来。

坑偏开团心不少于 5 微米的动作里，团朝坑底走了偏开距离的几成（中位数；1 = 正好走到坑底，负 = 反着走；图 l）：

| 遍 | 长条的坑，一对：模型说 / 实际（次数） | 圆的坑，一对 | 长条的坑，三对 |
|---|---|---|---|
| 0° 甲 | 0.20 / 0.08（20） | 0.39 / 1.57（2） | 0.57 / 0.46（21） |
| 5° 甲 | 0.35 / **−0.25**（21） | 0.49 / **1.74**（6） | 0.78 / 0.56（37） |
| 5° 乙 | 0.25 / **−0.22**（20） | 0.52 / **1.55**（8） | 0.71 / 0.66（36） |
| 10° 甲 | 0.16 / **−0.32**（8） | 0.54 / 0.90（4） | 0.60 / **0.04**（45） |
| 10° 乙 | 0.40 / **−0.18**（5） | 0.57 / **2.34**（2） | 0.25 / **−0.07**（53） |
| 考试，带 b | —（0） | 0.45 / 0.87（1） | 0.59 / 0.40（30） |

稳住的任务里每一步团心沿通道实际挪了多少（微米/步，正 = 顺着推力；括号里是动作数，搬运一个动作两步、其余一步）：

| 遍 | 全关 | 长条的坑，一对 | 圆的坑，一对 | 长条的坑，三对 | 搬运 |
|---|---|---|---|---|---|
| 5° 不带 b | +9.4（10） | +6.9（8） | — | +5.7（18） | −3.4（22） |
| 5° 甲 | +8.2（8） | +6.9（23） | −25.7（6） | **−4.8**（27） | +3.3（8） |
| 5° 乙 | +10.2（6） | +6.9（21） | −24.1（9） | **−3.0**（28） | +2.3（8） |
| 10° 不带 b | +19.6（5） | +16.6（5） | — | +8.0（12） | −1.5（29） |
| 10° 甲 | +17.5（5） | +15.5（9） | −11.2（4） | **−1.8**（36） | −2.0（13） |
| 10° 乙 | +16.4（4） | +17.5（5） | +28.1（2） | **−3.2**（40） | −4.4（12） |

怎么读（程序作者的判断）：

1. **三对的长条坑：规则起作用了。** 坑过团心时团每步顺着推力挪 5.7、8.0 微米；坑照“路标 − b”摆以后变成每步往回 1.8–4.8 微米。5° 时模型说的和实际的也接近（0.7–0.8 对 0.6–0.7）。10° 时实际只走了偏开距离的零成上下：推力大了，团停的地方离坑底本来就有十几二十微米（就是用户推理里的 e），坑偏开 20–40 微米时团刚好被拉住、不怎么往回走。这正是规则要的效果，只是模型以为会往回走六成，所以预测仍然不准。
2. **一对的长条坑：拉不住，模型以为拉得住。** 不管坑过不过团心，开着它团都照样顺着推力走（5° 每步 6.9 微米，是全关时的七成上下；10° 每步 15.5–17.5 微米，几乎和全关一样）。模型说它会把团朝坑底拉过去两到四成。控制器在稳住的任务里却常挑它（5° 甲 23 步、乙 21 步）——它不压长团，形状那一项的成本低。结果是团一步一步漂出去，等漂远了再被三对的坑或者搬运一把拉回来，这就是图 a、d 里的锯齿。
3. **一对的圆坑：偏开团心以后把团拉出去一两倍远。** 见下一问。

**四、是不是偏开团心的候选出的事？——是。** 唯一的一条出事（10° 乙、起点 130063、稳住，第 10 次决策）：控制器挑了一对的圆坑（候选 4），坑底离团心 38.5 微米；模型说团会挪（沿 10, 横 25）微米、“会失败”的把握 0.179（界线 0.2，没被挡）；实际团一步挪了（18, 119）微米，超过 100 微米的“被甩”界线。

带 b 的六遍里候选 4 一共被挑中 28 次，团一步实际挪了多远，跟坑偏开多远有关：

| 坑底离团心 | 次数 | 团一步挪的距离：中位数、最大 | 模型说的 |
|---|---|---|---|
| 不到 5 微米 | 5 | 14、29 微米 | 0.5–1.6 微米 |
| 5–20 微米 | 9 | 16、48 | 2.3–9.2 |
| 20–40 微米 | 14 | **49、120** | 7.9–27.1 |

第 65 节坑过团心时它被挑中 3 次，团挪了 2–9 微米。5° 时没到位的 3 条稳住的任务，结束前的最后三个动作里都有它：乙的两条都是最后一个动作挑了它，团被从目标附近拉到另一侧 31.1、29.0 微米；甲的那一条是先被三对的长条坑拉过了头、接着挑了它。

**模型为什么说不准（查了训练用的样本）。** 默认模型的位置、形状是在 `data/20261221_train_runs_with_picked_forks` 这一批样本上训的。数了其中“声阱对准的就是主要的团”的样本（26,548 个，训练、验证、测试三份合在一起）里团的直径不小于 100 微米的那 3,153 个：

| 声阱 | 样本数 | 坑过团心 | 偏开 5–20 微米 | 偏开 20 微米以上 |
|---|---|---|---|---|
| 长条的坑，一对 | 694 | 619 | 17 | 42 |
| 长条的坑，三对 | 1,274 | 856 | 89 | 316 |
| 圆的坑，一对 | 207 | 178 | 14 | **6** |
| 圆的坑，三对 | 866 | 165 | 27 | 655 |

大团上“一对的圆坑偏开 20 微米以上”全部样本里只有 6 个（其中 1 个一步挪了 845 微米），模型几乎没见过；三对的圆坑偏开的有 655 个，所以模型认得那是危险的（把握 0.99，一直挡着）。清单里问的“保持用的候选偏开团心以后，是不是超出了训练时见过的范围”——对一对的圆坑，是；对一对的长条坑，偏开的样本也少（59 个）。另外，所有训练样本里都没有推力，这一条对哪种坑都一样。

**五、乙为什么没有比甲好。** 规划给的初值只管头一次决策：甲的 b 在 1–3 次决策以后就到了同一个地方，以后两遍的 b 一样地被推来推去。这一轮的数据里看不出“路线表带预计的漂移”有用。

### 66.7 怎么读；程序、配置、文件；核对过的；没有运行的；同步；等用户定的

**照清单事先说好的读法。** 试验二过线；试验一甲、乙都没过线 → 清单里的第三种情况：“报卡在哪。什么都不改，等我定。”——卡在哪写在 66.6。试验三没有跑。mix、40 微米这些数没有动，没有换做法再跑。

**程序。**

- `worldmodel/planner/closed_loop.py`：漂移量 b（`drift_after`、`drift_now`、`aimed_at`、`held_at`；配置里可以不写的 `drift` 一节：`mix`、`expected_um`）。`simulate` 出候选时算 b、定声阱瞄哪里，写进 `OFFER.json`；`control` 读它，打分时把预测位置加上 b × 步数。不写 `drift` 时走原来的程序（0° 的回归每一步相同）。
- `worldmodel/planner/fork_states.py`：`candidates`、`offered` 多一个可以不给的 `held_at`（保持用的候选 0–9 的零线／对准点过哪里）。
- `worldmodel/planner/pits.py`：求解多一个可以不写的 `vertical_max`（66.4）。`worldmodel/vessel/force_account.py` 的 `pits` 按 `traps.vertical_max` 给两种阵列各用各的数。
- `worldmodel/figures/drift_tests.py`（新）：两张图。
- `data/20261228_run_scripts/drift_tests/`：离线重放、两种算法的平衡偏移、做配置、在机器上跑、出表五个脚本和一页说明。命令在第 4 节。

**配置。** `configs/vessel_rig.json`（66.1 的五条答复、`traps.vertical_max`、`drift_tests`）；12 份闭环配置 `configs/closed_loop_drift_*.json`（试验一的 5 份从第 65 节 `configs/closed_loop_slope_*.json` 复制，试验二的 5 份从第 60 节 `configs/closed_loop_exam_*.json` 复制，试验三的 2 份从 10° 那份加坡的配置复制、换上新阵列的圆片清单和按需要求解；除此以外都只多 `drift` 一节，每份开头的 `purpose` 里写着）。默认模型和各份默认配置没有动。

**数据**（`data/20261228_drift_tests/`，新文件夹；第 64、65 节的记录和数据没有改）：`DRIFT_REPLAY.json`（离线重放）、`OFFSET_READINGS.json`（平衡偏移的两种算法）、`pits_vertical_1pct/`（放宽以后的表）、`regression/`、`slope_0deg/`、`slope_5deg/`、`slope_5deg_planned/`、`slope_10deg/`、`slope_10deg_planned/`、`exam/<组>/`（每条任务一个文件夹）、汇总 `DRIFT_TESTS.json`、`run.log`（开头记着机器上跑的每个程序文件的 md5）、`report.log`。日志里机器的账户名换成了 `<user>`。4 个考试起点这一节的记录不进训练。

**核对过的。**

- 离线重放和用户的数：全部相同，通过（66.3）。
- 平衡偏移照“只看被推的那一边”重算，得到用户的数（66.1）。
- 求解不放宽时和第 65 节同步的那一份逐位相同（15 个坑）；放宽以后二分 6、12、20 次结果相同（66.4）。
- 0° 的回归：每一步相同，通过（66.5）。
- 上传到机器上的 16 个文件（3 个程序、12 份配置、跑的脚本）逐个和笔记本上的相同（md5）；机器上原来的 3 个程序先备份了。笔记本上现在的这 3 个程序和 12 份配置，md5 和 `run.log` 开头记的相同。
- 训练样本里各种坑偏开团心的个数（66.6）。

**没有运行的。** 试验三“排练”（条件没满足）；“芯片的 helmet + 按需要求解”的闭环；血管里的闭环（B）和管壁的程序（推迟）；训练。没有做的核对：一对的长条坑偏开团心时模型说不准，是样本少还是别的原因，没有再往下查。

**同步。** 清单里写的是这一轮不推送，这一节写完时没有推。用户看过报告以后要求同步（12-28），随后同步到了 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）：这一节的程序、配置、脚本、`data/20261228_drift_tests/`（每条任务的目标、每次决策的记录、结果、用时全带，运行只带记录、旋钮、样本三个小文件）、两张图（`.png`）、README 和仓库首页。仿真器这一轮没有改。

**等用户定的。**

1. **这条规则留不留、怎么改。** 程序作者的建议（只是建议，没有动手，也没有试过）：b 留着，用处一（修正预测）不变；用处二里“坑偏开团心”只给三对的长条坑（候选 5–8）和搬运，一对的坑（候选 0–4）照旧过团心。理由是 66.6 的几张表：三对的长条坑偏开以后起了作用、模型说的也大致对；一对的长条坑偏不偏开都拉不住团；一对的圆坑偏开以后会把团拉出去一两倍远，唯一的一条出事和 5° 没到位的 3 条都和它有关，而坑过团心时它是安全的（2–9 微米）。坑过团心时模型对一对的坑说“团不动”，加上 b 以后的预测就是“团会顺着推力漂 b 这么多”，和实际（全关时的七成到九成多）接近，控制器自己就不大会在坡上挑它们了。
2. **10° 的线怎么看。** 5° 只靠反馈过了线；10° 没过，其中逆着推力搬不动的那一条和 b 无关（搬运的坑拉不动）。血管路线上 46 个点的坡度：不超过 5° 的 32 个，5°–7.5° 的 7 个，超过 7.5° 的 7 个（最陡 9.8°，都在弯那一段）。是先按“5° 以内可以做、弯那一段另想办法”往下走，还是要先把 10° 做过线，请用户定。
3. **路线表带不带“预计的漂移”。** 这一轮看不出有用（66.6 第五问）；程序里这一项留着、默认不用。
4. 试验三（排练）要不要在上面几条定了以后补跑。

## 67. 对第 66 节四件待定事项的答复，和接下来的一步——一对的坑不再偏开团心（丙）；三对的长条坑“稳住时摆在哪儿”再加一种积分控制的做法（丁），两种并排比：离线核对和用户的数全部对上；芯片的 helmet 上丁在 0°、5°、10° 各到位 11 条（都过线），丙 10° 到位 9 条（没过）；平放的考试两种做法都是 18 条全到位（过线）；丁满足了条件，排练（新阵列 + 按需要求解 + 斜 10°）跑了：12 条里 9 条到位、没有出事，另 3 条被程序里“漩涡数超过 0.05 就报错停下”的检查拦停，没过 10 条的线；差在按需要求解上——迭代 50 轮时，零线离 45° 的整数倍 15° 以上的坑有一部分带漩涡，第 65 节定轮数时只查了 0°、45°、90°、135°；照事先说好的读法，什么都没有改，等用户定；末尾附“让模型懂坡”的方案（只写）（2026-12-28；核对、复算、出表、画图在笔记本上，122 条闭环任务在租的机器上跑了 47 分钟）

**这一节做了什么。** 用户 12-28 对第 66 节末尾四件待定的事作了答复（67.1），并定了这一轮改两处：一对的坑不再偏开团心；三对的长条坑“稳住时摆在哪儿”多一种标准的积分控制的做法，和现在的做法并排比（67.2）。照那份清单依次做了：① 先做不花钱的离线核对，和用户的数对；用户请核对的推理也核了（67.2、67.3）；② 对上以后跑闭环：两条回归、试验一“只加坡，再做一遍”（72 条）、试验二“平放的考试”（36 条）；丁满足了试验三的条件，接着跑了试验三“排练”（12 条）（67.4）；③ 清单里只报告、不设线的各项（67.5）；④ 排练没过线，照事先说好的读法报“差在哪”，为此在笔记本上把被拦停的那几次决策离线复算了一遍（67.6）；⑤ “让模型懂坡”的方案，只写（67.7）。“推力”= 芯片斜过来以后浮力沿通道的那个分量（同第 65.5 节）；“丙”= 只有改动一，“丁”= 改动一 + 改动二（积分控制）；“甲”= 第 66 节只靠反馈的那种做法。

**没有训练，没有造训练数据，没有改模型，没有加声压，候选没有增减，没有因为哪一条任务的结果改任何东西。** 过关线都是跑之前定的；成绩只按总数读。没过线以后没有换做法，也没有调 Ki、mix、40 微米这些数再跑；求解的轮数和漩涡数的检查线也没有动。第 64、65、66 节的记录和数据没有动，新结果都在新的文件夹里。写这一节时没有推送（同步见 67.8）。

### 67.1 定下的（用户 12-28 对第 66 节末尾四件事的答复；数都写在 `configs/vessel_rig.json` 的 `hold_tests` 里，旁边有一句说明）

| 第 66 节末尾的事 | 用户的答复 | 记在哪 |
|---|---|---|
| 漂移量 b 这条规则留不留 | b 留着，用处一（修正预测）不变。用处二收窄：一对的坑（候选 0–4）一律照旧过团心；只有三对的长条坑（候选 5–8）和搬运可以偏开，理由就是 66.6 的几张表。另加一种不靠“模型说团一步就到坑底”这个假设的做法并排比（积分控制，67.2） | `hold_tests.methods`，闭环配置的 `drift.held`、`drift.integral` |
| 10° 的线怎么看 | 先不定，看这一轮。逆着推力搬没到的那一条（10°、起点 130063）每次决策时沿通道离目标 200、206、207、199、183、159、139、129、112、76、70 微米：一直在往回走，只是慢（每个搬运动作 14 微米，平放是 43 微米），20 步不够。这一轮逆着推力搬的任务步数上限放到 40 步；过关线仍按第 20 步时到没到位来数，另报 40 步的读数 | `hold_tests.slope` 的 `against_steps`、`counted_steps` |
| 路线表带不带“预计的漂移” | 不带。程序里那一项（`drift.expected_um`）留着，默认不用 | — |
| 排练 | 这一轮过线了再跑：某一种做法在试验一的 5°、10° 都过线，并且它的试验二也过线 | `hold_tests.rehearsal` |

程序作者核对过用户引的那一列距离：和记录里的数相同（`data/20261228_drift_tests/slope_10deg` 的 `move_130063_02_model`；那条任务做了 10 个搬运动作，每个朝目标净走 13.0 微米）。

### 67.2 改的两处：一对的坑不再偏开团心；三对的长条坑“稳住时摆在哪儿”多一种积分控制的做法

两种做法并排比，名字照清单：

- **丙** = 只有改动一，其余同第 66.2 节的甲（b 初值 0）；
- **丁** = 改动一 + 改动二。

配置和文件名里丙写作 `lines`，丁写作 `integral`。

**改动一（丙、丁都有）：只有三对的长条坑可以偏开。** 闭环配置的 `drift` 一节多一项 `held`：保持用的候选里哪几个号的零线可以偏开团心。这一轮写的是 `[5, 6, 7, 8]`。程序作者的理解：清单说“只有三对的长条坑（候选 5–8）和搬运可以偏开”，所以候选 9（三对的圆坑）也过团心——它在第 66 节的规则下可以偏开，可是那一轮 637 次决策里它每一次都被界线挡着、从没有被挑中，偏不偏开对结果没有影响。不写 `held` 时和第 66 节的做法逐项相同（0–9 都可以偏开）。丙里这四个候选的零线仍照第 66.2 节的规则放：过“路标 − b”，这个点离团心超过 40 微米时过团心。

**改动二（只在丁里）：积分控制。** 为什么（用户的话）：现在是“瞄的位置 = 路标 − b”，b 来自“相机看到的 − 模型说的”；模型对偏开的坑说不准时，b 就被带偏。**积分控制**是控制里最常用的一种办法：只看“团心离路标还差多远”，把这个差一点一点攒起来当作坑要多偏开的量；差不为 0 它就接着攒，所以稳下来时差只能是 0。它不经过模型，只要求“坑往哪边挪，团就往哪边去”。做法（`worldmodel/planner/closed_loop.py` 末尾“积分控制”；`drift` 一节里写了 `integral` 才起作用）：

1. **偏移量 c**：两个数（沿通道、横跨通道，微米）。每条任务开始时是（0, 0）。
2. **更新**：每次决策开始时，如果下面三条都成立——刚做完的动作是三对的长条坑（`drift.held` 里的候选）、当前路标管位置、团心离当前路标不超过 40 微米——就
   - n = 那个坑零线的法向（单位向量；长条的坑只在这个方向上拉得动团）；
   - c ← c + Ki ×（（团心 − 路标的位置）· n）× n，Ki = 0.5（配置里的 `drift.integral.gain`）。

   其余情况 c 不变：全关、一对的坑、圆坑、搬运之后都不累加。
3. **抗饱和**（不让 c 无限攒下去）：c 的长度不超过 40 微米，超过就缩回到 40。
4. **用**：候选 5–8 的零线过“路标的位置 − c”。这个点离团心超过 40 微米时，零线放在从团心朝它 40 微米处，不退回过团心。当前路标不管位置时照旧过团心（程序作者的理解：清单没有写这种情况，照第 66.2 节的“路标不管位置时照旧”）。
5. **搬运的候选不动**：提前量仍按“路标 − b × 步数”定。b 的更新和用处一都不动。

两处的 40 微米用的都是配置里现成的 `transport.ahead_um`。n 怎么来的：零线垂直于那一对喇叭的连线，所以连线方向就是法向；按需要求解时（排练）零线有严格的角度，法向取垂直于它的方向。c 和 b 一样由仿真器那一侧的 `simulate` 在出候选时算一次，写进 `OFFER.json` 的 `integral_um`，控制器照抄进 `HISTORY.json`，全程只有一处算。

**不变的。** 模型权重和公式层、18 个候选和候选号、`hazard_max`、成本、容差、搬运的两步结构、mix = 0.5；只在 model 这种控制器上做。

**顺带的一处：每条任务可以有自己的步数上限。** `tasks.goals` 的一个目标里写 `steps` 就用它，不写仍是 `tasks.move.steps`。这一轮只有逆着推力搬的任务写了 40。

**用户请核对的推理**（“设三对的长条坑偏开团心 d 时，团朝它走 g × d − s；那么稳下来时团在路标上、c = s ÷ g，不要求 g = 1。Ki = 0.5 时只要 0 < g < 1.6 就不会越荡越大；g = 1.2 时偏差每步缩到五成半左右”）。程序作者核对的结果：

- **推理是对的，三个数都算得出来。** 沿法向只看一个方向：记 e = 团心 − 路标，坑放在“路标 − c”，偏开团心 d = −c − e；一个动作以后 e′ = e + g × d + p（p = 推力一个动作带走的那一截，就是清单里的 s，方向相反），然后 c′ = c + Ki × e′。两个量（e、c）的线性递推，特征方程是 λ² −（2 − g ×（1 + Ki））λ +（1 − g）= 0。
  - 稳下来时 e = 0、c = p ÷ g：团在路标上，坑朝推力的上游偏开 s ÷ g，和 g 是不是 1 无关。
  - 不越荡越大的条件（两个根都在 ±1 以内）：0 < g < 4 ÷（2 + Ki）；Ki = 0.5 时正是 0 < g < 1.6（g = 1.6 时一个根是 −1，来回荡不衰减）。
  - g = 1.2 时两个根是 0.558 和 −0.358，偏差每个动作缩到五成半左右。
- **程序里实际累加的是沿法向的量，照这个量 g 是 0.92–0.97，不是 1.1–1.3。** 清单的 g、s 是按“团心 → 坑”的方向和偏开的整段距离 d 拟的（67.3，对上了）。长条的坑只沿法向拉团，坑偏开的方向和法向不一致时，这两种量法给的数不同。把第 66 节甲的三遍记录里三对的长条坑（连过团心的）全部投影到法向上再拟（67.3 的第二张表）：g = 0.92、0.96、0.97，p = 0.6、3.5、7.4 微米（0°、5°、10°；法向正对通道时），拟合优度 0.93–0.94。两种量法的 g 都在 0 到 1.6 之间，结论不变；照 g = 0.95 算，两个根是 0.47 和 0.11，比 g = 1.2 时收得还快；稳下来时坑要偏开 p ÷ g，5° 约 3.7 微米、10° 约 7.6 微米，离 40 微米的上限很远。
- **推理管不到的两件事**（要看闭环）：
  - 递推只在“连着用三对的长条坑”的那些决策里成立。控制器中间挑了全关、一对的坑、圆坑或者搬运时，c 不动，团却照样被推走；挑哪个候选是打分的事，c 管不了（和第 66.2 节末尾说 b 的那一条相同）。
  - 长条的坑沿零线的方向不拉团。推力在零线方向上的那个分量，这个坑拦不住；记录里团沿零线一个动作滑走的距离中位数 3–6 微米、最大 19–32 微米。c 只沿法向累加，所以它要靠前后几次决策换不同朝向的坑才能把两个方向都补上。

### 67.3 先做的不花钱的核对（离线，不跑仿真）

读第 66 节甲的三遍记录（`data/20261228_drift_tests/slope_{0,5,10}deg`）。程序是 `data/20261228_run_scripts/integral_hold/pull_readings.py`，数在 `data/20261228_integral_hold/PULL_READINGS_SECTION66.json`。

**照清单的算法**（保持用的候选里坑偏开团心不少于 5 微米的动作；纵 = 相机看到的位移在“团心 → 坑”方向上的分量，横 = 偏开的距离 d，拟一条直线 g × d − s）：

| | 0° | 5° | 10° |
|---|---|---|---|
| 三对的长条坑 | 1.12 × d − 8.6（21 次，相关 0.82） | 1.27 × d − 14.0（37 次，0.84） | 1.18 × d − 19.1（45 次，0.78） |
| 一对的长条坑 | 0.26 × d − 1.4（20 次） | −0.20 × d − 0.2（21 次） | 0.34 × d − 10.5（8 次） |
| 朝坑走的动作占比：三对 | 71 % | 78 % | 51 % |
| 朝坑走的动作占比：一对 | 80 % | 10 % | 12 % |

六条直线、六个占比和用户的数**全部相同**，所以往下跑了闭环。

**投影到零线的法向上**（程序作者加的；三对的长条坑的全部动作，连过团心的；纵 = 位移 · n，横 = 偏开的那一段 · n，拟“g × 横 + p ×（n 沿通道的分量）”）：

| | 0° | 5° | 10° |
|---|---|---|---|
| 三对的长条坑：动作数 | 28 | 40 | 47 |
| g（坑沿法向偏开 1 微米，团朝它走几微米） | 0.92 | 0.96 | 0.97 |
| p（零线横跨通道时，一个动作被推力带走多少微米） | 0.6 | 3.5 | 7.4 |
| 拟合优度 R² | 0.93 | 0.94 | 0.94 |
| 一对的长条坑：g，p | 0.20，−0.6 | 0.02，6.2 | 0.25，12.3 |

读法：三对的长条坑沿法向几乎是“坑偏开多少，团就走多少”（g 接近 1），推力一个动作只带走 3.5、7.4 微米（全关时是 9.4、19.6 微米）；一对的长条坑几乎不拉团（g 0.0–0.25），推力照样带走 6.2、12.3 微米。这和第 66.6 节的结论相同，也是改动一的依据。

### 67.4 三个闭环试验

**在哪跑的。** 租的机器（清单里写明可以用；显卡开关照旧；开始前报的估计是约 1 小时，低于“超过 2 小时先问”的线）。两条回归、试验一 72 条、试验二 36 条，共 110 条，12-28 13:15:03 开始、13:56:54 结束（机器上的时刻，UTC），用了 42 分钟；110 条都有结果，没有程序报错停下的。试验三 12 条，13:58:22 开始、14:03:28 结束，用了 5 分钟；9 条有结果，3 条被程序自己的一条检查拦停（见下）。合起来 47 分钟。机器在开始前是空的，跑完又是空的。

**两条回归：通过。** ① 配置里没有 `drift` 一节的那条任务（第 65.5 节的回归任务）用改过的程序重跑，5 次决策、10 步，和第 61 节那一遍的记录逐项相同；② 第 66 节甲的配置（有 `drift`，没有 `held`、`integral`；5° 稳住、起点 130055）重跑，19 次决策、20 步，和第 66 节的记录逐项相同（`data/20261228_integral_hold/regression/`、`regression_drift/` 的 `SAME_STEPS.json`；比的是每次挑的候选、每一步量到的状态、模型说的数、结束的方式）。新的配置项不写时，走的是原来的程序。另在笔记本上比了候选表：`held` 不写时 `fork_states.offered` 的输出和改之前逐字相同（36 种输入）。

**试验一：只加坡，再做一遍。**

芯片、芯片的 helmet、配方、模型、36 条任务都照第 66.5 节（稳住 20 步、顺着推力搬 200 微米、逆着推力搬 200 微米 × 4 个起点 × 0°、5°、10°），丙、丁各跑一遍，共 72 条。逆着推力搬的任务步数上限 40 步，其余 20 步。到位 = 团心离目标不超过 20 微米（只看位置，同第 65.5、66.5 节）；逆着推力搬的按第 20 步时的位置数（不到 20 步就结束的按结束时数）。

**过关线**（跑之前定）：丙、丁各自看；0°、5°、10° 各 12 条里到位不少于 11 条，没有出事。

| 坡度 | 做法 | 到位（12 条里） | 95 % Wilson 区间 | 稳住 | 顺着推力搬 | 逆着推力搬 | 出事 | 总步数 | 过线 |
|---|---|---|---|---|---|---|---|---|---|
| 0° | 第 65 节（不带 b） | 11 | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 178 | — |
| 0° | 第 66 节的甲 | 12 | 75.8–100 % | 4 / 4 | 4 / 4 | 4 / 4 | 0 | 167 | — |
| 0° | 丙 | **11** | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 167 | **过** |
| 0° | 丁 | **11** | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 141 | **过** |
| 5° | 第 65 节（不带 b） | 8 | 39.1–86.2 % | 0 / 4 | 4 / 4 | 4 / 4 | 0 | 202 | — |
| 5° | 第 66 节的甲 | 11 | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 178 | — |
| 5° | 丙 | **11** | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 174 | **过** |
| 5° | 丁 | **11** | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 144 | **过** |
| 10° | 第 65 节（不带 b） | 5 | 19.3–68.0 % | 0 / 4 | 2 / 4 | 3 / 4 | 0 | 212 | — |
| 10° | 第 66 节的甲 | 9 | 46.8–91.1 % | 2 / 4 | 4 / 4 | 3 / 4 | 0 | 185 | — |
| 10° | 丙 | **9** | 46.8–91.1 % | 2 / 4 | 4 / 4 | 3 / 4 | 0 | 205 | **没过** |
| 10° | 丁 | **11** | 64.6–98.5 % | 3 / 4 | 4 / 4 | 4 / 4 | 0 | 158 | **过** |

- **丁三个坡度都过线**（各到位 11 条，没有出事）。**丙 0°、5° 过线，10° 没过**（到位 9 条，和第 66 节的甲相同）。
- 各遍的 Wilson 区间互相重叠，按“成绩只按总数读”的规矩，丁和丙、甲之间在条数上只能记为分不清；这里说的“过、没过”只是对着跑之前定的线。分得清的是每一步的量（67.5）。
- 丙和甲的差别只在稳住的任务里：搬运的任务上，两种做法在挑到一对的坑以前每一步都相同（图 b、c、e、f 里蓝线和垫在下面的灰线重合），因为改动一只管一对的坑。
- 丙 10° 的总步数 205 里含逆着推力搬、走满 40 步的一条。

**试验二：平放的考试。**

第 60 节的 18 条考试任务（5 组），芯片的 helmet、配方，丙、丁各跑一遍，共 36 条。到位的定义同第 60 节（位置在 20 微米以内，形状在容差以内）。

**过关线**（跑之前定）：到位不少于 16 条，没有出事。

| 做法 | 到位（18 条里） | 95 % Wilson 区间 | 出事 | 总步数 | 过线 |
|---|---|---|---|---|---|
| 第 61 节（不带 b；参照） | 17 | 74.2–99.0 % | 0 | 212 | — |
| 第 66 节的甲 | 18 | 82.4–100 % | 0 | 185 | — |
| 丙 | **18** | 82.4–100 % | 0 | 177 | **过** |
| 丁 | **18** | 82.4–100 % | 0 | 126 | **过** |

两种做法都过线，都没有出局。

**试验三：排练。**

**条件**（跑之前定）：某一种做法在试验一的 5°、10° 都过线，并且它的试验二也过线；都满足用到位条数多的，一样多用丙。丁满足（5° 11 条、10° 11 条、考试 18 条）；丙不满足（10° 9 条）。所以用丁跑。

**内容**：新阵列（上下两圈 16 片）+ 按需要求解 + 斜 10° + 丁，试验一的 12 条任务（配置同第 66 节备好的排练，只多 `drift.held`、`drift.integral` 和逆着推力搬的 40 步）。

**过关线**（跑之前定）：到位不少于 10 条，没有出事。

| | 条数 | 说明 |
|---|---|---|
| 到位 | **9**（95 % Wilson 区间 46.8–91.1 %） | 跑完的 9 条全部到位：稳住 3 / 3，顺着推力搬 3 / 3，逆着推力搬 3 / 3（用了 9、11、13 步） |
| 出事（被甩、掉块超过容差、出视野） | 0 | |
| 被程序的检查拦停 | **3** | 起点 130063 稳住（走了 11 步时）、起点 130079 顺着推力搬（12 步时）、起点 130079 逆着推力搬（16 步时）；控制器读到下一份候选时报错停下，声场还没有开，团没有被甩也没有掉块 |
| 过线 | **没过**（9 条，线是 10 条） | |

拦停它们的是闭环里已有的一条检查（第 50 节定的，第 65.3 节说过）：控制器挑候选之前，对线形和搬运的候选在团心处查漩涡数，超过 0.05 就报错停下。三次的数是 0.051–0.064（67.6 有表）。被拦停时三条任务的团心离目标 22、16、31 微米（第二条位置已经在 20 微米以内，形状还没到容差里，控制器还没有判它到位）。这 3 条没有结果，不能算到位，也不能算没到位；照线读，9 条不够 10 条，**试验三没过**。

### 67.5 只报告、不设线的

**稳住的任务：团离目标最远到过多少、结束时多少、多少步在 20 微米以内**（每格四条任务，起点 130055、130063、130071、130079 的次序；“最远 / 结束”是微米）：

| 坡度 | 做法 | 最远 / 结束（四条） | 20 微米以内的步数（80 步里） | 占比 |
|---|---|---|---|---|
| 0° | 丙 | 15 / 15，35 / 10，26 / 26，2 / 1 | 75 | 94 % |
| 0° | 丁 | 15 / 15，30 / 23，18 / 17，4 / 4 | 75 | 94 % |
| 5° | 丙 | 29 / 16，42 / 26，21 / 9，24 / 6 | 66 | 82 % |
| 5° | 丁 | 29 / 16，42 / 29，23 / 1，24 / 14 | 67 | 84 % |
| 10° | 丙 | 31 / 8，48 / 23，43 / 43，26 / 10 | 44 | 55 % |
| 10° | 丁 | 26 / 15，39 / 29，30 / 15，28 / 4 | 48 | 60 % |
| 10°，排练（新阵列，丁；跑完的三条：130055、130071、130079） | | 22 / 19，30 / 14，29 / 7 | 48（60 步里） | 80 % |

参照：不带 b 的一遍是 94 %、66 %、39 %（0°、5°、10°），第 66 节的甲是 95 %、72 %、59 %。5° 时丙、丁比甲多十个百分点；10° 时三种做法都在 55–60 %，没有拉开。

**没到位的任务，结束时的偏差**（团心 − 目标；沿通道、横跨通道，微米；沿通道为正 = 顺着推力的方向）：

| 坡度 | 做法 | 任务 | 沿通道 | 横跨通道 |
|---|---|---|---|---|
| 0° | 丙 | 130071 稳住 | −23.2 | 11.9 |
| 0° | 丁 | 130063 稳住 | −22.2 | −6.9 |
| 5° | 丙 | 130063 稳住 | −13.9 | −22.5 |
| 5° | 丁 | 130063 稳住 | 28.0 | −6.0 |
| 10° | 丙 | 130063 稳住 | 22.7 | −0.6 |
| 10° | 丙 | 130071 稳住 | 31.2 | 29.0 |
| 10° | 丙 | 130063 逆着推力搬 | 第 20 步 69.7，第 40 步 33.0 | 第 20 步 −42.5，第 40 步 −21.8 |
| 10° | 丁 | 130063 稳住 | 28.9 | 2.9 |

丁没到位的三条都是起点 130063 稳住的那一条，5°、10° 时都是被推力带到下游 28–29 微米。照“不为单条任务的失败改任何东西”，只记在这里。

**丁里的偏移量 c**（每次决策的值在各条任务 `HISTORY.json` 的 `integral_um`，图 j）：

| | 0° | 5° | 10° | 考试 | 排练 |
|---|---|---|---|---|---|
| 顶到 40 微米的次数 | 0 | 0 | 0 | 0 | 0 |
| c 的长度最大到过（微米） | 16.4 | 10.1 | 18.8 | 17.6 | 15.1 |
| 稳住的四条：c 累加了几次 | 0、8、6、5 | 5、4、14、11 | 5、10、14、12 | — | 6、—、12、8 |
| 稳住的四条：结束时 c 沿通道的分量（微米） | 0、−3.6、−0.7、0.9 | 0.3、1.1、2.4、4.6 | 0.9、10.7、2.7、10.2 | — | 8.6、—、12.3、3.8 |
| 稳住的四条：最后 4 次决策里 c 的变化不超过 2 微米的 | 4 条 | 4 条 | 3 条 | — | 1 条（三条里） |
| 照这一轮量到的 p ÷ g 估的稳下来的值（微米） | 0 | 3.6 | 5.8 | — | — |

c 从来没有顶到上限。累加了十次以上的几条，c 沿通道的分量停在 2.4、4.6（5°）和 2.7、10.2、10.7（10°）；累加不到六次的几条停在 0–1 微米——这些任务里控制器大多数决策挑的不是横跨通道的那个三对的长条坑（67.2 末尾“推理管不到的”第一条）。10° 时 c 从第 13–14 次决策起才不再变，20 步的任务已经快结束了。

**漂移量 b**（图 k）：结束时 b 沿通道的分量，各条任务的平均——丙 −1.5、4.5、9.1 微米/步（0°、5°、10°），丁 −0.4、6.0、10.5，排练 11.7。“最后 4 次决策里变化不超过 2 微米/步”的任务数：

| | 5°：稳住的四条 | 5°：全部 | 10°：稳住的四条 | 10°：全部 |
|---|---|---|---|---|
| 第 66 节的甲 | 1 | 3 / 12 | 1 | 2 / 11 |
| 丙 | 1 | 3 / 12 | 2 | 3 / 11 |
| 丁 | 3 | 9 / 12 | 0 | 1 / 12 |

5° 时丁的 b 比上一轮稳；10° 时没有稳，三种做法都一样。排练里 b 在有记录的 7 条里 6 条是稳的。

**每一步挑了哪个候选**（次数；全部任务合起来）：

| | 一对的坑（0–4） | 三对的长条坑（5–8） | 其中摆在 40 微米上限的 | 搬运（23–26） | 全关 |
|---|---|---|---|---|---|
| 0°：丙 / 丁 | 36 / 41 | 26 / 57 | 0 / 28 | 43 / 13 | 19 / 17 |
| 5°：丙 / 丁 | 15 / 11 | 49 / 72 | 0 / 22 | 47 / 24 | 16 / 13 |
| 10°：丙 / 丁 | 8 / 10 | 52 / 86 | 0 / 30 | 69 / 28 | 7 / 6 |
| 考试：丙 / 丁 | 2 / 15 | 33 / 67 | 0 / 47 | 71 / 22 | 0 / 0 |
| 排练：丁 | 1 | 55 | 22 | 27 | 4 |

一对的坑在有坡时还被挑中：丙 15 次（5°）、8 次（10°），丁 11、10 次；第 66 节的甲是 30、13 次。它们现在一律过团心，可是照样拉不住团：这一轮过团心的一对的长条坑，一个动作团被推力带走 6.9、15.3 微米（丙，5°、10°）和 8.9、20.7 微米（丁），和全关时的 9.4、19.6 微米差不多。三对的圆坑（候选 9）和偏开 40 微米的圆坑（10–13）照旧一次也没有被挑中。

**逆着推力搬**（每格四条任务，起点的次序同上）：

| 坡度 | 做法 | 第 20 步时到位 | 第 40 步时到位 | 用了几步 | 做了几个搬运动作 | 每个搬运动作朝目标净走（微米） |
|---|---|---|---|---|---|---|
| 0° | 丙 | 4 | 4 | 14、11、11、10 | 7、5、5、4 | 27.9、44.0、39.5、42.5 |
| 0° | 丁 | 4 | 4 | 5、5、14、7 | 0、0、4、0 | —、—、28.3、— |
| 5° | 丙 | 4 | 4 | 13、16、15、15 | 6、8、6、7 | 35.2、25.9、30.5、29.2 |
| 5° | 丁 | 4 | 4 | 5、7、8、9 | 0、0、2、1 | —、—、37.5、36.9 |
| 10° | 丙 | 3 | 3 | 20、40（没到）、15、17 | 10、20、6、7 | 18.7、8.4、27.6、24.2 |
| 10° | 丁 | 4 | 4 | 8、8、8、11 | 1、0、1、1 | 44.0、—、29.7、23.3 |
| 10°，排练（丁；130055、130063、130071） | | 3 | 3 | 9、11、13 | 1、1、1 | 8.2、−6.9、13.8 |

- 丙 10° 没到的那一条（起点 130063）就是用户在 67.1 里引的那一条：放到 40 步也没有到——做了 20 个搬运动作，每个净走 8.4 微米，第 40 步时还差 33 微米（沿通道）和 22 微米（横跨）。所以它不是“20 步不够”，是这条路上搬运动作顶不住 10° 的推力。
- 丁逆着推力搬用的不是搬运动作：四条里搬运动作只做了 0–2 个，团主要是被“摆在朝路标 40 微米处的三对的长条坑”一步一步带过去的（上一张表里“摆在 40 微米上限的”）。这是做法第 4 条“不退回过团心”带出来的（67.6 第三条）。
- 排练里（新阵列，10°）搬运动作几乎搬不动：三个搬运动作净走 8、−7、14 微米。

**这一轮三对的长条坑的 g 和 s**（算法同 67.3；`data/20261228_integral_hold/PULL_READINGS.json`，图 l）：

| | 丙 0° | 丙 5° | 丙 10° | 丁 0° | 丁 5° | 丁 10° |
|---|---|---|---|---|---|---|
| 照清单的算法：g × d − s | 1.01 × d − 6.9 | 1.02 × d − 10.1 | 1.32 × d − 21.9 | 1.31 × d − 13.7 | 1.17 × d − 11.9 | 1.18 × d − 15.7 |
| 动作数，相关系数 | 18，0.76 | 44，0.66 | 51，0.80 | 45，0.94 | 69，0.85 | 85，0.84 |
| 朝坑走的动作占比 | 89 % | 75 % | 59 % | 89 % | 80 % | 81 % |
| 沿法向：g | 0.96 | 0.91 | 0.94 | 1.00 | 1.02 | 0.93 |
| 沿法向：p（微米） | 1.2 | 1.6 | 6.1 | −0.1 | 3.7 | 5.4 |
| 沿法向：动作数，R² | 26，0.96 | 49，0.93 | 52，0.96 | 57，0.98 | 72，0.97 | 86，0.96 |

两种量法的 g 都在 0 到 1.6 之间，和 67.2 核对的推理不矛盾；沿法向的 g 仍是 0.9–1.0，“坑偏开多少，团就走多少”这件事在偏开 40 微米时也成立（图 l 两端的点）。

**预测落在第 59 节范围里的次数**（同第 66.5 节的算法；“加 b”= 模型说的位置加上当时的 b × 步数）：

| | 动作数 | 不加 b | 加 b |
|---|---|---|---|
| 0°：丙 / 丁 | 124 / 128 | 110 / 101 | 108 / 106 |
| 5°：丙 / 丁 | 127 / 120 | 80 / 68 | 104 / 91 |
| 10°：丙 / 丁 | 136 / 130 | 44 / 37 | 97 / 77 |
| 考试：丙 / 丁（参照：第 61 节 119 次里 102 次） | 106 / 104 | 87 / 82 | 87 / 78 |
| 排练：丁 | 87 | 13 | 76 |

b 的用处一照旧管用（10° 时从三成拉回到六七成）。排练里模型自己的预测 87 次只有 13 次在范围里（保持的动作 56 次里 4 次），加 b 以后 76 次——新阵列加上 10° 的坡，模型离了 b 几乎每一步都说不准。

### 67.6 照事先说好的读法；卡在哪

**读法。** 清单事先说好了四种情况。这一轮是：试验二两种做法都过线，都没有出局；丙在试验一的 10° 没过，不满足试验三的条件；丁满足条件、试验三没过 → 清单里的最后一种：“试验三不过而前面过：说明是新阵列和坡合在一起的问题。报差在哪，等我定。”下面第一条就是“差在哪”。什么都没有改，也没有换一种设置再跑；“有坡时的默认”要试验三过线才定，这一轮没有定。

**一、排练差在哪：按需要求解在一部分零线方向上解出来的坑带漩涡，被闭环自己的检查拦停。不是团被推走了，也不是积分控制算错了。**

漩涡数（第 65.3 节）：0 = 干净的一条长条坑，1 = 圆坑；闭环的控制器在挑候选之前，对长条坑和搬运的候选在团心处查这个数，超过 0.05 就报错停下（第 50 节定的：大团在带漩涡的声阱里会被甩出去）。排练里拦停的三次：

| 任务 | 停在 | 团心（横跨、沿通道，微米） | 团的长轴朝哪 | 过线的候选（零线的方向，漩涡数） |
|---|---|---|---|---|
| 起点 130063，稳住 | 走了 11 步 | −34，10 | −19.3° | 候选 3（115.7°，0.063） |
| 起点 130079，顺着推力搬 | 走了 12 步 | −17，210 | −13.9° | 候选 0（166.1°，0.058）、候选 1（31.1°，0.051）、候选 6（31.1°，0.053） |
| 起点 130079，逆着推力搬 | 走了 16 步 | 10，−197 | 30.6° | 候选 3（165.6°，0.064） |

候选 0–3 是过团心的一对的长条坑，候选 6 是偏开团心 25 微米的三对的长条坑；零线的方向 = 团的长轴加 45° 的整数倍。

程序作者在笔记本上把这三次决策离线复算了一遍（不跑仿真、不跑模型，不改任何设置；照第 65.3 节出表的同一套调用把坑解出来，在对准平面上量漩涡数；`data/20261228_run_scripts/integral_hold/swirl_scan.py`，数在 `data/20261228_integral_hold/SWIRL_SCAN.json`）：

- **复算对得上。** 三次决策上长条坑的 24 个候选，重算的漩涡数和闭环当时记下的最多差 0.0002。所以拦停不是偶然的数值抖动，同样的输入每次都是这个数。
- **不是位置和高度的事。** 把团的高度从当时的 27.5–32.7 微米换成第 65 节查的 33.5 微米，过线的那 5 个候选还是 0.060–0.074。
- **是零线方向的事。** 同样的位置，把零线换成最近的 45° 的整数倍，24 个候选都落到 0.006–0.009。
- **和求解迭代的轮数有关。** 同样的位置和方向，轮数取 0、10、20 时 24 个候选最大只有 0.002；50 轮（第 65 节定下来的）最大 0.064；100 轮最大 0.133。

再把方向和位置扫了一遍：零线 0°–175° 每 5° 一个（36 个方向）× 8 个位置（对准点上，沿通道 ±200、100、300 微米，和三次拦停附近的几处），共 288 个坑：

| | 50 轮（第 65 节定下来的） | 20 轮 |
|---|---|---|
| 坑底正下方漩涡数过线（0.05）的 | 16 个（5.6 %），最大 0.079 | 0 个，最大 0.013 |
| 离坑底 40 微米的一圈上过线的（三对的长条坑偏开时团心就在这一圈上） | 21 个（7.3 %），最大 0.084 | 0 个，最大 0.014 |
| 零线正在 45° 的整数倍上（第 65 节查的四个方向）：最大 | 0.014（坑底），0.016（一圈） | 0.013，0.014 |
| 零线离 45° 的整数倍 5°、10°：最大 | 0.032（坑底），0.039（一圈） | 0.010，0.012 |
| 零线离 45° 的整数倍 15°、20°：过线的 | 128 个里 16 个（坑底）、21 个（一圈） | 0 个 |
| 能做到的最大陡度 | 3.77–3.92 | 3.75–3.90（比 50 轮低 0–2.2 %，中位数 0.7 %） |

过线的全在零线离 45° 的整数倍 15°、20° 的方向上，10° 以内没有一个过线；三次拦停时零线离 45° 的整数倍 19.3°、13.9°、14.4°。

**为什么第 65 节没有撞上。** 两处：

1. 第 65.3 节定轮数时扫的是 4 个位置 × 4 个零线方向（0°、45°、90°、135°），量到 50 轮时一圈上最大 0.016，“是线的三分之一”，于是取了 50。这四个方向正好都是阵列的对称方向（8 重对称，每 45° 重复一次），漩涡数最小；斜着的方向当时没有查。**这是第 65 节的一个前提和数据对不上**：那句“50 轮时漩涡数是线的三分之一”只在查过的四个方向上成立。照 12-20 的规矩（前提和数据对不上：先停下，报数，给方案），程序作者没有自己改轮数。
2. 第 65.6 节平放的考试（新阵列 + 按需要求解，18 条，141 次决策）里，团的朝向一直贴着这几个方向：零线离 45° 的整数倍中位数 2.5°，10° 以上的 14 次，15° 以上的一次也没有（最大 13.9°）。排练里（120 次有记录的决策）中位数 5.0°，10° 以上的 30 次（25 %），15° 以上的 9 次，最大 22.1°——团转得更开，零线才落到带漩涡的方向上。团为什么转得更开，程序作者没有查；程序作者的猜测是有坡时要连着用长条坑顶住推力，团的长轴跟着被压得转了方向。

所以“新阵列和坡合在一起”的问题落在一处：新阵列上求解的轮数取 50，在斜着的零线方向上不满足“漩涡数在线以内”；平放时团不往那些方向转，没有露出来，有坡以后露出来了。图：`figures/20261228_integral_hold/fig_swirl_scan.png`（a 漩涡数对零线的方向，8 个位置各一条线，黑 = 50 轮、蓝 = 20 轮，点线 = 检查线，灰的竖线 = 第 65 节查的四个方向，橙点 = 三次拦停时长条坑的各个候选；b 两遍闭环里每次决策时零线离 45° 的整数倍多少度，灰 = 第 65 节平放的考试、橙 = 排练，三角 = 拦停的三次，浅色的一段 = a 里过线的方向；c 能做到的最大陡度，20 轮对 50 轮）。

**排练里跑完的 9 条说明了什么**（67.5 的各张表里“排练”那几行）：9 条全部到位，没有出事；稳住的三条 80 % 的步数在 20 微米以内（芯片的 helmet 上 10° 是 60 %）；逆着推力搬的三条用了 9–13 步；b 在有记录的 7 条里 6 条是稳的，停在每步 11.7 微米左右。模型自己的预测 87 次只有 13 次落在范围里，加 b 以后 76 次。被拦停的 3 条在拦停之前也没有出事。程序作者的判断：除了漩涡数这一处，排练里没有看到别的拦路的东西；但 3 条没有跑完，这句话只对跑完的 9 条和那 3 条的前 11–16 步成立。

**二、丙卡在哪：10° 时和第 66 节的甲一样，到位 9 条。** 一对的坑改成过团心以后不再把团拉出去，可是它们本来就拉不住团（67.5：过团心的一对的长条坑，一个动作团照样被推力带走 6.9、15.3 微米）；稳住的任务 5° 时好了一些（82 % 对甲的 72 %），10° 时没有（55 % 对 59 %）。逆着推力搬的起点 130063 那一条放到 40 步也没有到。只做改动一，10° 过不了线。

**三、丁为什么过了线：主要靠“坑摆在朝路标 40 微米处、不退回过团心”这一条，偏移量 c 只在少数任务里攒到了该有的值。**

- 路标离得远时，丁的三对的长条坑就摆在朝路标 40 微米处，团一步被带过去三四十微米——它成了一种一步的搬运。10° 时三对的长条坑被挑中的 86 次里有 30 次摆在这个上限上（5° 是 72 次里 22 次，考试是 67 次里 47 次）。逆着推力搬因此只用 8–11 步、搬运动作只做 0–1 个（丙是 15–40 步、6–20 个搬运动作）；总步数也少了（0°、5°、10° 是 141、144、158 步，丙是 167、174、205 步；考试 126 步对 177 步）。这是清单做法第 4 条写明的规则带出来的，没有出事；程序作者只是指出：丁比丙多到位的那几条（10° 逆着推力搬的 1 条、稳住的 1 条）里，起作用的主要是这一条，不是“把差一点一点攒起来”。
- c 攒到该有的值要十次以上的累加（67.5）；20 步的稳住任务里，5° 四条有两条、10° 四条有三条累加到了十次。
- 稳住的任务第一次决策挑的总是“全关”（b 的初值是 0，全关的预测位置就是团心，成本最低）：团先漂走 5–16 微米（5°）、10–33 微米（10°），以后才开始往回拉。丙、丁都是这样。
- 有的任务里看得到这样一段：连着用横跨通道的那个三对的长条坑时，团沿通道的偏差压在 8 微米以内、c 也在往上攒；可是团沿着零线（横跨通道）慢慢滑开，滑到 20 微米上下控制器就换别的候选，c 的累加又断了（67.2 末尾“推理管不到的”第二条，闭环里确实出现了）。
- 所以 10° 时“稳住”仍然只有 60 % 的步数在 20 微米以内，和丙（55 %）、甲（59 %）没有拉开。过关线数的是任务结束时在不在圈里，丁 10° 稳住的 4 条里结束时有 3 条在圈里。
- 起点 130063 稳住的那一条，丁在 0°、5°、10° 都没到位，排练里被拦停的也有它。只记在这里。

**四、10° 的线（用户说看这一轮再定）。** 这一轮的读数：丁在 10° 用和 5° 同一条线（12 条里 11 条，没有出事）过了；丙和甲没过（9 条）。逆着推力搬的步数上限放到 40 步，没有改变任何一种做法的条数——丙没到的那一条第 40 步时仍然没到，丁的四条都在 11 步以内到了。

### 67.7 方案（只写，没有造数据，没有训练）：让模型懂坡

**背景。** b、c 都是在模型外面补。根子是模型没见过推力（全部训练样本都是平放的），也很少见过偏开团心的一对的坑（第 66.6 节：130 微米一档上“一对的圆坑偏开 20 微米以上”只有 6 个样本）。用户打算下一轮让模型自己学会，先看方案和代价。下面五问照清单的次序答；每一问先给程序作者的建议，再说理由。要用户定的地方集中列在最后。

**（1）给模型加什么输入来表示推力。**

建议：就用用户说的那个量——**“不开声场时这个团每步漂多少”**（沿通道、横跨通道两个数，微米/步），下面叫**自由漂移**。三件事要定：

- **这个数从哪来：量出来，不从坡度算。** 清单里说“仿真里由坡度直接算”。程序作者的建议是仿真里也照真机的办法量：每个（起点，坡度）先跑一条“全关”的分叉，团每步漂多少就是这个（起点，坡度）下所有样本的输入。理由：同一个坡度下不同的团漂得不一样（第 65.5、66 节的四个 130 微米的团：5° 时 8.2–10.2 微米/步，10° 时 16.4–17.5），从坡度算还要用到仿真器里团的浮力和阻力，那是真机上拿不到的量；量出来的数在仿真、真机上是同一个定义，以后血管里有慢的背景水流时也照样能用。代价是每个（起点，坡度）多一条全关的分叉。平放的旧样本这个输入全是 0。
- **放在哪：不放公式层，放在“每个团的记录”那一层的输入里，紧挨着“上一步挪了多少”。** 公式层没有可训练的数，只管把旋钮算成声场；推力不是声场。模型里把“这个团的状态、读旋钮的结果、公式层给的声场数”拼在一起的地方是每个团的记录（`worldmodel/model/net.py` 的 `note`），“坑有多硬”和“推力多大”要在这里合起来才说得出“团停在哪”。“上一步挪了多少”已经是这一层的输入（2 个数，除以 10 微米），自由漂移和它是同一种量、同一个单位，照它的样子接：多 2 个数，第一层从 149 个输入变成 151 个。现在通道壁修正的强弱是接在“读旋钮”那一小块的（一条运行一个数），程序作者没有照它接，是因为那里的数对所有团都一样，而自由漂移以后可以每个团各给各的。
- **闭环里怎么得到：开头关一步声量一次，以后每次挑到“全关”就更新。** 清单说可以由 b 或 c 估。程序作者不建议用 b：b 里混着模型对偏开的坑说不准的那部分（第 66.2 节），c 只在三对的长条坑稳住以后才是推力的量。关一步声最干净，代价是任务开头多一步、团先漂走 10–20 微米（5°、10° 时）。稳住的任务里控制器第一步本来就常挑“全关”（b 初值是 0 时全关的预测位置就是团心）。b 可以留着当“模型学完以后还剩多少没算到”的读数。

形状小网络这一步先不加这个输入。依据（这一轮顺手量的，只读已有记录）：模型说的形状变化和实际的差，中位数平放 0.026–0.029，5° 时 0.029–0.034，10° 时 0.038–0.041（九成分位 0.066 → 0.081–0.087 → 0.086–0.090）；有变差，但比位置的问题小得多，任务的形状容差是 0.10–0.15。训完以后把这个数重量一遍，仍然明显偏大再加。

横跨通道的那个数这一轮没有数据可学：仿真器的 `simulation.tilt_deg` 只会把芯片沿通道斜过来。两个数都留着（和 b 的写法一致），横的那个在全部样本里是 0，等于没训；要让它也管用，得先给仿真器加“侧着斜”的开关，这一份方案里不做。

**（2）要补哪些数据。**

照第 48、51、53 节的办法做**读档分叉**（从一个起点的存档出发，同一个状态下试不同的动作），不用闭环收。每条分叉 6 步，每一步坑都重新相对团心摆。坡度用任务自带的改动（`run_changes`）加，不用新造起点。

| 用在哪 | 起点 | 坡度 | 每个（起点，坡度）的分叉 | 分叉数 | 步数 |
|---|---|---|---|---|---|
| 训练：大团上的坡 | 12 个进训练的 130 微米起点（圆 6、长 6） | 每个起点 4 个：正、负各 2 个，从 2.5°、5°、7.5°、10°、12.5° 里轮着取 | 43 条：全关 1；候选 0–9 过团心 10；候选 0–9 沿通道往上游、往下游各偏开一次 20（偏开 10、20、30、40 微米轮着取）；一对的圆坑横着偏开 4；搬运 23–26 × 提前量 20、40 微米 8 | 2 064 | 12 384 |
| 训练：平放时偏开的坑 | 同上 12 个 | 0° | 24 条：上面偏开的那两组 | 288 | 1 728 |
| 训练：小一些的团 | 第 48 节 96 个起点里取 24 个（各档都有） | 每个起点 2 个：正、负各 1 个 | 25 条：全关 1，候选 0–9 过团心 10，偏开 10，搬运 4 | 1 200 | 7 200 |
| 只用来检验，不进训练 | 4 个考试用的起点 | 5°、10° | 43 条，同第一行 | 344 | 2 064 |

合起来训练样本从 132 551 行加到约 153 900 行，其中带坡的约 19 600 行，占 12.7 %。

几点说明：

- **坡度取正也取负**（负 = 推力沿通道往后）：让模型从输入的正负号学方向，而不是记住“总是往前漂”。12.5° 比路线上最陡的 9.8° 多留一截。
- **一对的坑、偏开的坑专门覆盖**：第 66.6 节卡住的两处（一对的长条坑拉不住团而模型以为拉得住；一对的圆坑偏开以后把团拉出去一两倍远）都在表里，平放、带坡各一份。
- **4 个考试用的起点照旧一条不进训练**，只做检验。

**（3）怎么训。**

建议：**从默认模型接着训**，照第 12 轮的那套做法（整个基础模型都放开，12 轮，学习率取三分之一，分裂 10 % 的容差照旧；形状小网络和档次头在合并后的数据上重训；三个种子），只多一处——新加的 2 个输入在第一层对应的那两列权重从 0 开始。这样接着训之前的模型和默认模型逐位相同（不管输入的自由漂移是多少），平放时的表现是从“完全一样”出发往外走的。

没有建议从头训的理由：从头训（第一块 35 轮，加后面三块各 12 轮）在租的机器上要 7–10 小时，而且全部闸门、误差范围都要重来，平放的成绩也可能跟着变。把它留作事先说好的退路：下面第（4）问的头一项检验（在训练过的带坡样本上说不说得出漂移）不过，就说明“接着训学不进去”，那时报数、问用户要不要从头训，不自己换。

**（4）训完要重过哪些检验；怎么判断“这回盲区真补上了”；和第 12 轮有什么不同。**

要重过的（都是已有的检验，过关线不改）：

- 过闸的四条判据（第 52、53 节的 1-1 到 1-4：认得危险、把握不偏高偏低、搬运头一步的方向和长度、形状不变差）。租的机器上 `unit criteria` 的“浮点异常”还在，照第 12 轮在笔记本上算（87 秒）。
- 误差范围重标（第 59 节：换了模型要重标）。
- 平放的考试 18 条（到位不少于 16 条，没有出事）。
- 这一节的试验一 36 条。

判断“盲区真补上了”，建议跑之前定四条线（数请用户定，下面是程序作者的建议）：

| | 量什么 | 建议的线 | 现在的数 |
|---|---|---|---|
| 一 | **训练过的**带坡样本上：模型说的沿通道位移对实际位移拟直线的斜率，四种坑（一对、三对 × 长条、圆）和全关各算各的 | 每一种不低于 0.8 | 第 12 轮在训练过的样本上只有 0.1（0.0015 对 0.0136） |
| 二 | **没见过的** 4 个考试起点的带坡分叉上：同一个斜率；位置预测落在重标后的范围里的比例（不带 b） | 斜率每一种不低于 0.8；比例 5°、10° 都不低于 80 % | 第 65.5 节不带 b 的那一遍：平放 91 %（127 次里 116 次），5° 是 78 %（121 次里 94 次），10° 是 48 %（120 次里 57 次） |
| 三 | 试验一 36 条，**不带 b、不带 c**，只把量到的自由漂移交给模型 | 0°、5°、10° 各不少于 11 条，没有出事 | 不带 b：11、8、5 条（第 65.5 节） |
| 四 | 平放不变差：四条判据、考试 | 判据都过；考试不少于 16 条，没有出事 | 都过；17–18 条 |

第一条线先看。它不过就是“没学进去”，后面三条不用看；它过了第二条不过，是“学进去了但换个团不会”。两种情况的下一步不一样，所以分开设线。

**和第 12 轮有什么不同**（第 12 轮补了数据，偏离中心的漂移没有补上）：

1. **这回缺的是一个输入，上回缺的不是。** 坡上的漂移，模型现在的输入里完全没有线索：同一个团、同一组旋钮，平放和斜放结果不同，只加数据不加输入是学不会的，加了输入以后答案才是确定的。第 12 轮那件事（离开芯片中心强拉长把团往外推）原则上能从公式层给的声场数里读出来，是“读得出来但没学进去”。
2. **效应大。** 坡上不开声场每步漂 9.4、19.6 微米（5°、10°），比模型一步的位置误差（中位数 7 微米）大；第 12 轮那件事每步约 3 微米，淹在误差里。
3. **样本占的份量大。** 带坡的占 12.7 %；第 12 轮相关的 186 步只占 0.13 %。
4. **数据是按格子配的，不是闭环里碰到什么收什么。** 每个（起点，坡度）下各种坑、偏开的方向和距离都排到了；第 12 轮是 480 条闭环任务，相关的步数靠碰。
5. **先定了“学没学进去”的线和没过时的退路。** 第 12 轮是事后才量出“训练过的样本上也只说出一成”的。

程序作者说不准的地方，照实写：

- 新加的两列从 0 开始、学习率又只有三分之一，12 轮够不够把它学起来，没有试过。第一条线就是为它设的。
- 一对的长条坑偏开时模型说不准，是样本少还是别的原因，第 66 节没有往下查。如果是别的原因（比如公式层给的数里，一对和三对的坑除了强弱差得不多），补数据也不一定补得上，第二条线里“一对的长条坑”那一项会露出来。

**（5）在租的机器上各要多久**（程序作者的估算，按以前量到的速度推的；没有为这份方案另做计时）。

| 步骤 | 估计 | 依据 |
|---|---|---|
| 先试 24 条分叉，量真实的速度 | 约 10 分钟 | 第 12 轮先试的 24 条任务 8 分钟 |
| 大团的分叉 2 696 条（训练 2 352 + 检验 344），16 176 步 | 不超过 6 小时 | 第 62 节闭环收数据 15.4 秒一步、12 条同时算；分叉不用每一步重启两个程序，应当更快，没有量过 |
| 小一些的团的分叉 1 200 条 | 约 1 小时 | 第 48 节 1 353 条分叉 71 分钟 |
| 合样本 + 接着训三个种子 + 形状小网络、档次头 | 约 1.5 小时 | 第 12 轮 1 小时 22 分（139 062 行） |
| 四条判据、误差范围重标 | 笔记本上几分钟 + 机器上约 15 分钟 | 第 12 轮 |
| 闭环：考试 18 条 + 试验一 36 条 | 约 30–40 分钟 | 这一轮和第 66 节的速度 |
| 合计 | 约 9–10 小时 | 试跑以后按量到的速度重估，超出再问 |
| 退路：从头训 | 另加 7–10 小时 | 第 52 节从头训 60 轮每个种子 4.3–5.3 小时，现在的配置是 35 轮 |

数据是大头。想省的话，把第一行每个起点的坡度从 4 个减到 2 个：大团的分叉减到 1 664 条（约 3.6 小时），带坡的样本占比降到 9 % 左右。

**这份方案里要用户定的：** ① 输入用“量出来的自由漂移”、接在每个团的记录那一层，行不行；闭环里用“关一步声”来量行不行；② 数据做整份还是减半；③ 接着训（附退路）行不行；④ 四条线的数；⑤ 横跨通道的那个数要不要先给仿真器加“侧着斜”再补（这份方案没有包括）。

### 67.8 程序、配置、文件；核对过的；没有运行的；同步；等用户定的

**程序。**

- `worldmodel/planner/fork_states.py`：`candidates`、`offered` 多一个可以不给的 `held`——保持用的候选里哪几个号照 `held_at` 摆，其余过团心；不给时 0–9 都照 `held_at`（第 66 节的做法）。
- `worldmodel/planner/closed_loop.py`：闭环配置的 `drift` 一节多两项可以不写的——`held`（改动一）、`integral`（改动二：`integral_now` 算偏移量 c，`zero_line_normal` 取零线的法向，`held_at` 多一种“超过 40 微米时放在 40 微米处”的摆法）；`simulate` 出候选时算 c，写进 `OFFER.json` 的 `integral_um`，`control` 照抄进 `HISTORY.json`。`tasks.goals` 的一个目标里可以写自己的步数上限 `steps`。都不写时走原来的程序（两条回归每一步相同）。
- `worldmodel/planner/pits.py`：只是开头的说明里“轮数取 50”那一段补上了这一轮量到的数（67.6），程序一个字没有改；机器上还是原来的那一份。
- `worldmodel/figures/integral_hold.py`（新）：两张图。
- `data/20261228_run_scripts/integral_hold/`：离线核对（`pull_readings.py`）、做配置（`make_configs.py`）、在机器上跑（`run.sh`）、出表（`report.py`）、排练里被拦停的决策的离线复算（`swirl_scan.py`）五个脚本和一页说明（`README.txt`）。命令在第 4 节。

**配置。** `configs/vessel_rig.json` 多一块 `hold_tests`（67.1 的答复、两种做法、三个试验的条数和过关线），别的没有动——求解的轮数（`traps.solve.rounds` = 50）、漩涡数的检查线都是原来的。18 份闭环配置 `configs/closed_loop_drift_{lines,integral}_*.json`（试验一 6 份、试验二 10 份、试验三 2 份；从第 66 节相应的配置复制，只多 `drift.held`、丁再多 `drift.integral`，逆着推力搬的目标多 `steps: 40`；每份开头的 `purpose` 里写着）。默认模型和各份默认配置没有动。

**数据**（`data/20261228_integral_hold/`，新文件夹；第 64、65、66 节的记录和数据没有改）：`PULL_READINGS_SECTION66.json`（离线核对）、`regression/`、`regression_drift/`、`lines/`（丙）和 `integral/`（丁）各有 `slope_0deg/`、`slope_5deg/`、`slope_10deg/`、`exam/<组>/`，丁另有 `rehearsal/`（每条任务一个文件夹）；汇总 `HOLD_TESTS.json`、这一轮的 `PULL_READINGS.json`、离线复算 `SWIRL_SCAN.json`；`run.log`（开头记着机器上跑的每个程序文件的 md5）、`report.log`、`swirl_scan.log`。日志里机器的账户名换成了 `<user>`。4 个考试起点这一节的记录不进训练。

**图。**

- `figures/20261228_integral_hold/fig_integral_hold.png`：四种做法的颜色——浅灰 = 第 65 节不记漂移量的那一遍，深灰 = 第 66 节的甲，蓝 = 丙，橙 = 丁。a–f 试验一里团心沿通道相对目标的位置对走了几步（上一行 5°、下一行 10°；稳住、顺着推力搬、逆着推力搬各一格；灰带 = 目标两侧 20 微米；线的末端实心 = 结束时在圈里，空心 = 不在；逆着推力搬的一格画到 40 步，竖的点线 = 过关线数到的第 20 步；深灰的线画粗垫在下面，和蓝线重合的地方就是两种做法走得一样）；g 试验一每个坡度、每种做法到位几条，点线 = 过关线；h 平放的考试四种做法到位的比例和 95 % Wilson 区间，最右一根是排练（12 条里 9 条；另 3 条被拦停），点线 = 各自的过关线；i 稳住的任务里团心在目标 20 微米以内的步数占比；j 偏移量 c 沿通道的分量对第几次决策（稳住的任务，绿 = 5°、粉 = 10°，横的点线 = 照这一轮量到的 p ÷ g 估的稳下来的值）；k 10° 稳住的任务里漂移量 b 沿通道的分量；l 三对的长条坑沿零线的法向偏开多远、团沿法向走了多少（丙、丁合起来，三个坡度各一种颜色）。
- `figures/20261228_integral_hold/fig_swirl_scan.png`：见 67.6。

**核对过的。**

- 离线核对：六条直线、六个占比和用户的数全部相同——已通过（67.3）。
- 用户请核对的推理：成立；另报了“程序里实际累加的是沿法向的量，g 是 0.92–0.97”和推理管不到的两件事——已通过（67.2）。
- 候选表的回归（`held` 不写时 36 种输入的输出逐字相同）——已通过。两条闭环回归（每一步相同）——已通过（67.4）。
- 上传到机器上的 24 个文件（2 个程序、18 份配置、跑的脚本、回归要用的 3 个旧文件）逐个和笔记本上的相同（md5）；机器上原来的 2 个程序先备份了——已通过。
- 试验一：丁 0°、5°、10° 都过线——已通过；丙 0°、5° 过线，10° 到位 9 条——未通过。
- 试验二：丙、丁都是 18 条到位——已通过。
- 试验三（丁）：到位 9 条，3 条被漩涡数的检查拦停，线是 10 条——未通过。
- 被拦停的三次决策的离线复算：和闭环当时记的数相差不超过 0.0002——已通过。

**没有运行的。** 换了求解轮数以后的排练（要用户定，见下）；丙的排练（条件没满足）；“芯片的 helmet + 按需要求解”的闭环；血管里的闭环（B）和管壁的程序（推迟）；训练和 67.7 方案里的任何一步。没有做的核对：排练里团为什么比平放时转得更开；一对的长条坑偏开团心时模型说不准是样本少还是别的原因（第 66 节留下的，这一轮也没有查）。

**同步。** 清单里写的是这一轮不推送，这一节写完时没有推。用户看过报告以后要求同步（12-28），随后同步到了 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）：这一节的程序、配置、脚本、`data/20261228_integral_hold/`（每条任务的目标、每次决策的记录、结果、用时全带，运行只带记录、旋钮、样本三个小文件）、两张图（`.png`）、README 和仓库首页。仿真器这一轮没有改。

**等用户定的。**

1. **排练没过线，怎么往下。** 程序作者的建议（只是建议，没有动手，也没有在闭环里试过）：把新阵列上求解迭代的轮数从 50 改成 20（`configs/vessel_rig.json` 的 `traps.solve.rounds`），然后把排练的 12 条重跑一遍；因为换的是第 65 节定的求解设置，第 65.6 节新阵列上平放的考试 18 条也照新设置重跑一遍。依据是 67.6 的表：20 轮时扫过的 288 个坑漩涡数最大 0.014，没有一个过线，被拦停的那三次决策上最大 0.002；代价是能做到的最大陡度低 0–2.2 %。两遍合起来程序作者估计在租的机器上 15–20 分钟。过关线照旧（排练不少于 10 条、没有出事；考试不少于 16 条、没有出事）。说不准的地方：20 轮只在这 288 个坑和那三次决策上查过，闭环里会不会碰到别的过线的情况，要跑了才知道。另一条路是轮数不动、把“漩涡数过线就整条任务停下”改成“只挡掉过线的那个候选”——这改的是第 50 节定的检查，而且等于有的决策少了几个候选，程序作者不建议。
2. **10° 的线。** 用户说看这一轮再定。程序作者的建议：10° 照 5° 的同一条线（12 条里到位不少于 11 条，没有出事；逆着推力搬的按第 20 步数），不另放宽——丁在这条线上过了，步数上限放到 40 步没有改变任何条数。
3. **丙还带不带。** 丙 10° 没过线，照条件进不了排练。程序作者的建议：以后只带丁；丙的数留作对照。
4. **“有坡时的默认”**：照事先说好的读法，要某一种做法的试验三过线才定。第 1 条定了、重跑以后再报；过线的话，届时照清单先报进血管前要做的事和预计用时，不开跑。
5. **67.7 方案里的五件事**（输入用什么量、接在哪、闭环里怎么量；数据做整份还是减半；接着训还是从头训；四条线的数；横跨通道的那个数要不要先给仿真器加“侧着斜”）。

## 68. 对第 67 节五件待定事项的答复，和接下来的一步——求解里加“漩涡数的要求”（长条的坑在坑底周围 17 个点上，沿零线方向的声压斜率不超过坑的陡度的 0.015 倍）；闭环的漩涡检查从“整条任务停下”改成“只挡掉过线的候选”：离线核对两条线都过（288 个坑的漩涡数最大 0.029，线是 0.03；能做到的最大陡度最多降 0.04 %，线是 2 %），照用户试算的设置重算也对上了；排练重跑 12 条里 11 条到位、12 条都跑到底（过线），新阵列上平放的考试 18 条全到位（过线），278 次决策里没有一个候选被挡掉；照事先说好的读法，丁定为有坡时的默认；末尾是进血管前的清单和补数据方案的答复（都只写，没有开跑）（2026-12-28；核对、出表、画图在笔记本上，32 条闭环任务在租的机器上跑了 20 分钟）

**这一节做了什么。** 用户 12-28 对第 67 节末尾五件待定的事作了答复（68.1），并定了这一轮只改两处：把“漩涡数的要求”写进求解；闭环的漩涡检查从“整条任务停下”改成“只挡掉过线的候选”（68.2）。照那份清单依次做了：① 先做不花钱的离线核对——照第 67.6 节的同一套扫描重算，两条过关线都过；另照用户自己试算的设置在本工程的程序里重算了一遍，和用户的数对上了（68.3）；② 对上以后跑闭环：两条回归、试验一“排练，重跑”（12 条）、试验二“新阵列上平放的考试”（18 条），都过线（68.4）；③ 清单里只报告、不设线的各项（68.5）；④ 照事先说好的读法，丁定为有坡时的默认（68.6）；⑤ 进血管前的清单，只写（68.7）；⑥ 补数据方案的答复和“两件事同时做行不行”的回答，只写（68.8）。“漩涡数”= 团心处声场转不转的一个数，0 = 不转（第 50 节）；“零线”= 长条的坑里声压为 0 的那条线，坑沿着它伸开；“轮数”= 求解里反复修正的次数（第 65 节定的 50）；“丁”= 第 67 节带积分控制的做法；“推力”= 芯片斜过来以后浮力沿通道的那个分量。

**没有训练，没有造训练数据，没有改模型，没有加声压，候选没有增减，没有因为哪一条任务的结果改任何东西。** 过关线都是跑之前定的；成绩只按总数读。求解的轮数（50）、漩涡数的检查线（0.05）、`swirl_max`（0.015）、17 个点的取法、Ki、mix、40 微米都照清单，没有调过再跑。血管里的闭环没有开始，管壁的程序没有写。第 64–67 节的记录和数据没有动，新结果都在新的文件夹里。没有推送。

### 68.1 定下的（用户 12-28 对第 67 节末尾五件事的答复；数都写在 `configs/vessel_rig.json` 的 `traps.swirl_max`、`swirl_tests` 里，旁边有一句说明）

| 第 67 节末尾的事 | 用户的答复 | 记在哪 |
|---|---|---|
| 排练没过线，怎么往下 | 求解的轮数不动，仍是 50，不采用“减到 20 轮”。理由：用户用自己写的声场程序验算了一遍，50 轮时 36 个方向里 4 个漩涡数过线、最大 0.055；减到 20 轮结果一样，还是 4 个过线、最大 0.055。本工程第 67.6 节的扫描里 20 轮是干净的，用户的不是；两边过线的方向也不同（本工程是离 45° 的整数倍 15°–20°，用户是 5°）。这说明漩涡出现在哪儿是碰巧的，靠轮数不保险。改成两处改动（68.2）：这就是第 65 节记下的那一笔“把漩涡不超过线写成求解自己的条件”，现在做 | `traps.swirl_max`；闭环配置的 `run_changes.designed.solve.swirl_max`、`candidates.swirl_blocks` |
| 10° 的线 | 和 5° 用同一条线（12 条里到位不少于 11 条，没有出事），不放宽 | `hold_tests.slope`（没有变） |
| 丙还带不带 | 以后不带了，数留作对照 | — |
| “有坡时的默认” | 这一轮排练过线，就定丁 | 68.6 |
| 第 67.7 节方案里的五件事 | 答复记下，这一轮不开跑 | 68.8 |

用户另有一处改口：上一轮说逆着推力搬没到的那一条“是慢，不是搬不动”；第 67 节报的 40 步的读数（丙、10°、起点 130063：做了 20 个搬运动作，每个净走 8.4 微米，第 40 步时沿通道还差 33 微米）说明这个说法不对，照第 67.5 节的读法记：这条路上搬运动作顶不住 10° 的推力。

### 68.2 改的两处：求解里加“漩涡数的要求”；闭环的漩涡检查只挡掉过线的候选

**改动一：求解里加“漩涡数的要求”**（`worldmodel/planner/pits.py`；只对长条的坑——线形的候选、搬运的两步；圆的坑不变）。

- **为什么**：现在的要求只管坑底那一点，团心却在坑底旁边几十微米（竖直方向差二三十微米，坑偏开时水平方向最多再差 40 微米），那里的声场转不转，求解没有管。
- **查的点**：在闭环量漩涡数的那个平面上，以坑底的正对处为中心取 17 个点——中心 1 个，半径 20 微米的一圈 8 个，半径 40 微米的一圈 8 个（从 helmet 的 +x 方向起每 45° 一个；40 微米 = `transport.ahead_um`，坑最多偏开团心这么远）。程序里闭环的检查量在“对准平面（helmet 自己的坐标里 z = 0）上相机看到的团心处”（`worldmodel/model/field.py` 的 `swirl`），所以这 17 个点取在 z = 0 上。
- **要求**：这 17 个点上，“沿零线方向的声压斜率”不超过 `swirl_max` × 坑的陡度（解的时候陡度定成 1），`swirl_max` = 0.015。干净的长条坑里声压只随“离零线多远”变；沿零线一有斜率，图案就转起来。漩涡数 = 2 Im(a\* b) ÷ (|a|² + |b|²) 不超过 2 ×（沿零线的斜率 ÷ 垂直于零线的斜率），所以这个比值不超过 0.015 时漩涡数最多约 0.03，在 0.05 的线以内。
- **解法**：和 `vertical_max` 是同一种要求（“不超过一个固定的数”），所以把原来只管一行的那个函数（`least_largest_within`）推广到多行，两种要求走同一段程序。不管这 17 行时已经在限内，就直接用那个解——这些坑和现在逐位相同。否则把这 17 行乘一个倍数放进“最大的那个尽量小”里，对倍数二分 7 次，倍数的下端 = “不管时的最大值 ÷ 限”，上端 = 下端的 200 倍，只留各行都在限内的解，取其中最陡的。16 片减去 4 个等式只剩 12 个自由度，17 行当等式解不出来，所以上端不能用“这几行严格为 0”的那个解（竖直斜率的那一行仍照原来的做法，上端用严格为 0 的解、二分 6 次）。
- **配置**：求解的设置里多一项可以不写的 `swirl_max`，不写时和现在逐位相同；新阵列写 0.015，新阵列上竖直斜率仍是等式。

**改动二：闭环的漩涡检查，从“报错、整条任务停下”改成“只挡掉过线的候选”**（`worldmodel/planner/closed_loop.py` 的 `control`）。

- **为什么**：排练里 153 步被拦停 3 次，约每 50 步一次；血管里一条任务名义上 610 步、最多 1,160 步，照这个频率跑不完。安全检查该挡掉的是那个不安全的动作，不是整条任务。
- **做法**：控制器挑候选之前照旧查漩涡数，线照旧是 0.05。过线的候选这一步不参加（和被 `hazard_max` 的界线挡掉的同样对待），在 `HISTORY.json` 里记下候选号和漩涡数（`swirl_blocked`）；任务继续。线形和搬运的候选全被挡掉时，照现有的规矩在剩下的里挑（没有比“全关”近的就全关）。做成闭环配置里可以不写的一项 `candidates.swirl_blocks`：不写时照旧报错停下，每一步相同。

**不变的**：求解的轮数 50、漩涡的检查线 0.05、模型、18 个候选和候选号、`hazard_max`、成本、容差、b（mix = 0.5）、积分控制（Ki = 0.5、40 微米）。

**清单和程序里的实际对不上、或者清单没有说到的地方**（照清单的话都报出来；没有因此换做法）：

1. **`swirl_max` 写在哪**。清单说“`traps.solve` 里多一项”。程序里 `traps.solve` 是两种阵列共用的那几项，第 64–67 节的脚本和表都原样读它；每种阵列各用各的数历来写在它旁边（`traps.vertical_max` 就是这样）。所以新阵列的 0.015 写在 `traps.swirl_max.new_array`（芯片的 helmet 写 0 = 没有这条要求），`traps.solve` 一个字没动；闭环的配置里它在 `run_changes.designed.solve.swirl_max`，这就是求解读的那一处。这样第 64–67 节的脚本重跑出来的还是原来的配置和表。
2. **检查量的位置和坑底的位置用的不是同一个“团心”**。检查量在相机看到的团心处；坑底是照“粒子的位置按泡数加权的团心”放的（生成器历来这样对准）。两者在已有的 25 份记录里水平相差 0.7 微米（中位数）、最多 1.7 微米，远小于 17 个点盖住的 40 微米；团心比对准平面高 26–33 微米。没有改。
3. **二分里一个在限内的解都没有时怎么办**，清单没有说。程序作者的做法：用倍数上端的那个解（17 行压得最狠的一个），它可能仍超过限；求解把做到的那个比值一并交回（`along_line`），闭环的漩涡检查照旧在后面把关。这一轮离线解过的 424 个坑（68.3）里这种情况出现 0 次。
4. **两种“不超过”同时用**（`vertical_max` 和 `swirl_max` 都写了的长条坑）照清单先不做：程序遇到就报错，不会悄悄只用其中一种。
5. **改动二只对照“一条界线”挑的控制器起作用**（配置里有 `hazard_max`、不是手工规则——这几轮跑的都是它）：只有它有“这一步不参加”这回事。别的控制器遇到过线的候选照旧报错停下。
6. **`HISTORY.json` 多记了一项**：除了清单要的被挡掉的候选号和漩涡数，每次决策另记全部候选的漩涡数（`swirl`）。原来这份数只在 `OFFER.json` 里，每一步都被下一步的盖掉，事后读不到（第 67 节只能离线复算就是因为这个）。

### 68.3 先做的不花钱的核对（离线，不跑仿真）

**回归**（改完程序以后，新的配置项都不写）：

| 核对 | 结果 | 状态 |
|---|---|---|
| 求解，不写 `swirl_max`：改之前、改之后各解 84 个坑（两种阵列 × 3 个位置 × 28 个坑，含长条、圆、不同陡度；芯片的 helmet 带 `vertical_max` = 0.01），每片的强弱、先后逐位比 | 336 组数全部相同 | 已通过 |
| `least_largest_within` 只管一行的那条路（放宽竖直斜率）：改之前的写法和现在的，在 40 组随机矩阵上逐位比（39 组走进了二分） | 40 组全部相同 | 已通过 |
| 控制，不写 `swirl_blocks`：排练里被拦停的三次决策重做 | 照旧报错，报的候选号和漩涡数和当时的记录相同 | 已通过 |
| 控制，写了 `swirl_blocks`：同三次决策 | 不再报错；过线的候选（3；0、1、6；3）没有参加，各挑了 7、5、7；`HISTORY.json` 记下了被挡掉的候选号和漩涡数。第二次里按距离本来排第一的是候选 6，它被挡掉，挑了排第二的候选 5 | 已通过 |

**照第 67.6 节的同一套扫描重算**（`data/20261228_run_scripts/swirl_bound/swirl_check.py`，结果在 `data/20261228_swirl_bound/SWIRL_CHECK.json`）：新阵列，长条的坑解到“能做到的最大陡度”，坑底在团的高度（比对准平面高 33.5 微米），36 个零线方向（每 5°）× 8 个位置 = 288 个坑，加上被拦停的三次决策上长条坑的 24 个候选。每个坑解两遍：现在的求解，和带 `swirl_max` 的。

| | 现在的求解（50 轮） | 带 `swirl_max`（50 轮） | 过关线（跑之前定） | 状态 |
|---|---|---|---|---|
| 288 个坑，坑底正对处的漩涡数：最大；过 0.05 的个数 | 0.079；16 个 | **0.024**；0 个 | 最大不超过 0.03 | 已通过 |
| 288 个坑，离坑底正对处 40 微米的一圈上的漩涡数：最大；过 0.05 的个数 | 0.084；21 个 | **0.029**（0.0287）；0 个 | 最大不超过 0.03 | 已通过 |
| 24 个候选，团心处（闭环检查量的地方）的漩涡数：最大；过 0.05 的个数 | 0.064；5 个 | **0.019**；0 个 | 同上 | 已通过 |
| 能做到的最大陡度（288 个坑） | 3.774–3.923，中位数 3.876 | 3.785–3.923，中位数 3.876 | — | — |
| 能做到的最大陡度降得最多的那个坑降了多少（288 + 24 个） | — | **0.04 %**（另有 74 个坑反而高一点，最多高 0.4 %） | 降低不超过 2 % | 已通过 |

两条线都过，所以接着跑了闭环（68.4）。几件读数：

- 现在的求解这一列和第 67.6 节的数相同（过线 16 个、21 个，最大 0.079、0.084）；逐个比，288 × 3 个数最多差 1.2 × 10⁻¹²（第 67.6 节那一遍线性代数库用了多个线程，这一遍照闭环里的设置各用一个线程，末位不同）。
- 被拦停的三次决策上过线的 5 个候选：0.063 → 0.019，0.058 → 0.007，0.051 → 0.004，0.053 → 0.011，0.064 → 0.007。
- 288 个坑里 133 个“不管那 17 行时已经在限内”，解和现在逐位相同；另外 155 个走了二分，全部找到了在限内的解（17 个点上的比值最大 0.01497）。
- **离线最大的 0.0287 离 0.03 的线只差 0.0013**，而且它出在一个求解没有动过的坑上（位置横跨 −34、沿通道 10 微米，零线 130°）：那里 17 个点上的比值本来就是 0.0143，在限内，漩涡数正好是它的两倍。这和清单里“比值不超过 0.015 时漩涡数最多约 0.03”的估计是同一回事：过线靠的是 `swirl_max` = 0.015 这个数，没有多少富余。
- 要求只加在 17 个点上。另在坑底正对处 40 微米以内、间隔 10 微米的 49 个点上量了一遍（大多不在那 17 个点里）：最大也是 0.0287，没有哪个点比那 17 个点差。
- 解一个坑用的时间（笔记本，单线程，单独量 7 个坑）：现在 0.09–0.12 秒；带要求、不用二分的 0.10–0.15 秒，要二分的 0.30–0.32 秒。闭环里一次决策解 16 个长条坑，一步仿真约 25 秒，这点时间可以不计。

**照用户试算的设置，在本工程的程序里重算一遍**（用户给的设置“供对照”：上限只管坑底所在水平面上半径 400 微米、间隔 25 微米的点，不放“竖通道点网”；坑底在对准点正上方 30 微米；漩涡数取对准平面上坑底正对处 40 微米以内、间隔 10 微米的点里最大的；其余同上。本程序的声速是 1500 米/秒，用户是 1480）：

| | 用户报的 | 本工程的程序 |
|---|---|---|
| 坑底在对准点上、50 轮的最大陡度（0°、22.5°、45°、90°） | 3.927、4.031、3.918、3.927 | 3.923、4.033、3.916、3.923 |
| 现在的求解 50 轮：陡度；漩涡数最大；过线的方向 | 3.90–4.04（中位数 3.98）；0.055；5°、50°、95°、140° | 3.90–4.04（中位数 3.97）；0.050；同样这四个方向最大（0.0499、0.0501、0.0499、0.0501），其中两个刚过 0.05 |
| 现在的求解 20 轮：陡度；漩涡数最大；过线的方向 | 3.87–4.04；0.055；还是 4 个 | 3.87–4.04；0.050；四个方向 0.0498–0.0500，都贴着线；另有 0°、45°、90°、135° 四个方向 0.043–0.044 |
| 现在的求解 0 轮：陡度；漩涡数 | 3.51–3.53；0.000 | 3.51–3.53；0.000 |
| 带改动一 50 轮：陡度；漩涡数最大 | 3.90–4.04（中位数 3.98，没有降）；0.008 | 3.90–4.04（中位数 3.97，没有降）；0.008（0.0076） |
| 带改动一 20 轮：漩涡数最大 | 0.008 | 0.007（0.0072） |

**这张表回答了“两边为什么不一样”**：同一份程序，照用户的设置算，过线的就是用户说的那四个方向（离 45° 的整数倍 5°），20 轮也不干净；照闭环实际的设置算（“竖通道点网”也在求解里、坑底在团的位置），过线的是离 45° 的整数倍 15°–20° 的方向，20 轮是干净的。差别来自设置，不是来自两份程序。所以用户的判断成立：**漩涡出现在哪些方向取决于求解里“声压上限”管着哪些点，是碰巧的，减轮数只在其中一种设置下管用**。两边剩下的小差别（0.050 对 0.055）程序作者没有再查，可能来自声速（1500 对 1480）和上限点的取法。

图：`figures/20261228_swirl_bound/fig_swirl_bound_check.png`（黑 = 现在的求解，蓝 = 带漩涡数的要求；a 坑底正对处的漩涡数对零线的方向，8 个位置各一条线，点线 = 闭环的检查线 0.05，虚线 = 这次核对的过关线 0.03；b 同 a，换成 40 微米一圈上最大的；c 被拦停的三次决策上的 24 个候选，带要求的对当时记下的；d 能做到的最大陡度，带要求的对现在的；e 用户试算的设置下的漩涡数对零线的方向，灰 = 现在的求解 20 轮）。

### 68.4 两个闭环试验

**在哪跑的。** 租的机器（清单里写明可以用；显卡开关照旧；清单里的估计是 15–25 分钟，低于“超过 2 小时先问”的线）。两条回归、试验一 12 条、试验二 18 条，共 32 条，12-28 15:45:59 开始、16:05:56 结束（机器上的时刻，UTC），用了 20 分钟；32 条都有结果，没有程序报错停下的。试验二过了线，所以“不带 b、不带积分控制”的那 18 条没有跑。机器在开始前是空的，跑完又是空的。开始前机器上要换的 2 个程序先备份了；上传的 17 个文件（2 个程序、11 份配置、4 个脚本）逐个和笔记本上的相同（md5）。

**两条回归：通过。** ① 配置里没有 `drift` 一节、也没有这一轮两项的那条任务（第 65.5 节的回归任务）用改过的程序重跑，5 次决策、10 步，和第 61 节那一遍的记录逐项相同；② 第 66 节甲的配置（5° 稳住、起点 130055；没有这一轮的两项）重跑，19 次决策、20 步，和第 66 节的记录逐项相同（`data/20261228_swirl_bound/regression/`、`regression_drift/` 的 `SAME_STEPS.json`；比的是每次挑的候选、每一步量到的状态、模型说的数、结束的方式）。两项新的配置都不写时，走的是原来的程序。

**试验一：排练，重跑。**

新阵列（上下两圈 16 片）+ 按需要求解（带 `swirl_max`）+ 斜 10° + 丁 + 漩涡检查只挡候选，第 67.4 节试验三的那 12 条任务（稳住 20 步、顺着推力搬 200 微米、逆着推力搬 200 微米 × 4 个起点），其余不变。到位 = 团心离目标不超过 20 微米（只看位置）；逆着推力搬的步数上限 40 步，按第 20 步时的位置数。

**过关线**（跑之前定）：到位不少于 10 条，没有出事；另要求 12 条都跑到底，没有报错停下的。

| | 第 67 节的排练（参照） | 这一轮 | 说明 |
|---|---|---|---|
| 到位（12 条里） | 9（95 % Wilson 区间 46.8–91.1 %） | **11**（64.6–98.5 %） | 稳住 3 / 4，顺着推力搬 4 / 4，逆着推力搬 4 / 4 |
| 出事（被甩、掉块超过容差、出视野） | 0 | 0 | |
| 报错停下 | 3（漩涡数的检查） | **0** | 12 条都跑到底 |
| 总步数 | 114（跑完的 9 条） | 179 | |
| 过线 | 没过 | **过** | |

- 没到位的一条：起点 130063 稳住。走满 20 步，结束时团心离目标 46.6 微米（沿通道顺着推力 46、横 −5）。它前 16 步里有 10 步在 20 微米以内，最后四步离开了（68.5 有逐步的读数）。照规矩，不为这一条改任何东西。
- 逆着推力搬的四条，团心第一次进 20 微米的圈是在第 10、10、11、10 步；控制器判“到位”（位置和形状都在容差里）用了 10、10、22、18 步。四条各只做了 1 个搬运动作，其余的路是靠三对的长条坑摆在团前面走完的（和第 67 节一样）。
- 两遍的 Wilson 区间重叠，照“成绩只按总数读”的规矩，条数上只能记为分不清；这里说的“过、没过”只是对着跑之前定的线。分得清的是：上一轮有 3 条跑不到底，这一轮 12 条都跑到底了。
- 上一轮跑完的那 9 条，这一轮走的路也不完全相同（比如起点 130055 逆着推力搬，上一轮 9 步、这一轮 10 步）：带了要求以后，一部分坑的解和原来不同（68.3：288 个里 155 个走了二分），团走的路从第一个这样的坑起就分开了。

**试验二：新阵列上平放的考试。**

第 65.6 节的 18 条考试任务（5 组），新阵列 + 按需要求解（带 `swirl_max`）+ 丁 + 漩涡检查只挡候选，平放。到位的定义同第 60 节（位置在 20 微米以内，形状在容差以内）。要这一遍是因为改动一换了第 65.6 节验过的求解。

**过关线**（跑之前定）：到位不少于 16 条，没有出事。

| | 到位（18 条里） | 95 % Wilson 区间 | 往回 | 搬远 | 横挪 | 变圆 | 搬了再变形 | 出事 | 报错停下 | 总步数 | 过线 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 第 65.6 节（现在的求解，不带 b、不带积分控制；参照） | 16 | 67.2–96.9 % | 3 / 4 | 4 / 4 | 4 / 4 | 2 / 2 | 3 / 4 | 0 | 0 | 259 | — |
| 这一轮 | **18** | 82.4–100 % | 4 / 4 | 4 / 4 | 4 / 4 | 2 / 2 | 4 / 4 | 0 | 0 | 176 | **过** |

过线，所以清单里“试验二不过时再把第 65.6 节原样的那一遍照新的求解重跑 18 条”没有跑。这一遍和参照的那一遍差了三样（求解、b、积分控制），多出来的 2 条是哪一样带来的，这两遍分不出来；Wilson 区间也是重叠的。

图：`figures/20261228_swirl_bound/fig_swirl_bound_tests.png`（灰 = 原来的那一遍，蓝 = 这一轮；a 两个试验各到位几条和 95 % Wilson 区间，点线 = 各自的过关线；b 这一轮两遍里每次决策时压、搬两族各个候选在团心处的漩涡数，纵轴是对数刻度的个数，竖的点线 = 闭环的检查线 0.05；c 每次决策时零线离最近的 45° 整数倍多少度；d–f 第 67 节被拦停的三条任务，团心离目标多远对走了几步，叉 = 上一轮被拦停的地方，灰带 = 目标周围 20 微米；g 排练里稳住的任务每一步以后团心离目标多远）。

### 68.5 只报告、不设线的

**漩涡检查的读数：没有一个候选被挡掉。**

| | 排练 | 平放的考试 |
|---|---|---|
| 决策次数 | 145 | 133 |
| 查过的候选（每次决策压、搬两族 12 个） | 1,740 | 1,596 |
| 漩涡数最大（检查线 0.05） | 0.024 | 0.023 |
| 超过 0.03 的候选 | 0 | 0 |
| 超过 0.02 的候选 | 10 | 12 |
| 一半的候选低于 | 0.007 | 0.007 |
| 有候选被挡掉的决策 | **0** | **0** |

- 清单要报的“是哪些候选、漩涡数多少、被挡掉以后那一步挑了什么”：这一轮没有发生。278 次决策里最大的漩涡数不到检查线的一半。
- 所以**改动二在闭环里这一轮一次也没有用上**：12 条都跑到底，靠的是改动一把漩涡数压到了线以内。改动二“挡掉以后任务继续、挑的是剩下的里最近的”只在离线的那三次决策上验过（68.3）；它在闭环里连着走会怎样，这一轮没有数据。
- 闭环里量到的最大值（0.024）比离线扫描的最大值（0.029）小一点；两者都在“比值不超过 0.015 时漩涡数最多约 0.03”的估计以内。

**每次决策时零线离 45° 的整数倍多少度**（同第 67.6 节的图 b；长条坑的零线 = 团的长轴 + 45° 的整数倍，四个方向是同一个数）：

| | 决策次数 | 中位数 | 10° 以上 | 15° 以上 | 最大 | 15° 以上的决策里漩涡数最大 |
|---|---|---|---|---|---|---|
| 第 67 节的排练 | 120 | 5.0° | 30 | 9 | 22.1° | 0.064（三次被拦停的都在这里） |
| 这一轮的排练 | 145 | 4.5° | 41 | 11 | 22.1° | 0.024 |
| 第 65.6 节的考试 | 141 | 2.5° | 14 | 0 | 13.9° | — |
| 这一轮的考试 | 133 | 5.5° | 38 | 12 | 21.3° | 0.020 |

- 这一轮排练里零线在 0–5°、5–10°、10–15°、15° 以上的决策，漩涡数最大分别是 0.022、0.022、0.021、0.024：**不再随零线的方向变**。上一轮过线的三次都在 15° 以上。
- 平放的考试这一回也走到了斜着的零线上：15° 以上的决策 12 次，第 65.6 节那一遍一次也没有（那一遍最大 13.9°）。这一遍控制器挑三对的长条坑挑得多（60 + 8 + 17 + 3 = 88 次，第 65.6 节是 21 次）。程序作者的判断：第 65.6 节那一遍没有碰到带漩涡的坑，有一部分是因为团的长轴没有转到那些方向；这一回转到了，没有一次过线。

**第 67 节被拦停的三条任务，这一回走到了哪**（图 d–f）：

| 任务 | 第 67 节 | 这一回 |
|---|---|---|
| 起点 130063，稳住 | 走了 11 步时被拦停，那时离目标 22 微米 | 走满 20 步。前 4 步和上一轮相同；第 5–16 步在 2–24 微米之间来回；20 步里 10 步在 20 微米以内；最后四步是 23、34、33、47 微米。**没到位**（结束时沿通道顺着推力 46 微米、横 −5 微米） |
| 起点 130079，顺着推力搬 | 12 步时被拦停，离目标 16 微米（位置已经在圈里，形状还没到容差里） | 第 9 步进了 20 微米的圈，第 18 步控制器判到位（位置、形状都在容差里），结束时 19.5 微米。**到位** |
| 起点 130079，逆着推力搬 | 16 步时被拦停，离目标 31 微米 | 第 10 步进了圈，第 18 步判到位，结束时 4.6 微米。**到位** |

起点 130063 稳住的那一条最后四步发生了什么（照记录，不是解释）：倒数第三次决策时团心离目标 6 微米，控制器挑了一个搬运动作（候选 26，两步）——模型说这个动作自己会把团沿通道往回带 37 微米，加上记着的漂移量（每步 15 微米、两步）合起来是往回 7 微米；实际团顺着推力走了 19 微米，还横着走了 22 微米。随后两次挑的都是三对的长条坑（候选 7）：第一次团沿通道往回走了 23 微米、横着又偏了 9 微米；第二次横着走回来 28 微米，沿通道却顺着推力走了 45 微米（模型说的是沿通道不动、横着走 38 微米）。这一条全程压、搬两族的候选漩涡数都在 0.024 以内，和漩涡无关。那个搬运动作为什么没有顶住推力，程序作者没有查。

**稳住的任务：团离目标最远到过多少、结束时多少、多少步在 20 微米以内**（“最远 / 结束”是微米；起点 130055、130063、130071、130079 的次序）：

| | 最远 / 结束 | 20 微米以内的步数 | 占比 |
|---|---|---|---|
| 第 67 节的排练（跑完的三条：130055、130071、130079） | 22 / 19，30 / 14，29 / 7 | 48（60 步里） | 80 % |
| 这一轮，同样那三条 | 29 / 18，32 / 3，29 / 1 | 45（60 步里） | 75 % |
| 这一轮，四条 | 29 / 18，47 / 47，32 / 3，29 / 1 | 55（80 步里） | 69 % |

同样三条比，80 % 和 75 % 差 3 步，分不清。这一轮多出来的那一条（130063）拉低了总数。

**偏移量 c、漂移量 b 的读数**（同第 67.5 节的读法；“稳下来”= 最后 4 次决策都留在它们的平均上下 2 微米以内）：

| | 第 67 节的排练（9 条） | 这一轮的排练（12 条） | 这一轮的考试（18 条） |
|---|---|---|---|
| c：够 4 次决策的任务里稳下来的 | 7 条里 3 条 | 10 条里 8 条 | 14 条里 3 条 |
| c：长度最大到过；碰到 40 微米上限的次数 | 15.1 微米；0 | 17.0 微米；0 | 18.3 微米；0 |
| b：结束时沿通道（平均；最小–最大），微米/步 | 11.7；7.0–16.5 | 12.2；7.2–17.3 | −0.05；−7.3–+4.9 |
| b：结束时横跨通道（平均），微米/步 | −1.1 | −2.0 | +0.4 |
| b：稳下来的 | 7 条里 6 条 | 10 条里 7 条 | 14 条里 9 条 |
| 三对的长条坑挑了几次；其中摆在 40 微米上限处的 | 55；22 | 104；31 | 88；45 |
| 模型的位置预测落在第 59 节范围里的动作（不带 b → 带 b） | 87 个里 13 → 76 | 145 个里 12 → 111 | 133 个里 108 → 120 |

- 排练里稳住的四条，c 最后 4 次的平均（沿通道、横）是（4、5）、（15、−3）、（14、−2）、（12、3）微米，c 各更新了 2、14、12、13 次。10° 的推力下 b 沿通道稳在每步 12 微米上下，和上一轮相同。
- 平放的考试里 c 多数没有稳下来，是因为任务短（多数任务 c 只更新了 1–3 次）；平放时 b 的平均在 0 附近，这是应该的。
- 考试里不带 b 时落在范围里的比例（133 个里 108 个，81 %）比第 65.6 节那一遍（141 个里 140 个）低：这一遍保持用的动作有 90 个（88 个是三对的长条坑，都摆得偏开团心），其中 65 个落在范围里（带 b 是 77 个）；搬运的 43 个动作全部落在范围里。模型对“坑偏开团心”的坑说不准，是第 66 节就记下的事，没有变。

### 68.6 照事先说好的读法

清单事先说好的四种情形里，落在第二种：**第三部分的离线核对过了；试验一、二都过线。** 照这一条：

1. **丁定为有坡时的默认。** 记在 `configs/vessel_rig.json` 的 `closed_loop.on_slopes`：做法 = `hold_tests.methods.integral`（漂移量 b、mix = 0.5；只开一对的坑不偏开团心；三对的长条坑带积分控制，Ki = 0.5、40 微米），求解带新阵列的 `swirl_max`，漩涡检查只挡候选。这一项现在只是记录——血管里的闭环（B）的配置到时照它写；薄片芯片平放时各份默认的闭环配置没有动。
2. **进血管前的清单**写在 68.7，没有开跑。
3. **等用户定进血管和补数据的先后**（68.8 有“两件事同时做行不行”的回答）。

这一轮的结果有几处要一起读，免得把“过线”读得太满：

- **改动一起了作用，这是量到的**：离线 288 个坑从 16 个、21 个过线降到 0 个；闭环 278 次决策最大 0.024；上一轮跑不到底的 3 条这一轮都跑到底了。
- **富余不大**：离线最大的 0.0287 离 0.03 的线差 0.0013，靠的是 `swirl_max` = 0.015 这个数本身；闭环的检查线 0.05 离它还有一段。
- **改动二这一轮在闭环里没有被用上**（68.5），它是留着兜底的。
- **上限管着哪些点，决定漩涡出现在哪些方向**（68.3 的对照）。新阵列上现在的上限点是为薄片芯片取的；到血管里点要换，换了以后离线扫描要重做（68.7）。
- **条数上，这一轮和上一轮按 Wilson 区间分不清**；各遍只有 12、18 条。排练里没到位的 1 条和漩涡无关。

### 68.7 进血管前的清单（只写，没有开跑；照第 64.5 节的样子，按现在的情况更新）

B 是什么、过关线是什么，照第 64.5 节没有变：模型和控制器原样，4 个考试起点各一条，W1 稳住 20 步 → 搬到 W2 → 稳住 20 步 → 搬到 W3 → 稳住 20 步；每次稳住结束时团心离开始处不超过 20 微米，到 W2、W3 都进 20 微米的圈，全程没有出事。变了的是：圆片的开法（按需要求解，带 `swirl_max`）、控制器多了 b 和积分控制、漩涡检查只挡候选——这些在芯片上都验过了，下面说它们到血管里各自怎么接。

**一、要新写的程序：范围、先后、回归怎么做**

| 先后 | 写什么 | 范围 | 回归 |
|---|---|---|---|
| 1 | **helmet 整体平移**（不动仿真器的接触计算） | 算声场时粒子的位置减去对准点，对准点每个控制步开始时更新一次（水平用俯视相机看到的团心，高度用侧视相机量到的团心高度）。要动四处：仿真里算声场的那一步（把圆片清单跟着对准点平移，或者把粒子的位置减去对准点；哪一种不用动仿真器，动手前先看）、模型的声场公式层（团的位置换成相对对准点的）、求解（坑底 = 团心 − 对准点）、候选的方向（“沿通道”换成路线在团所在处的切向，`exact_of` 里现在写死的是竖通道）。芯片是“对准点不动、通道方向固定”的特例，走同一段程序 | 薄片芯片上一条已有的闭环任务重跑，每一步相同（见表后） |
| 2 | **声压上限在血管里查哪些点**（要用户定，见第四部分） | 现在的上限查两处：坑底周围 400 微米的水平圆面，和薄片芯片的“竖通道点网”。血管里没有竖通道，后一处要换成管腔里的点。68.3 的对照说明：**上限管着哪些点，决定漩涡出现在哪些方向**；所以点一换，就把 68.3 的离线扫描在新的点上重做一遍（80 秒），两条线（0.03、2 %）照旧 | 离线扫描重做；芯片上不写新的点 = 和现在逐位相同 |
| 3 | **管壁**（要动仿真器，要用户明确同意） | 同第 64.5 节第 2 条：每个粒子只和“离它最近的那几块管壁小三角面所在的平面”比，三角面从 `wall.npz` 读；薄片芯片是只有四块大平面的特例，走同一段程序。动三处：接触计算（C++ 一处和它的 Python 包装）、算阻力时“贴着墙”的那一处、“粒子走到有壁那一段的尽头就离场”的那一处。只在笔记本上改，不提交、不推送 | 同上那条闭环任务，每一步相同 |
| 4 | **闭环这一头** | 两台相机（俯视给水平位置和六个状态量，侧视只给高度）；画面跟着团走；路标沿管顶的线每 0.2 毫米一个；五段连着跑；每一步记预测和实际的差、团心的高度、离管顶多远 | 同上；另在 W1 处试走几步看记录全不全 |
| 5 | **B 本身**（租的机器，开始前要用户同意） | 4 条 | — |

回归用哪一条、在哪比：第 65 节那条回归任务（`configs/closed_loop_slope_regression.json` 的 `move_130055_model`，5 次决策、10 步）。笔记本和租的机器算出来的结果不是逐字节相同（第 57 节记过），所以改之前先在笔记本上把它跑一遍当底，每改完一处再跑一遍和这份底比；传到租的机器以后，再照这一轮的做法和租的机器上自己的记录比一次。

**二、这几轮定下来的做法，到血管里各自怎么接**

| 做法 | 芯片上是怎么做的 | 到血管里怎么接 | 有没有没验过的地方 |
|---|---|---|---|
| 按需要求解 + `swirl_max` | 坑底写在 helmet 自己的坐标里；芯片上 helmet 不动，团漂到哪坑底就偏到哪（排练里团心比对准平面高 26–33 微米） | helmet 每步对准团心，所以坑底总在对准点附近（最多偏 40 微米），而且和对准平面同高——**求解加要求的 17 个点、闭环检查量的点，和坑底在同一个平面上**，比芯片上的情形更规矩。`swirl_max` 仍是 0.015，轮数仍是 50 | 上限的点换了以后的离线扫描（上表第 2 行）；竖直方向跟得准不准（侧视相机的高度在仿真里不加噪声） |
| 候选的方向 | 零线 = 团的长轴 + 45° 的整数倍；搬运的四个方向 = 沿、横竖通道 | 长轴照旧取俯视相机看到的；“沿通道”取路线在团所在处的切向（第 65.4 节的力的账已经是这样出的），血管拐弯时搬运的方向跟着拐 | 弯的地方切向每步在变，搬运两步之间方向差多少没有量过 |
| 漂移量 b（mix = 0.5） | 每条任务从（0, 0）开始；沿、横是芯片的两个方向 | 记在俯视的固定坐标里（不跟着通道方向转）；**五段之间不清零**——推力沿路线是慢慢变的（坡度 −6.9° 到 +9.8°），b 每个动作跟上一半。不带“预计的漂移”（用户第 67.1 节定的） | 不清零是程序作者的建议，芯片上的每条任务都是从 0 开始的；坡度由负变正的那一段（约 3 毫米处）b 要换号，跟得上跟不上没有验过 |
| 积分控制（Ki = 0.5、40 微米） | 偏移量 c 每条任务从（0, 0）开始；只在“刚做完三对的长条坑、团心离当前路标不超过 40 微米”时沿那个坑零线的法向累加；长度不超过 40 微米 | 零线的法向照旧从坑自己的零线算（它在 helmet 的坐标里，不受血管方向影响）；**c 每换一个路标清零**——c 说的是“在这一处坑要偏多少才顶得住推力”，换了地方就不是同一个数；这样每 0.2 毫米的一段正好是芯片上验过的一条“搬 200 微米”的任务，每次稳住正好是一条“稳住 20 步”的任务 | 清零是程序作者的建议。芯片上 c 要累加 10 次以上才稳（第 67.5 节），稳住的 20 步里前一半 c 还没到位 |
| 漩涡检查只挡候选 | 这一轮的 `candidates.swirl_blocks` | 原样打开；记录里照旧有每次决策全部候选的漩涡数 | — |
| 逆着坡走的步数上限 | 试验里逆着推力搬 200 微米，上限放到 40 步、按第 20 步数 | 路线上坡度最大 9.8°，在验过的 10° 以内。逆着推力走的是两段：W1 附近（坡 3° 上下）和 7.5–10.5 毫米的下坡段（最陡 6.9°）；3–7.5 毫米的上坡段团自己往前滑（最快每秒 0.91 毫米，是要搬的速度的 4 倍多），那里要的是拦住。**步数上限照第 64.5 节：每 0.2 毫米名义 10 步、最多 20 步，按整段路算总数**（W1→W2 是 4.2 毫米、21 个路标，最多 420 步），路标到了就换下一个，不在单个路标上卡死；用了几步照实报。不用 40 步：这一轮排练里（新阵列、10°）逆着推力搬 200 微米，团心第一次进 20 微米的圈是在第 10、10、11、10 步（顺着推力是第 5、6、7、9 步）。**名义的 10 步在 10° 上是踩着线的**；路线上逆着推力的两段坡度不超过 6.9°，比它缓 | 顺着坡往下滑的那一段，控制器能不能拦住（团自己滑得比要搬的快）芯片上没有对应的试验：芯片上顺着推力搬是“搬到了就结束”，没有连着的下一段 |

**三、机时的估计，和没有量过的地方**

- **B 的机时**（程序作者的估算）：一个起点名义上 55 × 10 步 + 稳住 60 步 = 610 步，最多 55 × 20 + 60 = 1,160 步（同第 64.5 节）。这一轮量到的速度（租的机器，显卡开关打开，每条任务自己的 `TIMES.json`）：4 条同时跑时每条任务每一步 13–15 秒（考试的两组：64 步、22 步），16 条同时跑时 21–26 秒；其中控制器那一头（读候选、跑模型、挑）占 1–3 秒，其余是仿真那一头（出候选时按需要求解、推进一步）。照 4 条同时跑、每步 14 秒算，名义上 610 × 14 秒 ≈ 2.4 小时，最坏 1,160 × 14 秒 ≈ 4.5 小时——**都超过 2 小时，开始前要先问用户**。这还没有算新程序每一步多花的时间（下面的 ①）。
- **没有量过的**：① 新的“找最近的管壁三角面”那一步每个仿真小步多花多少；② 笔记本上跑一条闭环任务要多久（回归要在笔记本上跑）；③ 管壁是弯的以后，“贴着墙”的阻力修正怎么算（第 64.4 节是把通道的高换成管腔直径估的）；④ 模型没有见过圆管顶下的团——训练样本全是 150 微米高的平顶通道，团被平顶压着；直径 1.26 毫米的圆管里团的形状和它贴顶的样子模型没见过，预测差多少要 B 来报；⑤ 团实际贴不贴管顶（第 64.4 节假定团心在管顶下 65 微米）；⑥ 块体的折射和衰减（照决定不算）；⑦ 仿真器里没有泡贴壁的声学吸力、没有贴壁以后的粘附和摩擦（`known_gaps`）。
- **写程序要多久**（程序作者的估算，没有依据可量）：上表第 1、2、4 行和这几轮的改动是同一个量级，每项从动手到回归做完约 2–4 小时；第 3 行（管壁）要动 C++ 和它的回归，是最大的一项，约是它们的两倍。合起来约 12–20 小时的工作，分四到五次做；笔记本上的回归每次多久要先量（上面的 ②），没有算在里面。

**四、开始前要用户定的**

1. 仿真器的程序可不可以改（管壁；只在笔记本上改，不提交、不推送）。
2. 声压上限在血管里查哪些点。程序作者的建议：坑底周围 400 微米的水平圆面照旧，“竖通道点网”换成“对准点周围、管腔里的一个球”（半径取 400 微米，间隔照旧）；它在 helmet 自己的坐标里是固定的，所以每个音调只算一次。
3. b 五段之间不清零、c 每换一个路标清零，行不行（上表）。
4. 步数上限按整段路算总数，行不行（上表）。
5. 和补数据的先后（68.8）。

### 68.8 补数据的方案（第 67.7 节“让模型懂坡”）：用户的答复记下，这一轮没有开跑

| 第 67.7 节末尾的事 | 用户的答复（12-28） |
|---|---|
| ① 输入 | 用“量出来的自由漂移”（沿、横两个数，微米/步），接在每个团的记录那一层；闭环里开头关一步声量一次，以后每次挑到全关就更新。同意 |
| ② 数据 | 做整份，不减半 |
| ③ 训练 | 从默认模型接着训；第一条线不过就停下报数，问用户要不要从头训。同意 |
| ④ 四条线的数 | 照建议，改一处：第三条改成“**不带 b、保留丁的积分控制**，只把量到的自由漂移交给模型”，0°、5°、10° 各不少于 11 条，没有出事。理由：积分控制是控制器自己的做法，不是给模型打的补丁；要验的是模型能不能顶替 b。“不带 b 也不带 c”的那一遍另报，不设线 |
| ⑤ 横跨通道的那个数 | 这一份方案不做 |

照这份答复，四条线现在是：

| | 量什么 | 线 |
|---|---|---|
| 一 | 训练过的带坡样本上：模型说的沿通道位移对实际位移拟直线的斜率，四种坑（一对、三对 × 长条、圆）和全关各算各的 | 每一种不低于 0.8 |
| 二 | 没见过的 4 个考试起点的带坡分叉上：同一个斜率；位置预测落在重标后的范围里的比例（不带 b） | 斜率每一种不低于 0.8；比例 5°、10° 都不低于 80 % |
| 三 | 试验一（第 67.4 节的 36 条），不带 b、保留丁的积分控制，只把量到的自由漂移交给模型 | 0°、5°、10° 各不少于 11 条，没有出事 |
| 四 | 平放不变差：四条判据、考试 | 判据都过；考试不少于 16 条，没有出事 |

另报、不设线：试验一“不带 b 也不带 c”的那一遍。第一条线先看，不过就停下报数。

**用户另请写的一句：补数据在租的机器上跑、进血管的程序在笔记本上写，两件事同时做行不行；两边怎么分开。**

程序作者的回答：**行，可以同时做；靠“租的机器上那一份仿真器从头到尾不动”来分开。**

- **两边本来就是两份文件。** 仿真器（`new_microbubble_aggregation`）在租的机器上是早先传上去的一份普通文件夹，补数据的造数据、闭环都只用它；管壁的程序只在笔记本上的那一份里改。两份之间没有自动同步，不传就不会变。
- **两份现在是同一份。** 这一轮顺手核了一次（只读）：两边仿真器的 23 个源文件（`microbubble/` 的 17 个 Python 文件、`native/` 的 6 个 C++ 文件）校验和逐个相同。管壁一动手，笔记本上的那一份就不再是了。
- **靠校验和认“没改过的那一份”，不靠提交号。** 笔记本上的仿真器工程有三千多个没有提交的改动（提交仿真器是搁置的事），提交号认不出现在用的是哪一份。补数据开始前，把租的机器上仿真器的每个源文件（`microbubble/` 的 17 个 Python 文件、`native/` 的 C++ 源文件和编出来的库）的校验和记进数据文件夹；补数据全部结束（三份模型训完、闭环跑完）时再对一遍；这期间不往租的机器上传任何仿真器的文件。
- **世界模型这一份工程（`worldmodel/`）两边都要改，有一个文件交叠。** 补数据改的是模型的输入（`model/`）、分叉的造法和闭环里“关一步声量自由漂移”；进血管改的是闭环这一头（`planner/closed_loop.py`、`vessel/`）和声场跟着 helmet 平移的那几处。交叠的是 `planner/closed_loop.py`。做法：补数据要的改动先写完、先传到租的机器并记下校验和；进血管的改动只留在笔记本上，等补数据的闭环跑完再传。两边新加的东西照历来的规矩都是“配置里不写 = 和以前逐位相同”，合到一个文件里以后用同一条回归任务核。
- **笔记本上不造训练数据。** 笔记本上的仿真器改了管壁以后，就不再是“没改过的那一份”，所以这期间训练数据只在租的机器上造；笔记本上只做不用仿真器的事（四条判据、误差范围重标、出表、画图）和进血管的程序自己的回归。
- **代价**：血管里的闭环（B）自己也要在租的机器上跑，它要用改过的仿真器，所以 B 排在补数据全部结束之后；写程序和笔记本上的回归不受影响。

这一轮没有造数据、没有训练。什么时候开始，等用户定。

### 68.9 程序、配置、文件；核对过的；没有运行的；同步；等用户定的

**程序。**

- `worldmodel/planner/pits.py`：`least_largest_within` 从“只管一行”推广到“管几行”（多一个可以不给的 `top`：给了，二分的上端 = 下端的这么多倍；不给，照原来用“这几行严格为 0”的解）；新的 `swirl_points`（17 个点）；`solve` 多读一项可以不写的 `swirl_max`，只对长条的坑起作用，交回的结果里多一项 `along_line`（17 个点上做到的最大比值）。不写时走原来的程序（84 个坑逐位相同）。开头的说明里“轮数取 50”那一段和新的要求写在了一起。
- `worldmodel/planner/closed_loop.py`：`control` 多读一项可以不写的 `candidates.swirl_blocks`；写了，过线的候选这一步不参加，`HISTORY.json` 的每次决策多两项 `swirl`、`swirl_blocked`。不写时照旧报错停下（两条回归每一步相同）。
- `worldmodel/figures/swirl_bound.py`（新）：两张图。
- `data/20261228_run_scripts/swirl_bound/`：离线核对（`swirl_check.py`）、做配置（`make_configs.py`）、在机器上跑（`run.sh`）、出表（`report.py`）四个脚本和一页说明（`README.txt`）。命令在第 4 节。

**配置。** `configs/vessel_rig.json`：`traps` 里多一项 `swirl_max`（新阵列 0.015，芯片的 helmet 0），多一块 `swirl_tests`（离线核对的两条线、用户试算的设置、两个试验的条数和过关线），`traps_use` 里“记一笔、现在不做”的那句换成了现在的做法；两个试验过线以后，`closed_loop` 里多一项 `on_slopes`（有坡时的默认，68.6）；别的没有动——`traps.solve`（轮数 50 在里面）、漩涡数的检查线、`hold_tests` 都是原来的。11 份闭环配置 `configs/closed_loop_swirl_bound_*.json`（排练 1 份 = 第 67 节丁的排练 + `run_changes.designed.solve.swirl_max`、`candidates.swirl_blocks`、`criteria.stopped_by_error_max`；考试 5 份 = 第 65.6 节新阵列上的考试 + 丁的 `drift` 一节 + 同样两项；`plain_exam` 5 份 = 第 65.6 节的考试 + 同样两项，试验二不过时才用）。默认模型和各份默认配置没有动。

**数据**（`data/20261228_swirl_bound/`，新文件夹；第 64–67 节的记录和数据没有改）：`SWIRL_CHECK.json`（离线核对）、`regression/`、`regression_drift/`、`rehearsal/`（试验一）、`exam/<组>/`（试验二；每条任务一个文件夹）；汇总 `SWIRL_TESTS.json`；`run.log`（开头记着机器上跑的每个程序文件的 md5）、`report.log`、`site.json`。日志里机器的账户名换成了 `<user>`。4 个考试起点这一节的记录不进训练。

**图。** `figures/20261228_swirl_bound/fig_swirl_bound_check.png`（离线核对，说明在 68.3 末尾）、`fig_swirl_bound_tests.png`（两个闭环试验，说明在 68.4 末尾）；各有同名的 `.pdf`。

**核对过的。**

- 求解的回归（不写 `swirl_max`，84 个坑逐位相同）；`least_largest_within` 只管一行的那条路（40 组随机矩阵逐位相同）——已通过（68.3）。
- 控制的回归（不写 `swirl_blocks`，三次被拦停的决策照旧报错、数相同）；写了以后只挡候选、任务继续——已通过（68.3）。
- 离线核对的两条线：漩涡数最大 0.029（线 0.03）；能做到的最大陡度最多降 0.04 %（线 2 %）——已通过（68.3）。
- 照用户试算的设置重算：过线的方向、陡度、带要求以后的漩涡数都和用户的数对上——已通过（68.3）。
- 笔记本上用新配置试跑一条、走一次决策——已通过。上传到机器上的 17 个文件逐个和笔记本上的相同（md5）；机器上原来的 2 个程序先备份了——已通过。跑完以后再对了一次：`run.log` 开头记的 20 个程序和配置文件的 md5 和笔记本上现在的逐个相同。出表的 `report.py` 上传以后在笔记本上又加了一项读数（团心每一步离目标多远），出表用的是笔记本上的这一份，机器上的那一份没有再换（它只读记录，不在机器上跑）。
- 两条闭环回归（每一步相同）——已通过（68.4）。
- 试验一（排练，重跑）：12 条里 11 条到位，没有出事，12 条都跑到底——已通过。
- 试验二（新阵列上平放的考试）：18 条到位，没有出事——已通过。

**没有运行的。** “不带 b、不带积分控制、照新的求解”的 18 条考试（试验二过了线，照清单不用跑）；改动二在闭环里连着起作用的情形（这一轮没有一个候选过线）；两种“不超过”（`vertical_max`、`swirl_max`）同时用的求解（照清单先不做）；“芯片的 helmet + 按需要求解”的闭环；血管里的闭环（B）、管壁的程序、68.7 清单里的任何一项；训练和 68.8 方案里的任何一步。没有做的核对：起点 130063 稳住的那一条最后四步里搬运动作为什么没有顶住推力；本工程和用户的程序在用户的设置下剩下的小差别（0.050 对 0.055）。

**同步。** 清单里写的是这一轮不推送，这一节写完时没有推。用户看过报告以后要求同步（12-28），随后同步到了 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）：这一节的程序、配置、脚本、`data/20261228_swirl_bound/`（每条任务的目标、每次决策的记录、结果、用时全带，运行只带记录、旋钮、样本三个小文件）、两张图（`.png`）、README 和仓库首页。仿真器这一轮没有改。

**等用户定的。**

1. **进血管和补数据的先后。** 程序作者的建议：两件事同时开始——补数据在租的机器上跑（第 67.7 节估计合计 9–10 小时），进血管的程序同时在笔记本上写（68.7 估计约 12–20 小时的工作），血管里的闭环（B）排在补数据全部结束之后；怎么分开见 68.8。说不准的地方：两边都要改 `worldmodel/planner/closed_loop.py`，要照 68.8 说的先后传；补数据的第一条线不过时会停下来问，那时机器是空的，可以先插进 B。
2. **仿真器的程序可不可以改**（管壁；只在笔记本上改，不提交、不推送）。
3. **声压上限在血管里查哪些点**（68.7 第四部分的建议：水平圆面照旧，“竖通道点网”换成对准点周围管腔里的一个球；换了以后离线扫描重做）。
4. **b 五段之间不清零、c 每换一个路标清零，行不行；步数上限按整段路算总数，行不行**（68.7）。
5. **B 的机时**：照这一轮量到的速度，名义上约 2.4 小时、最坏约 4.5 小时，都超过 2 小时的线；到时开始前再问。

## 69. 对第 68 节末尾五件待定事项的答复，和这一轮的两件事——补数据（让模型懂坡）：程序写完、传到租的机器、先试了 24 条分叉，重估机时超过说好的 12 小时就停下来问了；用户随后指出先试里 4 个团用错了起点的那一份（细颗粒的），改用粗的那一份重估是 8.7–10.1 小时，正式的补数据没有开跑，等用户定；进血管的程序第 1–4 项在笔记本上写完：helmet 跟着团平移（不用动仿真器）、声压上限的点换成对准点周围的球（helmet 跟着团走时两条线都过）、管壁（仿真器改了三处，每改完一处回归都是每一步相同）、闭环这一头（连着走、画面跟着团走、进血管的接法），斜着的芯片上和血管里 W1 处各试走了一次，都走到底、记录齐全；“连着走”的试验和血管里的闭环（B）没有跑（2026-12-28；程序、核对、试走、画图都在笔记本上；租的机器上只跑了先试的 24 条分叉，21 分钟）

**这一节做了什么。** 用户 12-28 对第 68 节末尾五件待定的事作了答复（69.1），并定了这一轮两件事同时开始：补数据在租的机器上跑，进血管的程序（第 68.7 节第一部分的第 1–4 项）在笔记本上写；另加一个排在补数据之后的“连着走”试验；B 这一轮不跑。照那份清单做了：① 补数据要的程序、配置、清单、脚本写完，传到租的机器，先试 24 条分叉量速度；重估合计约 17 小时，超过说好的 12 小时，照约定停下来问；用户指出先试里 4 个团用的是细颗粒的那一份存档，而历次造数据和默认模型的训练用的都是粗颗粒的那一份——是程序作者写配置时指错了文件夹；改用粗的那一份以后重估 8.7–10.1 小时；正式的补数据到这一节写完时没有开跑（69.2）。② 进血管的程序四项依次写完，每改完一处用同一条回归任务核：helmet 平移（69.3）、声压上限查哪些点和离线扫描（69.4）、管壁（69.5）、闭环这一头和两次短的试走（69.6）。③ “连着走”试验的配置写好、机时估了，没有跑（69.7）。几个词：“粒子”= 仿真里拼出一个团的小球，每个粒子代表一小撮泡（粗 = 一个粒子 64 个泡，细 = 16 个泡；同一个团用细的拼，粒子多 4 倍，算得慢）；“自由漂移”= 关一步声，这一步团心挪了多少（第 67.7 节）；“三角面”= 血管的管壁在数据里是由一片片小三角形拼成的；“切口”= 这一段血管被截断的三个端头，那里没有管壁；“对准点”= helmet 的 16 片圆片共同对着的那一点。

**没有训练，没有造训练数据（先试的 24 条分叉以外），没有换默认模型，没有加声压，没有调任何定下的数（`swirl_max`、轮数、Ki、40 微米、mix、各条过关线）。** B 没有跑；“连着走”的试验没有跑。仿真器只在笔记本上改了管壁这一件事，没有提交、没有推送；租的机器上那一份仿真器没有动过（开始前的校验和记下了）。进血管的程序都留在笔记本上，没有传到租的机器。第 64–68 节的记录和数据没有动，新东西都在新的文件夹里。没有推送。

### 69.1 定下的（用户 12-28 对第 68 节末尾五件事的答复，和这一轮的安排；数写在 `configs/vessel_rig.json` 的 `wall`、`route_tests` 和 `configs/slope_forks.json` 里，旁边各有一句说明）

| 第 68 节末尾的事 | 用户的答复 | 记在哪 |
|---|---|---|
| 进血管和补数据的先后 | 同时开始。租的机器上那一份仿真器从头到尾不动，开始前和全部结束时各记一次校验和；`worldmodel` 的改动，补数据要的先写完先传，进血管的留在笔记本上，等补数据的闭环跑完再传。补数据的第一条线不过时停下来报数，那时机器空着也不插进 B 或别的试验 | 69.2 |
| 仿真器可不可以改 | 可以，只为管壁；只在笔记本上改，不提交、不推送；每改完一处用 `move_130055_model` 那条回归任务核，必须每一步相同，不同就停在那一处报 | 69.5 |
| 声压上限在血管里查哪些点 | 水平圆面照旧，“竖通道点网”换成对准点周围半径 400 微米的一个球，间隔照旧；换完把第 68.3 节的离线扫描在新的点上重做，两条线照旧（漩涡数不超过 0.03、陡度最多降 2 %）。另加两个读数：新的点上能做到的最大陡度和现在的并排（低 10 % 以上就停下来报）；顺手多算“只取对准平面以下的半个球”。默认先用整个球，用哪种用户看了数再定 | `helmet.cap_points`；69.4 |
| b 五段之间不清零、c 每换一个路标清零、步数上限按整段路算总数 | 同意，作为起点；三条都没有在连着跑的情形下验过，所以加“连着走”的试验 | `worldmodel/planner/legs.py`；69.6、69.7 |
| B 的机时 | 到开跑前再问 | — |

**这一轮的安排（同一份答复）。** 补数据：照第 67.7 节的方案和第 68.8 节的四条线；机时同意约 9–10 小时，先试的 24 条分叉量到速度以后重估，重估合计超过 12 小时先停下来问；自由漂移这个输入训练和闭环里用同一种量法；默认模型不换，新模型另起名字存；4 个考试起点一条不进训练；第一条线不过就停下来报数，不从头训、不改方案。进血管的程序：第 1–4 项写完、回归做完就停，不跑 B。“连着走”的试验：排在补数据全部结束、校验和对过以后，在租的机器上跑；过关线跑之前定——① 全部跑到底，没有出事；② 最后一个路标在步数上限内进 20 微米的圈；机时超过 2 小时先问。不要做的：不跑 B；不加大声压上限；不改已经定下的数；哪条线不过，不换做法、不调数重跑，停下来报；不改第 64–68 节的记录和数据；仿真器的改动不提交、不推送；不推送；不碰真机。

### 69.2 补数据：程序写完、传了、先试了 24 条；起点指错了一份；正式的没有开跑

**写了什么（6 个程序、3 份配置、6 份清单、3 个脚本，共 18 个文件，都传到了租的机器，逐个核对过和笔记本上的相同）。**

- **模型多一项输入“自由漂移”**（`worldmodel/model/net.py`，配置的 `features.free_drift`）：沿、横两个数，微米/步，接在每个团的记录那一层，每个团的输入从 149 个数变成 151 个。不写这一项时和以前一样（默认模型不读它）。
- **训练里这个数从哪来**（`worldmodel/model/data.py` 的 `free_drift`）：同一个起点、同一个坡度下“16 片全关”的那条分叉的**头一步**里团心挪了多少。**和闭环里是同一种量法**（都是“关一步声，这一步团心挪了多少”），不是几步的平均。用户问一步的数和平均差多少，量到的三处：130023（2.5°）头一步 3.5 微米、6 步平均 3.47；小团 1335（2.5°）1.9 对 1.92；130055（10°，笔记本上试的）20.08 对 19.39。平放的样本这一项是 0。
- **带坡的分叉怎么造**（`worldmodel/planner/fork_states.py` 的 `slopes`，`worldmodel/datagen/generate.py`）：每个（起点, 坡度）做 43 种分叉，每种 6 步——全关 1 种；保持用的 10 个候选过团心的 10 种；它们沿通道往前、往后各偏开一次的 20 种；三对的圆坑横着偏开的 4 种；搬运（四个方向 × 两个提前量）8 种。每一步声阱重新相对团那一刻的中心摆，和闭环里的走法相同。候选号从 183 起（183 + 43 × 第几个坡度，一共 11 个坡度：−12.5° 到 +12.5°，每 2.5° 一个）。
- **闭环里怎么量、怎么用**（`worldmodel/planner/closed_loop.py`）：任务开头关一步声量一次，以后每次挑到全关就更新；每次决策把它交给模型；记录里每次决策多一项 `free_drift`（交给模型的数、它是哪一步量的、量完以后又走了几步）。另有不跑仿真的离线重算（`retold`：在一遍已有的闭环的每次决策上，用另一个模型重算预测）。
- **接着训**（`worldmodel/model/train.py`、`configs/unit_free_drift.json`、`configs/model_field_unit_free_drift.json`）：从默认模型同一个种子的权重接着训，多出来的 2 列权重从 0 开始；新模型另存 `models/20261228_unit_free_drift`，默认模型不动。
- **四条线里只读样本就能算的两条**（`data/20261228_run_scripts/free_drift/lines.py`）：算法在任何数据出来之前写死在它的开头。有一处是程序作者定的细节：“全关”这一种不算量自由漂移的那一步——那一步交给模型的数就是它自己的答案，闭环里那一步也不让模型答；那一步另报，不设线。
- 四套起点（`configs/slope_forks.json`）：12 个进训练的 130 微米起点 × 4 个坡度 × 43 条 = 2,064 条，加平放时偏开的 12 × 24 = 288 条；24 个小一些的起点 × 2 个坡度 × 25 条 = 1,200 条；4 个考试起点 × 5°、10° × 43 条 = 344 条（单放一个文件夹，不进训练）。合计 3,896 条分叉。

**核对过的**：这 6 个程序改完以后，回归任务和改之前的底每一步相同（69.5 的表第一行）；笔记本上试算了几条分叉、合成样本、过了一遍 `lines.py`，程序走得通；上传的 18 个文件逐个和笔记本上的相同（md5），机器上原来的 6 个程序先备份了；租的机器上仿真器 70 个文件的校验和在开始前记下了（`data/20261228_free_drift/SIMULATOR_MD5_before.txt`）。

**先试的 24 条分叉**（租的机器，19:04–19:25 UTC，21 分钟；`data/20261228_free_drift/pilot/PILOT.json`）：

| 先试的 | 粒子数 | 同时算几条 | 每条分叉（6 步）用时 | 状态 |
|---|---|---|---|---|
| 起点 130023、2.5° 的头 16 条（显卡开关打开） | 1,156 | 16 | 平均 706 秒，最快 460 秒，最慢 1,245 秒 | 16 条都算完 |
| 小团 1335、2.5° 的头 8 条（处理器） | 56 | 8 | 75–85 秒 | 8 条都算完 |

照这个速度推，合计约 16.8 小时，超过说好的 12 小时，照约定停下来报了，没有接着跑。

**起点指错了一份（用户指出的，12-28）。** 130023、130031、130039、130047 这 4 个团有两份存档：`data/20261219_large_targets`（1,156 个粒子，细）和 `data/20261219_large_targets_coarse_check`（289 个粒子，粗；直径 133.13、126.50、139.29、127.43 微米）。12-20 以后每一轮造数据（`new_action_forks_large_130`、`transport_forks`、`two_step_forks`、`lead_forks`）和默认模型的训练记录（`COUNTS.json`）用的都是粗的那一份。这一轮的 `configs/slope_forks.json` 把这 4 个团指到了细的那一份——**是程序作者写配置时指错了文件夹，不是有意的选择**；清单里其实记着每个起点的粒子数，估机时的时候没有看。后果：先试的 16 条大团分叉不是方案里的分叉，不进训练；按它推的 16.8 小时作废。小团的 8 条没有问题。粗的那一份存档还在租的机器上（核过：4 个团都是 289 个粒子，分叉的步是 3、3、6、6）。

**改用粗的那一份、12 个起点全算，重估 8.7–10.1 小时**（程序作者的估算，记在同一个 `PILOT.json`）：大团的分叉 2,696 条（进训练的 2,352 + 考试起点的 344）5.9–7.3 小时；小团的 1,192 条在旁边同时算，3.5 小时，不另占时间；训练 1.5 小时；判据和重标范围 0.25 小时；闭环 1.0 小时。没有量过的：289 个粒子的分叉在这一轮的设置下（显卡开关、16 条同时算）每条多久——上面是按第 68 节闭环 16 条同时跑时每步 21–26 秒推的，偏高的一头；大团和小团同时算互相拖慢多少。开跑后先量头 16 条粗颗粒分叉的真实速度，合计超过 12 小时就再停下来报。

**现在停在哪。** 用户的话是“先不要开跑……回答之前不要造数据，也不要重造起点”。答复给了以后还没有收到开跑的指示，所以：`configs/slope_forks.json` 的 `large_a` 还指着细的那一份、`lists/FORK_STATES_large_a.json` 还是照它出的（开跑前要改回粗的、重出这一份清单再传）；租的机器上先试的 16 条细颗粒分叉还在 `data/20261228_slope_forks/runs/` 里（开跑前要挪到单独的记录文件夹，不然会被并进训练集）；机器空着，没有别的东西在跑。

### 69.3 进血管的程序，第 1 项：helmet 整体平移，跟着团走

**哪种做法不用动仿真器（用户要先报的一句）：把交给仿真器的圆片清单整体平移。** 圆片清单本来就是仿真器每一步的输入，仿真器一个字不用改。另一种做法（算声场时把粒子的位置减去对准点）要改仿真器里算声场的那一步，没有用。

配置里写 `run_changes.helmet.follows` 才起作用；不写 = helmet 不动，和以前逐位相同。写了以后，每个控制步开始时 helmet 整体平移，对准点落在团此刻的中心上。动的几处：

| 哪一处 | 怎么改的 | 在哪 |
|---|---|---|
| 仿真里算声场的那一步 | 这一步用的圆片清单 = 原来的清单每片的中心加上对准点（朝向不变） | `worldmodel/datagen/helmet.py` 的 `aim_point`、`moved`；`generate.py` 的 `in_parts` |
| 旋钮怎么解（按需要求解） | 都在 helmet 自己的坐标里算：坑底 = 声阱要摆的点 − 对准点。helmet 跟着团走时坑底总在对准点附近（最多偏 40 微米），而且和对准平面同高 | `worldmodel/datagen/designed.py`、`planner/pits.py`（没有改算法） |
| 模型的声场公式层 | 团的位置换成相对对准点的（“团的位置 − 对准点”处取声场）；模型接着往后推时，用它自己说的团心当下一步的对准点 | `worldmodel/model/net.py` 的 `helmet_place`；`closed_loop.py` 的 `first_inputs`、`rolled_on` |
| 漩涡数在哪儿核 | 在对准点上（= 团心） | `closed_loop.py` 的 `offer_swirl` |
| 候选的方向 | “沿通道”换成路线在这一段的前进方向（第 4 项里一起写的，69.6） | `closed_loop.py`、`planner/legs.py` |

对准点取的是仿真里团此刻的中心（粒子的位置按泡数加权，就是历来摆声阱用的那一个点）：水平的两个数相当于俯视相机给的，高度相当于侧视相机给的，**都不带测量误差**——第 68.7 节记过“侧视相机的高度在仿真里不加噪声”，这里照做；没有另写一台侧视相机的成像。记录里每次决策多一项 `helmet_at_m`（这一次 helmet 对准的点）。

**回归**：helmet 不动时走的是同一段程序，回归任务和底每一步相同（69.5 的表）。helmet 真的跟着团走的情形在 69.6 的两次试走里跑过。

### 69.4 第 2 项：声压上限查哪些点；离线扫描在新的点上重做

“声压上限”= 求解时要求查的那些点上声压都不超过定下的上限。查的点原来有两处：坑底周围 400 微米的水平圆面，和薄片芯片的“竖通道点网”（5,676 个点）。血管里没有竖通道，照用户的答复后一处换成“对准点周围半径 400 微米的一个球”（间隔 50 微米，2,109 个点）；另算一种“只取对准平面以下的半个球”（1,153 个点）。配置里写 `helmet.cap_points`（`"sphere"` 或 `"lower_half_sphere"`）才换，不写 = 竖通道点网，和以前逐位相同。球在 helmet 自己的坐标里是固定的，每个音调只算一次。

扫描的做法同第 68.3 节（`data/20261228_run_scripts/vessel_programs/cap_points_scan.py`，结果在 `data/20261228_vessel_programs/cap_points/CAP_POINTS_SCAN.json`；不跑仿真、不跑模型）：新阵列，长条的坑解到“能做到的最大陡度”，36 个零线方向（每 5°），带 `swirl_max`（0.015）和不带各解一遍。坑底的位置扫了两套：第 68.3 节原样的 8 处（helmet 不动，坑底离对准点最远 300 微米）；和 helmet 跟着团走时的 9 处（坑底在对准平面上，对准点 1 处、离它 40 微米的一圈 8 处——闭环里坑最多偏开团心 40 微米）。

| 坑底的位置 | 查上限的点 | 能做到的最大陡度（最低 / 中位数 / 最高） | 漩涡数最大（线 0.03） | 陡度最多降（线 2 %） | 两条线 |
|---|---|---|---|---|---|
| helmet 跟着团走（9 处） | 竖通道点网（现在的） | 3.77 / 3.87 / 3.92 | 0.0032 | 0 | 都过 |
| 同上 | 整个球 | 3.89 / 3.97 / 4.03 | 0.00035 | 0 | **都过** |
| 同上 | 下半个球 | 3.89 / 3.97 / 4.03 | 0.00035 | 0 | **都过** |
| 第 68.3 节的 8 处（helmet 不动） | 竖通道点网（现在的） | 3.79 / 3.88 / 3.92 | 0.0287 | 0.04 % | 都过（和第 68.3 节的 288 个数逐位相同） |
| 同上 | 整个球 | 3.78 / 3.92 / 4.03 | 0.0301 | 1.14 % | 漩涡数那条**不过**（比线高 0.0001） |
| 同上 | 下半个球 | 3.84 / 3.94 / 4.03 | 0.0326 | 2.18 % | 两条都**不过** |

- **用户要的第一个读数（最大陡度和现在的并排）**：新的点上没有变低，中位数还高了一点（3.97 对 3.87）。逐个坑比（同一个位置、同一个方向），新的 ÷ 现在的：整个球最低 0.990–0.999，下半个球最低 0.983–1.000；**没有一个坑低 10 % 以上**，不触发“停下来报”。
- **用户要的第二个读数（整个球和下半个球并排）**：helmet 跟着团走时两种几乎一样（陡度 3.89–4.03 对 3.89–4.03，漩涡数 0.00035 对 0.00035）。
- **怎么读**（程序作者的判断）：进血管和“连着走”里 helmet 都跟着团走，那种位置上两种取法两条线都过、余量很大（漩涡数比线小近百倍）。不过线的两行是“helmet 不动、坑底离对准点最远 300 微米”的情形，球管不到那么远的坑；那不是这两种取法要用的场合。没有因此改任何数。配置里现在照用户说的默认用整个球（`configs/vessel_rig.json` 的 `route_tests.helmet`）；最后用哪种等用户定。

### 69.5 第 3 项：管壁（仿真器改了三处，只在笔记本上，没有提交）

**原来是什么样。** 仿真器里的壁只有薄片芯片竖通道的四块大平面，所有粒子共用这四块。血管的管壁是 13,388 个小三角面拼的（`data/20261227_vessel_scene/branches_descend/wall.npz`），不能照搬。

**改成什么样：每个粒子有自己的一组平面。** 薄片芯片 = 每个粒子都拿同样的四块平面，数和算法都和原来一样，所以结果逐位相同；血管 = 每个粒子拿离它最近的 24 个三角面各自给的一块平面。动了三处（用户定的“每改完一处回归一次”就是照这三处分的）：

| 哪一处 | 改了什么 | 文件 |
|---|---|---|
| 3a 接触计算 | 壁从“所有粒子共用的几块平面”改成“每个粒子自己的几块平面”（粒子数 × 块数）；函数的参数表没有变 | `native/contact_step.cpp`、`microbubble/contact.py` |
| 3b 算阻力时“贴着墙”的那一处 | 壁可以是大家共用的（芯片，4 块），也可以是每个粒子自己的（血管：弯的管壁算一面墙，取这个粒子最近的那块平面）；粘成一块的粒子，这一块贴的墙的朝向取块里离墙最近的那个粒子的 | `microbubble/hydrodynamics.py` |
| 3c 腔体和“走到尽头就离场” | 新的腔体 `MeshCavity`（三角面的管壁 + 三个切口）；芯片的腔体多一个同名的函数交出原来的四块平面；推进一步时每个小步向腔体要一次平面 | `microbubble/geometry.py`、`microbubble/integration.py` |

**一个三角面给粒子的是哪块平面（和第 68.7 节写的“三角面所在的平面”不一样，程序作者改的，理由如下）。** 取三角面上离粒子最近的那一点，平面过这一点、垂直于“粒子 → 这一点”的连线。粒子正对着这个三角面时，这就是三角面自己所在的平面；粒子在它旁边时，是一块把整个三角面挡在另一侧的平面。为什么不直接用三角面所在的整块平面：整块平面是无限大的，管壁往里凹的地方（比如管顶的线先降后升、约 3 毫米处坡度由负变正的那一段），稍远处三角面的整块平面会切进管腔里，粒子明明在管腔里，却被算成“已经穿到这块平面外面”，仿真当场报错停下。取最近点的平面不会有这个毛病：粒子不在这个三角面跟前，这块平面就管不到它。另有一个细节：相邻的三角面共用一条边或一个角时，几块平面会落在同一点上（相差不到 1 纳米），只留一块，不然粒子贴壁时壁对它的减速会被重复算。

**三个切口**（这一段血管被截断的三个端头）：每个切口在中心线上往里退一个管腔半径的地方立一块出口面，粒子过了它就离场（同芯片上“走到有壁那一段的尽头就离场”）。往里退是因为切口处的三角面参差不齐（三个切口的边沿着管子方向前后各差 0.17–0.43 毫米），退一个半径以后出口面的外侧才不会有没壁的缺口。

**回归（每改完一处跑一次，同一条任务：`configs/closed_loop_slope_regression.json` 的 `move_130055_model`，笔记本上 4 次决策、8 步；比的是每次决策挑的候选、状态、量到的变化、模型说的变化、每个候选的打分，全部逐位相同才算相同）。** 底 = 这一轮动手之前的程序在笔记本上跑的一遍（`data/20261228_vessel_programs/laptop_baseline/`）。笔记本和租的机器算出来的数不是逐位相同（第 57 节），所以笔记本上的回归只和笔记本上的底比。

| 改完哪一处 | 记录（`data/20261228_vessel_programs/` 下） | 和底比 |
|---|---|---|
| 补数据的程序（自由漂移这项输入，闭环里量自由漂移）；同一份程序连跑两遍 | `regression_free_drift_code/`、`regression_free_drift_code_repeat/` | 每一步相同 |
| 第 1 项 helmet 平移（helmet 不动时走同一段程序）、第 2 项（不写新的点） | `regression_helmet_at_origin/` | 每一步相同 |
| 第 4 项 连着走 | `regression_route_code/` | 每一步相同 |
| 第 4 项 画面跟着团走 | `regression_view_follow_code/` | 每一步相同 |
| 第 3 项 3a 接触计算 | `regression_wall_3a_contact/` | 每一步相同 |
| 第 3 项 3b “贴着墙”的阻力 | `regression_wall_3b_resting/` | 每一步相同 |
| 第 3 项 3c 腔体、离场、推进一步 | `regression_wall_3c_cavity/` | 每一步相同 |
| 第 4 项 进血管的接法（全部写完以后） | `regression_vessel_side/` | 每一步相同 |

**另外核对过的（都在笔记本上，不花机时）：**

- 3a 改完以后新的库确实重新编译并用上了（回归开始时新出了一个编译文件夹）。
- 3b：同一组平面用“大家共用”和“每个粒子各一份”两种写法喂进去，五种阻力算法下结果相同；新的和改之前的那一份程序比，150 组编出来的情形逐位相同（其中 49 组里有粒子贴着墙）。
- 仿真器自己带的那条“贴着通道壁的泡被壁挡住”的测试：通过。
- 最近点算得对不对：400 组里，程序算的最近距离从不比密密取点量到的更长（相差不超过 0.84 微米，是取点的间隔造成的）。
- **粒子穿不穿壁**：150 个粒子放在 W1 的管顶下，朝上、朝上带横、朝上带顺着管子三种推法各推 300 个小步，粒子和管壁之间的缝最小是负的一百万分之一到二微米（仿真器“硬碰硬”的容许是 0.001 微米），求解都正常收敛，数都是有限的——没有穿壁（`data/20261228_vessel_programs/simulator_wall_change/MESH_WALL_CHECK.json`）。
- 取 24 个三角面够不够：离线数了一遍，真正最近的那个三角面总在“中心最近的 9 个”里；离最近距离 20 微米以内的三角面最多排到第 20 个（99.9 % 在前 13 个里）。
- 多花多少时间（第 68.7 节没量过的第 ① 项）：每个小步找一次平面，289 个粒子 4.6 毫秒（150 个 2.4 毫秒，1,156 个 21 毫秒）；笔记本上一个小步一共约 110 毫秒，所以多约 4 %。血管里的试走每个控制步 28–29 秒，芯片上是 27–28 秒（69.6）。

**这一段血管的管壁在数据里是什么样（进血管以前值得知道的，只是读数）。** 13,388 个三角面、6,742 个顶点；三角面的边长 24–274 微米，**中位数 164 微米，和团（约 138 微米）差不多大**——团感觉到的管顶不是光滑的圆弧，是一片片斜面拼的；管腔直径 1.258 毫米；三角面的朝向都朝外（核过）；三个切口共有 98 条没有邻居的边。

仿真器这一轮的改动一共五个文件、加 204 行减 62 行，和改之前的差别存在 `data/20261228_vessel_programs/simulator_wall_change/WALL_CHANGE.diff`（仿真器的工程里本来就有三千多个没提交的改动，靠这份差别认这一轮动了什么）。没有提交，没有推送，没有传到租的机器。

### 69.6 第 4 项：闭环这一头——连着走、画面跟着团走、进血管的接法；两次短的试走

**连着走**（`worldmodel/planner/legs.py`，新）。一条任务写成路线上的一列点和按次序的各段：稳住的一段（在这个点稳住若干步）、搬的一段（搬到这个路标）。闭环每次决策先问“此刻在哪一段”，把这一段当成以前的一条任务来做：稳住的一段 = 一条“稳住若干步”的任务，搬的一段 = 一条“搬到这个路标”的任务。挑动作的办法、b、积分控制、漩涡检查都是原来的，没有动。候选里“沿通道”的方向取这一段的前进方向；没有路线的任务照旧是芯片的竖通道，走的是同一段程序。

各样量在换段时怎么办（用户定的起点）：**b 整条任务不清零；c 在要去的点换了的时候清零**（搬到最后一个路标以后接着在同一个点稳住，点没有换，c 留着）；**搬运的步数各段合起来数**（路标个数 × 每个路标 20 步），用完还没走完就结束、算不成功；稳住的段各数各的。

**换路标的规则（用户要写清楚的；程序作者认为对的做法和理由）：**

- 稳住的一段：走满它的步数就换。
- 搬的一段：团心进了这个路标 20 微米的圈就换。
- 中间的路标（后面紧接着还是搬）另加一条：团心沿前进方向已经过了它，也换，不要求进圈。
- 一程的最后一个路标（后面是稳住，或者没有下一段）：只认进圈。
- 理由：中间的路标只是给路线定步子的。顺着推力时团会冲过去，要它退回来进圈是逆着推力白走，而下一个路标本来就会把它带回线上。最后一个路标是要停住的地方，过了头必须回来，所以只认进圈。换段只看位置、不看形状：搬的时候只管位置（和以前的搬运任务一样），形状由后面稳住的那一段照原来的做法管。

**画面跟着团走**（`run_changes.camera.follows`）：每个控制步开始时把俯视的画面平移到团在画面正中（挪整数个像素）；样本里团的位置仍记在固定的坐标里。芯片上 1.0 毫米的路线和血管里几毫米的路线都超出原来固定画面的范围，所以要它。

**进血管的接法**（`worldmodel/vessel/lumen.py`，新；配置里写 `run_changes.chip.vessel`）：通道换成这一段血管——管壁的三角面是硬壁，三个切口处粒子离场。起点还是芯片上压好的那个团，它的存档不动；每条任务把血管平移过来，让路线的第一个点（W1 处的团心：管顶下 65 微米）正好落在团心上。浮力竖直向上，坡度由血管自己的形状来，不再写 `simulation.tilt_deg`。路标 = 力的账那条路线（沿管顶的线）每 0.2 毫米一个点。

**每次决策的记录多了什么**（用户点名的三样在内）：`free_drift`（交给模型的自由漂移、它是哪一步量的、量完以后又走了几步；只有带这项输入的模型才有）、`drift_um`（b）、`integral_um`（c）、`route`（对着第几段、第几个点、这一段走了几步、搬运一共走了几步、团心沿前进方向超过上一个要去的点多少、离它多远）、`helmet_at_m`（helmet 对准的点）；进血管的任务另有 `lumen_top_above_um`（团心竖直往上离管壁多远）。汇总的程序（`legs.py` 的 `report`）出两条过关线和“连着走”清单里只报的各项。这一轮照用户说的没有加“定时重量自由漂移”。

**笔记本上跑一条闭环任务要多久（第 68.7 节没量过的第 ② 项）。** 回归任务（8 步）单独跑 210–219 秒，每步约 27 秒；2–3 条同时跑时 358–443 秒。连着走的任务单独跑每步 27–28 秒，两条同时跑 25–39 秒；步数多了以后没有看到明显变慢（每步要把留着的画面重读一遍，第 31 步时约 1 秒）。

**试走一：斜着的芯片上（不算成绩，只看程序走不走得通、记录全不全）。** 起点 130055，斜 10°，新阵列，helmet 和画面跟着团走，整个球，默认模型，b + 积分控制；稳住 4 步 → 2 个路标（各 200 微米）→ 稳住 4 步；顺着推力、逆着推力各一条（`data/20261228_vessel_programs/route_trial/`，两条同时跑 15 分钟）。

| | 顺着推力 | 逆着推力 |
|---|---|---|
| 怎么结束的 | 各段走完 | 各段走完 |
| 一共几步；两个路标各用几步（上限合计 40） | 20；6、6 | 28；9、11 |
| 两次稳住：4 步里几步在圈里；结束时离要稳住的点 | 3 步、8.6 微米；3 步、10.4 微米 | 3 步、8.6 微米；2 步、23.0 微米 |
| 沿前进方向冲过要去的点最远多少：路标；稳住的点 | −5.0 微米（没有冲过）；+20.1 微米 | +8.2 微米；+1.4 微米 |
| 换段时的 b（沿通道） | 13.8、11.1、10.5 微米 | 13.8、14.6、15.8 微米 |
| c：要去的点换了时清零了没有；最后一个路标接稳住时留着没有 | 清零了（6.0 → 0）；（那时 c 本来是 0） | 清零了（6.0 → 0、22.5 → 0）；留着（17.3 → 14.5，没有归 0） |
| 每个动作预测和实际差多少：只用模型；加上 b（中位数 / 最大） | 21.5 / 32.7；5.6 / 12.2 微米 | 17.0 / 36.0；5.6 / 14.4 微米 |

记录齐全（`route`、`drift_um`、`integral_um`、`helmet_at_m` 每次决策都有；画面每步挪的都是整数个像素，最多挪开 426 微米）。两条都是两步的短稳住，上面的数不拿来对过关线；“稳住 +20.1 微米”是开头关声的那一步团顺着推力滑的。每次稳住的头一个动作是控制器自己挑的“全关”（那时团就在要稳住的点上），不是程序硬塞的。

**试走二：血管里 W1 处（第 68.7 节第 4 项的回归里写的“在 W1 处试走几步看记录全不全”；不是 B，不算成绩）。** 起点 130055 放在 W1，默认模型，设置同上（没有 `tilt_deg`）；稳住 4 步 → 沿管顶的线 2 个路标 → 稳住 4 步（`data/20261228_vessel_programs/w1_trial/`，一条，11 分钟）。

- **走到底了**：各段走完，22 步；两个路标用了 8 步、6 步；没有出事，没有粒子离场，没有分裂，没有候选被漩涡检查挡掉，仿真没有报错。
- **记录齐全**：`route`、`drift_um`、`integral_um`、`helmet_at_m`、`lumen_top_above_um` 每次决策都有。
- **团贴着管顶走**：团心离管顶，放下时 65.0 微米（放的位置），第一步以后 40.9 微米，此后一直在 40.9–49.1 微米——团自己浮上去贴住了管顶（团的上沿比团心高约 41 微米）。
- **关声的一步团滑了 35 微米**（沿、横各约 −25 微米，是往回滑；W1 处坡约 3°）；后面稳住时挑到一对的坑的两步，模型说不动，实际各滑了 26–27 微米。和第 64.4 节力的账估的 W1 处每秒 0.23–0.30 毫米（每步 23–30 微米）对得上。
- 两次稳住：4 步里 1 步、2 步在圈里，结束时离要稳住的点 8.0、15.3 微米（步数太少，不对线）。
- 每个动作预测和实际的差：只用模型，中位数 8.7 微米、最大 54.0；加上 b，中位数 13.6、最大 53.3——**在这一条上加 b 没有变好**（芯片上的那两条是从 17–22 降到 5.6）。三对的长条坑偏开去拉着团走的那些步，模型说的和实际的接近（例如第 7 步：模型说横着走 37.0、沿着走 6.0 微米，实际 37.3、−1.9）；差得大的是一对的坑的那几步（模型说不动，实际滑走）和每次换了坑的头一步。

**怎么读这次试走（程序作者的判断，只是一条 22 步的任务，不是结论）。** 程序这一头是通的：管壁挡得住、团贴着管顶、路线换段、记录都对。值得用户知道的一件事是**同样的坡，团在血管里比在芯片上滑得快得多**：芯片上斜 10° 关一步声滑 20 微米，血管里约 3° 就滑 26–35 微米。原因在仿真器“团在窄通道里走得慢”的那条修正上（核过它的数）：150 微米高的芯片通道里，138 微米的团被算成慢 4.94 倍；1.26 毫米的管腔里只慢 1.13 倍——同样的力，团在血管里快约 4.4 倍。这不改变“声阱拉不拉得住”（那是力和力比，第 64、65 节的账算的就是它），改变的是**每一步里事情发生得有多快**：照力的账，路线最陡的 W2 一带关一步声团会滑 64–93 微米。芯片上斜 10° 的各次试验（包括排在后面的“连着走”）验的是力顶不顶得住，验不到这个速度。默认模型没见过这么快的团（训练样本全在 150 微米高的通道里），b 是按“每步差不多同一截”设计的，在这一条上没有帮上忙。这些都只报，没有因此改任何东西；要不要在 B 之前为它做点什么，等用户定（69.8）。

图：`figures/20261228_vessel_programs/fig_vessel_programs.png`（a 带 `swirl_max` 时能做到的最大陡度对零线的方向，helmet 跟着团走的 9 处里最低的，三种查上限的点各一条线；b 带 `swirl_max` 时漩涡数最大多少，两套位置 × 三种取法，点线 = 0.03 的线；c 同一个坑上的最大陡度 ÷ 现在的，点 = 中位数、竖线 = 最低到最高，点线 = “低 10 % 就停下”；d 芯片上的试走：团心沿路线走了多远对第几步，灰带 = 每个路标前后 20 微米，三角 = 换段；e 同两条：b（实线）和 c（虚线）沿通道的分量；f 同两条：每个动作预测和实际的差从小到大排开，细线 = 只用模型，粗线 = 加上 b；g 血管里的试走：俯视的团心轨迹，圆 = 路标 20 微米的圈；h 管顶比团心高多少对第几步；i b 的两个分量和 c 的长度；j 预测和实际的差，排法同 f）。同名的 `.pdf` 在旁边。

### 69.7 “连着走”的试验：配置写好了，没有跑

- **设置**（`configs/closed_loop_route_10deg.json`，`data/20261228_run_scripts/legs_in_a_row/make_configs.py` 从第 68 节排练的配置出的）：薄片芯片、新阵列、helmet 和画面跟着团走、按需要求解（`swirl_max` 0.015、50 轮）、漩涡检查只挡候选、b + 积分控制（mix 0.5、Ki 0.5、40 微米）、斜 10°；4 个考试起点 × 顺着推力、逆着推力 = 8 条；每条：稳住 20 步 → 连着搬 5 个路标（每 0.2 毫米一个，共 1.0 毫米）→ 稳住 20 步；搬运最多 100 步。声压上限查整个球（用户说的默认）。
- **通道够不够长（用户要先看了报的）：够，5 个路标不用减。** 芯片有壁的那一段竖通道沿通道从 −2.65 到 +1.615 毫米，4 个起点都在 0 附近，往前、往回各 1.0 毫米都在里面。
- **机时的估计**（程序作者的估算，没有量过）：8 条同时跑每步约 20 秒（按第 68 节量到的 4 条同时 13–15 秒、16 条同时 21–26 秒之间取）；每条名义 80 步、最多 140 步，所以默认模型的一遍约 0.5–0.8 小时；新模型过了四条线再跑一遍的话合计约 0.9–1.6 小时——在 2 小时的线以内。每条任务留着的画面约 4.6 MB 一步，140 步约 650 MB，8 条约 5 GB；开跑前要先看租的机器上的硬盘够不够。
- **用哪一份仿真器**：到时候照清单办——管壁的改动已经写完、回归过了，所以可以用改过的那一份；但它只能在补数据全部结束、校验和对过以后才传到租的机器，上传前后核校验和、跑回归。报告里会写明用的是哪一份。
- **这个试验验得到、验不到什么**（程序作者的判断）：验得到连着跑的程序、顺着推力连着走拦不拦得住、搬完紧接着稳住稳不稳、b 不清零和 c 清零这两条；验不到 69.6 说的“血管里每一步滑得快 4 倍多”——芯片的通道高度是固定的。

### 69.8 程序、配置、文件；核对过的；没有运行的；同步；等用户定的

**程序（世界模型这一份工程）。**

- 补数据（已传到租的机器）：`worldmodel/model/net.py`、`model/data.py`、`model/train.py`、`datagen/generate.py`、`planner/fork_states.py`、`planner/closed_loop.py`（69.2）。
- 进血管（只在笔记本上）：`worldmodel/datagen/helmet.py`（`sphere_grid`、`cap_grid`、`aim_point`、`moved`）、`datagen/designed.py`、`datagen/generate.py`（helmet 和画面跟着团走；`apparatus` 按配置给出芯片或血管的腔体）、`datagen/samples.py`、`datagen/camera.py`、`datagen/chip.py`、`model/net.py`（`helmet_place`）、`planner/closed_loop.py`、`planner/legs.py`（新）、`vessel/lumen.py`（新）、`vessel/__init__.py`。`generate.py`、`closed_loop.py`、`net.py` 两边都改了：传到租的机器的是只带补数据改动的那一份，带进血管改动的留在笔记本上，等补数据的闭环跑完再传。
- `worldmodel/figures/vessel_programs.py`（新）：这一节的图。
- 脚本：`data/20261228_run_scripts/free_drift/`（`forks.sh`、`train.sh`、`lines.py`）、`legs_in_a_row/`（`make_configs.py`、`laptop_trial.sh`）、`vessel_programs/`（`laptop_regression.sh`、`cap_points_scan.py`、`make_w1_trial.py`），各有一页 `README.txt`。命令在第 4 节。

**程序（仿真器，只在笔记本上，没有提交、没有推送）。** `native/contact_step.cpp`、`microbubble/contact.py`、`microbubble/hydrodynamics.py`、`microbubble/geometry.py`、`microbubble/integration.py`（69.5）。

**配置。** `configs/vessel_rig.json`：多一块 `wall`（每个粒子取 24 个三角面、切口往里退 1 个半径、出口面管 2 个半径以内）、一块 `route_tests`（“连着走”试验和两次试走的数）；别的没有动。新的：`configs/slope_forks.json`、`configs/model_field_unit_free_drift.json`、`configs/unit_free_drift.json`（补数据）；`configs/closed_loop_route_10deg.json`、`closed_loop_route_trial.json`、`closed_loop_route_w1_trial.json`（连着走）。默认模型和各份默认配置没有动。

**数据**（都是新文件夹）：`data/20261228_free_drift/`（清单 `lists/`、先试的记录 `pilot/PILOT.json`、仿真器开始前的校验和）；`data/20261228_vessel_programs/`（回归的底和 9 遍回归、`cap_points/`、`route_trial/`、`w1_trial/`、`simulator_wall_change/`）。每条闭环任务的 `TASK.json`、`RESULT.json`、`HISTORY.json`、`run/` 都留着。租的机器上：先试的分叉在 `data/20261228_slope_forks/runs/`（16 条细颗粒的 + 8 条小团的），还没有拉回笔记本。

**图。** `figures/20261228_vessel_programs/fig_vessel_programs.png`（说明在 69.6 末尾），有同名的 `.pdf`。补数据还没有数据，没有图。

**核对过的。**

- 补数据的 18 个文件传到租的机器以后逐个和笔记本上的相同（md5）——已通过。
- 先试的 24 条分叉都算完——已通过；其中大团的 16 条用错了起点的那一份，不能用——**未通过**（程序作者的错，69.2）。
- 回归任务和底每一步相同，9 遍（69.5 的表；最后一遍是进血管的程序全部写完以后跑的）——已通过。
- 离线扫描：helmet 跟着团走时，整个球、下半个球两条线都过；新的点上最大陡度没有低 10 % 以上——已通过。照第 68.3 节原样的 8 处（helmet 不动）重做：整个球漩涡数 0.0301（线 0.03）、下半个球两条都不过——**未通过**（那不是这两种取法要用的场合，69.4；没有改任何数）。
- 现在的点、第 68.3 节的 8 处：和第 68.3 节的 288 个数逐位相同——已通过。
- 管壁另外核对的各项（69.5）——已通过。
- 斜着的芯片上试走两条、血管里 W1 处试走一条：都走到底，记录齐全——已通过（只看程序，不算成绩）。

**没有运行的。** 正式的补数据（3,896 条分叉里只先试了 24 条）、训练、四条线、只报的各项（没到位的任务逐条写、在第 68 节排练的每次决策上离线重算、形状误差重量、b 的读数）；“连着走”的试验（16 条里一条都没有跑）；B；全部结束时仿真器的校验和（还没到那一步）；进血管的程序没有传到租的机器，也就没有在租的机器上回归过。没有做的核对：`free_drift` 这一项记录在真的闭环任务里长什么样（要带这项输入的新模型，还没有训）；血管里除 W1 附近 0.4 毫米以外的任何一段；弯的地方两步的搬运动作之间方向差多少；三角面的斜面对团的影响有多大。

**同步。** 清单里写的是这一轮不推送，这一节写完时没有推。

**等用户定的。**

1. **补数据开不开跑。** 要做的三步：把 `configs/slope_forks.json` 里这 4 个团改回粗的那一份、重出清单；把租的机器上先试的 16 条细颗粒分叉挪到单独的记录文件夹；然后开跑（12 个起点全算，估计 8.7–10.1 小时；开跑后先量头 16 条粗颗粒分叉的速度，合计超过 12 小时再停下来报）。
2. **声压上限的点最后用哪种**：整个球（现在的默认）还是下半个球。程序作者的建议是整个球：helmet 跟着团走时两种几乎一样，整个球多管着管顶以上的点，更保守。
3. **血管里团滑得快（69.6）要不要在 B 之前先做点什么。** 程序作者的建议：先不动，B 照第 68.7 节的样子跑，把“每一步预测和实际的差”“关声的步滑了多少”照实报——B 本来就是来量这个的。另一种是 B 之前先在血管里把四个起点关声一步滑多少沿路线量一遍（每处只推进一步，不跑闭环，笔记本上几分钟），看最陡处一步到底滑多少。
4. **管壁三角面的大小**：中位数 164 微米，和团差不多大。要不要在 B 之前换一份更细的管壁（要回血管的工程里重新导出，那边是只读的另一个工程）。程序作者的建议：先不换，B 的记录里看 `lumen_top_above_um` 和团的轨迹有没有一格一格的痕迹再说。
5. **B 的机时**：照旧到开跑前再问。

## 70. 这一轮换一个做法——不再为新环境逐个加修正，把“换环境”交给模型的两个输入（wall_strength、自由漂移）和一个从最近几步估这两样的办法：输入核对通过，带推力的分叉 4,640 条跑完，新模型接着训了三个种子，**第一条线没过**（十格都低于 0.8：长条的坑 0.61–0.76，圆的坑和全关 0.01–0.04），照约定停下来报数；后面的闭环、第二到第四条线、估计办法的离线检验、“连着走”都没有跑（2026-12-29）

**这一节做了什么。** 用户 12-29 给了一份新的清单（70.1）：芯片换成血管、平放换成有坡，以前是一样一样加修正（漂移量 b、积分控制、换算公式）；这一轮改成让模型自己从两个输入读出“这是什么环境”——`wall_strength`（管壁把团减慢多少，原来就有的输入）和“自由漂移”（不开声时团一步自己漂多少，新加的输入），再配一个从最近几步的记录估出这两个数的办法。照清单做了：① 先核对清单里的前提，两处数和记录对不上，记在 70.1 末尾；② 每个起点在冻结的团上求出浮力和三对长条坑的最大拉力，照“推力比 × 减慢倍数”抽出组合，开跑前的输入核对通过（70.2）；③ 笔记本上的离线扫描（70.3）；④ 在租的机器上跑完 4,640 条带推力的分叉——进训练的 3,780 条（大团 2,580、小团 1,200），只检验的 860 条（70.4）；⑤ 新模型从默认模型接着训了三个种子，另存一个名字（70.5）；⑥ 算第一条线：**没过**（70.6）。清单写的是“第一条不过：停下来报数，不从头训，不改方案”，所以到这里停下。估计办法、闭环的开关、“连着走”的配置和脚本都写好了，没有在正式的数据上跑（70.7）。清单里顺带要补报的五件事在 70.8。

**没有换默认模型（还是 `models/20261222_unit_tolerance`），没有从头训，没有改方案，没有调任何定下的数，没有加大声压上限。** 第二、三、四条线没有算，估计办法的离线检验没有跑，“连着走”没有跑，B 没有跑。4 个考试起点（130055、130063、130071、130079）的分叉一条没有进训练。租的机器上的仿真器从头到尾没有动（全部分叉跑完时 70 个文件的校验和和开始前的相同）；仿真器在笔记本上的改动没有提交、没有推送。第 64–69 节的记录没有动（有两处旧数和记录对不上，只在这一节写明，见 70.1）。没有为单条分叉的失败改任何东西，没有重跑任何一条。

### 70.1 定下的（用户 12-29 的清单“这一轮换一个做法”，和同一天对小团取法的答复），和对清单里前提的核对

| 事 | 用户定的 | 记在哪 |
|---|---|---|
| 做法 | 不造新输入、不要换算公式。`configs/generator.json` 的原设计就是 `wall_strength` 每条运行随机取、作为输入交给模型、“到真机上只定这一个数”；缺的是大团在这个数上的覆盖，和推力。取值范围不跟着哪一段血管走：坡度是某一段血管的属性，通用的量是“推力相对坑能拉住的力有多大、朝哪边”，范围由声场拉不拉得住来定 | 70.2 |
| 推力比 | = 浮力沿壁面的分量 ÷ 这个团在这个方向上三对长条坑最大能给的拉力（只算声场直接给的那部分，声压上限 30 kPa，用分叉里实际用的开法）。0 是平放，1 是坑刚好拉不住。浮力和最大拉力在冻结的团上求，不跑动力学 | `worldmodel/planner/thrust.py`；70.2 |
| 进训练的大团分叉 | 12 个训练起点，每个 5 个组合，每个组合 43 条，共 2,580 条。推力比分 5 档（0–0.1、0.1–0.2、0.2–0.4、0.4–0.6、0.6–1.0，档内均匀取），减慢倍数分 5 档（1–1.7、1.7–2.9、2.9–4.9、4.9–8.3、8.3–14，档内按对数均匀取，wall_strength =（倍数 − 1）÷ 9），每个起点每档各一个；推力的方向在通道平面里 0–360° 均匀取；三样错开配，25 个格子都要有 | `configs/slope_forks.json` 的 `thrust`、`sets`；70.2 |
| 推力怎么加 | 换成重力的方向交给仿真器：sin(倾角) = 推力比 × 最大拉力 ÷ 浮力，朝抽到的方向斜。`datagen/simulate.py` 的 `tilt_deg` 那层包装加一项，让它能朝任意方向斜（不写 = 和原来逐位相同）。sin 超过 1 的取 90° 封顶、记下来 | `simulation.tilt_toward_deg`；70.2 |
| wall_strength | 用 `run_changes` 在分叉时改写；读档分叉不能改这一项就先报，不要绕 | 能改，见 70.2 |
| 小团的分叉 1,200 条 | 清单原文：推力比 0–1 里均匀取、方向任意、每个起点 2 个，wall_strength 用起点自己的，先试的 8 条照常算数。照这样抽出来 48 个组合里 37 个的 sin 超过 1、要封顶到 90°（小团轻，浮力比坑的拉力小得多），程序作者报了以后用户 12-29 答复：**改成“sin(倾角) 在 0–1 里均匀取”**，推力比照实反算 | `sets` 里 `uniform` 的取法；70.2 |
| 只检验、不进训练 | 4 个考试起点 × 5 个组合 × 43 条，共 860 条：沿通道斜 5°、沿通道斜 10°、横着斜 10°（都用各自的 wall_strength）；沿通道斜 3°、沿通道斜 10°（wall_strength 取这个团在血管里的减慢倍数对应的值） | 70.4 |
| 模型 | 只加“自由漂移”一个输入：2 个数，接在每个团的记录那一层，新列从 0 开始；从默认模型接着训三个种子；旧样本这个输入是 0；形状小网络先不加；wall_strength 的输入不动；缩放由程序作者定、写明；默认模型不换，新模型另起名字 | 70.5 |
| 运行时的估计 | 每次决策后用最近 6 次决策的“实际位移”和“模型的预测”，找让预测误差最小的 wall_strength（一个数）和自由漂移（两个数）。这一轮只做离线检验（在 860 条检验分叉上用前 1、2、3、6 步估，和真值比），不接进闭环 | `worldmodel/planner/estimate.py`；70.7（没有跑） |
| 四条线（跑之前定） | 一、进训练的大团新样本上，模型说的位移对实际位移的斜率（取推力方向上的分量；推力比小于 0.1 的组合取沿通道的分量），一对的长条坑、一对的圆坑、三对的长条坑、三对的圆坑、全关五种各算各的，再按减慢倍数小于 2 和不小于 2 分开，每一格不低于 0.8。二、860 条检验分叉上同样的斜率每格不低于 0.8，位置预测落在重标后范围里的比例五个组合各不低于 80 %。三、第 67.4 节的 36 条闭环 0°、5°、10° 各不少于 11 条到位、没有出事。四、平放不变差：四条判据都过，考试不少于 16 条、没有出事。**第一条不过：停下来报数，不从头训，不改方案** | 70.6 |
| “连着走” | 四条线之后在租的机器上跑：4 个考试起点 × 顺着、逆着推力各一条，稳住 20 步 → 5 个路标 → 稳住 20 步；默认模型 + b + 积分控制，和新模型（四条线都过才走）+ 积分控制两种做法；机时估了报、超过 2 小时先问 | 70.7（没有跑） |
| 机时 | 上限 13 小时；推力小的和推力大、减慢少的大团分叉各量头 16 条的速度；重估超过 13 小时才停下来问 | 70.4、70.9 |
| 去掉的、不变的 | 去掉换算公式和按坡度分档的清单（`configs/slope_forks.json` 照上面重写），闭环里不再用 b。试跑的 16 条细颗粒分叉不进训练、文件留着。进血管的四项程序、声压上限的点、管壁的做法、换路标的规则、积分控制、候选、20 微米的圈都不变 | — |
| 不要做的 | 不跑 B；不加大声压上限；不改已经定下的数；哪条线不过，不换做法、不调数重跑，停下来报；不改第 64–69 节的记录；补数据期间租的机器上的仿真器不动；仿真器的改动不提交、不推送；4 个考试起点一条不进训练；不碰真机 | — |

**对清单里前提的核对（清单写着“有不对的地方先纠正我”）。**

- “4 个考试起点的 wall_strength 是 0.438、0.220、0.737、0.949，芯片上减慢 4.94、2.98、7.63、9.54 倍；斜 10° 全关每步漂 20.1、32.7、13.5、10.2 微米，漂移 × 减慢倍数都在 97–103”——和记录相同。这一轮新跑的“全关”分叉又量了一遍，头一步是 20.1、32.7、13.5、10.2 微米，乘减慢倍数是 99.3、97.5、103.2、97.4（70.4 的表）。**第 67.7 节里写的“16.4–17.5 微米”和记录对不上**，那一处是程序作者当时写错的；照规矩不改第 67 节，在这里写明。
- “12 个训练起点的 wall_strength 是 0.353–1.408（减慢 4.2–13.7 倍）”——相同。
- “血管里是 1.06–1.26 倍”——**这个数要改**：照力的账的算法，4 个考试起点在血管里的减慢倍数是 1.054–1.221，12 个训练起点是 1.081–1.344（70.2 的表）。方向没有变（血管里几乎不减慢），所以清单的做法不受影响。
- “`configs/generator.json` 的原设计就是 wall_strength 每条运行随机取、作为输入交给模型”——相同（`wall_strength_range`）。
- “现在这段路线上推力比最大约 0.38”——照 70.2 的算法，4 个考试起点在斜 10° 时沿通道是 0.26–0.35、横着是 0.21–0.34；同一量级，没有逐点沿血管的路线重算。

### 70.2 推力比怎么算；组合怎么抽；推力和 wall_strength 怎么交给仿真器；开跑前的输入核对

**浮力和最大拉力（`worldmodel/planner/thrust.py` 的 `pull`；用的是第 64、65 节力的账的程序 `vessel/force_account.py`，不跑动力学）。** 把起点存档里的团冻住，①浮力 = 团里所有泡的浮力之和；②三对的长条坑（候选 5–8，分叉里实际用的开法，声压上限 30 kPa）把坑底从团心挪开 0–87.5 微米，求声场直接给团的合力在要的方向上的分量，取四个候选、各个挪开距离里最大的那个。16 个大团起点、每个要的方向上，最大值都出现在挪开 87.5 微米处（扫描的最远一档）。结果连同输入核对要列的几项：

| 起点 | 用途 | 粒子数 | 直径（微米） | 存档停在第几步 | wall_strength | 芯片上的减慢倍数 | 血管里的减慢倍数 | 浮力（pN） | 最大拉力：沿通道 / 横着（pN） |
|---|---|---|---|---|---|---|---|---|---|
| 130023 | 进训练 | 289 | 133.13 | 3 | 0.622 | 6.60 | 1.148 | 4,908 | 3,729 / 2,554 |
| 130031 | 进训练 | 289 | 126.50 | 3 | 1.302 | 12.72 | 1.295 | 4,326 | 2,786 / 3,645 |
| 130039 | 进训练 | 289 | 139.29 | 6 | 0.651 | 6.86 | 1.160 | 5,269 | 2,225 / 3,770 |
| 130047 | 进训练 | 289 | 127.43 | 6 | 0.353 | 4.17 | 1.081 | 4,548 | 3,969 / 2,364 |
| 130087 | 进训练 | 289 | 125.40 | 3 | 0.956 | 9.60 | 1.218 | 4,373 | 2,869 / 3,656 |
| 130095 | 进训练 | 289 | 138.30 | 3 | 1.393 | 13.53 | 1.344 | 5,286 | 3,460 / 2,734 |
| 130103 | 进训练 | 289 | 138.73 | 3 | 0.441 | 4.97 | 1.109 | 5,300 | 3,118 / 3,008 |
| 130111 | 进训练 | 289 | 135.14 | 3 | 0.417 | 4.76 | 1.101 | 5,077 | 3,512 / 2,695 |
| 130119 | 进训练 | 289 | 127.43 | 6 | 1.364 | 13.28 | 1.316 | 4,590 | 3,117 / 3,079 |
| 130127 | 进训练 | 289 | 138.83 | 6 | 0.357 | 4.21 | 1.087 | 5,258 | 3,779 / 2,266 |
| 130135 | 进训练 | 289 | 125.43 | 6 | 1.408 | 13.67 | 1.318 | 4,357 | 3,188 / 3,117 |
| 130143 | 进训练 | 289 | 131.15 | 6 | 1.245 | 12.20 | 1.295 | 4,924 | 3,118 / 3,071 |
| 130055 | 只检验 | 289 | 138.23 | 3 | 0.438 | 4.94 | 1.107 | 5,302 | 3,469 / 2,699 |
| 130063 | 只检验 | 289 | 137.04 | 3 | 0.220 | 2.98 | 1.054 | 5,280 | 3,506 / 2,682 |
| 130071 | 只检验 | 289 | 130.27 | 6 | 0.737 | 7.63 | 1.172 | 4,708 | 2,350 / 3,840 |
| 130079 | 只检验 | 289 | 129.41 | 6 | 0.949 | 9.54 | 1.221 | 4,627 | 3,114 / 3,059 |

起点文件夹：130023、130031、130039、130047 是 `data/20261219_large_targets_coarse_check/prefix/run_<起点>`（粗颗粒的那一份，第 69.2 节用户指出的），其余 12 个照历次分叉配置里的原样；逐个写在 `data/20261229_thrust_forks/combos/INPUT_CHECK.json`。减慢倍数 = 1 + wall_strength ×（K − 1），K 是仿真器里“管壁修正”的倍数，16 个大团在芯片上都顶到上限 10，所以芯片上的减慢倍数 = 1 + 9 × wall_strength；血管里 K 只有 1.05–1.34。

**开跑前的输入核对（清单第三部分第 1 件）：通过。** 16 个起点的存档里粒子数都是 289（清单、最后一帧、存档三处相同）；12 个训练起点的直径和默认模型 `COUNTS.json` 里记的按单精度一一相同；存档停在的步数和清单相同。

**组合怎么抽（`thrust.py` 的 `draw`，随机数种子 20261229；抽出来的写在 `combos/DRAWN.json`，换成坡度、方向、wall_strength 以后是 `combos/COMBOS.json`）。**

- 大团（12 个训练起点 × 5 = 60 个组合）：第 i 个起点的第 k 个组合取推力比的第 k 档、减慢倍数的第 ((i ÷ 5 取整 + 1) × k + i) mod 5 档，方向在 60 个 6° 的扇区里各落一个。结果：25 个“推力比 × 减慢倍数”的格子都有（每格 2–3 个组合）；推力比 0.001–0.912；倾角 0.02°–54.7°；**没有一个要封顶**。
- 考试起点（4 × 5 = 20 个组合）：清单指定的五种，推力比照实算出来是 0.078–0.348。
- 小团（24 个起点 × 2 = 48 个组合）：照用户 12-29 的答复，抽的是 sin(倾角)（0–1 里分层均匀取），方向任意，wall_strength 用起点自己的。24 个小团的浮力只有 18–1,601 pN，三对长条坑的最大拉力是 0.9–3.1 nN，所以推力比照实反算只有 0.001–0.43（中位数 0.054，一半在 0.05 以下）；倾角 0.25°–79.2°（中位数 29°）；没有封顶的。起点 1335 的头一个组合是第 69 节先试过的那一组（沿通道斜 2.5°），那 8 条分叉原样拷进这一轮的文件夹，照常算数。

**推力怎么交给仿真器。** `worldmodel/datagen/simulate.py` 的倾斜那一层多认一项 `simulation.tilt_toward_deg`：推力（浮力沿壁面的分量）在芯片平面里朝哪边，从“横跨通道往右”起逆时针量，90 = 沿通道往前；不写这一项时走原来的那条路，和以前逐位相同。仿真器本来就收任意的 `up_direction`，没有为此动仿真器。笔记本上先试了 3 条全关的分叉（130055：沿通道斜 10°、横着斜 10°、沿通道斜 10° 并把 wall_strength 改成血管里的值）：团漂的方向和要的一致；分叉时用 `run_changes` 改写 wall_strength 是生效的（改成血管里的值以后头一步漂 88.9 微米，照“漂移 × 减慢倍数 ≈ 100”估是 89.7）。所以“读档分叉能不能改这一项”的答案是能，没有绕。

**一条分叉是哪个组合。** 候选号 = 183 + 43 × 第几个组合 + 第几种分叉（43 种同第 67.7 节：全关 1 种、过团心的 10 个保持用的候选、沿通道偏开的 20 种、横着偏开的一对圆坑 4 种、搬运 8 种；小团用其中 25 种）；分叉的编号 = 起点的种子 + 8,000,000 ×（候选号 + 1）。每个组合里“全关”的那一条就是量自由漂移的那一条。

### 70.3 离线扫描（清单第三部分第 2 件；笔记本上，只报、不设线）

把交给默认模型的 wall_strength 从 0 到 1.5 取 16 个值，别的输入不变，各重算一遍预测，看位置预测差的中位数在哪个取值最小（`data/20261229_run_scripts/thrust/wall_scan.sh`、`wall_scan.py`；结果 `data/20261229_thrust_forks/wall_scan/WALL_SCAN.json`）。

| 哪些记录 | 团 | 动作数 | 团自己的真值 | 取 0 时的差（微米） | 取真值时的差 | 最小的差，在哪个取值 |
|---|---|---|---|---|---|---|
| 第 65 节平放的 12 条任务 | 130055 | 31 | 0.438 | 1.94 | 1.65 | 1.36，在 1.5 |
| 同上 | 130063 | 23 | 0.220 | 9.32 | 8.53 | 4.63，在 0.8 |
| 同上 | 130071 | 26 | 0.737 | 4.96 | 4.31 | 3.90，在 1.1 |
| 同上 | 130079 | 29 | 0.949 | 2.44 | 2.72 | 2.02，在 0.5 |
| 同上 | 四个团合起来 | 109 | — | 4.96 | — | 3.38，在 0.8 |
| 第 69 节血管里 W1 处那条 22 步的试走（不带 b） | 130055 | 19 | 血管里对应 0.012 | 11.66 | 11.53 | 8.65，在 0.4 |

读法：平放时默认模型的位置预测对这个输入不敏感（差在 1–2 微米里变），最小处不在各团自己的真值附近（四个团里没有一个落在真值 ±0.2 以内）；血管里那条试走，最小处在 0.3–0.4，也不在血管里的真值 0.012 附近。也就是说，**默认模型没有把 wall_strength 学成“减慢倍数”**——它训练时见过的大团都在减慢 4–14 倍的范围里，这个输入在大团上没有被用来区分快慢。这是这一轮要补“大团在这个数上的覆盖”的直接依据；图在 `figures/20261229_thrust/fig_thrust_inputs.png` 的 d、e 两格。

### 70.4 分叉：跑了多少、怎么结局、用了多久；每个组合的自由漂移

**每一套（`data/20261229_run_scripts/thrust/forks.sh`、`chain.sh`；大团照规矩打开显卡开关、16 条同时算，小团在处理器上 12 条同时算；数在 `data/20261229_thrust_forks/RECORDS.json`，是 `records.py` 从日志和每条分叉的 `RUN.json` 里数的）：**

| 哪一套 | 条数 | 正常跑完 | 团漂出画面 | 团里剩的粒子太少 | 接触力解不出来 | 用时 |
|---|---|---|---|---|---|---|
| 量速度：推力小的头 16 条（`pilot_low`） | 16 | 16 | 0 | 0 | 0 | 135 秒 |
| 量速度：推力大、减慢少的头 16 条（`pilot_high`） | 16 | 16 | 0 | 0 | 0 | 165 秒 |
| 大团，4 个起点（`large_a`） | 828 | 821 | 4 | 2 | 1 | 2 小时 7 分钟 |
| 大团，8 个起点（`large_b`） | 1,720 | 1,711 | 7 | 1 | 1 | 3 小时 48 分钟 |
| 小团（`small`；另有先试的 8 条拷进来） | 1,192 | 1,192 | 0 | 0 | 0 | 2 小时 24 分钟（和大团同时跑） |
| 考试起点（`exam`） | 860 | 857 | 1 | 1 | 1 | 1 小时 52 分钟 |

进训练的一共 3,780 条（大团 16 + 16 + 828 + 1,720 = 2,580，小团 1,192 + 8 = 1,200），只检验的 860 条，合计 4,640 条。

**量速度的两句（清单第六部分）。** 推力小的头 16 条：16 条同时算，6 步用了 135 秒，每步约 22.5 秒；推力大、减慢少的头 16 条：165 秒，每步约 27.5 秒。照这个重估合计 10–12 小时，没有超过 13 小时，接着跑了。正式跑下来大团平均每条占机器 7.8–9.2 秒（16 条同时算）；小团和大团同时跑的那 2 小时 24 分钟里大团从每条约 7.8 秒变成约 9.8 秒（两段里的起点不同，没有分开量）。

**没有正常跑完的 19 条（都是大团；照实记，没有重跑，没有为它们改任何东西）。** “团漂出画面”和“团里剩的粒子太少”是清单里说的“冲到通道尽头被停下的照实记，不算失败”那一类；“接触力解不出来”是仿真器的接触求解报错（`PRETRAIN_CONTACT_UNSOLVED:qpalm_not_solved`），2 条停在分叉的头一步、1 条停在第二步。它们已经跑出来的步照常留在样本里。

| 哪一套 | 分叉的编号 | 起点 | 第几种分叉 | 坡度 / 推力朝向 | 减慢倍数 | 推力比 | 结局 | 停在第几步（这条运行一共到第几步） |
|---|---|---|---|---|---|---|---|---|
| large_a | 1936130023 | 130023 | 沿通道偏开的第 5 种 | 5.8° / 211° | 2.28 | 0.16 | 团漂出画面 | 9（9） |
| large_a | 2064130023 | 130023 | 横着偏开的一对圆坑，第 1 种 | 5.8° / 211° | 2.28 | 0.16 | 团漂出画面 | 9（9） |
| large_a | 2664130023 | 130023 | 沿通道偏开的第 10 种 | 23.9° / 268° | 7.95 | 0.53 | 接触力解不出来，报错停下 | 3（9） |
| large_a | 2768130039 | 130039 | 横着偏开的一对圆坑，第 3 种 | 17.7° / 20° | 1.31 | 0.42 | 团里剩的粒子太少 | 7（12） |
| large_a | 2776130039 | 130039 | 横着偏开的一对圆坑，第 4 种 | 17.7° / 20° | 1.31 | 0.42 | 团里剩的粒子太少 | 8（12） |
| large_a | 3120130039 | 130039 | 横着偏开的一对圆坑，第 4 种 | 17.4° / 84° | 1.82 | 0.64 | 团漂出画面 | 9（12） |
| large_a | 3104130047 | 130047 | 横着偏开的一对圆坑，第 2 种 | 44.7° / 280° | 4.25 | 0.87 | 团漂出画面 | 10（12） |
| large_b | 3088130087 | 130087 | 沿通道偏开的第 20 种 | 39.3° / 227° | 6.28 | 0.85 | 接触力解不出来，报错停下 | 3（9） |
| large_b | 1744130095 | 130095 | 横着偏开的一对圆坑，第 4 种 | 2.8° / 116° | 1.60 | 0.08 | 团漂出画面 | 8（9） |
| large_b | 2968130111 | 130111 | 沿通道偏开的第 5 种 | 29.6° / 50° | 1.39 | 0.84 | 团漂出画面 | 7（9） |
| large_b | 3048130111 | 130111 | 沿通道偏开的第 15 种 | 29.6° / 50° | 1.39 | 0.84 | 团漂出画面 | 7（9） |
| large_b | 3112130111 | 130111 | 横着偏开的一对圆坑，第 3 种 | 29.6° / 50° | 1.39 | 0.84 | 团里剩的粒子太少 | 6（9） |
| large_b | 2240130135 | 130135 | 过团心的候选 9 | 12.4° / 249° | 1.77 | 0.37 | 团漂出画面 | 9（12） |
| large_b | 2408130135 | 130135 | 横着偏开的一对圆坑，第 1 种 | 12.4° / 249° | 1.77 | 0.37 | 团漂出画面 | 10（12） |
| large_b | 2768130135 | 130135 | 横着偏开的一对圆坑，第 3 种 | 23.7° / 197° | 10.67 | 0.55 | 团漂出画面 | 12（12） |
| large_b | 3048130143 | 130143 | 沿通道偏开的第 15 种 | 30.6° / 14° | 5.87 | 0.80 | 团漂出画面 | 12（12） |
| exam | 2056130055 | 130055 | 沿通道偏开的第 20 种 | 10.0° / 90° | 4.94 | 0.27 | 接触力解不出来，报错停下 | 4（9） |
| exam | 2760130063 | 130063 | 横着偏开的一对圆坑，第 2 种 | 3.0° / 90° | 1.05 | 0.08 | 团里剩的粒子太少 | 7（9） |
| exam | 3120130063 | 130063 | 横着偏开的一对圆坑，第 4 种 | 10.0° / 90° | 1.05 | 0.26 | 团漂出画面 | 7（9） |

（步数从起点那条运行的头一步数起：分叉在第 3 步或第 6 步之后分出来，各跑 6 步。）

19 条里 11 条的减慢倍数小于 2；按分叉的种类，11 条是“横着偏开的一对圆坑”，7 条是沿通道偏开的，1 条是过团心的。量速度时就看到：减慢倍数接近 1 时，圆的坑即使几乎没有推力也会把 130 微米的团甩出去（第 49、50 节在减慢 4–14 倍时见过的“被甩”，减慢少了更厉害）；长条的坑在推力大时拉不住、团顺着沟滑走。这两件事在第一条线里都看得到（70.6）。

**每个组合的自由漂移（清单：那条全关分叉的头一步，沿、横两个数都记）。** 128 个组合（大团 60、小团 48、考试起点 20）逐个记在 `RECORDS.json` 的 `free_drift` 里，连同那条分叉每一步挪了多少。进训练的大团：头一步 0.6–195.5 微米（中位数 27.4）；小团：0.6–120.2 微米（中位数 18.9）。考试起点的 20 个：

| 组合 | 起点 | 减慢倍数 | 推力比 | 头一步：沿 / 横（微米） | 6 步平均：沿 / 横（微米） | 头一步 × 减慢倍数（微米） |
|---|---|---|---|---|---|---|
| 沿通道斜 5°，起点自己的 wall_strength | 130055 | 4.94 | 0.133 | 10.1 / 0.0 | 9.8 / 0.0 | 50.0 |
| 沿通道斜 5°，起点自己的 wall_strength | 130063 | 2.98 | 0.131 | 16.3 / -0.0 | 15.9 / -0.0 | 48.4 |
| 沿通道斜 5°，起点自己的 wall_strength | 130071 | 7.63 | 0.175 | 7.3 / -0.1 | 6.2 / -0.2 | 55.5 |
| 沿通道斜 5°，起点自己的 wall_strength | 130079 | 9.54 | 0.129 | 5.5 / 0.7 | 4.9 / 0.2 | 52.9 |
| 沿通道斜 10°，起点自己的 | 130055 | 4.94 | 0.265 | 20.1 / 0.0 | 19.4 / 0.2 | 99.3 |
| 沿通道斜 10°，起点自己的 | 130063 | 2.98 | 0.262 | 32.7 / -0.2 | 31.8 / -0.2 | 97.5 |
| 沿通道斜 10°，起点自己的 | 130071 | 7.63 | 0.348 | 13.5 / -0.2 | 12.2 / -0.3 | 103.2 |
| 沿通道斜 10°，起点自己的 | 130079 | 9.54 | 0.258 | 10.2 / 0.8 | 9.6 / 0.4 | 97.4 |
| 横着斜 10°，起点自己的 | 130055 | 4.94 | 0.341 | 0.3 / 20.7 | 0.2 / 20.2 | 102.3 |
| 横着斜 10°，起点自己的 | 130063 | 2.98 | 0.342 | -0.4 / 34.5 | -0.3 / 33.3 | 102.8 |
| 横着斜 10°，起点自己的 | 130071 | 7.63 | 0.213 | 1.4 / 11.3 | -0.0 / 11.2 | 86.7 |
| 横着斜 10°，起点自己的 | 130079 | 9.54 | 0.263 | 1.0 / 9.7 | 0.5 / 9.2 | 92.7 |
| 沿通道斜 3°，血管里的减慢倍数 | 130055 | 1.11 | 0.080 | 26.9 / 0.1 | 26.0 / 0.2 | 29.8 |
| 沿通道斜 3°，血管里的减慢倍数 | 130063 | 1.05 | 0.079 | 27.8 / -0.2 | 27.1 / -0.1 | 29.3 |
| 沿通道斜 3°，血管里的减慢倍数 | 130071 | 1.17 | 0.105 | 24.7 / -0.3 | 23.9 / -0.5 | 28.9 |
| 沿通道斜 3°，血管里的减慢倍数 | 130079 | 1.22 | 0.078 | 23.1 / 1.3 | 22.2 / 0.9 | 28.3 |
| 沿通道斜 10°，血管里的减慢倍数 | 130055 | 1.11 | 0.265 | 88.9 / 0.6 | 86.2 / 0.7 | 98.4 |
| 沿通道斜 10°，血管里的减慢倍数 | 130063 | 1.05 | 0.262 | 92.7 / -0.7 | 90.1 / -0.7 | 97.7 |
| 沿通道斜 10°，血管里的减慢倍数 | 130071 | 1.17 | 0.348 | 80.9 / -1.5 | 79.3 / -1.5 | 94.9 |
| 沿通道斜 10°，血管里的减慢倍数 | 130079 | 1.22 | 0.258 | 75.3 / 3.7 | 73.6 / 2.9 | 92.2 |

“头一步 × 减慢倍数”在同一个坡度下几乎是常数：斜 10° 是 87–103，斜 5° 是 48–56，斜 3° 是 28–30——团自己漂多快 ≈ 坡度定的一个数 ÷ 减慢倍数，这就是清单第一部分第 1 条说的那件事，在两种减慢倍数下都成立。

### 70.5 模型和训练：只加“自由漂移”一个输入，从默认模型接着训三个种子

**加的输入（`worldmodel/model/net.py`；`configs/model_field_unit_free_drift.json`）。** 照第 67.7 节：2 个数（沿、横，微米/步），接在每个团的记录那一层的输入最后，多出来的 2 列权重从 0 开始；同一条样本里各个团用同一个数；旧样本（平放的）这个输入是 0；形状小网络不加这个输入；wall_strength 的输入没有动。训练里这个数取“同一个起点、同一个组合下全关的那条分叉的头一步团心挪了多少”（`model/data.py` 的 `free_drift`），和闭环里“关一步声，这一步团心挪了多少”是同一种量法。

**缩放怎么取的（清单让程序作者定）。** 除以 100 微米，照比例缩，不取对数（`features.free_drift_scale_um` = 100）。理由：全关时团挪的就是这个数，是一条斜率 1 的直线，取对数会把这条直线弄弯；这一批组合里自由漂移最大 195.5 微米/步，除以 100 以后落在 0–2，和别的输入同一个量级（“上一步挪了多少”是除以 10 微米，照那个刻度会到 20）。

**训练（`data/20261229_run_scripts/thrust/train.sh` → `tools/retrain_unit.sh`，`configs/unit_free_drift.json`）。** 进训练的 3,780 条分叉并进默认模型训练用的那一份数据（`data/20261229_train_runs_with_thrust_forks`）：“主要的团 + 近邻”的样本原来 148,041 行、逐行不变，新加 46,324 行，合计 194,365 行；4 个考试起点一行都没有（`round12/same_earlier_rows.py`，已通过）。三个种子各从默认模型同一个种子的权重接着训：训练数据过 12 遍，学习率是原来的三分之一（1.67 × 10⁻⁴），留最后一遍；形状小网络和档次头照旧在新的模型 B 上重训。新模型存在 `models/20261229_unit_free_drift`，默认模型没有动。训练在租的机器上用了 1 小时 40 分钟。

种子 0 每一遍的训练误差：2.76、2.91、2.89、2.84、2.78、2.72、2.65、2.59、2.54、2.49、2.46、2.45——**到最后一遍还在降**（学习率照安排在第 12 遍降到头）；验证误差一直在 5.92–6.01（验证用的运行里没有带推力的样本，所以它看不出新样本学得怎么样）。

**平放时的四条判据（`python -m worldmodel.model.unit criteria`）。** 租的机器上这一步又以“浮点异常”退出（第 53、54、62 节记过的老问题，连试 4 次都是），照 `train.sh` 里写的改在笔记本上算：**四条都过**。1-1 大团检验起点上三对的点形声阱 20 个分叉全认出来（线 85 %），线形和搬运的 48 个没有误报；1-2 过；1-3 搬运头一步方向的余弦中位数 0.993（默认模型 0.997）、长度比 0.97（默认 1.10）；1-4 档次准确率 0.705（默认 0.685；差 +0.02，区间 −0.03 到 +0.07）。这只是第四条线的一半，另一半（考试 18 条闭环）没有跑。

### 70.6 第一条线：没过

**怎么算的（跑之前写死在 `data/20261229_run_scripts/thrust/lines.py` 开头）。** 进训练的大团新样本里，对着最大的团、一步以后团还在、三份模型都答得出团的样本，一条样本 = 分叉里的一步：模型拿到这一步开始时真实的状态、这一步的旋钮、这个组合的 wall_strength 和自由漂移，答一步，取三份的平均。x = 这一步团心实际挪的那个分量，y = 模型说的，最小二乘直线的斜率。分量取推力的方向（推力比小于 0.1 的组合取沿通道）。全关的格子不算量自由漂移的那一步，只算后面 5 步。大团的新样本 15,366 行，用上 15,238 行（127 行一步以后团没了，1 行有一份模型答不出团，照第 68.8 节的算法不算）。

**结果（`data/20261229_thrust_forks/LINE_ONE.json`、`LINE_ONE.npz`；默认模型在同一批样本上的是 `LINE_ONE_default.json`，对照用，在笔记本上算的）。** 线是每一格不低于 0.8：

| 动作 | 减慢倍数 | 样本数 | 实际位移：平均 ± 标准差（微米） | 默认模型的斜率 | **新模型的斜率** | 三个种子各自 | 相关系数 | 模型和实际之差的中位数（微米） | 过线 |
|---|---|---|---|---|---|---|---|---|---|
| 一对的长条坑 | 小于 2 | 1,218 | 66.5 ± 61.4 | 0.01 | **0.70** | 0.62、0.79、0.69 | 0.86 | 12.7 | 未通过 |
| 一对的长条坑 | 不小于 2 | 3,096 | 25.8 ± 26.8 | 0.02 | **0.61** | 0.57、0.71、0.56 | 0.85 | 10.0 | 未通过 |
| 一对的圆坑 | 小于 2 | 635 | 13.3 ± 224.2 | 0.01 | **0.01** | 0.01、0.01、0.01 | 0.08 | 23.9 | 未通过 |
| 一对的圆坑 | 不小于 2 | 1,726 | −0.8 ± 130.9 | 0.01 | **0.02** | 0.02、0.02、0.02 | 0.14 | 17.3 | 未通过 |
| 三对的长条坑 | 小于 2 | 1,213 | 47.8 ± 57.6 | 0.05 | **0.63** | 0.66、0.68、0.57 | 0.87 | 10.9 | 未通过 |
| 三对的长条坑 | 不小于 2 | 3,096 | 20.3 ± 26.4 | 0.17 | **0.76** | 0.74、0.82、0.73 | 0.92 | 5.2 | 未通过 |
| 三对的圆坑 | 小于 2 | 283 | −8.8 ± 313.2 | 0.03 | **0.04** | 0.03、0.04、0.06 | 0.27 | 33.5 | 未通过 |
| 三对的圆坑 | 不小于 2 | 731 | 9.1 ± 250.5 | 0.01 | **0.02** | 0.01、0.01、0.03 | 0.12 | 23.0 | 未通过 |
| 全关 | 小于 2 | 85 | 65.2 ± 57.8 | −0.02 | **0.03** | 0.00、0.07、0.03 | 0.60 | 53.2 | 未通过 |
| 全关 | 不小于 2 | 215 | 26.0 ± 26.7 | −0.03 | **0.02** | 0.00、0.03、0.02 | 0.44 | 19.6 | 未通过 |

**十格都没过。** 照清单：停下来报数，不从头训，不改方案；后面的都没有跑。

**只报、不设线的（同一个文件里）。**

- 搬运的步（两步一个动作，每一步单独答）：减慢倍数小于 2 是 0.48（816 行；默认模型 0.07），不小于 2 是 0.74（2,064 行；默认模型 0.32）。
- 全关里量自由漂移的那一步（这一步的答案就是交进去的那个数）：0.02（17 行）、0.02（43 行）。
- 全关的 5 步如果不问模型、直接拿自由漂移当答案：斜率 0.91（减慢倍数小于 2；差的中位数 1.4 微米）、1.03（不小于 2；0.56 微米）。
- 小团的分叉（7,200 行里对着最大的团的；不分减慢倍数）：一对的长条坑 0.26（默认模型 0.10）、一对的圆坑 0.52（0.34）、三对的长条坑 0.46（0.32）、三对的圆坑 0.85（0.82）、全关 0.00（0.01）。

**三种样子，逐个说。**

1. **长条的坑（一对的、三对的，8,623 行）：学进去了大半，还差一截。** 默认模型在这些样本上几乎不知道团会顺着推力挪（0.01–0.17），新模型到了 0.61–0.76，相关系数 0.85–0.92：方向对，挪多少说少了两成半到四成。把大团这两种合起来按“推力比 × 减慢倍数”的 25 个格子分开看（只报）：

   | 推力比 \ 减慢倍数 | 1–1.7 | 1.7–2.9 | 2.9–4.9 | 4.9–8.3 | 8.3–14 |
   |---|---|---|---|---|---|
   | 0–0.1 | 0.56 | 0.87 | 0.78 | 0.80 | 0.85 |
   | 0.1–0.2 | 0.40 | 0.68 | 0.42 | 0.91 | 0.83 |
   | 0.2–0.4 | 0.51 | 0.69 | 0.91 | 0.68 | 0.76 |
   | 0.4–0.6 | 0.57 | 0.55 | 0.66 | 0.92 | 0.75 |
   | 0.6–1.0 | 0.43 | 0.75 | 0.55 | 0.69 | 0.68 |

   减慢倍数最小的一列（1–1.7，也就是最像血管里的那一列）五格都在 0.40–0.57，是最差的一列；每格只有 2–3 个组合，格子之间的起伏不能逐格读。
2. **全关（300 行，另有量的那一步 60 行）：模型几乎答成“不动”。** 300 行里模型说的位移中位数是 0.9 微米、最大 19 微米，而实际平均 26–65 微米、最大 195 微米；连量的那一步（交进去的数就是答案）也只说 0.02。自由漂移这个输入确实交进了模型，也确实被用上了——同一批样本里，一对的长条坑下模型说的位移对“交进去的自由漂移”的斜率是 0.65、相关系数 0.86——只是在全关的步上没有被用起来。
3. **圆的坑（一对的、三对的，3,375 行）：这一格量的主要不是推力。** 这些步里实际位移的标准差是 131–313 微米，15–44 % 的步团心一步挪了 100 微米以上（就是第 49、50 节说的“被甩”；长条坑下减慢倍数不小于 2 时只有 2 %）。实际位移和自由漂移几乎无关（相关系数：一对的圆坑 0.06，三对的圆坑 0.00；对比一对的长条坑 0.91、全关 0.90）。也就是说圆坑下大团往哪边挪、挪多少，主要由被甩决定，推力只占很小一部分；被甩往哪边，新旧模型都说不中（模型另有“失败”出口管这件事，判据 1-1 是过的）。把一步挪了 100 微米以上的步去掉再算（只报，不是线）：一对的圆坑 0.36、0.32，三对的圆坑 0.66、0.35，仍然不到 0.8。

**各种动作下，团实际挪的和自由漂移的关系（只报；同一批样本，推力方向上的分量，实际位移对自由漂移的斜率 / 相关系数）：** 全关 0.81 / 0.90；一对的长条坑 0.85 / 0.91；三对的长条坑 0.57 / 0.66；搬运 0.62 / 0.66；一对的圆坑 0.22 / 0.06；三对的圆坑 0.02 / 0.00。读法：一对的长条坑几乎拦不住推力（团照样漂走自由漂移的八成半——沟只管一个方向），三对的长条坑拦住四成多。

**卡在哪（程序作者的判断，都没有另做试验验证）。**

- 全关：进训练的全关样本一共 1,470 行（大团 360、小团 1,110；其中对着最大的团的 648 行），占 194,365 行的 0.76 %；在这之前模型见过的全关样本答案全是“不动”。新加的 2 列从 0 开始、学习率是原来的三分之一、只过 12 遍，这么少的样本没能把“全关 = 不动”改过来。训练误差到最后一遍还在降，说明没有学完；多训能不能学会，没有试。
- 长条的坑：同样是没学完的样子（三个种子在四格上是 0.56–0.82，最好的一个种子一格到了 0.82、一格 0.79）。
- 圆的坑：这一格要模型说中“沿推力方向挪多少”，而这个量在大团上主要由被甩决定。只靠“自由漂移”这一个输入，这一格够不着 0.8；多训也不会有大的变化（默认模型和新模型在这四格上都是 0.01–0.04）。这一格的线要不要换个算法（比如只算没被甩的步，或者圆坑改用“失败”出口来评），要用户定。

**图。** `figures/20261229_thrust/fig_thrust_line_one.png`（有同名的 `.pdf`）：上排是减慢倍数小于 2、下排是不小于 2，五列是五种动作；每一格横轴是这一步实际挪了多少、纵轴是模型说的，虚线是“说得一点不差”，实线是拟合出的直线；格子上方写着斜率、默认模型在同一批样本上的斜率（earlier model）、样本数和落在画面外的点数。`figures/20261229_thrust/fig_thrust_inputs.png`：a 60 + 20 个大团组合在“推力比 × 减慢倍数”上落在哪（蓝 = 进训练，橙 = 只检验），b 推力的方向，c 16 个起点的浮力和两个方向上的最大拉力，d、e 70.3 的两个离线扫描，f 沿管顶路线相邻三角面法向的夹角（70.8）。

**例子动画（`figures/20261229_thrust_cases/`，`data/20261229_run_scripts/thrust/cases.sh`；新模型种子 0 在 4 个考试起点的分叉上，一条没进训练）。** 六条是画之前按“五种动作各一条，再加一条血管里的减慢倍数”定的，不看模型答得好不好，都是过团心的那一种、芯片斜 10°：全关（130055）、一对的长条坑（130063）、三对的长条坑（130071）、一对的圆坑（130079）、三对的圆坑（130055，横着斜）、三对的长条坑并把 wall_strength 改成血管里的值（130063）。每条只放分叉以后的 6 步：粒子怎么动、声压底色、16 片喇叭的旋钮、模型答的和相机看到的。看得到的和 70.6 的数一致：全关的那一条里模型每一步都把团画在原地（位置差约 20 微米，和“猜它不动”一样），实际的团每步往前漂约 20 微米；三对的长条坑那一条里模型的位置差 5–10 微米，比“猜它不动”（约 11 微米）小。

### 70.7 写好了、没有在正式数据上跑的

- **估计办法（`worldmodel/planner/estimate.py`，`configs/estimate.json`）。** 要估的是 wall_strength（一个数）和自由漂移（两个数）。做法：wall_strength 取 16 个格点（减慢倍数 1–14.5 按对数等距，再换成 wall_strength）；在每个格点上，自由漂移从 0 出发用高斯–牛顿法迭代 5 步（对自由漂移的两个数各挪 2 微米求数值导数，阻尼 0.001），让最近 6 次决策里“模型的预测 − 实际位移”的平方和最小；最后取误差最小的那个格点和它的自由漂移。离线检验（在 860 条检验分叉上用前 1、2、3、6 步估、和真值比，另报“只用带坑的步”时估得多准）的命令是 `python -m worldmodel.planner.estimate offline`，只在先试的 32 条分叉上试过程序能跑通，**没有在 860 条上跑**（第一条线没过，新模型在全关的步上不用这个输入，这时估出来的数没有意义）。
- **闭环这一头（`worldmodel/planner/closed_loop.py`）。** 两个开关：`drift.reading_only`（b 照旧算出来当读数，不用它修预测，积分控制保留）；`run_changes_by_start`（每个起点各自的改写，比如把 wall_strength 改成这个团在血管里的减慢倍数对应的值）。顺带改正一处：任务改写了 wall_strength 时，头一次决策交给模型的还是起点自己的那个数，现在头一次也交改写后的。改完以后的回归：笔记本上两遍、租的机器上两条（第 65 节的回归任务、第 66 节斜 5° 的一条），都和原来的记录每一步相同。
- **第三、四条线和重标范围的配置、脚本**（`data/20261229_run_scripts/thrust/make_configs.py` 写的 `configs/closed_loop_free_drift_*.json` 9 份；`loops.sh`；`configs/error_range_free_drift.json`：照第 62 节的做法，用新模型自己在平放的 26 条闭环任务上的记录重标误差范围）。没有跑。
- **第二条线和估计办法的离线检验的脚本**（`checks.sh`）。没有跑。
- **“连着走”**（`configs/closed_loop_route_thrust_default.json`、`closed_loop_route_thrust_free_drift.json`，各 8 条任务；`loops.sh route`）。没有跑。程序作者估的机时：一种做法 0.5–0.8 小时，两种 0.9–1.6 小时，不到 2 小时。照清单它排在四条线之后，新模型那一种要四条线都过才走；默认模型那一种不依赖新模型，要不要单独跑等用户定。

### 70.8 清单里顺带要补报的五件

1. **管壁那个平面的法向怎么取。** 对每个粒子，找三角面上离粒子中心最近的那一点；平面过这一点，法向 = 从粒子中心指向这一点的单位向量（也就是粒子到管壁最短那条连线的方向），不是三角面自己的法向。这样取，粒子从一个三角面底下挪到相邻的面底下时（最近点经过两个面共用的边），法向是连续地转过去的，不在两个面之间跳。
2. **沿管顶路线相邻三角面法向夹角的分布（`data/20261229_run_scripts/thrust/facet_angles.py`；`data/20261229_thrust_forks/extras/FACET_ANGLES.json`）。** 路线长 11.0 毫米，每 5 微米取一点，一共换了 182 次三角面（平均在一个面上走 60 微米）。相邻两个面法向的夹角：中位数 0.36°，平均 1.04°，90 % 不超过 1.61°，最大 14.9°（在路线 5.2 毫米处）；超过 2° 的 12 次，超过 5° 的 6 次，超过 10° 的 6 次，没有超过 20° 的。
3. **W1 试走（第 69.6 节那条 22 步的）每一步离要稳住的点（或路标）多远**，微米：开头稳住的 4 步之后 35.0、29.3、40.8、8.0；去第一个路标 166.4、133.9、102.0、73.0、55.5、20.5，进圈时 7.2；去第二个路标 153.5、113.9、75.6、35.4，进圈时 12.1；最后稳住 21.0、6.6、27.0，结束时 15.3。
4. **回归任务为什么是 4 次决策、8 步，而第 68.7 节写的是 5 次、10 步。** 两处跑的是同一条任务，但第 68.7 节那一遍是在租的机器上、打开显卡开关跑的，笔记本上的回归没有开显卡开关（笔记本用处理器）。两种算法下团的轨迹从某一步起不再逐位相同（第 61 节记过），所以这条任务走了不同的路、步数不同。回归比的是“同一台机器、同一种开关下，改程序前后是不是每一步相同”，两边各自都是相同的。
5. **自由漂移“头一步和 6 步平均”在粗颗粒起点上重报。** 第 69.2 节报的三处里有一处用的是细颗粒的起点。这一轮 60 个进训练的大团组合（都是粗颗粒的）：6 步平均 ÷ 头一步的中位数是 0.975，51 个组合在 ±10 % 以内。差得多的两类：漂得极慢的（头一步 0.6 微米，量的误差占大头）；漂得很快的（头一步 100–200 微米），前三四步几乎不变，之后速度掉到原来的一小半（例如 141.8、141.1、140.3、27.8、17.7、17.3）——为什么掉下来没有查，程序作者的猜测是团漂到了通道的边上。4 个考试起点斜 10°：头一步 20.1、32.7、13.5、10.2，6 步平均 19.4、31.8、12.2、9.6。

### 70.9 程序、配置、文件；核对过的；没有运行的；机时；同步；等用户定的

**程序（世界模型这一份工程）。**

- `worldmodel/datagen/simulate.py`：倾斜可以朝任意方向（`simulation.tilt_toward_deg`）。
- `worldmodel/planner/thrust.py`（新）：抽组合（`draw`）、在冻结的团上求浮力和最大拉力（`pull`）、换成坡度和 wall_strength（`combos`）、开跑前的输入核对（`inputs`）。
- `worldmodel/planner/fork_states.py`：带推力的分叉的清单照组合表出（`slopes`）；存档的粒子数（`archives`）；头几条（`first`）。
- `worldmodel/planner/estimate.py`（新）：估计办法和它的离线检验。
- `worldmodel/planner/closed_loop.py`：`drift.reading_only`、`run_changes_by_start`，和 70.7 说的那一处改正。
- `worldmodel/model/net.py`：自由漂移的缩放（`features.free_drift_scale_um`）。
- `worldmodel/figures/thrust.py`（新）：这一节的图（`inputs`、`lines`、`estimate`；`estimate` 只在试跑的数据上试过排版）。
- 脚本 `data/20261229_run_scripts/thrust/`：`forks.sh`、`chain.sh`、`train.sh`、`lines.py`、`loops.sh`、`checks.sh`、`make_configs.py`、`wall_scan.sh`、`wall_scan.py`、`laptop_regression.sh`、`facet_angles.py`、`records.py`、`cases.sh`，和一页 `README.txt`。命令在第 4 节。

仿真器这一轮没有新的改动。

**配置。** `configs/slope_forks.json` 照这一轮的清单重写（按坡度分档的清单和换算公式去掉了；`thrust` 一块是推力比和减慢倍数的分档，`sets` 是四套起点各自的取法）；`configs/model_field_unit_free_drift.json`（缩放 100 微米）；新的 `configs/estimate.json`、`configs/error_range_free_drift.json`、`configs/closed_loop_free_drift_*.json`（9 份）、`configs/closed_loop_route_thrust_default.json`、`configs/closed_loop_route_thrust_free_drift.json`。默认设置都没有动。

**数据（都是新文件夹；每条分叉的原始记录都留着，可以自己重数）。**

- `data/20261229_thrust_forks/`：`combos/`（抽出来的组合、每个起点的浮力和拉力、输入核对）、`lists/`（六份清单）、`runs/`（进训练的 3,780 条分叉，每条有 `RUN.json`、`samples.npz`、`objects.npz`、`knobs.npz`、`trajectory.npz`、`start.npz`）、`logs/`、`forks_<套>.log`、`launch/`（每一步启动的日志，含训练的）、`RECORDS.json`（70.4 的三样）、`LINE_ONE.json`、`LINE_ONE.npz`、`LINE_ONE_default.json`、`LINE_ONE_default.npz`、`wall_scan/`、`laptop_test/`、`extras/`。
- `data/20261229_thrust_forks_exam/`：4 个考试起点的 860 条分叉和日志；样本文件是在笔记本上合的（画例子动画用）。
- `data/20261229_train_runs_with_thrust_forks/`：并进训练集以后的三份样本文件（运行本身在上面两个文件夹和以前的文件夹里，这里只放了一个指向旧运行的链接，读音调表用）。
- `data/20261229_thrust_loops/regression/`：租的机器上的两条回归。
- `models/20261229_unit_free_drift/`：三个种子的模型、训练日志、`CRITERIA.json`（笔记本上算的）、`cases/`（例子动画用的一步检验）。
- 租的机器上另有这些文件夹的原件和分叉用的起点存档（`prefix/`，1.5 GB，没有下载）。下载下来的日志里租的机器的账户名已换成 `<user>`。

**核对过的。**

- 清单里的前提和记录逐条核对——两处数要改（70.1），做法不受影响。
- 开跑前的输入核对（16 个起点的粒子数、直径、步数）——已通过。
- 60 个大团组合：25 个格子都有、没有封顶的——已通过；小团 48 个组合没有封顶的——已通过。
- 笔记本上 3 条全关的分叉：朝任意方向斜、改写 wall_strength 都生效——已通过。
- 传到租的机器的程序和配置逐个和笔记本上的相同（md5，按路径比）——已通过。
- 回归：笔记本上两遍、租的机器上两条，每一步相同——已通过。
- 租的机器上的仿真器：全部分叉跑完时 70 个文件的校验和和开始前的相同——已通过。
- 训练集：原来的行逐行不变，考试起点一行没有——已通过。
- 平放的四条判据（笔记本上算的）——已通过。
- **第一条线——未通过**（十格都低于 0.8）。
- 租的机器上 `unit criteria` 的浮点异常——未通过（老问题，没有查，改在笔记本上算）。

**没有运行的。** 第二条线；第三条线的 36 条闭环；第四条线的考试 18 条；重标误差范围；估计办法在 860 条检验分叉上的离线检验；“连着走”的 16 条；B。原因都是同一个：第一条线没过，照清单停下。

**机时。** 租的机器从 12-28 23:28 到 12-29 09:06（协调世界时）用了 9 小时 38 分钟：分叉 7 小时 53 分钟，上传、回归和训练 1 小时 44 分钟；没有超过 13 小时的上限。之后机器空着。

**同步。** 照清单里的许可，这一节写完后同步到 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支）：第 69、70 两节的程序、配置、脚本、README 和仓库首页；第 69 节的记录（`data/20261228_free_drift/`、`data/20261228_vessel_programs/`，其中抄着仿真器改动的那份对比 `simulator_wall_change/WALL_CHANGE.diff` 不带）；`data/20261229_thrust_forks/`、`data/20261229_thrust_forks_exam/`（每条分叉只带记录、旋钮、样本三个小文件，例子动画画的六条全带）、并进训练集以后的样本文件、新模型、两张图和六个例子动画。**仿真器的改动不在内**：仓库里仿真器的 5 个文件（`native/contact_step.cpp`、`microbubble/contact.py`、`hydrodynamics.py`、`geometry.py`、`integration.py`）保持上一次同步时的样子（`tools/sync_to_github.py` 的 `commit` 多一个可以不写的参数，指定的文件夹照上一次提交的原样带），所以 `worldmodel/vessel/lumen.py` 要的三角面管壁（`MeshCavity`）在仓库的仿真器里没有；芯片上的程序不受影响。

**等用户定的。**

1. **第一条线没过以后怎么走。** 程序作者看到的三条路，各自要做什么：
   - 照原样接着多训几遍（同一份数据、同一个模型，不是从头训）。最省事；全关和长条的坑可能会涨，圆的坑不会。每 12 遍约 1 小时 40 分钟机时。
   - 把自由漂移直接加进模型的答案里（答案 = 自由漂移 × 一个学出来的 0–1 的份额 + 模型原来的答案），让模型只学“坑拦住了几成”。全关的步一上来就是对的，70.6 量到的“一对的长条坑拦不住、三对的长条坑拦住四成多”正好是这个份额要学的东西。要改模型的结构（清单第二部分定的是“只加一个输入”，所以这是改方案，要用户点头），再训一回。**程序作者的建议是这一条**：全关时团挪多少本来就是量出来的数，不该让网络从 648 行样本里重新学。
   - 全关的步不问模型，直接拿量到的自由漂移当答案（一条规则），带坑的步照旧问模型。只解决全关那两格。
2. **圆坑那四格的线怎么算。** 现在的算法里，圆坑的斜率主要量的是模型说不说得中“被甩往哪边”，和推力关系很小（70.6 第 3 点）。要不要换成只算没被甩的步，或者圆坑不设斜率的线、改看“失败”出口认不认得出被甩。
3. **“连着走”里默认模型的那一种要不要现在单独跑**（8 条任务，约 0.5–0.8 小时机时；不依赖新模型）。
4. **租的机器**：现在空着；上面三件定下来之前没有要它算的东西。

## 71. 对第 70 节的答复（第一条线没过以后怎么走）——先跑默认模型的“连着走”：8 条都在中途因为“一步超过 100 微米”结束，两条过关线都没过；模型的位置答案里直接加“份额 × 自由漂移”（份额分方向，方向用公式层算好的），从默认模型接着训三个种子 24 遍：开训前两件核对通过，**改过的第一条线过了**（六格 0.81–0.98），平放的四条判据全过；接着往下走：**第二条线没过**（斜率那一半过了；“位置预测落在范围里的比例”五个组合是 82、80、80、60、56 %，线是各不低于 80 %），**第三条线没过**（0° 到位 12 条、5° 10 条、10° 11 条，线是各 11 条；5° 没到位的两条里有一条是程序在最后一步出错、没有算完），第四条线过了（考试 18 条全到位、没有出事）；照约定停下来报数，新模型的“连着走”没有跑，默认模型没有换（2026-12-29；“连着走”、训练、闭环在租的机器上跑了 3 小时 38 分钟，核对、判据、出表、画图、动画在笔记本上）

**这一节做了什么。** 第 70 节末尾有四件事等用户定；用户 12-29 给了答复（71.1）：① 默认模型的“连着走”现在就跑；② 第一条线没过以后，走“把自由漂移直接加进答案”那一条，做法细化成“分方向的两个份额”，同时多训；③ 第一条线改三处（长条的坑只算没失败的步、全关考“原样交回来没有”、圆的坑不设线）；④ 第一条线过了就照原计划往下走，哪条不过就停下来报。照这个做了：先核对清单里的数（都对得上，71.1）；跑了默认模型的“连着走”，8 条都在中途结束，两条过关线都没过，照约定什么都没有改（71.2）；改了模型的结构，开训前的两件核对通过（71.3）；从默认模型接着训了三个种子、24 遍，平放的四条判据全过（71.4）；**改过的第一条线六格都过**（71.5）；清单里顺带要报的三件（71.6）；估了后面各项的机时、报了以后往下走：**第二条线没过**——斜率那一半过了，“落在范围里的比例”芯片的壁面三个组合是 82、80、80 %，像血管那样滑的两个组合只有 60、56 %；**第三条线没过**——5° 那一组到位 10 条，少一条，没到位的两条里有一条是程序在最后一步因为“浮点异常”退出、没有算完；第四条线过了（71.7）。清单写的是“哪条不过就停下来报”，所以到这里停下：新模型的“连着走”没有跑。

**没有换默认模型（还是 `models/20261222_unit_tolerance`），没有造新数据，没有自己加训练遍数，没有调任何定下的数（0.8、`hazard_max`、`flung_um`、20 微米的圈），没有加大声压上限，没有换做法重跑，没有重跑任何一条任务。** 第 70 节的模型（`models/20261229_unit_free_drift`）留着没动，不再用。4 个考试起点的记录一条没有进训练。B 没有跑。租的机器上的仿真器从头到尾没有动；仿真器在笔记本上的改动没有提交、没有推送。第 64–70 节的记录没有动。没有为单条任务的失败改任何东西。

### 71.1 定下的（用户 12-29 的清单“对第 70 节的答复：第一条线没过以后怎么走”），和对清单里前提的核对

| 事 | 用户定的 | 记在哪 |
|---|---|---|
| 第 70.9 节等用户定的第 1 件 | 走第二条：把自由漂移直接加进位置的答案；做法有两处细化（份额分方向、方向用公式层算好的），同时多训。这是改方案，用户点了头。第三条（全关的步不问模型）闭环里本来就是这样做的（“全关”的预测位置 = 团心 + 自由漂移），不用再加 | 71.3、71.4 |
| 第 2 件 | 圆的坑不再设斜率的线，改报“失败”出口。第一条线另改两处：长条的坑只算这一步真实没有失败的样本；全关的两格改成“模型把交进去的自由漂移原样交回来没有”（斜率在 0.8–1.25 之间） | 71.5、71.6 |
| 第 3 件 | 默认模型的“连着走”现在就跑：`configs/closed_loop_route_thrust_default.json` 的 8 条照第 70.7 节写好的原样跑，配置不改；过关线就是配置里已经写的两条；没过不换做法、不调数，报数；`flung_um` 不改 | 71.2 |
| 第 4 件 | 租的机器先跑“连着走”，再跑训练 | 71.2、71.4 |
| 新结构 | 位置的答案（沿、横）= 原样 + 网络写的改动量 × `move_scale_um` + S × 自由漂移，S = (e1 + e2) ÷ 2 × I + (e1 − e2) ÷ 2 × [[c, s], [s, −c]]。e1、e2 是作答的出口每个格子多写的 2 个数，各自压在 0–1 之间；(c, s) 是声场 8 个数里“曲率的偏向”那 2 个数归一化以后的方向，这 2 个数是 0 时取 (0, 0)。格子指着哪个团就用哪个团的自由漂移和 (c, s)。自由漂移那 2 个输入保留；别的出口、形状小网络、`wall_strength` 不动 | `worldmodel/model/net.py`；71.3 |
| 起点 | 多出来的 2 个数：最后一层的权重从 0 开始，偏置取让 e1 = e2 在 0.9 上下的值（取多少程序作者定、写明） | 71.3 |
| 从哪接着训 | 从默认模型（`models/20261222_unit_tolerance`）同一个种子的权重接着训，不从第 70 节的新模型接；第 70 节的模型留着不动，不再用 | 71.4 |
| 训练 | 还是那 194,365 行，不造新数据；三个种子，24 遍（跑完不再自己加），学习率和降法同上一轮，留最后一遍；形状小网络和档次头照旧在新的模型 B 上重训；新模型另起名字，默认模型不换 | `configs/unit_drift_share.json`；71.4 |
| 开训前核对 | ① 平放的样本上，新结构的答案和默认模型逐位相同；② 全关、自由漂移不是 0 的样本上，新结构的答案 − 默认模型的答案 = 起点的份额 × 交进去的自由漂移 | 71.3 |
| 第一条线不过 | 停下来报数，不换做法、不调数重跑、不自己加训练遍数 | 71.5 |
| 第一条线过了以后 | 照第 70.1 节的原计划往下走（第二条线的斜率那一半照同样三处改），哪条不过就停下来报；各项先估了机时报，合计会超过上限就先问 | 71.7 |
| 顺带要报的三件（只报、不设线） | 量到的自由漂移过期（误差按“量完以后第几步”分开报）；失败出口在带推力的样本上（进训练的大团新样本和 860 条检验分叉各一份）；`loss.spread` 这一轮不开 | 71.6 |
| 不变的 | 不跑 B；不加大声压上限；不改已经定下的数（0.8、`hazard_max`、`flung_um`、20 微米的圈等）；不造新数据；4 个考试起点一条不进训练；默认模型不换；不改第 64–70 节的记录；租的机器上的仿真器不动；仿真器的改动不提交、不推送；不碰真机 | — |
| 机时 | 这一轮上限 10 小时 | 71.8 |

**对清单里前提的核对（笔记本上，只读 `data/20261229_thrust_forks/LINE_ONE.npz`、`LINE_ONE_default.npz` 和分叉的清单；开工前做的）。** 清单第二、三部分的数是用户自己从这两个文件算的，写着“请你核对”。重算的结果：

| 清单里的数 | 清单写的 | 重算 |
|---|---|---|
| a. 全关时拿量到的自由漂移当答案，量完后头两步差的中位数（减慢倍数小于 2、不小于 2） | 1.0、0.3 微米 | 1.00 微米（34 步）、0.55 微米（86 步）——后一个不同；这里的“差”取的是两个分量合起来的长度，程序作者的猜测是清单取的是一个分量 |
| b. 实际位移对自由漂移的斜率，三对的长条坑：横跨沟 / 顺着沟 | 0.15、0.32 / 1.03、1.06 | 相同 |
| b. 一对的长条坑：横跨沟 / 顺着沟 | 0.77、0.86 / 0.92、0.96 | 相同 |
| c. 三对的长条坑横跨沟，按推力比分四段 | 0.13–0.18、0.28–0.37 | 0.13–0.18、0.30–0.37 |
| c. 分叉里第 1 步和后面各步 | 0.17 对 0.15，0.32 对 0.32 | 相同 |
| d. 第 70 节的新模型，只算一步不超过 100 微米的步，长条的坑四格 | 0.79、0.62、0.77、0.80 | 相同 |
| d. 默认模型的答案 + 分方向的份额 × 自由漂移（份额在 6 个团上拟合、在另外 6 个团上算，20 次平均；不重训） | 0.64、0.93、0.51、0.86 | 0.64、0.96、0.51、0.89（哪 6 个团是随机分的，分法不同数会差一点；20 次里最小–最大是 0.40–0.99、0.83–1.07、0.37–0.81、0.76–1.07） |
| 大团长条坑一步超过 100 微米的行，其中自由漂移自己就超过 100 微米的 | 716 行里 554 行 | 相同（一共 8,623 行） |
| 第五部分第 1 件：全关、量完后第 3–5 步、减慢倍数小于 2，一成的步差到多少以上 | 97 微米 | 115.9 微米（51 步）；同上，差取的是长度 |
| `pair_axes` 的读法 | （横, 沿） | 对（`worldmodel/planner/pairs.py`）；一对圆片的连线就是这个坑“横跨沟”的方向 |
| 闭环里“全关”的预测位置 | 团心 + 自由漂移 | 对（`worldmodel/planner/closed_loop.py` 开头“自由漂移”一段） |

没有和结论对不上的地方，照清单开工。另有两处程序作者开工前向用户说明过的：

1. **顺着沟的份额量出来是 1.03–1.06，比 1 大一点。** e1、e2 压在 0–1 之间，够不着这多出来的 3–6 %；这一截只能靠网络原来写的那一项改动量去补。
2. **全关的两格在训练之前就是 0.9。** 全关时声场 8 个数都是 0，(c, s) = (0, 0)，S = 0.9 × I，模型说的位移 = 默认模型的答案（约 0）+ 0.9 × 自由漂移，照新的算法斜率一上来就在 0.8–1.25 里面。所以这两格考的是“训练没有把它弄坏”。

**第 70 节的新模型照改过的算法是多少（清单第三部分末尾：“没失败”清单只能按“一步不超过 100 微米”算，让程序作者照 `data.failure_labels` 重算，以重算的为准）。** `data/20261229_drift_share/LINE_ONE_section70_model.json`（笔记本上算的；默认模型的是 `LINE_ONE_default_model.json`）：

| 格子 | 没失败的样本数 | 这一步真实失败的 | 第 70 节的新模型 | 三个种子各自 | 默认模型 |
|---|---|---|---|---|---|
| 一对的长条坑，减慢倍数小于 2 | 898 | 320 | 0.786 | 0.75、0.85、0.76 | 0.03 |
| 一对的长条坑，不小于 2 | 3,043 | 53 | 0.616 | 0.57、0.71、0.56 | 0.02 |
| 三对的长条坑，小于 2 | 930 | 283 | 0.765 | 0.72、0.80、0.77 | 0.25 |
| 三对的长条坑，不小于 2 | 3,035 | 61 | 0.7996 | 0.78、0.82、0.80 | 0.23 |
| 全关，小于 2（x = 交进去的自由漂移） | 102 | — | 0.034 | 0.01、0.07、0.03 | −0.01 |
| 全关，不小于 2 | 258 | — | 0.017 | 0.01、0.03、0.02 | −0.03 |

和清单写的 0.79、0.62、0.77、0.80、0.03、0.02 一样，只有一处要说：**三对、不小于 2 的那一格是 0.7996，四舍五入是 0.80，照线（不低于 0.8）算差一点没到**。所以第 70 节的新模型照改过的算法六格都不过。两种“没失败”的数法只差 1 行（三对、小于 2 的一格：930 对 931，那一行团心挪得不远但出了事）。

### 71.2 第一部分：默认模型的“连着走”——8 条都在中途因为“一步超过 100 微米”结束，两条过关线都没过

**跑的是什么。** `configs/closed_loop_route_thrust_default.json` 原样（第 70.7 节写好的，没有改）：4 个考试起点 × 2 条路线，芯片斜 10°，`wall_strength` 换成各个团在血管里的减慢倍数对应的值（0.0060–0.0246，减慢倍数 1.05–1.22，也就是“像血管那样滑”），两圈的阵列跟着团走，每一步的开法现求（漩涡数的要求 0.015、50 轮），默认模型 + 漂移量 b（`drift.mix` 0.5）+ 积分控制（增益 0.5），显卡开关打开。一条路线 = 在起点稳住 20 步 → 走 5 个路标（每个相隔 200 微米，一条顺着推力走、一条顶着推力走）→ 在最后一个路标稳住 20 步。过关线是配置里已经写的两条（用户 12-28 定的）：没有一条中途出事结束（`ended_badly_max` 0）；没有一条没走进最后一个路标的圈（`last_waypoint_missed_max` 0）。租的机器上 8 条同时跑，11 分钟（协调世界时 11:05:34–11:16:42）。

**结果：两条线都没过（`python -m worldmodel.planner.legs report` → `data/20261229_thrust_loops/route/default/ROUTE_REPORT.json`）。** 8 条都因为“团心一步挪动超过 `flung_um`（100 微米）”结束，没有一条走到最后一个路标；6 条连头一次稳住的 20 步都没有做完。照约定没有换做法、没有调数，`flung_um` 没有动。

| 起点 | 路线 | 怎么结束 | 一共几步 | 头一次稳住：做了几步 / 几步在 20 微米的圈里 / 结束时离点多远 | 5 个路标各用了几步 | 末一次稳住 | 超过界线的那一步挪了多少 | 它之前几步各挪了多少（微米，从早到晚） |
|---|---|---|---|---|---|---|---|---|
| 130055 | 顺着推力 | 一步超过 100 微米 | 14 | 14 / 2 / 159.5 微米 | 0、0、0、0、0 | 没走到 | 145.0 微米 | 28.6、87.6、26.3、27.2、43.2 |
| 130055 | 顶着推力 | 一步超过 100 微米 | 10 | 10 / 2 / 101.3 微米 | 0、0、0、0、0 | 没走到 | 108.8 微米 | 44.6、85.3、27.7、29.4、25.6 |
| 130063 | 顺着推力 | 一步超过 100 微米 | 4 | 4 / 0 / 234.1 微米 | 0、0、0、0、0 | 没走到 | 120.1 微米 | 92.7、66.1、49.3 |
| 130063 | 顶着推力 | 一步超过 100 微米 | 4 | 4 / 0 / 234.1 微米 | 0、0、0、0、0 | 没走到 | 120.1 微米 | 92.7、66.1、49.3 |
| 130071 | 顺着推力 | 一步超过 100 微米 | 27 | 20 / 2 / 23.8 微米 | 4、3、0、0、0 | 没走到 | 100.3 微米 | 89.7、11.8、88.4、62.1、94.7 |
| 130071 | 顶着推力 | 一步超过 100 微米 | 51 | 20 / 2 / 23.8 微米 | 26、5、0、0、0 | 没走到 | 103.4 微米 | 24.8、28.1、23.8、39.2、22.9 |
| 130079 | 顺着推力 | 一步超过 100 微米 | 6 | 6 / 0 / 108.4 微米 | 0、0、0、0、0 | 没走到 | 109.8 微米 | 75.4、30.9、43.7、32.6、35.4 |
| 130079 | 顶着推力 | 一步超过 100 微米 | 6 | 6 / 0 / 108.4 微米 | 0、0、0、0、0 | 没走到 | 109.8 微米 | 75.4、30.9、43.7、32.6、35.4 |

说明三点。① 两条路线头一次稳住的点相同（都是起点），所以头一次稳住这一段两条路线做的是同一件事：130063、130079 的两条从头到尾一样；130071 的两条头 20 次决策一样，出了稳住的那一段才分开。② 130055 的两条从第 7 次决策起不一样：团的状态、b、c 都相同，挑的也是同一个候选（6 号，三对的长条坑），可是记录里这个坑偏开团心的方向（`held_at`）两条路线正好差 180°（从第 6 次决策的记录起就是这样），团实际挪的从这一步起不同，往后各走各的。偏开的方向为什么跟着路线变、为什么别的起点没有因此分开，这一轮没有往下查。③ 130071 的两条稳住 20 步以后走了路标：顺着推力的一条用 4 步、3 步进了头两个路标的圈，在去第三个的路上结束；顶着推力的一条用 26 步、5 步进了头两个，也在去第三个的路上结束。

**每一步挪了多少、离当前的点多远（图 `figures/20261229_drift_share/fig_drift_share_route_steps.png`；逐步的数在 `ROUTE_READINGS.json` 的 `steps_list`）。** 每条任务的头一步是全关（量自由漂移）：这一步团自己沿通道漂了 88.9、92.7、80.9、75.4 微米（四个起点），已经贴着 100 微米的界线。之后开着坑的步，多数挪 21–57 微米，隔几步出一个 77–100 微米的大步，直到有一步过线。离当前的点：

| 起点 | 路线 | 决策几次 | 每一步离当前的点：最小–最大（微米） | 漂移量 b 沿通道的分量（量自由漂移的那一次以外）：最小–最大，中位数（微米） | 偏移量 c 沿通道的分量：最大（微米） | b、c 横向分量的最大绝对值（微米） | 候选一共问了几个 | 被 `hazard_max` 挡掉 | 被漩涡检查挡掉 |
|---|---|---|---|---|---|---|---|---|---|
| 130055 | 顺着推力 | 13 | 12.0–159.5 | 23.7–44.5，30.0 | 20.9 | 25.5 | 234 | 74 | 0 |
| 130055 | 顶着推力 | 9 | 8.1–101.3 | 25.6–44.5，33.4 | 8.9 | 22.5 | 162 | 49 | 0 |
| 130063 | 顺着推力 | 4 | 92.7–234.1 | 38.2–48.9，46.4 | 0.0 | 29.6 | 72 | 24 | 0 |
| 130063 | 顶着推力 | 4 | 92.7–234.1 | 38.2–48.9，46.4 | 0.0 | 29.6 | 72 | 24 | 0 |
| 130071 | 顺着推力 | 24 | 7.7–151.2 | 18.7–47.3，30.9 | 40.0 | 20.8 | 432 | 124 | 0 |
| 130071 | 顶着推力 | 51 | 7.7–244.0 | 17.4–55.1，24.0 | 40.0 | 29.6 | 918 | 277 | 0 |
| 130079 | 顺着推力 | 6 | 30.3–108.4 | 21.8–37.7，31.9 | 14.4 | 12.0 | 108 | 32 | 0 |
| 130079 | 顶着推力 | 6 | 30.3–108.4 | 21.8–37.7，31.9 | 14.4 | 12.0 | 108 | 32 | 0 |

**b 和 c 每次决策的值（图 `fig_drift_share_route_terms.png`；逐次的数在 `ROUTE_READINGS.json` 的 `decisions`）。** b（控制器记的“团每步自己多挪多少”）沿通道的分量量完自由漂移以后一直在 17–55 微米之间，没有降下来；c（积分控制往回垫的量）稳住的时候慢慢涨，最大到 40 微米（程序里的封顶，= `transport.ahead_um`），换了要去的点以后回到 0。

**被挡掉的候选。** 117 次决策一共问了 2,106 个候选（每次 18 个）：因为失败的把握超过 `hazard_max`（0.2）被挡掉的 636 个（每次 5–7 个）——点形的坑里的 5 个（候选 9–13）每一次决策都被挡（585 个），三对的长条坑（候选 5–8）另被挡了 51 个（各 2、26、17、6 个）；被漩涡检查挡掉的 0 个。

**超过界线的那一步（逐条看 `tasks/<任务名>/HISTORY.json` 的最后一项）。**

| 任务 | 那一步挑的候选 | 模型给它的失败把握 | 模型说的位移（沿、横，微米） | 实际位移（沿、横，微米） | 当时的 b（沿、横，微米） |
|---|---|---|---|---|---|
| 130055 顺着推力 | 7（三对的长条坑） | 0.004 | 0.2、44.5 | 142.0、29.4 | 23.7、−25.5 |
| 130055 顶着推力 | 24（搬运，两步） | 0.001 | −43.5、3.7 | 两步合起来 83.2、−5.9（其中一步 108.8） | 25.7、6.4 |
| 130063（两条相同） | 7（三对的长条坑） | 0.048 | −9.1、43.5 | 106.7、55.3 | 38.2、−29.6 |
| 130071 顺着推力 | 5（三对的长条坑） | 0.000 | 2.0、24.1 | 97.7、22.9 | 47.3、−3.8 |
| 130071 顶着推力 | 7（三对的长条坑） | 0.000 | 1.2、32.9 | 100.6、24.2 | 18.5、−22.6 |
| 130079（两条相同） | 7（三对的长条坑） | 0.000 | −2.3、−44.8 | 98.4、−48.7 | 21.8、12.0 |

这 8 步有同一个样子：**横向的位移模型说得差不多（差 1–15 微米）；沿通道的位移，挑长条坑的 7 步模型说“几乎不动”（−9 到 2 微米），实际沿通道挪了 98–142 微米**，比头一步全关时自己漂的（75–93 微米）还多；挑搬运的那一条，模型说两步往回走 43.5 微米，实际往前走了 83.2 微米。模型给这几个候选的失败把握是 0.000–0.048，离 `hazard_max`（0.2）很远，所以没有被挡。整条任务里“模型说的位置和实际位置之差”的中位数是 27–57 微米（`ROUTE_REPORT.json` 的 `prediction_gap_um`），加上 b 以后是 26–41 微米。

**程序作者的判断（不是量出来的结论）。** 这一遍和清单第二部分的动机 b 是同一件事：默认模型不认识“团在这么滑的壁面上会顺着推力滑”，它说长条的坑能把团留在原地，而这几步里团沿通道挪的和没有坑时差不多。b 补不上：这几步 b 记的是沿通道 18.5–47.3 微米，团实际比模型说的多挪了 96–142 微米。这 8 步里沟朝哪个方向没有逐步去核对，所以“这几步的坑是不是正好顺着通道、拦不住”只是猜测。这一遍是以后和新模型比的底，照约定不为它改任何东西。

### 71.3 模型：把自由漂移直接加进位置的答案

**为什么（用户清单第二部分的动机，数已在 71.1 核对）。** 全关时团挪多少按定义就是量到的自由漂移；长条的坑只拦横跨沟的那一份推力（三对的漏过去 0.15–0.32，也就是拦住七成到八成半；一对的漏过去 0.77–0.86，只拦住一成半到两成多），顺着沟的几乎全漏过去；这个份额不随推力大小变，随减慢倍数变。这和“坑里的团被一个恒定的力推着”的算式一致：一步的位移 = 没有推力时的位移 + 份额 × 自由漂移。所以让模型直接写“漏过去几成”，比让它从输入里重新学出整段位移省事。

**怎么加的（`worldmodel/model/net.py`；配置 `configs/model_field_unit_drift_share.json` = 第 70 节的 `model_field_unit_free_drift.json` 加一项 `features.free_drift_share`）。**

- 位置的答案（沿、横）= 原样（`reference`）+ 网络写的改动量 × `move_scale_um` + **S × 自由漂移**，S = (e1 + e2) ÷ 2 × I + (e1 − e2) ÷ 2 × [[c, s], [s, −c]]。
- **e1、e2**：每个格子多写 2 个数，过 sigmoid 压在 0–1 之间。e1 = “坑最陡的方向”上漏过去的份额，e2 = “最平的方向”上的。
- **(c, s)**：公式层给每个团算的声场 8 个数里“曲率的偏向”那 2 个数（`worldmodel/model/field.py` 的 `LEAN`；它本来就是“最陡的方向”用两倍角写出来再乘一个大小），除以自己的长度；这 2 个数是 0 时（全关、各向同性）取 (0, 0)，S 就剩 (e1 + e2) ÷ 2 × I。方向不让网络自己学。
- 格子指着哪个团，就用哪个团的自由漂移和 (c, s)（照 `reference` 的做法按指的成数平均；现在用的 `main_clump` 这一种里每个格子都指着主要的团）。连着推的第二步是再答一次，同样加。
- 团心偏到拐点以外时“最陡的方向”会转 90°，哪个方向拦得住由网络自己从平均曲率的正负去认，没有另写规则。
- 自由漂移那 2 个输入保留；失败、还在不在、混进别的团这几个出口，形状小网络，`wall_strength` 都没有动。

**程序作者的做法（清单没有规定的两处）。**

1. **多出来的 2 个数另开一个小的线性层（`share`），没有把作答的那一层加宽 2 行。** 两种写法算出来的东西一样（都是同一层特征的线性组合）；另开一层的好处是作答那一层的权重原封不动地读进来，旧的各个出口逐位不变，开训前的核对可以做到“逐位相同”。
2. **起点取 0.9。** 权重 0、偏置 ln(0.9 ÷ 0.1) = 2.197，所以每个格子一上来 e1 = e2 = 0.9。为什么是 0.9：sigmoid 在 0.9 处的斜率是 0.09（最大是 0.5 处的 0.25），梯度还有最大值的三成半；取 0.99 的话斜率只剩 0.0099，就落到清单说的“梯度几乎是 0 的地方”了。量到的份额里，顺着沟的在 1 上下、一对的长条坑横跨沟的 0.77–0.86，也都在 0.9 附近；要网络往下学的主要是三对的长条坑横跨沟的 0.15–0.32。

**从默认模型接着训时怎么接（`worldmodel/model/train.py` 的 `earlier_state`）。** 默认模型没有自由漂移的输入、也没有 `share` 这一层：笔记第一层多出来的 2 列权重补 0（第 70 节的做法），`share` 用上面说的起点。

**开训前的两件核对（`data/20261229_run_scripts/drift_share/start_checks.py`；笔记本上和租的机器上各跑一遍，训练脚本里它不过就不训）——已通过。** 三个种子各自拿默认模型的权重装进新结构，和默认模型在同一批样本上各答一遍（`data/20261229_drift_share/START_CHECKS.json`）：

| 核对 | 样本 | 结果 |
|---|---|---|
| ① 平放的样本（自由漂移是 0）：新结构的答案和默认模型逐位相同 | 每 10 行取 1 行，14,805 行 × 3 个种子 | 每一个出口都逐位相同 |
| ② 全关、自由漂移不是 0 的样本：新结构的位置 − 默认模型的位置 = 0.9 × 交进去的自由漂移 | 全部 1,470 行 × 3 个种子（自由漂移最大 165.6 微米） | 最大差 0.00007 微米（单精度的舍入）；位置以外的出口逐位相同 |
| 另看的：开着声、自由漂移不是 0 的样本，同样的等式（这时 e1 = e2，S = 0.9 × I，和方向无关） | 每 10 行取 1 行，4,486 行 × 3 个种子 | 最大差 0.00011 微米；位置以外的出口逐位相同 |

租的机器上同一个脚本的结果相同（`START_CHECKS_machine.json`，最大差 0.00007 微米）。

### 71.4 训练：从默认模型接着训三个种子，24 遍；平放的四条判据都过

**训练（`data/20261229_run_scripts/drift_share/train.sh` → `tools/retrain_unit.sh`，`configs/unit_drift_share.json`）。** 数据还是第 70 节并好的那一份（`data/20261229_train_runs_with_thrust_forks`，194,365 行，没有造新的；4 个考试起点一行都没有）。三个种子各从默认模型同一个种子的权重接着训，24 遍，学习率和降法同上一轮（起步是原来的三分之一，第 24 遍降到头），留最后一遍；形状小网络和档次头照旧在新的模型 B 上重训。新模型存在 `models/20261229_unit_drift_share`。租的机器上三个种子同时训，协调世界时 11:18:09 开始、14:17:01 全部做完，用了 2 小时 59 分钟（开工前估的是 3 小时 20 分钟）；没有自己加遍数。

种子 0 每一遍的训练误差：2.76、2.87、2.85、2.82、2.78、2.75、2.71、2.68、2.64、2.61、2.57、2.53、2.50、2.46、2.43、2.39、2.36、2.34、2.31、2.29、2.27、2.26、2.25、2.25——最后三遍每遍只降 0.01 上下（学习率照安排降到头了）；另两个种子最后是 2.19、2.18。上一轮的模型 12 遍结束时是 2.45。验证误差一直在 5.9 上下（验证用的运行里没有带推力的样本，看不出新样本学得怎么样）。

**平放时的四条判据（`python -m worldmodel.model.unit criteria`）。** 租的机器上这一步又以“浮点异常”退出（老问题，连试 4 次都是），照脚本里写的改在笔记本上算（`models/20261229_unit_drift_share/CRITERIA.json`）：**四条都过**。

| 判据 | 新模型 | 默认模型 | 线 |
|---|---|---|---|
| 1-1 大团检验起点上三对的点形声阱 20 个分叉，认出来几个 | 20 个（把握最低 0.986） | 20 个 | 不少于 85 % |
| 1-1 线形和搬运的 48 个分叉里把握超过 0.2 的（误报） | 0 个（把握最大 0.046） | 0 个 | 不超过 10 % |
| 1-2 模型说的失败比例 ÷ 真实的 | 1.007（区间 0.988–1.026） | 1.008 | 0.67–1.5 |
| 1-3 搬运头一步：方向的余弦中位数 / 长度比 | 0.995 / 1.03 | 0.997 / 1.10 | 不低于 0.8 / 0.5–2 |
| 1-4 保持段的形状误差 / 档次准确率 | 0.146 / 0.685 | 0.143 / 0.685 | 不比判据里的对照差 |

这只是第四条线的一半，另一半（考试 18 条闭环）在 71.7。

### 71.5 第一条线（改过的）：过了

**怎么算的（跑之前写死在 `data/20261229_run_scripts/drift_share/lines.py` 开头）。** 样本同第 70.6 节：进训练的大团新样本里，对着最大的团、一步以后团还在、三份模型都答得出团的样本（15,239 行里取各格用的），一条样本 = 分叉里的一步，模型说的取三份的平均，分量取推力的方向（推力比小于 0.1 的组合取沿通道的）。照清单第三部分改的三处：① 长条的坑四格只算这一步真实没有失败的样本（`data.failure_labels`，设置取模型配置的 `failure`：没出事，团心一步挪动不超过 `flung_um`），x = 实际位移，y = 模型说的，斜率不低于 0.8；② 全关两格 x 换成交进去的自由漂移，斜率在 0.8–1.25 之间，量的那一步和后面 5 步都算，不筛失败；③ 圆的坑四格不设线。

**结果（`data/20261229_drift_share/LINE_ONE.json`、`LINE_ONE.npz`；租的机器上算的。图 `figures/20261229_drift_share/fig_drift_share_line_one.png`）。**

| 格子 | 样本数 | 默认模型 | 第 70 节的模型（只加输入） | **新模型** | 三个种子各自 | 相关系数 | 反过来的斜率（x = 模型说的） | 模型和实际之差的中位数（微米） | 线 | 过线 |
|---|---|---|---|---|---|---|---|---|---|---|
| 一对的长条坑，减慢倍数小于 2 | 898 | 0.03 | 0.79 | **0.93** | 0.93、0.94、0.92 | 0.97 | 1.01 | 2.1 | 不低于 0.8 | 已通过 |
| 一对的长条坑，不小于 2 | 3,043 | 0.02 | 0.62 | **0.96** | 0.96、0.96、0.95 | 0.99 | 1.03 | 0.7 | 不低于 0.8 | 已通过 |
| 三对的长条坑，小于 2 | 930 | 0.25 | 0.77 | **0.81** | 0.80、0.84、0.78 | 0.89 | 0.99 | 6.5 | 不低于 0.8 | 已通过 |
| 三对的长条坑，不小于 2 | 3,035 | 0.23 | 0.80 | **0.88** | 0.87、0.90、0.87 | 0.95 | 1.03 | 2.6 | 不低于 0.8 | 已通过 |
| 全关，小于 2（x = 交进去的自由漂移） | 102 | −0.01 | 0.03 | **0.98** | 0.99、0.98、0.98 | 1.00 | 1.01 | 1.1 | 0.8–1.25 | 已通过 |
| 全关，不小于 2 | 258 | −0.03 | 0.02 | **0.96** | 0.95、0.98、0.95 | 1.00 | 1.04 | 0.3 | 0.8–1.25 | 已通过 |

**六格都过。** 要说明的一处：**三对的长条坑、减慢倍数小于 2 的一格是 0.807，贴着线过的**；三个种子里有一个单独算是 0.78（线是按三份的平均定的，平均过了）。这一格反过来的斜率是 0.99：模型说的位移平均起来不偏，斜率低于 1 是因为点散得开（相关系数 0.89），不是整体说少了。

**学出来的份额（同一个文件的 `drift_share`；图 `fig_drift_share_report.png` 的 h）。** 每一格里 e1（最陡的方向漏过去几成）、e2（最平的方向）的平均，和 71.1 里直接从数据量的份额比：

| 格子 | e1（最陡的方向） | e2（最平的方向） | 从数据量的：横跨沟 / 顺着沟 |
|---|---|---|---|
| 一对的长条坑，小于 2 | 0.68 | 0.92 | 0.77 / 0.92 |
| 一对的长条坑，不小于 2 | 0.85 | 0.99 | 0.86 / 0.96 |
| 三对的长条坑，小于 2 | 0.14 | 0.88 | 0.15 / 1.03 |
| 三对的长条坑，不小于 2 | 0.39 | 0.98 | 0.32 / 1.06 |
| 全关，小于 2 | 0.95 | 0.99 | 按定义是 1 |
| 全关，不小于 2 | 0.96 | 1.00 | 按定义是 1 |

网络学出来的和量到的是同一个样子：三对的长条坑在横跨沟的方向拦住六成到八成半，顺着沟的几乎全漏过去；一对的拦得少；全关时两个份额都回到 1 附近。全关时声场的数都是 0，S 只剩 (e1 + e2) ÷ 2，是 0.97、0.98。

**只报、不设线的（同一个文件）。**

- 长条的坑不筛失败时的斜率：0.88（1,218 行）、0.95（3,096 行）、0.81（1,213 行）、0.85（3,096 行）（次序同上表前四行）。
- 全关的两格拿实际位移当 x：0.90、0.98。
- 圆的坑（不设线）：只算没失败的样本时一对的 0.35（469 行）、0.34（1,363 行），三对的 0.65（142 行）、0.50（380 行）；不筛失败时 0.01–0.06。
- 搬运的步（每一步单独答）：减慢倍数小于 2 是 0.62（816 行；只算没失败的 600 行是 0.80），不小于 2 是 0.86（2,064 行；没失败的 2,020 行是 0.90）。第 70 节的模型是 0.48、0.74。
- 小团的分叉（不分减慢倍数，x = 实际位移）：一对的长条坑 0.85、三对的长条坑 0.87、一对的圆坑 0.82、三对的圆坑 0.95、全关 0.63、搬运 0.88。第 70 节的模型是 0.26、0.46、0.52、0.85、0.00（没有报搬运）。
- 长条的坑（没失败的）按“推力比 5 档 × 减慢倍数 5 档”分 25 格，每格的斜率（行 = 推力比的档，从小到大；列 = 减慢倍数的档，从小到大）：

| 推力比 ＼ 减慢倍数 | 1–1.7 | 1.7–2.9 | 2.9–4.9 | 4.9–8.3 | 8.3–14 |
|---|---|---|---|---|---|
| 0–0.1 | 0.66 | 0.85 | 0.78 | 0.80 | 0.93 |
| 0.1–0.2 | 0.64 | 0.69 | 0.95 | 0.97 | 0.77 |
| 0.2–0.4 | 0.90 | 0.82 | 0.89 | 0.77 | 0.88 |
| 0.4–0.6 | 0.67 | 0.84 | 0.94 | 0.81 | 0.77 |
| 0.6–1.0 | 0.87 | 1.04 | 0.85 | 0.86 | 0.92 |

  25 格里 8 格低于 0.8（0.64–0.78），最低的三格都在减慢倍数最小的一档（最滑的壁面）。每格只有 49–432 行，差的中位数是 0.6–13.5 微米（最大的 13.5 微米在推力最大、壁面最滑的那一格，只有 49 行）。这张表不是线。

**检验分叉上同样的算法（第二条线的前一半；笔记本上先算的，`data/20261229_drift_share/LINE_TWO_slopes_laptop.json`）。** 4 个考试起点的 860 条分叉，一条都没进训练：一对的长条坑 0.94（565 行）、1.00（864 行），三对的长条坑 0.81（513 行）、0.94（864 行），全关 0.96（48 行）、0.99（72 行）——六格都在线上，和进训练的样本上差不多。完整的第二条线在 71.7。

### 71.6 顺带要报的三件（只报，不设线，没有为它们改任何东西）

**1. 量到的自由漂移过期（`LINE_ONE.json` 的 `by_fork_step`；图 `fig_drift_share_report.png` 的 f、g）。** 一条分叉 6 步，第 1 步的起点就是量自由漂移的那个状态，第 k 步 = 量完以后过了 k − 1 步。新模型在进训练的大团新样本上，位置预测和实际位置之差的中位数 / 九成的步不超过多少（微米）：

| 量完以后的第几步 | 长条的坑，小于 2 | 长条的坑，不小于 2 | 全关，小于 2 | 全关，不小于 2 |
|---|---|---|---|---|
| 1 | 7.0 / 29.4 | 2.8 / 14.4 | 2.3 / 10.9 | 0.5 / 2.0 |
| 2 | 6.8 / 30.8 | 2.4 / 10.3 | 0.8 / 1.3 | 0.6 / 0.9 |
| 3 | 5.9 / 32.1 | 2.1 / 9.5 | 0.9 / 2.2 | 0.7 / 1.3 |
| 4 | 6.7 / 28.6 | 2.0 / 10.2 | 1.5 / 31.0 | 0.7 / 2.0 |
| 5 | 7.9 / 26.7 | 2.2 / 10.9 | 1.7 / 118.0 | 0.7 / 1.8 |
| 6 | 7.9 / 28.9 | 2.4 / 11.6 | 2.4 / 116.8 | 0.9 / 3.3 |

  长条的坑（只算没失败的步）的误差不随步数涨。全关、减慢倍数小于 2 的一组，中位数一直在 1–2 微米，但第 5、6 步有一成的步差到 117 微米以上——和用户清单第五部分第 1 件说的是同一件事：团漂远了以后，早先量的那个数不再是它现在的漂法（17 条分叉里，第 4 步有 1 条、第 5 和第 6 步各有 3 条差到 100 微米以上）。减慢倍数不小于 2 的没有这个现象。检验分叉上（48 行、72 行）全关各步的中位数是 0.1–3.0 微米，九成的步不超过 5.7 微米。闭环里照旧记 `age_steps`。这一轮没有处理。

**2. 失败出口在带推力的样本上（`failure_outlet`；图的 a–e）。** 大团的起点、对着最大的团的全部行（不要求团还在）。`failure` 的定义和 `flung_um` 没有改。对照的数：0.2 是 `hazard_max`；判据 1-1 是“超过 0.5 的不少于 85 %、误报不超过 10 %”，1-2 是“把握的平均 ÷ 真实比例在 0.67–1.5”——列在这里只为对照，这一轮不当线。

进训练的大团新样本（15,366 行）：

| 动作 | 减慢倍数 | 步数 | 真实失败的 | 其中团还在而挪得远的 | 这里面自由漂移自己就超过 100 微米的 | 失败的步里把握超过 0.2 的 | 超过 0.5 的 | 没失败的步里把握超过 0.2 的 | 把握的平均 ÷ 真实比例 |
|---|---|---|---|---|---|---|---|---|---|
| 一对的长条坑 | 小于 2 | 1,222 | 26 % | 100 % | 90 % | 92 % | 84 % | 8 % | 0.97 |
| 一对的长条坑 | 不小于 2 | 3,096 | 2 % | 100 % | 91 % | 96 % | 81 % | 0 % | 0.97 |
| 三对的长条坑 | 小于 2 | 1,220 | 23 % | 100 % | 66 % | 92 % | 81 % | 16 % | 1.02 |
| 三对的长条坑 | 不小于 2 | 3,096 | 2 % | 100 % | 54 % | 77 % | 56 % | 1 % | 0.97 |
| 一对的圆坑 | 小于 2 | 665 | 27 % | 90 % | 31 % | 93 % | 52 % | 32 % | 0.99 |
| 一对的圆坑 | 不小于 2 | 1,769 | 22 % | 64 % | 4 % | 83 % | 38 % | 30 % | 1.02 |
| 三对的圆坑 | 小于 2 | 300 | 50 % | 83 % | 33 % | 97 % | 87 % | 50 % | 1.06 |
| 三对的圆坑 | 不小于 2 | 758 | 49 % | 70 % | 4 % | 93 % | 81 % | 41 % | 0.97 |
| 全关 | 小于 2 | 102 | 25 % | 100 % | 100 % | 96 % | 88 % | 5 % | 0.92 |
| 全关 | 不小于 2 | 258 | 2 % | 100 % | 100 % | 100 % | 100 % | 0 % | 1.24 |
| 搬运 | 小于 2 | 816 | 26 % | 100 % | 69 % | 85 % | 58 % | 26 % | 0.95 |
| 搬运 | 不小于 2 | 2,064 | 2 % | 100 % | 57 % | 50 % | 16 % | 1 % | 0.92 |

4 个考试起点的 860 条检验分叉（5,132 行，一条都没进训练；这些组合的自由漂移最大 92.7 微米，没有一个超过 100 微米）：

| 动作 | 减慢倍数 | 步数 | 真实失败的 | 其中团还在而挪得远的 | 失败的步里把握超过 0.2 的 | 超过 0.5 的 | 没失败的步里把握超过 0.2 的 | 把握的平均 ÷ 真实比例 |
|---|---|---|---|---|---|---|---|---|
| 一对的长条坑 | 小于 2 | 576 | 2 %（11 步） | 100 % | 91 % | 64 % | 5 % | 2.83 |
| 一对的长条坑 | 不小于 2 | 864 | 0 | — | — | — | 0 % | — |
| 三对的长条坑 | 小于 2 | 576 | 11 %（63 步） | 100 % | 87 % | 76 % | 8 % | 1.15 |
| 三对的长条坑 | 不小于 2 | 864 | 0 | — | — | — | 0 % | — |
| 一对的圆坑 | 小于 2 | 321 | 26 % | 90 % | 79 % | 25 % | 43 % | 0.90 |
| 一对的圆坑 | 不小于 2 | 497 | 18 % | 53 % | 83 % | 49 % | 31 % | 1.26 |
| 三对的圆坑 | 小于 2 | 143 | 45 % | 82 % | 97 % | 68 % | 55 % | 1.01 |
| 三对的圆坑 | 不小于 2 | 211 | 48 % | 70 % | 91 % | 70 % | 41 % | 0.92 |
| 全关 | 小于 2 | 48 | 0 | — | — | — | 12 % | — |
| 全关 | 不小于 2 | 72 | 0 | — | — | — | 0 % | — |
| 搬运 | 小于 2 | 384 | 10 %（37 步） | 100 % | 68 % | 22 % | 24 % | 1.53 |
| 搬运 | 不小于 2 | 576 | 0 | — | — | — | 0 % | — |

  读法（程序作者的判断）。① 长条的坑和全关：真实失败的步全是“团还在而挪得远”，进训练的样本里其中五成半到十成是自由漂移自己就超过 100 微米——推力自己就把团推过了界线，这和坑没有关系，也正是清单第三部分第 ① 处说的那 554 行。把握超过 0.2 的占 77–100 %，闭环里这些候选会被挡掉。② 圆的坑：真实失败的占两成到五成，认出来（超过 0.2）的 79–97 %；代价是没失败的步里也有三成到五成半被说成有危险——照 `hazard_max` 0.2，带推力时圆的坑有一半左右会被挡掉。③ 把握的平均和真实比例大体对得上（0.90–1.26），例外是检验分叉上两格真实失败很少的（一对的长条坑 11 步：2.83；搬运 37 步：1.53），模型在那里偏小心。④ 检验分叉上搬运的步，真实失败的 37 步里把握超过 0.2 的只有 68 %、超过 0.5 的 22 %，是认得最差的一格。

**3. 把握范围的开关（`loss.spread`）这一轮没有开。** 清单写的是“第一条线如果只差在减慢倍数小于 2 的格子、而反过来的斜率在 0.8–1.25 之间，报数时写明，由用户定要不要开”。第一条线六格都过了，这个条件没有出现；六格反过来的斜率是 0.99–1.04，都在 0.8–1.25 里面。

### 71.7 第一条线过了以后：第二条线没过，第三条线没过（5° 少一条），第四条线过了；照约定停下，新模型的“连着走”没有跑

**先估了报。** 清单第七部分写的是“第一条线过了以后，后面各项先估了报，合计会超过上限就先问”。第一条线过了以后，程序作者估后面各项（第三、四条线的闭环和重标范围、第二条线、估计办法的离线检验、“连着走”里新模型的 8 条）合计 1.3–2 小时，加上已经用掉的是 4.5–5.2 小时，不到 10 小时的上限，报了以后开跑。实际跑了的三样用了 28 分钟（协调世界时 14:23:38–14:51:25：闭环和重标范围 19 分钟，第二条线和离线检验 8.5 分钟）。

**跑的是什么。** 配置由 `data/20261229_run_scripts/drift_share/make_configs.py` 从第 70 节写好的那一套复制，只换模型（`models/20261229_unit_drift_share` 的三个种子）和输出的文件夹，别的逐项相同（上传前逐份比过）：任务的头一步全关、量自由漂移，交给模型；漂移量 b 照旧算出来，只当读数、不用它修预测（`drift.reading_only`）；积分控制保留（增益 0.5）；显卡开关打开。依次是：第 67.4 节的 36 条闭环（芯片的 helmet，0°、5°、10° 各 12 条 = 4 个考试起点 ×“稳住 20 步”“顺着推力搬”“顶着推力搬”）；平放的考试 18 条（第 60 节的 5 组）和 `expected` 的 8 条；用这 26 条平放的记录给新模型重标误差范围（`python -m worldmodel.planner.error_range`，`configs/error_range_drift_share.json`）；第二条线和估计办法的离线检验（`data/20261229_run_scripts/thrust/checks.sh`）。

**重标的误差范围（`models/20261229_unit_drift_share/ERROR_RANGE.json`）。** 26 条任务的 158 次决策里，去掉全关的 26 次和重复的 26 次，剩 106 个动作（搬运 42、其余 64），九成的动作不超过：**搬运 26.6 微米，其余动作 14.1 微米**（形状 0.113、0.095）。默认模型的是 22.5、7.9 微米（第 59 节；那是在另一批闭环记录上量的，两份范围不是同一批任务，不能直接比宽窄）。轮流留出一个起点时，位置落在范围里的是搬运 42 个里 35 个、其余 64 个里 57 个；130063 的搬运 10 个里只有 3 个。

**第二条线——未通过（`data/20261229_drift_share/LINE_TWO.json`、`LINE_TWO.npz`；默认模型的是 `LINE_TWO_default.json`；图 `figures/20261229_drift_share/fig_drift_share_later.png` 的 a）。** 样本是 4 个考试起点的 860 条分叉（一条都没进训练），线有两半。

斜率那一半（算法同 71.5）——已通过，六格都在线上，和笔记本上先算的（71.5 末尾）相同：

| 格子 | 样本数 | 默认模型 | **新模型** | 相关系数 | 反过来的斜率 | 模型和实际之差的中位数（微米） | 线 | 过线 |
|---|---|---|---|---|---|---|---|---|
| 一对的长条坑，减慢倍数小于 2 | 565 | 0.06 | **0.94** | 0.97 | 1.00 | 3.3 | 不低于 0.8 | 已通过 |
| 一对的长条坑，不小于 2 | 864 | 0.13 | **1.00** | 0.99 | 0.98 | 0.6 | 不低于 0.8 | 已通过 |
| 三对的长条坑，小于 2 | 513 | 0.29 | **0.81** | 0.90 | 0.98 | 7.2 | 不低于 0.8 | 已通过 |
| 三对的长条坑，不小于 2 | 864 | 0.67 | **0.94** | 0.96 | 0.99 | 2.1 | 不低于 0.8 | 已通过 |
| 全关，小于 2（x = 交进去的自由漂移） | 48 | −0.00 | **0.96** | 1.00 | 1.03 | 0.9 | 0.8–1.25 | 已通过 |
| 全关，不小于 2 | 72 | −0.14 | **0.99** | 1.00 | 1.01 | 0.4 | 0.8–1.25 | 已通过 |

  三对的长条坑、减慢倍数小于 2 的一格是 0.814，和进训练的样本上一样贴着线。

“位置预测落在重标后范围里的比例”那一半（算法同第 70 节，没有改：带坑的每一步，差不超过 14.1 微米算落在里面；搬运的每个动作连着答两步，差不超过 26.6 微米算落在里面；全关的步不算；不筛失败）——**未通过**，五个组合里四个不到 80 %：

| 考试起点用的组合 | 带坑的步：步数 / 落在范围里的 / 差的中位数 | 搬运：动作数 / 落在范围里的 / 差的中位数 | **合计落在范围里** | 线 | 过线 | 默认模型（用它自己的范围 7.9、22.5 微米） |
|---|---|---|---|---|---|---|
| 斜 5°，芯片自己的壁面（减慢倍数 3–9.5） | 807 / 646 / 2.8 微米 | 96 / 96 / 5.9 微米 | **82.2 %**（903 里 742） | 不低于 80 % | 已通过 | 46.8 % |
| 斜 10°，芯片自己的壁面 | 811 / 628 / 3.0 | 96 / 96 / 6.4 | **79.8 %**（907 里 724，差 2 个） | 不低于 80 % | 未通过 | 15.3 % |
| 横着斜 10°，芯片自己的壁面 | 808 / 624 / 3.4 | 96 / 96 / 7.7 | **79.6 %**（904 里 720，差 4 个） | 不低于 80 % | 未通过 | 17.4 % |
| 斜 3°，像血管那样滑的壁面（减慢倍数 1.05–1.22） | 805 / 494 / 9.3 | 96 / 49 / 26.3 | **60.3 %**（901 里 543） | 不低于 80 % | 未通过 | 17.6 % |
| 斜 10°，像血管那样滑的壁面 | 793 / 453 / 12.1 | 96 / 46 / 29.1 | **56.1 %**（889 里 499） | 不低于 80 % | 未通过 | 6.9 % |

差在哪种动作上（笔记本上从 `LINE_TWO.npz` 数的，`drift_share/range_by_kind.py` → `data/20261229_drift_share/LINE_TWO_range_by_kind.json`；只报，不是线）。带坑的步按长条的坑、圆的坑分开：

| 组合 | 长条的坑：步数 / 落在范围里 / 差的中位数 | 圆的坑：步数 / 落在范围里 / 差的中位数 | 圆的坑落在范围外的步里：这一步真实失败的 / 失败把握超过 0.2 的 | 只数失败把握不超过 0.2 的带坑的步时，落在范围里的 |
|---|---|---|---|---|
| 斜 5°，芯片的壁面 | 576 / 568（99 %）/ 1.7 微米 | 231 / 78（34 %）/ 25.8 微米 | 153 步里 52 / 81 | 88.7 %（711 步） |
| 斜 10°，芯片的壁面 | 576 / 568（99 %）/ 1.7 | 235 / 60（26 %）/ 27.9 | 175 步里 58 / 100 | 88.2 %（701 步） |
| 横着斜 10°，芯片的壁面 | 576 / 568（99 %）/ 1.9 | 232 / 56（24 %）/ 28.1 | 176 步里 69 / 106 | 88.6 %（682 步） |
| 斜 3°，像血管那样滑 | 576 / 416（72 %）/ 6.3 | 229 / 78（34 %）/ 23.3 | 151 步里 68 / 114 | 71.3 %（662 步） |
| 斜 10°，像血管那样滑 | 576 / 370（64 %）/ 10.6 | 217 / 83（38 %）/ 23.0 | 134 步里 67 / 103 | 68.3 %（540 步） |

读法（程序作者的判断）。没过有两个不同的原因。① **圆的坑**：五个组合里圆的坑的位置都只有两成半到四成落在范围里（差的中位数 23–28 微米）。这一轮已经定了圆的坑不设斜率的线、改看失败出口，可是“落在范围里的比例”照第 70 节的算法仍把圆坑的位置算在内；芯片的壁面三个组合里，长条的坑 99 %、搬运 100 % 落在范围里，合计被圆的坑拉到 80 % 上下。② **像血管那样滑的壁面**：长条的坑只有 72 %、64 % 落在范围里，搬运只有一半上下（差的中位数 26–29 微米，正好在范围的边上）；这两个组合换哪种数法都不到 80 %（最后一列）。最后一列只是换一种数法看差在哪，不是线，线照原来的算法是没过。

**第三条线——未通过（`python3 data/20261228_run_scripts/integral_hold/report.py` → `data/20261229_drift_share_loops/REPORT.json`；图的 b）。** 线是 0°、5°、10° 各不少于 11 条到位、没有出事。到位率后面是 95 % Wilson 区间。

| 芯片斜多少 | 到位 | 出事 | 没到位的 | 线 | 过线 | 第 67 节（默认模型 + b + 积分控制） |
|---|---|---|---|---|---|---|
| 0° | 12 条里 12 条（76–100 %） | 0 | — | 不少于 11 条、没有出事 | 已通过 | 11 条 |
| 5° | 12 条里 **10 条**（55–95 %） | 0 | 130055“稳住”（20 步做完时离点 22.2 微米）；130071“稳住”（程序在第 20 步出错，没有算完） | 同上 | **未通过** | 11 条 |
| 10° | 12 条里 11 条（65–99 %） | 0 | 130055“稳住”（24.0 微米） | 同上 | 已通过 | 11 条 |

5° 那一组没到位的两条：

- **130055“稳住”**：20 步里 18 步在 20 微米的圈里，最远 23.5 微米，做完时 22.2 微米（沿通道 22.1、横向 1.3）——差 2.2 微米没进圈。
- **130071“稳住”没有算完，是程序出错，不是控制的结果。** 前 19 步做完了（17 步在圈里，最远 22.7 微米，第 19 步以后离点 9.1 微米）；仿真第 20 步（最后一步）刚开始，仿真器里算泡的振动的那一行（`microbubble/bubble_response.py` 的 `_kernel`）以“浮点异常”退出（退出码 −8），任务没有写出结果，汇总照“没到位”数。原因没有查。以前在这台租的机器上记过几次同名的异常（第 48、53、54、62、70 节），都出在给模型打分、算判据表的程序里，同样的命令有时过、有时不过；出在闭环任务里仿真器的这一行，以前的记录里没有过。**这一条如果做完并且到位，5° 就是 11 条、过线；程序作者没有把它算成到位，也没有重跑**（清单：哪条线不过，不换做法、不调数重跑）。怎么处理等用户定（71.8）。

“稳住”的 12 条（做完 20 步时离点多远；括号里是 20 步里几步在圈里）：

| 起点 | 0° | 5° | 10° | 第 67 节：0° / 5° / 10° |
|---|---|---|---|---|
| 130055 | 7.2 微米（20） | 22.2（18），没到位 | 24.0（13），没到位 | 14.6 / 16.1 / 15.1 |
| 130063 | 4.4（20） | 13.6（16） | 12.4（9） | 23.3 / 28.6 / 29.0（三条都没到位） |
| 130071 | 2.1（20） | 没有算完（19 步时 9.1） | 2.3（17） | 16.6 / 0.9 / 14.7 |
| 130079 | 6.2（20） | 3.9（17） | 1.3（17） | 4.1 / 14.0 / 4.1 |

搬运的 24 条全部到位，各用了 4–14 步（步数上限 20）。另记两个读数：模型的位置预测落在它自己的范围里的动作，0° 是 136 个里 130 个，5° 是 116 个里 101 个，10° 是 132 个里 108 个（第 67 节默认模型用它自己的范围是 128 里 101、120 里 68、130 里 37）；只开一对的坑被挑中的次数是 41、15、4 次。

**第四条线——已通过。** 平放的四条判据全过（71.4）；考试 18 条全部到位（82–100 %；线是不少于 16 条）、没有出事，五组是 4、4、4、2、4 条（第 67 节默认模型 + b + 积分控制也是 18 条）。

**估计办法的离线检验（只报、不设线；`python -m worldmodel.planner.estimate offline` → `data/20261229_drift_share/ESTIMATE_OFFLINE.json`；图 `fig_thrust_estimate.png`）。** 在 860 条检验分叉上，拿每条分叉的前 1、2、3、6 步，用新模型反过来估 wall_strength 和自由漂移，和真值比。合起来：减慢倍数估在真值 1.5 倍以内的分叉只有 25–27 %；自由漂移估计差的中位数 12.9–15.0 微米（真值大小的中位数是 21–22 微米/步），估在真值上下 20 % 以内的 25–27 %；多用几步没有变好。分动作看（用 1 步 → 用 6 步）：

| 分叉的动作 | 条数 | 减慢倍数估在 1.5 倍以内的 | 自由漂移估计差的中位数（微米/步） | 自由漂移估在上下 20 % 以内的 |
|---|---|---|---|---|
| 全关 | 20 | 45 % → 15 % | 0.4 → 0.6 | 100 % → 100 % |
| 一对的长条坑 | 240 | 27 % → 8 % | 3.2 → 2.7 | 65 % → 65 % |
| 三对的长条坑 | 240 | 28 % → 30 % | 17.2 → 17.4 | 7 % → 12 % |
| 搬运 | 160 | 34 % → 50 % | 18.0 → 8.6 | 12 % → 14 % |
| 一对的圆坑 | 136–140 | 17 % → 20 % | 69 → 213 | 2 % → 0 % |
| 三对的圆坑 | 59–60 | 24 % → 25 % | 9,592 → 750 | 0 % → 0 % |

  自由漂移只有在全关的步和一对的长条坑下估得准（这两种情况推力大半漏过去，位移里看得见它）；三对的长条坑把横跨沟的推力拦住六成到八成半，从位移里反推不出原来的推力；圆的坑下估出来的数没有意义。减慢倍数在哪种动作下都估不准。这个办法现在没有接进闭环：闭环里的自由漂移是任务头一步全关直接量的，wall_strength 是配置里给的，所以它不影响上面几条线的结果。

**新模型的“连着走”——未运行。** 第 70.1 节定的是四条线都过才走；第二、三条线没过，照清单停下。配置（`configs/closed_loop_route_thrust_drift_share.json`，8 条）写好并传到了租的机器，没有跑。

**例子动画（`figures/20261229_drift_share_cases/`，`data/20261229_run_scripts/thrust/cases.sh` 换成新模型；种子 0）。** 和第 70 节同样的六条考试起点的分叉（画之前按“五种动作各一条，再加一条血管里的减慢倍数”定的，不看模型答得好不好），每条放分叉以后的 6 步：粒子怎么动、声压底色、16 片喇叭的旋钮、模型答的和实际的团。6 步里团心预测差的中位数（微米；新模型 / 第 70 节的模型 /“说团不动”）：

| 分叉 | 新模型 | 第 70 节的模型 | 说团不动 |
|---|---|---|---|
| 全关（130055，斜 10°） | 1.1 | 19.2 | 19.5 |
| 一对的长条坑（130063） | 1.5 | 22.5 | 27.1 |
| 三对的长条坑（130071） | 2.8 | 5.0 | 12.2 |
| 一对的圆坑（130079；团中途被甩） | 8.1 | 7.6 | 9.2 |
| 三对的圆坑（130055，横着斜；团被甩） | 231.9 | 231.6 | 232.7 |
| 三对的长条坑，wall_strength 换成血管里的值（130063） | 18.1 | 9.8 | 35.3 |

  前三条新模型明显更准；圆的坑两条和原来一样（被甩的团位置答不出来，靠失败出口挡）；最后一条（像血管那样滑）新模型的中位数比第 70 节的模型差（18.1 对 9.8 微米；最大的一步是 37.1 对 53.6 微米）——和上面“像血管那样滑的组合落在范围里的少”是同一件事。六条是事先定的，不是挑出来的。

### 71.8 程序、配置、文件；核对过的；没有运行的；机时；同步；等用户定的

**程序（世界模型这一份工程）。**

- `worldmodel/model/net.py`：位置的答案里加“份额 × 自由漂移”（`features.free_drift_share`；`drift_passed`、`share` 这一层）；不写这一项时和原来逐位相同。
- `worldmodel/model/field.py`：给“曲率的偏向”那 2 个数起了个名字（`LEAN`），别的没动。
- `worldmodel/model/train.py`：从没有这一层的模型接着训时，`share` 取起点的值（`earlier_state`）。
- `worldmodel/figures/drift_share.py`（新）：这一节的图（`route`、`lines`、`report`、`later`）。
- `worldmodel/figures/thrust.py`：`estimate` 这张图头一回有正式的数据，排版改了两处（自由漂移的误差从零点几微米到上万微米，那一格的纵轴换成对数刻度；图例挪到格子外面）。
- `data/20261229_run_scripts/drift_share/`（新）：`start_checks.py`（开训前的两件核对）、`train.sh`（核对 → 训练 → 四条判据 → 第一条线）、`lines.py`（改过的第一、二条线和只报的各样）、`route_readings.py`（“连着走”另外要报的读数）、`make_configs.py`（第一条线过了以后的闭环配置）、`range_by_kind.py`（第二条线没过的那一半差在哪种动作上）、`README.txt`（怎么跑）。
- `data/20261229_run_scripts/thrust/loops.sh`、`checks.sh`、`cases.sh`（第 70 节的三个脚本）：各加了“换一版模型跑同一套”的环境变量（模型的名字、结果的文件夹），不给时和原来一样。
- `data/20261228_run_scripts/integral_hold/report.py`（第 67 节的汇总）：文件夹里没有回归的记录时不读它（这一轮没有另跑回归），有的时候和原来一样。

仿真器这一轮没有新的改动。

**配置。** `configs/model_field_unit_drift_share.json`、`configs/unit_drift_share.json`（新模型和它的训练）；`configs/closed_loop_drift_share_*.json`（9 份）、`configs/closed_loop_route_thrust_drift_share.json`、`configs/error_range_drift_share.json`（从第 70 节的那一套复制，只换模型和文件夹）。默认的各份配置没有改。

**数据、模型、图（都是新文件夹或新文件；原始记录都留着，可以自己重数）。**

- `data/20261229_thrust_loops/route/default/`：默认模型“连着走”的 8 条任务、`ROUTE_REPORT.json`、`ROUTE_READINGS.json`。
- `data/20261229_drift_share/`：开训前的核对（`START_CHECKS.json`、`START_CHECKS_machine.json`）、第一条线（`LINE_ONE.*`；默认模型和第 70 节的模型照同一个算法的 `LINE_ONE_default_model.*`、`LINE_ONE_section70_model.*`）、第二条线（`LINE_TWO.*`、`LINE_TWO_default.*`、`LINE_TWO_range_by_kind.json`；笔记本上先算的斜率 `LINE_TWO_slopes_laptop.*`）、估计办法的离线检验（`ESTIMATE_OFFLINE.*`）、各步的日志、`launch/train.log`、仿真器的校验和（`SIMULATOR_MD5_after.txt`）。
- `data/20261229_drift_share_loops/`：第三、四条线的 54 条闭环和 `expected` 的 8 条（`integral/slope_0deg`、`slope_5deg`、`slope_10deg`、`expected`、`exam/` 五组）、`REPORT.json`、重标范围的日志。
- `models/20261229_unit_drift_share/`：三个种子的模型、训练日志、`CRITERIA.json`（笔记本上算的）、`ERROR_RANGE.json`、`cases/`（例子动画用的一步检验）。
- `figures/20261229_drift_share/`：`fig_drift_share_route_steps`、`fig_drift_share_route_terms`（71.2）、`fig_drift_share_line_one`（71.5）、`fig_drift_share_report`（71.5、71.6）、`fig_drift_share_later`、`fig_thrust_estimate`（71.7），各有 PNG 和 PDF；`figures/20261229_drift_share_cases/`：六个例子动画。
- 下载下来的日志里租的机器的账户名已换成 `<user>`。

**核对过的。**

- 清单里的数逐条重算（71.1）——都对得上（三处小的差别写在表里），已通过。
- 第 70 节的模型照改过的算法重算——六格都不过，和清单说的一致（三对、不小于 2 的一格 0.7996）。
- 改了程序以后默认模型的答案：22,566 行 × 3 个种子和第 70 节的记录逐位相同——已通过。
- 开训前的两件核对（笔记本上、租的机器上各一遍）——已通过。
- 传到租的机器的程序和配置（两批 22 个文件）逐个和笔记本上的相同（md5，按路径比）——已通过。
- 新写的 11 份闭环配置和第 70 节的那一套逐项比，只差说明、模型和文件夹——已通过。
- 租的机器上的仿真器：全部跑完以后 70 个文件的校验和和 12-28 开始前记下的相同——已通过。
- 默认模型“连着走”的两条过关线——未通过（8 条都在中途结束）。
- 平放的四条判据（笔记本上算的）——已通过。
- **第一条线（改过的）——已通过**（六格 0.81–0.98）。
- **第二条线——未通过**（斜率那一半已通过；落在范围里的比例 82.2、79.8、79.6、60.3、56.1 %，线是各不低于 80 %）。
- **第三条线——未通过**（0° 12 条、5° 10 条、10° 11 条，都没有出事；线是各不少于 11 条）。
- **第四条线——已通过**（四条判据全过，考试 18 条全到位、没有出事）。
- 租的机器上 `unit criteria` 的浮点异常——未通过（老问题，没有查，改在笔记本上算）；5° 的一条闭环任务在最后一步以浮点异常退出——未通过（没有查，没有重跑）。

**没有运行的。** “连着走”里新模型的那一种（8 条；要四条线都过才走）；B。

**机时。** 租的机器这一轮用了 3 小时 38 分钟（上限 10 小时）：默认模型的“连着走”11 分钟，训练 2 小时 59 分钟，第一条线过了以后的闭环、重标范围、第二条线和离线检验 28 分钟。现在机器空着，没有在跑的东西。

**同步。** 照清单里的许可，这一节写完后同步到 GitHub（`OZAKI39/trial_shape_change` 的 `main` 分支），范围照第 70 节的做法：这一节的程序、配置、脚本、README 和仓库首页；`data/20261229_drift_share/`、`data/20261229_thrust_loops/route/`、`data/20261229_drift_share_loops/`（每条闭环任务只带记录，不带逐步的粒子存档）、新模型、六张图和六个例子动画。**仿真器的改动不在内**：仓库里仿真器的文件夹保持上一次同步时的样子。

**等用户定的。**

1. **5° 那一条没有算完的任务（130071“稳住”）怎么处理。** 它是程序在最后一步出错，不是团没稳住；第三条线过不过就差这一条（现在 10 条，线是 11 条）。程序作者看到的三种办法：
   - 办法 1：在租的机器上把这一条原样重跑一遍（这一条 20 步，和别的任务一起跑时用了不到 6 分钟），不改任何设置，结果是什么就记什么。
   - 办法 2：在笔记本上重跑这一条。笔记本和租的机器算出来的逐位不一样（12-22 记过），等于另做一次试验。
   - 办法 3：不重跑，就按没到位记，第三条线记作没过。
   **程序作者的建议是办法 1**：这一条缺的是结果，不是成绩不好；重跑不涉及换做法或调数。要说明的是，就算它到位、第三条线过了，第二条线仍然没过。
2. **第二条线“落在范围里的比例”没过以后怎么走。** 71.7 的两张表说明差在两处：圆的坑（五个组合都只有两成半到四成），和像血管那样滑的壁面（长条的坑 64–72 %、搬运一半上下）。程序作者看到的三种办法：
   - 办法 1（只改数法）：这一轮圆的坑已经不设斜率的线了，“落在范围里的比例”也只数闭环里真会用到位置的步（失败把握不超过 `hazard_max` 的）。这样数芯片的壁面三个组合是 88–89 %，过线；像血管那样滑的两个组合是 71 %、68 %，仍然不过。所以光改数法只解决一半。
   - 办法 2（补训练）：对着减慢倍数小于 2 的条件补一批分叉接着训。这一档的训练样本本来就少（长条的坑没失败的步 898 + 930 行，减慢倍数不小于 2 的是 3,043 + 3,035 行），第一条线里它也是贴着线过的。要造新数据（这一轮定的是不造），机时要另估。
   - 办法 3（先看闭环）：把新模型的“连着走”当成只报、不设线的试验跑一遍（8 条，配置已经写好并传到了租的机器；第 70.7 节估的机时是 0.5–0.8 小时），直接看在“像血管那样滑”的条件下，新模型比 71.2 里默认的做法（8 条全部中途结束）好多少，再定要不要补、补哪里。
   **程序作者的建议是先做办法 3**：最省，而且“像血管那样滑”正是离线的线没过的地方，闭环里到底差多少现在不知道。它不换默认模型，也不改任何线；第二条线照旧记作没过。
3. **估计办法的离线结果差**（减慢倍数估在 1.5 倍以内的只有两成半；自由漂移只有全关和一对的长条坑下估得准）。它现在没有接进闭环，不影响上面的结果。要不要改、什么时候改，等用户定；程序作者的建议是先放着，等定了闭环里要不要用它再说。
4. **“连着走”里 130055 的两条路线，同一个坑偏开团心的方向差了 180°**（71.2 的说明 ②）。原因没有查。要不要查等用户定。
5. **`loss.spread`**：清单里说的那个条件没有出现（71.6 第 3 件），这一轮没有开，照旧不开。
