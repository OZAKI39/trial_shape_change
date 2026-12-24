# 当前计算链与物理约定

## 调用链

`main.py run`（`fidelity: "PRETRAIN"`）→ `workflows.f10ag.run` → `run_pretrain`：
- `load_pretrain_policy`：读入 `configs/pretrain_policy.json`，里面就是全部生效的规则（2026-11-06 起，用户决定；之前在冻结接触策略 `configs/frozen/contact_policy.json` + `contact_revision.json` 上叠加，冻结文件现在只作证据保留）；
- `control.random_actions`：随机动作（2026-11-06 起，用户决定；种子为运行配置的 `action_seed`）。每段固定 `action_segment_s`（默认 0.1 s）；每段 4 路各以 `channel_on_probability`（0.5）开启，开启时幅值在 [0, 6000) Pa-eq 均匀、关闭为 0，相位在 [0, 2π) 均匀，频率在 `random_actions.frequency_range_Hz`（2–3 MHz）内均匀；每段按“开关 4 个、幅值 4 个、相位 4 个、频率 1 个”的顺序取随机数（关着的通道也取幅值和相位），所以同一种子总是同样的动作。预定义动作表 `inputs/actions.json` 和手写的 `action` / `control` 不再使用；
- `control.pattern_run` / `control.pattern_actions`：图样族扫描动作（2026-11-08 起，用户决定）。`pattern_run` 用 `action_seed` 的独立随机流（`default_rng([seed, 1])`，不改变 `random_actions` 的结果）决定这条运行是不是图样运行（`pattern_actions.share` 0.5；配置的 `action_kind` 优先）并抽出它的频率（3–10 MHz）。图样运行在 `random_start` 之后，由 `run_pretrain` 在参考点算四枚 PZT（圆片或方片）的声压和梯度：`"pattern"`（预训练）取芯片的参考点 `cavity.lumen.center`（Y 形通道芯片为块中心，在主干上、离分叉点 0.875 mm；旧芯片为通道中心），与泡团位置无关；`"pattern_local"`（只由配置指定，检验实验与仿真）取起始泡团的中心。`pattern_actions` 据此生成各段幅相：局部平面波形式 p = −[cos a sin(κx(x−cx−sx)) + (κx/κy) sin a e^{iφ} sin(κy(y−cy−sy))]，零点处的声压梯度大小不变；a、sx、sy、φ 在随机节点（间隔 1–6 s，`default_rng([seed, 2])`）之间线性变化，起点 sx = sy = 0（零集穿过参考点）；整条运行最大一路为声源上限。
- `control.pretrain_segments`：检查随机动作并排成时间上的四路幅相和频率分段（频率在 `frequency_range_Hz` 0.5–10 MHz 内（2026-11-09 起；2026-11-08 起为 2–10 MHz，之前 2–3 MHz），每段可以不同；单路上限 6000 Pa-eq；最多 64 段）；
- `pretrain_context(root, frequency, apparatus)`：物理参数、腔体和四枚 PZT 声源，频率取第一段。芯片文件取策略的 `apparatus`（见下文“芯片”），文件名和 SHA-256 记入 `task.apparatus`；
- `initial_conditions.random_start`：随机初态（2026-11-06 起，用户决定；种子为运行配置的 `state_seed`）。按顺序取：泡数（`bubble_count_range` 64–255 内的整数，均匀；2026-11-08 起，之前 16–128）、长宽比（`aspect_range` 1.0–1.4，均匀）、泡团自己的种子，用 `irregular_cluster_3d` 现场生成三维不规则泡团（弹道聚集加部分重排：碰上即停，85% 概率滚到第二个接触，再 85% 概率沿两泡之间的沟滚到第三个接触；按 x² + (a y)² + (a z)² 取 n 个相连的泡，所以沿一个轴拉长；接触间隙 10 nm）；再取均匀随机的三维朝向（四个正态随机数归一化成单位四元数）和中心位置，每个泡离通道壁和端面至少 `wall_margin_m`（50 µm）。中心位置：旧芯片取沿轴的位置和截面内的位置（在允许的圆内均匀，拒绝抽样），同一种子得到与以前相同的初态；Y 形通道芯片由 `YChannel.random_centre` 在通道内按体积均匀抽取（拒绝抽样），在 50 µm 的离壁要求下 64–255 泡的泡团只放得进 179 µm 宽的主干。顶部孔和运行中的离壁保护一样不考虑；
- `carried_apecss_response`：每个泡一个携带状态的 APECSS 泡（见下文）；运行配置写 `"response": "apecss_table"` 时再套一层 `bubble_response.TabulatedApecssResponse`（振动查表，见下文）；
- `integration.integrate_pretrain`：时间推进。

没有 monkeypatch、动态源码、旧模块 import 或跨阶段继承。

2026-11-06 起冻结的 HF/LF 路径（`Dynamics.step`、`HighFidelity`、`integrate_lf`、Warp 力和壁面内核、声场缓存、响应表读取、稠密 `resistance` / `sequential_step`、`schedule()`）已删除（用户决定），最后一版在提交 `03e0701`。

## 芯片（`apparatus`）

`configs/pretrain_policy.json` 的 `apparatus` 指定芯片文件，`pretrain_context` 按文件内容装配腔体和声源：

| 芯片 | 文件 | 腔体 | 声源 |
|---|---|---|---|
| Y 形通道芯片（2026-11-09 起默认，实验所用） | `inputs/apparatus_y_channel.json` | `geometry.YChannelCavity`：18.6 × 14.4 × 9.75 mm PDMS 块内、位于块高一半的方截面 Y 形通道（主干 179 µm，两支 120.5 / 113.3 µm，深 = 宽）。三段各是从端口到分叉点（再延长半个宽度）的长方体，离壁间隙取三段中的最大值（分叉处略保守）；端口按封闭端面处理 | `acoustics.WaterSquares`：四个侧面中心各一枚 5.4 mm 方形 PZT，与通道同高 |
| T 形通道芯片（2026-11-17 建成，实验现用；策略尚未切换） | `inputs/apparatus_t_channel.json` | 同一个 `geometry.YChannelCavity`（读 `t_channel`）：14.5 × 8.3 × 8 mm 块内、位于块高一半的 T 形通道，宽 1035 µm、深 150 µm；竖部（段名 `trunk`，开通道壁时它的四面壁是接触面，与 Y 形芯片的主干相同）和两个横臂各是从端口到交叉点（再延长半个宽度）的长方体；端口按封闭端面处理（真实端头是以端口为圆心的半圆） | 同一个 `acoustics.WaterSquares`（矩形片）：四个侧面中心各一枚 7 × 8 mm PZT（7 mm 短边竖直），与通道同高；Y−、Y+、X− 、X+ = PZT1、PZT2、PZT3、PZT4（PZT1 朝竖部端点；PZT1/2 接 AFG B，PZT3/4 接 AFG A）；积分点数按片的尺寸查 `PLATE_QUADRATURE_ORDERS`（80 / 128 点） |
| 旧芯片 | `inputs/apparatus_snapshot.json` | `geometry.PDMSCavity`：32.5 × 9 × 9 mm 块内直径 1.6 mm 的直圆通道，X 两端封闭 | `acoustics.WaterDiscs`：四枚 7 mm 圆片 |

两种芯片的 PZT 顺序和 id 相同（Y−、Y+、X−、X+ = PZT1、PZT3、PZT2、PZT4），四路动作含义不变。证据见 `evidence/20261109_y_channel_chip/`。

**实测局部声场（2026-11-17 起，运行配置可选）：** 运行配置写 `"local_field": "inputs/local_field_tchip_20261117.json"`（并写 `"field": "direct"`）时，`pretrain_context` 仍按 `apparatus` 建腔体，但声源换成 `acoustics.MeasuredStandingWaves`：四个一维驻波（沿竖部的节点型 / 峰值型，横跨通道的节点型 / 峰值型），间距按实验条纹（2.75 MHz 时 205 µm，换频率按 1127.5 m/s 外推），在泡处解析计算；四路幅值是峰值声压 [Pa]；泡间耦合仍用水中波数。运行记录 `task.local_field`（文件和 SHA-256）。证据见 `evidence/20261117_local_field_tchip/`。

## 每一步（`integrate_pretrain`）

1. 换段时：设置这一段的幅相；频率变了就调用 `CPUForces.set_frequency`，在同一设备上按新频率重建同一类声源（圆片或方片）的声场，积分点数按新频率重新取，每个携带的 APECSS 泡带着自己的半径、壁速度和气体状态连续进入新频率（驱动相位也连续），传播波数随频率缩放。
2. `forces.CPUForces`：P、∇P 的来源由运行配置的 `field` 决定：
   - 默认 `direct_gpu`（2026-11-04 起）：在 GPU 上于泡的位置直接计算 FNM 声场。圆片用 `gpu.GPUWaterDiscs`：每次调用 ≤512 个点（`gpu.NODE_THREAD_MAX_POINTS`）时用 `_warp_discs.fnm_discs_node_threads`（每个积分点一个线程，块内按固定顺序求和），更多时用 `_warp_discs.fnm_discs`（每个点一个线程，依次累加），两者相差约 1e-15。方片（2026-11-09）用 `gpu.GPUWaterSquares`：≤512 个点且 4 × 积分点数 ≤ 1024 时用 `_warp_squares.fnm_squares_node_threads`（四条边上每个积分点一个线程），否则用 `_warp_squares.fnm_squares`；
   - `direct`：CPU 上的同一模型：圆片 `acoustics.WaterDiscs`，方片 `acoustics.WaterSquares`（矩形活塞的 FNM：沿四条边的一维积分，McGough 2004，梯度用解析式；另有独立的面积分 `rayleigh_reference` 供核查，两者相差约 1e-13）。

   积分点数按频率登记，由声源自己给出（`quadrature_order`），CPU 与 GPU 用同一组点：圆片 ≤5 MHz 96 点、≤10 MHz 192 点（`DIRECT_QUADRATURE_ORDERS`）；方片每条边 ≤5 MHz 48 点、≤10 MHz 80 点（`SQUARE_QUADRATURE_ORDERS`，Y 形通道内与 768 点相差 ≤6e-14）。GPU 与 CPU 相差 ≤2e-13。没有 CUDA 时 `direct_gpu` 直接报错，不改用 CPU。泡的振动响应（`CarriedApecssResponse`，见下文）和 F1/F2 都在 CPU 上算。2026-11-07 起（用户决定）每次力计算的泡间距离矩阵只算一次（`forces.CompiledPairForces.distances`，`native/pair_forces.cpp`，与 `np.linalg.norm` 逐位相同），联立求解、F2、粘附力共用；带传播延迟的 F2（默认）也在这个编译库里（`CompiledPairForces.delayed_pair_forces`，各项与原 NumPy 版相同，末位因求和顺序等不同而有舍入差；库按源码只编译一次，缓存在 `build/pair_forces/`，`evidence/20261107_pair_forces_compiled/`）；不带延迟的 F2（`pair_forces`）仍是 NumPy。`F1 = −0.5 Re[V₁ conj(∇P)]`。`coupling="pairwise"` 时 F2 与 `pair_reference` 逐项相同（向量化），保留各谐波的相关项、原平滑近场正则化和基频双泡单极反馈。`coupling="collective"` 时，基频振动由 `u = χ(P − K u)`（`K_ij = ρω²/(4π d_ij)`，默认再乘传播延迟 e^(−ik d_ij)，见下文）对全部泡联立求解；F1 用 u，F2 的基频项用 `Re[u_i u_j*]`，高次谐波保持单泡值，不再叠加双泡反馈。N = 2 时与 `coupled_fundamental` 相同。`I + χK` 的最小奇异值低于 1e−3 时失败，不做正则化。2026-11-07 起（用户决定）这个最小奇异值在第二个线程上与 F2、F1、粘附力同时计算（`forces.smallest_singular_value`：经 ctypes 调用 `np.linalg.svd` 所用的同一个 LAPACK 函数 `zgesdd`，结果逐位相同；`np.linalg.svd` 计算期间不放开 Python 的全局锁，无法与主线程同时算）（`evidence/20261107_collective_svd_overlap/`）。2026-11-12 起（用户决定）方程 M u = χp 改用 scipy 的 LAPACK `zgetrf` + `zgetrs` 求解（一次 LU 分解，随 `OPENBLAS_NUM_THREADS` 多线程；`np.linalg.solve` 的 `zgesv` 在服务器上始终只用一个核），解与原来逐位相同；最小奇异值检查不再做完整 SVD，而是复用这个 LU：σ_min = 1/√λ，λ 为 (M Mᴴ)⁻¹ 的最大特征值，用 ARPACK 的 Lanczos 法（`eigsh`，相对精度 `LANCZOS_TOL` = 1e-8，起始向量固定）求出，每次乘积只做两次三角回代；泡数不超过 `DENSE_SVD_MAX`（64）时仍用完整 SVD。门限 `singular_guard`（1e-3）和“低于即停止”不变。检查同时改在主线程上、紧接着解方程算，不再放到第二个线程：服务器上 scipy 自带 OpenBLAS 的 LAPACK 被两个线程同时调用会写坏内存（1000 阶 LU 上两个线程同时 `zgetrs` 即崩溃）；结果仍留到接触步之后由 `wait_for_singular_value_check()` 交出，运行停下的位置不变。2026-11-12（第二阶段，`docs/STAGE2-CONTACT.pdf`，用户要求）起：M 由 `forces._assemble_coupling`（Numba，按列并行）直接写进按列存放的数组，元素运算与原 NumPy 写法逐步相同（计入传播延迟时因 NumPy 复数乘法用 FMA 只差舍入），泡数 > 64 时 `zgetrf` 就地分解、不再复制；σ_min 的 Lanczos 用上一次力计算得到的特征向量作起始向量（`CPUForces.singular_vector`，`collective_fundamental` 返回 `(u, smallest, vector)`）；粘附泡对由 `forces._pairs_within_gap`（Numba）按原顺序找出。7000 泡（8 线程）受力从 6.65 s 降到 4.27 s：组装 1.11 → 0.075 s，检查 2.29 → 1.17 s，粘附 0.18 → 0.04 s，峰值内存 3357 → 1897 MiB。每次力计算各部分耗时记在 `CPUForces.timings`，积分循环写入每步记录的 `force_parts`。运行配置 `"blas_threads"`（策略默认 null，由 `OPENBLAS_NUM_THREADS` 决定）给出时整条运行用 threadpoolctl 限定 BLAS 线程数；OpenBLAS 只能往下调（启动时线程较少、之后调高会在第一次 LU 段错误），超过启动时的线程数则运行开始前报错（`evidence/20261112_stage2/`）。7000 泡（服务器，16 线程）：解方程 12.5 s → 1.3 s，检查 84 s → 2.3 s，σ_min 与完整 SVD 至少前 4 位相同（`evidence/20261112_osqp_contact/`）。同日起（用户决定）力不再等检查结果就交出，积分循环在接触步之后、记录和接受这一步之前调用 `CPUForces.wait_for_singular_value_check()`，检查与接触步同时算；不通过时停在同一步、原因和保存的轨迹与以前相同（`evidence/20261107_svd_defer/`；之前的等待测量已于 2026-11-09 按用户要求删除）。2026-11-09 在 Y 形芯片上的剖析：这项检查约占每步时间的 70%（`evidence/20261109_y_channel_chip/`）。2026-11-15 起（受力优化，用户要求）：`native/pair_forces.cpp` 的泡间距离和 F2 按行（每个泡一行）分给 `CPUForces.threads` 个 OpenMP 线程，每行按原单线程逐对循环加到这个泡上的顺序累加，结果逐位相同（每对算两次）；组装 M 的 Numba 线程数也设为它（策略 `"force_threads"`，默认 12，运行配置可改）——Numba 默认用全部 32 个逻辑核时，OpenMP 线程空转与计算线程抢核，700 泡组装要 6.7 ms，12 线程 0.8 ms；距离矩阵和 M 每个 `CPUForces` 只分配一次（`distance_workspace`、`coupling_workspace`，`collective_fundamental(..., workspace=)`）；σ_min 的 Lanczos 用 Krylov 维数 `LANCZOS_NCV` = 8（原 scipy 默认 20，热启动乘积 21 → 17 次，精度判据不变）。700 泡 WAVYCONT_QPALM 每步 50.0 → 35.8 ms，泡位置逐位不变（`evidence/20261115_force_opt/`）。这是探索性近场模型，不是标定过的多极/多泡径向求解。
3. `hydrodynamics.sparse_resistance`：gap/R < 0.1 的泡对按原 `phi(e)=0.5/e−0.45 log(e)−(3/56)e log(e)`、floor=0.001 构造法向润滑阻力，其余为单位阵；稀疏存储，与原稠密 `resistance()` 同一矩阵。
4. `contact.sparse_sequential_step`：原 Sequential QP（每个物理步冻结声力和阻力，只更新接触法向几何），只对候选泡对（本步可能接触的泡对）施加约束，并检查步后没有候选外的接触（`CANDIDATE_COVERAGE`）。`tier=pretrain` 时：2026-11-06 起（用户决定）每个有约束的 QP 都直接用 DAQP 求解，不再先试主动集（见下文；同日先用过 qpOASES）；当天之前先用主动集，失败时交给兜底求解器（OSQP，后为 qpOASES）；残差容差为 1e−10 m、rtol 1e−4；对偶容差随力尺度；0.1R 限制作用于本步实际位移。检查局部 QP、真实非穿透、真实互补、真实法向反力平衡和接触修正；2026-11-06 起这些 Gate 只记录，不决定是否接受。三维密集接触网络上（约 3N − 6 个线性相关的接触）主动集几乎每步以“等式不相容”结束，OSQP 兜底又常常 5 万步不收敛，运行在 0.1 s 内停止（`evidence/20261106_fixed_step_dt/`）。原接触策略：hard geometry 1 nm、接触修正 0.1R、force residual `1e−16 N + 1e−8 × scale`；全部数值以冻结 JSON 和 `configs/pretrain_policy.json` 为准。
   预训练档默认 `contact: "compiled"`（2026-11-04 起）：`contact.CompiledContactStep` 一次调用 `native/contact_step.cpp`，完成 `sparse_resistance` + 这一步的全部计算（同样的候选对、容差和 Gate；分解换成 Eigen 的稀疏 Cholesky）。2026-11-06 起每个有约束的步在库内直接调用 DAQP（`native/daqp_qp.cpp` 的 `contact_ldp()`；同日先为 qpOASES），热启动用的泡对由 `CompiledContactStep.active_pairs` 逐步传入传出；当天之前用主动集，失败的步整步交给 Python 版。库由 `contact.cached_contact_library(daqp_dir, …)` 把 `native/contact_step.cpp`、`native/daqp_qp.cpp` 和 DAQP 源码（C，每个 .c 文件前加 `-x c`）按源码、编译器及版本、编译选项和 Eigen 版本只编译一次，放在 `build/contact/<键>/`（编译选项 `-O3 -mavx2 -mfma -fPIC -shared`，2026-11-07 起加 AVX2/FMA，用户决定：需要支持 AVX2 和 FMA 的 x86-64 CPU，结果与默认编译差在末位，`evidence/20261107_contact_avx2_fma/`），两种接触步都用它；编译记录（含 DAQP 提交）写入 `EXECUTION.json` 的 `identity.compiled_contact`，`native/*.cpp` 计入 `source_sha256`。`contact: "python"` 为原 Python 版。
   DAQP（2026-11-06 起，取代同日先用的 qpOASES）：`native/daqp_qp.cpp` 的 `contact_ldp` 调用 DAQP 0.11（按它的 `daqp_quadprog` 的步骤：建立、装入热启动、求解；对偶主动集法，默认容差：原始容差 1e-6，以 R 为单位），解的是接触二次规划 min ½sᵀAs − bᵀs，Bs + g ≥ 0 的最小距离形式：用这一步 A 的 Cholesky 分解 A = Pᵀ·L·Lᵀ·P（C++ 步用已有的稀疏分解，Python 步用稠密分解），令 z = Lᵀ·P·s、z0 = L⁻¹·P·b、M = B·Pᵀ·L⁻ᵀ、w = z − z0、d = −g − M·z0，DAQP 解 min ½‖w‖²，M·w ≥ d（不给 H），再得 s = Pᵀ·L⁻ᵀ·(w + z0)，乘子与原问题相同。这样 DAQP 跳过对 A 的稠密分解和对全部约束的变换（原来占接触步约 90% 的时间，`evidence/20261106_daqp_ldp/`）。以上一次 DAQP 求解时贴紧的泡对（按泡编号对应）作初始工作集热启动。2026-11-07 起（用户决定）这些约束整块装入：一次矩阵乘法算出它们的表 G = M_A·M_Aᵀ（M_A 是 DAQP 归一化后的这些约束行），按原顺序一次 Cholesky 分解，把分解直接写进 DAQP 的工作区，DAQP 从这里照常迭代（原来由 DAQP 一个一个加入，122 泡时约占每步 45%，`evidence/20261107_daqp_block_warm_start/`）。若有主元小于 DAQP 的 `sing_tol`（有接触依赖其余接触），改用选主元分解（每次取消元后剩下的最大主元），依赖的接触留在工作集外。两张表的内存在调用之间保留（每步释放约 1 MB 会让 Python 侧的力计算反复缺页）。C++ 接触步在库内调用它，Python 接触步通过 `contact.DaqpQP`（每条运行一个对象）调用同一个库；返回 `daqp_solved` 以外的状态时整条运行停止。迭代上限 `daqp.iteration_limit`（10000），整条运行的迭代总数记在 `SUMMARY.json` 的 `daqp_iterations`。DAQP 源码用运行配置的 `"daqp_dir"` 或环境变量 `DAQP_DIR` 指定。见 `evidence/20261106_daqp_contact/`、`evidence/20261106_daqp_ldp/`、`evidence/20261107_daqp_block_warm_start/`；qpOASES 兜底和求解器对比的证据已于 2026-11-09 按用户要求删除。
   OSQP（2026-11-12 起可选，第一阶段 `docs/STAGE1-CONTACT.pdf`，用户要求）：运行配置 `"contact_qp_solver": "osqp"`（策略 `contact_qp_solver` 的默认值 2026-11-15 起为 `"qpalm"`，之前为 `"daqp"`；只用于 C++ 接触步）。`CompiledContactStep` 每条运行建一个 OSQP 求解器（`osqp_contact_new`，设置取策略的 `osqp`：`eps_abs` = `eps_rel` = 1e-6、`max_iter` 10000、polishing、warm_starting），`contact_step` 在需要解二次规划的步把同一个问题原样交给它（`native/osqp_contact_solver.cpp`）：P = A 的上三角，q = −b，C = B（第 k 行在泡 i 的三个坐标上为 −n_k、在泡 j 上为 +n_k），l = −offset，u = +∞，都是稀疏 CSC（Eigen 稀疏矩阵，下标类型与 OSQP 的 64 位 `OSQPInt` 一致），不构造 M、G。接触乘子 λ = −y（OSQP 的 y 在下界起作用时 ≤ 0）。候选泡对与上次相同且 P 的稀疏结构（随润滑泡对变化）不变时，用 `osqp_update_data_mat` / `osqp_update_data_vec` 原地更新，OSQP 从上次的解继续；否则重建工作区，用上次的位移和仍在候选里的泡对的乘子（按泡编号对应，新泡对为 0）热启动。OSQP 报告 `OSQP_SOLVED` 以外的状态时返回 `osqp_not_solved`，整条运行停止。自由位移本来满足全部约束时仍直接返回，不调用 OSQP。每步记录接触步总耗时 `contact_s`、二次规划各部分耗时（`qp_build_s`、`qp_setup_s`、`qp_update_s`、`qp_solve_s`）、`qp_rebuilt`、`osqp_status`、`osqp_polish` 和 `solver_iterations`；`SUMMARY.json` 记 `contact_qp_solver`、`<solver>_iterations` 和 `contact_s`。接触库按 `cached_contact_library(..., osqp_dir=...)` 另编一份（`-DCONTACT_WITH_OSQP`，链接 `libosqpstatic.a`）；OSQP 1.0.0 用 CMake 编译（Release、双精度、内置 QDLDL、关闭中断处理），安装目录用运行配置的 `"osqp_dir"` 或环境变量 `OSQP_DIR` 指定。DAQP 路径不变（新代码重跑 11-11 的一条运行前 1560 步，位置逐位相同）。见 `evidence/20261112_osqp_contact/`。
   ProxQP（2026-11-12 起可选，第二阶段）：`"contact_qp_solver": "proxqp"`，同一个稀疏问题交给 ProxSuite 0.8.2 的 ProxQP（`native/proxqp_contact_solver.cpp`，仅头文件的 C++17，H = A、g = −b、无等式约束、C = B、l = −offset、u 为 ProxQP 的无穷边界；设置取策略的 `proxqp`：eps_abs 1e-6、eps_rel 0、max_iter 10000；接触乘子 λ = −z；原地更新或重建加热启动，与 OSQP 后端相同）。接触库按 `cached_contact_library(..., proxsuite_dir=...)` 另编一份（`-DCONTACT_WITH_PROXQP -std=c++17`），安装目录用运行配置的 `"proxsuite_dir"` 或 `PROXSUITE_DIR`。状态 `proxqp_solved` / `proxqp_not_solved`（后者停止运行）。在 2000 / 7000 泡上接触步 7.7 / 34.9 s，OSQP 0.30 / 3.9 s，所以不建议使用（`evidence/20261112_stage2/`）。
   QPALM（2026-11-14 起可选，2026-11-15 起是默认（用户批准；之前默认 DAQP），第三阶段 `docs/STAGE3 - GLOBAL.md`，用户要求）：`"contact_qp_solver": "qpalm"`，同一个稀疏问题交给 QPALM 1.3.0（近端增广拉格朗日法，内层用半光滑牛顿法，稀疏 LDLᵀ 分解在有效约束变化时做低秩更新而不重新分解；C 语言加 C++ 接口，LGPL-3.0；`native/qpalm_contact_solver.cpp`）：Q = A 的上三角，q = −b，约束矩阵 = B，下界 −offset，上界 1e20（QPALM 表示单边约束的记号）；设置取策略的 `qpalm`（eps_abs = eps_rel = 1e-6、max_iter 10000，其余为 QPALM 默认）；接触乘子 λ = −y。候选泡对和 Q 的稀疏结构不变时用 `update_Q_A`、`update_q`、`update_bounds` 原地更新（保留符号分解），否则重建；两种情况都显式用上一步的位移和仍在候选里的泡对的乘子热启动（QPALM 不给初值就从零开始）。状态 `qpalm_solved` / `qpalm_not_solved`（后者停止运行），`osqp_status` 一栏记 QPALM 的 `status_val`（1 解出，−2 达到迭代上限），`solver_iterations` 记 QPALM 的迭代数。接触库按 `cached_contact_library(..., qpalm_dir=...)` 另编一份（`-DCONTACT_WITH_QPALM -std=c++17`，加上 QPALM/LADEL 的 CMake 目标导出的编译宏 `QPALM_DEFINES`，链接 `libqpalm_cxx.a`、`libqpalm.a`、`libladel.a`、`libladel_amd.a`），安装目录用运行配置的 `"qpalm_dir"` 或 `QPALM_DIR`。同日起每个接触库都有 `contact_qp_export`（`CompiledContactStep.export_qp`）：把某一步第一次线性化时的二次规划（A、b、候选行、法向、offset）原样交出、不求解，用于在运行外用别的求解器检查某一步；候选泡对的查找为此抽成 `find_candidates`，接触步与导出共用，结果不变（服务器全部测试通过）。默认改成 QPALM 后：没写求解器的运行都要有 QPALM 安装（`QPALM_DIR`）；Python 版接触步只支持 DAQP，要写明 `"contact_qp_solver": "daqp"`，否则运行开始前报错；以前用默认值跑的运行要复现，在配置里写 `"daqp"`。见 `evidence/20261114_qpalm_contact/`、`docs/QPALM_CONTACT_SOLVER.md`。
   窄候选名单（2026-12-15 起的运行开关 `"contact_candidates": "relative"`，世界模型工程“加快预训练数据生成的改动清单”改动 5；不写时与以前逐位相同；只用于 C++ 接触步；预训练样本生成器从 2026-12-15 起写着它）：候选行原来按“全场最快的泡这一步能走多远”取（间隙 ≤ 2 × 最大自由位移 + 0.5R），全部交给二次规划的求解器。低音调把团推散的步里少数几个泡走得很快，名单于是比真正顶着的对多几十倍（两个存下的步，每个小步的中位数：18008 行比 725 对、24383 行比 506 对），接触步的用时约 99 % 花在求解器上，并且随名单的长短涨（秩相关 0.89、0.91）。开关打开时这份名单照旧建，`ILLEGAL_INITIAL`、各项 Gate 和 `CANDIDATE_COVERAGE` 照旧在它上面算（“安全名单”），但交给求解器的只有按自己的相对自由位移可能碰上的行：泡对是间隙 ≤ R × |free_i − free_j| + 0.5R，壁的行是间隙 ≤ R × |free_i| + 0.5R（free 以 R 为单位）。每次解完，把没交出去的行用同一个线性化约束查一遍：解把哪一行压进去超过 `primal_violation_m`（1e-10 m），就把它补进去，由求解器热启动重解；补 3 轮以后还有被压进去的行，就把整份安全名单交出去，这就是不开时的那个问题。这个二次规划严格凸、解只有一个，留在外面又没被压进去的行在解里本来就不起作用，所以开不开只差求解器的精度。每个小步的记录多两个数：`solver_candidate_count`（这一步最后一次交给求解器多少行；不开时等于候选行数，没有解过是 0）和 `candidate_refill_rounds`（补了几轮；不开时是 0）。对照（世界模型工程 `data/20261215_accel_checks/candidates`，从三条算过的运行里取出的三个步，各 200 个小步，另租的机器）：开关关着时位置、相机画面、每个小步的计数和改动以前逐位相同；平稳的 2.75 MHz 步（793 个粒子）开了以后粒子位置相差不到 1 × 10⁻⁶ µm（步末最多 6 × 10⁻⁷ µm），用时不变；两个低音调的步（0.30 MHz、334 个粒子；0.50 MHz、278 个粒子）交给求解器的行从每个小步平均 18740、21953 降到 4207、2949，接触步每个小步 260 → 89 ms、182 → 50 ms，整步 64 → 26 s、40 → 13 s，69、82 个小步补过名单，有一个小步退回了整份名单。这两个步对极小的差别本来就敏感：声源幅值乘 1.000001 重算一遍，步末粒子位置和原来的中位差是 92、212 µm，整步的用时也变成 114、41 s；开关带来的差别同样大（中位差 85、178 µm）。`TRUE_GEOMETRY`、`CANDIDATE_COVERAGE` 在所有小步通过；只记录的那几项 Gate（`CONTACT_CORRECTION`、`CONTACT_REACTION_BALANCE`、`TRUE_GAP_COMPLEMENTARITY`，少数小步的 `LOCAL_QP`）在低音调的步里开不开都有不通过的小步。1000 个粒子以上的运行没有量；`tests/` 里的测试这次没有跑。
   验证用的软连接 `contact: "soft"`（2026-11-04 加入）已于 2026-11-06 删除（用户决定），其验证证据也已于 2026-11-09 按用户要求删除。
5. 步长：固定步长（2026-11-06 起，用户决定；默认 `stepping.fixed_step_s` = 1 ms，运行配置可写 `fixed_step_s`）。运行时长、每个控制段和存帧间隔都必须是步长的整数倍，时间 = 步数 × 步长，所以每步正好落在控制切换和存帧时刻上。每步：在当前位置算力和阻力，做一次接触步，只线性化一次（策略 `max_sequential_qp` = 1）；每步都接受，Gate 只记录。线性化约束比真实约束更严，解出的步不会穿透。整条运行只在以下情况停止（FAIL，保留已算的前缀）：约束问题解不出（DAQP）、真实重叠超过 1 nm、出现候选外的接触、泡离壁太近。原来的自适应步长（按 0.5% R 调步长、Gate 失败减半重算、记住失败步长、`step_control`）已删除：步内因力平衡 Gate 不过而重新线性化会让泡团转快 31–807%，只线性化一次则准确（这两次步长扫描的证据已于 2026-11-09 按用户要求删除）。1 ms 的依据：4 个三维随机初态与 0.1 ms 相比，不重排的 ≤0.47 px，2 ms 时 76 泡有泡被甩出；当时发现 76 泡以上时 OSQP 兜底常解不出、运行在 0.1 s 内停止（`evidence/20261106_fixed_step_dt/`），2026-11-06 起改为每步直接用二次规划求解器（先 qpOASES，后 DAQP）。1 ms 不够的两种情形：2–3.3 MHz 下的弱粘附泡团（甩泡，步长减到 0.1 ms 仍不收敛，`evidence/20261108_pretrain_ranges/`）；0.5–2 MHz 低频检验用 0.1 ms（`evidence/20261109_lowfreq/`）。
6. 泡离通道壁或端面不到 2R 时停止（本档没有壁面作用力）。间隙由腔体的 `clearance` 给出：旧芯片为离圆柱壁和端面的距离；Y 形通道芯片为离三段长方体的壁、底、顶和端口端面的距离。只保存请求的保存时刻，失败时保留接受前缀；失败提议不混进合法轨迹。
   浮力与通道壁（2026-11-13 起，用户决定；芯片平放，z 竖直向上；运行配置开关，策略默认都关，以前的运行不变）：`"buoyancy": true` 时 `CPUForces` 给每个泡加浮力 ρ g (4/3)π R_i³（+z，`gravity_m_s2` 9.81，静止半径，忽略气体密度；R = 1.78 µm 时约 0.25 pN），记在 `buoyancy_force_N`。`"walls": "trunk"` 时主干的顶、底、两侧四面壁（`geometry.YChannel.trunk_walls`，y、z = ±89.5 µm）是 C++ 接触步的硬接触：每个离壁不远的泡一行约束，像一个不动的伙伴（j = −1 − w，(Bs)_k = −n_w·s_i，间隙 c_w − n_w·x_i − R_i），候选范围与泡对相同（间隙 ≤ 2 × 最大自由位移 + 0.5R），每个泡的约束行排在它的泡对之前，整体仍按 (i, j) 排序；DAQP、OSQP、ProxQP 都能用，`wall_active_count` 记带接触力的壁接触数，覆盖检查也查壁。近壁加球对平面润滑阻力（Cox & Brenner 1967 的奇异部分 1/e − ln(e)/5，e = 间隙 / R_i，单位 6πμR_i，启动 0.1、下限 0.001 与泡对相同），加在泡自己的 3 × 3 块上。这时离壁 2R 停止的保护只管主干有壁那一段的两端：端口和分叉点前一个通道宽度处的开口（`YChannel.walled_section_gaps`、`YChannelCavity.walled_clearance`）。只有 C++ 接触步支持壁；声场仍是均匀水自由场（壁不反射），泡与壁之间没有粘附，泡与泡之间的流体作用仍只有润滑（各泡各自受 Stokes 阻力），所以泡团上浮大约与单个泡一样慢（`evidence/20261113_walls/`）。
   整团阻力（2026-12-13 起的运行开关；任务里写 `"cluster_drag": "body"` 才开，不写时算出来的轨迹与以前逐位相同；世界模型的预训练样本生成器 `new_microbubble_world_model/configs/generator.json` 在 2026-12-13 到 12-14 之间写着它，之后换成下面的 `"rpy_bonded_turn"`）：上面说的“各泡各自受 Stokes 阻力”等于假设水能从泡和泡之间自由流过，一团泡被外力拖着整个走时，阻力是全部泡的阻力之和。开关打开时，`hydrodynamics.body_drag_force` 在力算完之后、接触步之前给每个泡（粒子）再加一份力，让连在一起的每一块整块平移时只受一个实心球的阻力：中心距小于两个接触半径之和的 1.25 倍（`BODY_LINK_OVER_SUM`）的泡连成块（单独一个泡也是一块）；块的半径 r_body = √5 × 块内各泡中心三个主方向标准差的几何平均（均匀的球这样算出来是它的半径），不小于“体积等于块内各泡体积之和的球”的半径；第 i 个泡加的力 = 阻力半径_i × 块受的合力 × (1 / r_body − 1 / 块内阻力半径之和)。各泡仍按自己的阻力走，所以这份力给块内每个泡加上同一个速度：块内泡与泡的相对运动（变形、重排、润滑）不变，只有整块的平移变成 合力 ÷ (6πμ r_body)。有壁时，块里有泡的表面离某面壁不到自己半径的 0.1 倍（`BODY_WALL_GAP_OVER_RADIUS`），这块多出来的速度里指向这面壁的那一份不加（靠在壁上的块不能整块往壁里走；各泡自己的力照旧把它压在壁上）。带这个开关的运行多一个标签 `CLUSTER_BODY_DRAG`。没有做的：壁对贴壁滑动的块的额外阻力、块的转动、块与块之间隔着水的相互影响；r_body 对很扁、很细长的块只是粗略的数。验证测试（三种阻力的对照、声阱挪动时团跟不跟得上）和打开之后生成器、“弄松 → 压”的对照见 `new_microbubble_world_model/README.md` 的“整团阻力”两节。

   粒子间流体相互影响（2026-12-14 起的运行开关；任务里写 `"cluster_drag": "rpy"` 才开，不写时算出来的轨迹与以前逐位相同）：整团阻力只改整块的平移，块内的相对运动（变形）仍按“各泡各自受阻力”算，两样的快慢差一两百倍，而且一个泡一脱离块，阻力立刻换一种算法、速度突然变成几倍。开关写 `"rpy"` 时不再分块，`hydrodynamics.interaction_force` 在力算完之后、接触步之前给每个泡（粒子）加一份力，让它没有接触时的速度等于“算上别的泡带起来的水流”以后的速度：把每个泡当成半径是接触半径的球，用不等大、不重叠的球的 Rotne–Prager–Yamakawa 远场公式（公式写在函数说明里；中心距小于两个半径之和的一对按刚好挨着算）由全部泡受的力算出每个泡的速度 v，加的力 = 6πμ × 阻力半径 × v − 原来的力。平移和变形于是出自同一套算法：整团受一样的力时，平均速度是同样大的实心球的 1.16–1.31 倍，中间的泡快、外圈的慢；泡脱离时速度连续。壁的处理同整团阻力（泡的表面离某面壁不到自己半径的 0.1 倍时，加的力里指向这面壁的那一份不加）。带这个开关的运行多一个标签 `PARTICLE_FLOW_COUPLING_RPY`。三处近似：（1）有接触时，接触步仍按各泡自己的阻力分配位移，完整的相互影响矩阵没有交给接触求解器；（2）加的力只由外加的力算出，不含接触的反力，所以它把接触力放大了，粘附力却还是原来那么大；（3）只有隔着水的远场影响，挨得很近的一对之间的润滑仍在 `sparse_resistance` 里。计算量随泡数的平方涨。2026-12-15 起（世界模型工程“加快预训练数据生成的改动清单”改动 4）“由全部泡受的力算出每个泡的速度”这个求和是编译的逐对循环（`hydrodynamics.flow_velocity_pairs`，Numba），不再建 n × n 的数组；哪些泡粘成一块，用 `cKDTree` 只查离得近的对，判断的规则不变。和以前的算法比（世界模型工程 `data/20261215_accel_checks/flow_sum`：1332 个粒子，分块、转动、壁、壁的修正都开着，随机的力），加的力最大相差 2.4 × 10⁻¹⁵（÷ 最大的力），一次调用 100.4 毫秒 → 15.7 毫秒（另租的机器上一个核，各 20 次的中位数）。改以前只开 `"rpy"` 时的用时：125 个粒子 0.7 毫秒、625 个 14 毫秒一次（旧服务器空闲时量的）。

   第（2）处近似的处理（任务里写 `"cluster_drag": "rpy_bonded"`）：靠接触、粘附或壁撑住的受力平衡本来不带起水流，可是上面加的力只由外加的力算出，没有算进这些反力。压实的团里于是出了三件事。其一，声阱挤它时，加的力要求一种“沿挤的方向往里、往两边往外”的流动，只剩粘附力拦着——压实的团在声阱下从几乎不动变成明显流动。其二，粘力本身（团内成对出现、互相抵消，平均每个粒子约 230 pN，比声力大）也被当成“会带起水流的力”，在不对称的团上这些水流合起来不是零：不出声时团自己以每秒最多 340 µm 漂走。其三，被浮力顶在通道顶上的团，浮力同样被放大（48 个粒子的压实块：加的力是浮力的 11 倍），壁只拦住贴着它的那一层泡，下面的泡被往上推，不出声放 0.1 秒团就被压扁（35–72 µm 厚的团变成 20–25 µm 厚）。写 `"rpy_bonded"` 时，表面相隔不到粘力作用范围（`adhesion_range_m`，0.2 µm）的泡算粘在一起，粘成的一块在算水流时当成不变形的一块：（a）只有整块受的合力带起水流——合力按各泡的阻力半径分到块内每个泡上再去算水流，块内互相抵消的力（粘力、声阱里一边往里挤一边往外推的那一份）不带起水流；（b）壁按块来算——块里有泡的表面离某面壁不到自己半径的 0.1 倍（`BODY_WALL_GAP_OVER_RADIUS`），这一块就算靠在这面壁上，合力里指向这面壁的那一份由壁顶住，也不带起水流；（c）算出来的加的力整块合起来，再按各泡的阻力半径分回去——整块多出同一个速度（块内各泡加的速度按阻力加权的平均），其中指向所靠的壁的那一份不加。于是块内泡与泡的相对运动和不开开关时一样（各泡自己的力 ÷ 自己的阻力），整块受一个力时像实心球那样走（平均速度是同样大的实心球的 1.16–1.31 倍）；没有粘着邻居的泡自己就是一块，照旧用自己的力、自己那份加的力和上面“rpy”的壁规则。代价是泡离开块的那一刻，速度从“块的”换成“自己的”，又有一次小的突变（量到的数见 `new_microbubble_world_model/README.md` 第 34 节）。只写 `"rpy"` 时这三条都不做（照修改方案原样，留作对照），所以它不适合用在有粘力、有浮力的压实的团上。标签 `PARTICLE_FLOW_COUPLING_RPY_RIGID_BONDED_BLOCKS`。“粘在一起”只按表面的间距判断，和粘力的大小无关：粘力设成 0 的运行照样分块（预训练样本从 2026-12-14 起粘力取 0，团只靠声力聚着）。写了 `"rpy_bonded"` 或下面的 `"rpy_bonded_turn"` 而任务里的 `adhesion_range_m` 缺失或不大于 0 时，`integrate_pretrain` 报 `ValueError`：这时没有泡算粘在一起，算法会悄悄退化成 `"rpy"`。

   粘成的一块的转动（任务里写 `"cluster_drag": "rpy_bonded_turn"`；预训练样本生成器从 2026-12-14 起写着它，和 `"particle_drag": "contact"` 一起）：`"rpy_bonded"` 只把粘成的一块的平移按不变形的一块算，转动仍是各泡各自的速度——在 27 个压实的团里最大的一块（41–170 个粒子）上，绕竖直轴的转动只有按不变形的一块严格算的 0.12–0.32 倍。写 `"rpy_bonded_turn"` 时 `interaction_force` 改三处：（a）带起水流的力——先算各泡“自己的力 ÷ 自己的阻力”的速度，在块内按阻力半径加权拟合成“平移 + 转动”，再乘回各泡的阻力，于是块受的力矩也带起水流（`"rpy_bonded"` 只有合力带起水流）；（b）算出来的速度同样在块内拟合成“平移 + 转动”，不再只取加权平均；（c）靠着壁的块只留绕这面壁法线的转动（会让块往壁里倾的转动不加），指向壁的平移照旧不加。不到 3 个泡的块没有转动这一项，和 `"rpy_bonded"` 一样；不写这个开关值时算出来的轨迹和以前逐位相同。不走时间步的核对：转动 ÷ 严格值 1.16–1.38（中位 1.27；偏快的原因和平移偏快相同，只算了远场），均匀拉力下块的平均速度和 `"rpy_bonded"` 相差不超过 0.2 %，块内成对抵消的力给出的附加力是 0，块上方有通道顶时绕竖直轴的转动不变、让块倾斜的力矩给出的附加力是 0。走时间步的核对（线形声阱先压 10 步，再每 5 步转 22.5°）：`"rpy_bonded"` 下团的长轴落后声阱 10–24°，粒子整体只转了声阱转角的一半左右；`"rpy_bonded_turn"` 下团整体跟着声阱转（见 `new_microbubble_world_model/README.md` 第 35 节）。标签另加 `BONDED_BLOCKS_TURN_AS_RIGID_BODIES`。

   粒子的阻力半径（2026-12-14 起的运行开关 `"particle_drag"`；只对“一个粒子代表一组泡”的运行有意义）：`"members"`（默认，不写也是它）= 组内各泡半径之和，等于假设水能从组内的泡之间自由流过；`"contact"` = 接触半径（体积等于组内各泡体积之和的球）乘 `"particle_drag_factor"`（默认 1，留给以后按实验校正）。挤在一起的一组泡更像一个实心球，用接触半径时每个粒子自己的阻力小到约 1/6（16 个泡一组），块内的相对运动快约 6 倍。代价：分组前后“单个泡在水里走多快”不再一致（分组的粒子比它代表的那些泡各自走时快），带它的运行多一个标签 `PARTICLE_DRAG_CONTACT_RADIUS`。这几个开关的验证测试见 `new_microbubble_world_model/README.md` 的第 34、35 节。

   通道壁的修正（2026-12-14 起的运行开关 `"wall_strength"`；不写或写 0 时算出来的轨迹与以前逐位相同；只能和 `"rpy_bonded"`、`"rpy_bonded_turn"` 一起写，别的开关值下写了它 `integrate_pretrain` 报 `ValueError`；预训练样本生成器从 2026-12-14 起每条运行在 0–1.5 里随机取一个）：粒子间流体相互影响是按没有壁的水算的，竖通道只有 150 µm 高，块越大被上下壁挡得越多、实际走得越慢。写了它时，`interaction_force` 算出粘成的每一块的整体运动（平移；`"rpy_bonded_turn"` 下连同转动）以后，把它除以 1 + wall_strength ×（K − 1），再减去带起水流的力：K = `hydrodynamics.tube_factor`（球在圆管正中的阻力是没有壁时的几倍，Haberman 和 Sayre 1958 的近似式；直径比 = 块的直径 ÷ 通道高度，超过 0.8 按 0.8 算），封顶 10（`TUBE_FACTOR_TOP`）；块的直径用整团阻力的那个算法（`hydrodynamics.block_radii`；单个粒子就是它自己的接触半径）；通道高度取竖通道那一段的 `depth_m`。块内各泡的相对运动不变。强弱 0 = 没有修正，1 = 圆管公式的估计。块的直径 20、40、60、80、100 µm 时 K = 1.38、2.10、3.58、7.06、16.71（最后一个被封顶成 10）。它是粗估：公式对应的是球在圆管正中，这里的块贴着通道顶、通道是扁的矩形；没有粘着邻居的散开的泡各自只按单个粒子的直径修正，一团散开的泡整体被壁挡多少没有算。不走时间步的核对（27 个压实的团里最大的一块，直径 37–67 µm，K = 1.96–4.44）：强弱写 0 和不写逐位相同；均匀拉力下块的平均速度 × 系数 ÷ 原来的 − 1 不超过 1.2 × 10⁻¹⁵（块上方有通道顶时也是）；块内的相对速度变化不超过它本身的 1.1 × 10⁻¹⁴。走时间步的核对（线形声阱放在离团 20、40、80 µm 处，团走完 63 % 用的时间 ÷ 没有修正时的）：中团（最大的一块就是整个团）是系数的 1.01–1.03 倍；大团是 0.74–1.67 倍，团在路上会并成更大的块或分成几块，系数跟着变。标签 `TUBE_WALL_FACTOR_ON_BONDED_BLOCKS`。见 `new_microbubble_world_model/README.md` 第 36 节。

   泡走到有壁那一段的尽头时离场（2026-12-14 起的运行开关 `"open_ends": true`；不写时与以前逐位相同；只在 `"walls": "trunk"` 时可以写）：第 6 条的保护在有泡离壁或端面不到 2R 时把整条运行停下（`PRETRAIN_WALL_GUARD`）。有壁那一段的两头本来是开口（一头是端口，一头通往支路）。开关打开时保护触发后不报错：触发的那个小步不算数（轨迹的最后一个状态是此前最后一个算完的小步），这一次计算正常结束，状态是 `PARTICLES_AT_END`，结果里的 `particles_at_end` 列出离两端不到 2R 的是哪几个泡（`YChannelCavity.walled_end_gaps` 给每个泡到两端的间隙）。仿真器自己不增减泡：调用的一方把这几个泡拿掉，从最后一个状态接着算（预训练样本生成器 `new_microbubble_world_model/worldmodel/datagen/generate.py` 的 `in_parts` 就是这样做的）。标签 `OPEN_ENDS_PARTICLES_LEAVE`。

   第二个音调（2026-12-14 起的运行开关；`integrate_pretrain(..., second_response=)` 交进第二音调下的泡振动、任务里写 `"second_frequency_Hz"` 才开，不交时新加的语句一句都不执行，轨迹与以前逐位相同）：以前一段指令只有一个音调。两个不同音调的声力按时间平均后可以相加（泡的振动是线性时严格成立；外壳非线性时是近似），所以可以让一个音调的声阱把团稳在原地、另一个低音调同时把团弄松。整条运行有一个固定的第二音调；某一段里写了 `"second_amplitude_Pa_equivalent"`、`"second_phase_rad"`（每片一个数）时，这一段的每个小步用第二个 `CPUForces` 对象再算一次声力（主声力 + 泡间声力；它一直停在第二音调上，自己留着声场和零压响应，不用每个小步换音调；粘力、浮力只在第一个对象里算一次），两份相加之后再进整团阻力 / 粒子间流体相互影响和接触步。带这个开关的运行多一个标签 `SECOND_TONE_FORCES_ADDED`。代价和没有做的：这些段里力的计算量约翻倍；两个音调的声压叠在一起以后泡的振动幅度变大带来的非线性没有算（两个音调各查各的振动）；仿真器不检查两个音调合起来的声压峰值，由调用方负责（世界模型工程的 `planner/cycle.py` 把两个音调在竖通道里的最大值之和限制在声压上限以内）；轨迹文件里多两项 `action_second_amplitude_Pa_equivalent`、`action_second_phase_rad`（没有同时出第二个音调的段是 0）和属性 `second_frequency_Hz`，运行摘要里多一项 `second_force_evaluations`（没开这个开关的运行里这一项是 None，轨迹文件不变）。

`trajectory.h5`：`time_s`、`positions_m`、`particle_id`，以及每个保存时刻起生效的控制指令 `action_segment`、`action_amplitude_Pa_equivalent`、`action_phase_rad`、`action_frequency_Hz`（通道顺序 Y−、Y+、X−、X+）。准入和证据见 `evidence/20261102_pretrain_tier/` 及之后各日期的 `evidence/pretrain_*`。

## APECSS 稳定响应（2026-11-03 加入）

单泡驱动：`bubble_response.build_apecss_harmonics`（gcc 把 `native/apecss_harmonics.c` 与 APECSS `src/*.c` 编在一起）→ `bubble_response.apecss_options`（RPAR、IG、Marmottant）→ `bubble_response.apecss_harmonics`（每个工况一个子进程）。它是携带状态响应的参照（`tests/test_apecss_response.py`）。

驱动内部：

1. APECSS 正弦激励 p∞ = p0 − P sin ωt = p0 + Re[P e^{iθ}]，θ = ωt + π/2。
2. 17 个用户附加方程：dV/V0 及 dV/V0·cos nθ、dV/V0·sin nθ（n = 1…8）。它们乘 2^−200 存放，使其误差估计远低于 APECSS 步长控制阈值，时间步仍只由 R、U 决定；每周期末读出、还原并清零。V_n = (2/T)∫dV e^{−inθ}dt，平均值 (1/T)∫dV dt。
3. 每次 `apecss_bubble_solver_run` 推进到下一个周期末。d_k = 各分量相对上一周期的最大变化 / |V_1|；q = 最近两次变化比的较大者，剩余误差估计 d_k·q/(1−q)（q ≥ 0.9 时视为无穷）；变化低于 1e−3·tolerance 时直接取 d_k。至少 `min_cycles` 周期后估计 ≤ `tolerance` 即 `CONVERGED`。
4. 与两周期前一致（≤ tolerance）而与上一周期差 1000 倍以上、连续两周期 → `PERIOD_DOUBLING`；到 `max_cycles` → `NOT_CONVERGED`；R 非正或非有限 → `SOLVER_FAILED`。`-cycles N` 固定算 N 周期（`FIXED_CYCLES`），用于和冻结表的 48 周期比较。
5. 每步后（APECSS progress 钩子）记录本周期 R 的最大/最小值，速度变号的步内用匀加速近似补极值。

### 预训练档的携带状态响应（2026-11-03 加入，2026-11-04 起为默认）

同一个 `native/apecss_harmonics.c` 以 `-DAPECSS_HARMONICS_LIBRARY`（加 `-fPIC -shared -fopenmp`）编成共享库。命令行版也调用同一套推进函数：复数驱动 iP，等于 APECSS 的正弦激励；输出乘 (−i)^n，换回 θ 约定。合并前后逐点一致。

调用链：`workflows.f10ag.run_pretrain` → `carried_apecss_response`
- 用 `cached_apecss_library` 取共享库：同一份驱动源码、APECSS 源码、编译器和编译选项只编译一次，放在 `build/apecss/<键>/`（键为这些内容的 SHA-256；任何一项变了就是新的一份，已有的不覆盖）；
- 泡参数取 `configs/pretrain_policy.json` 的 `apecss_response.bubble`（10 个泡、外壳和液体参数；2026-11-06 起直接写在策略里，取自准入记录 `inputs/response/2400000/PHYSICS_GATE.json` 的 case，运行不再读该文件），ODE 容差 1e−8；
- 生成 `bubble_response.CarriedApecssResponse`，设为 `Context.response`。

之后 `forces.CPUForces` 每步调用 `response.query(P)`：

1. 每个泡（固定顺序）各有一个 `CarriedBubble`。第一次调用从静止开始，至少 4 个周期；之后从上一步的 R、U 继续。
2. 驱动 p∞ = p0 + Re[P e^{iωt}]（每次调用 t 从 0 开始，驱动是周期的）。tally 相对 ωt，所以 W_n = V0(c_n − i s_n) 与原响应表的约定 V_n(|P|) e^{in arg P} 相同。
3. 逐周期推进，用与命令行版相同的变化估计判断停止。衰减比 q 跨调用保留，首次调用需两个比值才使用。每 `q_refresh`（10）次调用至少算 2 个周期，重测 q。换频率（`set_frequency`，native `carried_set_frequency`）后重测 q。
4. 与上次完全相同的 P（被拒步在原位重算）直接返回上次结果，不推进。其他形状和 `chi_zero` 探针（`probe`）用从静止开始的新泡，不碰携带的泡。
5. 泡之间独立，用 OpenMP 并行，结果与线程数无关。默认线程数 `apecss_response.threads`：2026-11-04 起 8，2026-11-07 起 16（用户决定；服务器 7950X 的物理核数，122 泡每次调用 2.24 → 1.40 ms；笔记本上没有可靠的收益，`evidence/20261107_pair_forces_compiled/`）。任何泡未收敛（`NOT_CONVERGED` / `PERIOD_DOUBLING` / `SOLVER_FAILED`）即 `ValueError`，本步按失败处理。
6. 编译记录、选项文本和周期统计（含换频次数）写入 `EXECUTION.json` 的 `identity.apecss_response`。`native/*.c` 计入 `source_sha256`。

证据：`evidence/20261103_apecss_carried/`、`evidence/20261104_pretrain_apecss_response/`。

### 振动查表（`"response": "apecss_table"`，2026-12-06 加入，用户决定；策略默认仍是携带状态的现算）

预训练数据的运行采用“分组 + 组里每个泡的振动都查表”（用户决定，2026-12-07）：起始状态带 `groups`，运行配置写 `"response": "apecss_table"`，`group_response` 用默认的 `"members"`。策略的默认值不变，所以不写开关的运行（以前的运行、逐泡的对照运行、测试）和原来逐位相同。

目的是省掉每一步的 APECSS 计算。`run_pretrain` 照常用 `carried_apecss_response` 建好每个泡的 APECSS 泡，再套上 `bubble_response.TabulatedApecssResponse`，设为 `Context.response`；起始状态带 `groups` 时，`GroupedResponse` 套在它外面。`forces.CPUForces` 的用法不变（`query`、`probe`、`set_frequency`）。

1. 建表：每个泡在声压 0、s、2s、…（s = 策略 `apecss_response.table.pressure_step_Pa`，500 Pa）上各算一次“从静止开始、算到稳定”的振动（`CarriedApecssResponse.probe`：同一个 APECSS 模型、同一份泡参数和收敛设置）。表里存每 Pa 的体积振动 H_n(a)/a（档数 × 泡数 × 8 次谐波）；a = 0 那一档，基频取 1 Pa 下的响应（与 `CPUForces` 的 χ₀ 是同一个数），2–8 次谐波取 0。
2. 查表（`query(P)`）：声压幅值落在第 j 档和第 j+1 档之间时，取第 j−1、j、j+1、j+2 四档，用过这四点的三次多项式；j = 0 时的第 −1 档由对称性 H_n(−a) = (−1)^n H_n(a) 得到。n 次谐波再乘 e^{in arg P}。
3. 表按需加长：某一步的声压超出已有的档时补算缺的档，所以表没有上限；插值只用相邻四档，同一个泡、同一个频率、同一个声压查到的值与表何时加长无关。
4. 每个频率一张表：换频率（`set_frequency`）时换表，换回用过的频率时沿用已有的表。χ₀（`probe`）仍由 APECSS 现算。
5. 那批携带状态的泡在查表运行里不往前算（统计里 `calls` 为 0）；表的档距、每个频率的表顶、查表次数、建表和查表的耗时写入 `EXECUTION.json` 的 `identity.apecss_response.stats.table`。

与现算的差别有两处：现算的泡带着上一步的状态接着算，表里的泡每次都从静止算起；另有插值的误差。它不读 `inputs/response/` 的冻结响应表。

实测（256 个泡，30 kPa，100 kHz–2.75 MHz，在现算的运行里每一步同时查表；`evidence/20261206_vibration_table/`）：500 Pa 一档时声力与现算的差，一条运行里的中位数不超过 0.54 %、最大 1.2 %，500 kHz 及以下不到 0.02 %；250 Pa 一档结果相同（剩下的差来自“从静止算起”，不是插值），1 kPa 一档最大到 2.6 %，2 kPa 到 11 %。笔记本上查一次表 0.16–0.19 ms（现算 6.5–139 ms），运行开头填表 2.6–13 s。30 kPa 以上没有核对。

### 泡间耦合的传播延迟（`propagation_delay`，2026-11-03 加入，预训练档默认开启）

`integrate_pretrain` 在 `task["propagation_delay"]` 为真时，把波数 k = c.discs.k 传给 `CPUForces`。k 与声场用的是同一水模型（1500 m/s）。

- `collective_fundamental`：K_ij = ρω² e^(−ik d_ij)/(4π d_ij)。
- `pair_forces`：k > 0 时走 `_pair_forces_delayed`。
  - 第 n 次谐波的乘积 Re[V_i V_j*] 换成 Re[V_i V_j* e^(i k_n d)(1 − i k_n d)]，k_n = n k；作用在 j 上的力用镜像乘积。两者不再大小相等、方向相反，因为辐射带走动量。
  - 两泡反馈的耦合同样乘 e^(−ikd)。
  - 软核 1/d³ 不变。
- k = 0 时仍走原来的代码，结果逐位不变；`pair_reference` 不变。

检验：
- `tests/test_pretrain.py`：
  - k → 0 时两条路径一致；
  - 力等于带延迟声场数值梯度给出的力；
  - N = 2 时全体耦合等于带延迟的两泡闭式解。
- 与 APECSS 自带的多泡相互作用对比：`evidence/20261103_collective_flip/`。

仍然存在的局限：泡几乎相切时，点源单极模型本身比较粗糙。

### 耦合方程的“旧分解 + 迭代修正”（`coupling_reuse`，2026-12-13 加入的运行开关）

`collective_fundamental` 每个小步要解一次 (I + χK) u = χp，未知数的个数 N = 泡数（按组算时 = 组数）。默认每个小步都重新做一次 LU 分解，再查一次最小奇异值（科研 Gate）；这两件事的用时随 N³ 涨，N 上千以后是力评估里最大的一块。

任务里写 `"coupling_reuse": {"tolerance": …, "max_iterations": …, "factorisation_cost": …}` 才开（世界模型工程的 `configs/size_cycle.json` 写着它；预训练样本生成器 `configs/generator.json` 从 2026-12-15 起也写着它：`tolerance` 1e-10、`max_iterations` 30、`factorisation_cost` [17, 0.0185]）；不写时新加的语句一句都不执行（全在 `if reuse is not None` 里面），算的还是原来那段代码。开了以后（`forces.KeptFactorisation`）：

- 留着早先某一步的 LU 分解，这一步的方程用它当预条件子、以左预条件 GMRES 迭代求解；初值由前两步的解外推（2u₁ − u₂，残差不比 u₁ 小就用 u₁）。相邻小步之间泡只挪一点，矩阵变化很小，所以几次迭代就够。
- 每次都拿这一步现算的矩阵核对真残差：‖χp − Mu‖ ≤ `tolerance`·‖χp‖ 才收下。`max_iterations` 次之内没收敛，这一步就退回默认的做法（重新分解、查最小奇异值），并把新分解留下。所以解的精度由 `tolerance` 定，和旧分解有多旧无关。
- 什么时候主动换新分解：这一步的迭代次数 × 这份分解已经用了几步 ≥ `factorisation_cost` + 这份分解至今花掉的迭代次数。`factorisation_cost` = 重新分解一次（连同检查）抵得上迭代几次，可写一个数，也可写成 [a, b] = a + b·N。这条规则只看计数，不看时钟，同样的输入每次走的路一样。
- 最小奇异值的 Gate 只在重新分解的那些步检查（阈值不变）；换频率时旧分解作废。
- 运行摘要的 `coupling_reuse` 记着解了几次、一共迭代几次、分解几次（没开时是 null）。

实测（世界模型工程 `planner/size.py timing`，笔记本：单独一个泡泡团、按 16 个泡一组、2.75 MHz 线形声阱下 200 个小步、单线程、`tolerance` 1e-10、`max_iterations` 30、`factorisation_cost` 22；同一起点先后用两种做法各算一遍。服务器上没有量）：

| 粒子数 N（泡数） | 125（2000） | 250（4000） | 438（7000） | 625（10000） |
|---|---|---|---|---|
| 整个小步，默认做法（ms） | 12.8 | 37.2 | 102.0 | 179.8 |
| 整个小步，开了以后（ms） | 11.8 | 31.0 | 80.7 | 136.6 |
| 整个小步快了几倍 | 1.08 | 1.20 | 1.26 | 1.32 |
| 解耦合方程这一块（ms） | 2.3 → 1.3 | 9.8 → 3.5 | 27.7 → 8.8 | 65.1 → 20.6 |
| 这一块快了几倍 | 1.8 | 2.8 | 3.2 | 3.2 |
| 每次求解迭代几次；200 步里重新分解几次 | 5.0；10 | 5.5；13 | 6.0；14 | 5.9；13 |

不开和开了，200 个小步以后全部粒子的位置最多差 1.4 × 10⁻⁶ nm（四个起点里最大的；其余 5 × 10⁻⁸–1.2 × 10⁻⁷ nm）。

局限：它只省解方程这一块。同一个小步里泡间力（N²）、接触步和响应不受影响，N = 625 时开了以后接触步成了最大的一块（一个小步 136.6 ms 里：接触步 59.6，响应 22.3，泡间力 20.1，解方程 20.6），所以整个小步的加速比解方程这一块的加速小得多。

### 组内联立放到显卡上算（`GroupedResponse(..., device=)`，2026-12-24 加入，默认不用）

“分组”的运行里，每个小步 `GroupedResponse.query` 先给每个泡查一次振动表，再让每一组解自己的 (I + χK) u = χp（组员数 × 组员数的复数方程，`_per_group`），基频取 u 之和，2–8 次谐波把组员的直接相加。处理器上的写法把所有组补成最大那一组的大小，一起交给 `np.linalg.solve`。一组放 64 个泡（289 组、18,500 个泡，最大的组 100 个泡）时，这一块是一个小步里最大的一块：租的机器上一个小步 75.5 ms，其中它 43.4 ms、接触步 16.8 ms、查振动表 7.5 ms。

构造 `GroupedResponse` 时给 `device`（如 `"cuda:0"`）才用显卡。不给时新加的语句只剩 `if self.on_gpu is not None` 的判断，算的还是原来那段代码，结果逐位相同（四个例子比过）。仿真器自己的 `workflows` 不给 `device`；世界模型工程在运行的 `simulation` 里或者站点设置里写 `"group_solve": "gpu"` 时给。

给了以后（`gpu.GPUGroupSolve`，核在 `_warp_groups.py`）：

- 方程和解法不变（列主元消元），各组按自己的组员数算，不补齐。
- 消元的每一步启动两个核：`pick` 每组一个线程挑主元（不换行，只记下哪一行当过主元），`eliminate` 每组每行一个线程做消去。之后 `back_substitute` 每组一个线程回代并求和，`add_harmonics` 加 2–8 次谐波。一遍一共 2 × 最大组员数 + 3 次启动，事先录成一张图（`wp.ScopedCapture`），每次调用重放（`wp.capture_launch`）；图里用到的数组由对象留着（`held`），不然会被回收。
- 每次调用把每个泡的谐波和每组的声压传上去、把每组的结果传回来；耦合核 K、组员表、工作区留在显卡上，换频率（`set_frequency`）时 K 重传一次。
- 复数用两个双精度数（`wp.vec2d`）。

实测（世界模型工程 README 第 61 节；租的机器，RTX 4090，每个进程一个线程；计时含来回传数据）：

| 泡数（组数） | 4,043（64） | 10,014（157） | 18,500（289） | 40,025（626） |
|---|---|---|---|---|
| 处理器版，一遍（ms） | 5.12 | 14.46 | 41.93 | 92.63 |
| 显卡版，一遍（ms） | 3.22 | 3.77 | 5.39 | 7.90 |
| 快了几倍 | 1.6 | 3.8 | 7.8 | 11.7 |

显卡版和处理器版的结果相对差最大 9.5 × 10⁻¹⁶。18,500 个泡的团上打开以后，整个小步 75.5 → 37.7 ms（2.00 倍）。“一组一个线程、整个消元在这一个线程里顺着做”的写法在 18,500 个泡上要 86 ms，比处理器还慢，没有采用。

局限：

- 多个进程共用一块显卡时要排队。12 个进程一刻不停地只调这一块，每遍 65.4 ms，和处理器版（66.8 ms）一样；放在完整的小步里（别的部分在处理器上）12 份同时的小步是 117.9 → 69.2 ms（1.71 倍）。
- 它和处理器版只差在舍入的量级。团被声阱稳住的一步，200 个小步以后粒子位置差不到 10⁻⁶ nm；团被搬着走 66–72 µm 的一步会把这点差放大（两个例子里 358 nm 和 3.3 nm；同样两个例子里开不开 `coupling_reuse` 差 3,110 nm 和 4.0 nm）。所以带搬运的运行打开和不打开不会逐步相同：世界模型工程把 36 条闭环任务打开它重跑了一遍，做完三个搬运动作团心已经差到十几微米，26 条任务后面挑的动作和原来不同；成绩是模型 17 条到位不变、没有出事，手工规则 18 → 17 条，36 条任务总用时 30 分 4 秒 → 17 分 52 秒（世界模型工程 README 第 61 节）。
- 泡数少时省得少（4,000 个泡 1.6 倍）。它打开以后接触步成了一个小步里最大的一块（44 %）。
- 没有成为默认：`configs/generator.json` 没有写这个开关。

### 泡的大小分布（2026-11-07 加入，用户决定）

- 初态：`initial_conditions.random_start` 从自己的随机数流（种子 `[state_seed, 1]`）先抽几何标准差 σ_g（`random_state.radius.sigma_g_range` 内均匀；配置 `radius_sigma_g` 可固定），再按对数正态（中位 `median_m`，截断在 `range_m`）抽出长团时 2n + 4 个泡的半径（`cluster_radii`）；`irregular_cluster_3d` 按到达顺序给泡用这些半径，接触距离为两泡半径之和加 10 nm。“哪个泡碰着哪些泡”用到哪个泡才算它那一行（2026-12-13 起；以前先建整张 (2n + 4)² 的表，n 上万时内存放不下），选出来的泡与以前逐位相同。泡数、长宽比、朝向和位置的抽取不变，所以 σ_g = 1 时同一种子的初态与以前逐位相同。
- 响应：`carried_apecss_response` 为每个泡写一份 APECSS 输入（`bubble_response.shell_parameters`：半径为 R 的泡，包膜弹性和粘性按 `apecss_response.shell_vs_radius` 随 R 变，R = 1.78 µm 时就是原来的参数）；`CarriedApecssResponse` 每个泡用自己的输入和静止体积（振动查表时，每个泡的表也由它自己的输入算出）；`CPUForces` 每个泡一个 χ₀。
- 力：F2 的近场软核和成对模式的双泡反馈以两泡半径之和 R_i + R_j 为尺度（参数名里的 `over_sum` 本来就是“除以半径和”）；粘附的间隙为 d − R_i − R_j。
- 接触：位移和阻力仍以参考半径 R（1.78 µm）为单位；阻力矩阵对角是每个泡的 Stokes 阻力 R_i / R，近距离润滑用两个不等大球沿连心线的挤压阻力（Jeffrey & Onishi 1984 的奇异项，`hydrodynamics.lubrication_terms`，ξ = 2h/(R_i + R_j)，等大时与原公式逐位相同）；约束间隙为 d − R_i − R_j，候选泡对按每对的 R_i + R_j + 2 × 最大自由位移 + 0.5R。离墙保护仍是表面离壁 2R（R 为参考半径）。
- 所有泡半径相同时，整条运行与以前逐位相同（服务器重跑两条驻波运行，1501 帧位置相同）。

### 唯象粘附（2026-11-04 加入；预训练档默认开启）

`workflows.f10ag.contact_terms` 从 `configs/pretrain_policy.json` 的 `adhesion` 取本次运行的值，结果记入 task。2026-11-07 起（用户决定）粘附力与声场无关，运行配置可用 `adhesion_force_N` 覆盖；2026-11-08 起（用户决定）所有运行统一，配置没写时按 `state_seed` 的独立随机流 `default_rng([state_seed, 2])` 在 `force_range_N`（1e-14–1e-12 N）内对数均匀取一个，2026-11-07 的定值 5.04e-10 N 改名为 `calibrated_force_N` 只留作参考（这个范围在 6–10 MHz 下验证过；2–3.3 MHz 下泡团爆裂、1 ms 步长不够，未通过验证，见 `evidence/20261108_pretrain_ranges/`）；此前是系数 × A_ref²（系数 1.4e-17 N/(Pa-eq)²，A_ref 取各段最大的单路幅值），现在的定值就是它在声源上限 6000 Pa-eq 时的值。2026-11-04 起粘附默认开启，作用距离 0.2 µm。`integrate_pretrain` 把力和作用距离传给 `CPUForces`；力大于 0 时调用 `forces.adhesion_forces`：
- 两泡表面间隙 h = d − R_i − R_j 小于 δ 时，沿连心线互相吸引，F = F_adh (1 − h/δ)²；h ≤ 0 时取 F_adh，到 h = δ 平滑降为 0。
- 两泡受力大小相等、方向相反。
- 该力进入 `total_force_N`，并单独返回为 `adhesion_force_N`。

力为 0 时不计算这一项，结果与没有它时逐位相同。打开后，SUMMARY 与轨迹属性带 `PHENOMENOLOGICAL_ADHESION` 标签，并记录这两个参数。

这不是测得的物理定律：SonoVue 泡与泡之间粘附强度的已发表测量没有找到，所以用 A/B 的“团太软”指标来定。注意：除粘附外，所有声学力都与声源强度的平方成正比，所以真正能定出的是“粘附力 ÷ 声源强度²”这个比值。2026-11-07 起把粘附当作包膜本身的性质，不随声源强度变（用户决定）：当时的强度取标定比值在声源上限下的值（5.04e-10 N），所以声源越弱，粘附相对声学力越强。2026-11-08 起默认不再用这个标定值，而是上面所说的弱粘附范围：用户决定粘附不应挡住形状演变的研究，标定值会把泡团锁死（`evidence/20261108_sculpt_4pzt/`、`evidence/20261108_morph_sheet/` 第 2 部分）。整条运行所有通道都关着时粘附仍在（以前为 0）；一条运行里各段的粘附也不再取决于别的段（以前取全程最大的单路幅值，后面的强段会抬高前面各段的粘附）。
