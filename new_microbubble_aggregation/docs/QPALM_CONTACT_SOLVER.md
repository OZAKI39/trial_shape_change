# QPALM 接触求解器（2026-11-14 起，第三阶段）

接触步里"泡不重叠、不穿壁"的二次规划，现在可以交给 QPALM 1.3.0 求解。这是 `docs/STAGE3 - GLOBAL.md` 方案的实现。测试结果见 `evidence/20261114_qpalm_contact/README.md`。

## 一句话

2026-11-15 起 QPALM 是默认求解器（用户批准），运行配置不写求解器就用它，只要设好 `QPALM_DIR`。

- **700 泡扁团：** 接触步比 OSQP 快 1/3 到 2/3；OSQP 迭代满 10,000 次仍解不出的那种压实状态，QPALM 每步几十次迭代就能解出。
- **小泡团：** 也比默认的 DAQP 快。

DAQP、OSQP 仍可在配置里写明使用，见"默认值"。

## 解的是什么问题

和 DAQP、OSQP 是同一个问题（s 是本步各泡的位移，以参考半径 R 为单位）：

    min ½ sᵀ A s − bᵀ s     约束  B s + offset ≥ 0

- **A：** 阻力矩阵。对角线上是各泡的 Stokes 阻力，贴近的泡对和泡–壁之间加润滑阻力块。
- **b = dt F / (ζR)：** 受力想让泡走的位移。
- **B：** 每个候选泡对（或泡–壁）一行。在泡 i 的三个坐标上为 −n，在泡 j 上为 +n；壁行只有泡 i。
- **offset：** 当前间隙 / R。

交给 QPALM 时：

| QPALM | 接触问题 |
|---|---|
| Q | A 的上三角（QPALM 只保留上三角） |
| q | −b |
| 约束矩阵 | B |
| bmin / bmax | −offset / 1e20（QPALM 表示"没有上界"的记号） |
| 接触乘子 | λ = −y（QPALM 的 y 在下界起作用时 ≤ 0，与 OSQP 相同） |

模型、候选泡对、各道检查、停止规则都和用别的求解器时一样，只换了求解器。

## 为什么它能解 OSQP 解不出的问题

- 压实的扁团里，受力的接触数几乎等于自由度数（700 泡、2100 个自由度，2081–2096 个接触在受力）。这时接触力的分配不唯一。
- OSQP 是一阶迭代法，在这些"怎么分都行"的方向上误差几乎不下降。
- QPALM 外层是近端增广拉格朗日法，内层用半光滑牛顿法：
  - 每轮沿完整的二阶方向走一步；
  - 近端项把不唯一的方向稳定住；
  - 有效约束变化时，只对已有的稀疏 LDLᵀ 分解做低秩修正（LADEL 库），不重新分解。
- 所以每轮虽然比 OSQP 贵，但轮数少两个数量级。

## 每条运行怎么管理求解器

`CompiledContactStep(..., "qpalm")` 每条运行建一个 QPALM 求解器（`native/qpalm_contact_solver.cpp`）：

- **候选泡对和 Q 的稀疏结构都和上次相同：** 用 `update_Q_A`、`update_q`、`update_bounds` 原地更新数值，保留符号分解。
- **否则：** 重新建立求解器。
- **两种情况都热启动：** 用上一步的位移和仍在候选里的泡对的乘子（按泡编号对应，新泡对为 0）。QPALM 不给初值就从零开始，所以每次都显式传入。

设置在 `configs/pretrain_policy.json` 的 `"qpalm"`：

- `eps_abs` = `eps_rel` = 1e-6、`max_iter` = 10000，与 OSQP 相同；
- 其余用 QPALM 默认值：缩放 10 轮、开近端项、分解方式自动选择。

## 记录

| 字段 | 含义 |
|---|---|
| `solver_status` | `qpalm_solved`，或 `qpalm_not_solved`（整条运行停止，与 OSQP 解不出时相同） |
| `osqp_status` | 这一栏记 QPALM 的 `status_val`（1 解出，−2 达到迭代上限） |
| `solver_iterations` | QPALM 的迭代数 |
| `qp_rebuilt` | 1 重建，0 原地更新 |
| `qp_build_s`、`qp_setup_s`、`qp_update_s`、`qp_solve_s` | 构造矩阵、建立、更新、求解（含热启动）的时间 |
| `contact_s` | 整个接触步的时间 |

## 安装

QPALM 用 CMake 编译成静态库（服务器上已装在 `/workspace/third_party/qpalm-install`）：

```bash
git clone --recursive --branch 1.3.0 https://github.com/kul-optec/QPALM.git
cmake -B build -S QPALM/QPALM -D CMAKE_BUILD_TYPE=Release -D QPALM_WITH_CXX=On \
      -D CMAKE_POSITION_INDEPENDENT_CODE=On -D BUILD_SHARED_LIBS=Off
cmake --build build -j16
cmake --install build --prefix "$PWD/qpalm-install"
cmake --install build/LADEL --prefix "$PWD/qpalm-install"
export QPALM_DIR=$PWD/qpalm-install
```

- **编译接触库：** 由 `microbubble.contact.cached_contact_library(..., qpalm_dir=...)` 自动完成，按源码和库只编译一次，缓存在 `build/contact/`。
- **编译宏：** `QPALM_DEFINES` 写死了 QPALM 和 LADEL 按默认选项编译时导出的宏（64 位下标、计时、打印等）。它们决定 QPALM 结构体的布局，换了编译选项要一起改。
- **许可证：** QPALM 是 LGPL-3.0，这里静态链接进接触库。只在本项目内部使用时没有问题；若要对外分发这个库，需要按 LGPL 提供可重新链接的方式。
- **Python 包：** `qpalm==1.3.0`（`pyproject.toml` 的 `test` 组）只用于测试 `test_exported_qp_is_the_step_qp` 和原型脚本，运行本身不需要。

## 在运行外检查某一步：`export_qp`

`CompiledContactStep.export_qp(x, force, radius, radii_m, zeta, dt)`：

- 返回这一步第一次线性化时的 A、b、B、候选行（泡对，壁为 j = −1 − w）、法向和 offset，不求解。
- 用于把运行里出问题的那一步原样交给别的求解器。
- 第三阶段的原型就是这样做的：`evidence/20261114_qpalm_contact/CAPTURE_RUNS.py.txt` 记下每步接触步的输入，`QP_PROTOTYPE.py.txt` 导出并求解。

所有版本的接触库都有这个函数（C 函数 `contact_qp_export`）。

## 默认值

2026-11-15 起（用户批准，方案第六步）策略的 `contact_qp_solver` 是 `"qpalm"`，之前是 `"daqp"`。这带来几件事：

1. 没写求解器的运行和测试都要有 QPALM 安装、设 `QPALM_DIR`。本机装在 `/home/lzy/third_party/qpalm-install`，服务器装在 `/workspace/third_party/qpalm-install`。
2. Python 版接触步（`"contact": "python"`）只支持 DAQP，要写明 `"contact_qp_solver": "daqp"`。不写的话，运行开始前报错，错误信息里写着这个办法。
3. 测试里，用默认求解器跑整条运行的测试标了 `needs_qpalm`，没有 `QPALM_DIR` 时跳过；C++ 版与 Python 版接触步逐位一致的测试两边都写明 DAQP。
4. 以前用默认值跑的结果，要复现就在配置里写 `"daqp"`。
5. `CompiledContactStep` 这个类本身的默认仍是 DAQP，因为每个接触库都带 DAQP。运行用哪个求解器由策略和运行配置决定。

验证：示例配置 `configs/pretrain_collective_example.json`（不写求解器，227 泡，0.3 s）现在用 QPALM 跑通，接触步平均 5.8 ms；写明 DAQP 时 10.2 ms。两次结果的位置最多差 0.36 nm（`evidence/20261114_qpalm_contact/fig_default_qpalm.png`）。

## 已知局限

- **测试范围：** 只在 700 泡扁团的一段困难过程（WAVYROT_N700 3.40–4.00 s）、一段普通压实（RAFT25_N700 0.50–0.60 s）和三个默认小泡团上测过。1500、3000 和 7000 泡没有测。
- **精度：** QPALM 的解与 DAQP 精确解差几十 pm（OSQP 有最后一步精修，差 0–11 pm）。都远小于判重叠的 1 nm 门槛，各道检查与用 OSQP 时相同。
- **轨迹分叉：** 泡团重排时，两种求解器的轨迹会慢慢分开。700 泡扁团 0.19 s 后最大差约 30 nm；一个 227 泡的小泡团 0.5 s 时最大差 1 µm。这是重排对微小差别敏感的表现（推测，没有单独验证），不是哪一边算错了。
