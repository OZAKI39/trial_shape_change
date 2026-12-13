> From: https://chatgpt.com/c/6af5e6db-beb4-83eb-9bec-53daf23024b9

# chatgpt response

【满足约束，已减少防御性内容】

# QPALM 统一稀疏接触求解器：具体开发方案

**建议采用“QPALM 1.3.0 + Eigen + LADEL”的技术组合，先用 Python 接口验证现有的极端接触问题，再将 QPALM 的 C++ 接口集成进 `native/contact_step.cpp`，最终尝试用一个求解器取代 OSQP 的日常求解和 DAQP 的困难状态求解。**

已经核实：QPALM 1.3.0 于 2026 年 8 月发布，提供 Python、C 和 C++ 接口，支持稀疏二次规划、热启动、矩阵更新，以及近端增广拉格朗日与半光滑牛顿求解。官方也提供了完整的 C++ 示例。 [PyPI](https://pypi.org/project/qpalm/?utm_source=chatgpt.com) [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/examples_2cxx_2qpalm_demo_8cpp-example.html?utm_source=chatgpt.com) [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/qpalm_8hpp_source.html?utm_source=chatgpt.com)

## 一、开发目标

针对目前 700 个微泡的计算结果：

| 指标 | 当前 OSQP | QPALM 开发目标 |
|--------|--------|--------|
| 普通时间步接触总耗时 | 约 38 ms | ≤ 38 ms |
| 接触求解内部迭代 | 约 28 ms | 尽可能降低总求解耗时 |
| 普通状态迭代次数 | 中位数约 175 | 不以迭代次数作为单独指标 |
| 极端接触数 | 2089～2095 | 能稳定处理 |
| 3.5247 s 困难步 | 10,000 次不收敛 | 满足原有求解精度 |
| 接触模型 | 稀疏凸 QP | 完全保持 |
| 真实重叠检查 | 原有标准 | 完全保持 |

最重要的两个目标是：

**目标 A：正常状态下，QPALM 的完整接触求解成本不能明显高于 OSQP。**

**目标 B：在高度压实、接触网络接近退化的状态下，QPALM 能解决 OSQP 无法收敛的问题。**

如果两个目标都实现，就可以把 QPALM 作为统一接触求解器，而不必长期维持 OSQP 与 DAQP 的自动切换。

---

## 二、需要拉取的工具包

| 工具包 | 具体用途 | 建议 |
|--------|--------|--------|
| **[QPALM](https://github.com/kul-optec/QPALM) 1.3.0** | 核心稀疏 QP 求解器 | 新增，核心依赖 |
| **[LADEL](https://github.com/Benny44/LADEL)** | QPALM 使用的稀疏矩阵分解及更新 | 通过 QPALM 子模块自动拉取 |
| **[Eigen](https://eigen.tuxfamily.org/)** | QPALM C++ 稀疏矩阵与向量接口 | 复用现有 |
| **[CMake](https://cmake.org/)** | 编译 QPALM 并接入现有项目 | 复用现有 |
| **[NumPy](https://numpy.org/) \+ [SciPy](https://scipy.org/)** | Python 原型、读取稀疏接触矩阵 | 复用现有 |

QPALM 官方仓库已将 LADEL 作为子模块，正常递归克隆即可，不需要独立开发矩阵分解器。QPALM 使用 LGPL-3.0-or-later 许可证。 [GitHub](https://github.com/kul-optec/QPALM?utm_source=chatgpt.com) [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/installation-md.html?utm_source=chatgpt.com)

### 1. 先安装 Python 版本

在服务器现有 Python 环境中：

```bash
python -m pip install qpalm==1.3.0
```

检查版本与接口：

```bash
python -c "import qpalm; print(qpalm.Solver, qpalm.Settings)"
```

### 2. 拉取 C++ 源码

建议将第三方代码放到独立目录：

```bash
mkdir -p third_party
cd third_party

git clone --recursive \
  --branch v1.3.0 \
  https://github.com/kul-optec/QPALM.git
```

如果使用 Git 标签时前缀不同，可按官方 Releases 中的 `1.3.0` 标签检出。

官方提供源码编译、预编译 C/C++ 库和安装指南。 [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/installation-md.html?utm_source=chatgpt.com)

### 3. 编译 QPALM C++ 接口

进入 QPALM 仓库根目录：

```bash
cmake -B build -S QPALM \
  -D CMAKE_BUILD_TYPE=Release \
  -D QPALM_WITH_CXX=On \
  -D CMAKE_POSITION_INDEPENDENT_CODE=On

cmake --build build --config Release -j8
```

安装时建议使用项目专用前缀，并按官方安装流程同时安装 QPALM 和 LADEL：

```bash
cmake --install build --prefix "$PWD/install"
cmake --install build/LADEL --prefix "$PWD/install"
```

这样可以把求解器依赖保持在项目目录内，避免修改服务器全局环境。

官方 C++ 接口使用：

```cpp
#include <qpalm.hpp>
```

主要提供 `qpalm::Data`、`qpalm::Settings`、`qpalm::Solver` 三个对象。 [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/qpalm_8hpp_source.html?utm_source=chatgpt.com)

安装命令更正：官方 GitHub 发布标签实际为 `1.3.0`，而不是 `v1.3.0`。克隆命令应使用 `--branch 1.3.0`。该版本还改进了缩放和热启动，适合本次尝试。 [GitHub](https://github.com/kul-optec/QPALM/releases/tag/1.3.0?utm_source=chatgpt.com)

---

## 三、第一项开发：用 Python 快速验证 QPALM

**先确认 QPALM 能否解决那个使 OSQP 停止的困难接触问题。通过后再做 C++ 集成，可以明显减少无效开发。**

### 1. 从现有代码导出 QP 数据

在 `native/contact_step.cpp` 中增加可选的数据导出功能。

只导出三个有代表性的时间步：

| 时间步 | 用途 |
|--------|--------|
| 正常接触求解，约 150～175 次迭代 | 衡量普通状态的速度 |
| 3.46～3.47 s 附近，OSQP 需要 5700～8600 次迭代 | 衡量困难状态求解能力 |
| 3.5247 s，OSQP 达到 10000 次上限 | 验证能否解决真正导致中断的问题 |

每份数据包含：

```text
A           阻力矩阵，稀疏
B           接触矩阵，稀疏
b           目标函数线性项
gap         接触间隙

previous_s  上一步微泡位移
previous_y  上一步求解器对偶变量
contact_ids 接触泡对稳定编号
```

其中 `previous_y` 应保存统一符号的对偶变量，并按当前候选约束顺序重新映射。

建议保存成 `.npz` 文件，使用 SciPy 的稀疏矩阵格式，供 Python 原型直接读取。

### 2. QPALM 的数学输入

当前微泡接触问题：

$$
\min_s\frac12s^TAs-b^Ts
$$

约束：

$$
Bs+gap\ge0
$$

QPALM 接收：

$$
\min_x\frac12x^TQx+q^Tx
$$

约束：

$$
b_{\min}\le Cx\le b_{\max}
$$

因此直接映射：

$$
\boxed{
Q=A,\quad q=-b,\quad C=B,\quad
b_{\min}=-gap,\quad b_{\max}=+\infty
}
$$

这与现有 OSQP 求解的是同一个数学问题。

### 3. Python 原型代码

以下是可以直接作为原型起点的核心代码：

```python

import numpy as np
import scipy.sparse as sp
import qpalm

def solve_contact_qpalm(A, B, b, gap,
                        previous_s=None,
                        previous_y=None):

    n = A.shape[0]
    m = B.shape[0]

    data = qpalm.Data(n, m)

    # QPALM 使用目标矩阵的上三角部分
    data.Q = sp.triu(A, format="csc")
    data.q = -np.asarray(b, dtype=np.float64)

    data.A = sp.csc_matrix(B)
    data.bmin = -np.asarray(gap, dtype=np.float64)

    # QPALM 的单边约束无穷上界标记
    data.bmax = np.full(m, 1e20)

    settings = qpalm.Settings()
    settings.verbose = 0
    settings.eps_abs = 1e-6
    settings.eps_rel = 1e-6
    settings.max_iter = 10000

    solver = qpalm.Solver(data, settings)

    if previous_s is not None:
        solver.warm_start(previous_s, previous_y)

    solver.solve()

    if solver.info.status_val != qpalm.Info.SOLVED:
        raise RuntimeError(
            f"QPALM: {solver.info.status}"
        )

    s = np.asarray(solver.solution.x).copy()
    y = np.asarray(solver.solution.y).copy()

    return s, y, solver.info.iter
```

这些核心接口均来自 QPALM 官方 Python 示例；其中 `1e20` 是 QPALM 定义的单边约束无穷界标记。 [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/examples_2python_2qpalm_python_demo_8py-example.html?utm_source=chatgpt.com) [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/constants_8h.html?utm_source=chatgpt.com)

第一版使用当前 `1e-6` 的求解容差作为起点，最终仍通过现有接触精度要求接受结果。

原型只需要回答两个关键问题：

**QPALM 能否处理 3.5247 s 的困难接触问题？正常状态下的完整求解耗时能否接近 OSQP？**

这两个问题决定是否继续进入 C++ 集成。

---

## 四、第二项开发：正式集成 QPALM C++ 接触求解器

通过原型后，再修改正式模拟代码。

### 1. 新增的文件

建议目录为：

```text
native/
├── contact_step.cpp
│
├── osqp_contact_solver.h
├── osqp_contact_solver.cpp
│
├── qpalm_contact_solver.h       # 新增
├── qpalm_contact_solver.cpp     # 新增
│
└── contact_problem.h            # 共用输入结构
```

原有 `osqp_contact_solver.cpp` 不删除。它仍可用于现有运行和对照。

### 2. 统一求解器接口

```cpp
struct ContactResult {
    Vector displacement;
    Vector dual;

    bool success;
    int iterations;
    double elapsed_ms;
};

class QPALMContactSolver {
public:
    ContactResult solve(
        const ContactProblem& problem
    );
};
```

输入直接复用当前的稀疏 $A$、$B$、$b$、`gap`。

### 3. 核心 C++ 调用

QPALM C++ 接口允许直接传入 Eigen 稀疏矩阵。

下面是按照官方接口组织的求解骨架：

```cpp
#include <qpalm.hpp>
#include <qpalm/constants.h>

qpalm::Data data(n, m);

// 输入稀疏二次规划
data.set_Q(Q_upper);
data.set_A(B_sparse);

data.q = -b;
data.bmin = -gap;
data.bmax = qpalm::vec_t::Constant(
    m, QPALM_INFTY
);

// 参数
qpalm::Settings settings;
settings.verbose = 0;
settings.eps_abs = 1e-6;
settings.eps_rel = 1e-6;
settings.max_iter = 10000;

// 初始化
qpalm::Solver solver(data, settings);

// 传入已按当前约束映射的热启动变量
solver.warm_start(previous_s, previous_y);

// 求解
solver.solve();

const auto& info = solver.get_info();

if (info.status_val != QPALM_SOLVED) {
    // 将求解失败状态返回上层
}

// 提取结果，复制以独立于 solver 生命周期
auto solution = solver.get_solution();
auto s = solution.x.eval();
auto y = solution.y.eval();
```

其中 `Q_upper` 是从现有阻力矩阵提取的上三角稀疏矩阵，`B_sparse` 是接触矩阵。代码中的输入变量需要接入你的现有 `ContactProblem` 类型。

官方 C++ API 明确提供这些构造、求解、更新和热启动接口。 [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/examples_2cxx_2qpalm_demo_8cpp-example.html?utm_source=chatgpt.com) [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/qpalm_8hpp_source.html?utm_source=chatgpt.com)

对于 $Bs\ge-gap$ 的下界约束，按标准 KKT 符号约定，物理接触乘子通常取：

$$
\lambda=-y
$$

在正式集成时，应沿用现有 OSQP 接触后端的符号转换规则，避免更改已有的接触力输出约定。

---

## 五、第三项开发：优化跨时间步热启动

这是决定 QPALM 能否达到 OSQP 日常性能的关键。

QPALM 已经支持：

```cpp
solver.warm_start(x, y);
solver.update_q(q);
solver.update_bounds(bmin, bmax);
solver.update_Q_A(Q_values, A_values);
```

这些是库自带的功能，不需要自己开发对应的数值算法。 [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/qpalm_8hpp_source.html?utm_source=chatgpt.com)

但要结合你的微泡模拟实现两个使用模式。

### 模式 A：接触矩阵稀疏结构不变

复用 QPALM 工作区。

- 更新 $A$、$B$ 的数值；
- 更新 $b$、`gap`；
- 使用上一时间步位移和对偶变量热启动；
- 调用 `solve()`。

这适用于困难步附近接触名单保持不变的情况。

### 模式 B：候选接触矩阵结构发生变化

重新建立 QPALM 工作区，但保留可用的热启动信息。

根据稳定的泡对 ID，将上一时间步的接触乘子映射到当前约束：

$$
y_i^{(t,0)}=
\begin{cases}
y_{i}^{(t-1)}, & \text{泡对仍存在}\\
0, & \text{新出现的泡对}
\end{cases}
$$

同时复用上一时间步的位移。

QPALM 的矩阵数值更新要求稀疏结构保持一致；结构改变时需要新建求解器。 [kul-optec.github.io](https://kul-optec.github.io/QPALM/Doxygen/examples_2python_2qpalm_python_demo_8py-example.html?utm_source=chatgpt.com)

因此，对日常性能的考察必须包含矩阵转换、工作区构建和求解三个部分。

### 参数优化顺序

初期只建议调整这些参数：

| 参数 | 用途 | 建议 |
|--------|--------|--------|
| `eps_abs` / `eps_rel` | 收敛精度 | 从 $10^{-6}$ 开始 |
| `warm_start` | 热启动控制 | 开启并使用显式热启动 |
| `scaling` | 缩放病态问题 | 先保留默认配置 |
| `proximal` | 近端正则化 | 保持启用 |
| `max_iter` | 最大迭代次数 | 初始 10,000 |
| `factorization_method` | KKT/Schur 分解路线 | 首先使用自动选择 |

不建议一开始对大量参数进行网格搜索。先使用默认的近端正则化和稀疏分解配置，如果困难步仍然不收敛，再针对缩放和正则化参数调整。

---

## 六、第四项开发：接入现有模拟流程

在 `native/contact_step.cpp` 中支持：

```cpp
switch (solver_type) {

case ContactSolverType::OSQP:
    result = osqp_solver.solve(problem);
    break;

case ContactSolverType::QPALM:
    result = qpalm_solver.solve(problem);
    break;

case ContactSolverType::DAQP:
    result = daqp_solver.solve(problem);
    break;
}
```

在配置文件中增加：

```json
{
  "contact_qp_solver": "qpalm"
}
```

其他部分完全复用现有代码：

- 受力计算和润滑阻力；
- 候选接触泡对；
- 微泡位置更新；
- 1/8 固定时间步长；
- 真实重叠、互补条件及现有 Gate；
- 原有运行终止条件。

先保留三个求解器的配置选项，但每条运行只调用指定的一个求解器。

因此，正式目标是一种求解器处理全部正常和困难状态，而不是运行中自动切换。

---

## 七、只做与开发目标直接相关的验收

按照你此前的要求，不安排大规模、无关紧要的防御性验证实验。

建议直接使用已经存在的 WAVYROT 和 RAFT25 数据：

| 任务 | 要验证的结果 | 通过条件 |
|--------|--------|--------|
| 1\. 普通接触状态 | QPALM 日常效率 | 完整接触耗时接近或低于 38 ms |
| 2\. 极端接触状态 | 原来 OSQP 10,000 次失败的问题 | QPALM 在原有精度下成功求解 |
| 3\. 继续运行 WAVYROT | 能否通过 3.5247 s | 不因同类接触求解问题停止 |
| 4\. 使用原有 Gate | 数值结果是否满足接触约束 | 与现有接受条件一致 |

这里最重要的是第三项。

如果 QPALM 能够直接通过原来的困难时间步，并且后续连续运行稳定，就说明它切实解决了当前 OSQP 的主要缺陷。

### 最终采用标准

**普通时间步速度达标，困难步也能稳定求解**

将 QPALM 作为统一主接触求解器。

---

**困难步能解，但普通时间步明显更慢**

优先优化 QPALM 热启动、稀疏结构更新和分解复用，再决定是否取代 OSQP。

---

**困难步仍然失败**

保留当前 OSQP 路线，考虑专用稀疏有效集算法，而不是继续盲目增加迭代上限。

---

## 八、开发顺序与最终交付

建议按照以下顺序执行，不要同时重构其他模块。

1. **安装 QPALM 1.3.0 Python 包。** 导出已有的普通、困难和失败时间步，建立最小求解原型。
2. **确认困难步求解能力。** 优先检查 3.5247 s，判断 QPALM 是否值得正式集成。
3. **编译并接入 C++ QPALM。** 新增 `qpalm_contact_solver.h/.cpp`，直接复用现有接触矩阵。
4. **实现热启动和稀疏矩阵更新。** 处理约束名单不变及发生变化两种情况。
5. **运行现有 WAVYROT 工况。** 比较完整接触时间，并检查能否稳定通过原来的停止位置。
6. **确定统一接触求解器。** 达到性能与求解要求后，将 `qpalm` 作为新默认选项，并保留原后端供历史结果复现。

### 最终交付物

```text
native/qpalm_contact_solver.h
native/qpalm_contact_solver.cpp

tests/test_qpalm_contact.py

evidence/qpalm_contact/
    normal_case_results.csv
    difficult_case_results.csv
    qpalm_vs_osqp.csv

docs/QPALM_CONTACT_SOLVER.md
```

整个阶段主要依靠 QPALM 已有的近端算法、稀疏牛顿求解、LADEL 分解和热启动接口，自己只需要负责数据转换、接触约束映射、调用集成和少量配置。

**我的最终建议：先做 Python 原型，优先攻克 3.5247 s 的失败步；只有它表现出解决困难状态的能力，才投入 C++ 集成。**

这是一条开发投入较低、技术目标明确的路线，最终要实现的是：**700 泡的普通接触求解继续保持约 38 ms/步的效率，同时让高度压实的接触网络不再因为 OSQP 的迭代收敛困难而中断整个模拟。**

---
Powered by [AI Exporter](https://saveai.net)