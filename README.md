# trial_shape_change：分支 brava-bg001-vessel-models

这个分支只放一样东西：**同一个人的脑动脉的五个三维模型**（BraVa 人脑动脉数据库里编号 BG001 的那一例）。它们是“让泡泡团在血管里走”这一阶段可以选用的血管形状，从整个脑的动脉树到现在用的一小段，一个比一个小。

世界模型的程序、数据和日志在 `main` 分支；这个分支和 `main` 没有共同的提交，只有血管模型和这一页说明。

## 五个模型

长度单位都是毫米。“分叉”数的是中心线上分出两根以上支管的点，“末端”是中心线的尽头。

| 模型 | 分叉 | 末端 | 中心线总长 | 占的空间 | 管的半径 | 有什么 |
|---|---|---|---|---|---|---|
| 整个脑的动脉树 | 98 | 99 | 6,059 | 137 × 116 × 156 | 0.31–2.63 | 只有中心线 |
| 整棵右大脑中动脉 | 19 | 20 | 1,421 | 63 × 80 × 91 | 0.31–1.55 | 中心线、表面 |
| 这棵树切成的 6 小块 | 0–12 | 1–13 | 66–783 | 最大 61 × 70 × 75 | 0.31–1.28 | 中心线、表面 |
| 现在用的这一段 | 2 | 3 | 174 | 29 × 28 × 71 | 0.31–0.98 | 中心线、表面、四根接口管 |
| 另一种切法（候选 0008） | 2 | 3 | 117 | 24 × 17 × 63 | 0.60–0.93（加粗以后） | 只有中心线 |

6 小块各自的数：

| 小块 | 分叉 | 末端 | 中心线总长 | 占的空间 | 管的半径 |
|---|---|---|---|---|---|
| 第 1 块 | 5 | 6 | 338 | 37 × 63 × 34 | 0.31–0.93 |
| 第 2 块 | 0 | 1 | 81 | 17 × 23 × 36 | 0.31–0.62 |
| 第 3 块 | 12 | 13 | 783 | 61 × 70 × 75 | 0.31–1.28 |
| 第 4-1 块 | 2 | 3 | 163 | 27 × 24 × 63 | 0.31–0.98 |
| 第 4-2 块 | 0 | 1 | 66 | 17 × 6 × 32 | 0.31–0.62 |
| 第 5 块 | 1 | 2 | 82 | 22 × 19 × 30 | 0.31–0.62 |

它们之间的关系：整个脑 → 取出右大脑中动脉这一棵 → 按血管分区的标注切成 6 小块 → 从第 4-1 块再截出“现在用的这一段”；“另一种切法”也出自第 4 块，是为了打印时少用支撑另选的一段。

## 文件在哪里

仓库里的路径和本机 `/home/lzy/projects/` 下面的路径一一对应。

| 模型 | 文件夹 |
|---|---|
| 整个脑的动脉树 | `new_vessel_printing/inputs/references/brava_source/` |
| 整棵右大脑中动脉 | `new_vessel_printing/inputs/references/brava/manufacturing_roi/` |
| 6 小块 | `new_vessel_printing/archive/imported_data/github_sync_20260928_latest/outputs/topbrain_brava_transfer/nn_production/BG001/RMCA/refined_roi/` |
| 现在用的这一段 | `new_vessel_printing/inputs/references/brava/compact_manufacturing_roi/` 和 `new_human_vessel_flow/inputs/geometry/` |
| 另一种切法 | `new_vessel_printing/inputs/references/brava/support_aware_roi_60x50/` |

**整个脑的动脉树**

- `BG001.CNG.swc`：数据库的原始中心线，2,810 个点。
- `BG001_ColorCoded.CNG.swc`：同一棵树，按动脉分区标了类型。
- `BG001.CNG_vmd_smooth.swc`、`BG001.CNG_vmd_qc.json`、`BG001.CNG_vmd_radius.csv`：平滑过的一份，和平滑时对半径的检查。

**整棵右大脑中动脉**

- `BG001_RMCA_print_roi_original_radius.swc`：中心线，625 个点，1 个入口、20 个出口，半径是数据库原来的。
- `BG001_RMCA_print_candidate.stl`：表面（25 MB，约 50 万个三角形）。它是按加粗以后的半径做的：半径不到 0.6 的地方加粗到 0.6，为的是能打印出来；它已经转成了打印时的摆放姿态（占 89 × 91 × 57），和中心线不在同一套坐标里，变换在 `print_transform.json`。
- `…_edges.csv`、`…_mapping.csv`：每条边、每个点对应原始中心线的哪一个；`manufacturing_report.md`、`manufacturing_manifest.json`：怎么选的、加粗了多少；`print_transform.json`：摆成打印姿态用的变换。

**6 小块**

- `semantic_refined/`：6 个小块的中心线（坐标和半径取自原始中心线，没有改）。
- `diameter_075/`：把远端直径持续低于 0.75 的细枝去掉以后的三块（第 1、3、4-1 块；另外三块去掉以后没有剩下）。
- `VascularMD/`：每个小块重建出来的表面（`*_surface.stl`）、平滑后的中心线和半径检查。
- `mappings/`、`QC/`、几份 `.json` 和 `refinement_report.md`：对照表、检查用的图、怎么切的。

**现在用的这一段**

- `compact_manufacturing_roi/`：它是怎么从第 4-1 块截出来的。`candidates/BALANCED/original_radius.swc` 是原来的半径，`compensated.swc` 是加粗以后的；`BG001_RMCA_BALANCED_print_candidate.stl` 是不带接口管的表面，已经转成了打印时的摆放姿态（占 54 × 58 × 34）；`compact_report.md` 是说明。
- `new_human_vessel_flow/inputs/geometry/`：算流场用的那一份。`fitted_centerline.swc` 是拟合的中心线（89 个点，总长 166，半径 0.59–0.66）；`source_surface.npz`、`source_core_mm.stl` 是加了四根接口管（1 个入口、3 个出口，长 27–45）的表面，连接口管占 79 × 108 × 38；`ports/` 是四根接口管各自的表面；`boundary_design.json`、`geometry.json`、`print_transform.json` 是接口、原点和坐标变换。
- 这一段的中心线和表面不在同一套坐标里。换算（核对过，中心线上的点到最近管壁的距离 ÷ 该处半径的中位数是 1.00）：中心线的点先乘 `print_transform.json` 里的 `transform_4x4`，再减去 `geometry.json` 里的 `origin_source_mm`，就是 `source_surface.npz` 里的坐标。

**另一种切法（候选 0008）**

- `candidates/candidate_0008/compensated.swc`：中心线，1 个入口、3 个出口。这个文件夹里没有表面文件。
- `roi_60x50_report.md`：说明。它的状态是“还要调整”：想要 60 × 50 的范围，实际是 54 × 47。

## 读这些文件要知道的

- `.swc` 是中心线：每行一个点，依次是编号、类型、x、y、z、半径、上一个点的编号。坐标和半径的单位是毫米。
- `.stl` 是表面的三角网格。表面是由中心线和半径重建出来的圆管，不是从影像上直接描出来的管腔，不能当作解剖学上的真实管壁。
- 文件名里的 `original_radius` 是数据库原来的半径，`compensated` 是为了打印把细的地方加粗以后的半径。
- 上面两张表里的数是直接从中心线文件数出来的；各文件夹里的报告用的是它们自己的口径，个别数会差一点（例如现在用的这一段，原始中心线 174，拟合以后 166）。
- 这些文件夹里的 `.json` 和报告是当时做模型的记录，里面的文件路径是那时候的路径，现在不一定还在。

## 没带什么

| 没带的 | 在哪里 |
|---|---|
| 现在用的这一段的计算网格和流场 | 本机 `new_human_vessel_flow/` |
| 6 小块的 `.vtk` 版表面、运行日志、测试记录 | 本机，同一个文件夹 |
| 小鼠脑的毛细血管模型、人造的直管和 Y 形通道 | 本机 `new_mouse_vessel_flow/`、`new_vessel_printing/inputs/current/` |

这些模型在另一个仓库 `OZAKI39/ulm-3d-vascular-model-generation` 的几个分支里也有（`sync/vascular-printing-project-20261022`、`sync/vascular-print-models-20260925`、`dev/human-vessel-flow`），在那里和别的文件放在一起。

## 来源

原始数据是 BraVa 数据库（Brain Vasculature，公开的人脑动脉中心线数据库）的 BG001。使用和再分发请按该数据库自己的条款；这里没有核对过那些条款。

## 这个分支是怎么做的

清单写在世界模型工程的 `tools/sync_to_github.py` 里（`vessel_models()`）：把上面这些文件夹里的文件原样做成一次提交。本机各工程的文件和它们自己的 git 记录都没有动。
