# 手术器械抓取：UR5 仿真 + PiPER 真机迁移

仓库包含 **UR5 + Robotiq 的 PyBullet 仿真主链路**，以及 **AgileX PiPER、RealSense D435 的真机迁移工具**；真机端到端尚未完成现场验收。仿真抓取对象为手术刀、止血钳、镊子，管线覆盖“器械建模 → RGB-D 感知 → 抓取参数推理 → 运动执行 → 抬起验收”完整闭环，推理阶段不使用仿真真值（真值仅用于生成训练标签与对照上限）。

## 环境

- Python 3.10（实测 3.10.22，conda 环境 `pybullet310`）
- 依赖见 `requirements.txt`：`pip install -r requirements.txt`；
  复现本文成绩请用锁定版本 `pip install -r requirements-lock.txt`（来源环境与说明见文件头）
- **必须使用项目环境的解释器**：本文所有 `python` 命令均指
  `C:\Users\<你>\Miniconda3\envs\pybullet310\python.exe`。系统 PATH 里的
  `python` 通常缺 `cv2`/`torch`/`pybullet`，直接跑会报 `No module named 'cv2'`。
  可用 `conda activate pybullet310`，或设置 `PYTHON_EXE` 指向该解释器
  （`launch/*.bat` 会按 `PYTHON_EXE` → 常见 conda 路径 → PATH 顺序自动探测）。
- 训练与推理都在 CPU 上完成，无需 GPU
- `python-can` 用于 PiPER CAN 通信；`pyrealsense2` 仅实时 RealSense 功能需要，未包含在主依赖中；CLIP / Grounding DINO 是开放词汇可选后端，默认规则后端无额外依赖
- GUI 功能需要桌面 Tkinter / PyBullet GUI 与显示环境；`AUTO_GRASP=1` 或 `DEMO_DIRECT=1` 时用 `DIRECT` 模式，无显示器也可跑；
  直接运行 `demo_grasp.py` / `run_demo.bat` 为 GUI 模式
- 本机 `pybullet310` 的 numpy 已用 pip wheel（自带 OpenBLAS）替换 conda 的 MKL 构建：
  conda MKL 2026 依赖 `llvm-openmp`（`libomp.dll`），与 torch 自带的
  `libiomp5md.dll` 在同一进程初始化会触发 OMP Error #15 并直接退出。
  重建环境时直接 `pip install numpy`，不要再装 conda 的 mkl 版 numpy。
- Windows 上直接调用解释器（未 `conda activate`）时，`_conda_library_bin.pth`
  会自动把环境自身的 `Library\bin` 前置到 `PATH`（保证 conda 提供的 DLL 可被找到）；
  重建环境后按该文件的一行内容重放即可，或直接用 `conda activate pybullet310` 运行

## 目录结构

```
pybullet_ur5_robotiq/
├── demo_grasp.py              主入口：场景搭建、抓取执行、验收（GUI / 无头）
├── core/                      库模块（被主入口与脚本共同 import）
│   ├── config.py              仿真空间 / 运动 / 物理参数（SIM_* 环境变量）
│   ├── robot.py               UR5 + Robotiq85/140 加载与关节控制
│   ├── grasp_api.py           GraspParam 数据结构 + 夹爪适配器
│   ├── perception.py          RGB-D 感知：颜色分割 / 分割网络、位姿估计、域随机化
│   ├── tool_model.py          A/B 两档器械几何与物理参数
│   ├── grasp_net.py           抓取网络：深度图 -> 质量/角度/宽度
│   ├── seg_net.py             分割网络：RGB-D -> 逐像素类别
│   ├── camera.py              相机参数：外参 / 内参 / 畸变（JSON 配置）
│   └── safety.py              安全约束层：夹持力 / 接触力 / 关节速度 / 末端高度
├── scripts/                   独立脚本入口（直接 python scripts/<子目录>/xxx.py 运行）
│   ├── sim/                   仿真侧：数据采集 / 训练 / 评估 / 验收 / 回归
│   │   ├── collect_grasp_data.py      采集抓取训练数据
│   │   ├── collect_seg_data.py        采集分割训练数据
│   │   ├── collect_demos.py           采集规则专家示教
│   │   ├── calibrate_grasp_quality.py 物理标定逐点抓取质量
│   │   ├── train_grasp_net.py         训练抓取网络
│   │   ├── train_seg_net.py           训练分割网络
│   │   ├── train_bc.py                训练行为克隆策略
│   │   ├── dagger.py                  DAgger 数据聚合微调
│   │   ├── eval_grasp_net.py          抓取网络评估
│   │   ├── eval_seg_net.py            分割网络评估
│   │   ├── eval_policy.py             rule / BC 多种子策略评估
│   │   ├── online_learn.py            失败样本回流 + 增量微调
│   │   ├── diag_e2e.py                端到端验收（九态统计）
│   │   ├── diag_safety.py             安全层验收（5 个 case）
│   │   ├── diag_deploy.py             部署场景缺检率复测
│   │   ├── grasp_seed_sweep.py        多种子批量回归（并行执行 + 基线逐项对比）
│   │   └── record_grasps.py           录制抓取视频
│   └── real/                  真机侧：标定 / 采集 / 检测 / 离线推理 / PiPER 调试
│       ├── calib_table_plane.py       桌面平面标定 -> 建议的 TABLE_HEIGHT
│       ├── calib_camera_extrinsics.py 相机外参标定（SVD / DLT-PnP）
│       ├── calib_base_alignment.py    基座 <-> 世界系对齐
│       ├── collect_real_data.py       真实 RGB-D 采集
│       ├── annotate_real.py           真实数据标注
│       ├── real_detect.py             真实相机实时识别
│       ├── eval_real_seg.py           真实域分割评估
│       ├── infer_seg.py               单帧分割推理
│       ├── offline_infer.py           离线推理：真实相机 RGB-D -> 感知 + 抓取
│       ├── monitor_app.py             仿真 + 真机 + 相机监控台
│       ├── rs_viewer.py               RealSense 多相机预览与快照（可选驱动延迟加载）
│       ├── validate_piper_setup.py    PiPER 上电自检（默认禁夹爪行程）
│       ├── piper_home.py              真机归位工具（需单独授权，不在仿真测试中运行）
│       └── piper_*.py                 PiPER CAN / 关节 / 夹爪调试工具
├── scripts/launcher_hub.py    统一启动枢纽（只负责启动，不替代安全确认）
├── tests/test_smoke.py        冒烟与布局契约测试（当前 165 项）
├── config/camera.json         相机参数配置
├── data/                      数据集、权重、标定表
├── urdf/  meshes/             机器人模型
├── launch/                    Windows 分类启动器（仿真 / 相机 / 真机）
├── docs/                      当前指南、真机总账、历史快照、事故与专项记录
├── archive/                   历史脚本与旧产物（不参与主链路）
├── HANDOFF.md                 当前交接索引与历史证据导航
├── run_demo.bat               Windows 一键仿真演示（自动定位项目根）
└── requirements.txt
```

每个文件的详细职责、依赖关系与所读环境变量见 [docs/FILES.md](docs/FILES.md)；
全部环境变量与相机配置字段见 [docs/CONFIG.md](docs/CONFIG.md)。

体积说明：`data/`（约 760MB：数据集、权重、示教）、`logs/`、`videos/`、`archive/`
与 `real_data/camera|logs/` 均被 `.gitignore` 排除，不随仓库分发；**唯一例外**是
BC 基线权重 `data/policies/bc_grasp.pt` 及其 `data/manifest.json`（sha256 / 训练命令 /
示教 aggregate hash），保证换机器能复现 BC 53/60。克隆后要跑抓取，还需按上文
训练/标定命令重建（或从归档恢复）`data/grasp_net/*.pt`、`data/seg_net/*.pt`、
其余 `data/policies/*.pt` 与 `data/grasp_quality_calib_b.json`；日志与视频可随时清理。

文档导航：[当前交接索引](HANDOFF.md) · [PiPER 真机总账](docs/piper_real_robot_handoff.md) ·
[结果口径](docs/results.md) · [架构](docs/code_structure.md) · [整理与回归实时进度](docs/repo_audit_progress.md)。
历史快照、事故记录和已完成的 Forceps 专项修复均已分类到 `docs/handoffs/`、
`docs/incidents/`、`docs/forceps_fix/`，正文保留其发生日期，不与当前状态混写。

## 快速开始

```powershell
# 可视化演示（随机摆放三类器械，抓取指定目标）
python demo_grasp.py

# 无头自动抓取（AUTO_GRASP=1，交互模式关闭）
$env:AUTO_GRASP="1"; $env:TARGET_TOOL="forceps"; python demo_grasp.py
```

Windows 下也可直接双击 `run_demo.bat`。

## 验收与测试

```powershell
# 冒烟测试：165 项数学 / 接口 / 目录与硬件安全契约
python -m unittest discover -s tests -v

# 端到端验收：三类器械各 6 次，只认纯物理抓取（禁用兜底约束）
python scripts/sim/diag_e2e.py --pure-only --repeat 6

# 安全层验收：默认放行 + 3 种硬停机 + 夹持力软限幅
python scripts/sim/diag_safety.py

# 多种子批量回归：60 次（20 seeds × 3 器械）并行 4 路，并与基线逐项对比
python scripts/sim/grasp_seed_sweep.py --seeds 1-20 --tools scalpel,hemostat,forceps `
    --jobs 4 --compare logs/sweep_openblas_full/summary.json
```

`grasp_seed_sweep.py` 每个 (seed, tool) 起一个独立子进程，结果写入
`logs/sweep_<source>_<ts>/`（含每例日志与 `summary.json`）。`--jobs` 控制并发
（默认 `min(4, CPU核数)`，`1` 为串行）；`--compare` 指定基线 `summary.json` 后
会打印总体/分工具差异与逐项回退，**出现回退（基线 OK -> 本次失败）时退出码为 1**，
可直接用于 CI 守门。

本地 CI（远程是 GitCode 镜像，GitHub Actions 不会实际执行，以本脚本为准）：

```powershell
# 语法编译 + 165 单测 + pyflakes + 1 条纯物理端到端冒烟
python scripts/ci/check.py
python scripts/ci/check.py --skip-e2e      # --skip-e2e：不跑仿真抓取，约十余秒

# 清理旧日志（logs/ 已忽略，可随时重建）；先 dry-run 看清单
python scripts/ci/clean_logs.py --keep-days 14 --dry-run
python scripts/ci/clean_logs.py --keep-days 14
```

`diag_e2e.py` 输出九态：

| 标签 | 含义 |
|---|---|
| `PURE_PHYSICAL` | 纯物理抓取成功（唯一计入通过的口径） |
| `CONSTRAINT_RESCUE` | 靠兜底约束救回，医疗场景不计入成功 |
| `FAIL_SLIP` | 闭合成功但抬升时打滑 |
| `FAIL_NO_CONTACT` | 闭合无有效接触（单侧 / 零接触） |
| `FAIL_NO_LIFT` | 有接触但抬升不足 |
| `FAIL_VISION` | 视觉未识别 / 无有效抓取点 |
| `FAIL_IK` | 趋近阶段 IK 无解 |
| `FAIL_SAFETY` | 安全限幅触发 |
| `FAIL_PHYSICAL` | 兜底物理失败（旧格式兼容） |

加 `--json <path>` 可输出机读结果，便于回归比对。

当前实测与历史参考（2026-11-29 整理复测）：

| 检查 | 结果 |
|---|---|
| 冒烟与布局契约测试 | **165/165 通过** |
| 静态语法 / pyflakes / 快速端到端 / 安全 / 标定自检 | **85 文件通过；3/3 PURE_PHYSICAL；5/5；3/3** |
| 多种子回归（perception，seeds 1-20 × 3 器械，并行 4 路） | **59/60**；scalpel 20/20、hemostat 19/20、forceps 20/20（失败 hemostat seed14） |
| perception 新旧算法差异 | 相对 2026-11-27 旧算法基线 60/60，有 **8 项 OK→FAIL**；不是同算法版本的“全部通过”，详见[整理进度](docs/repo_audit_progress.md) |
| 既有真实 RGB-D 离线链路 | 分割与离线推理执行成功；样例无器械，`tools=[]` 与历史一致，不证明真实识别准确率 |
| 端到端（B 档默认彩色路径，历史） | 历史 18/18 纯物理；本次快速复测 3/3 |
| 端到端（A 档回退，历史） | 3/3；本次未重复 18 例历史矩阵 |
| 安全层验收 | 本次 5/5；异常接触硬停机和夹持软限幅分别验证 |

另一套 **rule / BC 策略矩阵** 使用 seeds 0–19，不与上述 perception seeds 1–20 混算。
2026-11-28 Forceps 专项修复的参考结果为 rule **59/60**、BC **53/60**：
forceps 20/20 与 19/20，scalpel 20/20 与 18/20，hemostat 19/20 与 16/20。
本次逐 seed 复测结果单独记录在进度页，已知失败不会被不同矩阵的成功数掩盖。
**2026-11-29 三轮重复统计**：rule / perception 各 **177/180（98.3%，Wilson 95.2–99.4%）**、
BC **159/180（88.3%，82.8–92.2%）**；每轮逐 seed 完全相同，失败标签矩阵与复现命令见
[结果口径 · 多轮重复统计](docs/results.md#多轮重复统计2026-11-29)。
复现材料：BC 权重 `data/policies/bc_grasp.pt` 已入库，sha256 / 训练命令 / 示教
aggregate hash 见 `data/manifest.json`；依赖版本见 `requirements-lock.txt`。

> 结果口径：forceps 控制侧实验开关 `BC_FORCE_CLOSE_STOP` / `BC_MISS_RETRY` /
> `BC_REACTIVE_T2` **默认关闭**（同开只是把失败点从 seed1 移到 seed14，未通过
> 零回退约束），故 forceps BC 出厂为 **19/20（败 seed1）**。A/B 证据见
> [forceps 专项第 8 节](docs/forceps_fix/spec.md)。真机后端无 F/T 与抓取真值，
> 验收只会输出 **UNVERIFIED**，不会把"无法确认抬起"计为成功。

> 注：`diag_safety` 的“异常接触力硬停机”依赖抓取时夹爪与桌面发生碰撞，
> 因此该 case 固定 `GRASP_SEED=3`。夹持软限幅用例会隔离非目标接触阈值，
> 避免第 4 项已单独验证的硬停机掩盖第 5 项软限幅行为。

## 数据、训练与标定

```powershell
# 采集 300 个场景的抓取数据（B 档）
python scripts/sim/collect_grasp_data.py --scenes 300

# 采集 600 个场景的分割数据（域随机化颜色）
python scripts/sim/collect_seg_data.py --scenes 600

# 训练（CPU）
python scripts/sim/train_grasp_net.py
python scripts/sim/train_seg_net.py
# 默认拒绝覆盖已存在的权重；确认覆盖加 --force（先备份 .bak）

# 物理标定：逐点 3 次试验，dangle<=5° 且 rise>=80mm 记为成功
python scripts/sim/calibrate_grasp_quality.py --trials 3
```

训练脚本的数据目录与输出权重都随 `TOOL_MODEL` 走（默认 B 档），跨档训练时再显式指定
`--data` / `--out`。

默认权重随 `TOOL_MODEL` 选择：

| TOOL_MODEL | 抓取权重 | 分割权重 | 标定表 |
|---|---|---|---|
| `b`（默认） | `data/grasp_net/grasp_net_b.pt` | `data/seg_net/seg_net_b.pt` | `data/grasp_quality_calib_b.json` |
| `a`（回退） | `data/grasp_net/grasp_net.pt` | `data/seg_net/seg_net.pt` | `data/grasp_quality_calib_a.json` |

### 真机标定（离线，可先用合成数据自检）

```powershell
# 三个脚本都支持 --selftest：合成数据验证反解误差 < 1mm，不依赖硬件
python scripts/real/calib_table_plane.py --selftest
python scripts/real/calib_camera_extrinsics.py --selftest
python scripts/real/calib_base_alignment.py --selftest

# 真实数据（npz 键名见各脚本 docstring）；默认只打印，--out 才落盘
python scripts/real/calib_table_plane.py --points real_data/calib/table.npz --out table_plane.json
python scripts/real/calib_camera_extrinsics.py --npz real_data/calib/cam_pts.npz --out cam_extrinsics.json
python scripts/real/calib_base_alignment.py --npz real_data/calib/base_world.npz --invert --out base_world.json
```

- 桌面：世界坐标点云 -> 建议 `SIM_TABLE_HEIGHT`，同时报告倾角、内点率与残差；
- 相机外参：世界点 + 像素（带深度走 3D-3D SVD，无深度走 DLT-PnP）-> `R, t` 与重投影误差；
- 基座对齐：同一批末端点的 `base` / `world` 坐标 -> `world <- base` 刚体变换。

标定脚本默认不修改任何配置（避免误覆盖），结果确认后再手工写入 `config/`。
汇总模板见 [config/calibration.json](config/calibration.json)：`null` 即未标定，
三项填全且 `_status` 改为 `done` 后才算完成（真机模式据此判断，未完成只告警）。
相机外参两套写法等价：`rotation/translation` 直接给 `perception.set_extrinsics()`；
`eye/target/up` 写回 `config/camera.json`
（`eye=translation`、`up=rotation` 第 2 列、`target=eye+rotation` 第 3 列 × 1m）。

## 环境变量

常用项如下，完整清单见 [docs/CONFIG.md](docs/CONFIG.md)。

| 变量 | 默认 | 作用 |
|---|---|---|
| `TOOL_MODEL` | `b` | 器械几何档位与默认权重 |
| `GRIPPER_MODEL` | `85` | 夹爪适配器：`85` / `140` |
| `SEG_SOURCE` | `color` | 识别来源：`color` / `net` / `net-color` |
| `GRASP_SOURCE` | `network` | 抓取参数来源：`network` / `perception` / `geometry-rule` |
| `AUTO_GRASP` | 未设 | 设为 `1` 时为无头自动抓取 |
| `TARGET_TOOL` | `scalpel` | 自动模式目标：`scalpel` / `hemostat` / `forceps` |
| `GRASP_SEED` | 未设 | 固定器械摆放种子，复现单次失败 |
| `GRASP_RETRY_ON_DROP` | `1` | 抬升掉落后重新感知重抓的次数（0=关闭） |
| `GRASP_ALLOW_CONSTRAINT` | `1` | 是否允许兜底约束救回 |
| `SAFETY_ENABLE` | `0` | 安全约束总开关 |
| `SIM_DOMAIN_RAND` | `0` | 成像域随机化（噪声 / 光照 / 色温 / 畸变 / 深度空洞） |
| `SIM_METAL_TOOLS` | `0` | 器械改为统一金属灰色（无鲜亮色标） |
| `CAMERA_CONFIG` | `config/camera.json` | 相机参数 JSON 路径 |
| `SIM_*` | 见 docs | 桌面尺寸、托架、趋近 / 抬升高度、夹爪与器械摩擦 / 接触刚度等 |

安全约束默认全部关闭；设 `SAFETY_ENABLE=1` 后超限会打印 `[安全] ...`：
夹持力超限仅停止继续闭合（软限幅），关节速度 / 末端高度 / 异常接触力超限
直接终止本次抓取并以 `FAIL_SAFETY` 结束。

## 真实相机数据接入

相机参数已外置：`camera.py` 依次从 `CAMERA_CONFIG` 环境变量、`config/camera.json`、
内置默认（与仿真原硬编码一致）加载，换相机不用改代码。JSON 可选字段：
`eye` / `target` / `up` / `fov_y` / `width` / `height` / `near` / `far` /
`fx` / `fy` / `cx` / `cy` / `k1` / `k2`（fx/fy 优先于 fov_y；k1/k2 非零时自动去畸变）。

多相机预览工具为 `scripts/real/rs_viewer.py`（启动器 `launch/start_viewer.bat`），
快照仍保存到 `real_data/camera/<SN>/`。`--help` 和离线导入不会加载 RealSense 驱动；
真正取流时才需要 `pyrealsense2`。本次整理未连接相机做实时采集。

接入真实相机前先做外参标定（`scripts/real/calib_camera_extrinsics.py`），再把得到的
`R, t` 传给 `perception.set_extrinsics(rotation, translation)`（标定脚本会打印现成
调用示例）。未设置外参会直接报错，而不是拿仿真位姿硬算。

真实相机的 RGB-D 可直接离线跑感知与抓取预测（不连接 PyBullet）：

```powershell
python scripts/real/offline_infer.py --rgb frame.png --depth depth.npy --out result.json
python scripts/real/offline_infer.py --rgb frame.png --depth depth16.png --depth-scale 0.001 --grasp --seg-net
python scripts/real/offline_infer.py --rgb frame.png --depth depth.npy --camera config/camera.json --grasp
```

深度：`.npy` 按米读取；16 位 png 乘 `--depth-scale` 转米。尺寸与配置不一致会自动缩放并告警。
结果 JSON 含相机配置来源，以及每件器械的类别、掩码中心像素、世界坐标、长轴 yaw、长度；
加 `--grasp` 时还含抓取点 `(u, v, yaw, width, score)`。

## 关键实现说明

- **器械几何**：A 档为简化单箱体；B 档为多部件（环柄、双钳口、弹臂），
  质量按部件体积分配，避免零质量 link 只产生接触点不产生接触力。
- **托架**：器械静置在几何中心下方的小托架上，保证真实质心下不翘起（静置 roll/pitch ≤ 0.5°）。
- **抓取点约束**：端部限位 + 物理标定质量表；标定质量以像素级先验直接乘进
  质量热图，坏区在取峰前就被压低。止血钳另用掩码局部宽度区分“宽环柄”与
  “细钳杆”，避免下降时被指垫顶飞。
- **失败换点重试**：抓取网络返回 top-3 候选（非极大值抑制）；力闭合失败时
  张开、抬回中间高度、平移到次优候选点重新闭合，最多重试 2 次。
- **掉落重抓**：抬升阶段掉回桌面后重新感知、重新预测再抓一次（`GRASP_RETRY_ON_DROP`）。
- **感知默认用颜色分割**：仿真器械带区分色标，实测比分割网络稳定。
  分割网络权重已合入 demo 域自适应（原权重备份为 `data/seg_net/seg_net_b.pt.bak`）。
  部署场景（20 场景 / 60 件）复测：缺检率 11.7% → **6.7%**，
  手术刀 100%、止血钳 100%、镊子 70% → **80%**。
  提升来自两处：`infer_ensemble()` 把默认权重与金属域权重 `seg_net_b_metal.pt`
  的 logits 按 默认:金属 = 6:4 加权融合（单独用金属权重会让手术刀掉到 60%，融合后不掉）；
  以及粘连连通域拆分（长轴超限 / 多类各占 >15% / 面积 >300 即按类别拆开）。
  实际使用建议 `SEG_SOURCE=net-color`（网络为主、颜色兜底）。
  金属域权重单独跑时前景 IoU 0.881、检出 90%、分类 85%，但定位误差均值 32mm，
  **尚不可投产**；需真实相机数据做域自适应后才考虑切 `SEG_SOURCE=net`。
- **夹爪解耦**：`GRIPPER_MODEL` 选择 85 / 140 适配器，机械臂类与夹爪类同步切换。
  140 的关节符号与 85 相反（URDF 轴向不同）已单独处理；开度公式参数由
  `ur5_robotiq_140.urdf` 几何反推，真机接入前仍建议实测标定。

## 已知限制

- 器械为解析几何（box / cylinder / capsule），不是真实 CAD。
- 夹爪为 Robotiq 两指夹爪替代，非灵巧手。
- 仿真侧已实现虚拟六维 F/T、力控闭合与力阈值安全层（默认关闭）；真机 F/T 尚未接入，
  夹持反馈只有夹爪扭矩/开度。
- 抓取为主链开环执行（仅在失败时换点或重抓）。
- 真机后端 `contact_sides()` 恒为空、无末端真值，抓取结果只能判 UNVERIFIED；
  真机"成功"需等 F/T 或视觉位姿闭环接入后再定义。
- 金属色域（无鲜亮色标）下分割网络定位不可靠：金属反光与深度空洞使掩膜碎裂，
  PCA 中心沿轴偏移 35~66mm，暂不可投产。诊断结论：主要误差来自**镊子/止血钳形状混淆**
  （两者在 256×256 下轮廓差异只有环柄，镊子 22% 像素被判成止血钳）和**器械靠得近时
  粘连成一个连通域**。已通过权重融合 + 粘连拆分把镊子检出率提到 80%，剩余漏检
  需要更高输入分辨率（≥512）或真实相机数据，CAD 域随机化是下一步。
- 训练数据全部为合成渲染；真实相机仅有少量离线快照，尚未用于训练。
- 相机默认仍是理想针孔模型；`SIM_DOMAIN_RAND=1` 可评估鲁棒性。

真机端到端当前仍需完成：随臂相机与具体从臂的映射、手眼外参、桌面与基座标定、
真实器械视觉/夹持验证、临床夹持力上限确认和独立急停回路。三台 D435 的 SN 与
实测内参已有历史记录，不再列为缺失数据；真机迁移的详细证据见
[PiPER 真机总账](docs/piper_real_robot_handoff.md)。

## 许可

见 `LICENSE`。本项目基于 `pybullet_ur5_robotiq` 修改。
