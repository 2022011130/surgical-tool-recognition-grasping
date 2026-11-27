# UR5 + Robotiq 手术器械抓取（PyBullet 仿真）

UR5 机械臂 + Robotiq 两指夹爪在仿真中抓取三类手术器械：手术刀、止血钳、镊子。
管线覆盖“器械建模 → RGB-D 感知 → 抓取参数推理 → 运动执行 → 抬起验收”完整闭环，
推理阶段不使用仿真真值（真值仅用于生成训练标签与对照上限）。

## 环境

- Python 3.10（实测 3.10.22，conda 环境 `pybullet310`）
- 依赖见 `requirements.txt`：`pip install -r requirements.txt`
- 训练与推理都在 CPU 上完成，无需 GPU
- `AUTO_GRASP=1` 或 `DEMO_DIRECT=1` 时用 `DIRECT` 模式，无显示器也可跑；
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
├── scripts/                   独立脚本入口（直接 python scripts/xxx.py 运行）
│   ├── collect_grasp_data.py  采集抓取训练数据
│   ├── collect_seg_data.py    采集分割训练数据
│   ├── calibrate_grasp_quality.py  物理标定逐点抓取质量
│   ├── train_grasp_net.py     训练抓取网络
│   ├── train_seg_net.py       训练分割网络
│   ├── eval_grasp_net.py      抓取网络评估
│   ├── eval_seg_net.py        分割网络评估
│   ├── online_learn.py        失败样本回流 + 增量微调
│   ├── diag_e2e.py            端到端验收（九态统计）
│   ├── diag_safety.py         安全层验收（5 个 case）
│   ├── diag_deploy.py         部署场景缺检率复测
│   ├── grasp_seed_sweep.py    多种子批量回归（并行执行 + 基线逐项对比）
│   ├── calib_table_plane.py   桌面平面标定 -> 建议的 TABLE_HEIGHT
│   ├── calib_camera_extrinsics.py  相机外参标定（SVD / DLT-PnP）
│   ├── calib_base_alignment.py     基座 <-> 世界系对齐
│   └── offline_infer.py       离线推理：真实相机 RGB-D -> 感知 + 抓取
├── tests/test_smoke.py        冒烟测试（70 项，纯数学 / 接口契约）
├── config/camera.json         相机参数配置
├── data/                      数据集、权重、标定表
├── urdf/  meshes/             机器人模型
├── archive/                   历史脚本与旧产物（不参与主链路）
├── run_demo.bat               Windows 一键启动演示
└── requirements.txt
```

每个文件的详细职责、依赖关系与所读环境变量见 [docs/FILES.md](docs/FILES.md)；
全部环境变量与相机配置字段见 [docs/CONFIG.md](docs/CONFIG.md)。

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
# 冒烟测试：70 项数学 / 接口契约，约 3 秒
python -m unittest discover -s tests -v

# 端到端验收：三类器械各 6 次，只认纯物理抓取（禁用兜底约束）
python scripts/diag_e2e.py --pure-only --repeat 6

# 安全层验收：默认放行 + 3 种硬停机 + 夹持力软限幅
python scripts/diag_safety.py

# 多种子批量回归：60 次（20 seeds × 3 器械）并行 4 路，并与基线逐项对比
python scripts/grasp_seed_sweep.py --seeds 1-20 --tools scalpel,hemostat,forceps `
    --jobs 4 --compare logs/sweep_baseline/summary.json
```

`grasp_seed_sweep.py` 每个 (seed, tool) 起一个独立子进程，结果写入
`logs/sweep_<source>_<ts>/`（含每例日志与 `summary.json`）。`--jobs` 控制并发
（默认 `min(4, CPU核数)`，`1` 为串行）；`--compare` 指定基线 `summary.json` 后
会打印总体/分工具差异与逐项回退，**出现回退（基线 OK -> 本次失败）时退出码为 1**，
可直接用于 CI 守门。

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

当前基线：

| 检查 | 结果 |
|---|---|
| 冒烟测试 | 70/70 |
| 多种子回归（perception，seeds 1-20 × 3 器械，并行 4 路） | 60/60 纯物理，约 8.7 分钟 |
| 端到端（B 档默认彩色路径） | 历史 18/18 纯物理；目录重构 + 死代码清理后复测 3/3 |
| 端到端（A 档回退） | 3/3 |
| 安全层验收 | 5/5，重复三次确定性通过 |

> 注：`diag_safety` 的“异常接触力硬停机”依赖抓取时夹爪与桌面发生碰撞，
> 因此该 case 固定 `GRASP_SEED=3`，避免随机摆放导致偶发不触发。

## 数据、训练与标定

```powershell
# 采集 300 个场景的抓取数据（B 档）
python scripts/collect_grasp_data.py --scenes 300

# 采集 600 个场景的分割数据（域随机化颜色）
python scripts/collect_seg_data.py --scenes 600

# 训练（CPU）
python scripts/train_grasp_net.py
python scripts/train_seg_net.py
# 默认拒绝覆盖已存在的权重；确认覆盖加 --force（先备份 .bak）

# 物理标定：逐点 3 次试验，dangle<=5° 且 rise>=80mm 记为成功
python scripts/calibrate_grasp_quality.py --trials 3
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
python scripts/calib_table_plane.py --selftest
python scripts/calib_camera_extrinsics.py --selftest
python scripts/calib_base_alignment.py --selftest

# 真实数据（npz 键名见各脚本 docstring）；默认只打印，--out 才落盘
python scripts/calib_table_plane.py --points real_data/calib/table.npz --out table_plane.json
python scripts/calib_camera_extrinsics.py --npz real_data/calib/cam_pts.npz --out cam_extrinsics.json
python scripts/calib_base_alignment.py --npz real_data/calib/base_world.npz --invert --out base_world.json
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

接入真实相机前先做外参标定（`scripts/calib_camera_extrinsics.py`），再把得到的
`R, t` 传给 `perception.set_extrinsics(rotation, translation)`（标定脚本会打印现成
调用示例）。未设置外参会直接报错，而不是拿仿真位姿硬算。

真实相机的 RGB-D 可直接离线跑感知与抓取预测（不连接 PyBullet）：

```powershell
python scripts/offline_infer.py --rgb frame.png --depth depth.npy --out result.json
python scripts/offline_infer.py --rgb frame.png --depth depth16.png --depth-scale 0.001 --grasp --seg-net
python scripts/offline_infer.py --rgb frame.png --depth depth.npy --camera config/camera.json --grasp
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
- 控制为位置控制，无阻抗 / 力控；安全层基于仿真接触力估算，非真机力矩传感。
- 抓取为主链开环执行（仅在失败时换点或重抓）。
- 金属色域（无鲜亮色标）下分割网络定位不可靠：金属反光与深度空洞使掩膜碎裂，
  PCA 中心沿轴偏移 35~66mm，暂不可投产。诊断结论：主要误差来自**镊子/止血钳形状混淆**
  （两者在 256×256 下轮廓差异只有环柄，镊子 22% 像素被判成止血钳）和**器械靠得近时
  粘连成一个连通域**。已通过权重融合 + 粘连拆分把镊子检出率提到 80%，剩余漏检
  需要更高输入分辨率（≥512）或真实相机数据，CAD 域随机化是下一步。
- 全部数据为合成渲染，无真实相机域数据。
- 相机默认仍是理想针孔模型；`SIM_DOMAIN_RAND=1` 可评估鲁棒性。

真机部署仍需提供：灵巧手型号与 URDF、真实器械 CAD、相机型号与手眼标定、
真机 SDK（UR RTDE / Robotiq Modbus）、临床夹持力上限、独立急停回路。

## 许可

见 `LICENSE`。本项目基于 `pybullet_ur5_robotiq` 修改。
