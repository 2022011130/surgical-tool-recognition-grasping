# 文件职责说明

按当前目录结构（`core/` 库模块 + `scripts/` 独立入口 + 根目录主入口）逐文件说明。
环境变量的完整清单与默认值见 [CONFIG.md](CONFIG.md)。

## 总览

| 分组 | 文件 | 类型 | 一句话职责 |
|---|---|---|---|
| 主入口 | `demo_grasp.py` | 可执行 | 场景搭建 + 抓取全链路执行 + 验收输出 |
| 库 | `core/config.py` | 库 | 仿真空间 / 运动 / 物理参数集中配置 |
| 库 | `core/robot.py` | 库 | UR5 + 夹爪 URDF 加载与关节控制 |
| 库 | `core/grasp_api.py` | 库 | 抓取参数数据结构 + 夹爪适配器 |
| 库 | `core/perception.py` | 库 | RGB-D 感知与位姿估计 |
| 库 | `core/tool_model.py` | 库 | 器械几何 / 质量 / 配色 |
| 库 | `core/grasp_net.py` | 库 | 抓取网络定义与推理工具 |
| 库 | `core/seg_net.py` | 库 | 分割网络定义与推理工具 |
| 库 | `core/camera.py` | 库 | 相机参数加载与投影 / 去畸变 |
| 库 | `core/real_data.py` | 库 | 真实相机数据 schema（RGB-D + 掩码 + 位姿） |
| 库 | `core/safety.py` | 库 | 安全约束层（默认关闭） |
| 脚本 | `scripts/collect_grasp_data.py` | 可执行 | 采集抓取训练数据 |
| 脚本 | `scripts/collect_seg_data.py` | 可执行 | 采集分割训练数据 |
| 脚本 | `scripts/calibrate_grasp_quality.py` | 可执行 | 物理标定逐点抓取质量 |
| 脚本 | `scripts/train_grasp_net.py` | 可执行 | 训练抓取网络 |
| 脚本 | `scripts/train_seg_net.py` | 可执行 | 训练分割网络 |
| 脚本 | `scripts/eval_grasp_net.py` | 可执行 | 评估抓取网络 |
| 脚本 | `scripts/eval_seg_net.py` | 可执行 | 评估分割网络 |
| 脚本 | `scripts/online_learn.py` | 可执行 | 失败样本回流 + 增量微调 |
| 脚本 | `scripts/diag_e2e.py` | 可执行 | 端到端验收（七态统计） |
| 脚本 | `scripts/diag_safety.py` | 可执行 | 安全层验收（5 case） |
| 脚本 | `scripts/diag_deploy.py` | 可执行 | 部署场景缺检率复测 |
| 脚本 | `scripts/offline_infer.py` | 可执行 | 真实 RGB-D 离线推理 |
| 测试 | `tests/test_smoke.py` | 可执行 | 17 项冒烟测试 |

## 依赖关系

```
demo_grasp.py
  ├── core/config.py            （参数单例 CFG）
  ├── core/robot.py             （UR5Robotiq85 / 140）
  │     └── core/grasp_api.py   （夹爪适配器）
  ├── core/grasp_api.py
  ├── core/perception.py
  │     ├── core/camera.py
  │     └── core/seg_net.py     （SEG_SOURCE=net 时）
  ├── core/grasp_net.py
  ├── core/safety.py
  ├── core/real_data.py
  └── core/tool_model.py

scripts/*  →  core/*（多数）
calibrate_grasp_quality.py / collect_*.py / eval_*.py / diag_deploy.py  →  另外 import demo_grasp
tests/test_smoke.py  →  core/* + demo_grasp
```

`scripts/` 下每个文件都自带项目根 `sys.path` 注入，因此可以直接
`python scripts/xxx.py` 运行，无需先 `cd` 或设 `PYTHONPATH`。

## core/ 库模块

### core/config.py

仿真参数集中配置。`SimConfig` 为 frozen dataclass，包含两组字段：

- 空间 / 运动：桌面高度与中心、桌面半边长、托架抬升与半长宽、趋近 / 抬升高、下降步数、指垫离桌余量
- 物理：夹爪手指、桌面、器械三组摩擦与接触刚度 / 阻尼

模块级单例 `CFG = SimConfig.from_env()`，启动时读取 `SIM_*` 环境变量。
另提供 `finger_dynamics()` / `table_dynamics()` / `tool_dynamics()`，返回值可直接展开给
`p.changeDynamics(**...)`。

### core/robot.py

机械臂封装。`RobotBase` 负责 URDF 加载、关节解析与可控关节筛选；
`UR5Robotiq85` / `UR5Robotiq140` 指定 URDF 与手指 link 编号，并建立夹爪 mimic 约束；
`_make_gripper()` 按 `GRIPPER_MODEL` 返回对应夹爪适配器。

### core/grasp_api.py

- `GraspParam`：抓取参数（世界坐标 x/y/z、末端 rpy、两垫目标间距 width、来源、失败帧与次优候选）
- `Gripper`：抽象基类（开度 ↔ 关节角、夹紧 / 张开、接触侧判定、抓取约束）
- `_RobotiqBase`：两指夹爪共同逻辑与开度公式
- `Robotiq85Gripper` / `Robotiq140Gripper`：开口上限分别为 0.085 m / 0.140 m

140 的从动关节轴向与 85 相反，适配器内单独配置符号；开度公式参数由 140 URDF
几何量测反推（非真机实测），真机接入前建议重新标定。

### core/perception.py

RGB-D 感知主体：

- `capture()`：取 RGB 与线性深度（TINY_RENDERER）
- 识别来源：颜色分割（默认）或分割网络，按类别分别做连通域，避免跨器械粘连
- 每个器械输出位置、长轴 yaw、长度 / 宽度、像素掩码
- `domain_randomize()`：深度噪声与空洞、RGB 噪声、亮度 / 对比度 / 伽马 / 色温、径向畸变、金属高光斑

环境变量：`SEG_SOURCE`、`SIM_DOMAIN_RAND`、`SIM_DOMAIN_SEED`、`PERCEPTION_DEBUG`。

### core/tool_model.py

三类器械的解析几何定义与常量：

- A 档：简化单箱体
- B 档：多部件（环柄 / 弹臂 / 双钳口），质量按部件体积分配
- 配色：彩色标（默认）与统一金属灰（`SIM_METAL_TOOLS=1`）
- 提供 `tool_center_local()` / `tool_spans()` / `tool_bounds()` 等几何工具
- `tool_com_local()` / `tool_com_norm()`：按部件质量计算质心及其沿长轴归一化位置
  （均匀密度假设；目前只做离线分析，不参与抓取决策）

环境变量：`TOOL_MODEL`。

### core/real_data.py

真实相机数据格式约定，与仿真采集 npz 对齐：

- 单帧 `.npz`：`rgb` / `depth`（米制 float32）/ `mask`（0 背景、1 刀、2 钳、3 镊）/
  可选 `pose`（4×4）/ `meta`（JSON）
- `save_frame()` / `load_frame()` / `validate_frame()`：写入前校验 dtype、尺寸、类别号
- 目录建议：`data/real/<session>/<frame_id>.npz`

### core/grasp_net.py

GG-CNN 风格网络：深度图 → 质量 / 角度（cos2φ、sin2φ）/ 宽度四通道。

- `normalize_depth()` / `preprocess_depth()`：深度归一化与缩放
- `encode_targets()`：把抓取标签编码成四通道训练目标（q / cos2φ / sin2φ / width）
- `to_net_pixel()` / `to_full_pixel()`：网络分辨率与原图互转
- `image_yaw_to_world()`：图像角度转世界角度
- `infer_candidates()`：top-k 候选 + NMS；`infer()`：取质量最高的一处
- `load_model()` / `save_model()`

环境变量：`TOOL_MODEL`、`GRASP_MODEL_PATH`。

### core/seg_net.py

轻量 U-Net 分割网络：RGB-D → 逐像素类别（背景 / 手术刀 / 止血钳 / 镊子）。
提供 `preprocess()`、`infer()`、`infer_ensemble()`、`save_model()`、`load_model()`。
`infer_ensemble()` 把默认权重与金属域权重（`seg_net_b_metal.pt`）的 logits
按 6:4 融合，部署场景镊子检出率 70%→80%，金属权重文件缺失时自动退化为单权重。
权重加载带进程内缓存（`_cached_load`），重复调用不重复读盘。

环境变量：`TOOL_MODEL`、`SEG_MODEL_PATH`、`SEG_MODEL_PATH_METAL`。

### core/camera.py

相机参数加载，优先级：`CAMERA_CONFIG` 环境变量 → `config/camera.json` → 内置默认
（与仿真原硬编码一致）。提供 `focal()`、`intrinsics()`、`undistort()`。

### core/safety.py

安全约束层，默认全部关闭且零日志开销：

| 检查 | 默认阈值 | 超限行为 |
|---|---|---|
| 夹持法向力 | 40 N | 软限幅：停止继续闭合，抓取继续 |
| 非目标接触力 | 80 N | 硬停机，抛 `SafetyStop` |
| 关节角速度 | 6.0 rad/s | 硬停机 |
| 末端高度 | 0.02 m | 硬停机 |

## 主入口 demo_grasp.py

单文件包含：场景搭建（桌面 / 托架 / 三类器械随机摆放）、GUI 交互（tkinter，可选）、
自动模式、完整抓取执行、验收标签输出。

抓取流程：感知 → 抓取网络预测 → IK 趋近 → 分段下降（中途对中）→ 闭合 → 力闭合判定
→ 抬升 → 掉落检测 → 输出 `[验收结果]`。

两层重试：闭合失败换 top-3 次优候选点；抬升掉落后重新感知重抓。

主要环境变量：`TOOL_MODEL`、`GRIPPER_MODEL`、`SEG_SOURCE`（经 perception）、
`GRASP_SOURCE`、`AUTO_GRASP`、`TARGET_TOOL`、`GRASP_SEED`、`GRASP_ALLOW_CONSTRAINT`、
`GRASP_RETRY_ON_DROP`、`FORCE_CLOSE_MIN`、`GRASP_CLOSE_SCALE`、`SIM_METAL_TOOLS`、
`ONLINE_LEARN`、`DESCENT_DEBUG`、`DEMO_DIRECT`。

## scripts/ 独立入口

### collect_grasp_data.py

随机摆放器械，渲染深度图，按物理标定质量表生成可行抓取点与标签，写入
`data/grasp_net_region_b/`。

`--scenes`（默认 300）、`--seed`、`--out`

### collect_seg_data.py

随机配色 / 域随机化下渲染 RGB-D，投影器械掩码得到逐像素类别，写入 `data/seg_net_b/`。

`--scenes`（默认 400）、`--seed`、`--start`、`--demo`、`--metal-tools`、`--out`

### calibrate_grasp_quality.py

对每个候选抓取点做多次物理试验，判据：抬升后悬垂角 ≤ 5° 且上升 ≥ 80 mm 记为成功。
输出 `data/grasp_quality_calib_<档位>.json`。

`--tools`、`--trials`（默认 3）、`--stride`、`--out`、`--force`
（输出已存在时默认拒绝覆盖；`--force` 会先备份 `.bak`）

### train_grasp_net.py

CPU 训练抓取网络，数据集来自 `collect_grasp_data.py` 输出。
`--data`、`--epochs`（默认 40）、`--batch`、`--lr`、`--out`、`--force`（覆盖已存在权重，先备份 `.bak`）

### train_seg_net.py

CPU 训练分割网络，Dice + 类别加权交叉熵。
`--data`、`--epochs`（默认 30）、`--batch`、`--lr`、`--extra`（域自适应合并数据）、`--init`、`--out`、`--force`（覆盖已存在权重，先备份 `.bak`）

### eval_grasp_net.py

在随机新场景中评估抓取网络：预测点 vs 物理标定质量表。
`--scenes`（默认 30）、`--seed`、`--model`

### eval_seg_net.py

在随机新场景中评估分割：IoU / 位置误差。
`--scenes`（默认 20）、`--seed`、`--source`（`net` / `color`）、`--metal-tools`

### online_learn.py

失败样本回流：`--list` 查看缓冲，`--fine-tune` 用缓冲样本微调抓取网络。
`--epochs`（默认 8）、`--lr`、`--model`、`--out`

### diag_e2e.py

端到端验收。对每类器械启动独立 `demo_grasp` 子进程，解析 `[验收结果]` 标签并做七态统计。

`--source`、`--tools`、`--repeat`、`--pure-only`、`--timeout`、`--seed-base`、`--json`

`--pure-only` 时只有 `PURE_PHYSICAL` 计入通过（等价 `GRASP_ALLOW_CONSTRAINT=0`）。
`--seed-base N` 下第 i 次使用 `GRASP_SEED = N + i - 1`，便于复现。

### diag_safety.py

安全层验收，5 个独立 case：默认放行 / 末端高度 / 关节速度 / 异常接触力 / 夹持力软限幅。
每个 case 先清空全部 `SAFETY_*` 再注入目标阈值，避免环境变量残留。

`--tool`、`--timeout`

异常接触力 case 固定 `GRASP_SEED=3`，保证每次都撞到桌面（否则随机摆放会导致偶发不触发）。

### diag_deploy.py

固定 demo 配色与机械臂姿态，复测部署场景下的器械缺检率。

`--scenes`（默认 20）、`--seed`

### offline_infer.py

不连接 PyBullet，直接读本地 RGB-D 输出器械检测与（可选）抓取点 JSON。
是接真机前的主要验证入口。

`--rgb`、`--depth`、`--out`（必填）；`--depth-scale`、`--camera`、`--grasp`、`--seg-net`

## tests/test_smoke.py

标准库 `unittest`，17 项，约 0.1 秒，不跑完整抓取：

- 标定表样本合法性
- 相机焦距与 fov 一致性、投影 / 反投影往返
- 抓取网络输入形状、输出通道范围、top-k 候选降序
- 夹爪开度单调性与往返
- 器械几何契约（尺寸为正、中心有限）
- 安全层默认放行 + 三项单项超限

## 资源与数据

| 路径 | 内容 |
|---|---|
| `data/grasp_net/` | 抓取网络权重（`grasp_net_b.pt` 默认、`grasp_net.pt` A 档回退） |
| `data/seg_net/` | 分割网络权重（`seg_net_b.pt` 默认、`seg_net_b_metal.pt` 金属域实验、`seg_net.pt` A 档） |
| `data/grasp_net_region_b/` | B 档抓取训练数据（300 场景） |
| `data/seg_net_b/` | B 档分割训练数据（600 场景） |
| `data/seg_net_b_metal/` | 金属色 + 域随机分割数据（400 场景，实验用） |
| `data/grasp_quality_calib_a.json` / `_b.json` | 物理标定质量表 |
| `data/fail_buffer/` | 失败样本缓冲（在线学习用） |
| `config/camera.json` | 相机参数 |
| `urdf/` | UR5、Robotiq85、Robotiq140 及其组合 URDF |
| `meshes/` | 对应 mesh 资源 |
| `archive/` | 历史脚本与旧产物，不参与主链路 |
