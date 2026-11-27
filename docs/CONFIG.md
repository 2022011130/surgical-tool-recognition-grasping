# 配置参考

本文档列出全部可配置项：环境变量、相机 JSON 字段、权重与数据路径规则。
所有开关默认值均保证“不设置时行为与默认仿真完全一致”。

## 一、运行模式与数据来源

| 变量 | 默认 | 取值 | 作用 |
|---|---|---|---|
| `TOOL_MODEL` | `b` | `b` / `a` | 器械几何档位，同时决定默认权重与标定表 |
| `GRIPPER_MODEL` | `85` | `85` / `140` | 夹爪适配器与机械臂 URDF 组合 |
| `AUTO_GRASP` | 未设 | `1` | 无头自动抓取（关闭 GUI，自动选择目标） |
| `DEMO_DIRECT` | 未设 | `1` | 强制 DIRECT 模式（无渲染窗口） |
| `TARGET_TOOL` | `scalpel` | `scalpel` / `hemostat` / `forceps` | 自动模式的目标器械 |
| `GRASP_SOURCE` | `network` | `network` / `perception` / `geometry-rule` | 抓取参数来源 |
| `SEG_SOURCE` | `color` | `color` / `net` / `net-color` | 器械识别来源 |
| `GRASP_SEED` | 未设 | 整数 | 固定器械摆放随机种子，复现单次结果 |
| `GRASP_ALLOW_CONSTRAINT` | `1` | `0` / `1` | 是否允许兜底约束救回；验收应为 `0` |
| `GRASP_RETRY_ON_DROP` | `1` | 整数 | 抬升掉落后重新感知重抓的次数（0=关闭） |
| `FORCE_CLOSE_MIN` | `0.5` | 浮点（N） | 力闭合法向力阈值；调大用于强制触发换点重试 |
| `GRASP_CLOSE_SCALE` | `1.0` | 浮点 | 最终闭合开度系数；调大用于强制触发掉落重抓 |
| `ONLINE_LEARN` | `1` | `0` / `1` | 失败样本回流（记录失败抓取供微调） |

## 二、模型与数据路径

| 变量 | 默认 | 作用 |
|---|---|---|
| `GRASP_MODEL_PATH` | `data/grasp_net/grasp_net_b.pt`（A 档为 `grasp_net.pt`） | 覆盖抓取网络权重 |
| `SEG_MODEL_PATH` | `data/seg_net/seg_net_b.pt`（A 档为 `seg_net.pt`） | 覆盖分割网络权重 |
| `CAMERA_CONFIG` | `config/camera.json`（不存在则内置默认） | 相机参数 JSON 路径 |

## 三、成像域随机化（HDRI 之外的光照 / 噪声模拟）

| 变量 | 默认 | 作用 |
|---|---|---|
| `SIM_DOMAIN_RAND` | `0` | 设为 `1` 施加深度噪声与空洞、RGB 噪声、亮度 / 对比度 / 伽马 / 色温、径向畸变、金属高光斑 |
| `SIM_DOMAIN_SEED` | `0` | 域随机化随机种子 |
| `SIM_METAL_TOOLS` | `0` | 设为 `1` 时器械改为统一金属灰（去掉鲜亮色标） |

## 四、安全约束层

设 `SAFETY_ENABLE=1` 后才生效；关闭时不检查、不打印任何日志。

| 变量 | 默认 | 作用 | 超限行为 |
|---|---|---|---|
| `SAFETY_ENABLE` | `0` | 总开关 | — |
| `SAFETY_MAX_GRIP_FORCE` | `40` | 夹持法向力上限（N） | 软限幅：停止继续闭合，抓取继续 |
| `SAFETY_MAX_CONTACT_FORCE` | `80` | 非目标接触力上限（N） | 硬停机（`FAIL_SAFETY`） |
| `SAFETY_MAX_JOINT_SPEED` | `6.0` | 关节角速度上限（rad/s） | 硬停机 |
| `SAFETY_Z_MIN` | `0.02` | 末端最低高度（m） | 硬停机 |

说明：本次抓取的目标器械接触力不计入“异常接触力”，只有非目标物体（桌面、其他器械、
夹爪自身）的接触才算异常。

## 五、仿真空间与运动参数（`SIM_*`）

### 空间与运动

| 变量 | 默认 | 单位 | 作用 |
|---|---|---|---|
| `SIM_TABLE_HEIGHT` | `0.15` | m | 桌面顶面高度 |
| `SIM_TABLE_CENTER_X` | `0.50` | m | 桌面中心 x |
| `SIM_TABLE_CENTER_Y` | `0.50` | m | 桌面中心 y |
| `SIM_TABLE_HALF` | `0.30` | m | 桌面半边长 |
| `SIM_REST_HEIGHT` | `0.020` | m | 器械托架抬升高度 |
| `SIM_REST_HALF_X` | `0.030` | m | 托架半长 |
| `SIM_REST_HALF_Y` | `0.0015` | m | 托架半宽 |
| `SIM_APPROACH_HEIGHT` | `0.55` | m | 趋近阶段目标 z |
| `SIM_LIFT_HEIGHT` | `0.45` | m | 抬升阶段目标 z |
| `SIM_GRASP_STEPS` | `150` | 步 | 下降阶段步进数 |
| `SIM_PAD_CLEARANCE` | `0.0015` | m | 指垫底面离桌面的余量 |

### 物性：夹爪手指

| 变量 | 默认 | 作用 |
|---|---|---|
| `SIM_FINGER_MASS` | `0.05` | 单指质量（kg） |
| `SIM_FINGER_LAT_FRICTION` | `10.0` | 侧向摩擦系数 |
| `SIM_FINGER_SPIN_FRICTION` | `3.0` | 自旋摩擦 |
| `SIM_FINGER_ROLL_FRICTION` | `0.001` | 滚动摩擦 |
| `SIM_FINGER_CONTACT_STIFF` | `100000` | 接触刚度 |
| `SIM_FINGER_CONTACT_DAMP` | `2000` | 接触阻尼 |

### 物性：桌面

| 变量 | 默认 | 作用 |
|---|---|---|
| `SIM_TABLE_LAT_FRICTION` | `5.0` | 侧向摩擦系数 |
| `SIM_TABLE_SPIN_FRICTION` | `2.0` | 自旋摩擦 |
| `SIM_TABLE_ROLL_FRICTION` | `0.02` | 滚动摩擦 |
| `SIM_TABLE_CONTACT_STIFF` | `100000` | 接触刚度 |
| `SIM_TABLE_CONTACT_DAMP` | `2000` | 接触阻尼 |

### 物性：器械

| 变量 | 默认 | 作用 |
|---|---|---|
| `SIM_TOOL_SPIN_FRICTION` | `1.0` | 自旋摩擦 |
| `SIM_TOOL_ROLL_FRICTION` | `0.01` | 滚动摩擦 |
| `SIM_TOOL_CONTACT_STIFF` | `50000` | 接触刚度 |
| `SIM_TOOL_CONTACT_DAMP` | `1000` | 接触阻尼 |

这些物性值主要服务 sim2real 对比：真机实测值不同时，直接改环境变量即可，无需改代码。

## 六、调试开关

| 变量 | 默认 | 作用 |
|---|---|---|
| `PERCEPTION_DEBUG` | `0` | 打印感知候选、类别与位置 |
| `DESCENT_DEBUG` | `0` | 打印下降阶段的新接触组合、高度与器械位移 |
| `CALIB_DEBUG` | `0` | 标定过程逐点打印试验细节 |

## 七、相机配置 JSON（`config/camera.json`）

优先级：`CAMERA_CONFIG` 环境变量 > `config/camera.json` > 内置默认。
所有字段可选，缺省即用内置默认。

| 字段 | 默认 | 说明 |
|---|---|---|
| `eye` | `[0.72, 0.50, 1.10]` | 相机位置（世界坐标） |
| `target` | `[0.50, 0.50, 0.15]` | 注视点（世界坐标） |
| `up` | `[0, 1, 0]` | 上方向向量 |
| `fov_y` | `55.0` | 垂直视场角（度），未给 fx/fy 时用于推焦距 |
| `width` | `640` | 图像宽度 |
| `height` | `480` | 图像高度 |
| `near` | `0.05` | 近裁剪面（m） |
| `far` | `3.0` | 远裁剪面（m） |
| `fx` / `fy` | `null` | 像素焦距；给出时优先于 `fov_y` |
| `cx` / `cy` | `null` | 主点像素坐标，缺省取图像中心 |
| `k1` / `k2` | `0.0` | 径向畸变系数；非零时离线入口会按内参去畸变 |

在线仿真路径不做去畸变；`k1/k2` 仅影响 `offline_infer.py` 对真实图像的预处理。

## 八、常用组合

```powershell
# 固定摆放、无头、只看手术刀
$env:AUTO_GRASP="1"; $env:GRASP_SEED="3"; $env:TARGET_TOOL="scalpel"; python demo_grasp.py

# 鲁棒性评估：域随机 + 金属色 + 分割网络
$env:SIM_DOMAIN_RAND="1"; $env:SIM_METAL_TOOLS="1"; $env:SEG_SOURCE="net"; python demo_grasp.py

# A 档回退
$env:TOOL_MODEL="a"; python demo_grasp.py

# 140 夹爪
$env:GRIPPER_MODEL="140"; python demo_grasp.py

# 安全层压测（末端高度）
$env:SAFETY_ENABLE="1"; $env:SAFETY_Z_MIN="2.0"; $env:AUTO_GRASP="1"; python demo_grasp.py
```
