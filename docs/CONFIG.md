# 配置参考

# 配置与环境变量

本文档列出可配置项：环境变量、相机 JSON 字段、权重与数据路径规则。
所有开关默认值均保证“不设置时行为与默认仿真完全一致”。

## 一、运行模式与数据来源

| 变量 | 默认 | 取值 | 作用 |
|---|---|---|---|
| `TOOL_MODEL` | `b` | `b` / `a` | 器械几何档位，同时决定默认权重与标定表 |
| `GRIPPER_MODEL` | `85` | `85` / `140` | 夹爪适配器与机械臂 URDF 组合 |
| `AUTO_GRASP` | 未设 | `1` | 无头自动抓取（关闭 GUI，自动选择目标） |
| `DEMO_DIRECT` | 未设 | `1` | 强制 DIRECT 模式（无渲染窗口） |
| `TARGET_TOOL` | `scalpel` | `scalpel` / `hemostat` / `forceps` | 自动模式的目标器械 |
| `GRASP_SOURCE` | `network` | `network` / `perception` / `geometry-rule` / `pose6d` | 抓取参数来源；`pose6d` 要求感知结果含 `pose`（T_world_tool）与可选 `pose_cov`，倾斜或不确定性超限会拒抓 |
| `SEG_SOURCE` | 仿真 `color`；`ARM_BACKEND=real` 时 `net` | `color` / `net` / `net-color` / `open-vocab` | 器械识别来源；`open-vocab` 用自然语言指代定位，后端不可用时按运行模式回退 `net`/`color` |
| `GRASP_SEED` | 未设 | 整数 | 固定器械摆放随机种子，复现单次结果 |
| `DEMO_GUI` | 未设 | `1` | `AUTO_GRASP=1` 时仍保留 GUI 渲染；默认自动模式走 DIRECT 无头 |
| `REAL_CAMERA` | 未设 | `1` | 真机视觉改读 RealSense（`ARM_BACKEND=real` 时使用）；不设则真机路径仍用仿真渲染，结果不可用于真机 |
| `RECORD_EVERY` | `6` | 整数 | `scripts/sim/record_grasps.py` 每 N 次抓取录制一幕示教数据 |
| `SPAWN_REACH_GUARD` | `1` | `0` / `1` | 摆放可达性守卫：随机摆放时预检抓取点正上方趋近位（`APPROACH_HEIGHT` + 抓取朝向，含翻转）能否解 IK，不可达则重采样。关掉会退回旧行为，远端摆放可能因工作空间限制直接失败 |
| `SPAWN_REACH_MAX_TRIES` | `80` | 整数 | 单个器械的可达性重采样次数上限；用尽仍不可达时打印警告并沿用最后候选 |
| `GRASP_ALLOW_CONSTRAINT` | `1` | `0` / `1` | 是否允许兜底约束救回；验收应为 `0` |
| `GRASP_REVIEW_ENABLE` | 未设 | 逗号分隔类 key | **仅启用评审**：临时把 `config/tools.json` 里 `enabled=false` 的类（如 `scissors`）纳入仿真摆放与颜色分割，不写回配置、不改变分割网络类别维度。跑完即失效 |
| `GRASP_TRACE_CSV` | 未设 | 文件路径 | 失败根因时序采集：逐拍写垫间距、垫/器械中心、相对漂移、左右接触力、器械速度到 CSV（关闭时零开销） |
| `GRASP_RETRY_ON_DROP` | `1` | 整数 | 抬升掉落后重新感知重抓的次数（0=关闭） |
| `FORCE_CLOSE_MIN` | `0.5` | 浮点（N） | 力闭合法向力阈值；调大用于强制触发换点重试 |
| `FORCE_TARGET_N` | `6` | 浮点（N） | 力控闭合目标夹持力；达到目标即停止夹紧，并在抬升/保持阶段维持该力。`0`=关闭力控、按原几何轨迹闭合（过度闭合会挤飞轻质扁平器械，如手术刀） |
| `FORCE_TARGET_MAX_N` | `0` | 浮点（N） | 滑移时允许上调的夹持力上限；`0`=自动取 目标×1.5 与 目标+5N 的较大值 |
| `FORCE_TARGET_FORCEPS_N` | `0` | 浮点（N） | **forceps 专属**力控目标夹持力（覆盖全局 `FORCE_TARGET_N`）。`0`=关闭力控（默认）：2026-11-29 实测 perception seeds 1–20 与 network 规则链路 seeds 0–19 均 20/20；设 `12` 会在 forceps seed14 提前停止闭合、单侧接触后打滑（19/20）。保留 env 用于复现旧实验 |
| `HEIGHT_ALIGN` | `1` | `0` / `1` | 下降末端闭环高度对齐（本轮新增）：用实测垫中心补回低位 IK 的数 mm 高度残差，避免垫片偏高夹到器械上缘（seed201 手术刀顶滑）。`0`=关闭对照。perception 源 + `PERCEPTION_LEGACY_TOOLS` 器械自动跳过 |
| `ALONG_AXIS_GUARD` | `1` | `0` / `1` | 夹持点沿轴偏差守卫（本轮新增）：闭合后若抓取点沿工具长轴偏离中线超死区，则把抓取点拉回中线再抬升。`0`=关闭对照。perception 源 + `PERCEPTION_LEGACY_TOOLS` 器械自动跳过 |
| `ALONG_AXIS_GUARD_MM` | `15` | 浮点（mm） | rule 管线守卫死区；沿轴偏差 > 此值才修正。rule 力控容忍 10–15mm 偏置，留偏置抓薄臂更稳 |
| `ALONG_AXIS_GUARD_MM_BC` | `10` | 浮点（mm） | BC rollout 守卫死区；BC 对位精度低，取更敏感的 10mm（仅对 `ALONG_AXIS_GUARD_BC_TOOLS` 中的器械生效） |
| `ALONG_AXIS_GUARD_MAX_MM` | `50` | 浮点（mm） | 守卫修正上限；偏差 > 此值跳过（避免硬拽大偏移到几何中心导致抬升滑脱） |
| `ALONG_AXIS_GUARD_BC_TOOLS` | `forceps,scalpel` | 逗号分隔器械 key | BC 沿轴补正生效的器械白名单。forceps/scalpel 拉回杆身中线稳；hemostat 中心落环/枢轴、拉回反失稳，故排除 |
| `PERCEPTION_LEGACY_TOOLS` | `hemostat` | 逗号分隔器械 key | perception 源下跳过仿真真值启发式（沿轴守卫 / 高度对齐 / 力控闭合）的器械白名单。perception 的掩码质心已是可夹持实体位置，对带环/枢轴的 hemostat 再回拉 AABB 中心会落到环孔；实测 perception hemostat 13/20 → 19/20。network/规则链路不受影响（该链路关力控会掉到 16/20）。设为空串可关闭此特例做对照 |
| `POLICY_STALL_GUARD` | `1` | `0` / `1` | BC rollout 闭合距离门 + 停滞兜底总开关（本轮新增）。`0`=关闭对照 |
| `POLICY_STALL_GUARD_BC_TOOLS` | `forceps,scalpel` | 逗号分隔器械 key | T3 守卫生效的器械白名单。forceps/scalpel 策略常停在目标上方/残差大，兜底能救回；hemostat 策略能自行收敛到位，兜底反而拽偏（seed15），故排除。hemostat 的 BC 守卫（T2+T3）整体关闭 |
| `POLICY_CLOSE_MAX_DIST_MM` | `30` | 浮点（mm） | BC 闭合 xy 门限（垫中心→目标）；xy 超过则抑制闭合，防半空闭合抓空 |
| `POLICY_CLOSE_Z_TOL_MM` | `6` | 浮点（mm） | BC 闭合 z 门限；垫高于目标超此值不闭合（防止"xy 近、z 偏高"骗过单 3D 距离门） |
| `POLICY_FINE_XY_TOL_MM` | `4` | 浮点（mm） | BC 精定位 xy 门限；到位后 xy 仍超此值触发兜底下降 |
| `POLICY_STALL_STEPS` | `150` | 整数 | BC 停滞步数阈值（`\|dq\|≈0` 且 xy 仍远）；达到则兜底下降 |
| `POLICY_CLOSE_GRACE_STEPS` | `80` | 整数 | BC 到位后仍未闭合的宽限步数；超时强制闭合 |
| `PERCEPTION_LEN_GUARD` | `1` | `0` / `1` | 感知长度可信门（本轮新增）：感知长度偏短标 `FAIL_LENGTH_ABNORMAL`，供抓取层换候选/沿长轴补正。`0`=关闭对照 |
| `PERCEPTION_LEN_MIN_RATIO` | `0.72` | 浮点 | 长度门阈值系数；感知长度 < 系数×期望长度即标异常（forceps 阈值约 101mm） |
| `PERCEPTION_TRUNC_RECOVER` | `0` | `0` / `1` | 感知掩码单侧截断恢复（**实验，默认关闭**）。forceps 细尖端被分割截断时按"缺失长×增益"沿长轴回补抓取点（方向=远离网络原始候选）。2026-11-29 A/B 为净负（seed1 未修好、seed3/14 由 PASS→FAIL），故默认 OFF；设 `1` 复现实验。详见 `docs/forceps_fix/spec.md` 第 7 节 |
| `PERCEPTION_TRUNC_RECOVER_TOOLS` | `forceps` | 逗号分隔器械 key | 截断恢复生效的器械白名单（默认仅 forceps） |
| `PERCEPTION_TRUNC_MIN_MISS_MM` | `15` | 浮点（mm） | 触发恢复的最小缺失长度（期望感知长 − 实测感知长） |
| `PERCEPTION_TRUNC_MAX_SHIFT_MM` | `45` | 浮点（mm） | 回补位移上限 |
| `PERCEPTION_TRUNC_NETPICK_DEADBAND_MM` | `5` | 浮点（mm） | 原始网络候选沿长轴偏距小于此值（≈居中）则方向不可信、不触发恢复 |
| `PERCEPTION_TRUNC_GAIN` | `1.3` | 浮点 | 回补幅度 = 缺失长 × 增益。forceps 手柄密度远大于被切细尖端，质心漂移 > 缺失/2（实测 36mm 缺失→47mm 漂移） |
| `GRASP_CONDITION` | 未设 | 文本 | 无头/键盘抓取的默认语言条件，如 `抓中部并轻轻夹`、`避开刀尖` |
| `GRASP_LIGHT_FORCE_N` | `8` | 浮点（N） | 指令“轻夹/别太紧”对应的目标夹持力 |
| `GRASP_STRONG_FORCE_N` | `20` | 浮点（N） | 指令“夹紧/夹牢/别掉”对应的目标夹持力 |
| `GRASP_CLOSE_SCALE` | `1.0` | 浮点 | 最终闭合开度系数；调大用于强制触发掉落重抓 |
| `ONLINE_LEARN` | `1` | `0` / `1` | 失败样本回流（记录失败抓取供微调） |
| `OPEN_VOCAB_BACKEND` | `rule` | `rule` / `clip` / `gdino` | 开放词汇定位后端；`rule` 零依赖默认可用，`clip`/`gdino` 需对应依赖与权重，不可用时回退 |
| `OPEN_VOCAB_MIN_SCORE` | `0.15` | 浮点 | 开放词汇候选最低分，低于此值丢弃 |
| `OPEN_VOCAB_PIXEL_ROI` | 未设（全图） | `x0,y0,x1,y1` | GDINO 全图像素检测窗口，右下坐标不含在窗口内；窗口外候选不参与识别 |
| `OPEN_VOCAB_FINE_MASK` | `box` | `box` / `metal` | GDINO 掩码来源；`metal` 在检测框内提取金属精细轮廓，提取失败时丢弃候选，不用矩形框替代 |
| `DEMO_RECORD` | `0` | `0` / `1` | 设为 `1` 时每次抓取自动录一幕示教数据（默认关闭，行为不变） |
| `DEMO_RECORD_DIR` | `data/demos` | 路径 | 示教数据输出目录 |
| `DEMO_RECORD_ALL` | `0` | `0` / `1` | 设为 `1` 时失败幕也保存（默认只存成功幕） |
| `POLICY_SOURCE` | `rule` | `rule` / `bc` | 策略来源；`bc` 加载 `POLICY_PATH` 的行为克隆权重 |
| `POLICY_PATH` | 未设 | 路径 | 学习策略权重路径（`train_bc.py` 的输出） |
| `POLICY_ROLLOUT` | `0` | `0` / `1` | 设为 `1` 时不走规则抓取，而是用学习策略闭环执行一次抓取并退出（配合 `POLICY_SOURCE=bc`） |
| `POLICY_ROLLOUT_STEPS` | `1800` | 整数 | 策略 rollout 的最大步数 |
| `POLICY_DQ_SNAP` | `0.02` | 浮点（rad） | 单步关节增量 ≤ 此值时用 hold_step 精细闭合；介于该值与 `POLICY_MOVE_DQ` 之间用 snap_joints |
| `POLICY_MOVE_DQ` | `0.30` | 浮点（rad） | 单步增量超过此值时用 move_joints 插值过渡（与专家录制原语一致） |
| `POLICY_MOVE_INTERP` | `30` | 整数 | move_joints 过渡的插值步数（rollout 加速用） |
| `POLICY_MOVE_SETTLE` | `5` | 整数 | move_joints 过渡后的稳定步数 |
| `POLICY_MAX_DQ` | `0` | 浮点（rad） | 可选单步限幅，`0` 表示关闭；真机建议设 0.1~0.2 |
| `POLICY_GRIP_GATE` | `0` | 浮点（米） | `>0` 时 EE 离抓取点距离大于该值就强制保持张开，避免策略过早闭合；`0` 关闭 |
| `POLICY_LOG_EVERY` | `200` | 整数 | rollout 过程日志打印间隔（步） |
| `POLICY_TASK_DPOS_MAX` | 自动（`max(0.005, 1.5×dpos_p95)`） | 浮点（米） | 任务空间策略单步位移上限（对预测 dpos 做范数裁剪）；权重记录了 `task_dpos_p95` 时自动取 1.5 倍（stride=10 约 70mm），`0`=不限幅 |
| `POLICY_TASK_STEPS_PER_ACTION` | 自动（权重记录的 `action_stride`，无则 8） | 整数 | 任务空间动作「预测一次、保持执行」的 tick 数；建议与训练动作跨度一致 |
| `POLICY_TASK_FIX_ORIENT` | `1` | `0` / `1` | `1`=保持当前末端朝向只动位置（IK 更稳）；`0`=按预测 dyaw 绕 Z 旋转 |
| `POLICY_GRASP_CLOSE_P` | `0.85` | 0~1 | 混合抓取相位策略：夹爪二分类闭合阈值；概率 ≥ 此值（或已到策略路点且 ≥ 阈值−0.15）即开始闭合 |
| `POLICY_GRASP_DPOS_MAX` | 自动（`max(0.02, 1.5×pose_p95)`） | 浮点（米） | 抓取相位绝对路点相对当前 EE 的单步位移上限（权重记录 `pose_p95` 时自动取 1.5 倍） |
| `POLICY_GRASP_IK_TOL` | `0.002` | 浮点（米） | 抓取相位 IK 位置残差容差。必须远小于规则的 10mm，否则几毫米的路点会被 IK 判为"已到位"而原地不动 |
| `POLICY_GRASP_ORN_TOL_DEG` | `1.0` | 浮点（度） | 抓取相位下降段姿态容差；收紧到 1° 是为了让夹爪垫中心相对 EE 的偏移与示教一致（5° 时偏移可差 8~13mm） |
| `POLICY_GRASP_LIFT_INTERP` | `20` | 整数 | 闭合后抬升每个路点的关节插值步数（配合 `hold_step`，不能用 `move_joints` 的夹爪 reset） |
| `POLICY_GRASP_EE_DZ` | `0.0` | 浮点（米） | 下降段目标整体下压量；用于微调闭合高度，默认不偏移 |
| `POLICY_DEBUG` | 未设 | `0` / `1` | 打印任务空间 rollout 的 dpos/EE 调试信息，以及混合模式闭合触发/闭合后的垫片-器械对位（默认关闭） |
| `POLICY_DEBUG_EVERY` | `100` | 整数 | `POLICY_DEBUG=1` 时的打印间隔（步） |
| `PERCEPTION_QUERY` | 未设 | 文本 | 感知时附带自然语言查询（走开放词汇），如 `那个带环的钳子` |
| `PERCEPTION_Z_RANGE` | 自动 | `最小,最大`（m） | 工具上表面有效高度区间；未设时优先取标定结果里的桌面高度，再回退 `0.160,0.300` |
| `PERCEPTION_NO_SHAFT_SHIFT` | 未设 | `1` | 关闭"掩码质心→均匀钳杆中点"的沿轴补正，抓取点直接用质心 |
| `PERCEPTION_HEMOSTAT_DOUBLE_SHAFT` | 未设 | `1` | 止血钳按真实双杆宽度选择最长连续杆段中点，避开宽指环；找不到双杆段时拒绝抓取，不退回环柄质心 |
| `PERCEPTION_CENTROID_DIAG` | 未设 | `1` | 打印质心偏差分解与沿长轴局部宽度扫描（只诊断、不参与决策） |
| `BC_FORCEPS_FIX_TOOLS` | `forceps` | 逗号分隔器械 key | `BC_FORCE_CLOSE_STOP` / `BC_MISS_RETRY` 生效的器械白名单 |
| `BC_FORCE_CLOSE_STOP` | `0` | `0` / `1` | BC 闭合改为"检测到接触即停"（残差 + 位移双条件）。**实验，默认关闭**：与 `BC_REACTIVE_T2` / `BC_MISS_RETRY` 同开时 seed1 修好但 seed14 回退，详见 `docs/forceps_fix/spec.md` 第 8 节 |
| `BC_REACTIVE_T2` | `0` | `0` / `1` | BC 下降段改为响应式 T2（先尝试下降，策略停滞再沿轴拉回）。**实验，默认关闭**，原因同上 |
| `BC_MISS_RETRY` | `0` | `0` / `1` | BC 抓空（指垫越过目标仍未接触）时拉回重闭合。**实验，默认关闭**，原因同上 |
| `BC_FORCE_LIFT_MM` | `120` | 浮点（mm） | 力控闭合成立后，绕开策略的确定性垂直抬升高度 |
| `BC_FORCE_LIFT_STEPS` | `120` | 整数 | 上述确定性抬升的步数 |
| `BC_RETRY_LIFT_MM` | `30` | 浮点（mm） | 抓空重试前拉回的高度 |
| `BC_RETRY_LIFT_STEPS` | `40` | 整数 | 抓空重试拉回阶段的步数 |
| `SLIP_DRIFT_TOL` | `0.010` | 浮点（m） | 抬升判定滑移的水平位移阈值 |
| `SLIP_ANGLE_TOL_DEG` | `15` | 浮点（度） | 抬升判定滑移的姿态变化阈值 |

## 二、模型与数据路径

| 变量 | 默认 | 作用 |
|---|---|---|
| `GRASP_MODEL_PATH` | `data/grasp_net/grasp_net_b.pt`（A 档为 `grasp_net.pt`） | 覆盖抓取网络权重 |
| `SEG_MODEL_PATH` | `data/seg_net/seg_net_b.pt`（A 档为 `seg_net.pt`） | 覆盖分割网络权重 |
| `SEG_MODEL_PATH_METAL` | `data/seg_net/seg_net_b_metal.pt` | 金属域分割权重（ensemble 第二路，只参与加权融合） |
| `CAMERA_CONFIG` | `config/camera.json`（不存在则内置默认） | 相机参数 JSON 路径 |
| `GRASP_NET_COND` | `0` | 设为 `1` 时抓取网络启用语言 embedding 条件分支；旧权重用 `strict=False` 加载，零初始化下输出不变，需用条件数据重训后才生效 |
| `OPEN_VOCAB_CLIP_MODEL` | `ViT-B-32` | CLIP 模型名（`OPEN_VOCAB_BACKEND=clip`） |
| `OPEN_VOCAB_CLIP_WEIGHTS` | `openai` | CLIP 预训练权重名或本地路径 |
| `OPEN_VOCAB_GDINO_MODEL` | 本地 `data/models/grounding-dino-tiny`（存在时），否则 `IDEA-Research/grounding-dino-tiny` | Grounding DINO 模型路径/模型名（`OPEN_VOCAB_BACKEND=gdino`）；本地权重齐全时无需联网 |
| `HF_ENDPOINT` | 官方 Hub | 设为 `https://hf-mirror.com` 可加速/绕过网络问题下载 CLIP / Grounding DINO 权重 |

## 三、语音与腕部微调（默认关闭）

| 变量 | 默认 | 作用 |
|---|---|---|
| `SPEECH_ENABLE` | `0` | `1` 启用输入窗口的本地语音按钮；缺依赖/麦克风/本地模型时只报告不可用，不影响文本 |
| `SPEECH_MODEL` | `small` | faster-whisper 本地模型名或路径；只读本地文件，不自动下载 |
| `SPEECH_DEVICE` | `cpu` | faster-whisper 推理设备 |
| `SPEECH_LANGUAGE` | `zh` | 语音识别语言 |
| `SPEECH_SECONDS` | `4` | 单次录音时长（秒） |
| `WRIST_REFINE_ENABLE` | `0` | `1` 启用下降中点腕部偏移修正；必须提供 `WRIST_TARGET_PROVIDER(tool_type)`，观测失败即中止 |
| `WRIST_REFINE_THRESHOLD_M` | `0.003` | 腕部观测与计划点的 XY 偏差死区；未超过不修正 |
| `WRIST_REFINE_MAX_M` | `0.015` | 单次腕部 XY 修正限幅 |

文本与语音同时给出不同器械目标时要求确认，不执行；一致时采用文本命令。

## 四、成像域随机化（HDRI 之外的光照 / 噪声模拟）

| 变量 | 默认 | 作用 |
|---|---|---|
| `SIM_DOMAIN_RAND` | `0` | 设为 `1` 施加深度噪声与空洞、RGB 噪声、亮度 / 对比度 / 伽马 / 色温、径向畸变、金属高光斑 |
| `SIM_DOMAIN_SEED` | `0` | 域随机化随机种子 |
| `SIM_METAL_TOOLS` | `0` | 设为 `1` 时器械改为统一金属灰（去掉鲜亮色标） |
| `SIM_PLACE` | 未设 | 设为 `1` 时抓取成功后在仿真里继续搬运到放置区、松爪并输出 `[放置结果] PASS_PLACE/FAIL_PLACE_*`（仅仿真） |
| `SIM_PLACE_RADIUS` | `0.055` | 放置成功判据：器械中心与放置区中心的最大 xy 误差（m） |
| `SIM_PLACE_TOOL_CLEAR` | `0.16` | 选放置区时与其它器械中心的最小净空（m） |
| `SIM_PLACE_GRID_STEP` | `0.02` | 放置区候选网格步长（m）；候选为全桌边缘内缩 2cm 的网格 |
| `SIM_PLACE_EDGE_MARGIN` | `0.02` | 放置候选点离桌面边界的最小距离（m） |
| `SIM_PLACE_DEBUG` | 未设 | 设为 `1` 时打印放置选点、对齐残差、抬离拖动等诊断行 |

## 五、安全约束层

设 `SAFETY_ENABLE=1` 后才生效；关闭时不检查、不打印任何日志。

| 变量 | 默认 | 作用 | 超限行为 |
|---|---|---|---|
| `SAFETY_ENABLE` | `0` | 总开关 | — |
| `SAFETY_MAX_GRIP_FORCE` | `40` | 夹持法向力上限（N） | 软限幅：停止继续闭合，抓取继续 |
| `SAFETY_MAX_CONTACT_FORCE` | `80` | 非目标接触力上限（N） | 硬停机（`FAIL_SAFETY`） |
| `SAFETY_MAX_JOINT_SPEED` | `6.0` | 关节角速度上限（rad/s） | 硬停机 |
| `SAFETY_Z_MIN` | `0.02` | 末端最低高度（m） | 硬停机 |
| `SAFETY_MAX_FT_FORCE` | `60` | F/T 合力上限（N） | 硬停机（`FAIL_SAFETY`） |
| `SAFETY_MAX_FT_TORQUE` | `10` | F/T 合力矩上限（N·m） | 硬停机（`FAIL_SAFETY`） |
| `SAFETY_COLLISION_CLEARANCE` | `0.001` | 非目标器械包围盒碰撞预检余量（m）；目标器械自动排除 | 硬停机 |

说明：本次抓取的目标器械接触力不计入“异常接触力”；桌面、墙壁和其他器械等
外部接触会保留并参与判定。机械臂自身 link 间接触被排除，不能与外部碰撞混算。

## 六、仿真空间与运动参数（`SIM_*`）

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
| `SIM_DRAPE_RGB` | `0.10,0.52,0.70` | 0~1 | 手术单颜色（亮青蓝，与现场一致；逗号分隔 r,g,b） |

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

## 七、调试开关

| 变量 | 默认 | 作用 |
|---|---|---|
| `PERCEPTION_DEBUG` | `0` | 打印感知候选、类别与位置 |
| `DESCENT_DEBUG` | `0` | 打印下降阶段的新接触组合、高度与器械位移 |
| `CALIB_DEBUG` | `0` | 标定过程逐点打印试验细节 |

## 八、相机配置 JSON（`config/camera.json`）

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

## 九、常用组合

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

## 十、PiPER / RealSense 真机配置

这些配置只影响真机或实时相机路径；默认仿真不需要连接硬件。真机证据与现场缺口见
[PiPER 真机总账](real-robot/piper_real_robot_handoff.md)。

| 变量 | 默认 | 作用与安全边界 |
|---|---|---|
| `ARM_BACKEND` | `sim` | `real` 启用 PiPER 真机后端；同时要求 `ROBOT_MODEL=piper` 与显式真机守卫 |
| `ROBOT_MODEL` | `ur5` | `piper` 加载 PiPER 模型、夹爪与相应运动参数 |
| `REAL_GRASP_ENABLE` | 未设 | 必须为 `1` 才允许构造真机后端；只是代码守卫，不代表现场动作已获授权 |
| `REAL_CAMERA_SERIAL` | 未设 | 按 RealSense SN 选择相机；未设时回退 `REAL_SERIAL`。**多台相机同时接入且两者都未设时直接报错**（避免选到未标定的那台） |
| `ARM_UA_EXE` | `~/Desktop/ArmRobotUA_V1.6.3.260828_release.exe` | `monitor_app.py --arm-app` 嵌入的 ArmRobotUA 官方软件路径；换机器或版本时用它覆盖，不再写死个人路径 |
| `ALLOW_UNCALIBRATED` | 未设 | 仅应急：设为 `1` 允许标定未通过时仍进入真机模式（默认 fail-closed 拒绝驱动）；会打印警告，不建议常规使用 |
| `PIPER_CHANNEL` | `0` | CAN 适配器通道号；多网卡/虚拟 CAN 时覆盖默认 |
| `PIPER_CAN_CHANNEL` | `0` | 传给 PiPER CAN 驱动的通道标识；多机械臂时显式绑定适配器与通道，例如 `002B004A4648570220393831:0`，避免打开错误总线 |
| `REAL_ARM_SPEED_DEG_S` | `5.0` | 真机关节插值速度上限（°/s）；现场首次抓取使用低速值，不改变仿真速度 |
| `REAL_SERIAL` | 未设 | RealSense 相机 SN（与 `REAL_CAMERA_SERIAL` 等价，`healthcheck.py` 用它）；两者都未设且多相机时报错 |
| `REAL_TOOL_TRACKER` | `vision` | 真机成功判定：`vision` 用相机重识别器械位姿确认是否抬起；`0` 关闭后结果只能输出 UNVERIFIED |
| `PIPER_TOUCH_TORQUE_NM` | `0.30` | 真机力闭合的接触扭矩阈值，来源于空载标定 |
| `PIPER_TORQUE_LIMIT_NM` | `0.65` | 真机夹爪扭矩上限 |
| `PIPER_GRASP_EFFORT_NM` | `0.50` | 真机抓取下压力矩/努力值；现场未做真实器械抓取验收 |
| `PIPER_SETTLE_STABLE` | `3` | 运动到位连续稳定计数：每帧判读关节误差 < `SETTLE_TOL_DEG` 的持续帧数，防单次 CAN 反馈抖动误判 |
| `VALIDATE_GRIPPER` | 非 `1` 即跳过 | 自检中设为 `1` 会执行夹爪全开全闭；`launch/start_setup_check.bat` 显式固定为 `0` |
| `PIPER_HOME_GRIPPER_MM` | 未设 | `piper_home.py` 默认不动夹爪；设置后会发送对应开度，归位工具本身需单独授权 |
| `PIPER_HOME_YES` | 未设 | 设为 `1` 时归位脚本跳过交互确认（等价 `--yes`）；无人值守使用前须确认现场安全 |
| `PIPER_FEEDBACK_JUMP_DEG` | `5.0` | 反馈关节角单步跳变告警阈值（度），超过视为通信/反馈异常 |
| `PIPER_FEEDBACK_JUMP_MM` | `10.0` | 反馈夹爪开度单步跳变告警阈值（mm） |
| `GRASP_JSON_LOG` | 未设 | 设为 `1` 记录阶段级 JSONL 日志，不改变控制逻辑 |
| `BROADCAST_STATE` | `1` | 真机模式运行时广播器开关：`0` 关闭；广播器推送关节/夹爪/相机/识别到 WebSocket（默认 8765），供 dashboard/小程序订阅 |
| `BROADCAST_PORT` | `8765` | WebSocket 广播端口（同时 `pip install websockets` 为运行时依赖） |
| `BROADCAST_STATE_HZ` | `5` | 驱动层状态推送频率（Hz） |
| `BROADCAST_CAMERA_HZ` | `3` | RealSense 相机帧推送频率（Hz）；内部 JPEG 降采样到 320×240 / quality 60 |
| `BROADCAST_JPEG_QUALITY` | `60` | 广播 JPEG 质量（1~100） |
| `BROADCAST_CAMERA_MAX_W` | `320` | 广播 JPEG 最大宽度（像素） |
| `BROADCAST_CAMERA_MAX_H` | `240` | 广播 JPEG 最大高度（像素） |
| `BROADCAST_PERCEPTION_HZ` | `2` | 识别结果推送频率（Hz），独立限流 |
| `REAL_PERCEIVED_JSON` | 未设 | 真机视觉预置：指向 `measure_tools_dark.py` 输出的 `measured_tools.json`，用外部量测位姿替代在线识别（画面偏暗/偏绿导致整帧丢检时的可靠性兜底）。设置后仍走完整 IK/下降/力闭合链路 |
| `REAL_PLACE_POINTS_JSON` | 未设 | 真机放置点 JSON（基座系、单位 m），如 `{"scalpel":[0.268,0.046,0.135],"止血钳":[...]}`。力闭合成立后按点搬运→下降→张爪释放；不设则只抓不放 |
| `REAL_PREGRASP_XY_TOL_M` | `0.010` | 真机抓前对中门限：垫中心与目标抓取点 xy 偏差超过此值放弃本次（防止半空闭合抓空） |
| `REAL_WORK_SURFACE_OFFSET_MM` | `22` | 真机工作面补偿：器械垫在绿色本子上，比标定白桌面高约 22mm；抓取高度 = 标定平面 + 该厚度，避免视觉 z 偏低 2~3cm 时压桌 |
| `GRASP_APPROACH_POS_TOL` | `0.025` | 真机趋近兜底 IK 的位置容差：首选趋近高度无解时放宽到该值，遍历 0.16~0.24m 取最小关节行程解 |
| `PIPER_FOLLOW_ERR_DEG` | `3.0` | 真机运动跟随误差上限（度），超过即中止；提速时可放宽（`night_campaign` 用 12） |
| `PIPER_SETTLE_TOL_DEG` | `1.0` | 真机收尾到位容差（度）；受 J5 限位影响时可放宽到 4（2026-12-04 手术刀抓取用 4） |

依赖边界：`python-can` 是 PiPER CAN 依赖；`pyrealsense2` 仅实时 RealSense 功能需要，
`rs_viewer.py --help` 与离线导入不加载它。CLIP / Grounding DINO 为可选开放词汇后端，
GUI 需要桌面 Tkinter / PyBullet GUI 和显示环境。本文中的真机变量说明不等于默认可执行
运动；使能、归位、夹爪、固件、零点与限位写入均需另行现场确认。

## 十一、真机诊断 / 通宵脚本变量

以下变量主要服务真机诊断、标定采集与 `night_campaign` 编排器；默认值不影响常规仿真。

| 变量 | 默认 | 作用 |
|---|---|---|
| `GRASP_APPROACH_ONLY` | 未设 | 设为 `1` 只执行趋近（必要时含下降）诊断，不闭合夹爪 |
| `GRASP_LOW_PROBE` | 未设 | 设为 `1` 只下降到规划高度、不闭合，用于核对对中与垫底高度 |
| `REAL_PAD_TABLE_CLEARANCE` | `0.004` | 真机下降时垫底离工作面的最小余量（m） |
| `REAL_LOW_IK_POS_TOL_M` | `0.003` | 真机低位下降 IK 的位置容差（m），比常规 10mm 更严，防压桌 |
| `PYTHON_EXE` | 未设 | 启动器/编排器使用的 Python 解释器路径；未设时用当前解释器 |
| `REAL_DESCENT_STALL_STEPS` | `6` | 下降受阻判定：连续步数 |
| `REAL_DESCENT_STALL_DEG` | `0.02` | 下降受阻判定：单步关节变化小于该值（度）视为停滞 |
| `REAL_PREGRASP_PERP_TOL_DEG` | `20` | 抓前「闭合方向与工具长轴垂直」的偏差门限（度） |
| `PIPER_MAX_SPEED_DEG_S` | `8.0` | 真机关节速度上限（°/s）；现场常用 5 |
| `PIPER_MOVE_TIMEOUT_MAX_S` | `0` | 单次整段运动超时封顶（s），`0`=不封顶；防卡死空等 |
| `PIPER_REJECT_FRAMES` | `8` | CAN 反馈跳变拒帧：连续异常帧数 |
| `PIPER_REJECT_JUMP_DEG` | `8.0` | CAN 反馈跳变拒帧：关节角单步阈值（度） |
| `PIPER_REJECT_JUMP_MM` | `15.0` | CAN 反馈跳变拒帧：夹爪开度单步阈值（mm） |
| `PIPER_HOME_SPEED_DEG_S` | `5.0` | `piper_home.py` 归位速度（°/s） |
| `PIPER_HOME_LIFT_DEG` | `0` | `piper_home.py` 归位前抬升角（度），0=不抬升 |
| `SELFTEST_DELTA_DEG` | `2.0` | `motion_selftest.py` 每关节往返幅度（度） |
| `SELFTEST_SPEED_DEG_S` | `2.0` | `motion_selftest.py` 测试速度（°/s） |
| `REAL_CAMERA_COLOR_CORRECT` | `1` | 主视相机白补丁颜色校正开关；`0` 关闭 |
| `SIM_CAM_RENDERER` | `er` | 仿真相机渲染后端；`hw` 切硬件 OpenGL（可修复颜色） |
| `OPEN_VOCAB_ALL_CLASSES` | 组合模式 `1` | gdino 一次送三器械组合描述做多目标检测 |
| `OPEN_VOCAB_PER_CLASS` | `0` | 逐类单 query 检测后合并（力/召回权衡，推理×3） |
| `PERCEPTION_FORCEPS_MIN_CONF` | `0.70` | 组织镊 net 路径最低置信度 |
| `PERCEPTION_DARK_MEAN` | `45` | 真机画面平均亮度低于此值打印低光告警（0-255） |
| `PERCEPTION_LOW_CONTRAST_STD` | `18` | 真机画面灰度标准差低于此值打印低对比告警 |
| `PERCEPTION_AUTO_CLAHE` | `0` | 设为 `1` 时对真机 RGB 做 CLAHE 低光增强后再识别（默认关闭，不改变历史基线） |
| `PERCEPTION_SHAFT_MAX_M` | `0.12` | 止血钳双杆段最大长度（m） |
| `MEASURE_ROI` | 未设 | `measure_tools_dark.py` 像素 ROI `x0,y0,x1,y1` |
| `PREVIEW_GAIN` | `1.0` | `preview_grasp_points.py` 预览画面增益 |
| `IK_MIN_MARGIN_DEG` | `2.0` | 通宵 IK 预检要求的最小关节余量（度） |
| `IK_AXIS_OFFSETS_M` | 未设 | 通宵 IK 预检的沿轴偏移候选（逗号分隔，m） |
| `NIGHT_TAG` | 时间戳 | 通宵输出目录名 |
| `NIGHT_DIR` | `real_data/night/<TAG>` | 通宵输出根目录 |
| `NIGHT_MAX_ATTEMPTS` | `24` | 通宵总尝试上限 |
| `NIGHT_TOOL_MAX_CONSEC_FAIL` | `3` | 同工具连续运动失败上限 |
| `NIGHT_TOOL_MAX_SUCCESS` | `3` | 单工具成功上限 |
| `NIGHT_TOOL_MAX_FAIL` | `6` | 单工具失败总上限 |
| `NIGHT_TOOL_MAX_PREMC_FAIL` | `4` | 预检（未运动）失败上限 |
| `NIGHT_GRASP_TIMEOUT_S` | `600` | 单次抓取子进程超时（s） |
| `NIGHT_TERMINAL_GRACE_S` | `20` | 子进程打印终止标记后的清理宽限（s） |
| `NIGHT_ARM_SPEED_DEG_S` | `6.0` | 通宵关节速度（°/s） |
| `NIGHT_FOLLOW_ERR_DEG` | `12.0` | 通宵跟随误差上限（度） |
| `NIGHT_GRIP_JUMP_MM` | `35.0` | 通宵夹爪反馈跳变阈值（mm） |
| `NIGHT_JOINT_JUMP_DEG` | `10.0` | 通宵关节反馈跳变阈值（度） |
| `NIGHT_PERCEPTION_FRAMES` | `5` | `night_perception.py` 连续识别帧数 |
| `PERC_MIN_RATE` | `0.8` | 感知预检最低检出率 |
| `PERC_MAX_STD_MM` | `6.0` | 感知预检位置标准差上限（mm） |
| `DEMO_HTTP_PORT` | `8899` | `start_demo.py` 本地页面端口 |
| `DEMO_WS_PORT` | `8765` | `start_demo.py` 广播端口 |
| `DEMO_SPEED_DEG_S` | `6.0` | `start_demo.py` 演示速度（°/s） |
| `DEMO_MAX_ATTEMPTS` | `6` | `start_demo.py` 自动尝试上限 |
| `DEMO_NO_BROWSER` | 未设 | 设为 `1` 不自动打开浏览器 |

## 十二、VLA 指令解析（可选，默认规则解析）

| 变量 | 默认 | 作用与边界 |
|---|---|---|
| `VLA_API_KEY` | 未设 | LLM 接口密钥；未设时只走本地规则解析，不发网络请求 |
| `VLA_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容接口地址 |
| `VLA_MODEL` | `deepseek-chat` | 模型名 |
| `VLA_PARSER` | `rule` | `rule` / `llm`；`llm` 解析失败会自动回退规则解析。模型只解析语言指令，不直接产生或执行运动 |
