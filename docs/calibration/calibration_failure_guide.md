# 标定失败对照表

> `python scripts/real/check_calibration.py` 会把阻塞项按 ❌ 逐条列出；
> 下面是每个 ❌ 对应的根因和修复路径。

---

## 通用原则

1. **不要调阈值放行**——阈值是实测精度上限，不是"差不多就行"
2. 任何一项失败都不能进入真机驱动（除非显式 `ALLOW_UNCALIBRATED=1` 降级，仅应急）
3. 先看外参、再看桌面、最后看基座——外参是后两者的前置

---

## 相机外参

| ❌ 现象 | 根因 | 修复 |
|--------|------|------|
| 重投影 RMSE > 3px / max > 8px | 像素点配错、镜头畸变、点位只集中在中心、深度不可用却用了 2D 解算 | 重采 12-20 点覆盖四角中心；确认内参 k1/k2；有深度时走 3D-3D SVD |
| `det(R) ≈ +1` 或被镜像 | 用了右手系约定或矩阵转置 | 按脚本约定重解，不要手改符号；确认 `calib_camera_extrinsics.py --npz` 没加 `--mirror` |
| `det(R) ≈ 0` 或 NaN | 点共面、点位全在一条线上 | 重新采集，点必须覆盖三个维度（桌面不同高度+相机不同距离） |

## 桌面平面

| ❌ 现象 | 根因 | 修复 |
|--------|------|------|
| 残差 RMS > 2mm / max > 5mm | 相机外参本身错（最常见）、点云混入器械/托架/手 | **先回去修外参**；点云只保留桌面区域（ROI 框选要仔细） |
| 倾角 > 2° | 外参的 rotation 有问题（z 轴不垂直桌面）、桌面本身不平 | 确认外参 det(R)=-1 且重投影 OK；桌面不平是物理问题 |
| 内点比例 < 0.8 | RANSAC 阈值设太严 / 点云噪声大 | 加大 ROI 重新采集；不要手调 `calib_table_plane.py` 的 RANSAC 参数 |

## 基座对齐

| ❌ 现象 | 根因 | 修复 |
|--------|------|------|
| RMS > 2mm / max > 5mm | 点位共面/过窄、采集时机械臂没静止、base/world 两组坐标不是同一时刻 | **拉开点位**到工作空间三个维度；每个点位等 1s 不动再采 |
| `det(R) ≈ -1`（左手系） | 用了 `--invert` 但应该不用，或反过来 | 基座解算约定 `--invert`（求 base←world）；确认 `calib_base_alignment.py --npz ... --invert` |
| 解算直接崩 | 点太少（<6）、link6 装了尖针但没加 `--tool-offset` | 至少 10 个点；尖针偏移量精确到毫米、单位米 |

---

## 收尾门禁

| ❌ 现象 | 根因 | 修复 |
|--------|------|------|
| `_status` 未改 done | 忘了改 | 改完 `calibration.json` 后**必须**手动设 `"_status": "done"` |
| `check_calibration.py` 仍有 ❌ | 某一项残差还超 | 看是哪一项，回去修对应采集/求解步骤 |
| demo_grasp 拒绝驱动 | 标定门禁 FAIL 但忘了降级说明 | 确认真的修完了；应急 `ALLOW_UNCALIBRATED=1` 但**不能留到正式上机** |

---

## 快速命令索引

```powershell
# 标定数学自检（不需要硬件）
python scripts/real/calib_selftest.py

# 标定门禁（真机入口用的同一个判据）
python scripts/real/check_calibration.py

# 真机 setup 自检（连 CAN 但不做危险运动）
python scripts/real/validate_piper_setup.py

# 标定一键闭环（交互，按 Phase 0→4 跑）
.\scripts\real\run_calibration.ps1

# 只跑某一阶段
.\scripts\real\run_calibration.ps1 -Phase 1
.\scripts\real\run_calibration.ps1 -FromPhase 2
```
