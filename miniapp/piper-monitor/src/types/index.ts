// runtime_broadcast.py 实际发送的 WebSocket 消息类型
// ⚠️ 字段名严格以 core/runtime_broadcast.py 的 _send() 为单一事实源
//    任何改动都要先改生产者再改这里

/** 统一消息判别字段：后端用 kind，不是 type */
export type BroadcastKind = 'state' | 'camera' | 'perception'

/** state 帧：后端把 info 字段扁平合并到顶层（不用嵌套 data/info） */
export interface StatePayload {
  ts: number                   // 服务器时间戳（秒，float）
  kind: 'state'
  joints_deg: (number | null)[]   // 6 轴关节角（度），可能含 null
  gripper_mm: number | null       // 夹爪开度（mm）
  arm_status: number | null       // ARM 状态码（0=READY）
  // info 字段（从 demo_grasp 传入后扁平合并）
  ee_z_m?: number | null          // 末端 Z（米）
  subscribers?: number            // 广播器当前订阅数
  calib_status?: string           // 标定门禁标签：done / errors=N / unknown
  // 任何其他 demo_grasp 塞进来的字段都可能出现（payload.update(info)）
  [extra: string]: unknown
}

/** camera 帧 */
export interface CameraPayload {
  ts: number
  kind: 'camera'
  jpeg: string                  // base64 JPEG，无 data: 前缀
  w: number | null              // 原始宽度
  h: number | null              // 原始高度
}

/** perception 帧：detect_tools() 返回的是 {类别名: {pos, yaw, conf, ...}} */
export interface ToolPerceptionInfo {
  pos?: number[]                // 像素中心 [x, y] 或 世界 [x, y, z]（看 source）
  yaw?: number                  // 朝向（弧度）
  conf?: number                 // 置信度（0-1）
  score?: number                // 某些 source 给的另一份分数
  [extra: string]: unknown
}

export interface PerceptionPayload {
  ts: number
  kind: 'perception'
  data: Record<string, ToolPerceptionInfo>  // key = 类别名（scalpel / forceps / hemostat）
}

/** 所有消息联合类型（用 discriminated union 按 kind 收窄） */
export type BroadcastPayload = StatePayload | CameraPayload | PerceptionPayload

/** WebSocket 连接状态 */
export type ConnectionStatus = 'idle' | 'connecting' | 'connected' | 'disconnected' | 'error'

/** 监控页面聚合状态（miniapp 内部用，和后端协议解耦） */
export interface MonitorState {
  connection: ConnectionStatus
  state?: StatePayload                 // 最后一帧 state
  cameraJpeg?: string                  // 完整 data:image/jpeg;base64,xxx 前缀字符串
  detections: Array<{tag: string; info: ToolPerceptionInfo}>   // 方便渲染的数组视图
  lastUpdateMs: number                 // 最后一次收到任何消息的客户端时间戳
}
