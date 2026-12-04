import Taro from '@tarojs/taro'
import type { BroadcastPayload, ConnectionStatus, MonitorState } from '@/types'

/** 默认 WebSocket 地址（真机所在机器的 IP + runtime_broadcast 默认端口） */
export const DEFAULT_WS_URL = 'ws://192.168.1.100:8765'

/** 单例 WS 客户端：连接 core/runtime_broadcast.py */
class PiperWsClient {
  private socket: Taro.SocketTask | null = null
  private url: string = DEFAULT_WS_URL
  private listeners: Set<(state: MonitorState) => void> = new Set()
  private _status: ConnectionStatus = 'idle'
  private _state: MonitorState = {
    connection: 'idle',
    detections: [],
    lastUpdateMs: 0
  }
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  private reconnectAttempts = 0
  private readonly MAX_RECONNECT = 5
  private readonly RECONNECT_DELAY_MS = 3000

  /** 当前连接状态 */
  get status(): ConnectionStatus { return this._status }
  /** 当前聚合状态快照 */
  get snapshot(): MonitorState { return this._state }

  /** 订阅状态变化（返回取消函数） */
  subscribe(fn: (state: MonitorState) => void): () => void {
    this.listeners.add(fn)
    fn(this._state)  // 立即推送当前快照
    return () => { this.listeners.delete(fn) }
  }

  private emit(): void {
    this.listeners.forEach(fn => {
      try { fn(this._state) } catch (e) { console.error('[PiperWS] listener error:', e) }
    })
  }

  /** 连接到指定 WebSocket 地址 */
  connect(url?: string): void {
    if (url) this.url = url
    this.reconnectAttempts = 0
    this._connect()
  }

  private _connect(): void {
    if (this.socket) {
      try { this.socket.close() } catch { /* noop */ }
      this.socket = null
    }
    this._setStatus('connecting')
    console.log(`[PiperWS] 连接 ${this.url}`)
    try {
      this.socket = Taro.connectSocket({ url: this.url, timeout: 10000 })
      this.socket.onOpen(() => {
        this.reconnectAttempts = 0
        this._setStatus('connected')
        console.log('[PiperWS] 已连接')
      })
      this.socket.onMessage(res => {
        this._onMessage(res.data)
      })
      this.socket.onClose(() => {
        console.log('[PiperWS] 连接关闭')
        this._setStatus('disconnected')
        this._autoReconnect()
      })
      this.socket.onError(err => {
        console.error('[PiperWS] 错误:', err)
        this._setStatus('error')
      })
    } catch (e) {
      console.error('[PiperWS] connectSocket 异常:', e)
      this._setStatus('error')
      this._autoReconnect()
    }
  }

  private _setStatus(s: ConnectionStatus): void {
    this._status = s
    this._state = { ...this._state, connection: s }
    this.emit()
  }

  private _autoReconnect(): void {
    if (this.reconnectAttempts >= this.MAX_RECONNECT) {
      console.warn('[PiperWS] 重连次数耗尽，放弃')
      return
    }
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    this.reconnectAttempts++
    const delay = this.RECONNECT_DELAY_MS * this.reconnectAttempts
    console.log(`[PiperWS] ${delay}ms 后第 ${this.reconnectAttempts} 次重连...`)
    this.reconnectTimer = setTimeout(() => this._connect(), delay)
  }

  private _onMessage(raw: unknown): void {
    let text: string
    if (typeof raw === 'string') text = raw
    else if (raw instanceof ArrayBuffer) text = new TextDecoder().decode(raw)
    else { console.warn('[PiperWS] 未知消息类型:', typeof raw); return }

    let msg: BroadcastPayload
    try { msg = JSON.parse(text) as BroadcastPayload }
    catch { console.warn('[PiperWS] JSON 解析失败'); return }

    const now = Date.now()
    // 关键点：后端用 kind，不是 type；按 kind 收窄类型后消费对应字段
    switch (msg.kind) {
      case 'state': {
        // state 的 info 字段（ee_z_m / subscribers / calib_status）
        // 由 runtime_broadcast 扁平合并在顶层 payload 里
        // 所以 msg 本身就是完整的 state
        this._state = { ...this._state, state: msg, lastUpdateMs: now }
        break
      }
      case 'camera': {
        // msg.jpeg 是 base64 原文（后端不带 data 前缀）
        // 直接拼 data:image/jpeg;base64, 给 <image src> 用
        this._state = {
          ...this._state,
          cameraJpeg: msg.jpeg ? `data:image/jpeg;base64,${msg.jpeg}` : undefined,
          lastUpdateMs: now
        }
        break
      }
      case 'perception': {
        // msg.data 是 {类别名: {pos, conf, ...}} 字典
        // 转成方便渲染的 [ {tag, info} ] 数组视图
        const detections = Object.entries(msg.data || {}).map(([tag, info]) => ({ tag, info }))
        this._state = { ...this._state, detections, lastUpdateMs: now }
        break
      }
      default:
        console.warn('[PiperWS] 未知消息 kind:', (msg as any).kind)
        return
    }
    this.emit()
  }

  /** 主动断开（不再重连） */
  disconnect(): void {
    if (this.reconnectTimer) { clearTimeout(this.reconnectTimer); this.reconnectTimer = null }
    this.reconnectAttempts = this.MAX_RECONNECT  // 阻止后续自动重连
    if (this.socket) {
      try { this.socket.close() } catch { /* noop */ }
      this.socket = null
    }
    this._setStatus('idle')
    this._state = { ...this._state, cameraJpeg: undefined, state: undefined, detections: [] }
    this.emit()
  }
}

/** 全局单例 */
export const piperWs = new PiperWsClient()

/** 持久化存储 WS 地址到本地 */
export function saveWsUrl(url: string): void {
  try { Taro.setStorageSync('piper_ws_url', url) } catch { /* noop */ }
}

export function loadWsUrl(): string {
  try {
    const v = Taro.getStorageSync('piper_ws_url') as string | undefined
    return v || DEFAULT_WS_URL
  } catch { return DEFAULT_WS_URL }
}
