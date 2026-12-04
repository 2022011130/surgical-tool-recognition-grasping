import React, { useEffect, useState } from 'react'
import { View, Text, Image, ScrollView } from '@tarojs/components'
import Taro, { useDidShow, useDidHide } from '@tarojs/taro'
import JointBar from '@/components/JointBar'
import StatusCard from '@/components/StatusCard'
import GripperGauge from '@/components/GripperGauge'
import { piperWs, loadWsUrl } from '@/services/ws'
import type { MonitorState, StatePayload } from '@/types'
import styles from './index.module.scss'

// PiPER 6 轴关节限位（deg，经验值）
const JOINT_LIMITS: { name: string; min: number; max: number }[] = [
  { name: 'J1', min: -170, max: 170 },
  { name: 'J2', min: -120, max: 120 },
  { name: 'J3', min: -150, max: 150 },
  { name: 'J4', min: -180, max: 180 },
  { name: 'J5', min: -150, max: 150 },
  { name: 'J6', min: -180, max: 180 },
]

// 安全阈值
const SAFETY_EE_Z_MIN_M = 0.02   // 末端 Z 最低安全高度（米）
const STALE_AFTER_MS = 2000       // 超过 2s 没更新认为断连

/** 连接状态 -> 中文标签 + 语义色 */
function connLabel(s: MonitorState['connection']): { text: string; tone: 'neutral' | 'info' | 'success' | 'warning' | 'danger' } {
  switch (s) {
    case 'connected': return { text: '已连接', tone: 'success' }
    case 'connecting': return { text: '连接中…', tone: 'info' }
    case 'disconnected': return { text: '已断开', tone: 'warning' }
    case 'error': return { text: '连接错误', tone: 'danger' }
    default: return { text: '未连接', tone: 'neutral' }
  }
}

function detectTagLabel(tag: string): string {
  const map: Record<string, string> = {
    scalpel: '手术刀', forceps: '镊子', hemostat: '止血钳',
    needle_holder: '持针器', scissors: '剪刀'
  }
  return map[tag] || tag
}

export default function MonitorPage() {
  const [state, setState] = useState<MonitorState>(piperWs.snapshot)
  const [stale, setStale] = useState(false)

  useEffect(() => piperWs.subscribe(setState), [])

  // 定期检查"是否卡住"——长时间没收到新帧认为断连
  useEffect(() => {
    const t = setInterval(() => {
      const delta = Date.now() - state.lastUpdateMs
      setStale(state.lastUpdateMs > 0 && delta > STALE_AFTER_MS)
    }, 500)
    return () => clearInterval(t)
  }, [state.lastUpdateMs])

  useDidShow(() => {
    if (piperWs.status === 'idle' || piperWs.status === 'disconnected' || piperWs.status === 'error') {
      const url = loadWsUrl()
      piperWs.connect(url)
    }
  })
  useDidHide(() => piperWs.disconnect())

  // runtime_broadcast.py 的 state 帧把 info 字段（ee_z_m / subscribers / calib_status）
  // 扁平合并在顶层 payload 里；所以 st 本身就是完整的一帧
  const st: StatePayload | undefined = state.state
  const eeZ = st?.ee_z_m              // 后端扁平合并，不是 state.info.ee_z_m
  const armReady = st?.arm_status === 0 || st?.arm_status === undefined
  const eeZTone = eeZ === undefined || eeZ === null ? 'neutral'
    : eeZ < SAFETY_EE_Z_MIN_M ? 'danger' : 'success'
  const subs = st?.subscribers        // 同样扁平合并
  const calib = st?.calib_status

  const { text: connText, tone: connTone } = connLabel(state.connection)

  return (
    <ScrollView scrollY className={styles.page} enhanced showScrollbar={false}>
      {/* 顶部状态栏 */}
      <View className={styles.statusBar}>
        <View className={styles.connPill}>
          <View className={styles.connDot} style={{ backgroundColor: (toneColorMap as any)[connTone] }} />
          <Text className={styles.connText}>{connText}{stale ? '（无数据）' : ''}</Text>
        </View>
        {calib && (
          <Text className={`${styles.calibTag} ${calib === 'done' ? styles.calibDone : styles.calibWarn}`}>
            标定 {calib}
          </Text>
        )}
      </View>

      {/* 相机画面 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>相机画面</Text>
        {state.cameraJpeg ? (
          <Image
            className={styles.camera}
            src={state.cameraJpeg}
            mode='aspectFill'
          />
        ) : (
          <View className={styles.cameraPlaceholder}>
            <Text className={styles.placeholderText}>等待相机画面…</Text>
            <Text className={styles.placeholderSub}>真机运行 demo_grasp 后自动推送</Text>
          </View>
        )}
      </View>

      {/* 关键指标：夹爪 + 末端 Z + ARM 状态 */}
      <View className={styles.metricsRow}>
        {/* gripper_torque 没有被 runtime_broadcast.state() 转发，暂时不传；
            如后端加了转发在这里加 torqueNm={st?.gripper_torque} */}
        <GripperGauge mm={st?.gripper_mm ?? null} />
      </View>
      <View className={styles.metricsRowThree}>
        <StatusCard
          label='末端 Z'
          primary={eeZ === undefined || eeZ === null ? '--' : `${(eeZ * 100).toFixed(1)} cm`}
          sub={`安全线 ${(SAFETY_EE_Z_MIN_M * 100).toFixed(0)} cm`}
          tone={eeZTone}
        />
        <StatusCard
          label='ARM 状态'
          primary={armReady ? 'READY' : `0x${st?.arm_status?.toString(16) ?? '--'}`}
          sub={armReady ? '使能就绪' : '需使能/报警'}
          tone={armReady ? 'success' : 'warning'}
        />
        <StatusCard
          label='订阅数'
          primary={subs ?? '--'}
          sub='WebSocket 客户端'
          tone='info'
        />
      </View>

      {/* 6 轴关节 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>关节状态</Text>
        <View className={styles.jointsGrid}>
          {/* 字段名 joints_deg：runtime_broadcast.state() 用 state.joints → joints_deg */}
          {JOINT_LIMITS.map((jl, i) => (
            <JointBar
              key={jl.name}
              name={jl.name}
              angleDeg={st?.joints_deg?.[i] ?? null}
              minDeg={jl.min}
              maxDeg={jl.max}
            />
          ))}
        </View>
      </View>

      {/* 识别结果 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>当前识别</Text>
        {state.detections.length === 0 ? (
          <Text className={styles.placeholderSub}>暂未识别到器械</Text>
        ) : (
          <View className={styles.detectList}>
            {/* state.detections 是 [{tag, info}]；info 来自 detect_tools() 返回的字典 */}
            {state.detections.map((d, i) => {
              const conf = d.info.conf ?? d.info.score
              const pos = d.info.pos ?? d.info.pos_xyz
              return (
                <View key={i} className={styles.detectItem}>
                  <Text className={styles.detectTag}>{detectTagLabel(d.tag)}</Text>
                  {conf !== undefined && (
                    <Text className={styles.detectScore}>{(conf * 100).toFixed(0)}%</Text>
                  )}
                  {pos && Array.isArray(pos) && (
                    <Text className={styles.detectPos}>
                      ({pos.map(x => (x as number).toFixed(3)).join(',')})
                    </Text>
                  )}
                </View>
              )
            })}
          </View>
        )}
      </View>

      <View className={styles.footer} />
    </ScrollView>
  )
}

const toneColorMap: Record<string, string> = {
  neutral: '#8B949E',
  success: '#00FF88',
  warning: '#FFB800',
  danger: '#FF6B6B',
  info: '#00D4FF'
}
