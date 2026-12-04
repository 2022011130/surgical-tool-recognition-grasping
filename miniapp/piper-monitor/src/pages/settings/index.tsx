import React, { useState, useEffect } from 'react'
import { View, Text, Input, Button, ScrollView } from '@tarojs/components'
import Taro, { useDidShow } from '@tarojs/taro'
import { piperWs, loadWsUrl, saveWsUrl, DEFAULT_WS_URL } from '@/services/ws'
import type { ConnectionStatus } from '@/types'
import styles from './index.module.scss'

function statusLabel(s: ConnectionStatus): { text: string; tone: string } {
  switch (s) {
    case 'connected': return { text: '✅ 已连接', tone: 'success' }
    case 'connecting': return { text: '⏳ 连接中…', tone: 'info' }
    case 'disconnected': return { text: '⚠️ 已断开', tone: 'warning' }
    case 'error': return { text: '❌ 连接错误', tone: 'danger' }
    default: return { text: '⏸️ 未连接', tone: 'neutral' }
  }
}

export default function SettingsPage() {
  const [url, setUrl] = useState(loadWsUrl())
  const [status, setStatus] = useState<ConnectionStatus>(piperWs.status)
  const [lastSnapshot, setLastSnapshot] = useState(piperWs.snapshot)

  useEffect(() => piperWs.subscribe(setLastSnapshot), [])

  useDidShow(() => {
    setStatus(piperWs.status)
    setUrl(loadWsUrl())
  })

  // 定时同步连接状态
  useEffect(() => {
    const t = setInterval(() => setStatus(piperWs.status), 1000)
    return () => clearInterval(t)
  }, [])

  const handleConnect = () => {
    saveWsUrl(url.trim())
    piperWs.connect(url.trim())
    Taro.showToast({ title: '连接请求已发送', icon: 'none' })
  }
  const handleDisconnect = () => {
    piperWs.disconnect()
    Taro.showToast({ title: '已断开', icon: 'none' })
  }
  const handleReset = () => {
    setUrl(DEFAULT_WS_URL)
    saveWsUrl(DEFAULT_WS_URL)
    Taro.showToast({ title: '已重置', icon: 'none' })
  }

  const { text: statusText, tone } = statusLabel(status)
  const isConnected = status === 'connected'

  return (
    <ScrollView scrollY className={styles.page} enhanced showScrollbar={false}>
      {/* 连接状态总览 */}
      <View className={`${styles.statusCard} ${isConnected ? styles.statusOk : styles.statusOff}`}>
        <Text className={styles.statusText}>{statusText}</Text>
        {isConnected && (
          <Text className={styles.statusSub}>
            数据延迟 ~{lastSnapshot.lastUpdateMs ? (Date.now() - lastSnapshot.lastUpdateMs) : '--'}ms
          </Text>
        )}
      </View>

      {/* WebSocket 地址配置 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>WebSocket 地址</Text>
        <Text className={styles.hint}>
          demo_grasp 真机模式启动后，会在 8765 端口广播。填入运行 demo_grasp 的机器局域网 IP。
        </Text>
        <Input
          className={styles.input}
          value={url}
          onInput={(e) => setUrl(e.detail.value)}
          placeholder={DEFAULT_WS_URL}
        />
        <Text className={styles.hintSmall}>格式：ws://{'{'}真机IP{'}'}:8765</Text>

        <View className={styles.btnRow}>
          <Button
            className={`${styles.btn} ${styles.btnPrimary}`}
            onClick={handleConnect}
            disabled={status === 'connecting'}
          >
            {isConnected ? '重新连接' : '连接'}
          </Button>
          <Button
            className={`${styles.btn} ${styles.btnGhost}`}
            onClick={handleDisconnect}
            disabled={!isConnected}
          >
            断开
          </Button>
          <Button
            className={`${styles.btn} ${styles.btnGhost}`}
            onClick={handleReset}
          >
            重置
          </Button>
        </View>
      </View>

      {/* 使用说明 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>使用步骤</Text>
        <View className={styles.stepList}>
          <Text className={styles.step}>1. 真机电脑运行 demo_grasp 并确认 REAL_GRASP_ENABLE=1</Text>
          <Text className={styles.step}>2. 确认 websockets 已安装（pip install websockets）</Text>
          <Text className={styles.step}>3. 查看真机电脑局域网 IP（ipconfig → IPv4）</Text>
          <Text className={styles.step}>4. 填入上方地址，点击「连接」</Text>
          <Text className={styles.step}>5. 切到「监控」tab 实时查看</Text>
        </View>
      </View>

      {/* 依赖提示 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>依赖检查</Text>
        <View className={styles.depRow}>
          <Text className={styles.depName}>runtime_broadcast</Text>
          <Text className={`${styles.depStatus} ${styles.depOk}`}>✅ demo_grasp 自动启动</Text>
        </View>
        <View className={styles.depRow}>
          <Text className={styles.depName}>websockets</Text>
          <Text className={`${styles.depStatus} ${styles.depOk}`}>✅ pip install websockets</Text>
        </View>
        <View className={styles.depRow}>
          <Text className={styles.depName}>healthcheck 一键预检</Text>
          <Text className={`${styles.depStatus} ${styles.depWarn}`}>⚠️ 真机电脑运行：python scripts/real/healthcheck.py</Text>
        </View>
      </View>

      {/* 环境变量快速参考 */}
      <View className={styles.card}>
        <Text className={styles.cardTitle}>真机环境变量</Text>
        <View className={styles.envRow}>
          <Text className={styles.envKey}>REAL_GRASP_ENABLE=1</Text>
          <Text className={styles.envDesc}>允许驱动真机（安全门）</Text>
        </View>
        <View className={styles.envRow}>
          <Text className={styles.envKey}>ARM_BACKEND=real</Text>
          <Text className={styles.envDesc}>启用 PiPER 后端</Text>
        </View>
        <View className={styles.envRow}>
          <Text className={styles.envKey}>BROADCAST_STATE=1</Text>
          <Text className={styles.envDesc}>（默认开）启动运行时广播器</Text>
        </View>
        <View className={styles.envRow}>
          <Text className={styles.envKey}>BROADCAST_PORT=8765</Text>
          <Text className={styles.envDesc}>WebSocket 端口</Text>
        </View>
      </View>

      <View className={styles.footer} />
    </ScrollView>
  )
}
