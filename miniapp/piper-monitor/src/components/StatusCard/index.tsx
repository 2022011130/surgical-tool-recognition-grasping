import React from 'react'
import { View, Text } from '@tarojs/components'
import styles from './index.module.scss'

export type CardTone = 'neutral' | 'success' | 'warning' | 'danger' | 'info'

interface StatusCardProps {
  label: string
  /** 主数值或文本 */
  primary: string | number
  /** 辅助描述（可选） */
  sub?: string
  /** 语义色 */
  tone?: CardTone
}

const toneColor: Record<CardTone, string> = {
  neutral: '#8B949E',
  success: '#00FF88',
  warning: '#FFB800',
  danger: '#FF6B6B',
  info: '#00D4FF'
}

/** 信息卡片：标题 + 主数值 + 状态色点 */
export default function StatusCard({ label, primary, sub, tone = 'neutral' }: StatusCardProps) {
  const dotColor = toneColor[tone]
  return (
    <View className={styles.card}>
      <View className={styles.header}>
        <View className={styles.dot} style={{ backgroundColor: dotColor }} />
        <Text className={styles.label}>{label}</Text>
      </View>
      <Text className={styles.primary} style={{ color: dotColor }}>{primary}</Text>
      {sub ? <Text className={styles.sub}>{sub}</Text> : null}
    </View>
  )
}
