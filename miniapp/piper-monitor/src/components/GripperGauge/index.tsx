import React from 'react'
import { View, Text } from '@tarojs/components'
import styles from './index.module.scss'

interface GripperGaugeProps {
  mm: number | null    // 当前开度 mm（PiPER 行程 ~0~85）
  maxMm?: number       // 最大开度默认 85
  torqueNm?: number    // 当前扭矩 N·m（可选）
}

/** 夹爪开度进度条 + 百分比显示 */
export default function GripperGauge({ mm, maxMm = 85, torqueNm }: GripperGaugeProps) {
  const safeVal = mm === null ? 0 : Math.max(0, Math.min(maxMm, mm))
  const pct = (safeVal / maxMm) * 100
  const isClosed = mm !== null && mm < 2

  return (
    <View className={styles.wrapper}>
      <View className={styles.header}>
        <Text className={styles.title}>夹爪开度</Text>
        <Text className={styles.value}>
          {mm === null ? '--' : `${mm.toFixed(1)} mm`}
        </Text>
      </View>
      <View className={styles.outerTrack}>
        {/* 全闭安全底色 */}
        <View className={styles.fillClosedArea} />
        {/* 实际填充 */}
        <View
          className={`${styles.fill} ${isClosed ? styles.fillClosed : ''}`}
          style={{ width: `${pct}%` }}
        />
        {/* 标签刻度 */}
        <View className={styles.scale}>
          <Text className={styles.scaleMark}>全闭 0</Text>
          <Text className={styles.scaleMarkCenter}>50%</Text>
          <Text className={styles.scaleMark}>全开 {maxMm}</Text>
        </View>
      </View>
      {torqueNm !== undefined && (
        <Text className={styles.torque}>扭矩：{torqueNm.toFixed(2)} N·m</Text>
      )}
    </View>
  )
}
