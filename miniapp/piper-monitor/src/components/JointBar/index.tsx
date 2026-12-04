import React from 'react'
import { View, Text } from '@tarojs/components'
import styles from './index.module.scss'

interface JointBarProps {
  name: string            // J1 / J2 ...
  angleDeg: number | null // 当前关节角（度）
  minDeg: number          // 限位下限
  maxDeg: number          // 限位上限
}

/** 单关节状态条：百分比填充 + 颜色状态 + 超限位警告 */
export default function JointBar({ name, angleDeg, minDeg, maxDeg }: JointBarProps) {
  const pct = angleDeg === null ? 0 : Math.max(0, Math.min(100,
    ((angleDeg - minDeg) / (maxDeg - minDeg)) * 100
  ))
  const outOfRange = angleDeg !== null && (angleDeg < minDeg || angleDeg > maxDeg)

  return (
    <View className={styles.wrapper}>
      <View className={styles.labelRow}>
        <Text className={styles.name}>{name}</Text>
        <Text className={`${styles.value} ${outOfRange ? styles.valueDanger : ''}`}>
          {angleDeg === null ? '--' : `${angleDeg.toFixed(1)}°`}
        </Text>
      </View>
      <View className={styles.track}>
        <View
          className={`${styles.fill} ${outOfRange ? styles.fillDanger : ''}`}
          style={{ width: `${pct}%` }}
        />
        <View className={styles.markers}>
          <Text className={styles.markerStart}>{minDeg}°</Text>
          <Text className={styles.markerEnd}>{maxDeg}°</Text>
        </View>
      </View>
    </View>
  )
}
