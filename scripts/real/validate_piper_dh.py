# -*- coding: utf-8 -*-
"""验证 PiPER Modified DH 参数是否能复现手册零位末端坐标"""
import math

# PiPER Modified DH 从手册 5.1 节（单位 m, rad）
# [d, a, alpha, theta_offset]
DH = [
    (0.123,   0.0,     0.0,        0.0),
    (0.0,     0.0,     -math.pi/2, -172.22*math.pi/180),
    (0.0,     0.28503, 0.0,        -102.78*math.pi/180),
    (0.25075, -0.02198, math.pi/2,  0.0),
    (0.0,     0.0,     -math.pi/2, 0.0),
    (0.091,   0.0,     math.pi/2,  0.0),
]

def mat4_mul(A, B):
    C = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for p in range(4):
                C[i][j] += A[i][p] * B[p][j]
    return C

def dh_matrix(d, a, alpha, theta):
    """Modified DH -> 4x4 变换矩阵
    T = R_x(alpha) * T_x(a) * R_z(theta) * T_z(d)
    """
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    # R_x(alpha)
    Rx = [[1,0,0,0],[0,ca,-sa,0],[0,sa,ca,0],[0,0,0,1]]
    # T_x(a)
    Tx = [[1,0,0,a],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    # R_z(theta)
    Rz = [[ct,-st,0,0],[st,ct,0,0],[0,0,1,0],[0,0,0,1]]
    # T_z(d)
    Tz = [[1,0,0,0],[0,1,0,0],[0,0,1,d],[0,0,0,1]]
    return mat4_mul(mat4_mul(mat4_mul(Rx, Tx), Rz), Tz)

def fk_pos(q):
    """正运动学，q 是 6 个关节变量 (rad)，返回末端 xyz (m)"""
    T = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    for i in range(6):
        d, a, alpha, offset = DH[i]
        T = mat4_mul(T, dh_matrix(d, a, alpha, offset + q[i]))
    return T[0][3], T[1][3], T[2][3]

def main():
    # 零位
    t0 = fk_pos([0.0]*6)
    x0, y0, z0 = t0[0]*1000, t0[1]*1000, t0[2]*1000
    print(f"FK zero pos:  X={x0:.3f} Y={y0:.3f} Z={z0:.3f} mm")
    print(f"Manual ref:   X=56.128   Y=0       Z=213.266 mm")
    print(f"Error:        {math.hypot(x0-56.128, y0-0, z0-213.266):.4f} mm")

    # 几个典型姿态测试
    tests = [
        ("straight up",    [0, 0, 0, 0, 0, 0]),
        ("J2=-90 J3=90",   [0, -math.pi/2, math.pi/2, 0, -math.pi/2, 0]),
    ]
    for name, q in tests[1:]:
        t = fk_pos(q)
        print(f"{name}: X={t[0]*1000:.1f} Y={t[1]*1000:.1f} Z={t[2]*1000:.1f} mm")

    # 如果误差 < 1mm 说明 DH 正确
    err = math.hypot(x0-56.128, z0-213.266)
    if err < 1.0:
        print("\n[OK] DH 参数验证通过，误差 < 1mm")
        return 0
    else:
        print(f"\n[WARN] 误差 {err:.2f} mm 较大，可能需要微调 DH")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
