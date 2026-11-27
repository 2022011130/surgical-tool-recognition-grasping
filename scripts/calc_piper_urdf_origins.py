# -*- coding: utf-8 -*-
"""计算 PiPER URDF 每个 joint 的 origin (xyz + rpy)"""
import math

def mat4_mul(A, B):
    return [[sum(A[i][p]*B[p][j] for p in range(4)) for j in range(4)] for i in range(4)]

def Rx(a):
    ca, sa = math.cos(a), math.sin(a)
    return [[1,0,0,0],[0,ca,-sa,0],[0,sa,ca,0],[0,0,0,1]]
def Tx(x): return [[1,0,0,x],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
def Rz(t):
    ct, st = math.cos(t), math.sin(t)
    return [[ct,-st,0,0],[st,ct,0,0],[0,0,1,0],[0,0,0,1]]
def Tz(z): return [[1,0,0,0],[0,1,0,0],[0,0,1,z],[0,0,0,1]]

def dh_fixed(d, a, alpha, theta_offset):
    """Modified DH 固定变换（不含关节变量）"""
    return mat4_mul(mat4_mul(mat4_mul(Rx(alpha), Tx(a)), Rz(theta_offset)), Tz(d))

def mat_to_rpy(T):
    """4x4 旋转矩阵转 roll-pitch-yaw (XYZ extrinsic)"""
    R = [[T[i][j] for j in range(3)] for i in range(3)]
    # rpy = atan2(R[2][1], R[2][2]), -asin(R[2][0]), atan2(R[1][0], R[0][0])
    roll = math.atan2(R[2][1], R[2][2])
    pitch = -math.asin(max(-1.0, min(1.0, R[2][0])))
    yaw = math.atan2(R[1][0], R[0][0])
    return roll, pitch, yaw

def mat_to_urdf_origin(T):
    """4x4 -> URDF origin (xyz, rpy)"""
    xyz = (T[0][3], T[1][3], T[2][3])
    rpy = mat_to_rpy(T)
    return xyz, rpy

DH = [
    (0.123,   0.0,     0.0,         0.0),
    (0.0,     0.0,     -math.pi/2, -172.22*math.pi/180),
    (0.0,     0.28503, 0.0,        -102.78*math.pi/180),
    (0.25075, -0.02198, math.pi/2,  0.0),
    (0.0,     0.0,     -math.pi/2, 0.0),
    (0.091,   0.0,     math.pi/2,  0.0),
]

print("URDF joint origins (parent frame, xyz in m, rpy in rad):")
names = ["joint1","joint2","joint3","joint4","joint5","joint6"]
for i, (d, a, alpha, offset) in enumerate(DH):
    T_fixed = dh_fixed(d, a, alpha, offset)
    xyz, rpy = mat_to_urdf_origin(T_fixed)
    print(f"{names[i]}: xyz=({xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}) rpy=({rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f})")
    print(f"     deg:   xyz=({xyz[0]*1000:.2f}mm {xyz[1]*1000:.2f}mm {xyz[2]*1000:.2f}mm) rpy=({math.degrees(rpy[0]):.2f} {math.degrees(rpy[1]):.2f} {math.degrees(rpy[2]):.2f})")
