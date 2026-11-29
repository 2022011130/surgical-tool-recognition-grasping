# -*- coding: utf-8 -*-
"""重算 PiPER URDF joint origins (不含 theta_offset，offset 留给物理关节变量处理)

Modified DH 标准公式: T_i = R_x(α) * T_x(a) * R_z(θ_i) * T_z(d)
URDF joint origin: 只含固定几何变换，不含 θ_offset
θ_offset 放在物理关节变量里处理 (URDF joint position = physical_joint_angle - offset)
"""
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

def dh_fixed_no_offset(d, a, alpha):
    """不含 theta_offset 的 Modified DH 固定变换"""
    return mat4_mul(mat4_mul(Rx(alpha), Tx(a)), Tz(d))

def mat_to_rpy(T):
    R = [[T[i][j] for j in range(3)] for i in range(3)]
    roll = math.atan2(R[2][1], R[2][2])
    pitch = -math.asin(max(-1.0, min(1.0, R[2][0])))
    yaw = math.atan2(R[1][0], R[0][0])
    return roll, pitch, yaw

# PiPER Modified DH (手册 v2.1.0)
# [d(m), a(m), alpha(rad), theta_offset(rad)]
DH = [
    (0.123,   0.0,     0.0,         0.0),
    (0.0,     0.0,     -math.pi/2, -172.22*math.pi/180),
    (0.0,     0.28503, 0.0,        -102.78*math.pi/180),
    (0.25075, -0.02198, math.pi/2,  0.0),
    (0.0,     0.0,     -math.pi/2, 0.0),
    (0.091,   0.0,     math.pi/2,  0.0),
]

# 手册物理关节范围 (rad)
# J1 ±154° J2 0~195° J3 -175~0° J4 -100~112° J5 ±75° J6 ±170°
PHYSICAL_LIMITS = [
    (-2.687, 2.687),
    (0.0,    3.4034),
    (-3.0543, 0.0),
    (-1.7453, 1.9548),
    (-1.3090, 1.3090),
    (-2.9671, 2.9671),
]

print("=== URDF joint origins (NO theta_offset) ===")
names = ["joint1","joint2","joint3","joint4","joint5","joint6"]
for i, (d, a, alpha, offset) in enumerate(DH):
    T_fixed = dh_fixed_no_offset(d, a, alpha)
    xyz = (T_fixed[0][3], T_fixed[1][3], T_fixed[2][3])
    rpy = mat_to_rpy(T_fixed)
    print(f"{names[i]}: xyz=({xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}) rpy=({rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f})")
    print(f"     deg:   xyz=({xyz[0]*1000:.2f}mm {xyz[1]*1000:.2f}mm {xyz[2]*1000:.2f}mm) rpy=({math.degrees(rpy[0]):.2f} {math.degrees(rpy[1]):.2f} {math.degrees(rpy[2]):.2f})")
    lo, hi = PHYSICAL_LIMITS[i]
    print(f"     physical limit: [{math.degrees(lo):.1f}°, {math.degrees(hi):.1f}°]")

print("\n=== Zero-effector FK check with physical angles ===")
def fk_physical(q_phys):
    """FK using physical joint angles (手册定义)"""
    T = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    for i in range(6):
        d, a, alpha, offset = DH[i]
        # Modified DH theta_i = offset + q_phys[i] (θ_offset 是让 q_phys=0 时 FK 对上的那个值)
        theta = offset + q_phys[i]
        T = mat4_mul(T, mat4_mul(mat4_mul(mat4_mul(Rx(alpha), Tx(a)), Rz(theta)), Tz(d)))
    return T[0][3], T[1][3], T[2][3]

t0 = fk_physical([0.0]*6)
print(f"Physical zero FK: ({t0[0]*1000:.3f}, {t0[1]*1000:.3f}, {t0[2]*1000:.3f}) mm")
print(f"Manual ref:       (56.128, 0, 213.266) mm")
print(f"Error: {math.hypot(t0[0]*1000-56.128, t0[2]*1000-213.266):.4f} mm")

print("\n=== URDF should use these limits (physical directly) ===")
for i, (lo, hi) in enumerate(PHYSICAL_LIMITS):
    print(f"  joint{i+1}: lower={lo:.4f} upper={hi:.4f}")
