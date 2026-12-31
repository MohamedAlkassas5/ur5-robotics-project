"""
UR5 Kinematics helper module
----------------------------
نفس الدوال اللي في النوت بوكس (03 و 04) بس متجمعة في ملف واحد
عشان الـ GUI (app.py) يستخدمها.

Robot : Universal Robots UR5  (6-DOF serial manipulator, all revolute joints)
Units : angles in radians, lengths in meters
"""

import numpy as np

# =========================
# D-H Parameters (Standard DH) - UR5 official values
# =========================
# i :   theta_i      d_i        a_i        alpha_i
# 1 :     q1       0.089159     0          pi/2
# 2 :     q2       0           -0.425      0
# 3 :     q3       0           -0.39225    0
# 4 :     q4       0.10915      0          pi/2
# 5 :     q5       0.09465      0         -pi/2
# 6 :     q6       0.0823       0          0

D = np.array([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823])
A = np.array([0.0, -0.425, -0.39225, 0.0, 0.0, 0.0])
ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])

JOINT_NAMES = ["q1", "q2", "q3", "q4", "q5", "q6"]
JOINT_LABELS = ["Base", "Shoulder", "Elbow", "Wrist 1", "Wrist 2", "Wrist 3"]
JOINT_LIMITS = np.array([[-2 * np.pi, 2 * np.pi]] * 6)


def dh_matrix(theta, d, a, alpha):
    """Homogeneous transformation from frame i-1 to frame i (Standard DH)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def forward_kinematics(q):
    """Return T0_6 (4x4) and the list of all frames T0_0 ... T0_6."""
    T = np.eye(4)
    frames = [T.copy()]
    for i in range(6):
        T = T @ dh_matrix(q[i], D[i], A[i], ALPHA[i])
        frames.append(T.copy())
    return T, frames


def joint_positions(q):
    """(7, 3) array with the position of every frame origin (base -> end-effector)."""
    _, frames = forward_kinematics(q)
    return np.array([F[:3, 3] for F in frames])


def rotation_to_rpy(R):
    """Rotation matrix -> roll, pitch, yaw (ZYX convention)."""
    pitch = np.arctan2(-R[2, 0], np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def rpy_to_rotation(roll, pitch, yaw):
    """roll, pitch, yaw (ZYX) -> rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def jacobian(q):
    """Geometric Jacobian (6x6): rows 0-2 linear velocity, rows 3-5 angular velocity."""
    _, frames = forward_kinematics(q)
    p_e = frames[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z = frames[i][:3, 2]
        p = frames[i][:3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


def wrap_angle(q):
    """Wrap angles to [-pi, pi)."""
    return (np.asarray(q) + np.pi) % (2 * np.pi) - np.pi


def ik_jacobian(target_pos, q0, target_R=None, max_iter=300, tol=1e-5, damping=0.05):
    """
    Inverse Kinematics - Jacobian method (Damped Least Squares).
    target_R = None  -> position only (3 equations, 6 unknowns)
    target_R = 3x3   -> full pose (position + orientation)
    Returns q, final position error (m), number of iterations, converged flag.
    """
    q = np.array(q0, dtype=float)
    err_norm = np.inf
    for it in range(1, max_iter + 1):
        T, _ = forward_kinematics(q)
        e_pos = target_pos - T[:3, 3]
        if target_R is None:
            e = e_pos
            J = jacobian(q)[:3]
        else:
            R = T[:3, :3]
            # orientation error (axis-angle approximation)
            e_rot = 0.5 * (np.cross(R[:, 0], target_R[:, 0])
                           + np.cross(R[:, 1], target_R[:, 1])
                           + np.cross(R[:, 2], target_R[:, 2]))
            e = np.concatenate([e_pos, e_rot])
            J = jacobian(q)
        err_norm = np.linalg.norm(e)
        if err_norm < tol:
            return wrap_angle(q), np.linalg.norm(e_pos), it, True
        # dq = J^T (J J^T + lambda^2 I)^-1 e
        JJt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
        dq = J.T @ np.linalg.solve(JJt, e)
        q = q + dq
    T, _ = forward_kinematics(q)
    return wrap_angle(q), np.linalg.norm(target_pos - T[:3, 3]), max_iter, False


def ik_analytic(T06):
    """
    Inverse Kinematics - Geometric / Algebraic closed-form solution for UR5.
    Returns an (N, 6) array with all valid solutions (up to 8).
    """
    d1, a2, a3, d4, d5, d6 = D[0], A[1], A[2], D[3], D[4], D[5]
    solutions = []
    p06 = T06[:3, 3]
    # wrist-2 center (origin of frame 5)
    p05 = p06 - d6 * T06[:3, 2]

    # ---- q1 (shoulder left / right) ----
    r = np.hypot(p05[0], p05[1])
    if r < abs(d4):
        return np.empty((0, 6))
    psi = np.arctan2(p05[1], p05[0])
    phi = np.arccos(np.clip(d4 / r, -1, 1))
    for q1 in (psi + phi + np.pi / 2, psi - phi + np.pi / 2):
        # ---- q5 (wrist up / down) ----
        c5 = (p06[0] * np.sin(q1) - p06[1] * np.cos(q1) - d4) / d6
        if abs(c5) > 1 + 1e-9:
            continue
        acos5 = np.arccos(np.clip(c5, -1, 1))
        for q5 in (acos5, -acos5):
            s5 = np.sin(q5)
            # ---- q6 ----
            T60 = np.linalg.inv(T06)
            X60, Y60 = T60[:3, 0], T60[:3, 1]
            if abs(s5) < 1e-8:
                q6 = 0.0  # singular: q6 is free
            else:
                q6 = np.arctan2((-X60[1] * np.sin(q1) + Y60[1] * np.cos(q1)) / s5,
                                (X60[0] * np.sin(q1) - Y60[0] * np.cos(q1)) / s5)
            # ---- planar 3R problem for q2, q3, q4 ----
            T01 = dh_matrix(q1, D[0], A[0], ALPHA[0])
            T45 = dh_matrix(q5, D[4], A[4], ALPHA[4])
            T56 = dh_matrix(q6, D[5], A[5], ALPHA[5])
            T14 = np.linalg.inv(T01) @ T06 @ np.linalg.inv(T45 @ T56)
            p13 = T14[:3, 3] - d4 * T14[:3, 1]
            L2 = p13 @ p13
            c3 = (L2 - a2 ** 2 - a3 ** 2) / (2 * a2 * a3)
            if abs(c3) > 1 + 1e-9:
                continue
            acos3 = np.arccos(np.clip(c3, -1, 1))
            # ---- q3 (elbow up / down) ----
            for q3 in (acos3, -acos3):
                q2 = -np.arctan2(p13[1], -p13[0]) + np.arcsin(
                    np.clip(a3 * np.sin(q3) / np.sqrt(L2), -1, 1))
                T12 = dh_matrix(q2, D[1], A[1], ALPHA[1])
                T23 = dh_matrix(q3, D[2], A[2], ALPHA[2])
                T34 = np.linalg.inv(T12 @ T23) @ T14
                q4 = np.arctan2(T34[1, 0], T34[0, 0])
                solutions.append(wrap_angle([q1, q2, q3, q4, q5, q6]))
    return np.array(solutions) if solutions else np.empty((0, 6))
