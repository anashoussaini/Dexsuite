"""Helpers shared by the door experts (``turn_doorknob``, ``turn_key``, ``insert_key``, ``unlock_and_open_door``)."""

from __future__ import annotations

import math

import numpy as np

from scripts.contactbench.experts._common import axis_angle, mat_to_quat, np1, quat_to_mat


def leaf_top(env, point, axis, radius: float) -> float:
    """Height along ``axis`` of the highest collision geometry of the door's leaf whose bounding box is centred
    within ``radius`` of the line through ``point`` along ``axis``: the module housing or the lock's cone that the
    fingertips must clear (the leaf lies flat, ``axis`` is about world up)."""
    top = -np.inf
    for g in env.door.entity.get_link("leaf").geoms:
        box = np1(g.get_AABB()).reshape(2, 3)
        c = 0.5 * (box[0] + box[1]) - point
        if np.linalg.norm(c - axis * float(c @ axis)) < radius:
            top = max(top, float(box[1] @ axis))
    return top


def wrist_joint(env) -> tuple[float, float, float]:
    """The arm's last joint (the wrist's roll): its measured angle, lower and upper limit (rad)."""
    arm = env.robot.arm_ent
    i = len(env.robot.arm_ctrl.dofs_idx) - 1
    q = np1(arm.get_dofs_position())[i]
    lo, hi = (np1(x)[i] for x in arm.get_dofs_limit())
    return float(q), float(lo), float(hi)


def turn_toward(q0, q1, s: float) -> np.ndarray:
    """The orientation a fraction ``s`` of the way from quaternion ``q0`` to ``q1``, about the axis of the rotation
    between them."""
    R0, R1 = quat_to_mat(q0), quat_to_mat(q1)
    Rr = R1 @ R0.T
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(Rr)) - 1.0) / 2.0)))
    if ang < 1e-9:
        return np.asarray(q1, float)
    if math.sin(ang) > 1e-6:
        axis = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2.0 * math.sin(ang))
    else:                                   # a half turn: the axis is the eigenvector of Rr for eigenvalue 1
        w, v = np.linalg.eigh(0.5 * (Rr + Rr.T))
        axis = v[:, int(np.argmax(w))]
    return mat_to_quat(axis_angle(axis, s * ang) @ R0)
