"""The 6-axis IK of kinematics6.py, compiled with numba: the same steps, 10 to 20 times faster (0.1 to 0.2 ms a call),
and it releases the interpreter (`nogil`) while it runs, so the camera threads go on meanwhile.

kinematics6.py stays the reference and the fallback (no numba, or MAMI_IK_JIT=0); tests/test_kinematics6.py checks that
both give the same joints. Each function here mirrors the method of `Chain6` or `ArmKinematics6` of the same name, on
arrays instead of plain-float tuples, with NaN for "no solution" where those return None.

The chain is passed as one tuple, `data` (see `chain_data`). numba compiles on the first call, which takes some
seconds; the result is cached on disk (`cache=True`), so later starts load it in a fraction of a second. `warm_up`
does that first call off the control thread; until it is done the IK uses kinematics6.py.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading

import numpy as np

try:
    if os.environ.get("MAMI_IK_JIT", "1") == "0":
        raise ImportError("MAMI_IK_JIT=0")
    from numba import njit

    AVAILABLE = True
except ImportError:  # the fallback: kinematics6.py alone
    AVAILABLE = False

    def njit(*args, **kwargs):  # noqa: ARG001 - the decorator's signature
        return lambda f: f


READY = threading.Event()  # set once the compiled code is loaded (or compiled) and gave the reference result
COMPILE_HERE = "MAMI_IK_JIT_COMPILE_HERE"  # set in the process that compiles
_lock = threading.Lock()
_started = False


# ---------------------------------------------------------------------------------------------------- 3-vectors, 3x3
@njit(cache=True, nogil=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, nogil=True)
def _cross(a, b):
    out = np.empty(3)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out


@njit(cache=True, nogil=True)
def _mv(R, v):
    out = np.empty(3)
    for i in range(3):
        out[i] = R[i, 0] * v[0] + R[i, 1] * v[1] + R[i, 2] * v[2]
    return out


@njit(cache=True, nogil=True)
def _mtv(R, v):
    """R^T v"""
    out = np.empty(3)
    for i in range(3):
        out[i] = R[0, i] * v[0] + R[1, i] * v[1] + R[2, i] * v[2]
    return out


@njit(cache=True, nogil=True)
def _mm(A, B):
    n, m, k = A.shape[0], B.shape[1], A.shape[1]
    out = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += A[i, t] * B[t, j]
            out[i, j] = s
    return out


@njit(cache=True, nogil=True)
def _rot(w, th):
    """Rotation by th about the unit axis w (Rodrigues)."""
    x, y, z = w[0], w[1], w[2]
    c, s = math.cos(th), math.sin(th)
    C = 1.0 - c
    R = np.empty((3, 3))
    R[0, 0], R[0, 1], R[0, 2] = c + x * x * C, x * y * C - z * s, x * z * C + y * s
    R[1, 0], R[1, 1], R[1, 2] = y * x * C + z * s, c + y * y * C, y * z * C - x * s
    R[2, 0], R[2, 1], R[2, 2] = z * x * C - y * s, z * y * C + x * s, c + z * z * C
    return R


@njit(cache=True, nogil=True)
def _sp1(w, u, v):
    """Paden-Kahan 1: the angle about unit axis w that turns u toward v (NaN if either lies on the axis)."""
    u1 = u - w * _dot(w, u)
    v1 = v - w * _dot(w, v)
    if _dot(u1, u1) < 1e-16 or _dot(v1, v1) < 1e-16:
        return np.nan
    return math.atan2(_dot(w, _cross(u1, v1)), _dot(u1, v1))


@njit(cache=True, nogil=True)
def _wrap_near(th, ref):
    return ref + (th - ref + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------------- closed form
@njit(cache=True, nogil=True)
def _pan(W, P, w12, C, c4):
    out = np.empty(2)
    w2, p1 = W[1], P[0]
    k = _dot(w2, c4 - p1)
    u = C - p1
    A, B = _dot(w2, u), _dot(w12, u)
    rho = math.hypot(A, B)
    if rho < 1e-9:
        return out, 0
    phi, d = math.atan2(B, A), math.acos(max(-1.0, min(1.0, k / rho)))
    out[0], out[1] = _wrap_near(phi + d, 0.0), _wrap_near(phi - d, 0.0)
    return out, 2


@njit(cache=True, nogil=True)
def _arm(W, P, C, c4, q1):
    out = np.empty((2, 2))
    w1, w2, w3 = W[0], W[1], W[2]
    p1, p2, p3 = P[0], P[1], P[2]
    Cp = p1 + _mv(_rot(w1, -q1), C - p1)
    u, v = c4 - p3, p2 - p3
    u1, v1 = u - w3 * _dot(w3, u), v - w3 * _dot(w3, v)
    nu, nv = math.sqrt(_dot(u1, u1)), math.sqrt(_dot(v1, v1))
    if nu < 1e-9 or nv < 1e-9:
        return out, 0
    dz = _dot(w3, c4 - p2)
    d2 = Cp - p2
    dd = max(_dot(d2, d2) - dz * dz, 0.0)
    cb = max(-1.0, min(1.0, (nu * nu + nv * nv - dd) / (2 * nu * nv)))
    th0, b = math.atan2(_dot(w3, _cross(u1, v1)), _dot(u1, v1)), math.acos(cb)
    n = 0
    for i in range(2 if b > 1e-9 else 1):
        q3 = (th0 - b if i == 0 else th0 + b) if b > 1e-9 else th0
        pe = p3 + _mv(_rot(w3, q3), u)
        q2 = _sp1(w2, pe - p2, d2)
        if not math.isnan(q2):
            out[n, 0], out[n, 1] = _wrap_near(q2, 0.0), _wrap_near(q3, 0.0)
            n += 1
    return out, n


@njit(cache=True, nogil=True)
def _wrist(W, w45, Rw, q4_ref):
    out = np.empty((2, 3))
    w4, w5, w6 = W[3], W[4], W[5]
    t = _mv(Rw, w6)
    c = _dot(w4, w5)
    den = 1 - c * c
    a = (_dot(w4, t) - c * _dot(w5, w6)) / den
    b = (_dot(w5, w6) - c * _dot(w4, t)) / den
    g = math.sqrt(max((1 - a * a - b * b - 2 * a * b * c) / _dot(w45, w45), 0.0))
    n = 0
    for i in range(2 if g > 1e-12 else 1):
        gs = (g if i == 0 else -g) if g > 1e-12 else 0.0
        z = w4 * a + w5 * b + w45 * gs
        q5 = _sp1(w5, w6, z)
        q4 = _sp1(w4, z, t)
        if math.isnan(q5):
            continue
        if math.isnan(q4):  # wrist straight along the roll axis: the bend has no direction, keep the roll
            q4 = q4_ref
        R45 = _mm(_rot(w4, q4), _rot(w5, q5))
        q6 = _sp1(w6, w5, _mtv(R45, _mv(Rw, w5)))
        if not math.isnan(q6):
            out[n, 0], out[n, 1], out[n, 2] = q4, q5, q6
            n += 1
    return out, n


@njit(cache=True, nogil=True)
def _target(c_tip, M, T):
    R = np.ascontiguousarray(T[:3, :3])
    C = _mv(R, c_tip) + T[:3, 3]
    Rt = _mm(R, np.ascontiguousarray(M[:3, :3].T))
    return C, Rt


@njit(cache=True, nogil=True)
def _r123(W, q1, q2, q3):
    return _mm(_mm(_rot(W[0], q1), _rot(W[1], q2)), _rot(W[2], q3))


@njit(cache=True, nogil=True)
def _c4(W, P, c, q4):
    return P[3] + _mv(_rot(W[3], q4), c - P[3])


@njit(cache=True, nogil=True)
def _branches(data, T, q_ref):
    Ts, AX, T_tip, lower, upper, W, P, c, c_tip, M, w12, w45 = data
    out = np.empty((8, 6))
    C, Rt = _target(c_tip, M, T)
    r4 = q_ref[3]
    c4 = _c4(W, P, c, r4)
    pans, npan = _pan(W, P, w12, C, c4)
    n = 0
    for i in range(npan):
        q1 = pans[i]
        arms, narm = _arm(W, P, C, c4, q1)
        for j in range(narm):
            q2, q3 = arms[j, 0], arms[j, 1]
            wr, nw = _wrist(W, w45, _mm(_r123(W, q1, q2, q3).T.copy(), Rt), r4)
            for k in range(nw):
                out[n, 0], out[n, 1], out[n, 2] = q1, q2, q3
                out[n, 3], out[n, 4], out[n, 5] = wr[k, 0], wr[k, 1], wr[k, 2]
                n += 1
    return out, n


@njit(cache=True, nogil=True)
def _refine(data, q_in, T, passes):
    Ts, AX, T_tip, lower, upper, W, P, c, c_tip, M, w12, w45 = data
    C, Rt = _target(c_tip, M, T)
    q = q_in.copy()
    for _ in range(passes):
        c4 = _c4(W, P, c, q[3])
        pans, npan = _pan(W, P, w12, C, c4)
        if npan == 0:
            break
        q1, bd = pans[0], np.inf
        for i in range(npan):
            d = abs(_wrap_near(pans[i], q[0]) - q[0])
            if d < bd:
                q1, bd = pans[i], d
        arms, narm = _arm(W, P, C, c4, q1)
        if narm == 0:
            break
        q2, q3, bd = arms[0, 0], arms[0, 1], np.inf
        for i in range(narm):
            d = abs(_wrap_near(arms[i, 0], q[1]) - q[1]) + abs(_wrap_near(arms[i, 1], q[2]) - q[2])
            if d < bd:
                q2, q3, bd = arms[i, 0], arms[i, 1], d
        wr, nw = _wrist(W, w45, _mm(_r123(W, q1, q2, q3).T.copy(), Rt), q[3])
        if nw == 0:
            break
        best, bd = 0, np.inf
        for i in range(nw):
            d = 0.0
            for k in range(3):
                d += abs(_wrap_near(wr[i, k], q[3 + k]) - q[3 + k])
            if d < bd:
                best, bd = i, d
        q4, q5, q6 = wr[best, 0], wr[best, 1], wr[best, 2]
        moved = abs(_wrap_near(q4, q[3]) - q[3])
        q[0], q[1], q[2], q[3], q[4], q[5] = q1, q2, q3, q4, q5, q6
        if moved < 1e-9:
            break
    return q


# ---------------------------------------------------------------------------------------------------- numeric
@njit(cache=True, nogil=True)
def _frames(data, q):
    Ts, AX, T_tip, lower, upper, W, P, c, c_tip, M, w12, w45 = data
    out = np.empty((6, 4, 4))
    T = np.eye(4)
    for i in range(6):
        T = _mm(T, Ts[i])
        out[i] = T
        R = np.eye(4)
        R[:3, :3] = _rot(AX[i], q[i])
        T = _mm(T, R)
    return out, _mm(T, T_tip)


@njit(cache=True, nogil=True)
def fk(data, q):
    return _frames(data, q)[1]


@njit(cache=True, nogil=True)
def _jacobian(data, q):
    AX = data[1]
    frames, tip = _frames(data, q)
    J = np.empty((6, 6))
    for i in range(6):
        F = frames[i]
        w = _mv(np.ascontiguousarray(F[:3, :3]), AX[i])
        J[:3, i] = _cross(w, tip[:3, 3] - F[:3, 3])
        J[3:, i] = w
    return J, tip


@njit(cache=True, nogil=True)
def _rotvec_halfturn(R):
    """Rotation vector of R near half a turn, through the quaternion (Shepperd; w >= 0), as scipy does."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    m = max(tr, R[0, 0], R[1, 1], R[2, 2])
    if m == tr:
        w = math.sqrt(1 + tr) / 2
        x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    elif m == R[0, 0]:
        x = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) / 2
        w, y, z = (R[2, 1] - R[1, 2]) / (4 * x), (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)
    elif m == R[1, 1]:
        y = math.sqrt(1 - R[0, 0] + R[1, 1] - R[2, 2]) / 2
        w, x, z = (R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), (R[1, 2] + R[2, 1]) / (4 * y)
    else:
        z = math.sqrt(1 - R[0, 0] - R[1, 1] + R[2, 2]) / 2
        w, x, y = (R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z)
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    n = math.sqrt(x * x + y * y + z * z)
    out = np.zeros(3)
    if n < 1e-12:
        return out
    a = 2 * math.atan2(n, w) / n
    out[0], out[1], out[2] = x * a, y * a, z * a
    return out


@njit(cache=True, nogil=True)
def _log(R):
    v = np.empty(3)
    v[0], v[1], v[2] = 0.5 * (R[2, 1] - R[1, 2]), 0.5 * (R[0, 2] - R[2, 0]), 0.5 * (R[1, 0] - R[0, 1])
    s, c = math.sqrt(_dot(v, v)), (R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2
    th = math.atan2(s, c)
    if s > 1e-6:
        return v * (th / s)
    if c > 0:
        return v
    return _rotvec_halfturn(R)


@njit(cache=True, nogil=True)
def error(T, tip):
    """[position; rotation vector] from tip to T (base frame)."""
    e = np.empty(6)
    e[:3] = T[:3, 3] - tip[:3, 3]
    e[3:] = _log(_mm(np.ascontiguousarray(T[:3, :3]), np.ascontiguousarray(tip[:3, :3].T)))
    return e


@njit(cache=True, nogil=True)
def _clamp(q, lower, upper):
    out = np.empty(6)
    for i in range(6):
        out[i] = min(max(q[i], lower[i]), upper[i])
    return out


@njit(cache=True, nogil=True)
def _step(data, q_in, T, iters, rot_scale, damping):
    lower, upper = data[3], data[4]
    Wt = np.array([1.0, 1.0, 1.0, rot_scale, rot_scale, rot_scale])
    eps, lam_max = 0.04, 0.02
    q = q_in.copy()
    for _ in range(iters):
        J, tip = _jacobian(data, q)
        e = error(T, tip) * Wt
        if _dot6(e, e) < 1e-14:
            break
        Jw = np.empty((6, 6))
        for i in range(6):
            for j in range(6):
                Jw[i, j] = J[i, j] * Wt[i]
        lam2 = 1e-12
        if damping:
            s_min = np.linalg.svd(Jw)[1][-1]
            if s_min < eps:
                lam2 += lam_max**2 * (1 - (s_min / eps) ** 2)
        A = _mm(Jw, Jw.T.copy())
        for i in range(6):
            A[i, i] += lam2
        x = np.linalg.solve(A, e)
        dq = np.zeros(6)
        for j in range(6):
            for i in range(6):
                dq[j] += Jw[i, j] * x[i]
        q = _clamp(q + dq, lower, upper)
    return q


@njit(cache=True, nogil=True)
def _dot6(a, b):
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s


@njit(cache=True, nogil=True)
def _fit_limits(q, ref, lo, hi):
    """Each angle turned by whole turns into [lo, hi], nearest ref; ok False if one cannot."""
    out = np.empty(6)
    for i in range(6):
        best, bd = np.nan, np.inf
        for k in (-1, 0, 1):
            x = q[i] + k * 2 * math.pi
            if lo[i] - 1e-6 <= x <= hi[i] + 1e-6 and abs(x - ref[i]) < bd:
                best, bd = x, abs(x - ref[i])
        if math.isnan(best):
            return out, False
        out[i] = best
    return out, True


@njit(cache=True, nogil=True)
def _exact(data, T, q, ref, exact_pos, exact_rot, rot_scale):
    lower, upper = data[3], data[4]
    f, ok = _fit_limits(_refine(data, q, T, 3), ref, lower, upper)
    if not ok:
        return f, False
    f = _step(data, f, T, 6, rot_scale, False)
    e = error(T, fk(data, f))
    return f, _dot(e[:3], e[:3]) < exact_pos**2 and _dot(e[3:], e[3:]) < exact_rot**2


@njit(cache=True, nogil=True)
def _toward(data, q, T, turn, damp_pos, damp_rot):
    """Chain6._toward."""
    lower, upper = data[3], data[4]
    J, tip = _jacobian(data, q)
    e = error(T, tip)
    a = math.sqrt(_dot(e[3:], e[3:]))
    if a > turn:
        e[3:] *= turn / a
    free, dq = np.ones(6), np.zeros(6)
    Jp, Jr = np.empty((3, 6)), np.empty((3, 6))
    for _ in range(6):
        ep, er = e[:3].copy(), e[3:].copy()
        for i in range(3):
            for j in range(6):
                Jp[i, j], Jr[i, j] = J[i, j] * free[j], J[3 + i, j] * free[j]
                ep[i] -= J[i, j] * dq[j]
                er[i] -= J[3 + i, j] * dq[j]
        JpT = Jp.T.copy()
        A = _mm(Jp, JpT)
        for i in range(3):
            A[i, i] += damp_pos
        P = _mm(JpT, np.linalg.inv(A))
        d = np.zeros(6)
        for i in range(6):
            for k in range(3):
                d[i] += P[i, k] * ep[k]
        if turn > 0:
            N = -_mm(P, Jp)
            for i in range(6):
                N[i, i] += 1.0
            for i in range(3):
                for j in range(6):
                    er[i] -= Jr[i, j] * d[j]
            B = _mm(Jr, N)
            BT = B.T.copy()
            A = _mm(B, BT)
            for i in range(3):
                A[i, i] += damp_rot
            y = np.linalg.solve(A, er)
            z = np.zeros(6)
            for i in range(6):
                for k in range(3):
                    z[i] += BT[i, k] * y[k]
            for i in range(6):
                for j in range(6):
                    d[i] += N[i, j] * z[j]
        x = q + dq + d * free
        over = False
        for i in range(6):
            if free[i] > 0 and (x[i] < lower[i] or x[i] > upper[i]):
                over = True
                dq[i] = min(max(x[i], lower[i]), upper[i]) - q[i]
                free[i] = 0.0
        if not over:
            return _clamp(x, lower, upper)
    return _clamp(q + dq, lower, upper)


@njit(cache=True, nogil=True)
def _off(data, q, T):
    e = error(T, fk(data, q))
    return math.sqrt(_dot(e[:3], e[:3])), math.sqrt(_dot(e[3:], e[3:]))


@njit(cache=True, nogil=True)
def _capped(ref, q, cap):
    m = np.max(np.abs(q - ref))
    return ref + (q - ref) * (cap / m) if m > cap else q


@njit(cache=True, nogil=True)
def _place(data, ref, T, iters, cap, turn0, damp_pos, damp_rot):
    """Chain6.place."""
    q = ref.copy()
    for _ in range(3):
        q = _toward(data, q, T, 0.0, damp_pos, damp_rot)
    q = _capped(ref, q, cap)
    dp, da = _off(data, q, T)
    turn = turn0
    for _ in range(iters):
        x = _toward(data, q, T, turn, damp_pos, damp_rot)
        for _ in range(2):
            x = _toward(data, x, T, 0.0, damp_pos, damp_rot)
        xp, xa = _off(data, x, T)
        if xp <= max(dp, 1e-4) and xa < da - 1e-4 and np.max(np.abs(x - ref)) <= cap:
            q, dp, da = x, xp, xa
            turn = min(turn * 1.5, 2 * turn0)
        else:
            turn /= 4
    return q


@njit(cache=True, nogil=True)
def _closer(data, T, q, ref, rot_scale):
    p, a = _off(data, q, T)
    p0, a0 = _off(data, ref, T)
    return p <= max(p0 + 1e-5, 1e-4) and p * p + (rot_scale * a) ** 2 < p0 * p0 + (rot_scale * a0) ** 2


@njit(cache=True, nogil=True)
def ik(data, ref_in, T, near_pos, near_rot, straight, cap, beyond, exact_pos, exact_rot, rot_scale,
       place_turn, place_pos, place_rot):  # fmt: skip
    """ArmKinematics6.ik on URDF radians: (q, tip pose, error)."""
    lower, upper = data[3], data[4]
    ref = _clamp(ref_in, lower, upper)
    e_now = error(T, fk(data, ref))
    near = _dot(e_now[:3], e_now[:3]) < near_pos**2 and _dot(e_now[3:], e_now[3:]) < near_rot**2

    # the branches in the order of their distance from the joints now; the first that is exact wins
    br, nb = _branches(data, T, ref)
    fitted = np.empty((8, 6))
    cost = np.empty(8)
    nr = 0
    for i in range(nb):
        f, ok = _fit_limits(br[i], ref, lower - beyond, upper + beyond)
        if ok:
            fitted[nr] = f
            d = f - ref
            cost[nr] = _dot6(d, d)
            nr += 1
    order = np.argsort(cost[:nr], kind="mergesort")  # stable, as Python's sort
    found = False
    best = ref.copy()
    for k in range(min(2, nr) if near else nr):
        q, ok = _exact(data, T, fitted[order[k]], ref, exact_pos, exact_rot, rot_scale)
        if ok:
            best, found = q, True
            break
    singular = found and np.max(np.abs(best - ref)) > cap
    if found and not (near and (singular or min(abs(best[4]), abs(ref[4])) < straight)):
        q = best
    else:
        iters, done, q = 6 if near else 12, False, ref
        if found:
            for k in range(2):
                q = _step(data, ref, T, iters, rot_scale, True) if k == 0 else best
                if near:
                    q = _capped(ref, q, cap)
                if not near or _closer(data, T, q, ref, rot_scale):
                    done = True
                    break
        if not done:
            q = _place(data, ref, T, iters, cap if near else np.inf, place_turn, place_pos, place_rot)
    tip = fk(data, q)
    return q, tip, error(T, tip)


@njit(cache=True, nogil=True)
def solutions(data, T, ref, beyond, exact_pos, exact_rot, rot_scale):
    """ArmKinematics6.exact: every exact solution within the limits, one per row, and how many."""
    lower, upper = data[3], data[4]
    br, nb = _branches(data, T, ref)
    out = np.empty((8, 6))
    n = 0
    for i in range(nb):
        f, ok = _fit_limits(br[i], ref, lower - beyond, upper + beyond)
        if not ok:
            continue
        q, ok = _exact(data, T, f, ref, exact_pos, exact_rot, rot_scale)
        if ok:
            out[n] = q
            n += 1
    return out, n


# ---------------------------------------------------------------------------------------------------- setup
def chain_data(chain) -> tuple:
    """A kinematics6.Chain6 as the tuple of arrays the functions here take."""
    f = lambda a: np.ascontiguousarray(a, dtype=np.float64)  # noqa: E731
    return (
        f(np.stack(chain.T)),
        f(np.stack(chain.axis)),
        f(chain.T_tip),
        f(chain.lower),
        f(chain.upper),
        f(np.array(chain._w)),
        f(np.array(chain._p)),
        f(np.array(chain._c)),
        f(chain.c_tip),
        f(chain.M),
        f(np.array(chain._w12)),
        f(np.array(chain._w45)),
    )


def _check(kin) -> str | None:
    """Runs the compiled IK once (compiling it, or loading it from the cache) against the reference; None if they
    agree, else why not."""
    try:
        q = {"shoulder_lift": -20.0, "elbow_flex": 30.0, "elbow_roll": 20.0, "wrist_flex": 50.0, "wrist_roll": 10.0}
        T = kin.chain.fk(kin._to_urdf(q | {"shoulder_pan": 5.0, "wrist_flex": 55.0}))
        ref, got = kin._ik_python(q, T), kin._ik_jit(q, T)
        if max(abs(got.q[j] - ref.q[j]) for j in ref.q) > 1e-6:
            return "it disagrees with the reference"
        v = kin._to_urdf(q)
        ref, got = kin._exact_python(T, v), kin._exact_jit(T, v)
        if len(ref) != len(got) or any(np.min(np.abs(got - s).max(1)) > 1e-6 for s in ref):
            return "its solutions disagree with the reference"
    except Exception as e:  # noqa: BLE001 - the reference IK goes on
        return f"{type(e).__name__}: {e}"
    return None


def warm_up(kin) -> None:
    """Makes the compiled IK ready, once per process, in a thread of its own: numba compiles in another process (it
    holds this one's interpreter for up to a minute the first time), this one then loads the result from the cache.
    READY is set when it gave the same joints as kinematics6.py on a test pose; until then, and if it fails, the IK
    stays on kinematics6.py."""
    global _started
    if not AVAILABLE or os.environ.get(COMPILE_HERE):  # compile_here does it there
        return
    with _lock:
        if _started:
            return
        _started = True

    def run():
        cmd = [sys.executable, "-c", "from mami_lab.robots import kinematics6_jit as m; m.compile_here()"]
        try:
            subprocess.run(cmd, env={**os.environ, COMPILE_HERE: "1"}, timeout=900, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            pass  # then it compiles here
        why = _check(kin)
        if why is None:
            READY.set()
        else:
            print(f"6-axis IK: the compiled one is not used ({why}); the reference goes on", file=sys.stderr)

    threading.Thread(target=run, name="ik6-jit", daemon=True).start()


def compile_here() -> None:
    """Compiles into numba's cache (the process warm_up starts)."""
    from mami_lab.robots.kinematics6 import ArmKinematics6

    why = _check(ArmKinematics6())
    if why:
        raise SystemExit(why)
