"""纯函数指标库：输入合成/采集的 Record，输出可 JSON 序列化的 dict。"""

import numpy as np

from .constants import (
    CONTROL_HZ,
    FALL_PERSIST_S,
    FALL_ROLL_PITCH_DEG,
    FALL_Z_M,
    FALL_Z_PERSIST_S,
    RECOVER_DEG,
    RECOVER_PERSIST_S,
    STEADY_SKIP_S,
)

# ---------------------------------------------------------------- 姿态/速度


def _attitude_rad(quat):
    """四元数 (w, x, y, z) -> (roll, pitch, yaw) 弧度；支持 (4,) 与 (n, 4)。"""
    arr = np.asarray(quat, dtype=float)
    single = arr.ndim == 1
    q = arr.reshape(1, 4) if single else arr
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw, single


def attitude_deg(quat):
    """四元数 -> (roll, pitch, yaw) 度；(4,) 入参返回 float，(n,4) 返回数组。"""
    roll, pitch, yaw, single = _attitude_rad(quat)
    if single:
        return (float(np.degrees(roll[0])),
                float(np.degrees(pitch[0])),
                float(np.degrees(yaw[0])))
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def body_velocity(rec):
    """自由关节世界速度按偏航逆旋转到机体系，返回 (n, 2) 的 (vx, vy)。"""
    _, _, yaw, _ = _attitude_rad(rec.quat)
    vx_world = np.asarray(rec.qvel, dtype=float)[:, 0]
    vy_world = np.asarray(rec.qvel, dtype=float)[:, 1]
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    return np.stack(
        [cos_yaw * vx_world + sin_yaw * vy_world,
         -sin_yaw * vx_world + cos_yaw * vy_world],
        axis=1,
    )


# ---------------------------------------------------------------- 公共辅助


def _control_dt(t):
    if t.size < 2:
        return 0.0
    return float(np.median(np.diff(t)))


def _steady_segments(t, windows, skip_s=STEADY_SKIP_S):
    """每段窗口裁掉起点 + skip_s，返回非空采样下标列表。"""
    segments = []
    for start, end in windows:
        idx = np.flatnonzero((t >= start + skip_s) & (t < end))
        if idx.size:
            segments.append(idx)
    return segments


def _wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _insufficient(fields):
    out = {"status": "insufficient_data"}
    out.update({name: None for name in fields})
    return out


def aggregate(values):
    """跨试验汇总：mean/std(ddof=0)/min/max/n；空输入返回 n=0。"""
    arr = np.asarray([float(v) for v in values], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": n,
    }


# ---------------------------------------------------------------- 指令追踪


def _error_stats(err):
    return {
        "mean": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
    }


def tracking(rec, windows, skip_s=STEADY_SKIP_S):
    """速度误差 (mean/mae/rmse) 与偏航方向误差 (mae/peak, deg)。

    skip_s 缺省裁掉窗口前 2 s（段内收敛）；延迟场景传 0 表示窗口即统计区间。
    """
    t = np.asarray(rec.t, dtype=float)
    velocity = body_velocity(rec)
    _, _, yaw, _ = _attitude_rad(rec.quat)
    cmd = np.asarray(rec.cmd, dtype=float)

    vx_errors, vy_errors, dir_errors = [], [], []
    for start, end in windows:
        in_window = np.flatnonzero((t >= start) & (t < end))
        if in_window.size == 0:
            continue
        steady = in_window[t[in_window] >= start + skip_s]
        if steady.size == 0:
            continue

        vx_errors.append(velocity[steady, 0] - cmd[steady, 0])
        vy_errors.append(velocity[steady, 1] - cmd[steady, 1])

        # 偏航参考从窗口起点积分 cmd_wz，起点与实测对齐。
        window_t = t[in_window]
        wz = cmd[in_window, 2]
        yaw_ref = yaw[in_window[0]] + np.concatenate(
            ([0.0], np.cumsum(wz[:-1] * np.diff(window_t))))
        error = _wrap_angle(yaw[in_window] - yaw_ref)
        dir_errors.append(error[window_t >= start + STEADY_SKIP_S])

    if not vx_errors:
        return _insufficient(["vx", "vy", "direction"])

    vx_error = np.concatenate(vx_errors)
    vy_error = np.concatenate(vy_errors)
    dir_error = np.concatenate(dir_errors)
    return {
        "status": "ok",
        "vx": _error_stats(vx_error),
        "vy": _error_stats(vy_error),
        "direction": {
            "mae_deg": float(np.degrees(np.mean(np.abs(dir_error)))),
            "peak_deg": float(np.degrees(np.max(np.abs(dir_error)))),
        },
    }


# ---------------------------------------------------------------- 稳定性


def _vibration_rms(dq_segment, dt, smooth_s=0.1):
    """加速度 (diff(dq)/dt) 减去 0.1 s 滑动平均后的逐关节 RMS 均值。"""
    if dq_segment.shape[0] < 2 or dt <= 0.0:
        return None
    accel = np.diff(dq_segment, axis=0) / dt
    width = max(1, int(round(smooth_s / dt)))
    kernel = np.ones(width) / width
    smoothed = np.apply_along_axis(
        lambda column: np.convolve(column, kernel, mode="same"), 0, accel)
    residual = accel - smoothed
    per_joint_rms = np.sqrt(np.mean(residual * residual, axis=0))
    return float(np.mean(per_joint_rms))


def stability(rec, windows):
    """稳态窗口内 roll/pitch 的均值与标准差，以及关节震动 RMS。"""
    t = np.asarray(rec.t, dtype=float)
    roll, pitch, _, _ = _attitude_rad(rec.quat)
    roll_deg = np.degrees(roll)
    pitch_deg = np.degrees(pitch)
    segments = _steady_segments(t, windows)
    if not segments:
        return _insufficient(["roll_deg", "pitch_deg", "joint_vibration_rad_s2"])

    actuated = np.asarray(rec.actuated_idx, dtype=int)
    dq = np.asarray(rec.qvel, dtype=float)[:, 6 + actuated]
    dt = _control_dt(t)
    vibrations = [
        value for value in (_vibration_rms(dq[idx], dt) for idx in segments)
        if value is not None
    ]

    rows = np.concatenate(segments)
    return {
        "status": "ok",
        "roll_deg": {
            "mean": float(roll_deg[rows].mean()),
            "std": float(roll_deg[rows].std(ddof=0)),
        },
        "pitch_deg": {
            "mean": float(pitch_deg[rows].mean()),
            "std": float(pitch_deg[rows].std(ddof=0)),
        },
        "joint_vibration_rad_s2": aggregate(vibrations),
    }


# ---------------------------------------------------------------- 步态


def gait(rec, target_period_s):
    """左脚触地上升沿间隔中位数；上升沿不足 2 个判数据不足。"""
    t = np.asarray(rec.t, dtype=float)
    left_contact = np.asarray(rec.foot_contact, dtype=bool)[:, 0]
    rising = left_contact & ~np.concatenate(([False], left_contact[:-1]))
    onsets = t[rising]
    if onsets.size < 2:
        return {
            "status": "insufficient_data",
            "period_s": None,
            "period_error_s": None,
            "target_period_s": float(target_period_s),
            "n_onsets": int(onsets.size),
        }

    period_s = float(np.median(np.diff(onsets)))
    return {
        "status": "ok",
        "period_s": period_s,
        "period_error_s": abs(period_s - float(target_period_s)),
        "target_period_s": float(target_period_s),
        "n_onsets": int(onsets.size),
    }


# ---------------------------------------------------------------- 经济性


def economy(rec, windows):
    """稳态窗口内受控关节机械功率、累计能量与力矩统计。"""
    t = np.asarray(rec.t, dtype=float)
    segments = _steady_segments(t, windows)
    if not segments:
        return _insufficient(
            ["power_mean_w", "energy_j", "tau_mean_nm", "tau_rms_nm",
             "per_joint_mean_nm"])

    rows = np.concatenate(segments)
    actuated = np.asarray(rec.actuated_idx, dtype=int)
    tau = np.asarray(rec.tau, dtype=float)[rows][:, actuated]
    dq = np.asarray(rec.qvel, dtype=float)[rows][:, 6 + actuated]
    power = np.sum(np.abs(tau * dq), axis=1)
    # 每个采样代表 [t_i, t_i + dt) 上的功率（左矩形，尾部不丢），恒功率时 E=P*T。
    energy_j = float(power.sum() * _control_dt(t))

    return {
        "status": "ok",
        "power_mean_w": float(power.mean()),
        "energy_j": energy_j,
        "tau_mean_nm": float(np.mean(np.abs(tau))),
        "tau_rms_nm": float(np.sqrt(np.mean(tau * tau))),
        "per_joint_mean_nm": [float(value) for value in np.mean(np.abs(tau), axis=0)],
    }


# ---------------------------------------------------------------- 跌倒判定


def _first_sustained_time(mask, t, duration_s):
    """mask 连续为真的第一个时段起点（该时段跨度 >= duration_s）；无则 None。"""
    mask = np.asarray(mask, dtype=bool)
    i = 0
    while i < mask.size:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < mask.size and mask[i]:
            i += 1
        if t[i - 1] - t[start] >= duration_s - 1e-9:
            return float(t[start])
    return None


def detect_fall(rec):
    """首个满足跌倒条件并持续的采样时刻（秒）；不满足返回 None。"""
    t = np.asarray(rec.t, dtype=float)
    if t.size == 0:
        return None

    roll, pitch, _, _ = _attitude_rad(rec.quat)
    tilted = (np.abs(np.degrees(roll)) > FALL_ROLL_PITCH_DEG) \
        | (np.abs(np.degrees(pitch)) > FALL_ROLL_PITCH_DEG)
    low = np.asarray(rec.qpos, dtype=float)[:, 2] < FALL_Z_M
    nonfoot = np.asarray(rec.floor_nonfoot_contact, dtype=bool)

    candidates = (
        _first_sustained_time(tilted, t, FALL_PERSIST_S),
        _first_sustained_time(low, t, FALL_Z_PERSIST_S),
        _first_sustained_time(nonfoot, t, FALL_PERSIST_S),
    )
    times = [value for value in candidates if value is not None]
    return min(times) if times else None


# ---------------------------------------------------------------- 抗干扰


def robustness(rec, pulse_window, fall_time=None):
    """脉冲窗口内最大姿态偏移，以及脉冲结束到恢复稳定的时长。

    恢复口径：|roll|,|pitch| <= RECOVER_DEG 连续 RECOVER_PERSIST_S；时间从脉冲
    结束时刻算起（设计 §5.2）。跌倒之后的姿态不再算作“恢复”。
    """
    t = np.asarray(rec.t, dtype=float)
    roll, pitch, _, _ = _attitude_rad(rec.quat)
    roll_deg = np.abs(np.degrees(roll))
    pitch_deg = np.abs(np.degrees(pitch))

    start, end = float(pulse_window[0]), float(pulse_window[1])
    in_pulse = (t >= start) & (t < end)
    if not in_pulse.any():
        return {"status": "insufficient_data", "peak_roll_deg": None,
                "peak_pitch_deg": None, "recovery_s": None}

    after = t >= end
    if fall_time is not None:
        after &= t < float(fall_time)
    settled = (roll_deg <= RECOVER_DEG) & (pitch_deg <= RECOVER_DEG) & after
    recovered_at = _first_sustained_time(settled, t, RECOVER_PERSIST_S)

    return {
        "status": "ok" if recovered_at is not None else "unrecovered",
        "peak_roll_deg": float(roll_deg[in_pulse].max()),
        "peak_pitch_deg": float(pitch_deg[in_pulse].max()),
        "recovery_s": None if recovered_at is None else recovered_at - end,
    }


# ---------------------------------------------------------------- 阶梯结果


def payload_result(levels):
    """配重阶梯（升序）的单次试验结论：最大通过配重与该级姿态统计。

    worst_pass_kg 在单次试验内等于 max_pass_kg；跨试验的最差 trial 由
    runner 取 min（见设计 §5.1）。
    """
    levels = list(levels)
    passed = [level for level in levels if level.get("valid")]
    max_pass = max((level["kg"] for level in passed), default=None)
    best = max(passed, key=lambda level: level["kg"]) if passed else None
    return {
        "max_pass_kg": max_pass,
        "worst_pass_kg": max_pass,
        "capped": bool(levels) and all(level.get("valid") for level in levels),
        "stability_at_max": None if best is None else {
            "kg": best["kg"],
            "roll_deg": best.get("roll_deg"),
            "pitch_deg": best.get("pitch_deg"),
        },
    }


def latency_result(levels):
    """延迟阶梯（升序控制步）的单次试验结论；时间按 50 Hz 控制步换算成 ms。"""
    levels = list(levels)
    passed = [level for level in levels if level.get("valid")]
    max_pass_steps = max((level["steps"] for level in passed), default=None)
    return {
        "max_pass_steps": max_pass_steps,
        "max_pass_ms": None if max_pass_steps is None
        else max_pass_steps * 1000.0 / CONTROL_HZ,
        "worst_pass_steps": max_pass_steps,
        "capped": bool(levels) and all(level.get("valid") for level in levels),
    }
