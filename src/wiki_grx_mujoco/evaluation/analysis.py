"""指标库：只吃 Recording 与窗口/标记，输出结构固定、可直接 JSON 化的 dict。

约定：
- 时间一律来自 `rec.t` / `rec.k`，函数不碰 env，也不读墙钟。
- 每个指标都返回完整结构；算不出来时 `status != "ok"`，字段保留为 None。
- 窗口是绝对控制步区间（`Window`），秒级参数按记录的控制周期换算。
"""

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
from .recording import Window

# ---------------------------------------------------------------- 姿态/速度


def _attitude_rad(quat):
    arr = np.asarray(quat, dtype=float)
    single = arr.ndim == 1
    q = arr.reshape(1, 4) if single else arr
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw, single


def attitude_deg(quat):
    """四元数 (w, x, y, z) -> (roll, pitch, yaw) 度。"""
    roll, pitch, yaw, single = _attitude_rad(quat)
    if single:
        return (float(np.degrees(roll[0])), float(np.degrees(pitch[0])),
                float(np.degrees(yaw[0])))
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def body_velocity(rec):
    """自由关节世界速度按偏航逆旋转到机体系，返回 (n, 2) 的 (vx, vy)。"""
    _, _, yaw, _ = _attitude_rad(rec.quat)
    vx_world = np.asarray(rec.qvel, dtype=float)[:, 0]
    vy_world = np.asarray(rec.qvel, dtype=float)[:, 1]
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    return np.stack(
        [cos_yaw * vx_world + sin_yaw * vy_world,
         -sin_yaw * vx_world + cos_yaw * vy_world],
        axis=1,
    )


# ---------------------------------------------------------------- 公共辅助


def control_dt(rec):
    """记录的控制周期（秒）；不足两帧时退化为 1/CONTROL_HZ。"""
    t = np.asarray(rec.t, dtype=float)
    if t.size < 2:
        return 1.0 / CONTROL_HZ
    return float(np.median(np.diff(t)))


def _skip_steps(rec, skip_s, window):
    if skip_s <= 0.0:
        return 0
    return min(len(window), int(round(skip_s / control_dt(rec))))


def steady_rows(rec, windows, skip_s=STEADY_SKIP_S):
    """每个窗口跳过起点后的 skip_s，返回非空的行号列表。"""
    rows = []
    for window in windows:
        skip = _skip_steps(rec, skip_s, window)
        if skip < len(window):
            rows.append(np.arange(window.start + skip, window.end))
    return rows


def _merge_rows(rows):
    return np.concatenate(rows) if rows else np.empty(0, dtype=int)


def aggregate(values):
    """跨试验汇总：mean/std(ddof=0)/min/max/n；空输入返回 n=0。"""
    arr = np.asarray([float(v) for v in values], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)),
            "min": float(arr.min()), "max": float(arr.max()), "n": n}


def _wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _insufficient(status, fields):
    out = {"status": status}
    out.update({name: None for name in fields})
    return out


# ---------------------------------------------------------------- 指令追踪


def _error_stats(err):
    if err.size == 0:
        return {"mean": None, "mae": None, "rmse": None}
    return {"mean": float(np.mean(err)), "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err * err)))}


def tracking(rec, windows, skip_s=STEADY_SKIP_S):
    """速度误差与偏航方向误差；方向参考由窗口起点实测 yaw 积分命令得到。"""
    fields = ["vx", "vy", "direction", "n_steps"]
    rows = steady_rows(rec, windows, skip_s)
    if not rows:
        return _insufficient("insufficient_data", fields)

    t = np.asarray(rec.t, dtype=float)
    velocity = body_velocity(rec)
    _, _, yaw, _ = _attitude_rad(rec.quat)
    cmd = np.asarray(rec.cmd, dtype=float)

    vx_errors, vy_errors, dir_errors = [], [], []
    for window in windows:
        skip = _skip_steps(rec, skip_s, window)
        if skip >= len(window):
            continue
        in_window = np.arange(window.start, window.end)
        window_t = t[in_window]
        wz = cmd[in_window, 2]
        yaw_ref = yaw[in_window[0]] + np.concatenate(
            ([0.0], np.cumsum(wz[:-1] * np.diff(window_t))))
        steady = in_window[skip - window.start:] if skip else in_window
        vx_errors.append(velocity[steady, 0] - cmd[steady, 0])
        vy_errors.append(velocity[steady, 1] - cmd[steady, 1])
        ref = yaw_ref[len(yaw_ref) - len(steady):]
        dir_errors.append(_wrap_angle(yaw[steady] - ref))

    if not vx_errors:
        return _insufficient("insufficient_data", fields)

    direction = np.concatenate(dir_errors)
    return {
        "status": "ok",
        "vx": _error_stats(np.concatenate(vx_errors)),
        "vy": _error_stats(np.concatenate(vy_errors)),
        "direction": {
            "mae_deg": float(np.degrees(np.mean(np.abs(direction)))),
            "peak_deg": float(np.degrees(np.max(np.abs(direction)))),
        },
        "n_steps": int(sum(len(rows_i) for rows_i in vx_errors)),
    }


# ---------------------------------------------------------------- 直线偏差


def _moving_average(values, window):
    """边缘填充的滑动平均，长度不变；window<=1 原样返回。"""
    if window <= 1 or values.size == 0:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, window - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def straightness(rec, window, skip_s=STEADY_SKIP_S, smooth_s=0.5):
    """直行段相对“起点位置 + 平均航向”参考直线的横向偏差。

    轨迹直接取 qpos 世界坐标，按 smooth_s 平滑后再算，避免步频侧摆抬高 RMS。
    参考航向取窗口开头 0.2 s 的 yaw 均值，避免单帧落在摆动峰值。
    """
    fields = ["cross_track_rms_m", "cross_track_max_m", "cross_track_final_m",
              "drift_per_meter", "path_angle_deg", "heading_mean_deg",
              "heading_std_deg", "distance_m", "n_steps"]
    skip = _skip_steps(rec, skip_s, window)
    rows = np.arange(window.start + skip, window.end)
    if rows.size < 2:
        return _insufficient("insufficient_data", fields)

    position = np.asarray(rec.qpos[rows, 0:2], dtype=float)
    if not np.all(np.isfinite(position)):
        raise ValueError("straightness: qpos 含非有限值")
    yaw = attitude_deg(rec.quat[rows])[2]  # attitude_deg 已返回角度

    dt = control_dt(rec)
    anchor_steps = max(1, int(round(0.2 / dt)))
    heading = np.radians(float(np.mean(yaw[:anchor_steps])))
    direction = np.array([np.cos(heading), np.sin(heading)])
    relative = position - position[0]
    forward = relative @ direction
    lateral = relative @ np.array([-direction[1], direction[0]])

    window_steps = max(1, int(round(smooth_s / dt)))
    lateral_smooth = _moving_average(lateral, window_steps)
    distance = float(forward[-1])
    if distance < 0.5:
        return _insufficient("insufficient_data", fields)

    heading_error = np.degrees(_wrap_angle(np.radians(yaw - yaw[0])))
    final = float(lateral[-1])
    return {
        "status": "ok",
        "cross_track_rms_m": float(np.sqrt(np.mean(lateral_smooth ** 2))),
        "cross_track_max_m": float(np.max(np.abs(lateral_smooth))),
        "cross_track_final_m": final,
        "drift_per_meter": abs(final) / distance,
        "path_angle_deg": float(np.degrees(np.arctan2(final, distance))),
        "heading_mean_deg": float(np.mean(heading_error)),
        "heading_std_deg": float(np.std(heading_error)),
        "distance_m": distance,
        "n_steps": int(rows.size),
    }


# ---------------------------------------------------------------- 稳定性


def _vibration_rms(dq_segment, dt, smooth_s=0.1):
    """加速度 diff(dq)/dt 减去 0.1 s 滑动平均后的逐关节 RMS 均值。"""
    if dq_segment.shape[0] < 2 or dt <= 0.0:
        return None
    accel = np.diff(dq_segment, axis=0) / dt
    width = max(1, int(round(smooth_s / dt)))
    kernel = np.ones(width) / width
    smoothed = np.apply_along_axis(
        lambda column: np.convolve(column, kernel, mode="same"), 0, accel)
    residual = accel - smoothed
    return float(np.mean(np.sqrt(np.mean(residual * residual, axis=0))))


def stability(rec, windows, skip_s=STEADY_SKIP_S):
    """稳态窗口内 roll/pitch 的均值与标准差，以及关节震动 RMS。"""
    fields = ["roll_deg", "pitch_deg", "joint_vibration_rad_s2", "n_steps"]
    rows = steady_rows(rec, windows, skip_s)
    if not rows:
        return _insufficient("insufficient_data", fields)

    roll, pitch, _, _ = _attitude_rad(rec.quat)
    dt = control_dt(rec)
    actuated = np.asarray(rec.actuated_idx, dtype=int)
    dq = np.asarray(rec.qvel, dtype=float)[:, 6 + actuated]
    vibrations = [v for v in (_vibration_rms(dq[rows_i], dt) for rows_i in rows)
                  if v is not None]
    merged = _merge_rows(rows)
    return {
        "status": "ok",
        "roll_deg": {"mean": float(np.degrees(roll[merged]).mean()),
                     "std": float(np.degrees(roll[merged]).std(ddof=0))},
        "pitch_deg": {"mean": float(np.degrees(pitch[merged]).mean()),
                      "std": float(np.degrees(pitch[merged]).std(ddof=0))},
        "joint_vibration_rad_s2": aggregate(vibrations),
        "n_steps": int(merged.size),
    }


# ---------------------------------------------------------------- 步态


def _onsets(mask, t):
    mask = np.asarray(mask, dtype=bool)
    rising = mask & ~np.concatenate(([False], mask[:-1]))
    return t[rising]


def gait(rec, target_period_s):
    """每只脚“触地到触地”的周期；至少两个完整周期才判有效。"""
    fields = ["period_s", "period_error_s", "n_cycles", "n_onsets"]
    t = np.asarray(rec.t, dtype=float)
    contacts = np.asarray(rec.foot_contact, dtype=bool)
    intervals = []
    n_onsets = 0
    for foot in range(contacts.shape[1] if contacts.ndim > 1 else 1):
        column = contacts[:, foot] if contacts.ndim > 1 else contacts
        onsets = _onsets(column, t)
        n_onsets += int(onsets.size)
        if onsets.size >= 2:
            intervals.extend(np.diff(onsets).tolist())

    out = {"target_period_s": float(target_period_s)}
    if len(intervals) < 2:
        out.update(_insufficient("insufficient_data", fields))
        out["n_onsets"] = n_onsets
        return out

    period_s = float(np.median(intervals))
    return {
        "status": "ok",
        "period_s": period_s,
        "period_error_s": abs(period_s - float(target_period_s)),
        "n_cycles": int(len(intervals)),
        "n_onsets": n_onsets,
        "target_period_s": float(target_period_s),
    }


# ---------------------------------------------------------------- 经济性


def economy(rec, windows, skip_s=STEADY_SKIP_S):
    """机械功率/能量：每个采样是一次零阶保持，节点处做梯形积分。"""
    fields = ["power_mean_w", "energy_j", "tau_mean_nm", "tau_rms_nm",
              "per_joint_mean_nm", "n_steps"]
    rows = steady_rows(rec, windows, skip_s)
    if not rows:
        return _insufficient("insufficient_data", fields)

    merged = _merge_rows(rows)
    actuated = np.asarray(rec.actuated_idx, dtype=int)
    tau = np.asarray(rec.tau, dtype=float)[merged][:, actuated]
    dq = np.asarray(rec.qvel, dtype=float)[merged][:, 6 + actuated]
    power = np.sum(np.abs(tau * dq), axis=1)

    t = np.asarray(rec.t, dtype=float)[merged]
    if t.size >= 2:
        energy_j = float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(t)))
        duration_s = float(t[-1] - t[0])
    else:
        energy_j, duration_s = 0.0, 0.0

    return {
        "status": "ok",
        "power_mean_w": None if duration_s <= 0.0 else energy_j / duration_s,
        "energy_j": energy_j,
        "tau_mean_nm": float(np.mean(np.abs(tau))),
        "tau_rms_nm": float(np.sqrt(np.mean(tau * tau))),
        "per_joint_mean_nm": [float(v) for v in np.mean(np.abs(tau), axis=0)],
        "n_steps": int(merged.size),
    }


# ---------------------------------------------------------------- 跌倒判定


def _first_sustained_span(mask, duration_s, dt):
    """mask 连续为真的首个时段起点行号；长度不足 duration_s 的不算。"""
    mask = np.asarray(mask, dtype=bool)
    i = 0
    while i < mask.size:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < mask.size and mask[i]:
            i += 1
        if (i - start) * dt >= duration_s - 1e-9:
            return start
    return None


def detect_fall(rec):
    """首个满足跌倒判据并持续的采样；返回 {t, step, reason} 或 None。"""
    if len(rec) == 0:
        return None
    t = np.asarray(rec.t, dtype=float)
    dt = control_dt(rec)
    roll, pitch, _, _ = _attitude_rad(rec.quat)
    tilted = (np.abs(np.degrees(roll)) > FALL_ROLL_PITCH_DEG) | \
             (np.abs(np.degrees(pitch)) > FALL_ROLL_PITCH_DEG)
    low = np.asarray(rec.qpos, dtype=float)[:, 2] < FALL_Z_M
    nonfoot = np.asarray(rec.floor_nonfoot_contact, dtype=bool)

    candidates = (
        ("tilt", _first_sustained_span(tilted, FALL_PERSIST_S, dt)),
        ("low_base", _first_sustained_span(low, FALL_Z_PERSIST_S, dt)),
        ("nonfoot_contact", _first_sustained_span(nonfoot, FALL_PERSIST_S, dt)),
    )
    hits = [(t[step], step, reason) for reason, step in candidates
            if step is not None]
    if not hits:
        return None
    t_hit, step, reason = min(hits)
    return {"t": float(t_hit), "step": int(step), "reason": reason}


# ---------------------------------------------------------------- 抗干扰


def robustness(rec, pulse_window, fall=None):
    """脉冲窗口内最大姿态偏移，以及脉冲结束到姿态回到稳定范围的时长。"""
    fields = ["peak_roll_deg", "peak_pitch_deg", "recovery_s"]
    if len(pulse_window) == 0:
        return _insufficient("insufficient_data", fields)

    roll, pitch, _, _ = _attitude_rad(rec.quat)
    roll_deg = np.abs(np.degrees(roll))
    pitch_deg = np.abs(np.degrees(pitch))
    pulse_end = pulse_window.end
    allowed_end = len(rec) if fall is None else min(len(rec), fall["step"] + 1)
    if pulse_end >= allowed_end:
        return {"status": "unrecovered",
                "peak_roll_deg": float(roll_deg[pulse_window.slice()].max()),
                "peak_pitch_deg": float(pitch_deg[pulse_window.slice()].max()),
                "recovery_s": None}

    settled = (roll_deg <= RECOVER_DEG) & (pitch_deg <= RECOVER_DEG)
    settled[:pulse_end] = False
    settled[allowed_end:] = False
    start = _first_sustained_span(settled, RECOVER_PERSIST_S, control_dt(rec))
    return {
        "status": "ok" if start is not None else "unrecovered",
        "peak_roll_deg": float(roll_deg[pulse_window.slice()].max()),
        "peak_pitch_deg": float(pitch_deg[pulse_window.slice()].max()),
        "recovery_s": None if start is None
        else float(np.asarray(rec.t)[start] - np.asarray(rec.t)[pulse_end]),
    }


# ---------------------------------------------------------------- 阶梯结果


def payload_result(levels):
    """单次试验的配重阶梯结论；跨试验最差值由聚合层负责。"""
    levels = list(levels)
    passed = [level for level in levels if level.get("valid")]
    best = max(passed, key=lambda level: level["kg"]) if passed else None
    max_pass = None if best is None else best["kg"]
    return {
        "max_pass_kg": max_pass,
        "worst_pass_kg": 0.0 if max_pass is None else max_pass,
        "capped": bool(levels) and all(level.get("valid") for level in levels),
        "stability_at_max": None if best is None else {
            "kg": best["kg"],
            "roll_deg": best.get("roll_deg"),
            "pitch_deg": best.get("pitch_deg"),
        },
    }


def latency_result(levels):
    """单次试验的延迟阶梯结论；控制步按 CONTROL_HZ 换算成毫秒。"""
    levels = list(levels)
    passed = [level for level in levels if level.get("valid")]
    max_pass = max((level["steps"] for level in passed), default=None)
    return {
        "max_pass_steps": max_pass,
        "max_pass_ms": None if max_pass is None
        else max_pass * 1000.0 / CONTROL_HZ,
        "worst_pass_steps": 0 if max_pass is None else max_pass,
        "capped": bool(levels) and all(level.get("valid") for level in levels),
    }