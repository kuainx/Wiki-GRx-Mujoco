"""场景执行、阶梯搜索与跨试验汇总（设计 §5.1、§6）。

run_* 只负责“跑出一段时序/一组阶梯”，指标计算留在 metrics；阶梯结果与
跨试验聚合在这里组合，报告由后续 report.py 消费。
"""

from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from ..env import N1Env
from . import metrics
from .constants import STEADY_SKIP_S, TARGET_GAIT_PERIOD_S
from .recorder import Recorder, save_npz
from .scenarios import DEFAULT_SUITE

SCHEMA_VERSION = "1.0"
_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- 基础辅助


def _as_config(cfg):
    """测试/CLI 可传 N1Config 类本身（未实例化）。"""
    return cfg() if isinstance(cfg, type) else cfg


def _model_path(cfg, robot="N1"):
    """R1：配置里显式给路径就用它，否则回落到 robots/<robot>/mjcf/scene.xml。"""
    configured = getattr(cfg.sim, "model_path", None)
    if configured:
        return str(Path(configured))
    return str(_REPO_ROOT / "robots" / robot / "mjcf" / "scene.xml")


def _control_dt(cfg):
    return float(cfg.sim.dt) * float(cfg.sim.decimation)


def _n_steps(cfg, seconds):
    return max(0, int(round(float(seconds) / _control_dt(cfg))))


def _drive(env, rec, policy_fn, cmd, seconds, delay_steps=0):
    """固定指令闭环跑 seconds 秒，每控制步记录一次。"""
    env.set_command(*cmd)
    for _ in range(_n_steps(env.cfg, seconds)):
        obs = env.observe()
        action = np.asarray(policy_fn(obs), dtype=float).reshape(-1)
        expected = int(env.cfg.observation.num_actions)
        if action.shape != (expected,):
            raise ValueError(
                f"policy_fn must return shape ({expected},) on every call, "
                f"got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("policy_fn returned non-finite action values")
        env.step(action, delay_steps=delay_steps)
        rec.capture(action, cmd)


def _quat_mul_wxyz(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def perturb_initial_state(env, rng, push_jitter_s=0.1):
    """按设计 §5.1 扰动初值（基座 xy/z/偏航、关节位置、速度）。

    push 场景的脉冲起跳抖动存入 env.push_jitter_s，由 run_push 读取。
    """
    data = env.data
    qpos = data.qpos
    qpos[0:2] += rng.uniform(-0.02, 0.02, 2)
    qpos[2] += rng.uniform(-0.01, 0.01)

    half_yaw = np.radians(rng.uniform(-2.0, 2.0)) / 2.0
    yaw_quat = np.array([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)])
    qpos[3:7] = _quat_mul_wxyz(yaw_quat, qpos[3:7])

    qpos[7:] += rng.normal(0.0, 0.02, qpos.size - 7)
    for joint_id in range(env.model.njnt):
        if env.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        if not env.model.jnt_limited[joint_id]:
            continue
        address = env.model.jnt_qposadr[joint_id]
        low, high = env.model.jnt_range[joint_id]
        qpos[address] = np.clip(qpos[address], low, high)

    data.qvel[:] += rng.normal(0.0, 0.05, data.qvel.size)
    env.push_jitter_s = float(rng.uniform(-push_jitter_s, push_jitter_s))
    mujoco.mj_forward(env.model, env.data)


def _new_rng(seed, trial, level=0):
    return np.random.default_rng(int(seed) + int(trial) * 1000 + int(level))


def _prepare(env, trial, seed, level=0):
    env.reset()
    if trial > 0:
        perturb_initial_state(env, _new_rng(seed, trial, level))


# ---------------------------------------------------------------- walk


def _walk_response_delta_vx(rec, spec):
    """指标 1.0：cmd=1.0 段平均 vx 减零指令热身平均 vx。"""
    t = np.asarray(rec.t, dtype=float)
    vx = metrics.body_velocity(rec)[:, 0]
    warm = t < spec.warmup_s
    indices = [i for i, segment in enumerate(spec.segments) if segment[0] == 1.0]
    windows = rec.events.get("windows", [])
    if not warm.any() or not indices or indices[0] >= len(windows):
        return None
    start, end = windows[indices[0]]
    segment_mask = (t >= start) & (t < end)
    if not segment_mask.any():
        return None
    return float(vx[segment_mask].mean() - vx[warm].mean())


def run_walk(env, spec, policy_fn, trial, target_gait_period_s=TARGET_GAIT_PERIOD_S,
             seed=0):
    """walk 场景一次试验：2 s 零指令热身 + 各指令段；返回含窗口的 Record。"""
    _prepare(env, trial, seed)
    rec = Recorder(env)
    _drive(env, rec, policy_fn, (0.0, 0.0, 0.0), spec.warmup_s)

    windows = []
    for vx, vy, wz, duration_s in spec.segments:
        start = float(env.data.time)
        _drive(env, rec, policy_fn, (vx, vy, wz), duration_s)
        windows.append((start, float(env.data.time)))

    rec.events.update({
        "scenario": "walk",
        "trial": int(trial),
        "warmup_s": spec.warmup_s,
        "windows": windows,
        "target_gait_period_s": float(target_gait_period_s),
    })
    return rec.finish()


# ---------------------------------------------------------------- push


def _direction_vector(name, yaw):
    base = {"+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
            "+y": (0.0, 1.0, 0.0)}[name]
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    return np.array([
        cos_yaw * base[0] - sin_yaw * base[1],
        sin_yaw * base[0] + cos_yaw * base[1],
        0.0,
    ])


def run_push(env, spec, policy_fn, trial, seed=0):
    """方向 × 力幅阶梯；每个方向首次失败即停止继续加力。"""
    directions = {}
    records = {}

    for direction in spec.directions:
        levels = []
        for force_n in spec.forces:
            _prepare(env, trial, seed, level=int(force_n))
            rec = Recorder(env)
            _drive(env, rec, policy_fn, (0.0, 0.0, 0.0), spec.warmup_s)

            jitter = getattr(env, "push_jitter_s", 0.0) if trial > 0 else 0.0
            _drive(env, rec, policy_fn, (0.5, 0.0, 0.0),
                   max(0.1, spec.pulse_at_s - spec.warmup_s + jitter))

            yaw = float(metrics.attitude_deg(env.quat)[2])
            env.apply_push(_direction_vector(direction, np.radians(yaw)) * force_n,
                           duration_s=spec.pulse_s)
            pulse_start = float(env.data.time)
            remaining = max(0.1, spec.horizon_s - pulse_start)
            _drive(env, rec, policy_fn, (0.5, 0.0, 0.0), remaining)

            record = rec.finish()
            fall_time = metrics.detect_fall(record)
            recovery = metrics.robustness(
                record, (pulse_start, pulse_start + spec.pulse_s), fall_time)
            levels.append({
                "force_n": float(force_n),
                "valid": fall_time is None,
                "fall_time": fall_time,
                "recovery_s": recovery["recovery_s"],
                "peak_roll_deg": recovery["peak_roll_deg"],
                "peak_pitch_deg": recovery["peak_pitch_deg"],
            })
            records[f"{direction}_{int(force_n)}N"] = record
            if fall_time is not None:
                break

        passed = [level["force_n"] for level in levels if level["valid"]]
        directions[direction] = {
            "max_pass_n": max(passed, default=None),
            "capped": len(levels) == len(spec.forces)
            and all(level["valid"] for level in levels),
            "levels": levels,
        }

    return {"directions": directions, "records": records}


# ---------------------------------------------------------------- payload


def run_payload(cfg, spec, policy_fn, trial, model_path, seed=0):
    """每个配重独立编译模型（N1Env(payload_kg=m)），跑热身 + 行走。"""
    levels = []
    records = {}

    for mass in spec.masses:
        env = N1Env(cfg, model_path, payload_kg=mass)
        _prepare(env, trial, seed, level=int(mass))
        rec = Recorder(env)
        _drive(env, rec, policy_fn, (0.0, 0.0, 0.0), spec.warmup_s)
        _drive(env, rec, policy_fn, (0.5, 0.0, 0.0), spec.walk_s)

        record = rec.finish()
        fall_time = metrics.detect_fall(record)
        windows = [(spec.warmup_s, spec.warmup_s + spec.walk_s)]
        stability = metrics.stability(record, windows) if fall_time is None else None
        levels.append({
            "kg": float(mass),
            "valid": fall_time is None,
            "fall_time": fall_time,
            "roll_deg": None if stability is None else stability["roll_deg"],
            "pitch_deg": None if stability is None else stability["pitch_deg"],
        })
        records[f"{mass}kg"] = record

    return {"levels": levels, "records": records}


# ---------------------------------------------------------------- latency


def run_latency(env, spec, policy_fn, trial, seed=0):
    """延迟阶梯：首个失败前的一级为最大容忍值（设计 §6）。"""
    levels = []
    records = {}
    window = (spec.walk_s - 5.0, spec.walk_s)

    for steps in spec.delays:
        _prepare(env, trial, seed, level=int(steps))
        rec = Recorder(env)
        _drive(env, rec, policy_fn, (0.5, 0.0, 0.0), spec.walk_s,
               delay_steps=int(steps))

        record = rec.finish()
        fall_time = metrics.detect_fall(record)
        # R3：窗口就是末 5 s，skip_s=0，不再额外跳 2 s。
        tracking_out = metrics.tracking(record, [window], skip_s=0.0)
        vx_stats = tracking_out.get("vx") or {}
        vx_mae = vx_stats.get("mae")
        valid = fall_time is None and vx_mae is not None \
            and vx_mae < spec.vx_mae_max
        levels.append({
            "steps": int(steps),
            "valid": bool(valid),
            "fall_time": fall_time,
            "vx_mae": vx_mae,
        })
        records[f"{int(steps)}steps"] = record
        if not valid:
            break

    return {"levels": levels, "records": records}


# ---------------------------------------------------------------- 聚合


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _merge_values(values):
    values = list(values)
    if all(value is None for value in values):
        return None
    if all(isinstance(value, bool) for value in values):
        return all(values)
    if all(_is_number(value) for value in values):
        out = metrics.aggregate(values)
        out["trials"] = [float(value) for value in values]
        return out
    if all(isinstance(value, dict) for value in values):
        return aggregate_trials(values)
    if all(value == values[0] for value in values):
        return values[0]
    return values


def aggregate_trials(trial_dicts):
    """逐 trial 标量/嵌套 dict 聚合成 {mean,std,min,max,n,trials}。

    嵌套 dict 节点额外带 n（试验数），叶子标量聚合自带 n 与 trials。
    """
    trial_dicts = [item for item in trial_dicts if item is not None]
    if not trial_dicts:
        return {"n": 0}

    keys = []
    for item in trial_dicts:
        for key in item:
            if key not in keys:
                keys.append(key)

    out = {key: _merge_values([item.get(key) for item in trial_dicts])
           for key in keys}
    out["n"] = len(trial_dicts)
    return out


def _ladder_across_trials(per_trial, pass_key, worst_key, capped_key="capped"):
    """阶梯类：max_pass 给聚合，worst 取最差 trial（设计 §5.1）。"""
    passes = [item[pass_key] for item in per_trial
              if item is not None and item.get(pass_key) is not None]
    worst = [item[worst_key] if item.get(worst_key) is not None else 0.0
             for item in per_trial if item is not None]
    return {
        pass_key: metrics.aggregate(passes),
        # 首级就失败的 trial 记 0，不能从“最差值”里消失。
        worst_key: min(worst) if worst else None,
        capped_key: bool(per_trial) and all(
            item.get(capped_key) for item in per_trial if item is not None),
        "n": len(per_trial),
        "trials": per_trial,
    }


# ---------------------------------------------------------------- 入口


def _validate_policy(env, policy_fn):
    """R2：第一个场景开跑前，用真实观测校验形状与有限值。"""
    action = np.asarray(policy_fn(env.observe()), dtype=float)
    expected = int(env.cfg.observation.num_actions)
    if action.shape != (expected,):
        raise ValueError(
            f"policy_fn must return shape ({expected},), got {action.shape}")
    if not np.all(np.isfinite(action)):
        raise ValueError("policy_fn returned non-finite action values")


def _walk_trial_metrics(rec, spec, target_gait_period_s):
    windows = rec.events.get("windows", [])
    tracking = metrics.tracking(rec, windows)
    tracking["response_delta_vx"] = _walk_response_delta_vx(rec, spec)
    fall_time = metrics.detect_fall(rec)
    return {
        "tracking": tracking,
        "stability": metrics.stability(rec, windows),
        "gait": metrics.gait(rec, target_gait_period_s),
        "economy": metrics.economy(rec, windows),
        "fall_time": fall_time,
        "valid": fall_time is None,
    }


def _save(out_dir, scenario, suffix, trial, record):
    name = f"{scenario}__{suffix}__t{trial}.npz" if suffix else \
        f"{scenario}__t{trial}.npz"
    save_npz(record, str(Path(out_dir) / "raw" / name))


def evaluate(cfg, policy_fn, out_dir, suite=("walk", "push", "payload", "latency"),
             trials=1, seed=0, specs=DEFAULT_SUITE,
             target_gait_period_s=TARGET_GAIT_PERIOD_S, robot="N1"):
    """跑指定场景套件，返回含 schema_version / scenarios / metrics 的 dict。"""
    cfg = _as_config(cfg)
    model_path = _model_path(cfg, robot)
    suite = tuple(suite)
    unknown = [name for name in suite if name not in specs]
    if unknown:
        raise ValueError(f"unknown scenario(s): {unknown}")
    if trials < 1:
        raise ValueError("trials must be >= 1")

    out_dir = Path(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    # 策略校验与实际执行共用同一个 env，避免重复编译模型。
    env = N1Env(cfg, model_path)
    _validate_policy(env, policy_fn)

    metrics_out = {}
    scenario_out = {name: asdict(specs[name]) for name in suite}

    if "walk" in suite:
        spec = specs["walk"]
        per_trial = []
        for trial in range(trials):
            record = run_walk(env, spec, policy_fn, trial,
                              target_gait_period_s=target_gait_period_s,
                              seed=seed)
            _save(out_dir, "walk", "", trial, record)
            per_trial.append(_walk_trial_metrics(record, spec,
                                                 target_gait_period_s))
        valid = [item for item in per_trial if item.get("valid")]
        invalid = [index for index, item in enumerate(per_trial)
                   if not item.get("valid")]
        if not valid:
            metrics_out["walk"] = {
                "status": "invalid", "n": 0,
                "invalid_trials": invalid, "trials": per_trial,
            }
        else:
            # 跌倒 trial 的跟踪/稳定/步态数值没有意义，只进 trials 明细。
            summary = aggregate_trials(valid)
            summary["invalid_trials"] = invalid
            summary["trials"] = per_trial
            metrics_out["walk"] = summary

    if "push" in suite:
        spec = specs["push"]
        results = []
        for trial in range(trials):
            result = run_push(env, spec, policy_fn, trial, seed=seed)
            for label, record in result["records"].items():
                _save(out_dir, "push", label, trial, record)
            results.append(result)

        names = list(results[0]["directions"]) if results else []
        directions = {}
        for name in names:
            passes = [item["directions"][name]["max_pass_n"]
                      for item in results
                      if item["directions"][name]["max_pass_n"] is not None]
            failed_trials = sum(
                1 for item in results
                if item["directions"][name]["max_pass_n"] is None)
            # 首级就倒的 trial 记 0，最差值不能被掩掉。
            worst = [item["directions"][name]["max_pass_n"]
                     if item["directions"][name]["max_pass_n"] is not None
                     else 0.0 for item in results]
            best_levels = []
            for item in results:
                levels = [level for level in item["directions"][name]["levels"]
                          if level["valid"]]
                if levels:
                    best_levels.append(max(levels, key=lambda level: level["force_n"]))
            directions[name] = {
                "max_pass_n": metrics.aggregate(passes),
                "worst_pass_n": min(worst) if worst else None,
                "failed_trials": failed_trials,
                "capped": all(item["directions"][name]["capped"]
                              for item in results),
                # 设计 §5.2/§5.3：恢复时间与最大姿态偏移按最大通过级汇总。
                "recovery_s": metrics.aggregate(
                    [level["recovery_s"] for level in best_levels
                     if level["recovery_s"] is not None]),
                "peak_roll_deg": metrics.aggregate(
                    [level["peak_roll_deg"] for level in best_levels]),
                "peak_pitch_deg": metrics.aggregate(
                    [level["peak_pitch_deg"] for level in best_levels]),
            }
        metrics_out["push"] = {
            "directions": directions,
            "n": len(results),
            "trials": [item["directions"] for item in results],
        }

    if "payload" in suite:
        spec = specs["payload"]
        per_trial, level_trials = [], []
        for trial in range(trials):
            result = run_payload(cfg, spec, policy_fn, trial, model_path,
                                 seed=seed)
            for label, record in result["records"].items():
                _save(out_dir, "payload", label, trial, record)
            per_trial.append(metrics.payload_result(result["levels"]))
            level_trials.append(result["levels"])
        summary = _ladder_across_trials(
            per_trial, "max_pass_kg", "worst_pass_kg")
        summary["stability_at_max"] = aggregate_trials(
            [item["stability_at_max"] for item in per_trial])
        summary["levels"] = level_trials
        summary["n_levels"] = len(spec.masses)
        metrics_out["payload"] = summary

    if "latency" in suite:
        spec = specs["latency"]
        per_trial, level_trials = [], []
        for trial in range(trials):
            result = run_latency(env, spec, policy_fn, trial, seed=seed)
            for label, record in result["records"].items():
                _save(out_dir, "latency", label, trial, record)
            per_trial.append(metrics.latency_result(result["levels"]))
            level_trials.append(result["levels"])
        summary = _ladder_across_trials(
            per_trial, "max_pass_steps", "worst_pass_steps")
        summary["max_pass_ms"] = metrics.aggregate(
            [item["max_pass_ms"] for item in per_trial
             if item["max_pass_ms"] is not None])
        summary["levels"] = level_trials
        summary["n_levels"] = len(spec.delays)
        metrics_out["latency"] = summary

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "model_path": model_path,
            "robot": robot,
            "suite": list(suite),
            "trials": int(trials),
            "seed": int(seed),
            "control_dt": _control_dt(cfg),
            "target_gait_period_s": float(target_gait_period_s),
        },
        "scenarios": scenario_out,
        "metrics": metrics_out,
    }