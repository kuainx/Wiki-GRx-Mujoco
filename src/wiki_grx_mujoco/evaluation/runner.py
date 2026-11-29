"""把工况跑成 Recording，再把 Recording 汇总成指标。

runner 只做三件事：建 env、驱动 Episode、调用 analysis；不做指标数学，
也不做时间插值。
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..env import N1Env
from . import analysis
from .constants import CONTROL_HZ, FALL_ROLL_PITCH_DEG, FALL_Z_M
from .episode import Episode
from .policy_adapter import PolicyAdapter
from .recording import Recording, Window
from .scenarios import (
    LatencySpec,
    PayloadSpec,
    PushSpec,
    Suite,
    WalkSpec,
    default_suite,
    strides,
)

SCHEMA_VERSION = "2.0"
WALK_CMD_SI = (0.6, 0.0, 0.0)


# ------------------------------------------------------------------ 基础设施


def _steps(seconds: float) -> int:
    return max(1, int(round(seconds * CONTROL_HZ)))


def _perturb_initial_state(env: N1Env, rng: np.random.Generator) -> None:
    """非标称试验：小幅扰动初始状态，2 s 热身内收敛（设计 §5.1）。"""
    data = env.data
    data.qpos[0:2] += rng.uniform(-0.02, 0.02, size=2)
    data.qpos[2] += rng.uniform(-0.01, 0.01)
    yaw_noise = rng.uniform(-2.0, 2.0) * np.pi / 180.0
    half = yaw_noise / 2.0
    data.qpos[3:7] = np.array(
        [np.cos(half), 0.0, 0.0, np.sin(half)], dtype=float)
    data.qpos[7:] += rng.normal(0.0, 0.02, size=data.qpos[7:].shape)
    data.qvel[:] = rng.normal(0.0, 0.05, size=data.qvel.shape)
    mujoco.mj_forward(env.model, data)


def _model_path(robot_cfg) -> str:
    """配置里显式给路径就用它，否则回落到本仓库 robots/N1/mjcf/scene.xml。"""
    configured = getattr(robot_cfg.sim, "model_path", None)
    if configured:
        return str(configured)
    import wiki_grx_mujoco

    repo = Path(wiki_grx_mujoco.__file__).resolve().parents[2]
    return str(repo / "robots" / "N1" / "mjcf" / "scene.xml")


def _new_env(robot_cfg, payload_kg: float = 0.0) -> N1Env:
    return N1Env(robot_cfg, _model_path(robot_cfg), payload_kg=payload_kg)


def _recording(robot_cfg, policy_module, payload_kg: float, delay_steps: int, rng,
               perturb: bool) -> tuple[N1Env, Episode]:
    env = _new_env(robot_cfg, payload_kg)
    env.reset()
    if perturb:
        _perturb_initial_state(env, rng)
    adapter = PolicyAdapter(
        module=policy_module,
        num_stack_obs=robot_cfg.env.num_stack_obs,
        num_actions=robot_cfg.env.num_actions,
        delay_steps=delay_steps,
    )
    return env, Episode(env, adapter)


def _warmup(episode: Episode, seconds: float) -> bool:
    """零指令热身；返回是否已经倒下。"""
    episode.mark("warmup.start")
    episode.set_command(0.0, 0.0, 0.0)
    fallen = _run_chunked(episode, _steps(seconds))
    episode.mark("warmup.end")
    return fallen


def _fallen_now(env: N1Env) -> bool:
    """与 analysis.detect_fall 同一阈值，用于中途提前停跑。"""
    roll, pitch, _ = analysis.attitude_deg(env.quat)
    return bool(
        abs(roll) > FALL_ROLL_PITCH_DEG
        or abs(pitch) > FALL_ROLL_PITCH_DEG
        or float(env.data.qpos[2]) < FALL_Z_M
    )


def _run_chunked(episode: Episode, n_steps: int, chunk: int = 10) -> bool:
    """分段跑，倒下即停；返回是否倒下。"""
    remaining = n_steps
    while remaining > 0:
        episode.run_steps(min(remaining, chunk))
        remaining -= chunk
        if _fallen_now(episode.env):
            return True
    return False


def _mean_vx(rec: Recording, window: Window) -> float | None:
    velocity = analysis.body_velocity(rec)
    rows = velocity[window.start:window.end]
    return float(rows[:, 0].mean()) if len(rows) else None


def _save_raw(out_dir: Path, name: str, trial: int, rec: Recording) -> str:
    target = out_dir / "raw" / f"{name}_trial{trial}.npz"
    return rec.save_npz(target)


def _window(rec: Recording, start_marker: str, end_marker: str) -> Window:
    start = rec.marker(start_marker)["step"]
    end = rec.marker(end_marker)["step"]
    return Window(start, end)


# ------------------------------------------------------------------ walk


def run_walk(robot_cfg, policy_module, spec: WalkSpec, trial: int, seed: int,
             out_dir: Path, perturb: bool = True) -> tuple[Recording, dict]:
    rng = np.random.default_rng(seed)
    _, episode = _recording(robot_cfg, policy_module, 0.0, 0, rng, perturb)
    fallen = _warmup(episode, spec.warmup_s)
    windows = []
    offset = 0.0
    for index, (n_steps, vx, vy, wz) in enumerate(strides(spec)):
        start_name, end_name = f"seg{index}.start", f"seg{index}.end"
        episode.mark(start_name, {"vx": vx, "vy": vy, "wz": wz, "t": offset})
        episode.set_command(vx, vy, wz)
        fallen = _run_chunked(episode, n_steps)
        episode.mark(end_name, {"t": offset + n_steps / CONTROL_HZ})
        windows.append((start_name, end_name))
        offset += n_steps / CONTROL_HZ
        if fallen:
            break
    rec = episode.finish()
    rec.save_npz(out_dir / "raw" / f"walk_trial{trial}.npz")

    ranges = [_window(rec, start, end) for start, end in windows]
    fall = analysis.detect_fall(rec)
    tracking = analysis.tracking(rec, ranges)
    warm_window = _window(rec, "warmup.start", "warmup.end")
    tail = Window(max(warm_window.start, warm_window.end - _steps(2.0)),
                  warm_window.end)
    response = max(range(len(ranges)), key=lambda i: strides(spec)[i][1]) \
        if len(ranges) > 1 else 0
    warm_vx, first_vx = _mean_vx(rec, tail), _mean_vx(rec, ranges[response])
    if warm_vx is not None and first_vx is not None:
        tracking["response_delta_vx"] = first_vx - warm_vx
    straight = [
        {"segment": index, "vx": stride[1], **analysis.straightness(rec, window)}
        for index, (stride, window) in enumerate(zip(strides(spec), ranges))
        if stride[2] == 0.0 and stride[3] == 0.0
    ]
    return rec, {
        "valid": fall is None,
        "fall": fall,
        "tracking": tracking,
        "stability": analysis.stability(rec, ranges),
        "gait": analysis.gait(rec, spec.target_gait_period_s),
        "economy": analysis.economy(rec, ranges),
        "straight": straight,
    }


# ------------------------------------------------------------------ push


def run_push(robot_cfg, policy_module, spec: PushSpec, trial: int, seed: int,
             out_dir: Path, perturb: bool = True) -> tuple[Recording, dict]:
    rng = np.random.default_rng(seed)
    env, episode = _recording(robot_cfg, policy_module, 0.0, 0, rng, perturb)
    fallen = _warmup(episode, spec.warmup_s)
    episode.set_command(*WALK_CMD_SI)
    episode.mark("walk.start")
    walk_steps = max(0, _steps(spec.pulse_at_s - spec.warmup_s))
    if walk_steps:
        fallen = _run_chunked(episode, walk_steps)
    if fallen:
        episode.mark("pulse.start")
        episode.mark("pulse.end")
        episode.run_steps(_steps(spec.horizon_s - spec.pulse_at_s))
        rec = episode.finish()
        rec.save_npz(out_dir / "raw" /
                     f"push_{spec.direction}_{int(spec.force_n)}N_trial{trial}.npz")
        return rec, {
            "valid": False,
            "status": "fell_before_pulse",
            "force_n": spec.force_n,
            "direction": spec.direction,
            "fall": analysis.detect_fall(rec),
            "peak_roll_deg": None,
            "peak_pitch_deg": None,
            "recovery_s": None,
        }
    episode.mark("pulse.start")
    env.push_for(spec.vector(), n_steps=spec.pulse_steps())
    episode.run_steps(spec.pulse_steps())
    episode.mark("pulse.end")
    elapsed = spec.warmup_s + walk_steps / CONTROL_HZ + spec.pulse_steps() / CONTROL_HZ
    remaining = max(0, _steps(spec.horizon_s - elapsed))
    episode.run_steps(remaining)
    rec = episode.finish()
    rec.save_npz(out_dir / "raw" / f"push_{spec.direction}_{int(spec.force_n)}N_trial{trial}.npz")

    pulse = _window(rec, "pulse.start", "pulse.end")
    fall = analysis.detect_fall(rec)
    result = analysis.robustness(rec, pulse, fall)
    result["valid"] = fall is None and result["status"] == "ok"
    result["fall"] = fall
    result["force_n"] = spec.force_n
    result["direction"] = spec.direction
    return rec, result


# ------------------------------------------------------------------ payload


def run_payload(robot_cfg, policy_module, spec: PayloadSpec, trial: int, seed: int,
                out_dir: Path, perturb: bool = True) -> tuple[Recording, dict]:
    rng = np.random.default_rng(seed)
    _, episode = _recording(robot_cfg, policy_module, spec.mass_kg, 0, rng, perturb)
    fallen = _warmup(episode, spec.warmup_s)
    episode.set_command(*WALK_CMD_SI)
    episode.mark("walk.start")
    fallen = _run_chunked(episode, _steps(spec.walk_s)) or fallen
    episode.mark("walk.end")
    rec = episode.finish()
    rec.save_npz(out_dir / "raw" / f"payload_{int(spec.mass_kg)}kg_trial{trial}.npz")

    fall = analysis.detect_fall(rec)
    stability = analysis.stability(rec, [_window(rec, "walk.start", "walk.end")]) \
        if fall is None else None
    return rec, {
        "kg": spec.mass_kg,
        "valid": fall is None,
        "status": "ok" if fall is None else "fell",
        "fall": fall,
        "roll_deg": None if stability is None else stability.get("roll_deg"),
        "pitch_deg": None if stability is None else stability.get("pitch_deg"),
    }


# ------------------------------------------------------------------ latency


def run_latency(robot_cfg, policy_module, spec: LatencySpec, trial: int, seed: int,
                out_dir: Path, perturb: bool = True) -> tuple[Recording, dict]:
    rng = np.random.default_rng(seed)
    _, episode = _recording(robot_cfg, policy_module, 0.0, spec.delay_steps, rng, perturb)
    fallen = _warmup(episode, 2.0)
    episode.set_command(*WALK_CMD_SI)
    if not fallen:
        fallen = _run_chunked(episode, _steps(spec.walk_s - 5.0))
    episode.mark("measure.start")
    if not fallen:
        fallen = _run_chunked(episode, _steps(5.0))
    episode.mark("measure.end")
    rec = episode.finish()
    rec.save_npz(out_dir / "raw" / f"latency_{spec.delay_steps}step_trial{trial}.npz")

    window = _window(rec, "measure.start", "measure.end")
    fall = analysis.detect_fall(rec)
    tracking = analysis.tracking(rec, [window], skip_s=0.0)
    vx_mae = None if tracking["status"] != "ok" else tracking["vx"]["mae"]
    return rec, {
        "steps": spec.delay_steps,
        "ms": spec.delay_ms,
        "valid": bool(fall is None and vx_mae is not None
                      and vx_mae <= spec.vx_mae_max),
        "fall": fall,
        "vx_mae": vx_mae,
    }


# ------------------------------------------------------------------ 汇总


def _ladder(levels, trials: int) -> dict:
    """levels: 每 trial 一个升序列表，元素含 valid 与 key。"""
    def max_pass(rows, key):
        passed = [row[key] for row in rows if row.get("valid")]
        return max(passed) if passed else None

    per_trial = [max_pass(rows, "kg" if "kg" in rows[0] else "steps")
                 for rows in levels]
    with_pass = [value for value in per_trial if value is not None]
    failed = sum(1 for value in per_trial if value is None)
    worst = 0 if failed else (min(with_pass) if with_pass else None)
    return {
        "per_trial": per_trial,
        "max_pass": max(with_pass) if with_pass else None,
        "worst_pass": worst,
        "failed_trials": failed,
        "capped": failed == 0 and all(
            all(row.get("valid") for row in rows) for rows in levels),
        "n_trials": trials,
        "n_levels": len(levels[0]) if levels else 0,
    }


def _aggregate_valid(values) -> dict:
    return analysis.aggregate([value for value in values if value is not None])


def aggregate_walk(runs: list[dict]) -> dict:
    valid = [run for run in runs if run["valid"]]
    with_metrics = [run for run in valid if run["tracking"]["status"] == "ok"]
    if not with_metrics:
        return {
            "status": "invalid",
            "n": 0,
            "fall": None,
            "invalid_trials": list(range(len(runs))),
            "tracking": {"status": "invalid"},
            "stability": {"status": "invalid"},
            "gait": {"status": "invalid"},
            "economy": {"status": "invalid"},
            "straight": [],
        }
    valid = with_metrics

    tracking = {}
    for key in ("vx", "vy"):
        tracking[key] = {
            stat: _aggregate_valid([run["tracking"][key][stat] for run in valid])
            for stat in ("mean", "mae", "rmse")
        }
    tracking["direction"] = {
        key: _aggregate_valid([run["tracking"]["direction"][key] for run in valid])
        for key in ("mae_deg", "peak_deg")
    }
    tracking["status"] = "ok"
    deltas = [run["tracking"].get("response_delta_vx") for run in valid]
    tracking["response_delta_vx"] = _aggregate_valid(deltas)

    stability = {
        part: {
            key: _aggregate_valid([run["stability"][part][key] for run in valid])
            for key in ("mean", "std")
        }
        for part in ("roll_deg", "pitch_deg")
    }
    stability["joint_vibration_rad_s2"] = _aggregate_valid(
        [run["stability"]["joint_vibration_rad_s2"]["mean"] for run in valid])
    stability["status"] = "ok"

    settled = [run["gait"] for run in valid if run["gait"]["status"] == "ok"]
    gait = {
        "status": "ok" if settled else "insufficient_data",
        "period_s": _aggregate_valid([run["period_s"] for run in settled]),
        "period_error_s": _aggregate_valid([run["period_error_s"] for run in settled]),
        "target_period_s": valid[0]["gait"]["target_period_s"],
        "n_cycles": _aggregate_valid([run["n_cycles"] for run in settled]),
        "reason": None if settled else valid[0]["gait"].get("reason"),
    }

    economy = {}
    for key in ("power_mean_w", "energy_j", "tau_mean_nm", "tau_rms_nm"):
        economy[key] = _aggregate_valid([run["economy"][key] for run in valid])
    economy["status"] = "ok"

    by_segment: dict[int, list[dict]] = {}
    for run in valid:
        for entry in run.get("straight", []):
            if entry["status"] == "ok":
                by_segment.setdefault(entry["segment"], []).append(entry)
    straight = []
    for segment, entries in sorted(by_segment.items()):
        row = {"segment": segment, "vx": entries[0]["vx"], "n": len(entries), "status": "ok"}
        for key in ("cross_track_rms_m", "cross_track_final_m", "drift_per_meter",
                    "path_angle_deg", "heading_mean_deg", "distance_m"):
            row[key] = _aggregate_valid([entry[key] for entry in entries])
        straight.append(row)

    return {
        "status": "ok",
        "n": len(valid),
        "invalid_trials": [index for index, run in enumerate(runs) if not run["valid"]],
        "tracking": tracking,
        "stability": stability,
        "gait": gait,
        "economy": economy,
        "straight": straight,
    }


def aggregate_push(runs: list[dict], spec: PushSpec, trials: int) -> dict:
    directions = []
    for direction in sorted({run["direction"] for run in runs}):
        rows = [run for run in runs if run["direction"] == direction]
        levels = []
        for force in sorted({run["force_n"] for run in rows}):
            group = [run for run in rows if run["force_n"] == force]
            levels.append({
                "force_n": force,
                "valid": all(not run["fall"] for run in group),
                "fall": next((run["fall"] for run in group if run["fall"]), None),
                "peak_roll_deg": _aggregate_valid([run["peak_roll_deg"] for run in group]),
                "peak_pitch_deg": _aggregate_valid([run["peak_pitch_deg"] for run in group]),
                "recovery_s": _aggregate_valid(
                    [run["recovery_s"] for run in group if run["status"] == "ok"]),
            })
        passed = [level["force_n"] for level in levels if level["valid"]]
        directions.append({
            "direction": direction,
            "levels": levels,
            "max_pass_n": max(passed) if passed else None,
            "capped": bool(levels) and all(level["valid"] for level in levels),
        })
    return {"status": "ok", "n": trials, "directions": directions}


def aggregate_payload(runs: list[dict], trials: int) -> dict:
    levels = []
    per_trial: list[list[dict]] = [[] for _ in range(trials)]
    for index, run in enumerate(runs):
        per_trial[index % trials].append(run)
    for mass in sorted({run["kg"] for run in runs}):
        group = [run for run in runs if run["kg"] == mass]
        levels.append({
            "kg": mass,
            "valid": all(run["valid"] for run in group),
            "roll_deg": {
                key: _aggregate_valid([run["roll_deg"][key] for run in group
                                       if run["roll_deg"] is not None])
                for key in ("mean", "std")
            },
            "pitch_deg": {
                key: _aggregate_valid([run["pitch_deg"][key] for run in group
                                       if run["pitch_deg"] is not None])
                for key in ("mean", "std")
            },
        })
    ladder = _ladder([rows for rows in per_trial if rows], trials)
    passed = [level for level in levels if level["valid"]]
    best = max(passed, key=lambda level: level["kg"]) if passed else None
    return {
        "status": "ok",
        "levels": levels,
        "max_pass_kg": max((level["kg"] for level in passed), default=None),
        "worst_pass_kg": ladder["worst_pass"],
        "failed_trials": ladder["failed_trials"],
        "capped": ladder["capped"],
        "stability_at_max": best,
        "n_trials": trials,
    }


def aggregate_latency(runs: list[dict], trials: int) -> dict:
    levels = []
    per_trial: list[list[dict]] = [[] for _ in range(trials)]
    for index, run in enumerate(runs):
        per_trial[index % trials].append(run)
    for step in sorted({run["steps"] for run in runs}):
        group = [run for run in runs if run["steps"] == step]
        levels.append({
            "steps": step,
            "ms": group[0]["ms"],
            "valid": all(run["valid"] for run in group),
            "vx_mae": _aggregate_valid([run["vx_mae"] for run in group]),
        })
    ladder = _ladder([rows for rows in per_trial if rows], trials)
    return {
        "status": "ok",
        "levels": levels,
        "max_pass_steps": ladder["max_pass"],
        "max_pass_ms": None if ladder["max_pass"] is None
        else ladder["max_pass"] * 1000.0 / CONTROL_HZ,
        "worst_pass_steps": ladder["worst_pass"],
        "failed_trials": ladder["failed_trials"],
        "capped": ladder["capped"],
        "n_trials": trials,
    }


# ------------------------------------------------------------------ 入口


def evaluate(robot_cfg, policy_module, out_dir, suite: Suite | None = None, *,
             names: tuple[str, ...] = ("walk", "push", "payload", "latency"),
             trials: int = 1, seed: int = 0,
             target_gait_period_s: float = 0.9, robot: str = "N1") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    suite = suite or default_suite(target_gait_period_s=target_gait_period_s)
    metrics: dict = {}
    scenarios: dict = {}

    def run_trials(name, spec, runner):
        runs = []
        for trial in range(trials):
            rng_seed = seed + 1000 * trial
            _, result = runner(robot_cfg, policy_module, spec, trial, rng_seed,
                               out_dir, perturb=trial > 0)
            runs.append(result)
        return runs

    if "walk" in names:
        scenarios["walk"] = {
            "warmup_s": suite.walk.warmup_s,
            "segments": [list(segment) for segment in suite.walk.segments],
            "skip_s": suite.walk.skip_s,
            "target_gait_period_s": suite.walk.target_gait_period_s,
        }
        metrics["walk"] = aggregate_walk(
            run_trials("walk", suite.walk, run_walk))

    if "push" in names:
        first_push = suite.pushes[0] if suite.pushes else None
        scenarios["push"] = {
            "warmup_s": None if first_push is None else first_push.warmup_s,
            "pulse_at_s": None if first_push is None else first_push.pulse_at_s,
            "pulse_s": None if first_push is None else first_push.pulse_s,
            "horizon_s": None if first_push is None else first_push.horizon_s,
            "forces": sorted({spec.force_n for spec in suite.pushes}),
            "directions": sorted({spec.direction for spec in suite.pushes}),
        }
        specs = []
        for direction in sorted({spec.direction for spec in suite.pushes}):
            specs.extend(
                sorted((spec for spec in suite.pushes if spec.direction == direction),
                       key=lambda spec: spec.force_n))
        runs = []
        for spec in specs:
            runs.extend(run_trials("push", spec, run_push))
        metrics["push"] = aggregate_push(runs, specs[0], trials)

    if "payload" in names:
        specs = sorted(suite.payloads, key=lambda spec: spec.mass_kg)
        scenarios["payload"] = {
            "warmup_s": specs[0].warmup_s,
            "walk_s": specs[0].walk_s,
            "masses": [spec.mass_kg for spec in specs],
        }
        runs = []
        for spec in specs:
            runs.extend(run_trials("payload", spec, run_payload))
        metrics["payload"] = aggregate_payload(runs, trials)

    if "latency" in names:
        specs = sorted(suite.latencies, key=lambda spec: spec.delay_steps)
        scenarios["latency"] = {
            "walk_s": specs[0].walk_s,
            "delays": [spec.delay_steps for spec in specs],
            "vx_mae_max": specs[0].vx_mae_max,
        }
        runs = []
        for spec in specs:
            runs.extend(run_trials("latency", spec, run_latency))
        metrics["latency"] = aggregate_latency(runs, trials)

    metrics["sim_to_real"] = {
        "status": "not_collected",
        "reason": "需要实机同口径数据；本章只做 MuJoCo 评估",
        "gap": None,
    }
    metrics["tuning_efficiency"] = {
        "status": "not_collected",
        "reason": "调参实验阶段单独采集；本章不复采",
        "wall_clock_s": None,
        "n_trials_to_target": None,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "robot": robot,
            "model_path": _model_path(robot_cfg),
            "suite": list(names),
            "trials": trials,
            "seed": seed,
            "control_dt": 1.0 / CONTROL_HZ,
            "target_gait_period_s": target_gait_period_s,
        },
        "scenarios": scenarios,
        "metrics": metrics,
    }