"""把 runner 的评估结果渲染成中文 Markdown 报告并写出 JSON/Markdown。"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

# 这两项需要真机或多次调参实验，自动化评测里恒为未采集。
NOT_COLLECTED = {
    "sim_to_real": "需要真机实测数据，本次仿真评测未采集。",
    "tuning_efficiency": "需要多轮调参对比实验，本次评测未采集。",
}

_DIGITS = 3


def _not_collected() -> dict[str, dict[str, str]]:
    return {
        key: {"status": "not_collected", "reason": reason}
        for key, reason in NOT_COLLECTED.items()
    }


def build_document(
    evaluation: Mapping[str, Any],
    *,
    policy_path: str,
    package_path: str,
    versions: Mapping[str, str],
    git_commit: str | None,
    started_at: str,
    duration_s: float,
) -> dict[str, Any]:
    """补全可复现元数据，并把未采集指标同时放到顶层与 metrics 下。"""
    document = copy.deepcopy(dict(evaluation))

    policy = Path(policy_path)
    try:
        sha256 = hashlib.sha256(policy.read_bytes()).hexdigest()
    except OSError:
        sha256 = None

    metadata = dict(document.get("metadata") or {})
    metadata.update(
        {
            "policy_path": str(policy.resolve()),
            "policy_sha256": sha256,
            "package_path": str(Path(package_path).resolve()),
            "versions": dict(versions),
            "git_commit": git_commit,
            "started_at": started_at,
            "duration_s": duration_s,
        }
    )
    document["metadata"] = metadata

    metrics = document.setdefault("metrics", {})
    markers = _not_collected()
    # 设计文档规定 doc["metrics"][key]；任务要求 JSON 顶层也出现，两处同源。
    document.update(copy.deepcopy(markers))
    metrics.update(markers)
    return document


def _fmt(value: Any, digits: int = _DIGITS) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, Mapping):
        return "，".join(f"{key}={_fmt(item, digits)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return "、".join(_fmt(item, digits) for item in value)
    return str(value)


def _scalar(node: Any) -> Any:
    """逐层剥开 {mean: ...}：多 trial 聚合后同一指标可能嵌套两层。"""
    value = node
    while isinstance(value, Mapping):
        value = value.get("mean")
    return value


def _stat(node: Any, digits: int = _DIGITS) -> str:
    """均值 ± 标准差；单值直接格式化。"""
    if not isinstance(node, Mapping):
        return _fmt(node, digits)
    mean = _scalar(node.get("mean"))
    if mean is None:
        return "—"
    std = _scalar(node.get("std"))
    return f"{float(mean):.{digits}f} ± {float(std or 0.0):.{digits}f}"


def _stat_max(values: Any) -> str:
    """多级结果里取均值的最大者（push 的最坏情况）。"""
    stats = [value for value in values or []
             if isinstance(value, Mapping)
             and _scalar(value.get("mean")) is not None
             and value.get("mean") is not None]
    if not stats:
        return "—"
    return _stat(max(stats, key=lambda item: float(_scalar(item["mean"]))))


def _ladder(stats: Any, unit: str, capped: bool) -> str:
    mean = _scalar(stats.get("mean") if isinstance(stats, Mapping) else stats)
    if mean is None:
        return "—"
    prefix = "≥ " if capped else ""
    return f"{prefix}{mean:g} {unit}".strip()


def _table(rows: list[tuple], header: tuple[str, ...]) -> list[str]:
    width = len(header)
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] * width) + " |"]
    lines.extend(
        "| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def _walk_section(walk: Mapping[str, Any]) -> list[str]:
    tracking = walk.get("tracking") or {}
    stability = walk.get("stability") or {}
    gait = walk.get("gait") or {}
    economy = walk.get("economy") or {}
    vx, vy = tracking.get("vx") or {}, tracking.get("vy") or {}
    direction = tracking.get("direction") or {}

    lines = ["## 指令追踪", ""]
    lines += _table(
        [
            ("前向速度误差 MAE (m/s)", _stat(vx.get("mae"))),
            ("前向速度平均偏差 (m/s)", _stat(vx.get("mean"))),
            ("前向速度 RMSE (m/s)", _stat(vx.get("rmse"))),
            ("横向速度误差 MAE (m/s)", _stat(vy.get("mae"))),
            ("航向角误差 MAE (°)", _stat(direction.get("mae_deg"))),
            ("航向角峰值 (°)", _stat(direction.get("peak_deg"))),
            ("速度指令响应 (m/s)", _stat(tracking.get("response_delta_vx"))),
        ],
        ("指标", "均值 ± 标准差（n 次试验）"),
    )
    lines.append("")

    lines += ["## 步态", ""]
    lines += _table(
        [
            ("步态周期 (s)", _stat(gait.get("period_s"))),
            ("周期误差 (s)", _stat(gait.get("period_error_s"))),
            ("目标周期 (s)", _stat(gait.get("target_period_s"))),
            ("完成周期数 (次)", _stat(gait.get("n_cycles"))),
        ],
        ("指标", "均值 ± 标准差（n 次试验）"),
    )
    lines.append("")

    lines += ["## 稳定性", ""]
    lines += _table(
        [
            ("横滚角均值 (°)", _stat((stability.get("roll_deg") or {}).get("mean"))),
            ("横滚角标准差 (°)", _stat((stability.get("roll_deg") or {}).get("std"))),
            ("俯仰角均值 (°)", _stat((stability.get("pitch_deg") or {}).get("mean"))),
            ("俯仰角标准差 (°)", _stat((stability.get("pitch_deg") or {}).get("std"))),
            ("关节振动 (rad/s²)", _stat(stability.get("joint_vibration_rad_s2"))),
        ],
        ("指标", "均值 ± 标准差（n 次试验）"),
    )
    lines.append("")
    if "fall" in walk:
        fall = walk.get("fall") or {}
        text = "未检测到跌倒" if not fall else (
            f"{float(fall.get('t', 0.0)):.2f} s（{fall.get('reason', '')}）")
        lines.append("- 标称试验跌倒：" + text)
        lines.append("")
    invalid = walk.get("invalid_trials") or []
    if invalid:
        lines.append(
            f"- 跌倒 trial 已排除出统计（编号 {invalid}），只保留在明细中。"
        )
        lines.append("")

    straight = walk.get("straight") or []
    if straight:
        lines += ["## 直线性", "",
                  "只统计横向速度与转向指令均为零的直行段；误差相对“段起点 + 前 0.2 s 航向均值”这条直线。", ""]
        rows = []
        for row in straight:
            label = f"vx={float(row['vx']):.1f} m/s"
            rows += [
                (f"{label} 横向偏差 RMS (m)", _stat(row.get("cross_track_rms_m"))),
                (f"{label} 段末横向偏移 (m)", _stat(row.get("cross_track_final_m"))),
                (f"{label} 每米横向漂移 (m/m)", _stat(row.get("drift_per_meter"))),
                (f"{label} 路径偏角 (°)", _stat(row.get("path_angle_deg"))),
            ]
        lines += _table(rows, ("指标", "均值 ± 标准差（n 次试验）"))
        lines.append("")

    lines += ["## 能耗", ""]
    lines += _table(
        [
            ("平均功率 (W)", _stat(economy.get("power_mean_w"))),
            ("总能耗 (J)", _stat(economy.get("energy_j"))),
            ("关节力矩均值 (N·m)", _stat(economy.get("tau_mean_nm"))),
            ("关节力矩 RMS (N·m)", _stat(economy.get("tau_rms_nm"))),
        ],
        ("指标", "均值 ± 标准差（n 次试验）"),
    )
    lines.append("")
    return lines


def _push_section(push: Mapping[str, Any]) -> list[str]:
    rows = []
    failed = []
    for result in push.get("directions") or []:
        direction = result.get("direction", "?")
        levels = result.get("levels") or []
        passing = [level for level in levels if level.get("valid")]
        if any(not level.get("valid") for level in levels) and not passing:
            failed.append(direction)
        rows.append(
            (
                f"{direction} 方向",
                _ladder(result.get("max_pass_n"), "N", bool(result.get("capped"))),
                _stat_max([level.get("recovery_s") for level in passing]),
                _stat_max([level.get("peak_roll_deg") for level in passing]),
                _stat_max([level.get("peak_pitch_deg") for level in passing]),
            )
        )
    lines = ["## 抗干扰（push）", ""]
    lines += _table(rows, ("方向", "最大承受推力", "恢复时间 (s)",
                           "最大横滚偏移 (°)", "最大俯仰偏移 (°)"))
    capped_flags = [bool(result.get("capped")) for result in push.get("directions") or []]
    if capped_flags and all(capped_flags):
        capped_text = "是（全部方向）"
    elif any(capped_flags):
        capped_text = "部分（有方向触顶）"
    else:
        capped_text = "否"
    lines += [
        "",
        f"- 是否触顶：{capped_text}（触顶表示测试力已用尽仍未失稳）",
    ]
    if failed:
        lines.append(f"- 有 trial 在最小力级即跌倒：{', '.join(failed)}"
                     "（最差值记 0 N）")
    lines.append("")
    return lines


def _payload_section(payload: Mapping[str, Any]) -> list[str]:
    capped = bool(payload.get("capped"))
    lines = ["## 负载适应（payload）", ""]
    lines += _table(
        [
            ("最大通过负载", _ladder(payload.get("max_pass_kg"), "kg", capped)),
            ("最差通过负载", _ladder(payload.get("worst_pass_kg"), "kg", False)),
            ("是否触顶", _fmt(capped)),
        ],
        ("指标", "值"),
    )
    lines.append("")
    return lines


def _latency_section(latency: Mapping[str, Any]) -> list[str]:
    steps = _scalar(latency.get("max_pass_steps"))
    millis = _scalar(latency.get("max_pass_ms"))
    value = "—"
    if steps is not None and millis is not None:
        prefix = "≥ " if latency.get("capped") else ""
        value = f"{prefix}{steps:g} steps({millis:g} ms)"
    lines = ["## 推理实时性（latency）", ""]
    lines += _table(
        [("最大容忍延迟", value), ("是否触顶", _fmt(bool(latency.get("capped"))))],
        ("指标", "值"),
    )
    lines.append("")
    return lines


def _metadata_section(metadata: Mapping[str, Any]) -> list[str]:
    versions = metadata.get("versions") or {}
    rows = [
        ("机器人", _fmt(metadata.get("robot"))),
        ("模型路径", _fmt(metadata.get("model_path"))),
        ("场景", _fmt(metadata.get("suite"))),
        ("试验次数", _fmt(metadata.get("trials"))),
        ("随机种子", _fmt(metadata.get("seed"))),
        ("控制步长 (s)", _fmt(metadata.get("control_dt"))),
        ("目标步态周期 (s)", _fmt(metadata.get("target_gait_period_s"))),
        ("策略文件", _fmt(metadata.get("policy_path"))),
        ("策略 SHA256", _fmt(metadata.get("policy_sha256"))),
        ("包路径", _fmt(metadata.get("package_path"))),
        ("依赖版本", _fmt(versions)),
        ("Git commit", _fmt(metadata.get("git_commit"))),
        ("开始时间 (UTC)", _fmt(metadata.get("started_at"))),
        ("耗时 (s)", _fmt(metadata.get("duration_s"))),
    ]
    return ["## 运行信息", ""] + _table(rows, ("项目", "值")) + [""]


def _not_collected_section() -> list[str]:
    rows = [
        (key, "未采集", reason) for key, reason in NOT_COLLECTED.items()
    ]
    lines = ["## 未采集指标", ""]
    lines += ["| 指标 | 状态 | 原因 |", "| --- | --- | --- |"]
    lines += [f"| {key} | {status} | {reason} |" for key, status, reason in rows]
    return lines + [
        "",
        "对应 JSON 字段：顶层 `sim_to_real` / `tuning_efficiency`，"
        "同时镜像在 `metrics` 下。",
        "",
    ]


def render_markdown(document: Mapping[str, Any]) -> str:
    metrics = document.get("metrics") or {}
    lines = ["# 模型评估报告", ""]
    lines += _metadata_section(document.get("metadata") or {})
    if "walk" in metrics:
        lines += _walk_section(metrics["walk"] or {})
    if "push" in metrics:
        lines += _push_section(metrics["push"] or {})
    if "payload" in metrics:
        lines += _payload_section(metrics["payload"] or {})
    if "latency" in metrics:
        lines += _latency_section(metrics["latency"] or {})
    lines += _not_collected_section()
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(document: Mapping[str, Any], out_dir: str) -> None:
    """写 metrics.json 与 report.md；raw/ 由 runner 负责，不在此重复。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(dict(document), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(render_markdown(document), encoding="utf-8")