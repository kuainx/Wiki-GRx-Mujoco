"""工况定义：只描述“跑什么”，不跑仿真、不算指标。

每个 spec 都是不可变 dataclass，构造时校验参数；runner 负责把 spec 变成
Episode 序列，analysis 负责把 Recording 变成指标。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .constants import (
    CONTROL_HZ,
    LATENCY_STEPS,
    LATENCY_VX_MAE_MAX,
    PAYLOAD_KG,
    PUSH_DIRECTIONS,
    PUSH_FORCES_N,
    STEADY_SKIP_S,
    TARGET_GAIT_PERIOD_S,
)

_warmup = 2.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class WalkSpec:
    """一段直行/转向的组合：每段 (vx, vy, wz, 秒数)。"""

    segments: tuple[tuple[float, float, float, float], ...]
    warmup_s: float = _warmup
    skip_s: float = STEADY_SKIP_S
    target_gait_period_s: float = TARGET_GAIT_PERIOD_S

    def __post_init__(self) -> None:
        _require(bool(self.segments), "walk 至少需要一段指令")
        for vx, vy, wz, seconds in self.segments:
            _require(seconds > 0.0, "每段时长必须为正")
            _require(abs(wz) <= 1.0, "wz 超出 [-1, 1] rad/s")
        _require(self.warmup_s >= 0.0, "warmup_s 不能为负")
        _require(0.0 <= self.skip_s, "skip_s 不能为负")

    def durations(self) -> tuple[float, ...]:
        return tuple(seconds for _, _, _, seconds in self.segments)


@dataclass(frozen=True)
class PushSpec:
    """定力脉冲：热身后走到 pulse_at_s，施加 pulse_s 秒的水平推力。"""

    force_n: float
    direction: str
    warmup_s: float = _warmup
    pulse_at_s: float = 5.0
    pulse_s: float = 0.2
    horizon_s: float = 12.0

    def __post_init__(self) -> None:
        _require(self.force_n > 0.0, "推力必须为正")
        _require(self.direction in PUSH_DIRECTIONS, f"未知推力方向：{self.direction}")
        _require(self.pulse_at_s >= self.warmup_s, "脉冲不得早于热身结束")
        _require(self.pulse_s > 0.0, "脉冲时长必须为正")
        _require(self.horizon_s > self.pulse_at_s + self.pulse_s, "记录时长太短")

    def vector(self) -> tuple[float, float, float]:
        sign = -1.0 if self.direction.startswith("-") else 1.0
        axis = 1 if self.direction.endswith("y") else 0
        force = [0.0, 0.0, 0.0]
        force[axis] = sign * self.force_n
        return tuple(force)

    def pulse_steps(self) -> int:
        return max(1, int(round(self.pulse_s * CONTROL_HZ)))


@dataclass(frozen=True)
class PayloadSpec:
    """恒定配重：在躯干质心挂 mass_kg 的点质量。"""

    mass_kg: float
    warmup_s: float = _warmup
    walk_s: float = 10.0

    def __post_init__(self) -> None:
        _require(self.mass_kg > 0.0, "配重必须为正")
        _require(self.walk_s > 0.0, "行走时长必须为正")


@dataclass(frozen=True)
class LatencySpec:
    """推理延迟：动作滞后 delay_steps 个控制步。"""

    delay_steps: int
    walk_s: float = 10.0
    vx_mae_max: float = LATENCY_VX_MAE_MAX

    def __post_init__(self) -> None:
        _require(self.delay_steps >= 0, "延迟步数不能为负")
        _require(self.walk_s > 0.0, "行走时长必须为正")

    @property
    def delay_ms(self) -> float:
        return self.delay_steps * 1000.0 / CONTROL_HZ


@dataclass(frozen=True)
class Suite:
    """一次评估要跑的全部工况。"""

    walk: WalkSpec
    pushes: tuple[PushSpec, ...] = field(default_factory=tuple)
    payloads: tuple[PayloadSpec, ...] = field(default_factory=tuple)
    latencies: tuple[LatencySpec, ...] = field(default_factory=tuple)


def default_suite(
    walk: WalkSpec | None = None,
    target_gait_period_s: float = TARGET_GAIT_PERIOD_S,
) -> Suite:
    walk = walk or WalkSpec(
        segments=(
            (0.5, 0.0, 0.0, 6.0),
            (1.0, 0.0, 0.0, 6.0),
            (0.6, 0.0, 0.0, 6.0),
            (0.6, 0.0, 0.4, 6.0),
            (0.4, 0.2, 0.0, 6.0),
        ),
        target_gait_period_s=target_gait_period_s,
    )
    return Suite(
        walk=walk,
        pushes=tuple(
            PushSpec(force_n=float(force), direction=direction)
            for direction in PUSH_DIRECTIONS
            for force in PUSH_FORCES_N
        ),
        payloads=tuple(PayloadSpec(mass_kg=float(mass)) for mass in PAYLOAD_KG),
        latencies=tuple(LatencySpec(delay_steps=steps) for steps in LATENCY_STEPS),
    )


def walk_duration_s(spec: WalkSpec) -> float:
    return spec.warmup_s + sum(spec.durations())


def push_duration_s(spec: PushSpec) -> float:
    return spec.horizon_s


def payload_duration_s(spec: PayloadSpec) -> float:
    return spec.warmup_s + spec.walk_s


def latency_duration_s(spec: LatencySpec) -> float:
    return _warmup + spec.walk_s


def strides(spec: WalkSpec) -> list[tuple[int, float, float, float]]:
    """把每段换算成 (控制步数, vx, vy, wz)，步数按 50 Hz 取整。"""
    out = []
    for vx, vy, wz, seconds in spec.segments:
        out.append((int(round(seconds * CONTROL_HZ)), vx, vy, wz))
    return out