"""场景参数：walk / push / payload / latency 的默认取值（设计 §6）。"""

from dataclasses import dataclass

from .constants import (
    LATENCY_STEPS,
    LATENCY_VX_MAE_MAX,
    PAYLOAD_KG,
    PUSH_DIRECTIONS,
    PUSH_FORCES_N,
)


@dataclass(frozen=True)
class WalkSpec:
    """零指令热身 + 5 段指令；段内前 2 s 用于收敛、不计指标。"""

    warmup_s: float = 2.0
    segments: tuple = (
        (0.5, 0.0, 0.0, 6.0),
        (1.0, 0.0, 0.0, 6.0),
        (0.6, 0.0, 0.0, 6.0),
        (0.6, 0.0, 0.4, 6.0),
        (0.4, 0.2, 0.0, 6.0),
    )


@dataclass(frozen=True)
class PushSpec:
    warmup_s: float = 2.0
    # 设计 §6：从 t=0 起算绝对时刻，行走到 5 s 再加脉冲（不是热身后再走 5 s）。
    pulse_at_s: float = 5.0
    pulse_s: float = 0.2
    horizon_s: float = 12.0
    forces: tuple = PUSH_FORCES_N
    directions: tuple = PUSH_DIRECTIONS


@dataclass(frozen=True)
class PayloadSpec:
    warmup_s: float = 2.0
    walk_s: float = 10.0
    masses: tuple = PAYLOAD_KG


@dataclass(frozen=True)
class LatencySpec:
    walk_s: float = 10.0
    delays: tuple = LATENCY_STEPS
    vx_mae_max: float = LATENCY_VX_MAE_MAX


DEFAULT_SUITE = {
    "walk": WalkSpec(),
    "push": PushSpec(),
    "payload": PayloadSpec(),
    "latency": LatencySpec(),
}