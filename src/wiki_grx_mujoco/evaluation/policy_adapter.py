"""策略接入的唯一入口：观测/动作契约与延迟都在这里，越界立刻失败。

刻意不在这里做任何物理：非法输出不会进入 MuJoCo，普通摔倒仍是正常结论。
"""

from collections import deque

import numpy as np

ACTION_HISTORY_LEN = 64


class PolicyContractError(ValueError):
    """策略违反输入/输出契约；该步不得进入仿真。"""


class PolicyAdapter:
    """把 TorchScript 策略包成 `act(stacked_obs) -> action`，并实现整数步延迟。"""

    def __init__(self, module, num_stack_obs: int, num_actions: int,
                 delay_steps: int = 0, name: str = "policy"):
        if delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")
        if delay_steps >= ACTION_HISTORY_LEN:
            raise ValueError(
                f"delay_steps must be < {ACTION_HISTORY_LEN}，否则队列会静默截断")
        self._module = module
        self._num_stack_obs = int(num_stack_obs)
        self._num_actions = int(num_actions)
        self._delay_steps = int(delay_steps)
        self._name = name
        self._history = deque(maxlen=ACTION_HISTORY_LEN)

    @property
    def delay_steps(self) -> int:
        return self._delay_steps

    def act(self, stacked_obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(stacked_obs)
        if obs.shape != (1, self._num_stack_obs):
            raise PolicyContractError(
                f"{self._name} 输入观测形状应为 (1, {self._num_stack_obs})，"
                f"实际 {obs.shape}")

        import torch

        with torch.no_grad():
            raw = self._module(torch.from_numpy(obs.astype(np.float32)))
        if hasattr(raw, "detach"):
            raw = raw.detach().cpu().numpy()
        action = np.asarray(raw, dtype=float)

        if action.ndim == 2 and action.shape[0] == 1:
            action = action[0]
        if action.shape != (self._num_actions,):
            raise PolicyContractError(
                f"{self._name} 输出形状应为 ({self._num_actions},)，"
                f"实际 {np.asarray(raw).shape}")
        if not np.all(np.isfinite(action)):
            bad = action[~np.isfinite(action)][0]
            raise PolicyContractError(
                f"{self._name} 输出含非有限值（例如 {bad}），该步不进入仿真")

        self._history.append(action.copy())
        if len(self._history) > self._delay_steps:
            return self._history[-(self._delay_steps + 1)].copy()
        return self._history[0].copy()