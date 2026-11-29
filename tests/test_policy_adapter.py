import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - 仅用于无 torch 的开发机
    torch = None

from wiki_grx_mujoco.evaluation.policy_adapter import (
    ACTION_HISTORY_LEN,
    PolicyAdapter,
    PolicyContractError,
)

OBS = np.zeros((1, 960), dtype=np.float32)
A = 13


def constant_module(value):
    class Const(torch.nn.Module):
        def forward(self, x):
            return torch.full((1, A), float(value))

    return Const()


@unittest.skipUnless(torch is not None, "需要 torch 才能调用策略")
class TestPolicyAdapter(unittest.TestCase):
    def test_zero_delay_passes_current_action(self):
        adapter = PolicyAdapter(constant_module(0.5), 960, A)
        np.testing.assert_allclose(adapter.act(OBS), np.full(A, 0.5))

    def test_delay_repeats_earliest_action_until_history_fills(self):
        adapter = PolicyAdapter(constant_module(0.5), 960, A, delay_steps=2)
        for _ in range(2):
            np.testing.assert_allclose(adapter.act(OBS), np.full(A, 0.5))

    def test_delay_returns_action_from_n_steps_ago(self):
        class Ramp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = 0.0

            def forward(self, x):
                self.value += 1.0
                return torch.full((1, A), self.value)

        adapter = PolicyAdapter(Ramp(), 960, A, delay_steps=2)
        outputs = [adapter.act(OBS)[0] for _ in range(5)]
        np.testing.assert_allclose(outputs, [1.0, 1.0, 1.0, 2.0, 3.0])

    def test_rejects_wrong_observation_shape(self):
        adapter = PolicyAdapter(constant_module(0.0), 960, A)
        with self.assertRaises(PolicyContractError):
            adapter.act(np.zeros((1, 959), dtype=np.float32))

    def test_rejects_wrong_action_shape(self):
        class Wide(torch.nn.Module):
            def forward(self, x):
                return torch.zeros((1, A + 1))

        with self.assertRaises(PolicyContractError):
            PolicyAdapter(Wide(), 960, A).act(OBS)

    def test_rejects_non_finite_action(self):
        with self.assertRaises(PolicyContractError):
            PolicyAdapter(constant_module(float("nan")), 960, A).act(OBS)

    def test_delay_bounds_are_enforced(self):
        for bad in (-1, ACTION_HISTORY_LEN):
            with self.assertRaises(ValueError):
                PolicyAdapter(constant_module(0.0), 960, A, delay_steps=bad)