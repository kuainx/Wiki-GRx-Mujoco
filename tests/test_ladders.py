"""场景阶梯与 runner 语义（schema 2.0）。

分三层：纯函数的阶梯汇总、零策略冒烟、场景语义（需要 torch）。
"""

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from wiki_grx_mujoco.config.n1_config_walk_refine import N1Config
from wiki_grx_mujoco.evaluation import analysis, runner
from wiki_grx_mujoco.evaluation.analysis import latency_result, payload_result
from wiki_grx_mujoco.evaluation.policy_adapter import PolicyContractError
from wiki_grx_mujoco.evaluation.scenarios import WalkSpec, default_suite

try:  # pragma: no cover - 环境相关
    import torch
except ImportError:  # pragma: no cover
    torch = None

needs_torch = unittest.skipUnless(torch is not None, "需要 torch 才能跑策略")


def _zero_policy(obs):
    return torch.zeros(N1Config.env.num_actions)


def _real_policy(testcase: unittest.TestCase):
    policy = Path(__file__).resolve().parents[1] / "robots" / "N1" / "policy" / \
        "policy_jit_walk_refine.pt"
    if not policy.exists():
        testcase.skipTest("缺少真策略")
    module = torch.jit.load(str(policy))

    def fn(obs):
        return module(obs)[0].numpy()

    return fn


def _out_dir(testcase: unittest.TestCase) -> Path:
    import shutil
    import uuid
    path = Path.cwd() / "eval_results" / "_tests" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    testcase.addCleanup(shutil.rmtree, path, True)
    return path


class TestLadderResults(unittest.TestCase):
    def test_payload_all_pass_marks_capped(self):
        levels = [{"kg": kg, "valid": True} for kg in (1, 2, 3)]
        result = payload_result(levels)
        self.assertEqual(result["max_pass_kg"], 3)
        self.assertTrue(result["capped"])

    def test_payload_first_fail_sets_worst(self):
        levels = [{"kg": 1, "valid": False}, {"kg": 2, "valid": False}]
        result = payload_result(levels)
        self.assertIsNone(result["max_pass_kg"])
        self.assertEqual(result["worst_pass_kg"], 0.0)

    def test_latency_all_pass_marks_capped(self):
        levels = [{"steps": steps, "valid": True} for steps in (1, 2, 3)]
        result = latency_result(levels)
        self.assertEqual(result["max_pass_steps"], 3)
        self.assertEqual(result["max_pass_ms"], 60)
        self.assertTrue(result["capped"])


class TestLadderAcrossTrials(unittest.TestCase):
    def test_ladder_capped_requires_all_trials(self):
        levels = [[{"kg": 1, "valid": True}], [{"kg": 1, "valid": True}]]
        result = runner._ladder(levels, trials=2)
        self.assertTrue(result["capped"])
        self.assertEqual(result["max_pass"], 1)

    def test_ladder_counts_trial_that_failed_every_level(self):
        levels = [[{"kg": 1, "valid": True}, {"kg": 2, "valid": True}],
                  [{"kg": 1, "valid": False}, {"kg": 2, "valid": False}]]
        result = runner._ladder(levels, trials=2)
        self.assertEqual(result["worst_pass"], 0)
        self.assertEqual(result["failed_trials"], 1)
        self.assertFalse(result["capped"])


class TestRunnerSmoke(unittest.TestCase):
    @needs_torch
    def test_zero_policy_walk_is_invalid_not_nan(self):
        from wiki_grx_mujoco.evaluation.runner import evaluate
        doc = evaluate(N1Config, _zero_policy, _out_dir(self), names=("walk",))
        walk = doc["metrics"]["walk"]
        self.assertEqual(walk["status"], "invalid")
        self.assertIsNone(walk["fall"])

    @needs_torch
    def test_bad_action_shape_raises(self):
        from wiki_grx_mujoco.evaluation.runner import evaluate
        with self.assertRaises(PolicyContractError):
            evaluate(N1Config, lambda obs: torch.zeros(3), _out_dir(self),
                     names=("walk",))

    @needs_torch
    def test_nan_action_raises(self):
        from wiki_grx_mujoco.evaluation.runner import evaluate
        with self.assertRaises(PolicyContractError):
            evaluate(N1Config, lambda obs: torch.full((13,), float("nan")),
                     _out_dir(self), names=("walk",))


class TestScenarioSemantics(unittest.TestCase):
    @needs_torch
    def test_each_trial_starts_from_reset(self):
        out = _out_dir(self)
        spec = WalkSpec(segments=((0.4, 0.0, 0.0, 3.0),))
        r0, _ = runner.run_walk(N1Config, _zero_policy, spec, 0, 100, out, perturb=False)
        r1, _ = runner.run_walk(N1Config, _zero_policy, spec, 1, 101, out, perturb=True)
        self.assertLess(float(r0.t[0]), 0.1)
        self.assertAlmostEqual(float(r0.t[0]), float(r1.t[0]), places=6)

    @needs_torch
    def test_latency_measures_last_five_seconds(self):
        fn = _real_policy(self)
        out = _out_dir(self)
        spec = default_suite().latencies[0]
        calls = []
        real = analysis.tracking

        def spy(rec, windows, skip_s=0.0):
            calls.append(windows[0])
            return real(rec, windows, skip_s=skip_s)

        with mock.patch.object(analysis, "tracking", spy):
            _, result = runner.run_latency(N1Config, fn, spec, 0, 7, out)
        self.assertIsNotNone(result["vx_mae"])
        self.assertTrue(calls)
        start, end = calls[0].start, calls[0].end
        self.assertEqual(end - start, int(round(5.0 * 50)))
        self.assertAlmostEqual(end / 50.0, 2.0 + spec.walk_s, delta=0.15)

    @needs_torch
    def test_push_pulse_starts_at_absolute_five_seconds(self):
        fn = _real_policy(self)
        out = _out_dir(self)
        spec = default_suite().pushes[0]
        rec, result = runner.run_push(N1Config, fn, spec, 0, 11, out, perturb=False)
        self.assertEqual(result["status"], "ok")
        pulse = rec.marker("pulse.start")
        self.assertAlmostEqual(pulse["t"], 5.0, delta=0.06)

    def test_walk_aggregate_drops_invalid_trial(self):
        good = {
            "valid": True,
            "fall": None,
            "tracking": {"status": "ok",
                         "vx": {k: 1.0 for k in ("mean", "mae", "rmse")},
                         "vy": {k: 0.5 for k in ("mean", "mae", "rmse")},
                         "direction": {"mae_deg": 2.0, "peak_deg": 3.0},
                         "response_delta_vx": 1.0},
            "stability": {"roll_deg": {"mean": 0.0, "std": 0.1},
                          "pitch_deg": {"mean": 0.0, "std": 0.1},
                          "joint_vibration_rad_s2": {"mean": 1.0}},
            "gait": {"status": "ok", "period_s": 0.5, "period_error_s": 0.4,
                     "target_period_s": 0.9, "n_cycles": 10, "reason": None},
            "economy": {"power_mean_w": 100.0, "energy_j": 500.0,
                        "tau_mean_nm": 5.0, "tau_rms_nm": 6.0},
        }
        bad = {"valid": False, "fall": {"t": 3.0, "step": 150, "reason": "attitude"}}
        merged = runner.aggregate_walk([good, bad])
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(merged["n"], 1)
        self.assertEqual(merged["invalid_trials"], [1])
        self.assertEqual(merged["gait"]["period_s"]["mean"], 0.5)


if __name__ == "__main__":
    unittest.main()