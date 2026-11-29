import glob
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np

from wiki_grx_mujoco.config.n1_config_walk_refine import N1Config
from wiki_grx_mujoco.env import N1Env
from wiki_grx_mujoco.evaluation import runner
from wiki_grx_mujoco.evaluation.constants import LATENCY_STEPS
from wiki_grx_mujoco.evaluation.metrics import latency_result, payload_result
from wiki_grx_mujoco.evaluation.runner import (
    DEFAULT_SUITE,
    aggregate_trials,
    evaluate,
    run_latency,
    run_walk,
)


class TestLadders(unittest.TestCase):
    def test_payload_all_pass_marks_capped(self):
        levels = [{"kg": k, "valid": True} for k in range(1, 11)]
        out = payload_result(levels)
        self.assertEqual(out["max_pass_kg"], 10)
        self.assertTrue(out["capped"])

    def test_payload_first_fail_sets_worst(self):
        levels = [{"kg": k, "valid": k <= 6} for k in range(1, 11)]
        out = payload_result(levels)
        self.assertEqual(out["max_pass_kg"], 6)
        self.assertEqual(out["worst_pass_kg"], 6)

    def test_latency_all_pass_marks_capped(self):
        levels = [{"steps": s, "valid": True, "vx_mae": 0.05} for s in LATENCY_STEPS]
        self.assertTrue(latency_result(levels)["capped"])


class TestRunnerSmoke(unittest.TestCase):
    def _out_dir(self) -> str:
        # shortcut: not tempfile.TemporaryDirectory - its 0o700 mkdtemp dirs are
        # unreadable under Windows sandboxes that police directory ACLs.
        path = Path(tempfile.gettempdir()) / f"ladders-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        path.mkdir()
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return str(path)

    def test_walk_with_zero_policy_produces_schema(self):
        tmp = self._out_dir()
        doc = evaluate(N1Config, lambda obs: np.zeros(13), tmp,
                       suite=["walk"], trials=2)
        self.assertEqual(doc["schema_version"], "1.0")
        self.assertIn("walk", doc["scenarios"])
        # 零策略站不住（约 3 s 跌倒），walk 应整体标记 invalid 而不是给假指标。
        walk = doc["metrics"]["walk"]
        self.assertEqual(walk["status"], "invalid")
        self.assertEqual(walk["n"], 0)
        self.assertEqual(walk["invalid_trials"], [0, 1])
        self.assertTrue(glob.glob(os.path.join(tmp, "raw", "*.npz")))

    def test_bad_action_shape_raises(self):
        with self.assertRaises(ValueError):
            evaluate(N1Config, lambda obs: np.zeros(12), self._out_dir(), suite=["walk"])

    def test_nan_action_raises(self):
        with self.assertRaises(ValueError):
            evaluate(N1Config, lambda obs: np.full(13, np.nan), self._out_dir(), suite=["walk"])


class TestRunnerSemantics(unittest.TestCase):
    def _out_dir(self) -> str:
        # shortcut: same sandbox-friendly temp dir pattern as TestRunnerSmoke.
        path = Path(tempfile.gettempdir()) / f"semantics-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        path.mkdir()
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return str(path)

    def test_each_trial_starts_from_reset(self):
        tmp = self._out_dir()
        evaluate(N1Config, lambda obs: np.zeros(13), tmp, suite=["walk"], trials=2)
        starts = []
        for trial in (0, 1):
            with np.load(os.path.join(tmp, "raw", f"walk__t{trial}.npz")) as data:
                starts.append(float(data["t"][0]))
        # 不 reset 的话第二个 trial 会从上一段末尾（约 32 s）接着跑。
        self.assertLess(starts[1], 0.1)
        self.assertAlmostEqual(starts[0], starts[1])

    def test_latency_uses_last_five_seconds_without_steady_skip(self):
        seen = []
        real = runner.metrics.tracking

        def spy(rec, windows, skip_s=0.0):
            seen.append((list(windows), float(skip_s)))
            return real(rec, windows, skip_s=skip_s)

        with mock.patch.object(runner.metrics, "tracking", spy):
            evaluate(N1Config, lambda obs: np.zeros(13), self._out_dir(),
                     suite=["latency"], trials=1)
        walk_s = DEFAULT_SUITE["latency"].walk_s
        self.assertTrue(seen)
        self.assertEqual(seen[0][0], [(walk_s - 5.0, walk_s)])
        self.assertEqual(seen[0][1], 0.0)

    def test_shape_change_mid_run_raises(self):
        calls = {"n": 0}

        def policy(obs):
            calls["n"] += 1
            return np.zeros(13) if calls["n"] == 1 else np.zeros(1)

        with self.assertRaises(ValueError):
            evaluate(N1Config, policy, self._out_dir(), suite=["walk"])

    def test_nan_action_mid_run_raises(self):
        calls = {"n": 0}

        def policy(obs):
            calls["n"] += 1
            return np.zeros(13) if calls["n"] == 1 else np.full(13, np.nan)

        with self.assertRaises(ValueError):
            evaluate(N1Config, policy, self._out_dir(), suite=["walk"])

    def test_ladder_worst_counts_trial_that_failed_every_level(self):
        summary = runner._ladder_across_trials(
            [
                {"max_pass_kg": None, "worst_pass_kg": None, "capped": False},
                {"max_pass_kg": 10.0, "worst_pass_kg": 10.0, "capped": True},
            ],
            "max_pass_kg",
            "worst_pass_kg",
        )
        # 首级就失败的 trial 不能从最差值里消失。
        self.assertEqual(summary["worst_pass_kg"], 0.0)
        self.assertAlmostEqual(summary["max_pass_kg"]["mean"], 10.0)

    def test_push_worst_counts_trial_failing_at_min_force(self):
        def result(max_pass):
            return {
                "directions": {
                    "+x": {"max_pass_n": max_pass, "capped": False,
                           "levels": []},
                },
                "records": {},
            }

        with mock.patch.object(runner, "run_push",
                               side_effect=[result(None), result(100.0)]):
            doc = evaluate(N1Config, lambda obs: np.zeros(13),
                           self._out_dir(), suite=["push"], trials=2)
        direction = doc["metrics"]["push"]["directions"]["+x"]
        self.assertEqual(direction["worst_pass_n"], 0.0)
        self.assertEqual(direction["max_pass_n"]["mean"], 100.0)

    def test_walk_invalid_trials_excluded_from_aggregate(self):
        good = {"tracking": {"vx": {"mae": 0.1, "n": 5}}, "valid": True}
        bad = {"tracking": {"vx": {"mae": 9.9, "n": 5}}, "valid": False}
        with mock.patch.object(runner, "run_walk", return_value=None), \
                mock.patch.object(runner, "_walk_trial_metrics",
                                  side_effect=[bad, good]), \
                mock.patch.object(runner, "_save"):
            doc = evaluate(N1Config, lambda obs: np.zeros(13),
                           self._out_dir(), suite=["walk"], trials=2)
        walk = doc["metrics"]["walk"]
        self.assertEqual(walk["n"], 1)
        self.assertEqual(walk["invalid_trials"], [0])
        self.assertAlmostEqual(walk["tracking"]["vx"]["mae"]["mean"], 0.1)

    def test_push_pulse_starts_at_absolute_five_seconds(self):
        cfg = N1Config
        env = N1Env(cfg, runner._model_path(cfg, "N1"))
        starts = []
        real_apply = env.apply_push

        def spy(force_xyz, duration_s=None):
            starts.append(float(env.data.time))
            return real_apply(force_xyz, duration_s=duration_s)

        env.apply_push = spy
        spec = runner.DEFAULT_SUITE["push"]
        runner.run_push(env, spec, lambda obs: np.zeros(13), trial=0, seed=0)
        # 设计：热身 2 s 后行走到绝对 t=5 s 再加脉冲。
        self.assertAlmostEqual(starts[0], 5.0, delta=0.1)

    def test_aggregate_trials_counts_trials_and_keeps_leaf_n(self):
        out = aggregate_trials([
            {"vx": {"mae": 1.0, "n": 5}},
            {"vx": {"mae": 3.0, "n": 7}},
        ])
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["vx"]["mae"]["n"], 2)
        self.assertAlmostEqual(out["vx"]["mae"]["mean"], 2.0)


if __name__ == "__main__":
    unittest.main()