import unittest

import numpy as np

from wiki_grx_mujoco.env import StepSample
from wiki_grx_mujoco.evaluation.episode import Episode

NQ, NV, NU, NA = 30, 29, 23, 13


class FakeEnv:
    def __init__(self):
        self.cfg = type("Cfg", (), {"observation": type(
            "Obs", (), {"index_dofs": list(range(13))})()})()
        self.data = type("Data", (), {
            "time": 0.0,
            "qpos": np.zeros(NQ),
            "qvel": np.zeros(NV),
            "ctrl": np.zeros(NU),
        })()
        self.tau = np.zeros(NU)
        self.raw_action = np.zeros(NA)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.commands = []
        self.calls = 0

    def set_command(self, vx, vy, wz):
        self.commands.append((vx, vy, wz))

    def observe(self):
        return np.zeros((1, 960), dtype=np.float32)

    def step(self, action):
        self.calls += 1
        t = 0.02 * self.calls
        return StepSample(
            k=self.calls - 1, t=t, qpos=np.zeros(NQ), qvel=np.zeros(NV),
            ctrl=np.zeros(NU), tau=np.zeros(NU), action=np.asarray(action),
            cmd=np.zeros(3), quat_wxyz=self.quat, foot_force=np.zeros(2),
            foot_contact=np.array([False, False]),
            floor_nonfoot_contact=False)


class FakeAdapter:
    def __init__(self):
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        return np.zeros(NA)


class TestEpisode(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.adapter = FakeAdapter()
        self.episode = Episode(self.env, self.adapter)

    def test_run_steps_returns_half_open_window_in_control_steps(self):
        first = self.episode.run_steps(3)
        second = self.episode.run_steps(2)
        self.assertEqual((first.start, first.end), (0, 3))
        self.assertEqual((second.start, second.end), (3, 5))
        self.assertEqual(len(second), 2)
        self.assertEqual(self.env.calls, 5)
        self.assertEqual(self.adapter.calls, 5)

    def test_negative_steps_rejected(self):
        with self.assertRaises(ValueError):
            self.episode.run_steps(-1)

    def test_finish_records_every_step_and_markers(self):
        self.episode.set_command(1.0, 0.0, 0.0)
        self.episode.run_steps(2)
        self.episode.mark("push_start", {"force_n": 60.0})
        self.episode.run_steps(1)
        rec = self.episode.finish()

        self.assertEqual(len(rec), 3)
        np.testing.assert_allclose(rec["t"], [0.02, 0.04, 0.06])
        self.assertEqual(self.env.commands, [(1.0, 0.0, 0.0)])
        self.assertEqual([m["name"] for m in rec.markers], ["push_start"])
        self.assertEqual(rec.markers[0]["step"], 2)
        self.assertEqual(rec.markers[0]["meta"]["force_n"], 60.0)
        self.assertEqual(rec.actuated_idx.tolist(), list(range(13)))

    def test_duplicate_marker_rejected(self):
        self.episode.mark("a")
        with self.assertRaises(ValueError):
            self.episode.mark("a")

    def test_finish_without_steps_yields_empty_recording(self):
        rec = self.episode.finish()
        self.assertEqual(len(rec), 0)
        self.assertEqual(rec["qpos"].shape, (0, NQ))
        self.assertEqual(rec["foot_contact"].shape, (0, 2))

    def test_recording_arrays_are_read_only(self):
        self.episode.run_steps(1)
        rec = self.episode.finish()
        with self.assertRaises(ValueError):
            rec["tau"][0, 0] = 1.0