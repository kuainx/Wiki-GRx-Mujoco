"""analysis 指标库的合成数据测试：公式、窗口与失败路径。"""

import unittest

import numpy as np

from wiki_grx_mujoco.evaluation.analysis import (
    aggregate,
    attitude_deg,
    body_velocity,
    detect_fall,
    economy,
    gait,
    latency_result,
    payload_result,
    robustness,
    stability,
    tracking,
)
from wiki_grx_mujoco.evaluation.recording import Recording, Window

DT = 0.02
ACTUATED = np.arange(13)


def _quat(roll=0.0, pitch=0.0, yaw=0.0):
    cr, sr = np.cos(roll / 2.0), np.sin(roll / 2.0)
    cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
    cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def make_rec(n=200, vx=0.0, vy=0.0, yaw=0.0, cmd=(0.0, 0.0, 0.0), tau=0.0,
             dq=0.0, contact=None, z=0.7, roll=0.0, pitch=0.0, times=None):
    t = (np.arange(n) + 1) * DT if times is None else np.asarray(times)
    qpos = np.zeros((n, 30))
    qpos[:, 2] = z
    qvel = np.zeros((n, 29))
    qvel[:, 0] = vx
    qvel[:, 1] = vy
    if np.ndim(dq) == 0:
        qvel[:, 6 + ACTUATED] = dq
    else:
        qvel[:, 6 + ACTUATED] = np.asarray(dq, dtype=float)[:, None]
    tau_column = np.full((n, 23), tau) if np.ndim(tau) == 0 else np.repeat(
        np.asarray(tau, dtype=float)[:, None], 23, axis=1)
    quat = np.stack([_quat(roll=r, pitch=pitch, yaw=yaw)
                     for r in (np.atleast_1d(roll) if np.ndim(roll) else [roll])]) \
        if np.ndim(roll) else np.tile(_quat(roll=roll, pitch=pitch, yaw=yaw), (n, 1))
    columns = {
        "k": np.arange(n),
        "t": t,
        "qpos": qpos,
        "qvel": qvel,
        "ctrl": np.zeros((n, 23)),
        "tau": tau_column,
        "action": np.zeros((n, 13)),
        "cmd": np.tile(np.asarray(cmd, dtype=float), (n, 1)),
        "quat": quat,
        "foot_force": np.zeros((n, 2)),
        "foot_contact": np.zeros((n, 2), dtype=bool) if contact is None
        else np.asarray(contact),
        "floor_nonfoot_contact": np.zeros(n, dtype=bool),
    }
    return Recording(columns, actuated_idx=ACTUATED)


class TestAttitudeAndVelocity(unittest.TestCase):
    def test_attitude_roundtrip(self):
        roll, pitch, yaw = attitude_deg(_quat(0.1, -0.2, 0.3))
        self.assertAlmostEqual(roll, np.degrees(0.1), places=6)
        self.assertAlmostEqual(pitch, np.degrees(-0.2), places=6)
        self.assertAlmostEqual(yaw, np.degrees(0.3), places=6)

    def test_body_velocity_rotates_world_into_body_frame(self):
        rec = make_rec(n=10, vx=1.0, vy=0.0, yaw=np.pi / 2.0)
        velocity = body_velocity(rec)
        np.testing.assert_allclose(velocity[0], [0.0, -1.0], atol=1e-9)


class TestTracking(unittest.TestCase):
    def test_mae_measures_command_error(self):
        rec = make_rec(n=200, vx=1.0, cmd=(0.9, 0.0, 0.0))
        result = tracking(rec, [Window(0, 200)])
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["vx"]["mae"], 0.1, places=6)
        self.assertEqual(result["n_steps"], 100)  # 跳过前 2 s

    def test_skip_window_reduces_steps(self):
        rec = make_rec(n=200)
        result = tracking(rec, [Window(0, 200)], skip_s=0.0)
        self.assertEqual(result["n_steps"], 200)

    def test_no_window_is_insufficient(self):
        result = tracking(make_rec(n=50), [])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["vx"])


class TestStability(unittest.TestCase):
    def test_roll_mean_and_std(self):
        rec = make_rec(n=200, roll=0.05)
        result = stability(rec, [Window(0, 200)])
        self.assertAlmostEqual(result["roll_deg"]["mean"],
                               np.degrees(0.05), places=5)
        self.assertAlmostEqual(result["roll_deg"]["std"], 0.0, places=9)

    def test_vibration_counts_acceleration(self):
        rec = make_rec(n=200, dq=0.0)
        quiet = stability(rec, [Window(0, 200)])
        self.assertAlmostEqual(quiet["joint_vibration_rad_s2"]["mean"], 0.0)

    def test_window_before_recording_is_insufficient(self):
        result = stability(make_rec(n=10), [Window(100, 120)])
        self.assertEqual(result["status"], "insufficient_data")


class TestGait(unittest.TestCase):
    def test_period_from_foot_strikes(self):
        n = 400
        contact = np.zeros((n, 2), dtype=bool)
        for step in range(50, n, 50):  # 每 1.0 s 左脚触地一次
            contact[step:step + 10, 0] = True
        rec = make_rec(n=n, contact=contact)
        result = gait(rec, target_period_s=0.9)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["period_s"], 1.0, places=6)
        self.assertAlmostEqual(result["period_error_s"], 0.1, places=6)
        self.assertEqual(result["n_cycles"], 6)

    def test_single_cycle_is_insufficient(self):
        contact = np.zeros((200, 2), dtype=bool)
        contact[50:60, 0] = True
        result = gait(make_rec(contact=contact), target_period_s=0.9)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["period_s"])


class TestEconomy(unittest.TestCase):
    def test_power_and_energy_use_trapezoid(self):
        # 13 个受控关节，每关节 |tau*dq| = 1*20 = 20 W -> 合计 260 W。
        rec = make_rec(n=200, tau=1.0, dq=20.0)
        result = economy(rec, [Window(0, 200)])
        self.assertAlmostEqual(result["power_mean_w"], 260.0, places=6)
        # 稳态势能区间 [t[100], t[199]]，恒定功率 -> 260 * 跨度
        expected = 260.0 * ((199 - 100) * DT)
        self.assertAlmostEqual(result["energy_j"], expected, places=6)
        self.assertAlmostEqual(result["tau_mean_nm"], 1.0, places=6)

    def test_variable_power_uses_nonuniform_dt(self):
        # 前 5 帧功率 0 W、后 5 帧 100 W，末段 dt 更大；梯形积分要按真实 dt 累加。
        n = 10
        times = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.2])
        tau = np.array([0, 0, 0, 0, 0, 10, 10, 10, 10, 10], dtype=float)
        rec = make_rec(n=n, times=times, tau=tau, dq=np.where(tau > 0, 10.0, 0.0))
        result = economy(rec, [Window(0, n)], skip_s=0.0)
        self.assertEqual(result["status"], "ok")
        # 节点功率 0,0,0,0,0,1300,1300,1300,1300,1300 W（13 关节各 100 W）
        expected = (5.0 + 30.0 + 40.0) * 13.0
        self.assertAlmostEqual(result["energy_j"], expected, places=6)


class TestFallDetection(unittest.TestCase):
    def test_tilt_triggers_fall(self):
        rec = make_rec(n=200, roll=np.deg2rad(35.0))
        fall = detect_fall(rec)
        self.assertIsNotNone(fall)
        self.assertEqual(fall["reason"], "tilt")
        self.assertAlmostEqual(fall["t"], DT, places=6)

    def test_low_base_triggers_fall(self):
        rec = make_rec(n=200, z=0.2)
        fall = detect_fall(rec)
        self.assertEqual(fall["reason"], "low_base")

    def test_short_glitch_is_not_a_fall(self):
        roll = np.zeros(200)
        roll[50:55] = np.deg2rad(35.0)  # 0.1 s 的短抖动，不到判跌要求的 0.2 s
        self.assertIsNone(detect_fall(make_rec(n=200, roll=roll)))
        upright = make_rec(n=200)
        self.assertIsNone(detect_fall(upright))


class TestRobustness(unittest.TestCase):
    def test_recovery_counts_from_pulse_end(self):
        n = 300
        roll = np.zeros(n)
        roll[100:120] = 0.5  # 脉冲期间大姿态
        rec = make_rec(n=n, roll=roll)
        result = robustness(rec, Window(100, 120))
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["peak_roll_deg"], np.degrees(0.5), places=5)
        self.assertIsNotNone(result["recovery_s"])


class TestStepResults(unittest.TestCase):
    def test_payload_capped(self):
        levels = [{"kg": kg, "valid": True} for kg in (1, 2, 3)]
        result = payload_result(levels)
        self.assertTrue(result["capped"])
        self.assertEqual(result["max_pass_kg"], 3)

    def test_latency_ms(self):
        levels = [{"steps": steps, "valid": steps <= 3} for steps in (1, 2, 4)]
        result = latency_result(levels)
        self.assertEqual(result["max_pass_steps"], 2)
        self.assertAlmostEqual(result["max_pass_ms"], 40.0)

    def test_aggregate_empty(self):
        self.assertEqual(aggregate([])["n"], 0)


if __name__ == "__main__":
    unittest.main()