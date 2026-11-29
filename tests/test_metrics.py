import io
import json
import math
import types
import unittest

import numpy as np

from wiki_grx_mujoco.evaluation import assert_local_package
from wiki_grx_mujoco.evaluation.metrics import (
    aggregate,
    attitude_deg,
    body_velocity,
    detect_fall,
    economy,
    gait,
    stability,
    tracking,
)
from wiki_grx_mujoco.evaluation.recorder import Record, Recorder, save_npz

N_ACTUATED = 13


def euler_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """ZYX 欧拉角 -> 四元数 (w, x, y, z)，与 MuJoCo orientation 传感器同序。"""
    cr, sr = math.cos(roll_rad / 2.0), math.sin(roll_rad / 2.0)
    cp, sp = math.cos(pitch_rad / 2.0), math.sin(pitch_rad / 2.0)
    cy, sy = math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def make_rec(n=200, dt=0.02, vx=0.0, roll_deg=0.0, pitch_deg=0.0,
             tau=0.0, dq=0.0, contacts=None,
             cmd=(0.5, 0.0, 0.0), z=0.7) -> Record:
    """合成 Record：只填指标会用到的槽位，不构造真实 env。"""
    t = np.arange(n, dtype=float) * dt
    actuated_idx = np.arange(N_ACTUATED)

    qpos = np.zeros((n, 30))
    qpos[:, 2] = z

    qvel = np.zeros((n, 29))
    qvel[:, 0] = vx
    qvel[:, 6 + actuated_idx] = dq

    tau_arr = np.zeros((n, 23))
    tau_arr[:, actuated_idx] = tau

    quat = np.tile(euler_quat(np.deg2rad(roll_deg), np.deg2rad(pitch_deg), 0.0),
                   (n, 1))

    foot_contact = np.zeros((n, 2), dtype=bool)
    if contacts is not None:
        foot_contact[:] = contacts

    return Record(
        t=t,
        qpos=qpos,
        qvel=qvel,
        ctrl=np.zeros((n, 23)),
        tau=tau_arr,
        action=np.zeros((n, N_ACTUATED)),
        cmd=np.tile(np.asarray(cmd, dtype=float), (n, 1)),
        quat=quat,
        foot_force=np.zeros((n, 2)),
        foot_contact=foot_contact,
        floor_nonfoot_contact=np.zeros(n, dtype=bool),
        actuated_idx=actuated_idx,
        events={},
    )


class TestAttitude(unittest.TestCase):
    def test_euler_angles_roundtrip(self):
        quat = euler_quat(np.deg2rad(10.0), np.deg2rad(-20.0), np.deg2rad(30.0))
        roll, pitch, yaw = attitude_deg(quat)
        self.assertAlmostEqual(roll, 10.0, places=6)
        self.assertAlmostEqual(pitch, -20.0, places=6)
        self.assertAlmostEqual(yaw, 30.0, places=6)


class TestBodyVelocity(unittest.TestCase):
    def test_world_velocity_rotated_into_body_frame(self):
        rec = make_rec(n=4, vx=1.0)
        rec.quat[:] = euler_quat(0.0, 0.0, np.pi / 2.0)
        vel = body_velocity(rec)
        self.assertEqual(vel.shape, (4, 2))
        np.testing.assert_allclose(vel[:, 0], 0.0, atol=1e-9)
        np.testing.assert_allclose(vel[:, 1], -1.0, atol=1e-9)


class TestTracking(unittest.TestCase):
    def test_mae_is_constant_velocity_error(self):
        rec = make_rec(vx=0.6, cmd=(0.5, 0, 0))
        out = tracking(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["vx"]["mae"], 0.1, places=6)
        self.assertAlmostEqual(out["vx"]["mean"], 0.1, places=6)

    def test_steady_window_skips_first_two_seconds(self):
        rec = make_rec(vx=0.0, cmd=(0.5, 0, 0))
        rec.t[:] = np.arange(len(rec.t)) * 0.02
        rec.qvel[:, 0] = np.where(rec.t < 2.0, 1.5, 0.5)  # 前 2 s 偏快，不参与
        out = tracking(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["vx"]["mean"], 0.0, places=6)

    def test_window_without_steady_samples_is_insufficient(self):
        rec = make_rec(n=50)  # 只覆盖 0–0.98 s
        out = tracking(rec, [(0.0, 1.0)])
        self.assertEqual(out["status"], "insufficient_data")


class TestTrackingDirection(unittest.TestCase):
    def test_frozen_yaw_reports_direction_error(self):
        # 实测偏航恒为 0，指令 0.4 rad/s：参考按 0.4*t 累积，稳态段误差应可复算。
        rec = make_rec(n=300, cmd=(0.5, 0.0, 0.4))
        out = tracking(rec, [(0.0, 6.0)])
        steady_t = rec.t[rec.t >= 2.0]
        expected = float(np.degrees(0.4 * np.mean(steady_t)))
        self.assertAlmostEqual(out["direction"]["mae_deg"], expected, delta=1.0)
        peak = float(np.degrees(0.4 * np.max(steady_t)))
        self.assertAlmostEqual(out["direction"]["peak_deg"], peak, delta=1.0)

    def test_skip_s_zero_does_not_drop_first_two_seconds(self):
        rec = make_rec(n=500, cmd=(0.5, 0.0, 0.0))
        rec.qvel[:, 0] = np.where(rec.t < 7.0, 1.5, 0.5)
        default = tracking(rec, [(5.0, 10.0)])
        full = tracking(rec, [(5.0, 10.0)], skip_s=0.0)
        self.assertAlmostEqual(default["vx"]["mean"], 0.0, places=6)
        # 5–7 s 有 1.0 m/s 误差，5–10 s 均值 = 2/5
        self.assertAlmostEqual(full["vx"]["mean"], 0.4, places=6)


class TestStability(unittest.TestCase):
    def test_constant_roll_mean_and_zero_std(self):
        rec = make_rec(roll_deg=3.0)
        out = stability(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["roll_deg"]["mean"], 3.0, places=3)
        self.assertAlmostEqual(out["roll_deg"]["std"], 0.0, places=6)


class TestGait(unittest.TestCase):
    def test_period_error_from_known_onsets(self):
        # 左脚每 1.0 s 触地一次，目标 0.9 s -> 误差 0.1 s
        rec = make_rec()
        rec.foot_contact[:] = False
        rec.foot_contact[0::50, 0] = True  # 50 Hz，每 1.0 s
        out = gait(rec, 0.9)
        self.assertAlmostEqual(out["period_s"], 1.0, places=6)
        self.assertAlmostEqual(out["period_error_s"], 0.1, places=6)

    def test_no_contact_is_insufficient_not_zero(self):
        rec = make_rec()
        rec.foot_contact[:] = False
        out = gait(rec, 0.9)
        self.assertIsNone(out["period_s"])
        self.assertEqual(out["status"], "insufficient_data")

    def test_block_contact_period_not_sample_spacing(self):
        # 每个周期有 3 个连续触地样本；只数“任一样本”会把周期算成 0.02 s。
        rec = make_rec(n=300)
        rec.foot_contact[:] = False
        for start in range(0, 300, 50):
            rec.foot_contact[start:start + 3, 0] = True
        out = gait(rec, 1.0)
        self.assertAlmostEqual(out["period_s"], 1.0, places=6)
        self.assertEqual(out["n_onsets"], 6)


class TestVibration(unittest.TestCase):
    def test_oscillation_flags_and_smooth_ramp_does_not(self):
        n = 200
        smooth = make_rec(n=n)
        smooth.qvel[:, 6] = np.linspace(0.0, 1.0, n)  # 线性斜坡 -> 加速度恒定
        oscillating = make_rec(n=n)
        oscillating.qvel[:, 6] = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)

        flat = stability(smooth, [(0.0, 4.0)])["joint_vibration_rad_s2"]["mean"]
        shaken = stability(oscillating, [(0.0, 4.0)])["joint_vibration_rad_s2"]["mean"]
        # 卷积 same 模式在端点补零会留 ~1e-3 的边缘残差，与震荡量级差两个数量级。
        self.assertLess(flat, 1e-2)
        # 单关节震荡、指标对 13 关节取均值，故量级约 6 rad/s^2。
        self.assertGreater(shaken, 5.0)


class TestEconomy(unittest.TestCase):
    def test_constant_power_and_energy(self):
        rec = make_rec(n=200, tau=10.0, dq=2.0)  # 13 关节，稳态 2–4 s 共 100 步
        out = economy(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["power_mean_w"], 13 * 20.0, places=3)
        self.assertAlmostEqual(out["energy_j"], 13 * 20.0 * 2.0, delta=1e-6)


class TestFall(unittest.TestCase):
    def test_fall_time_from_pitch(self):
        rec = make_rec(n=200)
        rec.quat[100:] = euler_quat(0.0, np.deg2rad(40.0), 0.0)
        self.assertAlmostEqual(detect_fall(rec), 100 * 0.02, delta=0.02)

    def test_short_large_tilt_is_not_a_fall(self):
        rec = make_rec(n=200)
        rec.quat[100:109] = euler_quat(0.0, np.deg2rad(40.0), 0.0)  # 8*0.02=0.16 s
        self.assertIsNone(detect_fall(rec))

    def test_tilt_held_200ms_is_a_fall_at_onset(self):
        rec = make_rec(n=200)
        rec.quat[100:111] = euler_quat(0.0, np.deg2rad(40.0), 0.0)  # 10*0.02=0.20 s
        self.assertAlmostEqual(detect_fall(rec), 2.0, places=6)

    def test_low_base_needs_its_shorter_persistence(self):
        short = make_rec(n=200)
        short.qpos[100:104, 2] = 0.2  # 0.06 s < 0.1 s
        self.assertIsNone(detect_fall(short))
        held = make_rec(n=200)
        held.qpos[100:106, 2] = 0.2  # 0.10 s
        self.assertAlmostEqual(detect_fall(held), 2.0, places=6)

    def test_nonfoot_contact_held_200ms_is_a_fall(self):
        rec = make_rec(n=200)
        rec.floor_nonfoot_contact[100:111] = True
        self.assertAlmostEqual(detect_fall(rec), 2.0, places=6)


class TestAggregate(unittest.TestCase):
    def test_single_trial_has_zero_std(self):
        out = aggregate([1.5])
        self.assertEqual(out["n"], 1)
        self.assertEqual(out["std"], 0.0)


class TestLocalPackage(unittest.TestCase):
    def test_repo_src_passes_and_other_path_raises(self):
        assert_local_package()  # 当前安装正确
        with self.assertRaises(RuntimeError):
            assert_local_package(r"C:\elsewhere\src\wiki_grx_mujoco\__init__.py")


class _FakeEnv:
    """Duck-typed N1Env：只提供 recorder 需要的字段与方法。"""

    def __init__(self):
        self.data = types.SimpleNamespace(
            time=0.0,
            qpos=np.zeros(30),
            qvel=np.zeros(29),
            ctrl=np.zeros(23),
        )
        self.tau = np.zeros(23)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.cfg = types.SimpleNamespace(
            observation=types.SimpleNamespace(index_dofs=list(range(N_ACTUATED))))

    def foot_force(self):
        return np.array([1.0, 2.0])

    def foot_contact(self, threshold_n=5.0):
        return self.foot_force() > threshold_n

    def floor_nonfoot_contact(self):
        return True


class TestRecorder(unittest.TestCase):
    def test_capture_finishes_into_arrays(self):
        env = _FakeEnv()
        rec = Recorder(env)
        for k in range(3):
            env.data.time = 0.02 * k
            env.tau[:] = k
            rec.capture(np.full(N_ACTUATED, 0.5), (0.5, 0.0, 0.0))
        out = rec.finish()

        self.assertEqual(out.t.shape, (3,))
        self.assertEqual(out.qpos.shape, (3, 30))
        self.assertEqual(out.qvel.shape, (3, 29))
        self.assertEqual(out.tau.shape, (3, 23))
        self.assertEqual(out.action.shape, (3, 13))
        self.assertEqual(out.cmd.shape, (3, 3))
        self.assertEqual(out.quat.shape, (3, 4))
        self.assertEqual(out.foot_force.shape, (3, 2))
        self.assertEqual(out.foot_contact.shape, (3, 2))
        self.assertEqual(out.floor_nonfoot_contact.shape, (3,))
        np.testing.assert_array_equal(out.actuated_idx, np.arange(N_ACTUATED))
        self.assertEqual(out.tau[2, 0], 2.0)
        self.assertTrue(out.floor_nonfoot_contact.all())

    def test_save_npz_roundtrip(self):
        rec = make_rec(n=3)
        # np.savez 接受 file-like，避免在受限沙箱里创建/删除临时目录。
        buffer = io.BytesIO()
        save_npz(rec, buffer)
        buffer.seek(0)
        with np.load(buffer) as data:
            self.assertEqual(data["qvel"].shape, (3, 29))
            self.assertEqual(data["actuated_idx"].shape, (N_ACTUATED,))
            self.assertIn("events", data.files)

    def test_save_npz_events_are_json_not_repr(self):
        rec = make_rec(n=2)
        rec.events = {"fall_s": None, "push_n": 60.0}
        buffer = io.BytesIO()
        save_npz(rec, buffer)
        buffer.seek(0)
        with np.load(buffer) as data:
            self.assertEqual(json.loads(data["events"].item()), rec.events)


if __name__ == "__main__":
    unittest.main()
