import os
import unittest

import mujoco
import numpy as np

from wiki_grx_mujoco.config.n1_config_walk_refine import N1Config
from wiki_grx_mujoco.env import GRAVITY_VEC, N1Env

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(REPO, "robots", "N1", "mjcf", "scene.xml")


def _quat_rotate_inverse(q, v):
    """numpy float32 版 quat_rotate_inverse，公式同原 mjsim.py 26-33 行。"""
    shape = q.shape
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0).reshape(shape[0], 1)
    b = np.cross(q_vec, v) * q_w.reshape(shape[0], 1) * 2.0
    c = q_vec * (q_vec * v).sum(axis=-1, keepdims=True) * 2.0
    return a - b + c


def _gravity_body_via_rotmat(quat_wxyz):
    """独立于 _quat_rotate_inverse 的口径：用旋转矩阵 R^T g 算机体坐标系重力。"""
    w, x, y, z = quat_wxyz
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return rot.T @ np.array([0.0, 0.0, -1.0])


def reference_obs(cfg, q, dq, quat, omega, q_obs_default, last_action):
    """逐字复刻原 mjsim.py 190-225 行的单帧观测（48 维 float32）。"""
    q = np.asarray(q, dtype=np.double)
    dq = np.asarray(dq, dtype=np.double)
    quat = np.asarray(quat, dtype=np.double)
    omega = np.asarray(omega, dtype=np.double)

    q_dof = q[7:]
    dq_dof = dq[6:]

    q_obs_dof = np.zeros(cfg.observation.num_dofs, dtype=np.double)
    dq_obs_dof = np.zeros(cfg.observation.num_dofs, dtype=np.double)

    for i in range(cfg.observation.num_dofs):
        index = cfg.observation.index_dofs[i]

        q_obs_dof[i] = q_dof[index]
        dq_obs_dof[i] = dq_dof[index]

    obs = np.zeros([1, cfg.env.num_obs], dtype=np.float32)

    # quat: mujoco wxyz -> pytorch xyzw
    quat_xyzw = np.array([quat]).astype(np.float32)[:, [1, 2, 3, 0]]
    gvec = np.array([[GRAVITY_VEC[0], GRAVITY_VEC[1], GRAVITY_VEC[2]]],
                    dtype=np.float32)
    quat_proj = _quat_rotate_inverse(quat_xyzw, gvec)

    omega_proj = np.array([omega]).astype(np.float32)

    q_obs_dof_offset = q_obs_dof - np.asarray(q_obs_default, dtype=np.double)

    scaled = cfg.normalization.obs_scales
    num_dofs = cfg.observation.num_dofs
    num_actions = cfg.observation.num_actions

    obs[0, 0:1] = cfg.command.lin_vel_x * scaled.lin_vel
    obs[0, 1:2] = cfg.command.lin_vel_y * scaled.lin_vel
    obs[0, 2:3] = cfg.command.ang_vel_yaw * scaled.ang_vel
    obs[0, 3:6] = omega_proj * scaled.ang_vel
    obs[0, 6:9] = quat_proj * scaled.gravity
    obs[0, 9 + 0 * num_dofs: 9 + 1 * num_dofs] = \
        q_obs_dof_offset * scaled.dof_pos
    obs[0, 9 + 1 * num_dofs: 9 + 2 * num_dofs] = \
        dq_obs_dof * scaled.dof_vel
    obs[0, 9 + 2 * num_dofs: 9 + 2 * num_dofs + num_actions] = \
        np.asarray(last_action, dtype=np.double) * scaled.action

    return np.clip(obs,
                   -cfg.normalization.clip_observations,
                   +cfg.normalization.clip_observations)


def reference_defaults(cfg, model):
    """复刻原 mjsim.py 80-152 行的关节默认角与动作缩放解析。"""
    mj_joint_names = [model.jnt(i).name for i in range(model.njnt)]
    q_dof_names = mj_joint_names[1:]

    q_obs_dof_names = [q_dof_names[cfg.observation.index_dofs[i]]
                       for i in range(cfg.observation.num_dofs)]

    q_dof_default = np.zeros(cfg.env.num_dofs, dtype=np.double)
    q_obs_dof_default = np.zeros(cfg.observation.num_dofs, dtype=np.double)

    for name, value in cfg.init_state.default_joint_angles.items():
        if name in q_dof_names:
            q_dof_default[q_dof_names.index(name)] = value
        if name in q_obs_dof_names:
            q_obs_dof_default[q_obs_dof_names.index(name)] = value

    action_scales = np.ones(cfg.observation.num_actions, dtype=np.double)

    for i in range(cfg.observation.num_actions):
        q_name = q_dof_names[cfg.observation.index_actions[i]]

        for action_name in cfg.control.action_names:
            if action_name in q_name:
                action_scales[i] = cfg.control.action_scale[action_name]
                break

    return q_dof_default, q_obs_dof_default, action_scales


def reference_step(cfg, model, data, action, action_scales, q_dof_default):
    """复刻原 mjsim.py 232-263 行的 clip->scale->expand->target_q->PD。"""
    actions = np.clip(action,
                      cfg.normalization.clip_actions_min,
                      cfg.normalization.clip_actions_max)

    action_scaled = actions * action_scales

    actions_expanded = np.zeros(cfg.env.num_dofs, dtype=np.float32)

    for i in range(cfg.observation.num_actions):
        actions_expanded[cfg.observation.index_actions[i]] = action_scaled[i]

    target_q = actions_expanded + q_dof_default

    for _ in range(cfg.sim.decimation):
        q_dof = data.qpos[7:].astype(np.double)
        dq_dof = data.qvel[6:].astype(np.double)

        tau = (target_q - q_dof) * cfg.robot.kps + (0 - dq_dof) * cfg.robot.kds
        tau = np.clip(tau,
                      -cfg.robot.tau_limit,
                      +cfg.robot.tau_limit)

        data.ctrl = tau
        mujoco.mj_step(model, data)


class TestObsParity(unittest.TestCase):
    def test_observe_matches_reference_on_random_state(self):
        env = N1Env(N1Config, SCENE)
        env.set_command(0.6, -0.2, 0.3)
        rng = np.random.default_rng(0)
        num_obs = N1Config.env.num_obs
        num_stack = N1Config.env.num_stack
        stack = np.zeros((1, N1Config.env.num_stack_obs), dtype=np.float32)
        for _ in range(5):
            env.data.qpos[:] = rng.normal(0, 0.1, env.model.nq) + env.model.qpos0
            env.data.qpos[3:7] = [1, 0, 0, 0]
            env.data.qvel[:] = rng.normal(0, 0.2, env.model.nv)
            mujoco.mj_forward(env.model, env.data)
            got = env.observe()
            frame = reference_obs(N1Config, env.data.qpos, env.data.qvel,
                                  env.quat, env.data.qvel[3:6],
                                  env.q_obs_dof_default, env.raw_action)
            stack[0, : num_obs * (num_stack - 1)] = stack[0, num_obs:]
            stack[0, num_obs * (num_stack - 1):] = frame[0]
            np.testing.assert_array_equal(got, stack)

    def test_gravity_projection_uses_real_attitude(self):
        # 单位四元数下重力投影恒为 (0,0,-1)，测不出 b/c 项；
        # 这里用随机姿态 + 旋转矩阵独立口径覆盖非单位四元数路径。
        env = N1Env(N1Config, SCENE)
        env.set_command(0.0, 0.0, 0.0)
        rng = np.random.default_rng(7)
        for _ in range(5):
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            env.data.qpos[3:7] = quat
            mujoco.mj_forward(env.model, env.data)
            obs = env.observe()
            expected = _gravity_body_via_rotmat(quat)
            last_frame = (N1Config.env.num_stack - 1) * N1Config.env.num_obs
            np.testing.assert_allclose(obs[0, last_frame + 6:last_frame + 9],
                                       expected, atol=1e-5, rtol=0)


class TestStepParity(unittest.TestCase):
    def test_step_matches_reference_after_300_control_steps(self):
        env = N1Env(N1Config, SCENE)
        ref_model = mujoco.MjModel.from_xml_path(SCENE)
        ref_model.opt.timestep = N1Config.sim.dt
        ref_data = mujoco.MjData(ref_model)
        mujoco.mj_step(ref_model, ref_data)
        env.reset()
        q_dof_default, _, action_scales = reference_defaults(N1Config, ref_model)
        rng = np.random.default_rng(1)
        for _ in range(300):
            action = np.clip(rng.normal(0, 0.3, 13), -1, 1)
            env.step(action)
            reference_step(N1Config, ref_model, ref_data, action,
                           action_scales, q_dof_default)
        np.testing.assert_allclose(env.data.qpos, ref_data.qpos,
                                   atol=1e-9, rtol=0)
        np.testing.assert_allclose(env.data.qvel, ref_data.qvel,
                                   atol=1e-9, rtol=0)

    def test_reset_returns_to_initial_height(self):
        env = N1Env(N1Config, SCENE)
        env.step(np.zeros(13))
        env.reset()
        # reset 后紧跟一次 mj_step 会让脚底穿透瞬间被接触求解抬升约 1.4 mm，
        # 这是与 mjsim 初始化一致的行为，因此容差放到 delta=0.01。
        self.assertAlmostEqual(float(env.data.qpos[2]), 0.70, delta=0.01)


class TestContract(unittest.TestCase):
    def test_delay_steps_unsupported(self):
        env = N1Env(N1Config, SCENE)
        with self.assertRaises(ValueError):
            env.step(np.zeros(13), delay_steps=1)

    def test_payload_unsupported(self):
        with self.assertRaises(NotImplementedError):
            N1Env(N1Config, SCENE, payload_kg=5.0)

    def test_interface_shapes(self):
        env = N1Env(N1Config, SCENE)
        self.assertEqual(env.base_body_id(), 1)
        obs = env.observe()
        self.assertEqual(obs.shape, (1, 960))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(env.tau.shape, (23,))
        self.assertEqual(env.quat.shape, (4,))
        self.assertEqual(env.raw_action.shape, (13,))
        self.assertEqual(env.applied_action.shape, (13,))
        self.assertEqual(env.q_obs_dof_default.shape, (13,))
        self.assertEqual(GRAVITY_VEC, (0, 0, -1))


if __name__ == "__main__":
    unittest.main()
