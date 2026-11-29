import numpy

import mujoco

GRAVITY_VEC = (0.0, 0.0, -1.0)


def _quat_rotate_inverse(q, v):
    """Rotate v by the inverse of quaternion q (xyzw), float32 like mjsim."""
    shape = q.shape
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0).reshape(shape[0], 1)
    b = numpy.cross(q_vec, v) * q_w.reshape(shape[0], 1) * 2.0
    c = q_vec * numpy.sum(q_vec * v, axis=-1).reshape(shape[0], 1) * 2.0
    return a - b + c


class N1Env:
    """Headless MuJoCo environment replicating the mjsim observation/step loop."""

    def __init__(self, cfg, model_path: str, payload_kg: float = 0.0):
        if payload_kg != 0.0:
            raise NotImplementedError("payload_kg is not supported yet")

        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.model.opt.timestep = cfg.sim.dt
        self.data = mujoco.MjData(self.model)

        mj_joint_names = [self.model.jnt(i).name
                          for i in range(self.model.njnt)]
        q_dof_names = mj_joint_names[1:]

        q_obs_dof_names = [q_dof_names[cfg.observation.index_dofs[i]]
                           for i in range(cfg.observation.num_dofs)]

        self.q_dof_default = numpy.zeros(cfg.env.num_dofs, dtype=numpy.double)
        self.q_obs_dof_default = numpy.zeros(cfg.observation.num_dofs,
                                            dtype=numpy.double)

        for name, value in cfg.init_state.default_joint_angles.items():
            if name in q_dof_names:
                self.q_dof_default[q_dof_names.index(name)] = value
            if name in q_obs_dof_names:
                self.q_obs_dof_default[q_obs_dof_names.index(name)] = value

        self.action_scales = numpy.ones(cfg.observation.num_actions,
                                        dtype=numpy.double)

        for i in range(cfg.observation.num_actions):
            q_name = q_dof_names[cfg.observation.index_actions[i]]

            for action_name in cfg.control.action_names:
                if action_name in q_name:
                    self.action_scales[i] = cfg.control.action_scale[action_name]
                    break

        self.tau = numpy.zeros(cfg.env.num_dofs, dtype=numpy.double)
        self.quat = numpy.zeros(4, dtype=numpy.double)
        self.raw_action = numpy.zeros(cfg.observation.num_actions,
                                      dtype=numpy.double)
        self.applied_action = numpy.zeros(cfg.observation.num_actions,
                                          dtype=numpy.double)
        self.policy_input = numpy.zeros([1, cfg.env.num_stack_obs],
                                        dtype=numpy.float32)

        self._gvec = numpy.array([GRAVITY_VEC], dtype=numpy.float32)

        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_step(self.model, self.data)

        self.policy_input[:] = 0.0
        self.raw_action[:] = 0.0
        self.applied_action[:] = 0.0
        self.tau[:] = 0.0
        self.target_q = numpy.zeros(self.cfg.env.num_dofs, dtype=numpy.double)
        self.quat[:] = self.data.sensor("orientation").data
        self._step_count = 0

    def set_command(self, vx, vy, wz):
        self.cfg.command.lin_vel_x = vx
        self.cfg.command.lin_vel_y = vy
        self.cfg.command.ang_vel_yaw = wz

    def base_body_id(self) -> int:
        return int(self.model.body("base_link").id)

    def observe(self) -> numpy.ndarray:
        cfg = self.cfg

        q = self.data.qpos.astype(numpy.double)
        dq = self.data.qvel.astype(numpy.double)
        quat = self.data.sensor("orientation").data.astype(numpy.double)
        omega = self.data.sensor("angular-velocity").data.astype(numpy.double)
        self.quat[:] = quat

        q_dof = q[7:]
        dq_dof = dq[6:]

        q_obs_dof = numpy.zeros(cfg.observation.num_dofs, dtype=numpy.double)
        dq_obs_dof = numpy.zeros(cfg.observation.num_dofs, dtype=numpy.double)

        for i in range(cfg.observation.num_dofs):
            index = cfg.observation.index_dofs[i]

            q_obs_dof[i] = q_dof[index]
            dq_obs_dof[i] = dq_dof[index]

        obs = numpy.zeros([1, cfg.env.num_obs], dtype=numpy.float32)

        # quat: mujoco wxyz -> xyzw（与训练侧 torch 口径一致）
        quat_tensor = numpy.array([quat], dtype=numpy.float32)[:, [1, 2, 3, 0]]
        quat_proj = _quat_rotate_inverse(quat_tensor, self._gvec)

        omega_proj = numpy.array([omega], dtype=numpy.float32)

        q_obs_dof_offset = q_obs_dof - self.q_obs_dof_default

        scales = cfg.normalization.obs_scales
        num_dofs = cfg.observation.num_dofs
        num_actions = cfg.observation.num_actions

        obs[0, 0: 0 + 1] = cfg.command.lin_vel_x * scales.lin_vel
        obs[0, 1: 1 + 1] = cfg.command.lin_vel_y * scales.lin_vel
        obs[0, 2: 2 + 1] = cfg.command.ang_vel_yaw * scales.ang_vel
        obs[0, 3: 3 + 3] = omega_proj * scales.ang_vel
        obs[0, 6: 6 + 3] = quat_proj * scales.gravity
        obs[0, 9 + 0 * num_dofs: 9 + 1 * num_dofs] = \
            q_obs_dof_offset * scales.dof_pos
        obs[0, 9 + 1 * num_dofs: 9 + 2 * num_dofs] = \
            dq_obs_dof * scales.dof_vel
        obs[0, 9 + 2 * num_dofs: 9 + 2 * num_dofs + num_actions] = \
            self.raw_action * scales.action

        obs = numpy.clip(obs,
                         -cfg.normalization.clip_observations,
                         +cfg.normalization.clip_observations)

        num_obs = cfg.env.num_obs
        self.policy_input[0, 0: num_obs * (cfg.env.num_stack - 1)] = \
            self.policy_input[0, num_obs:]
        self.policy_input[0, num_obs * (cfg.env.num_stack - 1):] = obs[0, :]

        return self.policy_input.copy()

    def step(self, action: numpy.ndarray, delay_steps: int = 0):
        if delay_steps != 0:
            raise ValueError("delay_steps != 0 is not supported yet")

        cfg = self.cfg

        actions = numpy.clip(action,
                             cfg.normalization.clip_actions_min,
                             cfg.normalization.clip_actions_max)
        self.raw_action[:] = actions
        self.applied_action[:] = actions

        action_scaled = actions * self.action_scales

        actions_expanded = numpy.zeros(cfg.env.num_dofs, dtype=numpy.float32)

        for i in range(cfg.observation.num_actions):
            actions_expanded[cfg.observation.index_actions[i]] = action_scaled[i]

        self.target_q = actions_expanded + self.q_dof_default

        for _ in range(cfg.sim.decimation):
            q_dof = self.data.qpos[7:].astype(numpy.double)
            dq_dof = self.data.qvel[6:].astype(numpy.double)

            tau = (self.target_q - q_dof) * cfg.robot.kps \
                + (0 - dq_dof) * cfg.robot.kds
            tau = numpy.clip(tau,
                             -cfg.robot.tau_limit,
                             +cfg.robot.tau_limit)

            self.tau[:] = tau
            self.data.ctrl = tau
            mujoco.mj_step(self.model, self.data)

        self.quat[:] = self.data.sensor("orientation").data
        self._step_count += 1
