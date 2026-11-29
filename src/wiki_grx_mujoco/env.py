from collections import deque

import mujoco
import numpy

GRAVITY_VEC = (0.0, 0.0, -1.0)
FOOT_GEOM_PREFIXES = ("l_foot_sole", "r_foot_sole")
ACTION_HISTORY_LEN = 64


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
        self.cfg = cfg
        self.model = self._load_model(model_path, payload_kg)
        self.model.opt.timestep = cfg.sim.dt
        self.data = mujoco.MjData(self.model)

        self._foot_geom_ids = tuple(
            frozenset(i for i in range(self.model.ngeom)
                      if self.model.geom(i).name.startswith(prefix))
            for prefix in FOOT_GEOM_PREFIXES
        )
        self._foot_geom_id_set = self._foot_geom_ids[0] | self._foot_geom_ids[1]
        # 脚上除鞋底 box 外还有未命名的碰撞 mesh（foot_pitch_link 等）。判“非足底触地”
        # 必须按整条脚（body 名含 foot）排除，否则走路/负载时会把自己的脚当成撞地。
        self._foot_body_geom_ids = frozenset(
            i for i in range(self.model.ngeom)
            if "foot" in self.model.body(self.model.geom_bodyid[i]).name
        )
        self._floor_geom_id = int(self.model.geom("floor").id)

        self._cmd = (cfg.command.lin_vel_x,
                     cfg.command.lin_vel_y,
                     cfg.command.ang_vel_yaw)
        self._action_history = deque(maxlen=ACTION_HISTORY_LEN)
        self._push_until = None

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

    @staticmethod
    def _load_model(model_path: str, payload_kg: float):
        if payload_kg == 0.0:
            return mujoco.MjModel.from_xml_path(model_path)

        spec = mujoco.MjSpec.from_file(model_path)
        torso = spec.body("torso_link")
        # MjsBody 默认把子 body 的 ipos 设成 pos，会令质量点偏移到 2*pos；
        # 显式 ipos=0 才等价于“质心处附加配重”。
        torso.add_body(name="payload", pos=torso.ipos, ipos=[0.0, 0.0, 0.0],
                       mass=payload_kg)
        return spec.compile()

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
        self._action_history.clear()
        self._clear_push()

    def set_command(self, vx, vy, wz):
        self._cmd = (vx, vy, wz)

    def base_body_id(self) -> int:
        return int(self.model.body("base_link").id)

    def foot_force(self) -> numpy.ndarray:
        """每只脚的总法向接触力（N），按 (l_foot, r_foot) 顺序返回。

        口径：floor 与足底 geom 之间的接触点，取 mj_contactForce 的 force[0]
        （contact frame 法向分量），逐点累加。
        """
        forces = numpy.zeros(len(self._foot_geom_ids), dtype=numpy.double)
        contact_force = numpy.zeros(6, dtype=numpy.double)

        for i in range(self.data.ncon):
            contact = self.data.contact[i]

            if contact.geom1 != self._floor_geom_id \
                    and contact.geom2 != self._floor_geom_id:
                continue

            for foot_index, foot_ids in enumerate(self._foot_geom_ids):
                if contact.geom1 in foot_ids or contact.geom2 in foot_ids:
                    mujoco.mj_contactForce(self.model, self.data, i, contact_force)
                    forces[foot_index] += contact_force[0]
                    break

        return forces

    def foot_contact(self, threshold_n: float = 5.0) -> numpy.ndarray:
        """逐脚判断是否着地（foot_force > threshold_n）。"""
        return self.foot_force() > threshold_n

    def floor_nonfoot_contact(self) -> bool:
        """是否存在 floor 与“非足底、非 floor”geom 的接触（例如摔倒）。"""
        for i in range(self.data.ncon):
            contact = self.data.contact[i]

            if contact.geom1 == self._floor_geom_id:
                other = contact.geom2
            elif contact.geom2 == self._floor_geom_id:
                other = contact.geom1
            else:
                continue

            if other not in self._foot_body_geom_ids:
                return True

        return False

    def apply_push(self, force_xyz, duration_s=None):
        """对 base body 施加外推力（世界系，N）。

        duration_s=None 表示持续到手动清零；否则从当前仿真时间起自动清零。
        force_xyz=None 等价于清零。
        """
        if force_xyz is None:
            self._clear_push()
            self._push_until = None
            return

        force = numpy.asarray(force_xyz, dtype=numpy.double)
        if force.shape != (3,) or not numpy.all(numpy.isfinite(force)):
            raise ValueError("force_xyz must be a finite 3-vector")

        self.data.xfrc_applied[self.base_body_id(), :3] = force
        if duration_s is None:
            self._push_until = None
        else:
            self._push_until = float(self.data.time) + float(duration_s)

    def _clear_push(self):
        self.data.xfrc_applied[:, :] = 0.0
        self._push_until = None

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

        obs[0, 0: 0 + 1] = self._cmd[0] * scales.lin_vel
        obs[0, 1: 1 + 1] = self._cmd[1] * scales.lin_vel
        obs[0, 2: 2 + 1] = self._cmd[2] * scales.ang_vel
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
        if delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")
        if delay_steps >= ACTION_HISTORY_LEN:
            raise ValueError(
                f"delay_steps must be < {ACTION_HISTORY_LEN}, "
                "otherwise the delay queue silently truncates"
            )

        cfg = self.cfg

        actions = numpy.clip(action,
                             cfg.normalization.clip_actions_min,
                             cfg.normalization.clip_actions_max)
        self._action_history.append(actions.copy())

        # reset 后立即调用时历史里只有当前这一步，没有可用的旧动作。
        if len(self._action_history) > delay_steps:
            issued = self._action_history[-(delay_steps + 1)]
        else:
            issued = self._action_history[0]

        self.raw_action[:] = issued
        self.applied_action[:] = issued * self.action_scales

        action_scaled = self.applied_action

        actions_expanded = numpy.zeros(cfg.env.num_dofs, dtype=numpy.float32)

        for i in range(cfg.observation.num_actions):
            actions_expanded[cfg.observation.index_actions[i]] = action_scaled[i]

        self.target_q = actions_expanded + self.q_dof_default

        for _ in range(cfg.sim.decimation):
            if self._push_until is not None and self.data.time >= self._push_until:
                self._clear_push()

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
