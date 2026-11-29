from collections import deque
from dataclasses import dataclass

import mujoco
import numpy

ACTION_HISTORY_LEN = 64
"""延迟队列的最大长度（控制步）。超出即拒绝，避免静默截断。"""

GRAVITY_VEC = (0.0, 0.0, -1.0)
FOOT_GEOM_PREFIXES = ("l_foot_sole", "r_foot_sole")


@dataclass(frozen=True)
class StepSample:
    """一个控制步结束后的环境快照；数组均为 copy，调用方可安全持有。"""

    k: int
    t: float
    qpos: numpy.ndarray
    qvel: numpy.ndarray
    ctrl: numpy.ndarray
    tau: numpy.ndarray
    action: numpy.ndarray
    cmd: numpy.ndarray
    quat_wxyz: numpy.ndarray
    foot_force: numpy.ndarray
    foot_contact: numpy.ndarray
    floor_nonfoot_contact: bool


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
        self._push_substeps_left = 0
        self._action_history = deque(maxlen=ACTION_HISTORY_LEN)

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
        self.clear_push()
        self._action_history.clear()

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

    def push_for(self, force_xyz, n_steps: int):
        """对 base body 施加世界系外力，持续 n_steps 个控制步（按物理子步倒数）。

        时刻与时长都是整数步，不比较浮点 data.time。
        """
        force = numpy.asarray(force_xyz, dtype=numpy.double)
        if force.shape != (3,) or not numpy.all(numpy.isfinite(force)):
            raise ValueError("force_xyz must be a finite 3-vector")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")

        self.data.xfrc_applied[self.base_body_id(), :3] = force
        self._push_substeps_left = int(n_steps) * int(self.cfg.sim.decimation)

    def clear_push(self):
        self.data.xfrc_applied[self.base_body_id(), :3] = 0.0
        self._push_substeps_left = 0

    def apply_push(self, force_xyz, duration_s=None, n_steps=None):
        """shortcut: 旧接口（时长按秒），P3 迁移调用方后删除；新代码用 push_for。"""
        if force_xyz is None:
            self.clear_push()
            return
        if n_steps is None:
            if duration_s is None:
                n_steps = 1
            else:
                control_dt = self.cfg.sim.dt * self.cfg.sim.decimation
                n_steps = max(1, round(float(duration_s) / control_dt))
        self.push_for(force_xyz, int(n_steps))

    def remaining_push_steps(self) -> int:
        return self._push_substeps_left // int(self.cfg.sim.decimation)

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

    def step(self, action: numpy.ndarray, delay_steps: int = 0) -> StepSample:
        """推进一个控制步；action 为策略原始输出（未乘 action_scale）。"""
        cfg = self.cfg

        if delay_steps:
            # shortcut: 旧接口兼容，延迟将迁往 PolicyAdapter（P3 删除）。
            if not 0 <= delay_steps < ACTION_HISTORY_LEN:
                raise ValueError(
                    f"delay_steps must be in [0, {ACTION_HISTORY_LEN})")
            self._action_history.append(numpy.asarray(action, dtype=numpy.double))
            index = min(delay_steps, len(self._action_history) - 1)
            action = self._action_history[-1 - index]

        actions = numpy.clip(action,
                             cfg.normalization.clip_actions_min,
                             cfg.normalization.clip_actions_max)
        self.raw_action[:] = actions
        self.applied_action[:] = actions * self.action_scales

        action_scaled = self.applied_action

        actions_expanded = numpy.zeros(cfg.env.num_dofs, dtype=numpy.float32)

        for i in range(cfg.observation.num_actions):
            actions_expanded[cfg.observation.index_actions[i]] = action_scaled[i]

        self.target_q = actions_expanded + self.q_dof_default

        # 记录每个物理子步的真实执行力矩，取均值作为该控制步的力矩。
        substep_tau = numpy.zeros((cfg.sim.decimation, cfg.env.num_dofs),
                                  dtype=numpy.double)

        for substep in range(cfg.sim.decimation):
            q_dof = self.data.qpos[7:].astype(numpy.double)
            dq_dof = self.data.qvel[6:].astype(numpy.double)

            tau = (self.target_q - q_dof) * cfg.robot.kps \
                + (0 - dq_dof) * cfg.robot.kds
            tau = numpy.clip(tau,
                             -cfg.robot.tau_limit,
                             +cfg.robot.tau_limit)

            self.data.ctrl = tau
            mujoco.mj_step(self.model, self.data)
            substep_tau[substep] = self.data.actuator_force

            if self._push_substeps_left > 0:
                self._push_substeps_left -= 1
                if self._push_substeps_left == 0:
                    self.clear_push()

        self.tau[:] = substep_tau.mean(axis=0)
        self.quat[:] = self.data.sensor("orientation").data
        self._step_count += 1

        return StepSample(
            k=self._step_count - 1,
            t=float(self.data.time),
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            ctrl=self.data.ctrl.copy(),
            tau=self.tau.copy(),
            action=self.raw_action.copy(),
            cmd=numpy.asarray(self._cmd, dtype=numpy.double),
            quat_wxyz=self.quat.copy(),
            foot_force=self.foot_force(),
            foot_contact=self.foot_contact(threshold_n=5.0),
            floor_nonfoot_contact=self.floor_nonfoot_contact(),
        )
