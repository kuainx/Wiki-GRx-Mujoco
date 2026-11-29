"""每控制步采样一次，聚合成纯 numpy 的 Record 并落盘 npz。"""

import json
from dataclasses import dataclass, field

import numpy as np

from .constants import FOOT_CONTACT_N


@dataclass
class Record:
    """一次试验的逐控制步时序；数组第一维为控制步。"""

    t: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    tau: np.ndarray
    action: np.ndarray
    cmd: np.ndarray
    quat: np.ndarray
    foot_force: np.ndarray
    foot_contact: np.ndarray
    floor_nonfoot_contact: np.ndarray
    actuated_idx: np.ndarray
    events: dict = field(default_factory=dict)


class Recorder:
    """在每次 env.step() 之后调用 capture(action, cmd)。"""

    def __init__(self, env):
        self.env = env
        self.actuated_idx = np.asarray(
            env.cfg.observation.index_dofs, dtype=int)
        self.events = {}
        self._rows = []

    def capture(self, action, cmd):
        env = self.env
        self._rows.append((
            float(env.data.time),
            env.data.qpos.copy(),
            env.data.qvel.copy(),
            env.data.ctrl.copy(),
            env.tau.copy(),
            np.asarray(action, dtype=float).reshape(-1).copy(),
            np.asarray(cmd, dtype=float).reshape(3).copy(),
            env.quat.copy(),
            env.foot_force().copy(),
            env.foot_contact(threshold_n=FOOT_CONTACT_N).copy(),
            bool(env.floor_nonfoot_contact()),
        ))

    def finish(self) -> Record:
        if not self._rows:
            empty = np.zeros((0,))
            return Record(
                t=empty, qpos=np.zeros((0, 30)), qvel=np.zeros((0, 29)),
                ctrl=np.zeros((0, 23)), tau=np.zeros((0, 23)),
                action=np.zeros((0, 13)), cmd=np.zeros((0, 3)),
                quat=np.zeros((0, 4)), foot_force=np.zeros((0, 2)),
                foot_contact=np.zeros((0, 2), dtype=bool),
                floor_nonfoot_contact=np.zeros(0, dtype=bool),
                actuated_idx=self.actuated_idx.copy(),
                events=dict(self.events),
            )

        columns = list(zip(*self._rows))
        t, qpos, qvel, ctrl, tau, action, cmd, quat, foot_force = \
            (np.asarray(column) for column in columns[:9])
        return Record(
            t=t,
            qpos=qpos,
            qvel=qvel,
            ctrl=ctrl,
            tau=tau,
            action=action,
            cmd=cmd,
            quat=quat,
            foot_force=foot_force,
            foot_contact=np.asarray(columns[9], dtype=bool),
            floor_nonfoot_contact=np.asarray(columns[10], dtype=bool),
            actuated_idx=self.actuated_idx.copy(),
            events=dict(self.events),
        )


def save_npz(record: Record, path: str) -> None:
    """按键名=字段名落盘；events 存为 JSON 字符串（避免 allow_pickle）。"""
    arrays = {
        name: getattr(record, name)
        for name in (
            "t", "qpos", "qvel", "ctrl", "tau", "action", "cmd", "quat",
            "foot_force", "foot_contact", "floor_nonfoot_contact",
            "actuated_idx",
        )
    }
    arrays["events"] = np.asarray(json.dumps(record.events))
    np.savez(path, **arrays)
