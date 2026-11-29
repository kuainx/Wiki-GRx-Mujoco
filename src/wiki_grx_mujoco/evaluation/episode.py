"""一次试验的驱动：唯一调用 env.step 的地方，采样与标记都按整数控制步。"""

from .recording import Recording, Window, columns_from_samples, empty_columns


class Episode:
    def __init__(self, env, adapter):
        self.env = env
        self.adapter = adapter
        self._samples = []
        self._markers = []
        self._cmd = (0.0, 0.0, 0.0)

    @property
    def steps(self) -> int:
        return len(self._samples)

    def set_command(self, vx, vy, wz):
        self._cmd = (float(vx), float(vy), float(wz))
        self.env.set_command(*self._cmd)

    def run_steps(self, n: int) -> Window:
        if n < 0:
            raise ValueError("n must be non-negative")
        start = self.steps
        for _ in range(int(n)):
            action = self.adapter.act(self.env.observe())
            self._samples.append(self.env.step(action))
        return Window(start, self.steps)

    def mark(self, name: str, meta=None) -> None:
        step = self.steps
        markers = [m for m in self._markers if m["name"] == name]
        if markers:
            raise ValueError(f"marker {name} already set at step {markers[0]['step']}")
        self._markers.append({
            "name": name,
            "step": step,
            "t": float(self.env.data.time),
            "meta": dict(meta or {}),
        })

    def finish(self) -> Recording:
        actuated = self.env.cfg.observation.index_dofs
        if self._samples:
            columns = columns_from_samples(self._samples)
        else:
            columns = empty_columns(_template(self.env))
        return Recording(columns, markers=self._markers, actuated_idx=actuated)


def _template(env):
    """0 步场景的字段形状：直接问 env 的维度，不写死 N1 常量。"""
    return {
        "k": 0, "t": 0.0, "qpos": env.data.qpos, "qvel": env.data.qvel,
        "ctrl": env.data.ctrl, "tau": env.tau, "action": env.raw_action,
        "cmd": (0.0, 0.0, 0.0), "quat": env.quat,
        "foot_force": [0.0, 0.0], "foot_contact": [False, False],
        "floor_nonfoot_contact": False,
    }