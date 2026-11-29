"""一次试验的只读时序，以及窗口/标记的整数步表示。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = (
    "k", "t", "qpos", "qvel", "ctrl", "tau", "action", "cmd", "quat",
    "foot_force", "foot_contact", "floor_nonfoot_contact",
)


@dataclass(frozen=True)
class Window:
    """半开区间 [start, end)，单位是控制步。"""

    start: int
    end: int

    def __post_init__(self):
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid window [{self.start}, {self.end})")

    def __len__(self) -> int:
        return self.end - self.start

    def slice(self) -> slice:
        return slice(self.start, self.end)


class Recording:
    """不可变的逐控制步记录；`rec[name]` 返回只读数组。"""

    def __init__(self, columns, markers=(), actuated_idx=()):
        missing = set(FIELDS) - set(columns)
        if missing:
            raise ValueError(f"recording missing fields: {sorted(missing)}")
        lengths = {len(np.asarray(columns[name])) for name in FIELDS}
        if len(lengths) != 1:
            raise ValueError(f"field lengths disagree: {sorted(lengths)}")
        (n,) = lengths
        self._columns = {}
        for name in FIELDS:
            array = np.array(columns[name], copy=True)
            array.setflags(write=False)
            self._columns[name] = array
        self._n = n
        self.markers = tuple(dict(marker) for marker in markers)
        self.actuated_idx = np.asarray(actuated_idx, dtype=int)
        for marker in self.markers:
            step = int(marker["step"])
            if not 0 <= step <= n:
                raise ValueError(
                    f"marker {marker['name']} step {step} outside [0, {n}]")

    def __getitem__(self, name):
        return self._columns[name]

    def __getattr__(self, name):
        """`rec.quat` 等价于 `rec["quat"]`；未知名字照常抛 AttributeError。"""
        try:
            return self._columns[name]
        except KeyError:
            raise AttributeError(name) from None

    def marker(self, name: str) -> dict:
        """按名字取标记；不存在抛 KeyError。"""
        for marker in self.markers:
            if marker["name"] == name:
                return marker
        raise KeyError(f"没有名为 {name!r} 的标记")

    def __len__(self) -> int:
        return self._n

    @property
    def k(self):
        return self._columns["k"]

    @property
    def t(self):
        return self._columns["t"]

    def save_npz(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: self._columns[name] for name in FIELDS}
        arrays["actuated_idx"] = self.actuated_idx
        arrays["markers"] = np.asarray(json.dumps(list(self.markers)))
        np.savez(path, **arrays)


def columns_from_samples(samples):
    """把 StepSample 序列转成 Recording 的列字典。"""
    return {
        "k": np.asarray([s.k for s in samples], dtype=np.int64),
        "t": np.asarray([s.t for s in samples], dtype=np.float64),
        "qpos": np.asarray([s.qpos for s in samples], dtype=np.float64),
        "qvel": np.asarray([s.qvel for s in samples], dtype=np.float64),
        "ctrl": np.asarray([s.ctrl for s in samples], dtype=np.float64),
        "tau": np.asarray([s.tau for s in samples], dtype=np.float64),
        "action": np.asarray([s.action for s in samples], dtype=np.float64),
        "cmd": np.asarray([s.cmd for s in samples], dtype=np.float64),
        "quat": np.asarray([s.quat_wxyz for s in samples], dtype=np.float64),
        "foot_force": np.asarray([s.foot_force for s in samples], dtype=np.float64),
        "foot_contact": np.asarray([s.foot_contact for s in samples], dtype=bool),
        "floor_nonfoot_contact": np.asarray(
            [s.floor_nonfoot_contact for s in samples], dtype=bool),
    }


def empty_columns(template):
    """用一帧模板生成 0 行记录（热身即摔时仍要给出结构完整的 Recording）。"""
    return {name: np.zeros((0,) + np.shape(template[name])) for name in FIELDS}