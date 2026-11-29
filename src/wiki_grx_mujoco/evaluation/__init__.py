"""评估包入口：确认指标库与本仓库源码配对，避免误跑别的安装副本。"""

from pathlib import Path

import wiki_grx_mujoco

# __file__ = <repo>/src/wiki_grx_mujoco/evaluation/__init__.py
_SRC_ROOT = Path(__file__).resolve().parents[2]


def assert_local_package(path: str | None = None) -> None:
    """确认 wiki_grx_mujoco 取自本仓库 src/，否则抛 RuntimeError。

    path 为 None 时解析当前导入的包路径；报告里记录实际解析结果。
    """
    target = Path(wiki_grx_mujoco.__file__ if path is None else path).resolve()
    if not target.is_relative_to(_SRC_ROOT):
        raise RuntimeError(
            f"wiki_grx_mujoco resolves to {target}, not under this repo's "
            f"{_SRC_ROOT}; reinstall the local package (pip install -e .)"
        )
