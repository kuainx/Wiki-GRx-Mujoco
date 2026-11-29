"""可信仓库锚点与路径解析。

评估器必须能证明“导入的包来自用户声明的那份 checkout”，否则会静默拿另一份
代码/策略跑分。锚点来自外部（CLI 参数或环境变量），不再从 __file__ 反推。
"""

import os
from pathlib import Path

ENV_ROOT_VAR = "WIKI_GRX_MUJOCO_ROOT"


class AnchorError(RuntimeError):
    """包位置与声明锚点不一致，或锚点本身不可用。"""


def repo_root(explicit: str | os.PathLike | None = None) -> Path:
    """优先级：显式参数 > WIKI_GRX_MUJOCO_ROOT > 当前工作目录。"""
    if explicit is not None:
        candidate = Path(explicit)
    elif os.environ.get(ENV_ROOT_VAR):
        candidate = Path(os.environ[ENV_ROOT_VAR])
    else:
        candidate = Path.cwd()

    root = candidate.expanduser().resolve()
    if not root.is_dir():
        raise AnchorError(f"仓库锚点不是目录：{root}")
    return root


def assert_local_package(root: Path) -> Path:
    """确认实际导入的 wiki_grx_mujoco 就在 root/src 下；返回包目录。"""
    import wiki_grx_mujoco

    expected = (root / "src" / "wiki_grx_mujoco").resolve()
    actual = Path(wiki_grx_mujoco.__file__).resolve().parent
    if actual != expected:
        raise AnchorError(
            f"导入的包在 {actual}，与声明的仓库 {expected} 不一致；"
            f"请从仓库根运行，或用 --repo-root / {ENV_ROOT_VAR} 指定"
        )
    return actual


def resolve(path_like: str | os.PathLike, root: Path) -> Path:
    """相对路径按锚点解析为绝对路径。"""
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()