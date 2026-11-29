"""命令行入口：python -m wiki_grx_mujoco.evaluation。"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import wiki_grx_mujoco
from wiki_grx_mujoco.evaluation import assert_local_package
from wiki_grx_mujoco.evaluation.report import build_document, write_outputs
from wiki_grx_mujoco.evaluation.runner import evaluate

_REPO_ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = ("walk", "push", "payload", "latency")
_ROBOT_CONFIGS = {"N1": "wiki_grx_mujoco.config.n1_config_walk_refine"}
_DEFAULT_OUT_ROOT = _REPO_ROOT / "eval_results"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m wiki_grx_mujoco.evaluation",
        description="N1 人形机器人 MuJoCo 策略评估",
    )
    parser.add_argument("--robot", default="N1", help="机器人型号（当前支持 N1）")
    parser.add_argument("--policy", default=None, help="TorchScript 策略文件路径")
    parser.add_argument("--out", default=None, help="输出目录（默认 eval_results/<UTC 时间戳>）")
    parser.add_argument("--suite", default="all", help="场景列表，逗号分隔；all 表示四场景全跑")
    parser.add_argument("--trials", type=int, default=1, help="每个场景的试验次数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--target-gait-period", type=float, default=0.9, help="步态周期目标 (s)"
    )
    return parser


def _fail(message: str) -> int:
    print(f"错误：{message}", file=sys.stderr)
    return 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default_out_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return _DEFAULT_OUT_ROOT / stamp


def _parse_suite(text: str) -> tuple[str, ...]:
    if text.strip().lower() == "all":
        return SCENARIOS
    names = tuple(name.strip() for name in text.split(",") if name.strip())
    if not names:
        raise ValueError("--suite 不能为空")
    unknown = [name for name in names if name not in SCENARIOS]
    if unknown:
        raise ValueError(
            f"未知场景：{', '.join(unknown)}（可选：{', '.join(SCENARIOS)} 或 all）"
        )
    return names


def _load_robot_config(robot: str):
    module_path = _ROBOT_CONFIGS.get(robot)
    if module_path is None:
        raise ValueError(
            f"未知机器人：{robot}（当前支持：{', '.join(_ROBOT_CONFIGS)}）"
        )
    return importlib.import_module(module_path).N1Config


def _is_writable_dir(target: Path) -> bool:
    """不创建目录，只判断目标或最近的既有父目录是否可写。"""
    if target.exists():
        return target.is_dir() and os.access(target, os.W_OK)
    parent = target.parent
    while not parent.exists():
        parent = parent.parent
    return parent.is_dir() and os.access(parent, os.W_OK)


def _load_torchscript(path: Path):
    try:
        import torch
    except ImportError:
        return None
    try:
        module = torch.jit.load(str(path), map_location="cpu")
    except Exception:
        return None
    module.eval()
    return module


def _policy_callable(module):
    import numpy as np
    import torch

    def policy_fn(obs):
        with torch.no_grad():
            output = module(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
        return output[0].detach().cpu().numpy()

    return policy_fn


def _preflight_policy(module, robot_cfg) -> str | None:
    """用零观测探一次，确认策略与本配置的观测/动作维度匹配。

    维度不符的模型（例如按 5 帧堆叠训练的旧策略）否则会在第一次推理时
    抛出 torch 的内部 traceback，并留下一个空输出目录。
    """
    import numpy as np
    import torch

    expected = robot_cfg.env.num_stack_obs
    try:
        with torch.no_grad():
            output = module(torch.zeros(1, expected))
    except RuntimeError as exc:
        first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return (
            f"策略输入维度与评估器不符：模型不接受 {expected} 维观测"
            f"（num_obs={robot_cfg.env.num_obs} × num_stack={robot_cfg.env.num_stack}）。"
            f"请确认该策略与该机器人配置的观测拼接方式一致。"
            f"原始错误：{first_line}"
        )
    width = int(np.asarray(output.detach().cpu()).reshape(1, -1).shape[-1])
    expected_actions = robot_cfg.env.num_actions
    if width != expected_actions:
        return f"策略输出维度不符：期望 {expected_actions} 维动作，实际 {width} 维"
    return None


def _versions() -> dict[str, str]:
    import mujoco
    import numpy as np

    return {
        "python": sys.version.split()[0],
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=_REPO_ROOT,
            check=False,
        )
    except OSError:
        return None
    commit = result.stdout.strip()
    return commit or None


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        assert_local_package()
    except RuntimeError as exc:
        return _fail(str(exc))

    try:
        suite = _parse_suite(args.suite)
        robot_cfg = _load_robot_config(args.robot)
    except ValueError as exc:
        return _fail(str(exc))

    if not args.policy:
        return _fail("缺少 --policy：请提供 TorchScript 策略文件路径")
    policy_path = Path(args.policy)
    if not policy_path.is_file():
        return _fail(f"策略文件不存在：{policy_path}")

    out_dir = Path(args.out) if args.out else _default_out_dir()
    if not _is_writable_dir(out_dir):
        return _fail(f"输出目录不可写：{out_dir}")

    module = _load_torchscript(policy_path)
    if module is None:
        return _fail(f"策略不是可加载的 TorchScript：{policy_path}")

    problem = _preflight_policy(module, robot_cfg)
    if problem:
        return _fail(problem)

    started_at = _utc_now()
    t0 = time.perf_counter()
    try:
        evaluation = evaluate(
            robot_cfg,
            _policy_callable(module),
            out_dir,
            suite=suite,
            trials=args.trials,
            seed=args.seed,
            target_gait_period_s=args.target_gait_period,
            robot=args.robot,
        )
    except ValueError as exc:  # 已知的输入/策略问题：给结论，不打 traceback
        return _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI 边界，任何运行时异常都要转成退出码
        print(f"错误：评估执行失败：{exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    document = build_document(
        evaluation,
        policy_path=str(policy_path),
        package_path=wiki_grx_mujoco.__file__,
        versions=_versions(),
        git_commit=_git_commit(),
        started_at=started_at,
        duration_s=time.perf_counter() - t0,
    )
    try:
        write_outputs(document, out_dir)
    except OSError as exc:
        print(f"错误：写入输出失败：{exc}", file=sys.stderr)
        return 1

    print(f"评估完成：{out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())