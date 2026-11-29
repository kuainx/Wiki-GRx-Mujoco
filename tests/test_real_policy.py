"""真实 TorchScript 策略的端到端检查（无 torch 时跳过）。"""

import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - 取决于环境
    torch = None

from wiki_grx_mujoco.config.n1_config_walk_refine import N1Config
from wiki_grx_mujoco.evaluation.runner import evaluate

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY = REPO_ROOT / "robots" / "N1" / "policy" / "policy_jit_walk_refine.pt"


def _policy_fn():
    module = torch.jit.load(str(POLICY), map_location="cpu")
    module.eval()

    def forward(obs):
        with torch.no_grad():
            out = module(torch.from_numpy(np.asarray(obs, dtype=np.float32)))
        return out[0].numpy()

    return forward


@unittest.skipUnless(torch is not None and POLICY.exists(),
                     "需要 torch 与 robots/N1/policy/policy_jit_walk_refine.pt")
class TestRealPolicy(unittest.TestCase):
    def test_walk_tracks_command_and_does_not_fall(self):
        # shortcut: 沙箱下 TemporaryDirectory 的 0700 目录不可读，用默认权限目录。
        out = Path(tempfile.gettempdir()) / f"real-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        out.mkdir()
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)

        doc = evaluate(N1Config, _policy_fn(), out, suite=["walk"], trials=1)
        walk = doc["metrics"]["walk"]
        self.assertIsNone(walk["fall_time"], "真策略在 walk 场景不应跌倒")
        self.assertGreater(
            walk["tracking"]["response_delta_vx"]["mean"], 0.5)
        period = walk["gait"]["period_s"]["mean"]
        self.assertIsNotNone(period)
        self.assertGreater(period, 0.2)
        self.assertLess(period, 1.2)


if __name__ == "__main__":
    unittest.main()