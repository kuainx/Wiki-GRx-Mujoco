import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from wiki_grx_mujoco.evaluation import __main__ as cli
from wiki_grx_mujoco.evaluation import assert_local_package
from wiki_grx_mujoco.evaluation.report import (
    build_document,
    render_markdown,
    write_outputs,
)


def _aggregate(mean, std=0.0, n=1):
    return {
        "mean": mean,
        "std": std,
        "min": mean - std,
        "max": mean + std,
        "n": n,
        "trials": [mean] * n,
    }


def _walk_metrics(fall_time=None):
    return {
        "tracking": {
            "status": "ok",
            "vx": {
                "mae": _aggregate(0.123, 0.010, 2),
                "mean": _aggregate(0.010),
                "rmse": _aggregate(0.150),
            },
            "vy": {
                "mae": _aggregate(0.020),
                "mean": _aggregate(0.0),
                "rmse": _aggregate(0.030),
            },
            "direction": {
                "mae_deg": _aggregate(1.500),
                "peak_deg": _aggregate(2.500),
            },
            "response_delta_vx": _aggregate(0.900),
        },
        "stability": {
            "status": "ok",
            "roll_deg": {"mean": _aggregate(0.200), "std": _aggregate(0.050)},
            "pitch_deg": {"mean": _aggregate(-0.100), "std": _aggregate(0.040)},
            "joint_vibration_rad_s2": _aggregate(1.200),
        },
        "gait": {
            "status": "ok",
            "period_s": _aggregate(0.910),
            "period_error_s": _aggregate(0.010),
            "target_period_s": _aggregate(0.900),
            "n_cycles": _aggregate(30.0),
        },
        "economy": {
            "status": "ok",
            "power_mean_w": _aggregate(120.0),
            "energy_j": _aggregate(3600.0),
            "tau_mean_nm": _aggregate(12.0),
            "tau_rms_nm": _aggregate(15.0),
        },
        "fall": None if fall_time is None else {
            "t": fall_time, "step": 0, "reason": "attitude"},
        "valid": fall_time is None,
        "n": 1,
    }


def _evaluation(metrics=None):
    return {
        "schema_version": "1.0",
        "metadata": {
            "model_path": "robots/N1/mjcf/scene.xml",
            "robot": "N1",
            "suite": ["walk"],
            "trials": 1,
            "seed": 0,
            "control_dt": 0.02,
            "target_gait_period_s": 0.9,
        },
        "scenarios": {"walk": {}},
        "metrics": {"walk": _walk_metrics()} if metrics is None else metrics,
    }


class _TempMixin:
    def _tmp_dir(self) -> Path:
        # shortcut: not tempfile.TemporaryDirectory - its 0o700 mkdtemp dirs are
        # unreadable under Windows sandboxes that police directory ACLs.
        path = Path(tempfile.gettempdir()) / f"report-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        path.mkdir()
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return path


class TestReport(_TempMixin, unittest.TestCase):
    def _document(self, policy: Path, metrics=None):
        return build_document(
            _evaluation(metrics),
            policy_path=str(policy),
            package_path=str(Path("src") / "wiki_grx_mujoco" / "__init__.py"),
            versions={"python": "3.11.14", "mujoco": "3.3.7", "numpy": "2.4.4"},
            git_commit="abc1234",
            started_at="2026-11-29T12:00:00+00:00",
            duration_s=12.5,
        )

    def test_schema_and_metadata(self):
        tmp = self._tmp_dir()
        policy = tmp / "policy.pt"
        policy.write_bytes(b"fake policy bytes")

        doc = self._document(policy)

        self.assertEqual(doc["schema_version"], "1.0")
        meta = doc["metadata"]
        self.assertEqual(
            meta["policy_sha256"], hashlib.sha256(b"fake policy bytes").hexdigest())
        self.assertEqual(meta["policy_path"], str(policy.resolve()))
        self.assertEqual(meta["versions"]["mujoco"], "3.3.7")
        self.assertEqual(meta["git_commit"], "abc1234")
        self.assertEqual(meta["started_at"], "2026-11-29T12:00:00+00:00")
        self.assertEqual(meta["duration_s"], 12.5)
        # runner 的既有元数据必须保留。
        self.assertEqual(meta["robot"], "N1")
        self.assertEqual(meta["trials"], 1)
        self.assertIn("walk", doc["scenarios"])

    def test_not_collected_in_both_locations(self):
        tmp = self._tmp_dir()
        doc = self._document(tmp / "policy.pt")

        for key in ("sim_to_real", "tuning_efficiency"):
            self.assertEqual(doc[key]["status"], "not_collected")
            self.assertEqual(doc["metrics"][key]["status"], "not_collected")
            self.assertTrue(doc[key]["reason"])
            self.assertTrue(doc["metrics"][key]["reason"])

    def test_markdown_contains_values_and_chinese_headers(self):
        tmp = self._tmp_dir()
        md = render_markdown(self._document(tmp / "policy.pt"))

        for token in ("# 模型评估报告", "指令追踪", "未采集", "均值 ± 标准差",
                      "0.123", "1.500", "0.910", "120.000"):
            self.assertIn(token, md)

    def test_markdown_renders_capped_ladders(self):
        tmp = self._tmp_dir()
        metrics = {
            "push": {
                "directions": [
                    {
                        "direction": "+x",
                        "max_pass_n": _aggregate(200.0),
                        "worst_pass_n": 180.0,
                        "capped": True,
                        "levels": [],
                    }
                ],
                "n": 1,
                "trials": [],
            },
            "payload": {
                "max_pass_kg": _aggregate(10.0),
                "worst_pass_kg": 10.0,
                "capped": True,
                "n": 1,
                "trials": [],
                "stability_at_max": {
                    "kg": _aggregate(10.0),
                    "roll_deg": {"mean": _aggregate(0.2), "std": _aggregate(0.05)},
                    "pitch_deg": {"mean": _aggregate(0.1), "std": _aggregate(0.02)},
                },
                "levels": [],
                "n_levels": 10,
            },
            "latency": {
                "max_pass_steps": _aggregate(10.0),
                "max_pass_ms": _aggregate(200.0),
                "worst_pass_steps": 10.0,
                "capped": True,
                "n": 1,
                "trials": [],
                "levels": [],
                "n_levels": 8,
            },
        }
        md = render_markdown(self._document(tmp / "policy.pt", metrics))

        for token in ("≥ 200 N", "≥ 10 kg", "≥ 10 steps(200 ms)", "抗干扰",
                      "负载适应", "推理实时性"):
            self.assertIn(token, md)

    def test_markdown_handles_double_aggregated_stats(self):
        # 真实 runner 里逐 trial 已是聚合值的指标会再聚合一层：
        # 例如 stability.joint_vibration_rad_s2.mean 本身是 {mean,std,...}。
        tmp = self._tmp_dir()
        metrics = {
            "walk": {
                "stability": {
                    "joint_vibration_rad_s2": {
                        "mean": _aggregate(32.898),
                        "std": _aggregate(7.559),
                        "n": 1,
                    },
                },
                "fall_time": None,
            }
        }
        md = render_markdown(self._document(tmp / "policy.pt", metrics))
        self.assertIn("32.898", md)
        self.assertIn("7.559", md)

    def test_markdown_lists_walk_fall(self):
        tmp = self._tmp_dir()
        md = render_markdown(self._document(tmp / "policy.pt"))
        self.assertIn("未检测到跌倒", md)

    def test_write_outputs_writes_both_files(self):
        tmp = self._tmp_dir()
        doc = self._document(tmp / "policy.pt")
        (tmp / "raw").mkdir()
        sentinel = tmp / "raw" / "walk__t0.npz"
        sentinel.write_bytes(b"raw")

        write_outputs(doc, str(tmp))

        metrics_path = tmp / "metrics.json"
        report_path = tmp / "report.md"
        self.assertTrue(metrics_path.is_file())
        self.assertTrue(report_path.is_file())
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], "1.0")
        self.assertEqual(data["sim_to_real"]["status"], "not_collected")
        self.assertTrue(report_path.read_text(encoding="utf-8").startswith("# "))
        # raw/ 由 runner 写出，报告阶段不得重写或新增。
        self.assertEqual([path.name for path in (tmp / "raw").iterdir()],
                         [sentinel.name])
        self.assertEqual(sentinel.read_bytes(), b"raw")

    def test_write_to_unwritable_dir_raises(self):
        tmp = self._tmp_dir()
        os.makedirs(tmp / "metrics.json")  # 同名目录占位 → 必然 OSError
        with self.assertRaises(OSError):
            write_outputs({"schema_version": "1.0", "metrics": {}}, str(tmp))


class TestCli(_TempMixin, unittest.TestCase):
    def _run(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_unknown_robot_exits_2_without_out(self):
        tmp = self._tmp_dir()
        out = tmp / "out"
        code, _, err = self._run(["--robot", "B1", "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertIn("N1", err)
        self.assertFalse(out.exists())

    def test_missing_policy_exits_2_without_out(self):
        tmp = self._tmp_dir()
        out = tmp / "out"
        code, _, err = self._run([
            "--robot", "N1", "--policy", str(tmp / "nope.pt"), "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertIn("不存在", err)
        self.assertFalse(out.exists())

    def test_unwritable_out_exits_2(self):
        tmp = self._tmp_dir()
        blocker = tmp / "out"
        blocker.write_text("occupied by a file", encoding="utf-8")
        policy = tmp / "policy.pt"
        policy.write_bytes(b"x")

        code, _, err = self._run([
            "--robot", "N1", "--policy", str(policy), "--out", str(blocker)])

        self.assertEqual(code, 2)
        self.assertIn("不可写", err)
        self.assertEqual(blocker.read_text(encoding="utf-8"), "occupied by a file")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_non_torchscript_policy_exits_2_without_out(self):
        tmp = self._tmp_dir()
        bad = tmp / "bad.pt"
        bad.write_bytes(b"this is not a torchscript archive")
        out = tmp / "out"

        code, _, err = self._run([
            "--robot", "N1", "--policy", str(bad), "--out", str(out)])

        self.assertEqual(code, 2)
        self.assertIn("TorchScript", err)
        self.assertFalse(out.exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_policy_input_dim_mismatch_exits_2_without_out(self):
        import torch

        tmp = self._tmp_dir()
        policy = tmp / "wrong-input.pt"
        torch.jit.script(torch.nn.Linear(240, 13)).save(str(policy))
        out = tmp / "out"

        code, _, err = self._run([
            "--robot", "N1", "--policy", str(policy), "--out", str(out)])

        self.assertEqual(code, 2)
        self.assertIn("960", err)
        self.assertIn("观测", err)
        self.assertFalse(out.exists())

    def test_package_self_check_failure_exits_2(self):
        tmp = self._tmp_dir()
        policy = tmp / "policy.pt"
        policy.write_bytes(b"x")
        out = tmp / "out"

        with mock.patch.object(cli, "assert_local_package",
                               side_effect=RuntimeError("resolves elsewhere")):
            code, _, err = self._run([
                "--robot", "N1", "--policy", str(policy), "--out", str(out)])

        self.assertEqual(code, 2)
        self.assertIn("resolves elsewhere", err)
        self.assertFalse(out.exists())

    def test_local_package_check_passes(self):
        assert_local_package()

    def test_suite_all_expands_to_four_scenarios(self):
        self.assertEqual(cli._parse_suite("all"),
                         ("walk", "push", "payload", "latency"))
        self.assertEqual(cli._parse_suite("walk, push"), ("walk", "push"))


if __name__ == "__main__":
    unittest.main()