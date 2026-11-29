import os
import unittest
from pathlib import Path

import wiki_grx_mujoco
from wiki_grx_mujoco.paths import (
    ENV_ROOT_VAR,
    AnchorError,
    assert_local_package,
    repo_root,
    resolve,
)

REPO = Path(__file__).resolve().parents[1]


class TestRepoRoot(unittest.TestCase):
    def test_explicit_root_wins(self):
        self.assertEqual(repo_root(REPO), REPO.resolve())

    def test_env_var_is_used(self):
        old = os.environ.get(ENV_ROOT_VAR)
        os.environ[ENV_ROOT_VAR] = str(REPO)
        try:
            self.assertEqual(repo_root(), REPO.resolve())
        finally:
            if old is None:
                del os.environ[ENV_ROOT_VAR]
            else:
                os.environ[ENV_ROOT_VAR] = old

    def test_resolve_joins_relative_paths(self):
        self.assertEqual(resolve("robots/N1", REPO), REPO.resolve() / "robots" / "N1")


class TestLocalPackage(unittest.TestCase):
    def test_passes_for_this_checkout(self):
        self.assertEqual(assert_local_package(REPO), Path(wiki_grx_mujoco.__file__).resolve().parent)

    def test_rejects_foreign_checkout(self):
        with self.assertRaises(AnchorError):
            assert_local_package(REPO / "docs")