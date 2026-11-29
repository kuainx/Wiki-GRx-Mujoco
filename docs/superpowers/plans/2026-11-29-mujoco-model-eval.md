# 模型效果评估（MuJoCo）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 输入一个 TorchScript 策略，一条命令在 MuJoCo 中跑完 7 类评估场景，输出可复现的 `metrics.json`、`report.md` 与原始时序 `raw/*.npz`。

**Architecture:** 先从 `scripts/mjsim.py` 抽出 headless 的 `N1Env`（观测构造、PD、步进、推力/负载/延迟钩子），演示脚本改为复用它；再在 `evaluation/` 包内分层实现记录器、纯函数指标库、场景/阶梯 runner、报告与 CLI。指标全部离线从记录计算。

**Tech Stack:** Python 3.13、MuJoCo >= 3.2（MjSpec）、NumPy、torch（仅策略推理时导入）、标准库 `unittest`。

**Spec:** `docs/superpowers/specs/2026-11-29-mujoco-model-eval-design.md`

## Global Constraints

- 所有代码运行在 conda 环境 `wiki-grx-mujoco`（torch 2.9.0+cu130、mujoco 3.3.7、numpy 2.4.4）；测试只用标准库 `unittest`，**不引入 pytest**。
- 包必须从 `D:\Coding\Wiki-GRx-Mujoco\src` 加载；`evaluation/__main__.py` 启动时自检，否则 `SystemExit(2)`。
- 控制频率固定 50 Hz：`cfg.sim.dt=0.01`、`cfg.sim.decimation=2`；`N1Env` 必须显式 `model.opt.timestep = cfg.sim.dt`。
- 观测维度 960 = 48 × 20，动作维度 13；观测公式与 `mjsim.py` 的 `run_mujoco` 内观测构造段（约 169–228 行）逐项一致，不得重排、不得改缩放。
- 指标只从 `Record` 计算，不读现场状态；报告不排名、不跨模型比较。
- 跌倒阈值：`|roll|` 或 `|pitch| > 30°` 持续 0.2 s；基座 `z < 0.35 m` 持续 0.1 s；`floor` 与非足底 geom 接触持续 0.2 s。恢复：`|roll|,|pitch| ≤ 5°` 持续 0.5 s。稳态窗口起点 = 段起点 + 2.0 s。
- 默认单次试验 `--trials 1`；聚合 schema 始终按 n 次设计（n=1 时 `std=0`）。
- 不修改 `robots/` 下任何模型/策略文件；不联网；不改训练仓 `D:\Coding\FourierN1-gym`。

## Review Focus

1. **策略输出形状错误**（非 13 维、含 NaN/Inf）：必须报 `ValueError` 退出，不得把 NaN 写进报告。
2. **阶梯全部通过**（push 200 N、payload 10 kg、latency 10 步）：结果须标 `capped=True`，报告写 `≥ 上限`，不能当成精确最大值。
3. **输出目录不可写或已存在同名文件**：CLI 以退出码 2 结束并打印路径，不产生半套结果。
4. **步态窗口内无足底接触**：周期指标输出 `None` + `status="insufficient_data"`，不得记 0 或抛异常。
5. **策略文件缺失/非 TorchScript**：CLI 在开始仿真前报错退出，不创建输出目录。

---

### Task 1: 抽取 `N1Env` 并保持观测/步进逐位一致

**Files:**
- Create: `src/wiki_grx_mujoco/env.py`
- Modify: `src/wiki_grx_mujoco/scripts/mjsim.py`（`run_mujoco` 改为用 `N1Env`）
- Modify: `setup.py:21`（`"mujoco>=3.2,<4"`）
- Test: `tests/test_env.py`

**Interfaces:**
- Consumes: `N1Config`（`config/n1_config_walk_refine.py`）的属性：`sim.dt`、`sim.decimation`、`env.num_dofs`、`env.num_obs`、`env.num_stack`、`env.num_stack_obs`、`observation.index_dofs`、`observation.index_actions`、`observation.num_dofs`、`observation.num_actions`、`robot.kps`、`robot.kds`、`robot.tau_limit`、`normalization.obs_scales`、`normalization.clip_observations`、`normalization.clip_actions_min/max`、`init_state.default_joint_angles`、`control.action_names/action_scale`。
- Produces:
  - `class N1Env`：`__init__(cfg, model_path: str, payload_kg: float = 0.0)`、`reset()`、`set_command(vx, vy, wz)`、`observe() -> np.ndarray (1,960) float32`、`step(action: np.ndarray (13,), delay_steps: int = 0)`、`base_body_id() -> int`；属性 `model`、`data`、`tau (23,)`、`quat (4,) wxyz`、`raw_action (13,)`、`applied_action (13,)`、`q_obs_dof_default (13,)`。
  - 常量 `GRAVITY_VEC = (0,0,-1)`。

- [ ] **Step 1: 写失败测试**

`tests/test_env.py`：

```python
import copy
import os
import unittest

import mujoco
import numpy as np

from wiki_grx_mujoco.config.n1_config_walk_refine import N1Config
from wiki_grx_mujoco.env import N1Env

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(REPO, "robots", "N1", "mjcf", "scene.xml")


def reference_obs(cfg, q, dq, quat, omega, q_obs_default, last_action):
    """逐字复刻 mjsim.py 190–225 行。"""
    # 实现者按 mjsim.py 行号复制公式：quat wxyz→xyzw，torch 版 quat_rotate_inverse
    # 可用 numpy 等价式：v*(2w²-1) - 2w*(q×v) + 2q*(q·v)
    ...


class TestObsParity(unittest.TestCase):
    def test_observe_matches_reference_on_random_state(self):
        env = N1Env(N1Config, SCENE)
        env.set_command(0.6, -0.2, 0.3)
        rng = np.random.default_rng(0)
        for _ in range(5):
            env.data.qpos[:] = rng.normal(0, 0.1, env.model.nq) + env.model.qpos0
            env.data.qpos[3:7] = [1, 0, 0, 0]
            env.data.qvel[:] = rng.normal(0, 0.2, env.model.nv)
            mujoco.mj_forward(env.model, env.data)
            got = env.observe()
            expected = reference_obs(N1Config, env.data.qpos, env.data.qvel,
                                     env.quat, env.data.qvel[3:6], env.q_obs_dof_default, env.raw_action)
            np.testing.assert_array_equal(got, expected)


class TestStepParity(unittest.TestCase):
    def test_step_matches_reference_after_300_control_steps(self):
        env = N1Env(N1Config, SCENE)
        ref_model = mujoco.MjModel.from_xml_path(SCENE)
        ref_model.opt.timestep = N1Config.sim.dt
        ref_data = mujoco.MjData(ref_model)
        mujoco.mj_step(ref_model, ref_data)
        env.reset()
        rng = np.random.default_rng(1)
        for _ in range(300):
            action = np.clip(rng.normal(0, 0.3, 13), -1, 1)
            env.step(action)
            # 参照实现：clip→scale→expand→target_q→tau→ctrl→mj_step×2（mjsim 232–263 行）
            ...
        np.testing.assert_allclose(env.data.qpos, ref_data.qpos, atol=1e-9)
        np.testing.assert_allclose(env.data.qvel, ref_data.qvel, atol=1e-9)

    def test_reset_returns_to_initial_height(self):
        env = N1Env(N1Config, SCENE)
        env.step(np.zeros(13))
        env.reset()
        self.assertAlmostEqual(float(env.data.qpos[2]), 0.70, places=3)
```

参照实现细节写在测试里（复制 `mjsim.py` 的公式），不调用被测代码。

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m unittest tests.test_env -v`
Expected: `ModuleNotFoundError: No module named 'wiki_grx_mujoco.env'`

- [ ] **Step 3: 实现 `N1Env`**

`src/wiki_grx_mujoco/env.py`：`__init__` 加载 `mujoco.MjModel.from_xml_path(model_path)`，设 `model.opt.timestep = cfg.sim.dt`，建 `MjData`；按 `mjsim.py` 80–158 行的方式解析 `q_dof_names`，算 `q_dof_default`、`q_obs_dof_default`、`action_scales`、`index_dofs/index_actions`；`reset()` = `mj_resetData` + 一次 `mj_step` + 清空 960 维输入栈与动作历史；`observe()` 复刻 `mjsim.py` 190–225 行后返回整块栈；`step()` 做 clip→scale→expand→`target_q`→PD→clip tau、写 `data.ctrl`，循环 `cfg.sim.decimation` 次 `mj_step`。

`mjsim.py` 的 `run_mujoco` 改为：`env = N1Env(robot_cfg, robot_cfg.sim.model_path)`、每控制步 `env.set_command(...)`、`env.observe()`、`policy.forward(torch.tensor(obs))`、`env.step(action)`、`viewer.sync()`，删除重复的 obs/PD 代码。行为不变（打印保留或精简均可）。

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m unittest tests.test_env -v`
Expected: 3 tests PASS

- [ ] **Step 5: 确认演示脚本仍可运行**

Run: `python -c "from wiki_grx_mujoco.scripts.mjsim import run_mujoco; from wiki_grx_mujoco.env import N1Env; print('ok')"`
Expected: `ok`

- [ ] **Step 6: 提交**

```bash
git add src/wiki_grx_mujoco/env.py src/wiki_grx_mujoco/scripts/mjsim.py setup.py tests/test_env.py
git commit -m "refactor: extract headless N1Env shared with mjsim"
```

---

### Task 2: 环境钩子（足底接触、推力、负载、延迟）

**Files:**
- Modify: `src/wiki_grx_mujoco/env.py`
- Test: `tests/test_env.py`（追加）

**Interfaces:**
- Consumes: Task 1 的 `N1Env`。
- Produces:
  - `foot_force() -> np.ndarray (2,)`：`floor`–`l_foot_sole`/`r_foot_sole` 接触法向力之和（N）。
  - `foot_contact(threshold_n: float = 5.0) -> np.ndarray (2,) bool`。
  - `floor_nonfoot_contact() -> bool`：`floor` 与非足底 geom 有接触。
  - `apply_push(force_world: np.ndarray (3,))`：写 `data.xfrc_applied[base_body_id, 0:3]`；传 `zeros(3)` 清除。
  - `__init__(..., payload_kg)`：用 `mujoco.MjSpec.from_file(model_path)` 在 `torso_link` 下加焊接子 body（`mass=payload_kg`、`pos=torso.ipos`、无 geom/关节）后 `compile()`；`payload_kg==0` 时仍走 `MjModel.from_xml_path`。
  - `step(action, delay_steps)`：内部动作历史 `deque(maxlen=64)`，第 t 步下发第 `t-delay_steps` 步动作（历史不足时用最早一条）；`delay_steps` 越界抛 `ValueError`。

- [ ] **Step 1: 写失败测试**

```python
class TestHooks(unittest.TestCase):
    def test_foot_force_matches_manual_scan(self):
        env = N1Env(N1Config, SCENE)
        for _ in range(60):
            env.step(np.zeros(13))
        expected = np.zeros(2)
        for i in range(env.data.ncon):
            c = env.data.contact[i]
            names = {env.model.geom(c.geom1).name, env.model.geom(c.geom2).name}
            if "floor" not in names:
                continue
            for k, foot in enumerate(("l_foot_sole", "r_foot_sole")):
                if foot in names:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(env.model, env.data, i, force)
                    expected[k] += force[0]
        np.testing.assert_allclose(env.foot_force(), expected, atol=1e-9)

    def test_delay_applies_old_action(self):
        env = N1Env(N1Config, SCENE)
        for a in (0.0, 0.5, 0.0, 0.0, 0.0):
            env.step(np.full(13, a), delay_steps=2)
            applied = float(env.applied_action[0])
            if a == 0.5:
                self.assertEqual(applied, 0.0)  # 第 2 步下发第 0 步
            if a == 0.0 and env._step_count == 3:
                self.assertEqual(env.applied_action[0], 0.5)  # 第 3 步下发第 1 步
        with self.assertRaises(ValueError):
            env.step(np.zeros(13), delay_steps=-1)

    def test_payload_adds_exact_mass(self):
        base = N1Env(N1Config, SCENE)
        loaded = N1Env(N1Config, SCENE, payload_kg=5.0)
        self.assertAlmostEqual(loaded.model.body_subtreemass[loaded.base_body_id()]
                               - base.model.body_subtreemass[base.base_body_id()], 5.0, places=6)

    def test_push_sets_and_clears_base_force(self):
        env = N1Env(N1Config, SCENE)
        env.apply_push(np.array([60.0, 0.0, 0.0]))
        bid = env.base_body_id()
        self.assertEqual(float(env.data.xfrc_applied[bid, 0]), 60.0)
        env.apply_push(np.zeros(3))
        self.assertEqual(float(env.data.xfrc_applied[bid, 0]), 0.0)
```

`_step_count` 由 `step()` 自增。若 `env._step_count == 3` 分支写得别扭，可改为记录 `applied = []` 后一次性断言序列 `[0,0,0,0.5,0]`。

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m unittest tests.test_env -v`
Expected: FAIL（`AttributeError: 'N1Env' object has no attribute 'foot_force'`）

- [ ] **Step 3: 实现钩子**

在 `env.py` 增加上述方法；`apply_push` 只写 `xfrc_applied`，时序由调用方控制。负载子 body 用 `spec.body("torso_link").add_body()`，设 `mass`、`pos=body.ipos`；`Geometry` 为 None。

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m unittest tests.test_env -v`
Expected: 7 tests PASS

- [ ] **Step 5: 提交**

```bash
git add src/wiki_grx_mujoco/env.py tests/test_env.py
git commit -m "feat: env hooks for contact, push, payload and action delay"
```

---

### Task 3: 记录器、常量与核心指标

**Files:**
- Create: `src/wiki_grx_mujoco/evaluation/__init__.py`
- Create: `src/wiki_grx_mujoco/evaluation/constants.py`
- Create: `src/wiki_grx_mujoco/evaluation/recorder.py`
- Create: `src/wiki_grx_mujoco/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `N1Env`。
- Produces:
  - `evaluation/__init__.py`：`assert_local_package(path: str | None = None) -> None`，不在本仓库 `src/` 下抛 `RuntimeError`。
  - `constants.py`：`FALL_ROLL_PITCH_DEG = 30.0`、`FALL_Z_M = 0.35`、`FALL_PERSIST_S = 0.2`、`FALL_Z_PERSIST_S = 0.1`、`RECOVER_DEG = 5.0`、`RECOVER_PERSIST_S = 0.5`、`STEADY_SKIP_S = 2.0`、`FOOT_CONTACT_N = 5.0`、`TARGET_GAIT_PERIOD_S = 0.9`、`LATENCY_VX_MAE_MAX = 0.15`、`PUSH_FORCES_N = tuple(range(20, 201, 20))`、`PUSH_DIRECTIONS = ("+x", "-x", "+y")`、`PAYLOAD_KG = tuple(range(1, 11))`、`LATENCY_STEPS = (1, 2, 3, 4, 5, 6, 8, 10)`、`CONTROL_HZ = 50`。
  - `recorder.py`：`@dataclass Record`（`t`、`qpos`、`qvel`、`ctrl`、`tau`、`action`、`cmd`、`quat`、`foot_force`、`foot_contact`、`floor_nonfoot_contact`、`events: dict`）；`Recorder(env)`、`capture(action, cmd)`、`finish() -> Record`、`save_npz(record, path)`。
  - `metrics.py`：`attitude_deg(quat) -> (roll, pitch, yaw)`、`body_velocity(rec) -> (n,2)`、`detect_fall(rec) -> float | None`、`tracking(rec, windows) -> dict`、`stability(rec, windows) -> dict`、`gait(rec, target_period_s) -> dict`、`economy(rec, windows) -> dict`、`aggregate(values) -> dict`。

- [ ] **Step 1: 写失败测试**（`tests/test_metrics.py`）

构造合成的 `Record`（直接填 ndarray），断言：

```python
def make_rec(n=200, dt=0.02, vx=0.0, roll_deg=0.0, pitch_deg=0.0,
             tau=0.0, dq=0.0, contacts=None, cmd=(0.5, 0.0, 0.0)):
    # t = arange(n)*dt；qpos/qvel 只填需要的槽位；quat 由 euler(roll,pitch,yaw) 生成
    ...

class TestTracking(unittest.TestCase):
    def test_mae_is_constant_velocity_error(self):
        rec = make_rec(vx=0.6, cmd=(0.5, 0, 0))
        out = tracking(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["vx"]["mae"], 0.1, places=6)
        self.assertAlmostEqual(out["vx"]["mean"], 0.1, places=6)

    def test_steady_window_skips_first_two_seconds(self):
        rec = make_rec(vx=0.0, cmd=(0.5, 0, 0))
        rec.t[:] = np.arange(len(rec.t)) * 0.02
        rec.qvel[:, 0] = np.where(rec.t < 2.0, 1.5, 0.5)  # 前 2 s 偏快，不参与
        out = tracking(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["vx"]["mean"], 0.0, places=6)

class TestStability(unittest.TestCase):
    def test_constant_roll_mean_and_zero_std(self):
        rec = make_rec(roll_deg=3.0)
        out = stability(rec, [(0.0, 4.0)])
        self.assertAlmostEqual(out["roll_deg"]["mean"], 3.0, places=3)
        self.assertAlmostEqual(out["roll_deg"]["std"], 0.0, places=6)

class TestGait(unittest.TestCase):
    def test_period_error_from_known_onsets(self):
        # 左脚每 1.0 s 触地一次，目标 0.9 s → 误差 0.1 s
        rec = make_rec()
        rec.foot_contact[:] = False
        rec.foot_contact[0::50, 0] = True   # 50 Hz，每 1.0 s
        out = gait(rec, 0.9)
        self.assertAlmostEqual(out["period_s"], 1.0, places=6)
        self.assertAlmostEqual(out["period_error_s"], 0.1, places=6)

    def test_no_contact_is_insufficient_not_zero(self):
        rec = make_rec()
        rec.foot_contact[:] = False
        out = gait(rec, 0.9)
        self.assertIsNone(out["period_s"])
        self.assertEqual(out["status"], "insufficient_data")

class TestEconomy(unittest.TestCase):
    def test_constant_power_and_energy(self):
        rec = make_rec(n=100, tau=10.0, dq=2.0)  # 13 关节
        out = economy(rec, [(0.0, 2.0)])
        self.assertAlmostEqual(out["power_mean_w"], 13 * 20.0, places=3)
        self.assertAlmostEqual(out["energy_j"], 13 * 20.0 * 2.0, delta=1e-6)

class TestFall(unittest.TestCase):
    def test_fall_time_from_pitch(self):
        rec = make_rec(n=200)
        rec.quat[100:] = euler_quat(0.0, np.deg2rad(40.0), 0.0)
        self.assertAlmostEqual(detect_fall(rec), 100 * 0.02, delta=0.02)

class TestAggregate(unittest.TestCase):
    def test_single_trial_has_zero_std(self):
        out = aggregate([1.5])
        self.assertEqual(out["n"], 1)
        self.assertEqual(out["std"], 0.0)

class TestLocalPackage(unittest.TestCase):
    def test_repo_src_passes_and_other_path_raises(self):
        assert_local_package()  # 当前安装正确
        with self.assertRaises(RuntimeError):
            assert_local_package(r"C:\elsewhere\src\wiki_grx_mujoco\__init__.py")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m unittest tests.test_metrics -v`
Expected: `ModuleNotFoundError: No module named 'wiki_grx_mujoco.evaluation'`

- [ ] **Step 3: 实现常量、记录器、指标**

`tracking` 对每个窗口取记录，`vx,vy = body_velocity`（`qvel[0:2]` 按偏航逆旋转），误差对 `cmd`；`mean` 用有符号平均误差，`mae`、`rmse` 用绝对值/平方。`direction`：`yaw_cmd` 为 `cmd_wz` 从窗口起点积分，`wrap` 到 ±π，MAE 与 peak 转 deg。

`stability`：`attitude_deg` → 窗口内 roll/pitch 均值、std；关节震动取 13 个受控关节 `qvel[:, 6:19]` 二阶差分 ÷ `dt`，减去 0.1 s 移动平均后逐关节 RMS 再平均。

`gait`：`foot_contact[:, k]` 上升沿时刻，间隔中位数；接触总时长为 0 时返回 `None` + `insufficient_data`。

`economy`：`tau`、`dq` 只取 13 个驱动关节（`N1Env` 提供 `actuated_dof_vel()` 顺序，测试用 `qvel[:, 6:19]`）；`P=Σ|tau*dq|`；返回 `power_mean_w`、`energy_j`、`tau_mean_nm`、`tau_rms_nm`、`per_joint_mean_nm`（13 元素列表）。

`detect_fall`：连续满足任一条件达持续时长的首个时刻；`aggregate` 输出 `{"mean","std","min","max","n"}`（`std` 用 `np.std(ddof=0)`，n=1 → 0）。

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m unittest tests.test_metrics -v`
Expected: 全部 PASS

- [ ] **Step 5: 提交**

```bash
git add src/wiki_grx_mujoco/evaluation tests/test_metrics.py
git commit -m "feat: recorder and analytic metrics library"
```

---

### Task 4: 场景定义、阶梯指标与 walk 端到端

**Files:**
- Create: `src/wiki_grx_mujoco/evaluation/scenarios.py`
- Create: `src/wiki_grx_mujoco/evaluation/runner.py`
- Test: `tests/test_metrics.py`（追加阶梯用例，或新建 `tests/test_ladders.py`）

**Interfaces:**
- Consumes: `constants`、`Record`、`metrics`、`N1Env`。
- Produces:
  - `scenarios.py`：`WalkSpec(warmup_s=2.0, segments=((0.5,0,0,6.0),(1.0,0,0,6.0),(0.6,0,0,6.0),(0.6,0,0.4,6.0),(0.4,0.2,0,6.0)))`；`PushSpec(warmup_s=2.0, walk_s=5.0, pulse_s=0.2, horizon_s=12.0, forces=PUSH_FORCES_N, directions=PUSH_DIRECTIONS)`；`PayloadSpec(warmup_s=2.0, walk_s=10.0, masses=PAYLOAD_KG)`；`LatencySpec(walk_s=10.0, delays=LATENCY_STEPS, vx_mae_max=LATENCY_VX_MAE_MAX)`；`DEFAULT_SUITE = {"walk": WalkSpec(), "push": PushSpec(), "payload": PayloadSpec(), "latency": LatencySpec()}`。
  - `metrics.py` 追加：`robustness(rec, pulse_window, fall_time) -> dict`、`payload_result(levels) -> dict`、`latency_result(levels) -> dict`；`levels` 的元素：payload 为 `{"kg", "valid", "roll_deg": {"mean","std"}, "pitch_deg": {"mean","std"}}`，latency 为 `{"steps", "valid", "vx_mae"}`。`payload_result` 返回 `{"max_pass_kg","worst_pass_kg","capped","stability_at_max"}`（6.1 + 6.2）；`latency_result` 返回 `{"max_pass_steps","max_pass_ms","worst_pass_steps","capped"}`。
  - `runner.py`：`evaluate(cfg, policy_fn, out_dir, suite=("walk","push","payload","latency"), trials=1, seed=0, specs=DEFAULT_SUITE, target_gait_period_s=TARGET_GAIT_PERIOD_S) -> dict`（返回含 `schema_version`、`scenarios`、`metrics` 的完整树）；`run_walk(env, spec, policy_fn, trial, target_gait_period_s) -> Record`；`run_push(...)`、`run_payload(...)`、`run_latency(...)`；`perturb_initial_state(env, rng, push_jitter_s=0.1) -> None`；`aggregate_trials(trial_dicts) -> dict`。
  - `policy_fn`：`np.ndarray (1,960) float32 -> np.ndarray (13,)`；返回形状非 13 或含非有限值时 `evaluate` 抛 `ValueError`。

- [ ] **Step 1: 写失败测试**

```python
class TestLadders(unittest.TestCase):
    def test_payload_all_pass_marks_capped(self):
        levels = [{"kg": k, "valid": True} for k in range(1, 11)]
        out = payload_result(levels)
        self.assertEqual(out["max_pass_kg"], 10)
        self.assertTrue(out["capped"])

    def test_payload_first_fail_sets_worst(self):
        levels = [{"kg": k, "valid": k <= 6} for k in range(1, 11)]
        out = payload_result(levels)
        self.assertEqual(out["max_pass_kg"], 6)
        self.assertEqual(out["worst_pass_kg"], 6)

    def test_latency_all_pass_marks_capped(self):
        levels = [{"steps": s, "valid": True, "vx_mae": 0.05} for s in LATENCY_STEPS]
        self.assertTrue(latency_result(levels)["capped"])


class TestRunnerSmoke(unittest.TestCase):
    def test_walk_with_zero_policy_produces_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = evaluate(N1Config, lambda obs: np.zeros(13), tmp,
                           suite=["walk"], trials=2)
            self.assertEqual(doc["schema_version"], "1.0")
            self.assertIn("walk", doc["scenarios"])
            self.assertEqual(doc["metrics"]["walk"]["tracking"]["vx"]["n"], 2)
            self.assertTrue(glob.glob(os.path.join(tmp, "raw", "*.npz")))

    def test_bad_action_shape_raises(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            evaluate(N1Config, lambda obs: np.zeros(12), tmp, suite=["walk"])

    def test_nan_action_raises(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            evaluate(N1Config, lambda obs: np.full(13, np.nan), tmp, suite=["walk"])
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m unittest tests.test_metrics tests.test_ladders -v`
Expected: FAIL（`ImportError: cannot import name 'payload_result'`）

- [ ] **Step 3: 实现场景、阶梯与 runner**

`run_walk`：`env.reset()`；2 s 零指令热身（记录但不计指标）；每个 segment 设指令、跑 6 s；窗口 = `(段起点+2, 段末)`；`Recorder` 每控制步 `capture`；trial 0 不扰动，trial≥1 调 `perturb_initial_state`（基座 xy ±0.02 m、z ±0.01 m、偏航 ±2°、关节 `N(0,0.02)`、速度 `N(0,0.05)`，`rng = np.random.default_rng(seed+trial)`），热身收敛后再计时。

`run_push`：方向 × 力幅双层循环，首次失败即跳出该方向；脉冲在 `warmup+walk_s` 开始、持续 0.2 s，记录至 12 s；`robustness` 的恢复时间从脉冲结束时刻算。

`run_payload`：每个配重建一个 `N1Env(payload_kg=m)`，跑 2 s 热身 + 10 s。

`run_latency`：单 episode 10 s，`env.step(action, delay_steps=k)`；通过 = 不跌倒且末 5 s `|vx-0.5|` 的 MAE < 0.15。

`evaluate`：先做策略输出校验（形状/有限值），再逐场景跑 trial，`aggregate_trials` 把逐 trial 标量聚成 `{mean,std,min,max,n,trials}`；阶梯类跨 trial 取 `max_pass` 均值与 `min`（最差 trial）。

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m unittest tests.test_metrics tests.test_ladders -v`
Expected: 全部 PASS（runner 冒烟约 1–2 min）

- [ ] **Step 5: 提交**

```bash
git add src/wiki_grx_mujoco/evaluation/scenarios.py src/wiki_grx_mujoco/evaluation/runner.py tests
git commit -m "feat: walk/push/payload/latency scenarios and runner"
```

---

### Task 5: 报告生成与 CLI

**Files:**
- Create: `src/wiki_grx_mujoco/evaluation/report.py`
- Create: `src/wiki_grx_mujoco/evaluation/__main__.py`
- Modify: `README.md`（新增“模型效果评估”一节）
- Modify: `.gitignore`（追加 `eval_results/`）
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: Task 4 的 `evaluate`、`assert_local_package`。
- Produces:
  - `report.build_metadata(cfg, policy_path, model_path, trials, seed) -> dict`（包路径、策略绝对路径 + sha256、mujoco/numpy/python 版本、配置类名、模型文件、git commit、ISO 时间戳、K、扰动参数）。
  - `report.build_document(metadata, scenario_results) -> dict`。
  - `report.write_outputs(doc, out_dir) -> None`（写 `metrics.json`、`report.md`；目录不可写抛 `OSError`）。
  - `report.render_markdown(doc) -> str`。
  - `__main__.main(argv=None) -> int`：参数 `--robot N1`、`--policy PATH`（默认 `robots/N1/policy/policy_jit_walk_refine.pt`）、`--out DIR`（默认 `eval_results/<timestamp>`）、`--suite all|walk,push,payload,latency`、`--trials 1`、`--seed 0`、`--target-gait-period 0.9`；`--robot` 非 N1 → 退出码 2；开始前 `assert_local_package()`；torch 仅在函数内导入。
  - `metrics["sim_to_real"]`、`metrics["tuning_efficiency"]` 固定 `{"status":"not_collected","reason":...}`。

- [ ] **Step 1: 写失败测试**

```python
class TestReport(unittest.TestCase):
    def test_schema_and_not_collected_fields(self):
        meta = {"schema_version": "1.0", "policy": {"sha256": "x"}}
        results = {"walk": {"tracking": {"vx": {"mean": 0.1, "std": 0.0, "n": 1}}}}
        doc = build_document(meta, results)
        self.assertEqual(doc["metrics"]["sim_to_real"]["status"], "not_collected")
        self.assertEqual(doc["metrics"]["tuning_efficiency"]["status"], "not_collected")
        md = render_markdown(doc)
        self.assertIn("未采集", md)
        self.assertIn("指令追踪", md)

    def test_write_to_unwritable_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "metrics.json"))  # 同名目录占位 → 必然 OSError
            with self.assertRaises(OSError):
                write_outputs({"schema_version": "1.0", "metrics": {}}, tmp)

class TestCli(unittest.TestCase):
    def test_unknown_robot_exits_2(self):
        self.assertEqual(main(["--robot", "B1", "--out", "x"]), 2)

    def test_missing_policy_exits_2_without_creating_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            code = main(["--robot", "N1", "--policy", os.path.join(tmp, "nope.pt"),
                         "--out", out])
            self.assertEqual(code, 2)
            self.assertFalse(os.path.exists(out))
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m unittest tests.test_report -v`
Expected: `ModuleNotFoundError: No module named 'wiki_grx_mujoco.evaluation.report'`

- [ ] **Step 3: 实现报告与 CLI**

`render_markdown` 结构：标题（策略文件名、时间、K）→ 结论摘要表（每类一行）→ 明细表 → 失败事件 → 未采集说明。阶梯值 `capped` 时显示 `≥ 200 N`/`≥ 10 kg`/`≥ 10 steps(200 ms)`。

CLI：解析参数 → `assert_local_package()` → 校验策略存在 → `torch.jit.load` → 包装 `policy_fn = lambda obs: policy(torch.from_numpy(obs)).detach().numpy()[0]` → `evaluate` → `write_outputs`；`--suite all` 展开为四场景。异常分支返回 2 并在 stderr 打印原因。

README 增中文小节：

```bash
python -m wiki_grx_mujoco.evaluation --robot N1 \
  --policy robots/N1/policy/policy_jit_walk_refine.pt --out eval_results/run1
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m unittest tests.test_report -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/wiki_grx_mujoco/evaluation/report.py src/wiki_grx_mujoco/evaluation/__main__.py README.md .gitignore tests/test_report.py
git commit -m "feat: evaluation CLI with JSON and Markdown reports"
```

---

### Task 6: 真策略验证与定稿

**Files:**
- Modify: `docs/superpowers/specs/2026-11-29-mujoco-model-eval-design.md`（§9 补最终实测数字）
- Test: `tests/test_env.py`（追加 `@unittest.skipUnless(torch 可用)` 的真策略用例）

**Interfaces:**
- Consumes: 全部前序任务。
- Produces: 无新接口。

- [ ] **Step 1: 加真策略测试（需 torch）**

```python
@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class TestRealPolicy(unittest.TestCase):
    def test_walk_tracks_one_mps(self):
        policy = torch.jit.load(os.path.join(REPO, "robots/N1/policy/policy_jit_walk_refine.pt"))
        fn = lambda obs: policy(torch.from_numpy(obs)).detach().numpy()[0]
        with tempfile.TemporaryDirectory() as tmp:
            doc = evaluate(N1Config, fn, tmp, suite=["walk"], trials=1)
        delta = doc["metrics"]["walk"]["tracking"]["response_delta_vx"]
        self.assertGreater(delta, 0.5)   # 预验证 Δvx≈0.90（cmd 1.0 段减 cmd 0 段）
```

- [ ] **Step 2: 跑测试**

Run: `python -m unittest tests.test_env.TestRealPolicy -v`
Expected: PASS（conda 环境）；无 torch 时 SKIP

- [ ] **Step 3: 全量跑一遍并核对数字**

Run: `python -m wiki_grx_mujoco.evaluation --robot N1 --out eval_results/final`
Expected：生成 `metrics.json`/`report.md`/`raw/`；`walk` 的 `tracking.response_delta_vx` 在 0.8–1.0；`gait.period_s` 在 0.9 s 附近；push 最大通过级在 40–80 N。把实际数字写回设计文档 §9。

- [ ] **Step 4: 全测试套件**

Run: `python -m unittest discover tests -v`
Expected: 全部 PASS（真策略用例在无 torch 环境 SKIP）

- [ ] **Step 5: 提交**

```bash
git add docs tests/test_env.py
git commit -m "test: real-policy walk validation and final numbers"
```

---

## 自检记录

- **Spec 覆盖**：§2 目标（CLI/7 类/三件输出/观测一致）→ Task 1、4、5；§5.2 指标 1.0–7.1 → Task 3、4；§5.1 多次试验与扰动 → Task 4；§6 场景/耗时 → Task 4；§7 文件 → Task 1–5；§8 记录/报告字段 → Task 3、5；§9 测试 1–6 → Task 1（1、2）、3（3、6）、4（3）、5（端到端）、6（5）；§10 风险 → Global Constraints 与 Task 6。
- **未决默认值**：0.9 s 步态目标、跌倒阈值、机体系速度、默认策略路径已在 `constants.py` 集中，改一处即可。
- **类型一致性**：`Record`、`evaluate(cfg, policy_fn, out_dir, suite, trials, seed, specs)`、`policy_fn` 形状在 Task 1/3/4/5 中一致；设计文档 §7 的形参名 `phases` 在本计划中统一为 `windows`（含义不变：`(start_s, end_s)` 列表）。