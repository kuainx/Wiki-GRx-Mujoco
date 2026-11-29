# 模型评估器架构 v2（接口重构）设计

- 日期：2026-11-30
- 分支：`plan/model-eval`
- 依据：`docs/superpowers/specs/2026-11-29-mujoco-model-eval-design.md`（指标口径不变）
- 触发：`review-final-gpt.md`（`.superpowers/sdd/2026-11-29-mujoco-model-eval/`）的 2 Critical + 12 Important
- 状态：待用户批准后实施

## 1. 目标

不改变用户可见的 CLI 与指标定义，只改变**内部契约**：让复审发现的问题在结构上无法发生，而不是逐条打补丁。

硬约束：

1. `python -m wiki_grx_mujoco.evaluation --robot N1 --policy ... --out ...` 命令行与 `--suite/--trials/--seed` 语义不变。
2. 只用标准库 `unittest`；运行时依赖仍是 numpy / mujoco / torch。
3. 指标定义、阈值常量、报告字段名沿用现有设计文档；只有明确标注的语义修正（有符号周期误差、command_response 状态、振动跨试次统计）会改变数值。
4. 不引入配置框架、注册器魔法、插件系统。接口用 `Protocol` + `dataclass`，能一眼读完。

## 2. 根因归类

复审的 14 条不是 14 个独立 bug，而是 6 个结构性缺口：

| 缺口 | 表现 | 复审项 |
|---|---|---|
| A. 时间只有浮点秒，没有“步”这一等公民 | 脉冲时刻靠 `data.time` 累加比较；窗口用 `[start,end)` 浮点；抖动浮点 | I03、I07 |
| B. 校验发生在错误层 | 只在启动时查一次形状；运行中 `.reshape(-1)` 吞掉形状与 NaN；力矩取最后一次 PD 输入而非实际输出 | I01、I05、I10 |
| C. 聚合语义靠 `None` 与字段重载 | 阶梯最差值丢零通过；walk 跌倒试次混入均值；振动 std 语义漂移；capped 时 worst 为空 | I02、I12 |
| D. 场景/指标/报告各自重算 | 推力诊断算了又丢；Markdown 从不同结构取数；raw 在事件完成前落盘 | I04、I06、I08 |
| E. 自检用被导入的包推导自己 | `REPO_ROOT` 从模块路径反推，换 checkout 也通过 | I09 |
| F. 顶层急切导入 torch | `import wiki_grx_mujoco` 即触发 mjsim→torch，CLI 诊断与测试 skip 失效 | I10 |
| G. 版本下界虚标 | `mujoco>=3.2` 含不支持 `add_body(**kw)` 的版本 | I11 |

## 3. 分层与依赖方向

依赖只能向下，箭头表示“知道对方存在”：

```
cli  →  report  →  aggregate  →  scenarios  →  episode  →  env
                  ↘  metrics  ↗        ↘ policy_adapter
paths（被各层引用，自身不依赖任何层）
```

| 层 | 模块 | 职责 | 不知道什么 |
|---|---|---|---|
| L0 | `paths.py` | 可信仓库锚点、模型路径解析、包位置校验 | 仿真、指标 |
| L1 | `env.py`（改） | 物理步进，返回 `StepSample`；推力按**步数**计时 | 策略、指标、报告 |
| L2 | `evaluation/policy_adapter.py` | 观测/动作契约校验；整数控制步延迟 | 物理、指标 |
| L3 | `evaluation/episode.py` | 一条试验的控制时钟、`Recording` 采样、指令下发 | 场景语义、指标 |
| L4 | `evaluation/scenarios/` | 把场景规格翻译成“跑多少步、何时推、何时加负载、窗口在哪” | 报告、聚合 |
| L5 | `evaluation/metrics/` | `(Recording, WindowSet) → dict` 的纯函数 | 环境、CLI |
| L6 | `evaluation/aggregate.py` | 跨 trial 聚合与阶梯语义（唯一的 `None` 处理点） | 仿真、文件 |
| L7 | `evaluation/report.py` | 单一 `ResultDocument` → JSON + Markdown | 指标怎么算 |

## 4. 核心接口

### 4.1 时间与索引（缺口 A）

唯一时间约定：

- **控制步索引 `k = 0,1,2,...`**，一步 = `decimation` 个物理步，时长 `dt = sim.dt`。
- `t_k = (k + 1) * dt`（该步结束时刻，即 `Recording` 第 k 行）。
- 窗口一律 `Window(start_step, end_step)`，半开区间 `[start_step, end_step)`。
- 推力脉冲一律 `(start_step, n_steps)`，由 `N1Env.push_for(force, n_steps)` 执行，内部倒数物理步，不再比较 `data.time`。
- 抖动一律以步数表示：`jitter_steps = int(round(rng.uniform(-1, 1) * PUSH_JITTER_STEPS))`，且 `PUSH_JITTER_STEPS = 5`（0.1 s）。
- 场景规格里的秒数只在**构造规格时**换算成步数一次（`steps(seconds) = int(round(seconds / dt))`），此后不再出现浮点时间。

### 4.2 环境样本（缺口 B：力矩/接触）

```python
@dataclass(frozen=True)
class StepSample:
    k: int                  # 控制步索引
    t: float                # (k+1)*dt
    qpos: np.ndarray        # (nq,)
    qvel: np.ndarray        # (nv,)
    ctrl: np.ndarray        # (nu,) 最后子步下发的 ctrl
    tau: np.ndarray         # (nu,) 本控制步内 actuator_force 的均值
    action: np.ndarray      # (num_actions,) 实际下发（含延迟）
    cmd: np.ndarray         # (3,)
    quat_wxyz: np.ndarray   # (4,)
    foot_force: np.ndarray  # (2,) 左右足底法向力之和（N）
    foot_contact: np.ndarray# (2,) bool
    floor_nonfoot_contact: bool
```

`N1Env.step(action, delay_steps=0)` 返回 `StepSample`；内部每个物理子步记录 `data.actuator_force`，取均值作为 `tau`（I05）。`ctrl` 保留最后子步值仅作诊断。

`N1Env` 新增：`push_for(force_xyz, n_steps)`、`clear_push()`、`remaining_push_steps()`；删除对 `data.time` 的浮点比较。

### 4.3 策略契约（缺口 B：I01）

```python
class PolicyContractError(ValueError): ...

class PolicyAdapter:
    def __init__(self, rollout, num_obs_stack: int, num_actions: int, delay_steps: int = 0)
    def act(self, stacked_obs: np.ndarray) -> np.ndarray  # (num_actions,) float64
```

校验规则（每次调用，失败立刻抛 `PolicyContractError`，消息含第几步、期望形状、实际形状/dtype/首个非法值）：

1. 输入观测形状必须等于 `(1, num_stack_obs)`（或可无损视为该形状的 1 维），否则抛错。
2. 输出先 `torch` 侧 `detach().cpu().numpy()`；允许 `(1, A)`、`(A,)`；`(A,1)`、`(2,A)` 一律拒绝。
3. `dtype` 必须是浮点；`np.all(np.isfinite)` 必须为真。
4. 形状不等于 `(A,)` 或含非有限值 → 抛错，**该步不进入物理仿真**。

延迟队列在 `PolicyAdapter` 内（整数步），`env.step` 不再管延迟；`delay_steps >= ACTION_HISTORY_LEN` 仍在适配器构造时拒绝。

### 4.4 试验驱动（缺口 A/C）

```python
class Episode:
    def __init__(self, env, adapter, cmd=(0,0,0))
    def run_steps(self, n: int) -> Window     # 返回 [k0, k1)
    def recording(self) -> Recording           # 结束后只读
    def events(self) -> dict
```

- 每次 `run_steps` 前写 `cmd`，循环 `n` 次：`sample = env.step(adapter.act(env.observe()))`；`Recording` 追加 `sample`。
- `Episode` 是唯一调用 `env.step` 的地方，`Recorder` 类被删除（`Recording` 由 `Episode` 构造）。
- `Recording` 提供列访问 `rec["qpos"]`、`rec.k`、`rec.t`，以及 `len(rec)`；构造后不可变（内部数组 `setflags(write=False)`）。
- 事件统一为 `events["markers"] = [{"name": str, "step": int, "t": float, "meta": dict}]`（推脉冲起止、负载施加、延迟切换、跌倒判定），raw npz 落盘前必须完成。

### 4.5 场景（缺口 D）

```python
class Scenario(Protocol):
    name: str
    def run(self, ctx: ScenarioContext, trial: int) -> ScenarioOutcome: ...
```

`ScenarioOutcome`：`status: "ok" | "invalid" | "unmeasured"`、`recording`、`windows: dict[str, Window]`、`markers`、`ladder: LadderResult | None`、`diagnostics: dict`。

- 四种场景各自只负责“怎么跑”，不计算指标。
- `ScenarioContext` 携带 `env`、`adapter_factory`、`spec`、`rng`、`trial`；`reset()` + 扰动在此完成。
- `walk`：热身 `Window` 与 5 个指令段 `Window` 全部返回，供指标函数直接使用，不再由 metrics 猜分段。
- `push`：每级返回一份 `recording` 与 `LadderLevel`（含 `recovery_s`、`peak_roll_deg`、`peak_pitch_deg`、`fall_step`），聚合时不再丢弃。
- `payload` / `latency`：同上，延迟与负载作为 `markers` 记录。

### 4.6 指标（缺口 D、I06/I07/I08/I12）

全部纯函数：`f(rec: Recording, windows: Mapping[str, Window], **params) -> dict`。

| 函数 | 修正点 |
|---|---|
| `tracking(rec, windows, skip_steps)` | 窗口用整数步；航向参考按**每个间隔实际下发的 `cmd[2]`** 积分；方向误差使用调用方给的 `skip_steps`；空样本返回 `status="insufficient_data"` |
| `stability(rec, windows)` | 不变；振动每窗口一个估计 |
| `gait(rec, gait_window, target_period_s)` | 只用 gait 窗口（不含热身）；`period_error_s = period_s - target_period_s`（有符号），另给 `period_error_abs_s`；窗口内首个高电平不伪造上升沿 |
| `economy(rec, windows)` | 用 `StepSample.tau`（子步均值）；输出逐关节 `mean` 与 `rms` |
| `command_response(rec, windows, threshold=0.3)` | 新增：`{"delta_vx", "status": "verified"|"unverified"|"unmeasured"}`；`unverified` 时 `tracking.suspect=True` |
| `detect_fall(rec)` 等 | 不变，输入 `Recording` |

### 4.7 聚合（缺口 C：唯一处理 `None` 的地方）

```python
@dataclass(frozen=True)
class LadderResult:
    levels: list[LadderLevel]        # 每级：value, status(ok/failed/unmeasured), diagnostics
    max_pass: float | None           # 全部失败 → None，但 status="failed"
    worst_case: float                # 任一 trial 首级失败 → 该级值；全部 unmeasured → None 且 status="unmeasured"
    capped: bool
    n_trials: int
    n_invalid_trials: int
    n_zero_pass_trials: int
    status: str                      # ok | capped | failed | unmeasured
```

规则（写死在 `aggregate.py`，并有逐条测试）：

1. 每个 trial 先在自身内求 `max_pass`；`max_pass is None` 表示“首级就失败”，聚合时 `worst_case = 最低级`，`n_zero_pass_trials += 1`。
2. 某 trial 的该级没有任何有效测量（未跑到/热身即摔）→ 该级 `status="unmeasured"`，不计入均值，单独计数。
3. 全部 trial 都 unmeasured → `status="unmeasured"`，报告写“未测到”，不能显示为通过或失败。
4. 全部 trial 跑满全部级且全通过 → `capped=True`，`max_pass = 上限值`，`worst_case = 上限值`。
5. walk 的指标聚合先按 `valid`（无跌倒且非空记录）过滤；`n=0` 时输出 `{"status": "invalid", "n": 0}` 而不是空均值。
6. 数值叶子统一为 `{"mean","std","min","max","n"}`；数组叶子（逐关节）保持同形数组的逐元素统计。

### 4.8 报告（缺口 D、I12）

- `aggregate.py` 产出唯一的 `ResultDocument`（`schema_version = "2.0"`）。
- `report.py` 只做渲染：`render_markdown(doc)` 与 `doc.to_json()`，两者读同一结构；Markdown 的每个数字都来自 `doc`，不重算。
- 推力表按“方向 × 结果”渲染，含 `max_pass`、`worst_case`、每级 `recovery_s/peak_roll/peak_pitch`、capped 标记、失败级清单。
- `sim_to_real`、`tuning_efficiency` 为固定 `{"status": "not_collected", "reason": ...}`。
- 落盘顺序：`raw/*.npz`（事件已完成）→ `metrics.json` → `report.md`；任一步失败不留下更晚的产物。

### 4.9 包锚点与导入（缺口 E、F）

`paths.py`：

```python
def repo_root(explicit: str | None = None) -> Path   # 优先级：--repo-root > WIKI_GRX_MUJOCO_ROOT > cwd
def assert_local_package(root: Path) -> Path          # <root>/src/wiki_grx_mujoco/__init__.py 必须存在，
                                                      # 且 import 到的包路径与它同一路径（resolve 后相同）
def resolve(path_like, root: Path) -> Path            # 相对路径按 root 解析为绝对路径
```

- CLI 启动时 `repo_root(...)` 一次，之后所有模型/输出默认路径都基于它；不再用 `__file__` 反推。
- 与锚点不一致 → `_fail("导入到的包不在 ...，请从仓库根运行或设置 WIKI_GRX_MUJOCO_ROOT")`，退出码 2。
- `src/wiki_grx_mujoco/__init__.py` 改为惰性：删除顶层 `from ... import main`，用 `__getattr__("main")` 兼容旧用法；`import wiki_grx_mujoco` 不再导入 torch。
- CLI 在 `evaluate` 前捕获 `ImportError`，输出“缺少 torch，请先 `pip install -e .`”。

### 4.10 版本下界（缺口 G）

`setup.py` 改为 `mujoco>=3.3,<4`（`MjSpec.body(...).add_body(...)` 关键字构造在 3.3 实测可用）；设计文档与 README 同步。若必须支持 3.2，则配重代码改为先 `add_body()` 再逐属性赋值——本设计选“收紧下界”，因为 3.2 无法在 CI 中验证。

## 5. 复审项 → 契约映射

| 项 | 结论 | 由什么消灭 |
|---|---|---|
| I01 运行中形状/NaN | 有效 | §4.3 PolicyAdapter 逐调用校验 |
| I02 阶梯 `None` 语义、无效与有效混算 | 有效 | §4.7 LadderResult + walk 的 valid 过滤 + §4.5 outcome.status |
| I03 推力时刻偏移、浮点边界 | 有效 | §4.1 步索引 + `push_for(n_steps)` |
| I04 诊断丢弃、raw 事件、Markdown 取数 | 有效 | §4.5 markers + §4.8 单一文档 |
| I05 力矩取末次 PD 输入、缺逐关节 RMS | 有效 | §4.2 `StepSample.tau` + economy 输出 rms |
| I06 command_response 未标可疑 | 有效 | §4.6 `command_response()` |
| I07 窗口边界错拍、航向参考落后、skip 硬编码 | 有效 | §4.1 整数窗口 + §4.6 tracking 重写 |
| I08 步态含热身、误差符号 | 有效 | §4.6 gait 只吃 gait 窗口 + 有符号误差 |
| I09 自检自证 | 有效 | §4.9 外部锚点 |
| I10 顶层急切导入 torch | 有效 | §4.9 惰性导入 |
| I11 mujoco 下界虚标 | 有效 | §4.10 `>=3.3` |
| I12 振动 std 语义 | 有效 | §4.6 每 trial 一个估计 + §4.7 数值叶子统计 |

复审的 Minor 一并处理：`_clear_push` 只清 base、`floor` 名字硬依赖改为按 `floor` 标记/最高平面几何探测、`actuated_idx` 来自配置而非 env、删除 `Record`（并入 `Recording`）。

## 6. 目标文件布局

```
src/wiki_grx_mujoco/
  __init__.py                # 惰性 main
  paths.py                   # 新增：锚点/解析/校验
  env.py                     # 改：StepSample、push_for、substep tau 均值
  evaluation/
    __init__.py              # 只导出常量与 EvaluationError
    constants.py             # 现有常量；时间换算工具 steps()
    policy_adapter.py        # 新增
    episode.py               # 新增（Recorder/Record 并入）
    recording.py             # 新增：Recording、save_npz、markers 校验
    scenarios/
      __init__.py            # 场景规格 dataclass 与默认 suite
      walk.py push.py payload.py latency.py
    metrics/
      __init__.py
      attitude.py tracking.py stability.py gait.py economy.py fall.py
    aggregate.py             # LadderResult、ResultDocument
    report.py                # 渲染
    __main__.py              # CLI
tests/
  test_paths.py test_policy_adapter.py test_episode.py
  test_metrics.py test_aggregate.py test_report.py test_ladders.py
  test_real_policy.py
```

旧文件 `recorder.py`、`metrics.py`、`runner.py`、`scenarios.py` 删除；调用方（CLI、测试）同步改。

## 7. 实施顺序（每阶段独立可测）

1. **P0 契约与时钟**：`paths.py` + `env.py` 的 `StepSample/push_for` + `policy_adapter.py` + `episode.py`；测试覆盖 I01、I03、I05、I10 与步索引。
2. **P1 指标重写**：`metrics/` 五个模块 + `command_response`；测试覆盖 I06、I07、I08、I12 的合成序列。
3. **P2 场景迁移**：四个场景返回 `ScenarioOutcome`；`tests/test_ladders.py` 迁移。
4. **P3 聚合与报告**：`LadderResult`、`ResultDocument`、Markdown 重渲染；JSON schema 升 2.0。
5. **P4 收尾**：`setup.py` 下界、README/操作说明、设计文档 §9 数值重跑回填、`ruff`、全量测试。

每阶段结束跑 `python -m unittest discover -s tests` 与 `ruff check src tests`，绿了再进入下一阶段；提交粒度按阶段（用户要求每任务验证后提交）。

## 8. 测试策略

- **契约测试优先**：非法动作形状/NaN/Inf、观测形状、延迟越界、`push_for` 精确步数、`StepSample.tau` 等于两子步均值。
- **合成序列**：已知周期/已知力矩/已知 yaw 参考的构造数据，断言数值而非格式。
- **聚合矩阵**：`[200, None]`、全失败、全无效、全 capped、混合 unmeasured 五组，断言 JSON 与 Markdown 同步。
- **报告一致性**：同一 `ResultDocument` 渲染两次，Markdown 中的数字必须能在 JSON 中找到同名同值。
- **真策略**：仅 `skipUnless(torch 且策略存在)`，跑 `--suite walk` 冒烟 + 一次全套人工核对。

## 9. 兼容与迁移

- CLI 参数不变；新增可选 `--repo-root`。
- `metrics.json` 的 `schema_version` 从 `1.0` 升到 `2.0`，字段含义有修正（周期误差符号、command_response、振动 std）；旧结果文件不自动迁移。
- raw npz 增加 `markers`（JSON 字符串）与 `tau` 语义变化（子步均值）；`actuated_idx` 保留。

## 10. 风险

1. **重构面大**：四个场景 + 报告 + 全部测试迁移，约 1–2 天工作量；缓解：按 P0–P4 分段提交，每段可绿。
2. **数值会变**：`tau` 改子步均值、步态有符号误差、振动统计口径变化 → 设计文档 §9 的实测表需要重跑覆盖；报告里注明与 v1 的差异。
3. **`mujoco>=3.3` 收紧**：3.2 用户无法安装配重分支；若必须支持，退化方案见 §4.10。
4. **可信锚点的边界**：`WIKI_GRX_MUJOCO_ROOT` 与 `--repo-root` 都由用户给出，只能保证“与用户声明的根一致”，不能防恶意环境；这已足够覆盖“装错 checkout”的实际问题。

## 11. 待确认

1. 是否接受 `metrics.json` schema 升到 2.0（不保留 1.0 兼容）。
2. 是否接受 `mujoco>=3.3`（放弃 3.2）。
3. 重构按 P0–P4 分五次提交、每阶段跑全量测试，是否同意。