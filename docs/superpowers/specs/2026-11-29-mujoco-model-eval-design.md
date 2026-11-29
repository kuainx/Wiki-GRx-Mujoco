# 模型效果评估（MuJoCo）设计方案

日期：2026-11-29
分支：`plan/model-eval`（基于 `upstream/FourierN1` @ 5c30ece）
状态：待评审

## 1. 意图与目的

输入一个已训练好的 TorchScript 策略（`policy_jit*.pt`），在 MuJoCo 中按固定场景执行一组操作，输出该策略的量化指标报告。目标是让"换一个模型跑一遍评估"成为一条命令，报告可复现、可横向对比。

为什么是现在：需要为调参/选型提供基线。当前仓库只有 `mjsim.py` 的可视化演示，跑完不落盘、不计算任何指标，无法回答"这个模型走得好不好"。本方案补齐"采集—计算—报告"的闭环。

约束来自上游章节：效果指标要按统一口径采集，因此本方案定义的字段与 9 类指标体系一一对应；4.4 节的 Sim-to-Sim（MuJoCo）一致性结论已存在，本章不重复采集，仅在报告中引用作为解释。

## 2. 目标与非目标

- **目标**
- 一条命令完成单模型评估：`python -m wiki_grx_mujoco.evaluation --robot N1 --policy <path> --out <dir>`。
- 覆盖 MuJoCo 内可采集的 7 类指标：指令追踪、行走稳定性、步态周期、经济性、抗干扰、负载适应、推理实时性。
- 输出 `metrics.json`（机器可读）+ `report.md`（中文表格）+ 原始时序 `raw/*.npz`。
- 观测构造与 `mjsim.py` 完全一致，指标离线从原始时序计算，可复查。

**非目标**
- 不做多模型对比、排名、自动选型（用户明确：单模型输入输出）。
- 不采集实机数据，不做 Sim-to-Real 差距（需实机）。
- 不采集调参效率（需训练试验记录）。
- 不在 Isaac Gym 内运行（本章只做 MuJoCo）。
- 不做视频渲染、不做交互式控制、不训练模型。

**反目标**（技术上跑通但视为失败）
- 指标与 `mjsim.py` 实际控制行为不一致（观测顺序、缩放、PD 增益任何一处偏差）。
- 报告数值不可复现（同一策略两次运行结果不同）。
- 抗干扰/负载/延迟的结论依赖未固定的失稳阈值。

## 3. 约束与既有事实

- 仓库：`D:\Coding\Wiki-GRx-Mujoco`；包 `wiki_grx_mujoco`；机器人仅 N1。
- 策略契约（`n1_config_walk_refine.py`）：`num_obs=48`，`num_stack=20`，`num_actions=13`，策略 50 Hz（`dt=0.01`，`decimation=2`，物理 100 Hz）。模型默认 `opt.timestep=0.002`，`N1Env` 必须显式设为 `cfg.sim.dt=0.01`（与 `mjsim.py` 一致）。观测 = 3 指令 + 3 角速度 + 3 重力投影 + 13 关节位置偏差 + 13 关节速度 + 13 上一步动作，共 48；堆叠 20 帧 = 960 维输入。
- 动作：策略输出先 clip 到 `clip_actions_min/max`，乘 `action_scale`（均为 1），加到 `q_dof_default` 得到目标角；PD 力矩 `tau=(target_q-q)*kps+(0-dq)*kds`，clip 到 `tau_limit`，写入 `data.ctrl`（23 个电机，力矩控制）。
- 模型：`robots/N1/mjcf/scene.xml` 包含 `N1_raw_refine.xml`；`base_link` 初始高 0.70 m，自由关节；23 个关节（`nq=30`，`nv=29`）、23 个电机（`nu=23`，力矩）；传感器 `orientation`（framequat，wxyz）、`angular-velocity`（gyro）、`linear-acceleration`；足底碰撞体 `l_foot_sole`、`r_foot_sole`；地面 geom 名 `floor`。
- 初始状态：`MjData` 初值即 `qpos0`（基座 z=0.70，关节全 0）。`mjsim.py` 先 `mj_step` 一次，再进入 50 Hz 循环；本方案保持同样的初始化。
- 环境：base Python 3.13.9 有 `mujoco 3.4.0`、无 torch；conda 环境 `wiki-grx-mujoco` 有 `torch 2.9.0+cu130`、`mujoco 3.3.7`、`numpy 2.4.4`，策略实跑在该环境执行。`mujoco.MjSpec` 在 3.3.7/3.4.0 均可用（已实测）。
- **安装位置已修正（已核实并执行）**：conda 环境的 `wiki_grx_mujoco` 原是可编辑安装指向 `E:\RES\Y\RL\Wiki-GRx-Mujoco\src`（另一份克隆：origin 为 FFTAI、分支 `FourierN1` @ 28c5799，无 `n1_config_walk_refine.py` 与 `policy_jit_walk_refine.pt`）。已按用户决定执行 `pip install -e D:\Coding\Wiki-GRx-Mujoco --no-deps`，现 `Editable project location` 为本仓库，验证 `wiki_grx_mujoco.__file__` 位于 `D:\Coding\Wiki-GRx-Mujoco\src`。E: 克隆未删除。仍保留 `evaluation/__main__.py` 的导入路径自检（不在本仓库 `src` 下则报错退出），防止后续多克隆/重装再次静默加载错误代码。
- 确定性：无随机噪声；同一 MuJoCo 版本、同一配置、同一初始状态下结果确定。不同 trial 通过固定种子的初始扰动区分（见 §5.1）。报告记录 MuJoCo/NumPy/Python 版本、策略文件 sha256、配置哈希、实际加载的包路径。

## 4. 方案对比

- **A. 独立 `evaluation` 包 + 统一 CLI（选定）**：抽出 headless 环境（`env.py`）供评估与 `mjsim.py` 共用；场景、记录、指标、报告分层；一个入口跑完整套件，输出统一 JSON/Markdown。代价是`mjsim.py` 需要一次行为不变的重构，换来观测构造只维护一份。
- B. 每个场景独立脚本：改动最小，但观测构造重复多份，任一处漂移指标即失效，且无统一报告。
- C. 在 `mjsim.py` 上加 `--eval`：与演示/键盘控制耦合，后续维护最差。

A 的收益直接对应本方案的验收标准（观测一致性、统一报告），故选定 A。

## 5. 指标体系与采集口径

通用约定：记录频率 = 控制频率 50 Hz（每控制步记录一次，含该步内 2 个物理步的累积效果）；时间轴从首个控制步起算。角度单位 rad 存储、报告转 deg。所有指标从同一 `Record` 计算，窗口按场景定义。

### 5.1 多次试验与统计口径

MuJoCo 在固定初始状态下是确定性的，同一初值重复运行结果完全相同，取平均没有统计意义。因此"多次测试"必须伴随初值扰动：

- **分两步走（已定）**：先以 `K=1`（仅标称试验）跑通全流程，指标聚合与 JSON schema 按 n 次试验设计好（`mean/std/min/max/n`），之后只改 `--trials` 即可启用多次试验，不需要改代码。
- 每个场景、每个阶梯级跑 `K` 次试验（`--trials`，默认 1）。
- 第 0 次为标称试验：初始状态与 `mjsim.py` 完全相同，可复现，用于和演示行为、历史结果对齐。
- 第 1..K−1 次用固定种子扰动初值：基座 xy ±0.02 m、偏航 ±2°、高度 ±0.01 m；关节位置加 `N(0, 0.02 rad)`（clip 到关节范围）；速度加 `N(0, 0.05)`；push 场景的脉冲起始时刻再加 ±0.1 s 抖动。扰动在 2 s 零指令热身中自然收敛，指标窗口从热身之后开始。
- 效果类指标（1.1–4.2）在每次试验内按同一窗口计算，跨试验汇总为 `mean/std/min/max/n`，报告表头给 `mean ± std`（n=1 时 std=0）。阶梯类指标（5.1、6.1、7.1）先在每次试验内得到"最大通过级"，再跨试验汇总；"能承受多少"同时给均值与最差值（`min`），避免均值掩盖个别试验早期失败。
- 同一试验若热身期就跌倒，该次记 `valid=false`，其余试验照常；全部无效则该场景判 `invalid`，不静默丢弃。
- 每步原始时序按 trial 分开落盘，JSON 中保留每次试验的逐项数值，便于复查。

### 5.2 指标表

| # | 类别 | 指标 | MuJoCo 采集量 | 计算式 | 单位 |
|---|------|------|------------|--------|------|
| 1.0 | 指令追踪 | 指令响应自检 | 热身段（cmd=0）与首个 `cmd_vx=1.0` 段的平均 `vx` | `Δvx = mean_vx(1.0) - mean_vx(0)`；`Δvx<0.3 m/s` 时 `command_response="unverified"`，追踪指标标记 `suspect` | m/s |
| 1.1 | 指令追踪 | 速度追踪误差 | 自由关节 `qvel[0:2]` 经偏航旋转到机体坐标系得到 `vx,vy` | `e_vx=vx-cmd_vx`，`e_vy=vy-cmd_vy`；稳态窗口内 MAE、RMSE、均值 | m/s |
| 1.2 | 指令追踪 | 方向追踪误差 | 姿态四元数解算偏航 `yaw`；对 `cmd_wz` 积分得 `yaw_cmd` | `wrap(yaw-yaw_cmd)` 稳态窗口内 MAE，峰值 | deg |
| 1.3 | 指令追踪 | 直线性（直行段横向偏差） | `qpos[0:2]` 世界轨迹；参考直线 = 段起点 + 前 0.2 s 航向均值 | 横向偏差（轨迹按 0.5 s 滑动平均去步态摆动）的 RMS、峰值；段末横向偏移；每米横向漂移；路径偏角。只统计 `cmd_vy=0` 且 `cmd_wz=0` 的段 | m / m·m⁻¹ / deg |
| 2.1 | 稳定性 | 横滚角稳定性 | `orientation` 传感器四元数 | 稳态窗口内 roll 均值、标准差 | deg |
| 2.2 | 稳定性 | 俯仰角稳定性 | 同上 | 稳态窗口内 pitch 均值、标准差 | deg |
| 2.3 | 稳定性 | 关节震动 | 13 个受控关节 `dq`（50 Hz） | 二阶差分 `a=diff(dq)/dt`；高通残差 `a - 移动平均(a, 0.1 s)`；13 关节 RMS 的均值 | rad/s² |
| 3.1 | 步态周期 | 步态周期追踪误差 | 足底接触：`floor` 与 `l/r_foot_sole` 的接触法向力之和 > 5 N 记为触地 | 单脚触地上升沿间隔的中位数 = 实际周期 `T`；误差 `T - T*`，`T*` 为场景参数（默认 0.9 s，来自部署契约 swing_clock） | s |
| 4.1 | 经济性 | 关节力矩 | `data.actuator_force`（23 维，控制步内取平均） | 13 个受控关节的均值 `mean|tau|`、RMS；并给出逐关节值 | N·m |
| 4.2 | 经济性 | 能耗 | 同上 + `dq` | 机械功率 `P=Σ|tau_i*dq_i|`；稳态窗口内平均功率、累计能量 `E=∫P dt` | W / J |
| 5.1 | 抗干扰 | 正向/侧向失稳最大受力 | `xfrc_applied[base_body_id,0:3]` 施加脉冲 | 力幅阶梯 20→200 N（步长 20），每级 3 个方向（机体 +x/−x/+y）；最大通过级为指标 | N |
| 5.2 | 抗干扰 | 扰动恢复时间 | roll/pitch 时序 | 脉冲结束至 `|roll|,|pitch| ≤ 5°` 且持续 0.5 s 的时长 | s |
| 5.3 | 抗干扰 | 扰动下最大姿态偏移 | roll/pitch 时序 | 扰动窗口内 `max|roll|, max|pitch|` | deg |
| 6.1 | 负载适应 | 附加重量适应上限 | MjSpec 在 `torso_link` 下挂一个无 geom、无关节的焊接子 body（`mass=m`，`pos=torso_link.ipos`，即躯干质心） | 配重阶梯 1→10 kg（步长 1），最大通过级 | kg |
| 6.2 | 负载适应 | 附加负载下稳定性 | roll/pitch 时序 | 最大通过配重下的 roll/pitch 均值、标准差 | deg |

负载口径：焊接子 body 位于躯干质心（`torso_link.ipos`），质量真实加入刚体树（实测总质量 39.727→42.727 kg）；子 body 自身无转动惯量，惯量由平行轴定理计入刚体树，与"质心附加配重"等价，报告注明该实现。
| 7.1 | 推理实时性 | 推理延迟容忍度 | 动作延迟队列（保留最近 k 个动作，下发第 `t-k` 步） | 延迟阶梯 1,2,3,4,5,6,8,10 控制步（20–200 ms），最大通过级；“通过”= 不跌倒且末 5 s 速度 MAE < 0.15 m/s | 步 / ms |
| 8.1 | 迁移一致性 | Sim-to-Real 表现差距 | 无（需实机） | 报告字段 `status="not_collected"`，引用 4.4 节结论 | — |
| 9.1 | 调参效率 | 调参耗时 / 试验次数 | 无（需训练试验记录） | 报告字段 `status="not_collected"` | — |

**统一失败判定（全局常量，集中在 `evaluation/constants.py`）**
- 跌倒：满足任一条件且持续——`|roll|>30°` 或 `|pitch|>30°` 持续 0.2 s；基座高度 `z<0.35 m` 持续 0.1 s；`floor` 与非足底 geom 接触持续 0.2 s。
- 恢复：`|roll|,|pitch| ≤ 5°` 持续 0.5 s。
- 稳态窗口：每段指令从段起点 + 2.0 s 到段末；若段内跌倒，指标照算但标记 `valid=false` 并记录 `fall_time`。

## 6. 场景定义

场景参数化（`scenarios.py`，dataclass），全部可被 CLI 覆盖。

- `walk`（一次运行同时产出 1.1–4.2）：2.0 s 零指令热身（不计指标），随后指令段各 6 s：`(0.5,0,0)`、`(1.0,0,0)`、`(0.6,0,0)`、`(0.6,0,0.4)`、`(0.4,0.2,0)`，单位 m/s 与 rad/s。总时长 32 s。
- `push`（5.1–5.3）：热身 2 s → `(0.5,0,0)` 行走至 t=5 s → 脉冲 0.2 s（方向按阶梯循环）→ 记录至 12 s。力幅 20–200 N 步长 20，首次失败即停止该方向向上搜索；每方向独立记录最大通过级、恢复时间、最大姿态偏移。通过 = 12 s 内不跌倒。
- `payload`（6.1–6.2）：配重 1–10 kg，每个配重独立编译模型变体，热身 2 s + `(0.5,0,0)` 10 s。通过 = 不跌倒；记录最大通过配重及其 roll/pitch 统计。
- `latency`（7.1）：`(0.5,0,0)` 10 s，延迟 k 阶梯递增，首个失败前的一级为最大容忍值。

所有场景：场景失败不中断整套评估，失败原因写入报告；单个 episode ≤ 12 s。以 `K=1` 计整套约 572 s 仿真时间（walk 32 s + push 3 方向 × 10 级 × 12 s + payload 10 级 × 10 s + latency 8 级 × 10 s，阶梯在首次失败处提前停止，实际更短）；`K` 增大时线性增长（K=3 约 1716 s）。headless 无渲染，以实跑机时为准。CLI 默认跑全套，`--suite walk` 用于快速自检。

## 7. 架构与文件

```
src/wiki_grx_mujoco/
  env.py                       # N1Env：模型加载/编译、观测构造、PD 控制、单控制步推进、push/延迟/配重钩子
  evaluation/
    __init__.py
    constants.py               # 阈值、默认参数、场景阶梯
    scenarios.py               # 场景 dataclass 与默认套件
    recorder.py                # 每控制步采样，npz 落盘
    metrics.py                 # 纯函数指标库（输入 Record，输出 dict）
    runner.py                  # 场景执行、单模型流程、搜索阶梯、汇总
    report.py                  # metrics.json + report.md
    __main__.py                # CLI 入口
  scripts/mjsim.py             # 改为复用 env.py，保留 viewer 演示与键盘控制
tests/
  test_env.py                  # 观测/步进与参照实现一致性
  test_metrics.py              # 合成时序上的指标正确性
  test_report.py               # JSON schema 与 N/A 字段
```

**接口**

```python
# env.py
class N1Env:
    def __init__(self, cfg, model_path: str, payload_kg: float = 0.0) -> None
    def reset(self) -> None                      # mj_resetData，保持与 mjsim 相同初值
    def observe(self) -> numpy.ndarray           # (1,960) float32，与 mjsim 逐项一致
    def act(self, policy_input: numpy.ndarray) -> numpy.ndarray  # (13,) 原始动作
    def step(self, action: numpy.ndarray, delay_steps: int = 0) -> None  # 执行 decimation 个物理步
    def apply_push(self, force_world: numpy.ndarray) -> None      # xfrc_applied
    def base_body_id(self) -> int

# recorder.py
@dataclass
class Record:  # 每个数组第一维为控制步
    t: np.ndarray; qpos: np.ndarray; qvel: np.ndarray; tau: np.ndarray
    action: np.ndarray; cmd: np.ndarray; foot_contact: np.ndarray  # (N,2) bool
    events: dict  # fall_time, push 窗口, payload_kg, delay_steps

# metrics.py
def tracking(rec, phases) -> dict
def stability(rec, windows) -> dict
def gait(rec, target_period_s) -> dict
def economy(rec, windows) -> dict
def robustness(rec, push_spec) -> dict
def payload_result(levels) -> dict
def latency_result(levels) -> dict

# runner.py
def evaluate(cfg, policy, out_dir: str, suite: list[str]) -> dict  # 返回完整 metrics 树
```

`N1Env.observe()` 与 `mjsim.py` 现有 188–225 行逻辑保持一致：四元数 wxyz→xyzw 后做 `quat_rotate_inverse` 重力投影；`omega` 直接使用；`q/dq` 取 `index_dofs`；动作观测来自上一步动作；最终 clip 到 ±100；20 帧移位堆叠。

## 8. 记录与报告

- `raw/<scenario>__<level>__t<trial>.npz`：每控制步的 `t`、`qpos(30)`、`qvel(29)`、`ctrl(23)`、`tau(23)`、`action(13)`、`cmd(3)`、`quat(4)`、`foot_force(2)`、`foot_contact(2)`、事件字段。
- `metrics.json`：`{"schema_version":"1.0","metadata":{...},"scenarios":{...},"metrics":{...}}`；效果类指标值为 `{"mean","std","min","max","n","trials":[...]}`，阶梯类指标额外含每次试验的最大通过级；未采集项保留 `{"status":"not_collected","reason":...}`。
- `report.md`：基本信息 → 结论摘要（每类一行：`mean ± std`、阶梯类另给最差试验）→ 分类明细表 → 失败事件 → 未采集项说明。结论只陈述数值与是否发生跌倒，不做跨模型排名。
- 报告元数据必须含：实际加载的 `wiki_grx_mujoco` 包路径、策略绝对路径、sha256、MuJoCo 版本、NumPy 版本、配置类名、MuJoCo 模型文件、git commit、评估时间戳、试验数 K 与扰动参数。

## 9. 可行性预验证与实现阶段的验证策略

**已完成的可运行性验证**（conda 环境 `wiki-grx-mujoco`：torch 2.9.0+cu130、mujoco 3.3.7、numpy 2.4.4；headless 复刻 `mjsim.py` 观测与 PD 逻辑，未改动仓库代码）：
- 策略 `policy_jit_walk_refine.pt` 能站立且跟随指令：cmd=0 时 `vx≈0.00`，`cmd_vx=1.0` 时 `vx≈0.90`，`cmd_vx=0.6` 时 `vx≈0.65`，停车后 `vx≈0.06`；全程基座高度约 0.68 m、俯仰角 <1°。→ 指令追踪类指标有真实信号，命令响应自检（1.0）不会误报。
- `MjSpec` 追加焊接子 body 后总质量 39.727→42.727 kg，可编译、可仿真。
- 足底接触可用 `floor`–`l_foot_sole`/`r_foot_sole` 接触对判定（每脚 4 个接触点）。
- 静态保持默认姿态（不跑策略）会前倾跌倒（约 3 s 内基座降至 0.09 m），故热身必须是策略闭环、不能是静态保持。

**测试策略**（`tests/`，使用标准库 `unittest`，不引入 pytest）：
1. **观测一致性**：测试内用逐字复刻 `mjsim.py` 观测公式的参照实现，对随机 `q/dq/quat/omega` 与 `N1Env.observe()` 比对，`np.array_equal`。
2. **步进一致性**：参照实现（同样 PD + `mj_step`）与 `N1Env.step` 在固定动作序列下 300 步后 `qpos` 最大差 < 1e-9。
3. **指标正确性**：合成时序——恒定速度误差 0.1 m/s → MAE 0.1；已知步频 1.0 s → 周期误差 0.1；已知跌倒时刻 → `fall_time` 匹配；恒定功率 → 能耗 = P×T。
4. **端到端冒烟**：零动作 stub 策略跑 `walk`（`--trials 2`），验证 JSON schema（含 mean/std/n）、`report.md`、无异常（无需 torch）。
5. **策略实跑**（需 torch，`unittest.skipUnless`）：`policy_jit_walk_refine.pt` 跑全套并断言 `response_delta_vx > 0.5`、walk 不跌倒、步态周期在 (0.2, 1.2) s 内。
6. **导入路径自检**：测试断言 `wiki_grx_mujoco.__file__` 位于本仓库 `src/` 下，防止误加载其他克隆；`evaluation/__main__.py` 启动时同样校验，不通过则直接报错退出并打印实际路径。

**实现后的实测结果**（`python -m wiki_grx_mujoco.evaluation --robot N1 --policy robots/N1/policy/policy_jit_walk_refine.pt --out eval_results/final3 --suite all --trials 1`，schema 2.0，K=1，wall 约 30 s）：

| 指标 | 实测值 |
| --- | --- |
| 前向速度 MAE / 平均偏差 / RMSE | 0.031 / 0.010 / 0.068 m/s |
| 横向速度 MAE | 0.062 m/s |
| 航向角 MAE / 峰值 | 3.77° / 17.93° |
| 指令响应 Δvx | 1.00 m/s |
| 横滚角均值 / 标准差 | −0.004° / 0.421° |
| 俯仰角均值 / 标准差 | −0.128° / 0.271° |
| 步态周期 | 0.500 s（目标 0.9 s，误差 0.400 s，123 个周期） |
| 平均功率 / 累计能量 | 134.6 W / 3765.5 J |
| 关节力矩均值 / RMS | 9.75 / 13.62 N·m |
| 推力上限 +x / −x | ≥200 N（capped，恢复 0.00 s，峰值 <1.1°） |
| 推力上限 +y | 160 N（恢复 0.54 s，峰值 1.32°） |
| 配重上限 | ≥10 kg（capped） |
| 推理延迟容忍 | 2 控制步（40 ms） |

注：步态周期实测 0.50 s 与部署契约里的 0.9 s 不一致，说明该策略自身步频约 2 Hz，不是评估器误差（123 个触地上升沿周期稳定）；§9 原先“周期≈0.9 s、推 60 N 失稳”的预估以实测为准修正。

**K=10 直线性实测**（`--trials 10 --out eval_results/refine-n10-straight2`，wall 约 4 min；只统计三条直行段，mean±std）：

| 段（指令 vx） | 横向 RMS / m | 段末横向偏移 / m | 每米漂移 / m·m⁻¹ | 路径偏角 / ° |
| --- | --- | --- | --- | --- |
| 0（0.5） | 0.068 ± 0.006 | −0.144 ± 0.010 | 0.071 ± 0.005 | −4.1 ± 0.3 |
| 1（1.0） | 0.123 ± 0.020 | +0.269 ± 0.032 | 0.066 ± 0.008 | +3.8 ± 0.5 |
| 2（0.6） | 0.053 ± 0.017 | −0.110 ± 0.032 | 0.045 ± 0.013 | −2.6 ± 0.8 |

注：每米漂移 0.045–0.071，即直行段每走 1 m 横移 4–7 cm；同速段内方向稳定（std ≤ 0.8°），段间符号随新段起点重取航向而变化，属评估口径（参考直线 = 段起点 + 前 0.2 s 航向均值），不是航向漂移。

## 10. 风险与未决点

- **安装位置（已修正）**：conda 环境原先指向 E: 克隆，已按用户决定重装为指向本仓库并验证；E: 克隆仍在。保留导入路径自检，后续若重装/多环境漂移可立即发现。
- **运行环境**：base Python 无 torch，不能直接跑策略；所有真实评估在 conda 环境 `wiki-grx-mujoco`（已确认版本满足要求）执行，`setup.py` 的 `mujoco>=3.0.0` 需收紧为 `mujoco>=3.2`（MjSpec）。
- **多次试验口径**：默认 `K=1` 先跑通；启用 `--trials>1` 后，跨试验差异来自人为初值扰动，扰动幅度（±0.02 m/±2°/0.02 rad 等）是工程取值，幅度变化会改变 std 与阶梯类的通过边界，报告必须记录 K 与扰动参数，跨报告对比时要求一致。
- **耗时随 K 线性增长**：K=1 时全套约 572 s 仿真时间，K=3 约 1716 s；快速自检用 `--suite walk`。
- **策略观测契约**：若用户的模型来自 Isaac Gym 且为 50 维（含 swing_clock），现有 48 维 harness 不能直接跑。本方案先按仓库现有 48 维契约实现，`observe()` 的字段顺序集中在 `env.py` 一处，后续换契约只改这一处。
- **MuJoCo 版本漂移**：指标对版本敏感，锁定 `mujoco>=3.2,<4`（MjSpec 需求），报告中记录实际版本。
- **负载口径**：用追加质量体近似"质心附加重量"，惯量由几何位置决定，与实机绑配重不完全等价，报告中注明。
- **延迟口径**：仿真的动作延迟只反映策略对滞后的鲁棒性，不代表实测算力。
- **步态目标周期 0.9 s**：来自部署契约，不是本仓库策略内部信号；对没有该契约的模型，`T*` 只是对照值，报告中注明。
- **热身**：零指令 2 s 若策略无法站立，所有场景会 `invalid`；这是需要如实报告的模型缺陷，不是 harness 错误。实测无策略时静态保持默认姿态会在约 3 s 内前倾跌倒（基座 z 降至 0.09 m），故不能用"静态保持"做热身。
- **跌倒阈值**（30°/0.35 m/0.2 s）为工程口径，后续如与 4.4 节口径冲突，以本节常量为准并记录。

## 11. 工作量与实施顺序（高层）

1. 抽取 `N1Env` 并让 `mjsim.py` 复用它，补观测/步进一致性测试。
2. 记录器 + 指标库 + 指标单测。
3. 场景定义 + runner（含 push/payload/latency 阶梯搜索）。
4. 报告生成（JSON/Markdown）+ CLI。
5. 端到端验证与文档（README 增加评估用法）。

详细实施计划在本文档批准后另行编写（`writing-plans` 流程）。

## 12. 已确认决定与仍需确认的默认值

**已确认**
- 试验数：先 `K=1` 跑通全流程，聚合与 schema 按 n 次设计，之后改 `--trials` 即可启用多次试验。
- conda 环境可编辑安装已改指向本仓库 `D:\Coding\Wiki-GRx-Mujoco`（原指向 E: 克隆），已验证导入路径与 refine 配置可用。

**仍需确认的默认值**
- 目标步态周期默认 0.9 s（可改）。
- 跌倒阈值：姿态 30°、高度 0.35 m、持续 0.2 s。
- 速度追踪的机体坐标系口径（与 Isaac Gym 指令一致）。
- 默认策略路径 `robots/N1/policy/policy_jit_walk_refine.pt`，CLI 可覆盖。