[English](README.en.md) | 简体中文

# Wiki-GRx-Mujoco

本仓库提供了基于 Mujoco 的 Fourier N1 机器人的 RL 策略验证和可视化的代码实现。

> [!NOTE]
> 由于 Mujoco 的版本更新，其 python 开发方式变更较多，因此，不可能做到所有版本都兼容。
> 本仓库主要基于最新的 Mujoco 3.x.x 版本进行开发和测试。

### 相关资源

* Mujoco: https://mujoco.org/
* pytorch: https://pytorch.org/

### 安装指南

1. 安装 Ubuntu 20.04 / Ubuntu 22.04 系统

2. Conda环境配置
   ```
   # 安装Miniconda
   cd ~/Downloads
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh

   # 创建训练环境
   conda create -n wiki-grx-mujoco python=3.11 -y
   conda activate wiki-grx-mujoco
   ```

3. 依赖库安装
   ```
   pip install -e .
   ```

### 使用说明

1. 启动仿真
   ```
   python main.py --robot=N1
   ```

2. 模型效果评估

   在无界面的 MuJoCo 中跑固定场景套件，输出可复现的量化报告：
   ```
   python -m wiki_grx_mujoco.evaluation --robot N1 --policy <策略.pt> \
       --suite all --trials 1 --seed 0 --target-gait-period 0.9
   ```

   参数：`--suite` 可选 `walk,push,payload,latency` 的子集（`all` 为四场景全跑）；
   `--out` 缺省为 `eval_results/<UTC 时间戳>`。输出目录包含：

   * `raw/`：每个场景每次试验的完整轨迹（`.npz`）
   * `metrics.json`：机器可读结果（含策略 SHA256、包路径、依赖版本、Git commit、起止时间）
   * `report.md`：中文 Markdown 报告（表头中文，含各项指标均值 ± 标准差）

   `sim_to_real` 与 `tuning_efficiency` 目前恒为 `not_collected`——前者需要真机实测，
   后者需要多轮调参对比，均不在本评测流程范围内。

   启动前校验失败时退出码为 2 且不会创建输出目录：未知机器人、策略文件缺失、
   策略不是可加载的 TorchScript、输出目录不可写；若 `wiki_grx_mujoco` 不是从本仓库
   `src/` 加载（例如误用了其他克隆），同样以 2 退出并给出中文错误。

---

感谢您对傅利叶智能 N1 机器人项目的关注！
希望本资源能为您的机器人开发提供有力支持！