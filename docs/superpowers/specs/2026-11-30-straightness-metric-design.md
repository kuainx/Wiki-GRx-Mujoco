# 直行偏差（straightness）指标设计

## 意图

现有评估只有“横向速度 MAE”和“航向误差”两个按步平均的代理量，答不了“让它直着走 3 m，最后偏出多少”。本指标补上这个累计量：在 `cmd=(vx>0, 0, 0)` 的直行段上，测轨迹相对参考直线的横向偏离，并把“真转向”和“步态摆动”分开报。

## 口径

- **参考系**：段起点（跳过 2 s 后的第一个采样）的位置与航向。航向取该点前后共 0.2 s 的 yaw 均值，避免单帧落在摆动峰值。
- **轨迹**：直接取 `qpos` 世界坐标 `(x, y)`，不对速度积分（无累计误差）；按 0.5 s（约一个步态周期）滑动平均后再算偏差，滤掉步频侧摆。
- **投影**：`forward = Δ·h0`、`lateral = Δ×h0`，`h0` 为参考方向的单位向量。
- **适用范围**：只算 `cmd` 的 vy、wz 都为 0 且 vx>0 的段；其余段跳过。

## 输出字段

| 字段 | 定义 |
| --- | --- |
| `cross_track_rms_m` | 平滑轨迹横向偏差的 RMS |
| `cross_track_max_m` | 平滑轨迹横向偏差绝对值峰值 |
| `cross_track_final_m` | 段末横向偏移（取原始轨迹，避免平滑窗口在端点造成的偏差） |
| `drift_per_meter` | `|cross_track_final| / forward_distance` |
| `path_angle_deg` | `atan2(cross_track_final, forward_distance)` |
| `heading_mean_deg` | 窗口内 yaw 相对参考航向的均值（真转向） |
| `heading_std_deg` | 同上标准差（步态摆动） |
| `distance_m` | 段内前进距离 |

## 边界

- 前进距离 < 0.5 m → `status="insufficient_data"`，数值字段为 `None`。
- 非有限输入 → `ValueError`（与其它指标一致，不静默出 NaN）。
- 每段独立计算，trial 内多段取均值后跨 trial 聚合（沿用 `aggregate`）。

## 测试

合成 `Recording`：直线 → 各偏差≈0；固定侧移 0.2 m → RMS≈0.2；±0.05 m、1 Hz 正弦侧摆 → 平滑后 RMS < 0.02；恒定角速度转弯 → `heading_mean_deg` 与 `path_angle_deg` 同号且非零；距离不足 → insufficient；含 NaN → `ValueError`。