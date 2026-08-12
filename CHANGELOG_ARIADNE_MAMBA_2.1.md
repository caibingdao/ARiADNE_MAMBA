# ARiADNE Mamba 2.1 更新日志

> 更新日期：2026-08-12  
> GitHub 仓库：`caibingdao/ARiADNE_MAMBA`  
> 代码分支：`ariadne_mamba_2.1`  
> 训练分支：`ariadne_mamba_2.1_trained`

## 1. 版本目标

ARiADNE Mamba 2.1 在保留 ARiADNE 当前空间图建模、候选动作空间和离散
SAC 主体的前提下，完成两项相互配套的修改：

1. 将 Mamba 历史 token 从“历史 graph embedding + selected action
   embedding + pose/reward/delta”重定义为一个严格对应完整 transition 的
   9 维 exploration-dynamics token；
2. 在原始 reward 上叠加 Adaptive Local Frontier Completion Reward，鼓励
   机器人在周围仍有较多 frontier 时及时完成局部探索。

本版本没有修改：

- ARiADNE 当前时刻的 graph encoder 和 Attention branch；
- graph construction、node utility 计算和候选节点生成；
- action space；
- 离散 SAC 的 policy/Q/target/temperature 损失公式；
- 原有基础 reward；
- Mamba 的 `d_model`、`d_state`、`d_conv`、`expand` 和因果 padding 行为。

本版本也没有加入 frontier count threshold、density threshold、cluster
删除、persistence rescue、离开局部区域惩罚、backtracking penalty、重复
路径惩罚、turning penalty 或额外 heuristic policy。

## 2. Transition-based Mamba Token

### 2.1 时序定义

每一个历史 token 严格表示：

```text
s_t --执行 a_t--> s_(t+1)
```

在执行动作之前记录：

- 机器人位置 `p_t`；
- 机器人 heading `theta_t`；
- exploration coverage `C_t`；
- 全局 frontier 集合和数量 `F_t`；
- 以 `p_t` 为中心的局部 frontier 集合；
- 上一个已完成动作的世界坐标方向 `alpha_(t-1)`。

执行动作并更新 belief map 后记录：

- 机器人位置 `p_(t+1)`；
- exploration coverage `C_(t+1)`；
- 更新后的全局 frontier 集合和数量 `F_(t+1)`。

最后才计算并保存 transition `t` 的 raw feature。因此不会将 action `t`
错误配到 transition `t-1`，也不会用 action 后 heading 计算当前动作的
egocentric direction。

### 2.2 9 维原始特征

原始 token 定义为：

```text
e_t = [
    d_t / d_max,
    sin(phi_t),
    cos(phi_t),
    sin(delta_alpha_t),
    cos(delta_alpha_t),
    delta_C_t,
    signed_log(delta_F_t),
    F_t_local / F_local_max,
    P_t_local,
]
```

各维含义如下：

| 维度 | 特征 | 数据来源和计算时刻 |
|---:|---|---|
| 0 | `d_t / d_max` | action 前后位置的欧氏距离 |
| 1 | `sin(phi_t)` | 当前动作方向减 action 前 heading |
| 2 | `cos(phi_t)` | 当前动作方向减 action 前 heading |
| 3 | `sin(delta_alpha_t)` | 当前和上一动作世界方向之差 |
| 4 | `cos(delta_alpha_t)` | 当前和上一动作世界方向之差 |
| 5 | `delta_C_t` | `get_exploration_rate()` 的 action 后值减 action 前值 |
| 6 | `signed_log(delta_F_t)` | action 后全局 frontier 数减 action 前数量 |
| 7 | `F_t_local / F_local_max` | action 前、以 `p_t` 为圆心的局部 frontier 数 |
| 8 | `P_t_local` | action 前局部 frontier 在 action 后的存留比例 |

角度统一通过 `atan2(sin(angle), cos(angle))` wrap 到 `[-pi, pi]`，并以
sin/cos 形式进入网络，避免 `-pi/pi` 周期跳变。episode 第一个 transition
没有上一动作方向时令 `delta_alpha_t = 0`，因此对应输入为 `[0, 1]`，不会
产生 NaN。

全局 frontier 变化继续使用 signed-log normalization：

```text
sign(delta_F_t) * log(1 + abs(delta_F_t))
------------------------------------------
             log(1 + F_s)
```

默认 `F_s = 360`。

### 2.3 Token projection 和 Mamba

`HistoryStateEncoder` 现在只执行轻量投影：

```text
[B, L, 9]
  -> LayerNorm(9)
  -> Linear(9, 128)
  -> SiLU
  -> Linear(128, 128)
  -> LayerNorm(128)
  -> [B, L, 128]
  -> MambaTemporalEncoder
  -> [B, 128]
```

历史不足 `TEMPORAL_SEQUENCE_LENGTH` 时继续左侧 padding。padding raw
feature 和 projected token 均为 0，Mamba 根据 padding mask 只处理有效的
后缀；全 padding 行输出零向量。

## 3. 历史数据和计算路径调整

### 3.1 Replay buffer

`TrajectoryStep` 仍保存 SAC 当前/下一 graph observation、action、reward 和
done，但 Mamba 专用历史字段收敛为单个 `temporal_feature: [9]`。

`HistorySequenceBatch` 现在仅包含：

- `raw_features: [B, L, 9]`；
- `padding_mask: [B, L]`；
- episode id；
- decision step。

current history 严格包含 transition `[0, ..., t-1]`，next history 严格包含
`[0, ..., t]`。union-history collate 仍通过一个 `L+1` 窗口生成相邻 view，
但不再搬运历史 graph tensors。

### 3.2 删除的历史 graph 重编码

learner 不再为每个历史时刻重新调用完整 ARiADNE graph encoder，也不再
执行：

- history graph masked mean pooling；
- selected-action node embedding；
- history graph batching；
- padded-history graph skipping；
- dynamic history-node trimming；
- history graph gradient checkpointing。

这些优化只服务于已经删除的历史 graph 重编码，因此其配置项、profiling
参数和专用测试一并移除。当前时刻的 ARiADNE graph encoder 完全保留。

### 3.3 Rollout history cache

在线 rollout cache 不再保存 graph embedding 和 action feature。每一步只
保存：

- 9D raw transition feature；
- 已投影的 128D token；
- episode、policy version 和连续 transition id 元数据。

cache 仍在 episode、policy version、transition 顺序、device、dtype 或维度
不匹配时立即失效，避免跨 episode 或跨策略复用历史。

## 4. Local Frontier Persistence

### 4.1 Local frontier 集合

复用现有 `get_frontier_in_map()` 的完整检测结果，以 action 前位置 `p_t`
为圆心，取距离不超过 `LOCAL_FRONTIER_RADIUS` 的所有 frontier。

这里没有额外 minimum count、density 或 cluster-size 筛选，小 frontier
不会因本功能而被删除。

### 4.2 Persistence matching

需要回答的是“action 前附近的 frontier 在 action 后还剩多少”，而不是
比较两个随机器人移动的局部窗口。

实现采用小容差的一对一坐标匹配：

1. 计算 action 前局部 frontier 与 action 后全局 frontier 的两两欧氏距离；
2. 保留距离不超过 `FRONTIER_MATCH_TOLERANCE` 的候选对；
3. 按距离从近到远执行 greedy one-to-one matching；
4. 一个 action 后 frontier 最多匹配一个 action 前 frontier；
5. `P_t_local = matched_count / F_t_local`，并裁剪到 `[0, 1]`。

当 action 前没有局部 frontier 时，`P_t_local = 0`。

## 5. Adaptive Local Frontier Completion Reward

局部权重为：

```text
lambda_t = lambda_min
         + (lambda_max - lambda_min)
         * F_t_local / (F_t_local + F_0)
```

局部 completion 为：

```text
G_t_local = 1 - P_t_local
```

最终 reward 为：

```text
r_t = r_t_base + lambda_t * (1 - P_t_local)
```

当 `F_t_local == 0` 时显式 gate：

```text
local_completion_reward = 0
local_completion = 0
```

因此不会因为 `P_t_local = 0` 而错误获得 completion bonus。原始
`Env.calculate_reward()` 和探索完成时的 `+20` 保持不变。

## 6. 新增和调整的参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `RUN_FOLDER_NAME` | `ariadne1_mamba_v2` | v2 独立模型、日志和 GIF 目录 |
| `TEMPORAL_SEQUENCE_LENGTH` | `16` | Mamba 历史 transition 数 |
| `TEMPORAL_TOKEN_DIM` | `128` | projected token 和 Mamba 宽度 |
| `TEMPORAL_RAW_FEATURE_DIM` | `9` | raw transition feature 维度 |
| `TEMPORAL_TOKEN_VERSION` | `transition_v2_9d` | checkpoint schema 标识 |
| `TEMPORAL_DISTANCE_MAX` | `2*sqrt(2)*NODE_RESOLUTION` | 一步位移归一化尺度，当前约 11.314 m |
| `DELTA_FRONTIER_SCALE` | `360.0` | signed-log frontier normalization scale |
| `LOCAL_FRONTIER_RADIUS` | `UTILITY_RANGE` | action 前局部 frontier 半径，当前 12.8 m |
| `F_LOC_MAX` | `SENSOR_RANGE*3.14//FRONTIER_CELL_SIZE` | 局部 frontier 数归一化尺度，当前 62 |
| `FRONTIER_MATCH_TOLERANCE` | `FRONTIER_CELL_SIZE` | persistence 坐标匹配容差，当前 0.8 m |
| `LFC_LAMBDA_MIN` | `0.0` | 最小局部奖励权重 |
| `LFC_LAMBDA_MAX` | `1.0` | 最大奖励权重 |
| `LFC_FRONTIER_F0` | `F_LOC_MAX/2` | 动态权重半饱和尺度，当前 31 |

`ariadne_mamba_2.1` 默认 `LOAD_MODEL=False`，用于从头开始新实验。
`ariadne_mamba_2.1_trained` 在附带 checkpoint 的额外提交中将其设为
`True`，用于直接恢复训练。

## 7. Checkpoint 兼容性

旧历史 token 的第一层输入宽度和语义均与 9D token 不同，因此不进行
reshape、partial load 或 silent ignore。

新 checkpoint 的 `mamba_config` 增加：

```text
raw_feature_dim = 9
token_version = transition_v2_9d
```

加载旧 1.1 checkpoint 时会明确报告 `Mamba checkpoint configuration
mismatch`。代码分支使用新实验目录且默认不加载模型，不会覆盖旧实验。

## 8. TensorBoard 和 profiling

每个 summary window 新增以下 TensorBoard 标量：

- `mean_local_frontier_count`；
- `mean_local_frontier_persistence`；
- `mean_local_frontier_completion`；
- `mean_local_completion_reward`；
- `mean_delta_coverage`；
- `mean_delta_frontier`；
- `mean_step_distance`；
- `mean_abs_action_turn_angle`；
- `lambda_local_reward`。

learner benchmark 删除已经失效的 history graph batch/trim/checkpoint 参数，
并将 `history_graph_encode_ms` 替换为
`history_token_projection_ms`。

## 9. 测试和验证

新增或迁移的测试覆盖：

- raw `[B, L, 9]`、projected `[B, L, 128]` 和 Mamba `[B, 128]` shape；
- 0°、90°、-90° 和接近 `+/-pi` 的 angle wrap；
- 人工 3-step trajectory 的距离、方向、coverage/frontier delta 和 history
  index 对齐；
- `{A, B, C, D}` 中 `{B, D}` 存留时 `P=0.5`；
- persistence tolerance 和 one-to-one matching；
- 无 local frontier reward gate；
- 全部消除、基本未消除和动态 lambda 边界；
- current/next history shift 和 episode boundary；
- union-history shared storage；
- 左 padding 与全 padding；
- rollout cache 生命周期及直接投影等价性；
- 旧 checkpoint schema 明确拒绝；
- BF16 SAC smoke test；
- CUDA + 官方 Mamba 的真实短 rollout。

最终验证结果：

```text
44 passed, 6 subtests passed
python -m py_compile: passed
git diff --check: passed
```

## 10. 分支内容

### `ariadne_mamba_2.1`

- 包含全部 2.1 源码、测试和本 CHANGELOG；
- 不包含 checkpoint、TensorBoard event、GIF 或训练日志；
- `LOAD_MODEL=False`，默认从头训练。

### `ariadne_mamba_2.1_trained`

- 从 `ariadne_mamba_2.1` 的同一代码提交分出；
- 额外包含经过严格加载和有限值检查的 v2 checkpoint；
- `LOAD_MODEL=True`，默认从 checkpoint 续训；
- 不提交 GIF、临时 PNG、Ray 日志或 TensorBoard event 文件。

本次 trained 快照信息：

- checkpoint episode：`17632`；
- checkpoint schema：`transition_v2_9d`；
- checkpoint 大小：`71401229` bytes；
- SHA-256：`88a175b1710da6bf1defeba6f0e2a4deaa261c049a35c3cecf6f3218109caba7`；
- policy、双 Q 网络和双 target Q 网络均通过严格 state-dict 加载；
- checkpoint 内 `17723429` 个张量元素检查无 NaN/Inf。
