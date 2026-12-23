# 数据与执行契约

[项目概览](../README.md) · [架构与模块职责](architecture.md) · [首个任务与验收用例](mvp.md) · [v2 契约与兼容适配器](contracts_v2.md)

本页定义首版字段、枚举和时间边界。调度顺序见[一轮决策](architecture.md#一轮决策)。所有示例均为设计样例。

## TaskConfig

下例给出全部必填键与首组默认值。跨模块字段以本页为准，使用场景见[示例参数](mvp.md#示例参数)。时间均为整数毫秒，后缀为 `_ms`。各时长和次数均为正整数。三个键为互异非空字符串。颜色 Color 仅取 `red`、`blue`。对齐区间满足 `0 <= align_min <= align_max <= 1`，含两端。回放结束策略见[回放时间轴](#回放时间轴)。

```json
{
  "target_color": "blue",
  "move_left_key": "A",
  "move_right_key": "D",
  "interact_key": "E",
  "align_min": 0.45,
  "align_max": 0.55,
  "obs_stale_timeout_ms": 200,
  "target_lost_timeout_ms": 2000,
  "confirm_timeout_ms": 1000,
  "max_interact_attempts": 2,
  "total_timeout_ms": 15000,
  "interact_tap_hold_ms": 50,
  "eof_policy": "stop_on_eof"
}
```

## 帧与观测

字段默认必填，`?` 表示值可为 null。帧号与时间戳为非负整数。算法或游戏扩展只放在可选的 `meta` 对象中，不参与首版判定。

| 模型 | 字段与约束 |
| --- | --- |
| FramePacket | `frame_id`、`captured_at_ms`、`source`（replay 或 live）、`image`（游戏客户区像素矩阵） |
| DoorDetection | `color: Color`、`center_x: float`（画面左端 0，右端 1）。可选 `bbox` 为归一化左、上、右、下四个数，`confidence` 为 0 到 1 的数 |
| Observation | 沿用帧号、采集时间与来源。另含 `perception_status: ok/failed`、`perception_error: str?`、`doors: list[DoorDetection]`、`interact_prompt_visible: bool`、`opened_doors: list[Color]`（无重复） |

视觉不读取 goal。每帧重新构造列表，门框消失仍可识别开门颜色。`ok` 时错误为空，空 doors 表示确实未见门。`failed` 时给出非空错误串，清空两列表并置提示为 false。视觉先自行去重，入口按下列顺序复核 ok 帧：

1. 任一 center_x 非有限或超出 [0, 1]，降级为 failed，记 `INVALID_COORDINATE`。
2. 同色门仍有两条及以上，降级为 failed，记 `DUPLICATE_DOOR_COLOR`。不按置信度或框大小挑选。

## 进度与结果

TaskProgress 由调度器初始化和更新。每次新任务重新建表。

| 字段 | 类型与初值 |
| --- | --- |
| `started_at_ms` | int，任务原点 0 |
| `last_processed_frame_id`、`last_valid_captured_at_ms` | int?，均为空，首个合法帧无需与空值比较 |
| `interact_attempts`、`aborted_tap_count` | int，均为 0，分别统计完整点按与过期中断的点按 |
| `last_interact_frame_id`、`last_interact_submitted_at_ms`、`last_interact_completed_at_ms` | int?，均为空，只保存最近完整点按的触发帧号、提交时间与成功松键时间 |
| `waiting_confirm` | bool，初值 false，暂停不撤销已提交的确认窗口 |
| `target_lost_elapsed_ms`、`target_lost_anchor_ms` | int 初值 0、int? 初值为空，分别为累计丢失时间和最近有效缺失帧的采集时间 |
| `phase` | 初值 INIT，可取 MOVING、WAITING_PROMPT、WAITING_CONFIRM、RETRY_PENDING、TARGET_LOST_WAIT、PAUSED_STALE、PAUSED_PERCEPTION_FAILED、TERMINATED |

- ActionIntent 取 `MOVE_LEFT`、`MOVE_RIGHT`、`WAIT`、`INTERACT`。空值表示本轮未提出动作。
- TerminalSignal 仅有 `SUCCESS(DOOR_OPENED)` 和 `FAILED(TARGET_LOST_TIMEOUT)`，未命中为空。
- TaskOutcome 含 `status` 和 `reason`。RUNNING 对应 null，SUCCESS 对应 DOOR_OPENED，CANCELLED 对应 USER_CANCELLED 或 EMERGENCY_STOP。FAILED 对应 TARGET_LOST_TIMEOUT、CONFIRM_TIMEOUT、TOTAL_TIMEOUT、WINDOW_FOCUS_LOST、EXECUTOR_ERROR、REPLAY_EOF 或 TIMELINE_INVALID。

## 回放时间轴

调度时钟 `clock_ms` 从 0 单调非减，实时取单调时钟相对值。回放 JSONL 每行一个 ReplayEvent，共有 `at_ms`（到达时间）与 `event_type`。若 at_ms 倒退，立即以 FAILED(TIMELINE_INVALID) 结束。采集时间与到达时间共用原点，`frame_age_ms = clock_ms - latest_obs.captured_at_ms`。

| event_type | 附加字段和处理 |
| --- | --- |
| observation | `observation` 为完整 Observation，来源 replay。按下述规则装载 |
| clock_tick | 无附加字段，仅推进时钟并检查保护与超时 |
| control | `action` 取 cancel、focus_lost、emergency_stop，分别取消 USER_CANCELLED、失败 WINDOW_FOCUS_LOST、取消 EMERGENCY_STOP。另可用 inject_executor_fault，此时必须带 `fault_point` |

故障点 on_press、on_release、on_tap_press、on_tap_release 分别作用于下一次方向键按下、方向键松开、交互键按下、交互键松开。命中一次即抛异常并撤销注入，补偿操作仍可执行。

帧号与 last_processed_frame_id 相等时沿用原观测和采集时间，更小时记 `OUT_OF_ORDER_FRAME` 并丢弃。更大帧号若采集时间超过 clock_ms 或早于 last_valid_captured_at_ms，分别记 TIMELINE_INVALID 或 CAPTURED_AT_REGRESSION，丢弃且不更新水位。上述情况均按无新帧推进。其余新帧通过入口复核后整帧替换 latest_obs，包括降级帧。消费指同步更新两个水位。即使确认超时要提前返回，也须先消费当轮合法新帧。重复同一帧号不得触发重试。

### 截止点与同刻顺序

任意相邻事件之间（含启动到首条事件），在开区间 `(prev_clock_ms, next_at_ms)` 内每次取最近尚未处理的截止点，合成一次 clock_tick，执行后重算，终态立即停止。同刻截止点合并。目标丢失只按有效采样累计，不合成时钟事件。

| 截止点 | 处于生效状态时的时刻 |
| --- | --- |
| total | started_at_ms + total_timeout_ms |
| confirm | waiting_confirm 时为 last_interact_completed_at_ms + confirm_timeout_ms |
| obs_stale | 有观测且该帧尚未过期时为 latest_obs.captured_at_ms + obs_stale_timeout_ms |

恰好等于 next_at_ms 时不提前插入 tick。同刻先判总超时，再处理控制，随后装载观测、检查确认、检查帧龄。约定同刻最多一条观测，clock_tick 合并，多个控制按行序执行至终止。新鲜有效新帧可在确认截止点成功，也可覆盖恰好过期的旧帧。重复帧或空 tick 无此效果。确认超时提前返回时，同刻已到期的过期保护仍独立执行。

回放用虚拟时间模拟点按，松键到期也须按时处理。保持期间照常检查终止和过期，缓存最新合法观测，禁止并行入树。已有缓存时，后续帧需与缓存的帧号、采集时间比较，防止旧帧覆盖缓存。缓存参与帧龄检查，暂不更新已消费水位。同刻先检查保护再完成松键，随后按新帧流程消费缓存，确认仍要求采集时间严格晚于松键。若保护中断点按，消费并清空缓存，恢复必须等待更新的帧。不得通过休眠或直接跳时跳过控制事件。

EOF 是文件结束，无事件行。最后一行触发的点按先模拟至完成或中断。未终结时 `stop_on_eof` 停树、释键并记 FAILED(REPLAY_EOF)。`advance_to_timeout` 依次推进到最近生效截止点直至终态。

### 时间边界

| 判定 | 规则 |
| --- | --- |
| 新鲜 | `0 <= frame_age_ms < obs_stale_timeout_ms`，等于上限即过期 |
| 可交互 | 未等待确认，目标可见、对齐、有提示，且目标颜色不在 opened_doors 中 |
| 有效确认 | waiting_confirm 为真，新鲜有效新帧的帧号大于 last_interact_frame_id，目标颜色出现在 opened_doors 中。令 t 为 last_interact_completed_at_ms，要求 `t < captured_at_ms <= clock_ms <= t + confirm_timeout_ms` |
| 目标丢失 | 非确认期仅累加相邻有效缺失采样的采集时间差。过期或识别失败清锚保留累计，恢复缺失只重设锚点，恢复可见清零。累计达到 target_lost_timeout_ms 时由树报告失败，预存开门信号按[分支保护规则](architecture.md#行为树如何切换动作)等待 |
| 总时限 | `clock_ms - started_at_ms >= total_timeout_ms` 即终止，暂停不延长 |

### ReplayEvent

```jsonl
{"at_ms":0,"event_type":"observation","observation":{"frame_id":1,"captured_at_ms":0,"source":"replay","perception_status":"ok","perception_error":null,"doors":[{"color":"red","center_x":0.15},{"color":"blue","center_x":0.82}],"interact_prompt_visible":false,"opened_doors":[]}}
{"at_ms":100,"event_type":"clock_tick"}
{"at_ms":150,"event_type":"control","action":"cancel"}
```

### Stage2Annotation

每张截图一个 JSON 对象，下表为封闭字段表，全部必填。真值只用于评分，不传给视觉模块。

| 字段 | JSON 类型与约束 |
| --- | --- |
| `frame_id`、`captured_at_ms` | 非负整数，帧号唯一，采集时间单调非减 |
| `image_path` | 非空字符串，相对于标注文件的截图路径 |
| `doors` | 对象数组，每项只含 color 和 center_x，沿用 DoorDetection 范围，每色最多一项 |
| `interact_prompt_visible` | 布尔值 |
| `opened_doors` | Color 字符串数组，无重复，按集合比较 |

```json
{
  "frame_id": 1, "captured_at_ms": 0, "image_path": "frames/001.png",
  "doors": [{"color":"red","center_x":0.15},{"color":"blue","center_x":0.82}],
  "interact_prompt_visible": false, "opened_doors": []
}
```

## 执行与日志

ExecutorGuardState 取 ARMED、PAUSED_STALE、DISARMED_TERMINAL。仅 ARMED 且会话与代次匹配才允许业务输入。先释放 `held_keys - desired` 再按下 `desired - held_keys`，WAIT 的 desired 为空。点按先清方向键，按下和松开分别短暂加锁，保持期无锁可中断。进入暂停或终止态时递增 guard_epoch 并立即补偿释键。只有当前保护路径可绕过业务授权释键，旧回调不得操作新会话。暂停可由新鲜有效新帧在安全检查通过后解除，终止不可恢复，详见[交互提交](architecture.md#交互提交)。

KeyEvent 含 `at_ms: int`、`key: str`、`type: KEY_DOWN/KEY_UP`、`ok: bool`。按调用顺序记录，包括失败和补偿。仅成功事件改变持键集合，无法确认释放的键列入 residual_keys。

### TickLogRecord

下例字段均必填。task_id 为字符串，session_id、guard_epoch、时钟、计数为整数。无观测时帧号、帧龄、提示和开门列表可空，无目标时 target_x 为空。未入树时 branch 和 action_intent 为空，分支号为 1 至 6。warnings 为字符串列表，含入口告警、识别错误、暂停或丢弃原因。键集合序列化为字符串数组。

```json
{
  "task_id":"demo","session_id":1,"guard_epoch":0,"clock_ms":0,
  "frame_id":1,"frame_age_ms":0,"target_x":0.82,
  "interact_prompt_visible":false,"opened_doors":[],"branch":6,
  "phase":"MOVING","guard_state":"ARMED","action_intent":"MOVE_RIGHT",
  "key_events":[{"at_ms":0,"key":"D","type":"KEY_DOWN","ok":true}],
  "held_keys":["D"],"interact_attempts":0,"aborted_tap_count":0,
  "outcome_status":"RUNNING","reason":null,"warnings":[]
}
```

### RunSummary

每次结束保存任务与会话标识、总耗时、两项计数、终态与原因、残留键，类型沿用逐轮记录。示例对应上方取消回放。

```json
{
  "task_id":"demo","session_id":1,"duration_ms":150,
  "interact_attempts":0,"aborted_tap_count":0,
  "outcome_status":"CANCELLED","reason":"USER_CANCELLED","residual_keys":[]
}
```
