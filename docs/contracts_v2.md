# v2 数据契约与 v1 兼容适配器

[原有契约](contracts.md) · [架构与模块职责](architecture.md)

Phase 1A 在 `yukivla.contracts_v2` 中定义数据与协议。现有回放、行为树、执行器、看门狗及实机循环继续使用 v1。

## 读写和版本

所有 v2 数据类均为冻结、带槽的值对象。构造时 `schema_version` 是默认值为整数 2 的关键字参数。
`to_dict()` 与 `to_json()` 输出完整字段。用对应类型的 `from_dict()` 或 `from_json()` 读取。
每层 v2 对象都必须显式携带版本，包括动作块中的步骤和点按。复用的 v1 `KeyEvent` 保持原四字段格式。
可空字段也必须出现，无值写 null。缺项、多项、错误版本（包括 2.0）、重复 JSON 键、非有限数均拒绝。
布尔值不能代替整数。序列在内存中为元组，在 JSON 中为数组。元数据、信号与证据只接受 JSON 数据，构造时递归复制并冻结。

## 任务、时限和授权

`TaskSpec` 继承 `DeadlineBudget` 的四个正整数毫秒预算。任务另含指令、键集合与互斥组、确认/总时限、默认点按时长、尝试上限、目标丢失时限与 EOF 策略。

| 预算 | 截止点 | 限制对象 |
| --- | --- | --- |
| observation_timeout_ms | observation_deadline | 当前观测从采集起的新鲜期 |
| decision_timeout_ms | decision_deadline | 本次决策基于原始帧的授权期 |
| action_timeout_ms | action_deadline | 已发动作块及步骤的有效期 |
| inference_timeout_ms | inference_deadline | 单次推理从开始起的等待期 |

预算是时长，`valid_until_ms` 是同一单调时钟上的绝对截止点，到点即过期。新帧只更新观测新鲜期，不能延长旧决策、动作或推理的授权。
例如源帧在 100 ms 采集，步骤在 180 ms 过期，即使 160 ms 又有新帧，也不能在 160 ms 启动需 50 ms 的旧点按。
实际超时、锁内重验和按键提交属于 Phase 1B。

`DecisionToken` 绑定会话、保护代次、决策号、源帧号、采集时刻和策略代次，均为非负整数。
`is_authorized(session_id, guard_epoch, policy_generation)` 核对当前授权。
`is_newer_than(previous)` 仅在同会话、同保护代次且 `(policy_generation, decision_id)` 字典序严格大于前值时成立（策略代次递增时允许新策略重置 `decision_id`）。迟到的旧结果不能覆盖新结果。

## 场景和动作

`DetectedEntity` 的中心、置信度和边界框均使用 [0, 1] 有限数。边界框按左、上、右、下排列。
`SceneObservation` 将实体、交互提示可见性、提示字符串序列和信号对象分开。
ok 帧的错误必须为 null。failed 帧要求非空错误，实体、提示和信号均为空，交互提示不可见。

`ActionSpec` 表示一组持续按键与依次执行的 `KeyTapSpec`。单步内禁止重复点按同一按键，且 `release_held_first=False` 时禁止同一键既在 `hold_keys` 又在 `taps`。构造后调用 `validate_action_against_task` 或 `validate_chunk_against_task` 检查白名单和互斥组。
每组至多同时按一个键。点按默认与持续键一起检查，`release_held_first=True` 要求点按前先释放持续键。
`ActionChunk` 至少含一步，步骤及点按的 action_id 在块内唯一。每步截止点须晚于源帧采集、单调非减且不晚于块截止点。
`max_commit_steps` 是正整数上限，默认 2，最多提交剩余步数和上限中的较小值。过期步骤不补执行。

## 策略和验证

`Policy.decide(PolicyInput)` 接收任务、指令、帧历史元数据、可选的图像历史 `frames`（供纯视觉 VLA 使用）、可选的结构化 `observation`（供 BT/YOLO 策略使用）与进度快照；`frames` 与 `observation` 至少提供其一，且 `frames` 须按帧号和采集时刻单调非减。
调用方只传策略可见的信息，不能把标签、验证答案或目标真值藏进自由格式字段。兼容任务中的旧门配置仅供适配，不能直接作为语言模型特征。
`PolicyOutput` 可提议动作块、请求停止、报告原因与置信度。停止请求不等价于成功（并大小写不敏感地拦截 `SUCCESS` / `VERIFIED_SUCCESS`）。

`TaskVerifier.verify(VerificationInput)` 接收任务、当前时钟 `clock_ms`、原始帧 `frame` 与/或 `observation` 以及因果上下文 `context`，独立返回 `VerificationResult`。
状态为 PENDING、VERIFIED_SUCCESS、VERIFIED_FAILURE 或 INVALID_EVIDENCE。
原生 v2 日志和汇总的 SUCCESS 必须有 VERIFIED_SUCCESS、验证帧号、时刻和非空证据。
具体任务验证器需检查交互前未完成、交互完整结束、随后新帧出现目标专属证据。Phase 1A 只校验证据结构。

## 日志与显式转换

`TickLogRecordV2` 记录任务、策略、模型、指令与会话来源，按位置配对的源帧及采集时刻，推理区间、决策和块步骤，提议、接受或拒绝，按键请求、实际事件、持续键、不确定键，验证证据、结果与告警。
`RunSummaryV2` 保存来源、耗时、尝试和中断次数、终态、残留键、不确定键及验证结果。

通过 `yukivla.compat_v1` 显式转换，旧 JSON 先交给原解析器。下表中的逆转换用于恢复由适配器导入的记录。

| 正向 / 逆向 | 映射 |
| --- | --- |
| task_config_to_v2 / task_spec_to_v1 | 左、右、交互顺序固定，左右互斥。四个预算分别初始化为旧观测时限，instruction_id 沿用 task_id。颜色与对齐区间保存在 legacy_door 中。无法还原的约束拒绝降级。 |
| observation_to_v2 / observation_to_v1 | door:red 和 door:blue 保留检测详情，interact 表示交互提示，signals.opened_doors 保存已开门颜色。失败帧保留原错误。 |
| intent_to_action_spec / action_spec_to_intent | 移动持续按键，WAIT 清空，INTERACT 先释放再按配置时长点按。 |
| tick_record_to_v2 / tick_record_to_v1 | 采集时刻由时钟减帧龄恢复，提议截止点按旧观测时限推算。旧分支、阶段等保存在 legacy_fields。 |
| run_summary_to_v2 / run_summary_to_v1 | 保留旧终态及计数，legacy_v1 为真。 |

旧日志缺少推理区间、决策号、块号及独立接受记录，对应字段留空。原始按键事件照录，不从意图推断执行成功。旧版没有单独的不确定键集合，导入为空。
带 legacy_fields 的逐轮记录及 legacy_v1 汇总可保留历史 SUCCESS(DOOR_OPENED)，verifier_result 必须为空。评估独立验证成功率时应排除这些导入记录。

