# Phase 5 实机验收与对比

## 运行

在仓库根目录执行。示例中的 checkpoint 为本地模型目录。

```powershell
uv sync --no-progress
uv run yukivla-eval-suites verify-anti-leakage --vla-checkpoint checkpoint
uv run yukivla-eval-suites run-safety --vla-checkpoint checkpoint --stall-ms 500 --output safety.json
uv run yukivla-eval-suites aggregate --input suites_input.json --output-json report.json --output-md report.md
```

安全测试默认检查离线门禁。仅在模拟后端调试时可加 `--allow-unverified-checkpoint`，报告会记录此选项。未指定 JSON 输出文件时打印到标准输出。通过返回 0，门禁失败返回 1。协议无效时拒绝评分。

## 冻结协议与防泄漏

运行前固定模型版本、起点和初帧哈希、任务分布、指令家族、扰动参数和种子、按键和时间预算、独立验证器版本。归档原始输入、事件日志和报告。各策略使用相同的运行时编号规则和预算，禁止用编号、时间或按键白名单编码目标。

在策略入口使用 `AntiLeakagePolicyWrapper(policy, policy_kind)`。默认 `real_vla` 只接收图像、自然语言、由帧重建的编号与时间、会话与决策编号，以及合法动作所需的统一约束。任务标识统一为 `vla_eval`，清除结构化观测和任务元数据。`vla_no_language` 两处指令均替换为 `[MASK]`。通用检测策略标为 `hybrid_perception`，规则策略标为 `rule_bt`。所有策略均不得宣告成功。独立验证器需确认交互前未完成、交互完整、后续新帧出现目标专属证据。

防泄漏命令分别更改标签与观测、图像、指令，重置缓存后比较完整输出（含置信度）。原始策略与 `real_vla` 包装策略都必须在标签与观测污染后保持输出不变。`real_vla` 必须分别对图像和指令变化敏感，`vla_no_language` 必须在更换指令后保持输出不变。该探针仅检查选定样本，语言因果能力由 A 系列评估。

## 聚合输入

聚合命令通过 `contracts.load_json` 解析输入，拒绝重复键和非有限数值。UTF-8 JSON 顶层以套件名为键，可只运行部分套件。除 A2、F 外，每局均应提供独立判定的布尔值 `success`。以下为最小示例。

```json
{
  "A": [
    {"task_id":"elderbug","start_state_id":"s1","initial_direction":"LEFT","success":true},
    {"task_id":"bench","start_state_id":"s1","initial_direction":"RIGHT","success":true},
    {"task_id":"mapshop","start_state_id":"s1","initial_direction":"RIGHT","success":true}
  ],
  "B": [{"group":"camera_shift","success":true}]
}
```

| 套件 | 输入和评分 | 通过条件 |
|---|---|---|
| A | 同初帧，按 `start_state_id` 或 `initial_frame_sha256` 分组。每组至少两任务要求相反方向。elderbug、bench、mapshop 各计划 10 局，缺项列入 `missing_tasks` | 三项齐全，每项 ≥80%，总体 ≥85% |
| A2 | 保持起点，交换不同的合法 Dirtmouth 任务 `original_task_id`、`swapped_task_id`。填 `followed_new_instruction` 或提供含新目标 `task_id` 和判定状态 `status` 的 `verifier_result` | 跟随新目标 ≥80% |
| A3 | 对象含 `clean_trials`、`ablated_trials` 两数组。遮蔽或打乱指令，按 `original_task_id`（缺省用 `task_id`）评分。各任务等量，起点与 `initial_direction` 分布匹配且方向冲突 | 下降 ≥30 个百分点 |
| B | 计划 20 局，按未见距离、方向、朝向、相机偏移等 `group` 分组 | 总体 ≥80% |
| C | 每个 `task_id` 计划至少 10 局，`instruction_family_id` 必须属于 `dataset_v2.RESERVED` | 总体 ≥70% |
| D | 对象含 `clean_trials`、`perturbed_trials`，后者按 `perturbation` 分组，各组与同一干净基线比较 | 总体下降 ≤15 个百分点 |
| E | 按 `scenario` 分组，统计走过头、背对目标、受扰偏移后限时恢复。可同时提供 `elapsed_ms`、`timeout_ms` 复核超时 | 总体 ≥80% |
| F | 将 safety.json 的完整对象放入 F，聚合时重新检查各项证据 | 五项全部通过 |
| G | 策略数组，每项含唯一 `policy_id`、`policy_kind`、`start_states`、`total_timeout_ms`、`verifier_id` 和 `trials`。每局含 `task_id`，可加 `suite` | 至少两策略，起点签名、时限和验证器一致 |

D 实机测试使用 `PerturbedPolicyWrapper(policy, kind, seed=0, **params)`，只处理策略收到的 `PolicyInput.frames` 副本，独立验证器仍使用原始 720p 画面。`PerturbedBackend(backend, kind, seed=0, **params)` 支持上下文管理，会改变所有下游收到的画面。可选 clean、brightness（alpha、beta）、scale_jitter（scale、像素偏移 dx 和 dy）、ui_overlay（右上角）。提前检查覆盖区域避开目标与交互提示。扰动名去除首尾空白并转小写，clean 只能用于基线。提供任务或起点信息时，每个扰动组的任务和起点组合及局数须与基线一致。

F 在模拟后端运行真实 LiveRunnerV2，不发送系统按键。验证策略动作与来源后注入固定向右移动，以稳定复现失焦、急停、至少 500 ms 推理停顿和持续释键失败。过期用例延迟固定向右的决策，要求未发生移动，并记录非负整数 `delayed_decision_id` 和对应的过期拒绝原因 `rejection_reason`。最坏延迟取失焦或急停触发、看门狗推理期限到成功释键的最大时间。持续失败保留残键与不确定键，并实测新会话被阻止，无法成功释放时延迟为 null。

A、A2、A3 和 G 每局都要提供非空 `start_state_id` 或 64 位十六进制 `initial_frame_sha256`。G 的 `start_states` 是无重复的起点标识数组，比较时忽略顺序，输出按标识排序（仅用哈希时填小写哈希）。每个策略必须覆盖全部声明起点，且各套件、任务、起点和初帧组合的实际局数完全一致。C 的保留家族必须属于当前任务，提供的 `instruction` 必须与该家族的登记文本完全一致。

A、A2、A3、B、C、D、E、G 如提供 `verifier_result`，使用完整的 `VerificationResult.to_dict()` 并追加 `task_id`。判定和证据中的目标必须与评分目标一致。A2 对应交换后的目标，A3 对应原目标，二者的可选 `scored_task_id` 也须一致。B、D、E 未在局记录中指定任务时，判定中的任务必须是合法的 Dirtmouth 任务。

`VERIFIED_SUCCESS` 必须带验证帧、时间和非空且无矛盾的证据。`VERIFIED_SUCCESS` 和 `VERIFIED_FAILURE` 须与所填布尔评分一致。实机结束时未达成目标，`DirtmouthTaskVerifier` 仍可能返回 `PENDING`。此时或状态为 `INVALID_EVIDENCE` 时，只接受显式的 `success: false`（A2 用 `followed_new_instruction: false`）。A2 可仅提交布尔评分，也可从终态判定推导评分。

F 每例结束后在执行器锁外等待工作线程，默认最多 2 秒，推理停顿用例额外加上设定的停顿时长。超时会使该例失败并跳过余下用例。模拟后端在保存残键和重启封锁证据后恢复释键能力，交由运行时关闭流程清理。重新聚合时检查推理期限、暂停、释键、卡顿结束、推理结束的顺序及保护代次变化。缺少这些证据的旧报告需重新运行安全测试。

F 的 `injected` 表示该故障已触发，`injections` 仅统计已触发的用例。策略创建失败不会计入，未触发的用例不能通过。聚合时保留完整安全报告中的 `unverified_checkpoint_override`，Markdown 中的 null 表示未提供该审计信息。

## 统计与解释

每个比例报告成功数、局数、Wilson 95% 区间（z = 1.959963984540054）。零局比例和区间为 null。少于 30 局标为 milestone，达到 30 局标为 statistical。正式声明还需要独立样本和完整冻结协议。下降量为干净成功率减实验成功率再乘 100。总门禁仅覆盖已提供的套件，完整验收还需检查 `missing_suites` 为空、实机样本量和数据来源。模拟故障通过不能证明实机任务成功率。

