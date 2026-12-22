# 架构与模块职责

[项目概览](../README.md) · [数据与执行契约](contracts.md) · [首个任务与验收用例](mvp.md)

调度器按事件推进，只有新鲜有效的新帧才可能触发一次行为树执行（tick）。没有画面时仍须检查时限和释放按键。

```mermaid
flowchart TD
    A[截图或窗口帧源] --> B[视觉模块]
    B --> C[调度器校验并发布观测]
    R[观测回放] --> C
    C --> D[黑板]
    G[任务配置] --> D
    D --> E[行为树]
    E --> F[调度器检查终止信号与意图]
    F --> H[执行器]
    W[独立看门狗] --> H
    H --> L[按键日志]
    H --> I[实时输入]
    I --> A
```

## 模块边界

| 模块 | 输入与产出 | 约束 |
| --- | --- | --- |
| 帧源 | 从回放或目标窗口产生帧号、采集时间和图像 | 实时采集只保留最新帧。回放保留采集时间与到达时间 |
| 视觉模块 | 将图像转换为目标列表、交互提示和完成信号 | 坐标统一映射回游戏画面，保留观测来源和帧号 |
| 黑板 | 保存任务配置、观测和任务进度，供节点共享 | 每轮整体替换观测，避免把上一帧的目标与当前提示混用 |
| 行为树 | 读取黑板，选择分支并提出本轮动作 | 节点只写意图和终止信号。等待通过后续 tick 完成，节点内禁止阻塞等待 |
| 执行器 | 将动作意图转换为按键变化或模拟事件 | 集中处理按键去重、方向切换、中断与释放 |
| 调度器 | 驱动时钟、发布观测、运行树、提交动作并记录结果 | 负责超时检查、取消、异常收尾和每轮日志 |

## 黑板约定

| 字段 | 写入方 | 生命周期 |
| --- | --- | --- |
| `goal` | 任务加载器 | 启动时写一次 TaskConfig，运行期只读 |
| `observation` | 调度器 | 原子替换整帧门列表、提示和各色开门信号，禁止拼接历史数据 |
| `progress` | 调度器 | 独占维护 [TaskProgress 全部字段](contracts.md#进度与结果)，含帧号、时间、尝试、丢失累计与锚点、阶段 |
| `action_intent` | 行为树 | 每次选中一个分支，写 MOVE_LEFT、MOVE_RIGHT、WAIT 或 INTERACT |
| `terminal_signal` | 行为树 | 仅分支 1 和 3 可写终止信号 |
| `outcome` | 调度器 | 从 RUNNING 到唯一终态，随后锁定 |

调度器入树前将两个输出槽复位为 None，未入树轮次不读取旧输出。树对进度严格只读。视觉不读取目标颜色，决策层用 `goal.target_color` 查询 doors 和 opened_doors。每色最多一扇门，识别失败与有效空画面分开处理。

## 一轮决策

以下时间采用[首组配置](contracts.md#taskconfig)。所有提前返回都写逐轮日志，所有终止都走统一清理。消费新帧指同时更新 `last_processed_frame_id` 和 `last_valid_captured_at_ms`。

1. **推进时钟**。回放按[截止点与同刻顺序](contracts.md#截止点与同刻顺序)补齐相邻事件之间的检查点，若已终止则不处理下一事件。实时用单调时钟，保护检查独立于采集和推理。
2. **检查终止**。总耗时达到 15000 ms 优先判 FAILED(TOTAL_TIMEOUT)。取消、急停、失焦按控制映射终止。若已锁存 DISARMED_TERMINAL，沿用锁存原因，禁止再次提交。
3. **装载观测**。倒退帧号记 OUT_OF_ORDER_FRAME，重复帧沿用原采集时间。新帧采集时间倒退或超前分别记 CAPTURED_AT_REGRESSION、TIMELINE_INVALID。以上均按无新帧处理，不更新水位。合法新帧按[入口规则](contracts.md#帧与观测)检查坐标、重复颜色并整帧替换 latest_obs。仅合法新帧、帧龄小于 200 ms、识别为 ok 三者同时成立才算新鲜有效新帧。
4. **检查确认时限**。仅 waiting_confirm 为真时计算 `clock_ms - last_interact_completed_at_ms`。小于 1000 ms 继续，等于时仅允许满足下文分支 1 全部条件的新鲜有效新帧继续，超过时一律超时。超时先消费本轮合法新帧（含失败帧），保持松键。尝试数达到 max_interact_attempts 则 FAILED(CONFIRM_TIMEOUT)，否则清除 waiting_confirm，置 RETRY_PENDING 并结束本轮。同刻过期仍执行保护和清锚，重试最早在更大帧号的新鲜有效帧上重新评估。
5. **检查过期**。无观测或帧龄达到 200 ms，消费本轮合法新帧（若有），进入 PAUSED_STALE，作废旧授权、松键并暂停丢失计时，结束本轮。暂停只将 target_lost_anchor_ms 置为 None，保留 target_lost_elapsed_ms。
6. **跳过非新帧**。未过期但没有新帧，记 DUPLICATE_OR_NO_NEW_FRAME。保持合法持键和累计不变，不入树、不重复点按。
7. **处理识别失败**。消费该帧，执行 WAIT 释键，暂停丢失计时，置 PAUSED_PERCEPTION_FAILED，记录 perception_error 后返回。连续失败一直松键，直至恢复或总超时。已开启的确认窗口仍执行步骤 4。
8. **更新进度并入树**。消费并发布新鲜有效新帧，外部条件正常时恢复授权。仅在未等待确认时更新丢失计时。目标可见则累计归零、锚点清空。缺失时若有锚点，累加 `obs.captured_at_ms - target_lost_anchor_ms`，再把锚点移至本帧采集时间。无锚点只设锚点，故障和断流空白不计入。复位两个输出槽，执行一次选择器。
9. **提交与记录**。优先处理 terminal_signal，非空则丢弃动作并终止。否则校验本轮授权，提交唯一意图，按结果更新阶段和交互记录。记录 TickLogRecord，包括实际按键变化。

## 行为树如何切换动作

根节点 `Selector(memory=False)` 每轮从上到下检查。只有条件不成立才返回 FAILURE。命中后除分支 1 返回 SUCCESS 外均返回 RUNNING，尤其分支 3 报告超时后必须阻止下探。

| 分支 | 条件 | 输出及调度器对应阶段 |
| --- | --- | --- |
| 1 | waiting_confirm 且本次交互确认有效 | WAIT，写 SUCCESS(DOOR_OPENED) |
| 2 | waiting_confirm | 仅 WAIT，WAITING_CONFIRM。门框即使消失也无需检查丢失 |
| 3 | 未见指定颜色的门 | WAIT，TARGET_LOST_WAIT。累计达到 target_lost_timeout_ms 时另写 FAILED(TARGET_LOST_TIMEOUT) |
| 4 | 中心在闭区间 [0.45, 0.55] 且有提示 | 门仍关闭才提出 INTERACT，完整提交后进入 WAITING_CONFIRM |
| 5 | 已对齐但无提示 | WAIT，WAITING_PROMPT |
| 6 | 中心小于下界或大于上界 | 分别 MOVE_LEFT 或 MOVE_RIGHT，MOVING |

分支 1 要求新鲜有效新帧满足 `obs.frame_id > last_interact_frame_id`。令 t 为最近完整松键时间，须同时满足 `0 < obs.captured_at_ms - t <= confirm_timeout_ms`、`clock_ms - t <= confirm_timeout_ms`，且 opened_doors 含目标颜色。同毫秒在途帧无效。

未等待确认时，预存开门信号优先保护。若 opened_doors 已含目标颜色，分支 3 至 6 统一输出 WAIT 并记 PREEXISTING_OPEN_SIGNAL，阶段为 WAITING_PROMPT，不报告丢失超时或成功。信号持续期间松键至总超时或取消，恢复关闭后重新评估。由此每次确认都要求从触发帧关闭到后续帧打开。

高优先级分支接管时，原节点进入 INVALID，通过 terminate() 清理局部状态。参见 [py_trees 行为节点](https://py-trees.readthedocs.io/en/devel/behaviours.html)和[组合节点](https://py-trees.readthedocs.io/en/devel/composites.html)。

## 任务阶段

每轮可以从任意运行阶段重新选择。图中“运行中”包含所有非终态阶段，省略保持原阶段的空轮次。暂停只改变阶段，不清除 waiting_confirm。

```mermaid
stateDiagram-v2
    [*] --> Active
    state "运行中" as Active {
        [*] --> INIT
        state "调度检查" as Decide
        INIT --> Decide
        Decide --> MOVING : 偏离
        Decide --> WAITING_PROMPT : 无提示或预存信号
        Decide --> WAITING_CONFIRM : 完整点按或继续等待
        Decide --> TARGET_LOST_WAIT : 有效缺失
        Decide --> RETRY_PENDING : 首次确认超时
        Decide --> PAUSED_STALE : 过期
        Decide --> PAUSED_PERCEPTION_FAILED : 识别失败
        MOVING --> Decide
        WAITING_PROMPT --> Decide
        WAITING_CONFIRM --> Decide
        TARGET_LOST_WAIT --> Decide
        RETRY_PENDING --> Decide
        PAUSED_STALE --> Decide
        PAUSED_PERCEPTION_FAILED --> Decide
    }
    Active --> TERMINATED : 确认成功或失败或取消
    TERMINATED --> [*]
```

## 交互提交

树只提出意图。调度器在决策前保留授权快照，执行器与调度器使用同一把短锁。普通移动也必须在锁内验证 `(session_id, guard_epoch)` 匹配且状态为 ARMED，按[先松后按契约](contracts.md#执行与日志)执行。

1. **按下**。锁内校验授权，释放方向键，记录提交时刻，发 KEY_DOWN，成功后将交互键加入 held_keys，解锁。触发帧已消费。
2. **保持**。无锁可中断等待 interact_tap_hold_ms。保持期间禁止再次入树，保护检查可立即抢锁释键并唤醒等待。
3. **松开与提交**。锁内重验会话、代次和 ARMED。通过后发 KEY_UP，成功移出持键集合。调度器在同一临界区原子递增 interact_attempts，写 last_interact_frame_id、last_interact_submitted_at_ms、last_interact_completed_at_ms，置 waiting_confirm 为真和阶段 WAITING_CONFIRM。只有完整成功才执行这组更新。

过期中断记 INTERRUPTED_BY_STALE_PAUSE。保护路径补发 KEY_UP，调度器依据同会话中断记录仅增加一次 aborted_tap_count。恢复后按新画面判断，游戏可能已响应按下事件，已开门或提示消失都不得再点按。取消、急停、失焦或总超时也补偿释键并记录未完成点按，按原因终止。所有中断均不增加尝试、不进入确认。

任一底层操作失败（包括按下成功而松开失败）立即封锁输入，补偿释放所有可能仍按住的键，记录每次调用及 residual_keys，以 FAILED(EXECUTOR_ERROR) 收尾。补偿失败不得伪造空集合。

## 看门狗与任务隔离

```mermaid
stateDiagram-v2
    [*] --> ARMED : 新会话通过启动检查
    ARMED --> PAUSED_STALE : 观测过期或采集推理阻塞
    PAUSED_STALE --> ARMED : 安全检查通过且收到新鲜有效新帧
    ARMED --> DISARMED_TERMINAL : 任务结束或不可恢复中断
    PAUSED_STALE --> DISARMED_TERMINAL : 任务结束或不可恢复中断
    DISARMED_TERMINAL --> [*]
```

- 独立看门狗检查焦点、全局急停、取消、总时限与观测年龄。采集或推理阻塞达到 200 ms 也触发保护。每次进入暂停或终止态在锁内递增 guard_epoch，释放全部持键（含交互键），唤醒等待。重复检查同一暂停不重复递增。看门狗只维护执行保护并通知调度器更新进度。
- 仅调度器可在未终止、窗口聚焦、无停止请求且有新鲜有效新帧时恢复授权。过期 tick 记 STALE_TICK_DROPPED，旧回调记 STALE_CALLBACK_DROPPED。锁内校验失败直接丢弃，不改进度，也不得释放当前持键。
- 终止态在本会话不可恢复。封锁并释键后停树、清理节点、置 TERMINATED、写 outcome 和 RunSummary。新任务须确认 held_keys 为空，分配单调递增的 session_id，重建黑板和进度。进程另用 try/finally、信号处理与 atexit 尽力释键。
- Windows 启动前核验窗口化模式、客户区及 DPI 缩放、前台焦点、截图与输入权限、全局急停可用性。失焦立即终止，不自动切回。

## 如何定位一次错误

若角色一直右移，先按[逐轮记录](contracts.md#ticklogrecord)核对 frame_id、frame_age_ms、target_x 和 warnings，再看 branch 是否转入等待、action_intent 是否为 WAIT。最后按 session_id 和 guard_epoch 核对 KEY_UP 的 ok、held_keys 与结束时 residual_keys，区分观测滞后、决策错误与释键失败。
