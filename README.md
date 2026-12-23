# yukiVLA

yukiVLA 是一个从游戏画面获取状态、用行为树选择操作的游戏 AI 项目。第一版的目标是让角色找到指定颜色的门，走到门前，执行交互，并根据新画面确认门已打开。

**当前阶段**：阶段 1（决策回放）、阶段 2（OpenCV 画面回放）、阶段 3（实时调度器、独立看门狗与 Windows 适配层）均已实现并通过单元测试，且已在**空洞骑士（中文 UI、1280×720 窗口化、德特茅斯虫长老对话）**跑通首条真实游戏闭环。后续演进方向为通用多键契约、YOLO11 视觉基线与本地实时 VLA。

## 从一次操作理解系统

假设玩家指定蓝门，画面左侧是红门，右侧是蓝门。

1. 视觉模块识别两扇门，把颜色、位置和交互提示写入本轮观测。
2. 行为树读取目标颜色和最新观测，选择向右移动。下一轮重新检查位置，目标丢失时松开方向键。
3. 蓝门到达画面中央，仍关闭且出现交互提示后，执行器松开方向键，点按一次交互键。
4. 行为树等待后续画面的开门信号。调度器收到成功信号才记录成功。确认超时且预算允许时，在下一张有效新帧重新判断能否交互。

这个示例用横向移动来验证整个流程。实际游戏、视角和键位确定后，再替换相应的感知与操作规则。

## 文档导航

| 想了解什么 | 从哪里开始 |
| --- | --- |
| 画面如何变成动作，谁负责停止和重试 | [架构与模块职责](docs/architecture.md) |
| 字段、时间边界与回放格式如何约定 | [数据与执行契约](docs/contracts.md) |
| 第一次实现要交付什么，如何判断做对了 | [首个任务与验收用例](docs/mvp.md) |

## 技术选型

| 层次 | 初始选择 | 选择依据 |
| --- | --- | --- |
| 运行与决策 | Python、py_trees | 用同一套节点执行离线回放和实时决策，支持优先级、中断和共享状态 |
| 视觉 | OpenCV 起步，复杂目标候选为 YOLO11 + ONNX Runtime | 先用颜色与固定提示验证流程。目标外观变化或遮挡造成漏检后，再用相同素材比较检测器 |
| 动作 | 先记录按键事件，再接键鼠执行器 | 回放时能逐帧核对按下、松开和点按，接入游戏后沿用同一组动作约定 |

首版用配置指定任务目标。Win32 实时层使用 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)`（失败时回退 `BitBlt`）捕获窗口客户区，默认通过同时填充 `wVk` 与 `wScan` 的 `SendInput` 合成键盘输入（另支持可选 `--scancode` 标志启用 `KEYEVENTF_SCANCODE`）。OCR、音频识别和学习型 VLA 策略按后续阶段实测推进。

## 快速运行

```powershell
# 运行全量单元测试（阶段 1-3 + Win32 适配 + 空洞骑士离线回放）
uv run pytest -q

# 运行阶段 3 内存 2D 闭环演示
uv run yukivla-live

# 在真实本地 2D Win32 窗口上跑端到端烟测（或用 --probe 探测游戏窗口）
uv run yukivla-win32-smoke
uv run yukivla-win32-smoke --window-title "Hollow Knight" --probe --save-png probe.png

# 运行空洞骑士德特茅斯虫长老对话实机闭环（默认方向键 LEFT/RIGHT/UP，Ctrl+Alt+F10 急停）
uv run yukivla-hk-elderbug --dry-run
uv run yukivla-hk-elderbug
```

## 实现路线与术语

既定路线是先回放观测，再回放截图，最后接入实时窗口。阶段 1 可用通用 Python 环境和 py_trees，阶段 2 加入 OpenCV。两阶段都可在非 Windows 开发机本地验证，尚未配置 CI。阶段 3 面向 Windows 窗口采集与输入。

| 术语 | 含义 |
| --- | --- |
| Observation | 一帧中各颜色的门、提示与开门信号，独立于任务目标 |
| tick | 行为树读取当前状态并选择一个分支的一次执行 |
| ActionIntent | 策略提出的移动、等待或交互请求，实际按键由执行器管理 |
| 看门狗 | 采集或推理停顿时仍能检查时限并释放按键的独立机制 |

建议将策略边界保留为 `Observation -> Policy -> ActionIntent`。首版 Policy 用行为树结合任务配置和只读进度决策。未来可在同一接口评估 VLA，沿用调度器的时限、提交校验与执行器的释键保护。

目录结构：

```text
docs/       架构、契约与验收
src/        帧源、视觉、黑板、行为树、执行器、调度器、Win32 与空洞骑士适配
replays/    观测序列、截图与标注（含空洞骑士实机校准样本）
tests/      阶段 1-3 回放、看门狗保护与空洞骑士安全验收测试
```

## 源码阅读顺序

| 项目 | 建议追踪的问题 |
| --- | --- |
| [py_trees 的 Selector 示例](https://github.com/splintered-reality/py_trees/blob/a12c9d80fe8d98fca3decfa818eab7caa3d8a96f/py_trees/demos/selector.py#L94-L143) | 高优先级分支何时接管正在执行的动作？ |
| [BetterGI 自动钓鱼](https://github.com/babalae/better-genshin-impact/blob/a8e84ddce8ece9e15c42c746e2bf6f8653df4c2a/BetterGenshinImpact/GameTask/AutoFishing/AutoFishingTask.cs#L80-L186) | 如何把截图、检测、操作、超时和退出编排进同一棵树？ |
| [绝区零一条龙的闪避识别](https://github.com/OneDragon-Anything/ZenlessZoneZero-OneDragon/blob/2bbf1338967bd88f535a72e588c9a84cae82e642/src/zzz_od/auto_battle/auto_battle_dodge_context.py#L389-L434) | 如何把分类结果转成带时间戳的战斗状态，供决策读取？ |
| [BehaviorTree.CPP 的反应式序列示例](https://github.com/BehaviorTree/BehaviorTree.CPP/blob/4a4d1ca18c2fba690e950ec2ef0a883c49162346/examples/t04_reactive_sequence.cpp#L21-L76) | 移动过程中，哪些前置条件需要每轮重新检查？ |
