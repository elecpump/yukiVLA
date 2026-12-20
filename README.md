# yukiVLA

yukiVLA 是一个从游戏画面获取状态、用行为树选择操作的游戏 AI 项目。第一版的目标是让角色找到指定颜色的门，走到门前，执行交互，并根据新画面确认门已打开。

**当前阶段为设计稿。** 已选定行为树作为决策方案。目录中已有架构和验收约定，运行程序、训练权重和回放素材待实现或采集。

## 从一次操作理解系统

假设玩家指定蓝门，画面左侧是红门，右侧是蓝门。

1. 视觉模块识别两扇门，把颜色、位置和交互提示写入本轮观测。
2. 行为树读取目标颜色和最新观测，选择向右移动。下一轮重新检查位置，目标丢失时松开方向键。
3. 蓝门到达画面中央且出现交互提示后，执行器松开方向键，点按一次交互键。
4. 行为树等待后续画面的开门信号。收到确认才记录成功，等待超时则按预算重试。

这个示例用横向移动来验证整个流程。实际游戏、视角和键位确定后，再替换相应的感知与操作规则。

## 文档导航

| 想了解什么 | 从哪里开始 |
| --- | --- |
| 画面如何变成动作，谁负责停止和重试 | [架构与模块职责](docs/architecture.md) |
| 第一次实现要交付什么，如何判断做对了 | [首个任务与验收用例](docs/mvp.md) |

## 技术选型

| 层次 | 初始选择 | 选择依据 |
| --- | --- | --- |
| 运行与决策 | Windows、Python、py_trees | 用同一套节点执行离线回放和实时决策，支持优先级、中断和共享状态 |
| 视觉 | OpenCV 起步，复杂目标候选为 YOLO11 + ONNX Runtime | 先用颜色与固定提示验证流程。目标外观变化或遮挡造成漏检后，再用相同素材比较检测器 |
| 动作 | 先记录按键事件，再接键鼠执行器 | 回放时能逐帧核对按下、松开和点按，接入游戏后沿用同一组动作约定 |

首版用配置指定任务目标。OCR、音频识别和学习型动作模型按实际游戏需求评估。依赖版本和推理设备在首次可运行实现中确定。

## 源码阅读顺序

| 项目 | 建议追踪的问题 |
| --- | --- |
| [py_trees 的 Selector 示例](https://github.com/splintered-reality/py_trees/blob/a12c9d80fe8d98fca3decfa818eab7caa3d8a96f/py_trees/demos/selector.py#L94-L143) | 高优先级分支何时接管正在执行的动作？ |
| [BetterGI 自动钓鱼](https://github.com/babalae/better-genshin-impact/blob/a8e84ddce8ece9e15c42c746e2bf6f8653df4c2a/BetterGenshinImpact/GameTask/AutoFishing/AutoFishingTask.cs#L80-L186) | 如何把截图、检测、操作、超时和退出编排进同一棵树？ |
| [绝区零一条龙的闪避识别](https://github.com/OneDragon-Anything/ZenlessZoneZero-OneDragon/blob/2bbf1338967bd88f535a72e588c9a84cae82e642/src/zzz_od/auto_battle/auto_battle_dodge_context.py#L389-L434) | 如何把分类结果转成带时间戳的战斗状态，供决策读取？ |
| [BehaviorTree.CPP 的反应式序列示例](https://github.com/BehaviorTree/BehaviorTree.CPP/blob/4a4d1ca18c2fba690e950ec2ef0a883c49162346/examples/t04_reactive_sequence.cpp#L21-L76) | 移动过程中，哪些前置条件需要每轮重新检查？ |
