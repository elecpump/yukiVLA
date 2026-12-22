# 阶段 2 固定样例

400×220 BGR 场景以 PNG 保存。图像上部的彩色圆形徽章表示已开门，
中部彩色矩形表示可见门，下部黄色 E INTERACT 条表示交互提示。
annotations.json 按采集时间排序，每个对象描述截图中实际可见的特征。

在仓库根目录运行：

```sh
uv run python -m yukivla.stage2 eval replays/stage2_sample/annotations.json
uv run yukivla-stage2 replay replays/stage2_sample/annotations.json --timeline replays/stage2_sample/t01.jsonl --config replays/stage2_sample/task_blue.json
```

T01 使用截图 001–006，预期 0 ms 按 D、200 ms 松 D、300 ms 按 E、
350 ms 松 E、500 ms 成功。007–008 分别为红左和红右布局。
分别用 red_left.jsonl、red_right.jsonl 及 task_red.json、task_blue.json
的任意组合运行上面的 replay 命令，即可复现 T02 四种组合。

009–010 覆盖 0.45/0.55 边界，011–013 覆盖短暂遮挡和重现，
014 为空场景，015–016 为门框消失后的开门信号，017 为同色门碎片，
018 为非整数像素中心。评分匹配率用 0–1 表示，中心误差按画面宽度归一化；
识别失败帧的三项完全匹配均计错，中心误差只统计按颜色匹配的门。

可选 JSONL 时间轴中，frame 事件只含 at_ms、event_type（frame）和 frame_id。
同一 frame_id 可多次到达，保留原始采集时间；clock_tick 与 control 沿用阶段 1
的字段。省略 --timeline 时按标注的采集时间回放全部截图。
