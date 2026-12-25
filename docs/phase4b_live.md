# Phase 4B 实机闭环与纠偏

使用装有模型依赖的 GPU 环境，在窗口模式下启动中文界面的《空洞骑士》。下列命令会向前台游戏窗口发送按键。启动前松开方向键，自动操作期间按 Ctrl+Alt+F10 急停。把示例路径换成已通过离线门槛的检查点和冻结清单。

```powershell
$env:HF_HUB_OFFLINE = "1"
.venv-gpu/Scripts/python.exe -m yukivla.hk_vla_live --checkpoint checkpoints/r0 --task elderbug --instruction-family-id elderbug.train --episodes 1
.venv-gpu/Scripts/python.exe -m yukivla.hk_vla_live --checkpoint checkpoints/r0 --task elderbug --soak-minutes 30
```

调试参数 `--allow-unverified-checkpoint` 会在报告中标记绕过离线门槛。仅独立验证器能判成功。VLA 推理时限最高 250 ms，包含独立验证耗时。报告中的采集频率按实际采集帧数和首尾采集时间计算，释键延迟从保护触发到后端发送返回，未测量游戏响应。显存漂移从第一次采样算起，超过 128 MiB 时结束循环。没有 CUDA 时显存字段为空，长跑模式报告 vram_unavailable 并以非零状态退出。

多局循环沿用当前窗口，不会恢复存档。长跑用于观察显存和释键。对比失败率时，每局从预先选定的独立场景开始，各轮保持相同任务、指令和出生点分布。保存每轮的 UTF-8 JSON，合并单局报告中的 `runs` 数组，补齐每局的 `episode_id`、`recording_session_id`、`parent_trajectory_id` 和 `spawn_bucket`。冻结检查只能比对已提供的标识。

## 第一轮纠偏

从非冻结场景选取走偏或卡住的失败轨迹，计划收集 30–50 条人工纠偏。用失败轨迹的真实父标识替换示例值。用 `--blocked-spawn-buckets` 列出仅供冻结集使用的出生点。

```powershell
.venv-gpu/Scripts/python.exe -m yukivla.recorder --mode dagger --vla-checkpoint checkpoints/r0 --task elderbug --parent-trajectory-id failure-01 --frozen-holdout holdout_manifest.json --spawn-bucket town --blocked-spawn-buckets edge
uv run yukivla-record --validate episodes
uv run yukivla-dagger-eval --rounds r0.json r1.json --frozen-holdout holdout_manifest.json --blocked-spawn-buckets edge
```

省略检查点即可从失败位置直接人工录制，也可指定 `--policy rule` 由规则策略起步。按新的控制键或 F9 接管。Windows 按键状态无法区分已经由策略按住的同名实体键，沿原方向接管时先按 F9 再按方向键。接管后仅记录人工输入，文件末尾的补齐释键不会发往游戏。

评测按文件顺序比较。每轮的 `failure_rate_delta` 为当前失败率减首轮失败率，负数表示改善。`vs_previous` 使用上一轮作基准。基准失败率为零时相对降幅为空。残键事件单独计数。
