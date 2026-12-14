# 实验二 · 同步 GRPO 提前发布 BF16 采样权重

本实验测量 CPU AdamW 的更新有多少能放到下一轮采样期间完成。主指标是相同卡数、训练配置下的整步时间。用 `serial` 和 `overlap` 分离调度收益，再和最快的原生或融合实现比较。

## 在单张 H20 上运行

从本分支仓库根目录启动。使用本分支的 FSDP2、vLLM 和 V1 训练器环境。已有训练环境时默认用当前 Python，若需按仓库的 uv.lock 启动可设置 `VERL_USE_UV=1`。选择一张空闲卡，按实际位置调整模型和 GSM8K 文件路径。建议预留至少 200 GiB 可用主存，并观察实际峰值。7B 的 FP32 参数、梯度和两份动量约需 114 GiB，BF16 副本约 14 GiB，另有候选、参考模型和进程开销。

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES=0
export MODEL_PATH=/data02/yintong_v2_fresh_3model/models/Qwen2.5-7B-Instruct
export TRAIN_FILE=/data02/zhoujing/gsm8k/train.parquet
export TEST_FILE=/data02/zhoujing/gsm8k/test.parquet
export THREADS=16
run=examples/grpo_trainer/run_early_release.sh
report=examples/grpo_trainer/summarize_early_release.py
STEPS=2 bash "$run" verify 2>&1 | tee verify.log
python3 "$report" verify.log
```

确认两个更新都有日志、每步 32 条回答、梯度有效且逐位核对通过，再运行计时组。若出现 BF16 差异，停止该次实验，保留报错步和日志。后台核对完成前，采样可能已经开始。核对失败会在再次读取训练权重或最后一次等待时抛出异常，该次运行的数据不能用于比较。

```bash
for mode in serial overlap native tuned; do
    STEPS=10 bash "$run" "$mode" 2>&1 | tee "$mode.log" || break
    python3 "$report" "$mode.log" > "$mode.jsonl" || break
done
```

训练环境已安装 DeepSpeed 并能编译 CPUAdam 时，补充融合优化器对照。

```bash
STEPS=10 bash "$run" cpuadam 2>&1 | tee cpuadam.log
python3 "$report" cpuadam.log > cpuadam.jsonl
```

所有模式均使用 Qwen2.5-7B-Instruct，每轮 4 道题、每题 8 条回答，温度 0.7，输入和输出上限 512 和 2048，学习率 1e-6。每轮仅一次全参数更新。每次独立启动，使用同一数据顺序并记录回答长度、奖励和有效梯度步数。先跑 10 步看耗时分布，再用相同的较长步数重复测量。

| 模式 | 更新及权重同步 |
| --- | --- |
| `native` | 单线程 PyTorch AdamW，veRL 默认导出 |
| `tuned` | THREADS 线程 PyTorch AdamW，veRL 默认导出 |
| `cpuadam` | DeepSpeed CPUAdam 的 AdamW 模式，veRL 默认导出 |
| `serial` | 先完整更新 FP32 主权重，再刷新独立的 BF16 副本 |
| `verify` | 提前发布，后台用完整更新的结果逐位检查每个 BF16 参数 |
| `overlap` | 和 verify 同样的计算顺序，关闭逐位检查用于计时 |

## 权重和梯度的流向

1. FSDP2 把 FP32 主权重和 AdamW 的一阶、二阶动量放在 CPU 上。第一次同步时生成独立的 BF16 采样副本。
2. 采样时，CPU 根据当前主权重、动量和下一次更新的学习率计算单个参数的更新区间。若区间两端舍入到同一原始 BF16 值，则该参数可以等后台处理。其余参数的索引、权重和两份动量按块打包，每个候选占 16 字节。区间使用实数上界并向外扩展以留出浮点舍入余量，实际数值一致性由 verify 模式检查。
3. 反向计算和全局梯度裁剪完成后，取出候选位置的真实梯度，在打包的副本上执行 AdamW，写回 BF16 采样副本。veRL 仍向 vLLM 发送完整模型。
4. 后台线程用同一份梯度对全量 FP32 主权重和动量做一次完整更新，再准备下一轮候选。下一次训练端读权重、保存检查点和训练结束时都等待完整更新。候选在临时副本和主权重上各算一次，重复计算的代价计入总时间。

## 如何读日志

每个日志文件只放一次单机运行。汇总程序按训练步合并 Ray 输出，时间单位为秒。第一步含状态初始化，最后一步包含等待后台更新的 `timing_s/policy_drain`。报告全程 `timing_s/step` 的总和，并单列中间各步的中位数和每秒处理的 token 数。保留全部原始日志，便于核对显存、主存和回答长度变化。

- `cycle_s` 从本次提交采样前到下次提交采样前。最后一步没有下一轮。
- `optimizer_to_ready_s` 从裁剪后的优化器入口到同步权重返回，含候选等待、计算和权重传输。串行组另有 `serial_s`，重叠组另有候选准备总时长 `prepare_s`、未能隐藏的准备时间 `prepare_wait_s` 和候选计算及写回时间 `publish_s`。
- `master_s` 是更新全部主权重的耗时。`master_wait_s` 是训练端实际等待后台的时间，在 verify 模式中可能含核对时间。
- `tail_s` 是第 26 条到第 32 条回答完成的时间差。完成时间取自单轮回答返回后、计算奖励前。采样区间从提交前到最后一条回答返回，包含调度和分词。
- 第 t 轮的 `master_during_sample_s` 和 `master_during_tail_s` 分别为上轮完整更新与本轮采样、长尾的时间交集。`prepare_during_sample_s` 和 `prepare_during_tail_s` 则用本轮候选准备区间计算。第一轮没有上轮更新。区间交集描述同时发生的工作量，实际节省时间由整步计时给出。
