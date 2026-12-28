# 同步 GRPO 提前发布 BF16 采样权重

实验二测量 CPU AdamW 的更新有多少能放到下一轮采样期间完成。实验三测量融合候选筛选的耗时和训练吞吐。主指标是相同卡数、训练配置下的整步时间。用 `serial` 和 `overlap` 分离调度收益，再和最快的原生或融合实现比较。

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
STEPS=3 bash "$run" verify 2>&1 | tee verify.log
python3 "$report" verify.log
```

确认每步都有更新日志和 32 条回答，包含非零梯度和更新后的动量，且逐位核对通过，再运行计时组。若出现 BF16 差异，停止该次实验，保留报错步和日志。后台核对完成前，采样可能已经开始。核对失败会在再次读取训练权重或最后一次等待时抛出异常，该次运行的数据不能用于比较。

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
| `verify` | 在同一份状态上逐位比较两种筛选结果，再核对发布的 BF16 参数和完整更新的结果 |
| `overlap` | 和 verify 同样的计算顺序，关闭逐位检查用于计时 |

## 权重和梯度的流向

1. FSDP2 把 FP32 主权重和 AdamW 的一阶、二阶动量放在 CPU 上。第一次同步时生成独立的 BF16 采样副本。
2. 采样时，CPU 根据当前主权重、动量和下一次更新的学习率计算单个参数的更新区间。若区间两端舍入到同一原始 BF16 值，则该参数可以等后台处理。其余参数的索引、权重和两份动量按块打包，每个候选占 16 字节。区间使用实数上界并向外扩展以留出浮点舍入余量，实际数值一致性由 verify 模式检查。
3. 反向计算和全局梯度裁剪完成后，取出候选位置的真实梯度，在打包的副本上执行 AdamW，写回 BF16 采样副本。veRL 仍向 vLLM 发送完整模型。
4. 后台线程用同一份梯度对全量 FP32 主权重和动量做一次完整更新，再准备下一轮候选。下一次训练端读权重、保存检查点和训练结束时都等待完整更新。候选在临时副本和主权重上各算一次，重复计算的代价计入总时间。

## 实验三 · CPU 候选筛选

`verify` 和 `overlap` 通过 PyTorch 编译 C++ 扩展，需要 C++ 编译器及 Ninja。在启用 OpenMP 的 Linux PyTorch 环境下，扩展按当前 CPU 的指令集编译，线程数由 `THREADS` 指定。首次加载会编译并缓存扩展，可先在相同环境运行以下测试。

```bash
OMP_NUM_THREADS=16 python3 -m pytest -q tests/workers/test_early_release_on_cpu.py
```

原实现逐项计算全块的 FP64 更新范围，生成掩码，再按索引读取主权重和动量。融合实现将每块分成 32,768 个元素的小段。每个线程每次处理 256 个元素，在这一批开始前选好两份动量的读地址。第一步还没有动量时，共用一小段全零数据。这样编译器能用一条向量指令同时计算多个参数的更新范围。中心值用 FP32，半径用 FP64，两端各向外移动一个 FP32 可表示值，再由 PyTorch 的 BF16 转换函数判断。线程只需保留这 256 个判断结果，命中的索引和三项数值暂存在各段自己的数组中。根据各段命中数确定写入位置，按原始索引顺序合并候选。反向传播、梯度裁剪、候选更新和后台完整 AdamW 沿用原路径。

`verify` 对每个张量先运行融合实现，再运行原来的 PyTorch 表达式。日志中 `fused_s` 和 `reference_s` 分别累加两条路径的时间，两者都包含打包。逐位比较索引、权重和两份动量后，再用候选计算并发布策略。此时 `prepare_s` 包含两次筛选和比较。用 `overlap` 测量正式训练时的准备等待和整步耗时。

## 如何读日志

每个日志文件只放一次单机运行。汇总程序按训练步合并 Ray 输出，时间单位为秒。第一步含状态初始化，最后一步包含等待后台更新的 `timing_s/policy_drain`。报告全程 `timing_s/step` 的总和，并单列中间各步的中位数和每秒处理的 token 数。保留全部原始日志，便于核对显存、主存和回答长度变化。

- `cycle_s` 从本次提交采样前到下次提交采样前。最后一步没有下一轮。
- `optimizer_to_ready_s` 从裁剪后的优化器入口到同步权重返回，含候选等待、计算和权重传输。串行组另有 `serial_s`，重叠组另有候选准备总时长 `prepare_s`、未能隐藏的准备时间 `prepare_wait_s` 和候选计算及写回时间 `publish_s`。
- `master_s` 是更新全部主权重的耗时。`master_wait_s` 是训练端实际等待后台的时间，在 verify 模式中可能含核对时间。
- `tail_s` 是第 26 条到第 32 条回答完成的时间差。完成时间取自单轮回答返回后、计算奖励前。采样区间从提交前到最后一条回答返回，包含调度和分词。
- 第 t 轮的 `master_during_sample_s` 和 `master_during_tail_s` 分别为上轮完整更新与本轮采样、长尾的时间交集。`prepare_during_sample_s` 和 `prepare_during_tail_s` 则用本轮候选准备区间计算。第一轮没有上轮更新。区间交集描述同时发生的工作量，实际节省时间由整步计时给出。

## 两机各一张 GPU 的策略更新

在两个 FSDP2 训练进程各自与单卡 vLLM 共卡的场景，`delta` 与 `overlap` 运行同一个提前发布优化器。两者都在 CPU 上保留 BF16 采样权重，并在训练读取主权重之前等完整 AdamW 结束。

- `overlap` 保留本地分片的锁页属性。每轮把本地分片搬上 GPU 后通过全量聚合恢复各张量。
- `delta` 初次同步时沿第 0 维聚合两个等长分片，在每端的锁页主存中保留完整 BF16 张量。以 Qwen2.5-7B-Instruct 为例，每端多保存 7.09 GiB 对端数据，此外还需要打包和通信空间。每次写回候选时，C++ 内核按位比较旧值与新值，把真正变化的分片内位置和 BF16 值记录为 6 字节。两端先交换长度，再按参数顺序发送每个张量的变化数及相应记录。主存中的完整副本随后由共卡发送端按原有分桶写入 GPU。vLLM 可在二级休眠后重新装载完整权重。
- `verify_delta` 在初始化及每次更新后，额外等待完整 CPU 更新，把 FP32 主权重独立聚合后转成 BF16，与两个进程各自重建的完整策略逐位比较。只用于正确性校验。

在两台机器启动相同依赖的 Ray 集群，各暴露一张空闲 GPU，节点上的模型、数据和源码路径一致。使用本页开头的环境变量，在头节点执行以下命令。把 `HEAD_IP` 和 `RAY_PORT` 设为头节点的实际地址和端口。

```bash
export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
run=examples/grpo_trainer/run_early_release.sh
args=(trainer.nnodes=2 trainer.n_gpus_per_node=1 data.shuffle=False data.dataloader_num_workers=2)
STEPS=2 bash "$run" verify_delta "${args[@]}"
for mode in tuned overlap delta; do
    STEPS=32 bash "$run" "$mode" "${args[@]}"
done
```

每个进程的 `policy_checked` 给出更新编号和核对的元素数。`policy_exchange` 中的 `bytes_sent` 包含每个张量 4 字节的计数和每个实际变化元素 6 字节的记录，另有一次长度交换。两端相加得到该步的双向数据量。

## 单机共享 BF16 权重与 SSD 动量

单机 FSDP2 的各进程可以映射同一份 BF16 采样权重。每个进程只更新自己拥有的行，写完后等待全组就绪，再把该版本交给采样服务。共享模式要求所有训练进程使用同一个 Linux `/dev/shm`，其可用空间须能容纳整份 BF16 权重及其他共享对象。多机训练使用 `delta` 或 `ssd_delta`，每个进程维护独立副本，支持 2、4、8 个进程和不等长的首维分片。

|模式|BF16 发布|AdamW 一阶与二阶动量|
|---|---|---|
|`shared`|单机共享|主存|
|`ssd_shared`|单机共享|分块写入 SSD，按比例常驻主存|
|`ssd_delta`|进程间交换变化位置与新值|同上|

加上 `verify_` 前缀可以按完整 AdamW 更新核对 BF16 的每一位。共享模式下 `PUBLISH=full` 等完整更新结束后再发布；`PUBLISH=early` 使用候选筛选和后台更新。默认提前发布。两种方式采用相同的状态存储和分块。下面的对照使用每个采样实例两卡，按本页开头设置模型和训练、测试数据。

```bash
export MOMENT_DIR=/mnt/nvme/adamw
mkdir -p "$MOMENT_DIR"
export THREADS=8
run=examples/grpo_trainer/run_early_release.sh
args=(trainer.nnodes=1 trainer.n_gpus_per_node=4 actor_rollout_ref.rollout.tensor_model_parallel_size=2 data.shuffle=False)
KEEP_PCT=50 STEPS=2 bash "$run" verify_ssd_shared "${args[@]}"
for pct in 0 25 50 70; do
    for publication in full early; do
        PUBLISH="$publication" KEEP_PCT="$pct" STEPS=10 bash "$run" ssd_shared "${args[@]}"
    done
done
```

`MOMENT_DIR` 支持用逗号分隔的多个本地目录，按进程编号轮转分配。每个进程使用独立临时文件；Linux 文件系统需要支持直接 I/O。每个块的两份动量一起放置，`KEEP_PCT` 为主存留存的目标百分比，按整块取舍。默认 0。文件用于当前训练的工作空间。保存检查点时优化器会在主存中重建完整状态，恢复时按当前比例重新分配动量。学习率发生变化时，根据新超参数重新计算候选。

`policy_release` 记录每个进程的 `retained_bytes`、`ssd_file_bytes`、`ssd_read_bytes` 和 `ssd_write_bytes`。比较训练吞吐时将最后一次后台更新的等待计入总时间。可用以下命令在 Linux 上独立验证动量、权重、学习率变化和检查点恢复。

```bash
MOMENT_DIR=/mnt/nvme/adamw torchrun --standalone --nproc-per-node=4 tests/workers/check_shared_ssd.py
```
