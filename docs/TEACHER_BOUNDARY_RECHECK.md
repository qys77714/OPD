# 教师 prompt / response 边界修复复测

两处边界问题已修复，且已使用首次诊断保存的 `math_2194` 原始响应复现并消除 `-26.60 nats` 尖峰。

## 实现与回归测试

1. 本地教师在自己的 prompt 末尾已经预填 `<think>\n` 时，移除学生 response 中与该 prefill 重叠的前 `k` 个 token，再送入教师。保留学生原始 response IDs 和 loss mask，不修改 rollout。
2. 将教师 logprob、entropy、top-k 结果映射回原始 response 的 `[k:R]` 位置。前 `k` 位填入 behavior logprob，立即优势差为零；同时返回 `score_mask`，由 trainer 在首次优势、内层优势刷新、TIP、logit distillation、KL anchor 和全局有效 token 分母中排除这些位置。普通换行不会被当成 `<think>` prefill 消耗。
3. 教师前缀以传入的 `data.max_prompt_length`（本配置 1024）为截断上限，超过上限时才左截断；不再受学生实际 prompt 长度约束。因此，上限内的完整 system header 保留。真正超过上限的提示仍沿用左截断策略。
4. 新增测试覆盖同批样本不同 `k`、右 padding、仅有 prefill 的响应、top-k 映射、prompt 长度上限，以及首次和刷新优势的边界掩码。全套测试共 25 项。

## math_2194 实测

复用第一次诊断保存的同一段 128-token 响应，没有重新抽样；温度为 1.0，学生及 Thinking 教师为 bf16。学生 prompt 长 122，教师完整 prompt 长 124。旧代码将教师前两个 token 截掉，并形成 `<think>\n<think>\n`；修复后只保留一个 `<think>\n`，`k=2`。

| 拼接方式 | 有效 token 数 | gap mean | std | p95 | p99 | min | max | `abs(gap)>10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| previous_clipped_and_duplicated | 128 | -0.6567 | 2.6877 | 0.0006 | 0.1422 | -26.5958 | 0.6534 | 1.56% |
| full_prompt_still_duplicated | 128 | -0.6626 | 2.6579 | 0.0061 | 0.1389 | -26.1315 | 0.4918 | 0.78% |
| fixed | 126 | -0.4626 | 1.3728 | 0.0065 | 0.1437 | -9.6712 | 0.5804 | 0.00% |

`gap = teacher_logprob - student_logprob`。旧 `-26.5958` 尖峰位于 response 第 0 个 token（重复的 `<think>`）。修复后前两位 gap/advantage 都为 0，其余 126 位最小 gap 为 `-9.6712`，大于 10 nats 的绝对差值比例为零。JSON 保留每个位置的 logprob、响应 IDs、两套完整 prompt IDs 和掩码，便于核对是否存在下标错位。

原始数据：[math_2194_boundary_fix.json](diagnostics/math_2194_boundary_fix.json)。

## cuda:1 三教师同时驻留

设备：RTX 4090（23.52 GiB）。软件：PyTorch 2.14.0+cu130、Transformers 5.22.2、bitsandbytes 0.50.2。两种方案均把三位教师同时加载到 `cuda:1`，使用同一份 9 条、每域 3 条的 rollout，`scoring_micro_batch_size=2`、SDPA、温度 1.0。每种方案预热一个 routed scoring step，再对 3 次完整路由打分计时；每次计时前后同步 CUDA。rollout 位于 CPU，计时包含输入传入 GPU 和评分结果回传 CPU，不包含学生生成和优化步骤。

压力测试的每条 prompt 与 response 均为 1024 token。为覆盖最大长度，prompt 和 response 使用真实样本的重复扩展；这是显存/速度测试，不是准确率评测。

| 方案 | 常驻 allocated GiB | 常驻设备已用 GiB | 打分峰值 allocated GiB | 峰值 reserved GiB | 计入设备额外开销后的峰值上界 GiB | 单步中位秒 | MatMul8bitLt 警告数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thinking bf16 + Code int8 + IF int8 | 20.398 | 20.987 | 21.127 | 21.289 | 21.676 | 1.860 | 4032 |
| Thinking bf16 + Code NF4 + IF bf16 | 20.649 | 21.166 | 21.062 | 21.164 | 21.637 | 1.678 | 0 |

峰值上界为 PyTorch 峰值 reserved 加上该方案运行前测得的非 PyTorch 设备开销（双 int8 约 0.387 GiB，新方案约 0.473 GiB）。新方案压力测试峰值上界约 21.637 GiB，小于 22 GiB；打分耗时减少约 9.8%。普通长度 prompt 的对应耗时为 1.636 秒与 1.414 秒，减少约 13.6%。上述显存余量适用于本次长度、micro-batch 和无其它 cuda:1 作业的条件。

警告捕获覆盖加载、预热和三个测量步骤，并强制记录重复 warning；双 int8 捕获 4032 条 `MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization`，新方案为 0 条。计时过程中警告写入内存缓冲区，避免终端输出干扰。

原始数据：[普通 prompt](diagnostics/teacher_residency_benchmark.json)、[全部 prompt 满长度](diagnostics/teacher_residency_full_length.json)。

## 配置与复现

`configs/mopd/mopd_offtheshelf_qwen3.yaml` 已设为 Thinking bf16 + Instruct bf16 + X-Coder 4bit NF4；`max_sample_weight=4.0`。Instruct 使用 bf16 消除了该教师的量化误差；X-Coder 仍有 NF4 量化误差，此次取舍由同时驻留显存和实测速度支持。

```bash
source scripts/env.sh
uv run --extra train --extra eval python scripts/diagnose_teacher_boundaries.py math --device cuda:0 --output docs/diagnostics/math_2194_boundary_fix.json
source scripts/env.sh
uv run --extra train --extra eval python scripts/diagnose_teacher_boundaries.py benchmark --device cuda:1 --repeats 3 --output docs/diagnostics/teacher_residency_benchmark.json
source scripts/env.sh
uv run --extra train --extra eval python scripts/diagnose_teacher_boundaries.py benchmark --device cuda:1 --full-prompts --repeats 3 --output docs/diagnostics/teacher_residency_full_length.json
source scripts/env.sh
uv run --extra train --extra eval --extra dev python -m pytest -v
```
