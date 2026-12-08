# Qwen3-4B MOPD 实证诊断报告

后续勘误：[教师边界修复复测](TEACHER_BOUNDARY_RECHECK.md) 修复了 Thinking 模板 prefill 与 response 的重复拼接，以及教师 prompt 被学生实际长度误裁的问题。本文保留首次诊断的历史测量；math 的 `-26.60 nats` 已确认来自重复边界，修复后消失。当前教师配置以复测报告为准。

诊断使用本地下载模型、现有 checkpoint 和 benchmark 数据。快速生成诊断对每个模型、每个域抽取 10 条，设置 `max_new_tokens=512`；它适合查截断和输出格式，不能代替 Math500/LiveCodeBench 的正式分数，因为正式推理上限为 2048–3072。模板与 logprob 检查另使用 3 条真实 rollout（每域 1 条）。量化误差是在真实参考响应 token 上测得，每个量化教师各抽 1 条。

## 1. Chat template 与教师打分前缀

四个 tokenizer 的 `get_vocab()` 完全相同，可以直接用学生生成的 response token IDs 做教师打分。生成头的实际 `apply_chat_template` 输出如下：

| 模型 | `enable_thinking=True` 尾部 | `enable_thinking=False` 尾部 |
|---|---|---|
| Qwen3-4B | `<|im_start|>assistant\n` | `<|im_start|>assistant\n<think>\n\n</think>\n\n` |
| Qwen3-4B-Thinking-2507 | `<|im_start|>assistant\n<think>\n` | `<|im_start|>assistant\n<think>\n` |
| X-Coder-RL-Qwen3-8B | `<|im_start|>assistant\n` | `<|im_start|>assistant\n<think>\n\n</think>\n\n` |
| Qwen3-4B-Instruct-2507 | `<|im_start|>assistant\n` | `<|im_start|>assistant\n` |

因此，原训练中 math/code 学生 prompt 与 Thinking-2507/X-Coder 教师 prompt 不同；IFEval 学生的 `False` prompt 带空 `<think>` 块，Instruct 教师则不带。原 `MultiTeacherPool` 把学生的 `[prompt || response]` 原样交给教师打分，`TeacherSpec.enable_thinking` 没有用于本地教师前缀。现已改为按每位教师自己的 tokenizer、模板和 `enable_thinking` 重新构造 `[teacher_prompt_ids || 同一组 response_ids]`，并校验师生词表映射一致。

模板差异会改变 logprob，但抽样中极端 gap 也不全由模板造成。3 条生成 rollout 的 `teacher_logprob - student_logprob` 统计如下；“原共享前缀”复现旧教师打分方式：

| 域 / token 数 | 前缀 | mean | std | p95 | p99 | min | max | `|gap|>10` 比例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| math / 128 | 教师自身 | -0.658 | 2.684 | 0.001 | 0.142 | -26.596 | 0.505 | 1.56% |
| math / 128 | 原共享学生前缀 | -0.455 | 1.359 | 0.001 | 0.141 | -9.921 | 0.344 | 0% |
| code / 128 | 教师自身 | -1.105 | 2.903 | 0.003 | 0.862 | -23.875 | 1.310 | 1.56% |
| code / 128 | 原共享学生前缀 | -1.095 | 2.883 | 0.003 | 0.862 | -23.875 | 1.310 | 1.56% |
| if / 74 | 教师自身 | -0.298 | 0.939 | 0.008 | 0.109 | -6.559 | 0.125 | 0% |
| if / 74 | 原共享学生前缀 | -0.324 | 1.039 | 0.007 | 0.110 | -6.941 | 0.126 | 0% |

教师前缀修正后 math gap 的最小值从 `-9.92` 变成 `-26.60`，但 code gap 几乎没变。因此模板错配是明确 bug，却不能把所有 ±10–20 nats 尖峰都归因于它；教师和学生对特定生成 token 的偏好差异仍然很大。advantage 裁剪对这些剩余尖峰有直接保护作用。

## 2. 梯度累积归一化

原实现每个 micro-batch 都除以本地 `sum(mask × sample_weight)`，trainer 再对 micro-batch 均值做 `/ n_chunks`。这使同一 micro-batch 内的恒定权重抵消，也会让短的最后一个 micro-batch 获得与前面整批相当的总权重。

现由 trainer 在 rollout batch 上一次性计算 `total_eff_tokens = sum(active_mask × sample_weight)`，PG、KL anchor 和 chunked logit distillation 都用该公共分母。每个 micro-batch 反向传播自身的全局归一化 loss contribution，训练指标也会在所有 micro-batch 间正确聚合。新增测试验证分块累积梯度与全 batch 梯度一致，并验证短尾 micro-batch 不会被等权放大。

## 3. 512-token 快速生成筛查

下表是同一批 10 条的准确率、触及 512 token 上限的比例，以及输出包含未闭合 `<think>` 的比例。math/code 的 512 上限明显太短，故 0% 不能解释为正式 benchmark 能力；这些结果主要证明推理链会被快速上限截断。

| 模型 | math500 acc / cap / 未闭合 think† | code acc / cap / 未闭合 think† | IFEval acc / cap / 未闭合 think† |
|---|---|---|---|
| StudentInit | 0% / 100% / 100% | 0% / 100% / 100% | 60% / 10% / 0% |
| VanillaMOPD_100 | 0% / 100% / 0% | 0% / 100% / 0% | 70% / 20% / 0% |
| OpenMOPD_Full_100 | 0% / 100% / 100% | 0% / 100% / 100% | 60% / 20% / 0% |
| MathTeacher (Thinking-2507) | 0% / 100% / 0% | 0% / 100% / 0% | 20% / 100% / 0% |
| CodeTeacher (X-Coder-RL-8B) | 0% / 100% / 100% | 0% / 100% / 80% | 0% / 100% / 0% |
| IFTeacher (Instruct-2507) | 70% / 30% / 0% | 20% / 70% / 0% | 70% / 10% / 0% |

†“未闭合 think”统计的是生成 response 文本中出现 `<think>` 但没有 `</think>` 的比例。Thinking-2507 的模板会在 prompt 中预先打开 `<think>`，而本轮快速脚本没有保存每一条完整 prompt/response，故其 response 不含起始 token 时可能低估了该教师的未闭合比例。`cap` 列独立报告到达 512-token 上限的比例。

当前本地配置与实验记录指向的三位教师分别为 Thinking-2507、X-Coder-RL-8B、Instruct-2507；没有找到额外的 `outputs/teachers/*` 微调教师 checkpoint。相同 512-token 口径下，IFEval 专家 Instruct 得分 70%，与 StudentInit 60% 相比高 10 个百分点；数学和代码专家分别为 0% 和 0%，无法证明其显著高于学生，因为学生和教师的推理输出都被该上限截断。该筛查不能替代教师的 2048/3072-token 正式评测。

OpenMOPD_Full_100 的 IFEval 抽样为 6/10。失败样例主要是格式约束错误，不是复读或输出过长：

- `if_5` 要求恰好 3 个 Markdown bullet，输出实际有 6 个 bullet，并在答案中声称符合格式。
- `if_6` 要求全大写的两段 critique；输出有两个段落标签，但仍包含 15 个小写字符，例如 `Viable` 中的小写 `i`。
- `if_7` 要求整个简历用双引号包裹且全大写词少于 10 个；输出没有包住全文，检测到 35 个全大写词。

现有 `eval_history.jsonl` 的较小内部验证切片也显示 Open-MOPD Full 在 step 100 的 math/code/if 分数为 `0% / 17.6% / 72.7%`；VanillaMOPD_100 为 `10% / 0% / 100%`。这些切片分别只有少量样本，方向与用户报告的 IFEval 回落一致，但不能替代完整基准结果。

样例输出及其余失败文本保存在 [diagnostics_quick_10.json](diagnostics/diagnostics_quick_10.json)。

## 4. NF4 量化误差与训练稳定性

在相同教师 prompt 和相同真实参考响应 token 上，比较 NF4/8-bit 与 bf16 的 token logprob：

| 教师 / token 数 | 量化 | mean abs error | abs error std | p95 | p99 | max | signed mean (quant − bf16) |
|---|---|---:|---:|---:|---:|---:|---:|
| X-Coder-RL-8B / 77 | NF4 | 0.226 | 0.791 | 0.929 | 2.480 | 6.104 | 0.080 |
| X-Coder-RL-8B / 77 | 8-bit | 0.145 | — | 0.565 | 2.397 | 3.900 | 0.013 |
| Instruct-2507 / 29 | NF4 | 0.991 | 1.490 | 3.745 | 3.760 | 5.066 | -0.421 |
| Instruct-2507 / 29 | 8-bit | 0.334 | — | 1.021 | 1.615 | 2.927 | -0.075 |

这是单条参考响应的漂移检查，不能代表全分布；但 IF 教师 NF4 样本上的误差已接近 1 nat/token，说明 4-bit teacher logprob 噪声不可忽略。8-bit 在这两条真实响应上都降低了误差，因此 off-the-shelf 配置已将两个量化教师调为 8-bit。8-bit Instruct 模型也可在独占 24GB 4090 上加载；多卡并存显存需按部署布局再确认。

现有 `metrics.jsonl` 中各组极值为：

| 实验 | approx KL 中位数 / p95 / max | clip fraction p95 / max | mean abs advantage max | staleness max-logprob-drift max |
|---|---:|---:|---:|---:|
| Vanilla MOPD | 0.00040 / 0.00170 / 0.00758 | 0.0056 / 0.0610 | 2.22 | 7.02 |
| Open-MOPD TSB | 0.00056 / 0.00408 / 0.348 | 0.0244 / 0.0833 | 10.06 | 9.62 |
| Open-MOPD Full | 0.00051 / 0.0328 / 1.992 | 0.1096 / 0.624 | 3.32 | 4.60 |
| DN/CA MOPD | 0.00051 / 0.0886 / 0.704 | 0.4258 / 0.624 | 4.17 | 3.97 |

最大异常出现在 TSB 第 32 步（KL 0.348、优势 10.06）、Open-MOPD Full 第 29 步（KL 1.992、clip fraction 0.624）和 DN/CA 第 21 步（KL 0.704、clip fraction 0.25）。这与 `2e-5` 学习率、局部归一化及缺少 token advantage 上限一致。训练的高 KL/clip 峰值是策略步长异常证据；它们并不单独证明策略已经完全塌缩。

## 5. 已实施修复

- 本地教师按各自模板生成教师前缀，保留学生 response token IDs，并检查师生完整词表映射相同。
- 所有 rollout micro-batch 用统一的全局有效加权 token 数归一化；修正累积指标。
- 新增 `token_advantage_clip=5.0` 和 `max_sample_weight=10.0`，并应用于初始优势、刷新优势和域权重。
- MOPD off-the-shelf 配置学习率从 `2e-5` 调至 `5e-6`。KL anchor 仍是可选项，配置系数大于 0 时沿用已有冻结初始策略参考模型。
- 两位量化教师从 4-bit NF4 改为 8-bit；单样本真实响应 logprob 误差都有下降。
- 新增全局 token 归一化梯度测试。

验证命令：`uv run --extra train --extra eval --extra dev python -m pytest -v`，20 项全部通过。

原始 logprob 抽样数据见 [diagnostics_logprob_alignment.json](diagnostics/diagnostics_logprob_alignment.json)。
