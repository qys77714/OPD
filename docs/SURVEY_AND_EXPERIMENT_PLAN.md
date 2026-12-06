# OPD 与 MOPD 全景调研及 Qwen-4B 实验验证方案

本文档系统梳理 2025–2026 年大模型后训练领域的 **On-Policy Distillation (OPD)** 及其核心变体（重点覆盖 **MOPD / Open-MOPD / DN-MOPD / CA-MOPD**、**OPSD / DAPD**、**GKD / TIP**），并给出与本仓库代码完全对齐的 **Qwen-4B 模型选型、数据集方案、评测 Benchmark 与论文核心结论（Insights）验证矩阵**。

---

## 一、OPD 及其主流变体技术脉络

传统后训练面临两难：**Off-Policy SFT/蒸馏**存在严重的分布偏移（Exposure Bias，推理时一旦偏离教师轨迹便误差累积）；**稀疏奖励强化学习（RLVR/GRPO）**虽在策略内采样，但数千个 Token 仅靠末尾一个标量奖励回传（信用分配瓶颈，采样效率低）。**OPD** 结合两者优势：**由学生模型自身在当前策略下采样轨迹（On-Policy Rollout），由教师模型在学生访问到的真实前缀上提供稠密的逐 Token 分布监督。**

```mermaid
flowchart TD
    Prompt["输入多领域 Prompt x (Math / Code / IF)"] --> Rollout["学生模型策略内采样 y ~ pi_student(. | x)"]
    Rollout --> Branch{"OPD 变体路由"}
    Branch -->|"单教师 Advantage-OPD"| AdvOPD["Thinking Machines / MiMo 范式: A_t = sg(log pi_T - log pi_S), gamma=0"]
    Branch -->|"单教师 Logit-OPD"| LogitOPD["Qwen3 / GKD 范式: Top-K + Tail 单纯形 FKL / RKL / JSD + TIP 筛选"]
    Branch -->|"无外部教师自蒸馏"| SelfOPD["OPSD / DAPD: 同一模型注入特权答案 C 作为教师 + 双锚定防特权幻觉"]
    Branch -->|"多专家能力融合 MOPD"| MOPD["MOPD 家族: 按领域路由至 Math / Code / IF 专家教师"]
    MOPD --> Fixes["2026 核心改进: Open-MOPD (Token预算均衡+Gap动态分配+奖励刷新) / DN-MOPD / CA-MOPD"]
```

### 核心论文流派与数学机制对比

| 范式 / 变体 | 代表工作 | 核心监督公式 / 机制 | 解决的核心痛点 |
| :--- | :--- | :--- | :--- |
| **Advantage-OPD** | Thinking Machines Lab (2025), MiMo-V2-Flash | 将逐 Token 对数概率差设为即时优势 `A_t = sg[log pi_T(y_t) - log pi_theta(y_t)]`，且折扣因子 `gamma = 0`，接入 PPO/DAPO 裁剪损失 | 无需存储全词表 Logits（显存极省）；`gamma=0` 消除未来奖励方差，梯度步数比 GRPO 少 7~10x |
| **Logit-OPD / GKD** | GKD (Agarwal et al.), Qwen3 Tech Report | 对学生采样状态直接对条件分布求导，最小化 `Forward KL`、`Reverse KL` 或广义 `JSD`（配 Top-K + Tail 桶近似） | 直接传递全词表/Top-K 暗知识（Dark Knowledge），支持混合比例 `lambda` 平滑过渡 Off/On-Policy |
| **TIP** | Token-Importance-Aware OPD (2026) | 仅保留熵或师生对数概率差排名 Top-q%（如 25%）的关键分叉 Token 计算蒸馏损失 | 剔除大量语法模板 Token 噪音，降低计算开销并防过拟合 |
| **OPSD & DAPD** | OPSD (Zhao et al., 2026), DAPD (2026) | 零外部大模型：以注入特权标准答案/解析 `C` 的分支监督无特权学生；**DAPD** 引入无特权锚点截断信息跳变 | 省去昂贵大模型教师；DAPD 解决 OPSD 的 **Privilege Illusion（特权幻觉）** |
| **Vanilla MOPD** | MOPD / MiMo-V2-Flash (2026) | 先分领域独立跑 RL 训出专精教师 `{T_math, T_code, T_if}`，再按样本领域路由计算 `A_t` | 解耦“能力生产”与“能力融合”，显著优于 `Mix-RL`、`Sequential-RL`、`Off-Policy SFT` 与权重平均 |
| **Open-MOPD** | 清华 AIR & ByteDance Seed (2026) | **1. Token-Share Balancing**（按有效 Token 量均衡预算）<br>**2. Gap-Aware Dynamic Budget**（向落后领域倾斜）<br>**3. Student Reward Refresh**（多轮小批次内步刷新 `log pi_theta`） | 揭示原生 MOPD 仅恢复 **35.6%** 潜力的真因**不是跨教师梯度冲突，而是长短序列导致的 Token 预算饥饿与奖励陈旧**；三项修复将潜力恢复率推升至 **83.4%** |
| **DN-MOPD & CA-MOPD** | DN-MOPD / CA-MOPD (2026) | **DN-MOPD**：按各领域优势标准差归一化；<br>**CA-MOPD**：`Task-Arithmetic` 融合初始化 + 按验证器真实能力差距动态缩放蒸馏强度 | 解决“行为分布差异 != 能力差距”导致的过度正则化 |

---

## 二、4B 级 Qwen 模型与同词表专家选型（针对 2x~4x RTX 4090 24G 优化）

`Qwen3-4B` 采用纯稠密 Transformer 架构（词表 `151,936`），与下列同系列专精模型 100% 共享词表：

| 角色定位 | HuggingFace Repo ID | 评测表现与选型理由 |
| :--- | :--- | :--- |
| **核心学生起点** | `Qwen/Qwen3-4B`（或 `Qwen/Qwen3-4B-Base`） | 初代通用基线（AIME25 65.6% / LCB v6 48.4%），在各领域均有清晰的提升空间（Headroom） |
| **数学推理专家** | `Qwen/Qwen3-4B-Thinking-2507` | AIME25 飙升至 **81.3%**（+15.7 分），但强制开启长 `<think>` 链 |
| **代码生成专家** | `IIGroup/X-Coder-RL-Qwen3-8B`（备选：`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`） | 基于 `Qwen3-8B` 经 GRPO 单元测试强化学习训练的纯正竞赛代码专家（LCB v5 62.9%），单张 24G 4090 即可装下 `bf16` 权重 |
| **精简指令专家** | `Qwen/Qwen3-4B-Instruct-2507` | 非思考模式快速精准指令专家（IFEval 83.4%~88.6%），回复简短无 `<think>` 冗余，与长思维链专家形成典型的序列长度张力 |

---

## 三、训练数据集与评测 Benchmark 选型

### 训练数据集（见 [`scripts/download_assets.py`](../scripts/download_assets.py)）
- **数学推理 (`math`)**：`BytedTsinghua-SIA/DAPO-Math-17k`
- **代码生成 (`code`)**：`KodCode/KodCode-V1`
- **指令遵循 (`if`)**：`allenai/RLVR-IFeval`

### 评测 Benchmark（见 [`scripts/evaluate.py`](../scripts/evaluate.py)）
- `HuggingFaceH4/MATH-500`、`Maxwell-Jia/AIME_2024`、`livecodebench/code_generation_lite`、`google/IFEval`
- 内置自动汇总 **NCIS（MOPD 指标）** 与 **HRR（Open-MOPD 潜力恢复率指标）**。
