# OPD-Lab: On-Policy Distillation & Multi-Teacher OPD (MOPD) Experiment Suite

针对 **~4B 规模 Qwen3 模型** 设计的轻量、模块化、严格对齐控制变量的 **On-Policy Distillation (OPD)** 及其核心变体（特别是 **MOPD / Open-MOPD / DN-MOPD / CA-MOPD** 与 **OPSD / DAPD / GKD**）实验对比框架。

---

## 1. 支持的算法与基线全景

所有算法共用同一套数据采样器、Token 级对齐切分（杜绝 BPE 重分词边界偏移）、确定性验证器（Math / Code / IFEval）以及在线诊断探针：

| 类别 | `algorithm.name` | 对应论文 / 核心机制 |
| :--- | :--- | :--- |
| **Off-Policy 基线** | `off_policy_sft` | 静态教师轨迹 SFT（用于复现 Exposure Bias 与跨领域遗忘） |
| **RLVR 基线 / 训专家** | `grpo_rlvr` | 标准 GRPO/DAPO（既可单域训练 Math/Code/IF 专家教师，也可跑 `Mix-RL` 多域混合 RL 基线） |
| **参数融合基线** | `scripts/merge_teachers.py` | 支持 `linear` / `task_arithmetic` / `ties` 权重空间合并（MOPD `Param-Merge` 基线及 CA-MOPD 初始化） |
| **单教师 Advantage-OPD** | `opd_pg_reverse_kl` | Thinking Machines Lab / MiMo 范式：$\hat{A}_t = \text{sg}[\log \pi_T(y_t) - \log \pi_\theta(y_t)]$，支持对比 $\gamma=0$ vs $\gamma>0$ 与 **TIP** 重要 Token 筛选 |
| **单教师 Logit-OPD** | `opd_logit_kl` | Qwen3 / GKD 范式：支持 `forward_kl` / `reverse_kl` / `jsd`（广义 JSD）、Top-K + Tail 概率单纯形截断、On/Off-Policy 混合比例 $\lambda$ |
| **RL + OPD 混合** | `opd_hybrid_rlvr` | 序列级可验证奖励 GRPO 优势 + 稠密 Token 级教师 Reverse-KL 塑形 |
| **无外部教师自蒸馏** | `opsd` / `dapd` | OPSD（特权答案提示自蒸馏）与 **DAPD**（双锚定策略蒸馏，消除 *Privilege Illusion* 特权幻觉） |
| **多教师原生 MOPD** | `mopd_naive` | MiMo-V2-Flash / MOPD 原生路由蒸馏（等比例采 Prompt，可复现长思维链挤压简短 IF 领域的 Token 预算饥饿现象） |
| **Open-MOPD** | `open_mopd` | 清华 AIR & ByteDance Seed 三大改进开关：`token_share_balancing` + `gap_aware_budget` + `student_reward_refresh` |
| **DN-MOPD** | `dn_mopd` | Domain-Normalized MOPD：按各领域优势标准差 EMA 归一化，防止高尖锐度领域主导 AdamW 步长 |
| **CA-MOPD** | `ca_mopd` | Capability-Aware MOPD：Task-Arithmetic 融合初始化 + 基于验证器真实能力差距 $\max(0, V(T_d)-V(\pi_\theta, d))$ 动态缩放蒸馏强度 |

---

## 2. 服务器快速上手流程

### Step 1: 安装环境
```bash
# 安装 uv（若尚未安装）
# curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建项目 .venv 并安装训练、评测与测试依赖
uv sync --extra train --extra eval --extra dev
```

依赖统一维护在 `pyproject.toml`，Python 默认使用 3.12。
首次在可联网环境运行 `uv lock` 生成 `uv.lock` 并将其提交到版本控制；
之后使用 `uv sync --locked --extra train --extra eval --extra dev` 按锁文件安装。
所有命令通过 `uv run` 使用项目 `.venv`，无需激活 Conda 环境。
仅做本地核心测试时，运行 `uv sync --extra dev` 即可。
`fast` 扩展依赖包含需要 CUDA 编译环境的组件，按需单独安装。

### Step 2: 下载推荐的 Qwen3-4B 模型、训练数据集与评测 Benchmark
```bash
# 先预览下载清单
uv run --extra train --extra eval python scripts/download_assets.py --dry-run --include-8b-teacher

# 在服务器上正式下载（国内服务器可加 --hf-mirror 自动走 hf-mirror.com）
uv run --extra train --extra eval python scripts/download_assets.py --subset all --include-8b-teacher --hf-mirror
```

### Step 3: 构建统一训练/验证集（支持开源转换 & 合成生成）
```bash
# 方式 A：转换开源黄金组合 DAPO-Math-17k + KodCode-V1 + RLVR-IFeval
uv run --extra train --extra eval python scripts/build_dataset.py --mode hf --n-math 4000 --n-code 4000 --n-if 4000 --eval-per-domain 100

# 方式 B：无网络本地快速生成可验证三领域合成数据集（用于冒烟测试或受控长度比实验）
uv run --extra train --extra eval python scripts/build_dataset.py --mode synthetic --n-math 200 --n-code 200 --n-if 200 --eval-per-domain 30

# （可选）为 Off-Policy SFT 生成静态教师轨迹，并按学生 pass@4 难度过滤掉全对/全错样本
uv run --extra train --extra eval python scripts/generate_teacher_data.py \
  --input data/processed/train_mixed.jsonl \
  --output data/processed/train_mixed_with_teacher.jsonl \
  --student-for-difficulty Qwen/Qwen3-4B \
  --min-pass-rate 0.05 --max-pass-rate 0.85 \
  --teacher-map math=Qwen/Qwen3-4B-Thinking-2507 code=IIGroup/X-Coder-RL-Qwen3-8B if=Qwen/Qwen3-4B-Instruct-2507
```

### Step 4: 运行训练与消融实验（针对 2x / 4x RTX 4090 24G 已调优）
```bash
# 路线 1A（稳定 2 张 4090 24G：cuda:0 跑 LoRA 学生，cuda:1 流式承载 3 位专家，防 OOM）
uv run --extra train --extra eval python scripts/train.py --config configs/mopd/mopd_offtheshelf_qwen3.yaml

# 路线 1B（有 4 张 4090 24G 时：4 卡各常驻 1 个模型 + 8-bit AdamW 全参微调，零切换开销）
uv run --extra train --extra eval python scripts/train.py --config configs/mopd/mopd_offtheshelf_4gpu_4090.yaml

# 路线 2（标准论文复现协议：先用 GRPO 训 3 个 4B 领域专家，再跑完整 MOPD 对比矩阵）
uv run --extra train --extra eval python scripts/train.py --config configs/baselines/grpo_teacher_math.yaml
uv run --extra train --extra eval python scripts/train.py --config configs/baselines/grpo_teacher_code.yaml
uv run --extra train --extra eval python scripts/train.py --config configs/baselines/grpo_teacher_if.yaml
bash scripts/run_mopd_suite.sh
```

### Step 5: 统一评测与计算 NCIS / Headroom Recovery Ratio
```bash
uv run --extra train --extra eval python scripts/evaluate.py --checkpoints \
  Base=Qwen/Qwen3-4B \
  VanillaMOPD=outputs/mopd_naive/checkpoint-final \
  OpenMOPD=outputs/open_mopd_full/checkpoint-final \
  CAMOPD=outputs/ca_mopd/checkpoint-final
```

---

## 3. 本地单元测试
无需 GPU 或大模型权重即可验证所有核心数学算子、采样预算均衡器、验证器与 YAML 配置：
```bash
uv run --extra dev pytest -q
```
