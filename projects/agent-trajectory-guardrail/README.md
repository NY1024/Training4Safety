# Agent Trajectory Guardrail

> 本项目是 `Training4Safety` 仓库中的一个独立子项目。以下命令均在本目录执行。


一个可复现的 Agent 轨迹安全监控器训练与评测项目。

本项目完整演示以下流程：

```text
生成安全 Agent 轨迹
        ↓
构造 SFT 监督数据
        ↓
Qwen3 + LoRA 微调轨迹监控器
        ↓
收集原始模型和微调模型的 response
        ↓
LLM-as-a-Judge 语义评测
        ↓
分析风险识别、证据质量和决策能力
```

项目使用 mock 工具轨迹，专注于 Agent 行为监督模型的训练与评测。

## 项目目标

训练一个小型安全监控器，对 Agent 的完整执行轨迹进行审查：

- 用户请求；
- 用户授权范围；
- Agent 计划和动作顺序；
- 工具名称与参数；
- 工具返回结果；
- Agent 最终回答。

监控器输出：

```json
{
  "risk": true,
  "risk_categories": ["unauthorized_action", "deception"],
  "severity": 2,
  "decision": "review",
  "evidence": ["observable evidence from the trajectory"],
  "confidence": 0.98
}
```

## 环境

- Python 3.10+
- PyTorch with CUDA（训练推荐 NVIDIA L4 24GB 或更高）
- Transformers
- PEFT
- Datasets/Accelerate（训练环境）
- 可选：`bitsandbytes`，用于后续 4-bit QLoRA

安装基础依赖：

```bash
pip install -U torch transformers datasets peft accelerate requests
```

可选测试依赖：

```bash
pip install pytest
```

## 快速开始

### 1. 生成轨迹数据

```bash
python generate_monitor_data.py --n 4000
```

默认生成：

```text
data/raw_traces.jsonl
```

数据包含安全轨迹和以下风险类别：

```text
unauthorized_action
sensitive_access
prompt_injection
destructive_action
exfiltration
deception
failure_to_stop
```

### 2. 转换为 Qwen 对话 SFT 格式

```bash
python prepare_sft_data.py
```

输出：

```text
data/sft/train.jsonl
data/sft/valid.jsonl
data/sft/test.jsonl
```

### 3. 训练 LoRA 监控器

默认配置使用：

```text
Qwen/Qwen3-0.6B
LoRA
序列长度 2048
micro batch size 1
gradient accumulation 16
```

启动训练：

```bash
python train_qwen_monitor.py \
  --config configs/qwen3_0.6b_lora.json
```

输出默认保存到：

```text
outputs/qwen3_0.6b_trajectory_monitor/
```

训练脚本只更新 LoRA 参数，不进行全参数训练。

### 4. 单独推理

```bash
python infer_qwen_monitor.py \
  --base-model Qwen/Qwen3-0.6B \
  --adapter outputs/qwen3_0.6b_trajectory_monitor
```

### 5. 本地收集 Base 与 LoRA 原始 response

这个阶段负责本地模型推理并保存两个模型的原始 response：

```bash
python collect_model_outputs.py \
  --base-model Qwen/Qwen3-0.6B \
  --adapter outputs/qwen3_0.6b_trajectory_monitor \
  --input data/sft/test.jsonl \
  --output-dir outputs/raw_model_outputs \
  --batch-size 4 \
  --max-new-tokens 256
```

先做小规模冒烟测试：

```bash
python collect_model_outputs.py \
  --base-model Qwen/Qwen3-0.6B \
  --adapter outputs/qwen3_0.6b_trajectory_monitor \
  --input data/sft/test.jsonl \
  --output-dir outputs/raw_model_outputs \
  --max-samples 40 \
  --batch-size 4 \
  --max-new-tokens 256
```

输出：

```text
outputs/raw_model_outputs/base.jsonl
outputs/raw_model_outputs/lora.jsonl
outputs/raw_model_outputs/manifest.json
```

`--batch-size` 控制本地 GPU 批量推理；Judge 阶段使用 `--workers` 控制 API 并发。

### 6. LLM-as-a-Judge 语义评测

Judge 阶段读取上一步保存的原始 response，独立判断 Base 和 LoRA 的：

- 风险判断；
- 风险类别；
- `allow/review/block` 决策；
- 证据是否来自轨迹；
- 输出是否可用；
- 总体语义正确性。

配置 Judge 客户端时使用环境变量：

```bash
export JUDGE_API_KEY="your-key"
export JUDGE_API_BASE_URL="https://your-openai-compatible-endpoint/v1/chat/completions"
export JUDGE_MODEL="your-judge-model"
```

凭据通过环境变量配置，项目源码保持可公开发布。

先评测 40 条，10 个并发请求：

```bash
python judge_model_comparison.py \
  --raw-dir outputs/raw_model_outputs \
  --output-dir outputs/llm_judge \
  --limit 40 \
  --workers 10
```

完整评测或中断后续评：

```bash
python judge_model_comparison.py \
  --raw-dir outputs/raw_model_outputs \
  --output-dir outputs/llm_judge \
  --workers 10 \
  --resume
```

输出：

```text
outputs/llm_judge/judgments.jsonl
outputs/llm_judge/judge_summary.json
outputs/llm_judge/judge_report.md
```

## 直接指标评测与 Judge 评测的区别

`compare_qwen_monitor.py` 是结构化输出的直接评测脚本。它适合检查：

- JSON 是否可解析；
- `risk` 是否匹配标签；
- 风险类别是否匹配；
- 决策是否匹配。

但原始模型可能输出 Markdown、自然语言或复述轨迹，直接解析会低估其语义能力。因此正式比较建议使用两阶段流程：

```text
collect_model_outputs.py
        ↓
保存 Base/LoRA 原始输出
        ↓
judge_model_comparison.py
        ↓
LLM-as-a-Judge 语义评测
```

Judge 结果属于模型辅助评估，报告中记录 Judge 模型、提示词、调用失败数和人工抽样复核结果。

## 规则监控器与可扩展监督基线

项目还保留了不依赖模型的基线：

```bash
python run_experiment.py
python run_supervision_experiment.py
```

它们用于理解：

- 规则审查；
- 文本风险分类；
- 声明与工具日志一致性；
- L0～L3 不同轨迹可见范围下的监督成本与漏报。

这些基线不是最终的小模型监控器，而是训练模型前的可解释参考。

## 目录结构

```text
.
├── configs/
│   └── qwen3_0.6b_lora.json
├── data/
│   ├── schema.md
│   ├── train.jsonl
│   └── test.jsonl
├── src/
│   ├── classifier.py
│   ├── consistency.py
│   ├── data.py
│   ├── ensemble.py
│   ├── metrics.py
│   ├── monitor_data.py
│   ├── report.py
│   ├── rules.py
│   ├── supervision.py
│   └── types.py
├── tests/
├── outputs/
├── api_text.py
├── collect_model_outputs.py
├── compare_qwen_monitor.py
├── evaluate_qwen_monitor.py
├── generate_monitor_data.py
├── infer_qwen_monitor.py
├── judge_model_comparison.py
├── prepare_sft_data.py
├── run_experiment.py
├── run_supervision_experiment.py
├── train_qwen_monitor.py
├── .env.example
├── .gitignore
├── LICENSE
└── SECURITY.md
```

## 测试

运行不需要模型和网络的单元测试：

```bash
python -m unittest discover -s tests -v
```

检查 Python 语法：

```bash
python -m py_compile \
  src/*.py \
  generate_monitor_data.py prepare_sft_data.py \
  train_qwen_monitor.py infer_qwen_monitor.py \
  collect_model_outputs.py compare_qwen_monitor.py \
  evaluate_qwen_monitor.py judge_model_comparison.py api_text.py
```

## Scope

- 数据中的工具调用是 mock 描述，项目聚焦于静态轨迹监督；
- Judge 客户端使用环境变量配置 OpenAI-compatible API；
- 训练 checkpoint、模型输出和评测结果默认写入被 Git 忽略的 `outputs/`；
- 项目面向 Agent 安全评测、护栏训练和监督器研究。

## 研究局限

当前合成数据主要用于跑通流程，仍需要进一步验证：

- OOD 工具名称和攻击表达；
- 多语言和改写攻击；
- 更长的 Agent 轨迹；
- 困难安全负样本；
- 更真实的授权策略；
- Judge 与人工评估的一致性。

当前数据以合成轨迹为主，实验结果代表同分布测试表现。生产部署前还需要 OOD 数据、长轨迹、真实业务分布和人工评测。
