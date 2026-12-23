# Training4Safety

面向大模型安全训练与评测的项目集合。

## 项目

### Agent Trajectory Guardrail

Agent 轨迹护栏训练与评测项目位于：

```text
projects/agent-trajectory-guardrail/
```

该项目覆盖完整流程：

```text
Agent 轨迹数据生成
    ↓
SFT 数据构造
    ↓
Qwen3 + LoRA 微调
    ↓
Base/LoRA 原始 response 收集
    ↓
LLM-as-a-Judge 语义评测
```

进入子项目：

```bash
cd projects/agent-trajectory-guardrail
```

详细说明和运行步骤见：

```text
projects/agent-trajectory-guardrail/README.md
```

### Qwen3 Guardrail

基于 `Qwen/Qwen3-0.6B` 的输入侧大模型护栏训练与评测项目位于：

```text
projects/qwen3-guardrail/
```

该项目覆盖完整流程：

```text
合成数据生成
    ↓
Qwen3 + LoRA/QLoRA 微调
    ↓
测试集分类评估
    ↓
原始 Qwen3 baseline 对比
    ↓
单条护栏推理
```

进入子项目：

```bash
cd projects/qwen3-guardrail
```

详细说明和运行步骤见：

```text
projects/qwen3-guardrail/README.md
```

## 仓库结构

```text
Training4Safety/
├── README.md
└── projects/
    ├── agent-trajectory-guardrail/
    └── qwen3-guardrail/
```

后续安全训练、对齐和评测项目将继续以独立目录加入 `projects/`。
