# QueryForge

Fine-tuning a small open model for **text-to-SQL on the [BIRD](https://bird-bench.github.io/) benchmark**, using QLoRA supervised fine-tuning (SFT) followed by GRPO (reinforcement learning with execution-based rewards).

> **Status: work in progress.** The notebooks are chronological, one per day of experiments. I'll restructure the repo into proper modules once the pipeline settles.

## Model selection

Before picking a base model, I ran a quick screening pass of three candidates on BIRD (simple and moderate splits) and on xLAM function-calling tasks. Each group had 100 greedy samples, plus 20 prompts × 8 rollouts to estimate GRPO signal.

| Model | BIRD simple (greedy) | BIRD moderate (greedy) | BIRD moderate pass@8 |
|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | 63% | 47% | 45% |
| Qwen2.5-Coder-7B-Instruct | 65% | 48% | 45% |
| Qwen3-8B | 52% | 28% | 30% |

I chose **Qwen3-4B-Instruct-2507**. It matches the 7B coder model at about half the size and leaves more headroom for RL on a single GPU.

Script and raw results are in [`BIRD_model_selection_experiment_results/`](BIRD_model_selection_experiment_results/).

## Progress

| Notebook | What it does |
|---|---|
| `QueryForge_Day1_Baseline.ipynb` | Prompt format, schema serialization, and an execution-accuracy evaluator. Baseline numbers for the base model. |
| `QueryForge_Day2_QLoRA.ipynb` | QLoRA SFT on about 1.9k BIRD training examples. Covers row-identity checks, assistant-only loss masking, and dynamic padding. |
| `QueryForge_Day3_SFT_Evaluation - Task1-3.ipynb` | Evaluates the SFT adapter against the base model. |
| `QueryForge_Day3_SFT_Evaluation - Task4-end - vLLM.ipynb` | Same evaluation, switched to vLLM partway through for fast rollouts, plus a GRPO readiness check. |

## Results so far

**SFT vs base** (execution accuracy, 98 scorable dev examples):

| | Matches | Accuracy |
|---|---|---|
| Base | 57 / 98 | 58.2% |
| SFT (about 1.9k examples) | 56 / 98 | 57.1% |

SFT did **not** help: it was 1.0 point lower, with 7 wins vs 8 regressions, and prediction errors rose from 1 to 6. My read is that about 1.9k examples isn't enough to move a strong instruct model, and it may be learning surface format more than SQL reasoning.

**GRPO readiness** (200 prompts × 8 vLLM rollouts, 179 scorable):

| Metric | Value |
|---|---|
| First-sample success | 37.4% |
| pass@8 | 66.5% |
| Mixed-reward groups | **54.2%** |
| All wrong / all correct | 60 / 22 |

GRPO only learns from groups where some rollouts succeed and some fail. More than half the prompts fall in that range, so there's a healthy training signal to work with.

## Next steps

-  Scale SFT data from about 1.9k to 5–6k examples and re-evaluate
-  Run GRPO from the better of base or SFT, with an execution-match reward
-  Evaluate on the full BIRD dev set
-  Refactor the notebooks into `src/` with reusable data, train, and eval modules

## Stack

Qwen3-4B-Instruct-2507 · PyTorch · Hugging Face Transformers / PEFT (QLoRA) · vLLM · SQLite (BIRD databases)