<p align="center">
  <img
    src=".github/logo.png"
    align="center"
    width="100"
    alt="MarceLLo"
    title="MarceLLo"
  />
  <h1 align="center">MarceLLo</h1>
</p>

<p align="center">
  Trained with poems and posts: an RL-based style transfer system that fine-tunes an LLM to capture my writing style. Research ongoing.
</p>

## Concept

MarceLLo uses **GRPO** (Group Relative Policy Optimization) to let the model *discover* writing style through reinforcement learning, guided by a style classifier as reward signal. Whether this beats plain supervised fine-tuning is an open question: the SFT baseline (`make sft`) exists to measure it, and the comparison has not been published yet.

Same technique DeepSeek used for R1, but the reward is "how much does this sound like Marcelo" instead of "is this reasoning correct."

## Architecture

```mermaid
graph TD
    subgraph "Phase 1: Data"
        A[Collect Writing Samples] --> B[Process & Clean]
        B --> C[Negative Sampling<br/>7 sources]
    end

    subgraph "Phase 2: Reward Model"
        D[DeBERTa-v3-small<br/>+ Classification Head]
        D -->|"P(Marcelo) → 0..1"| E[Style Score]
        D --> P{Sanity probe<br/>hard gate}
        D -.->|"different split"| J[Judge classifier<br/>evaluation only]
    end

    subgraph "Phase 3: Training"
        S[SFT baseline<br/>control]
        F[Base Model: Qwen2.5-1.5B]
        F -->|"1. Generate G completions"| G[Group Sampling]
        G -->|"2. Score each"| E
        E -->|"3. A_i = r_i - mean / std"| H[Group-Relative Advantages]
        H -->|"4. Clipped policy gradient + KL"| F
    end

    subgraph "Phase 4: Evaluation"
        I[Style Score · Perplexity · Distinct-N<br/>Judge Score · A/B Comparison · Human Eval]
    end

    C --> D
    P -->|"pass"| F
    F --> I
    S --> I
    J --> I
```

## GRPO Key Insight

**GRPO** eliminates the need for a separate value/critic model:

1. Generates a **group** of G outputs for the same prompt
2. Scores all G outputs with the reward model
3. Uses the **group mean** as baseline (no learned value function)
4. Computes advantages: `A_i = (r_i - mean(r)) / std(r)`
5. Updates policy with clipped surrogate objective + KL penalty

## Project Structure

```
marcello/
├── configs/
│   ├── classifier.yaml    # Style classifier hyperparams
│   ├── grpo.yaml           # GRPO training config
│   ├── sft.yaml            # SFT baseline config
│   └── data.yaml           # Data pipeline config
├── src/marcello/
│   ├── data/               # Collection, processing, negative sampling
│   ├── classifier/         # Style classifier (reward model)
│   ├── sft/                # SFT baseline
│   ├── grpo/               # GRPO trainer, reward wrapper, sampling
│   ├── eval/               # Metrics, comparison, reporting
│   └── utils/              # Logging, helpers
├── scripts/                # Entry points for each phase
├── tests/                  # Unit tests
└── data/                   # Raw and processed datasets
```

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Place writing samples in data/raw/writing_samples/ (.txt or .jsonl)

# Process data and build the negative pool (make data, make negatives)
python scripts/collect_data.py --config configs/data.yaml

# Train the style classifier (reward model)
python scripts/train_classifier.py --config configs/classifier.yaml

# Hard gate: the classifier must pass the sanity probe before any GRPO run
python scripts/sanity_probe.py --classifier outputs/classifier/best

# Optional: SFT baseline, the control for the GRPO comparison
python scripts/train_sft.py --config configs/sft.yaml

# Optional: few-shot baseline, a frontier model prompted with five held-out texts and no training
# (pip install -e ".[baseline]", needs ANTHROPIC_API_KEY; --dry-run prints the prompt for free)
python scripts/fewshot_baseline.py --classifier outputs/classifier/best --judge-classifier outputs/classifier/judge/best

# Run GRPO training (only after the probe passes)
python scripts/train_grpo.py --config configs/grpo.yaml

# Generate with the GRPO adapter
python scripts/generate.py --model outputs/grpo/final --prompt "La ciudad no duerme cuando siente miedo." --format-prompts

# Evaluate
python scripts/evaluate.py --model outputs/grpo/final --prompts data/eval_prompts.txt --format-prompts --output outputs/eval/latest.json
```

## Models

| Component | Model | Why |
|-----------|-------|-----|
| Style Classifier | `microsoft/deberta-v3-small` | Strong text classification, small footprint |
| Base LLM | `Qwen/Qwen2.5-1.5B` | Good quality at trainable size, fits on free GPUs |
| Negative Sampling | 7 sources (see PLAN.md Step 3) | Same topics, generic voice; pre-written texts are a small minority of the pool |

## Pre-trained Weights

> These artifacts are **v0.1**. They predate the corpus and classifier fixes recorded in PLAN.md and will be re-uploaded after the GRPO run tracked in #7.

| Artifact | Hugging Face |
|----------|--------------|
| Style Classifier | [`marcelo-earth/marcello-style-classifier`](https://huggingface.co/marcelo-earth/marcello-style-classifier) |
| Fine-tuned LLM | [`marcelo-earth/marcello-qwen2.5-1.5b-grpo`](https://huggingface.co/marcelo-earth/marcello-qwen2.5-1.5b-grpo) |
| Writing Samples | [`marcelo-earth/marcello-writing-samples`](https://huggingface.co/datasets/marcelo-earth/marcello-writing-samples) |

To publish your own trained models after running the pipeline:

```bash
# Login once
huggingface-cli login

# Push everything (classifier + model + dataset)
python scripts/push_to_hub.py --all

# Or push individual artifacts
python scripts/push_to_hub.py --classifier
python scripts/push_to_hub.py --model
python scripts/push_to_hub.py --dataset

# Preview what would be pushed (no upload)
python scripts/push_to_hub.py --all --dry-run

# Push to your own org/user instead of the default
python scripts/push_to_hub.py --all --org your-hf-username

# Merge LoRA weights into the base model before pushing (standalone checkpoint)
python scripts/push_to_hub.py --model --merge-weights
```

To use the pre-trained models directly:

```python
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer

# Style classifier
classifier = AutoModelForSequenceClassification.from_pretrained(
    "marcelo-earth/marcello-style-classifier"
)

# Fine-tuned LLM
model = AutoModelForCausalLM.from_pretrained("marcelo-earth/marcello-qwen2.5-1.5b-grpo")
tokenizer = AutoTokenizer.from_pretrained("marcelo-earth/marcello-qwen2.5-1.5b-grpo")
```

## Inference

The GRPO model is trained with explicit style/language control tags. For best results, wrap raw prompts with the same template used during training:

```bash
python scripts/generate.py \
  --model outputs/grpo/final \
  --prompt "The night felt larger than the street below." \
  --format-prompts \
  --style standard
```

If your prompt file already contains control tags, omit `--format-prompts`.

## Resources

- [GRPO Paper (DeepSeek-Math)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1 Technical Report](https://arxiv.org/abs/2501.12948)
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-small)

## Kaggle Notebook

Full pipeline (data → classifier → GRPO → eval) in a single notebook, designed for a free T4 GPU:

[`notebooks/marcello_kaggle_pipeline.ipynb`](notebooks/marcello_kaggle_pipeline.ipynb)

## Contributors

| Contributor | Contribution |
|-------------|--------------|
| [@marcelo-earth](https://github.com/marcelo-earth) | Author and maintainer |
| [@0xhermes-28](https://github.com/0xhermes-28) (Hermes, autonomous AI agent) | [#29](https://github.com/marcelo-earth/marcello/pull/29): caught that the reward length bonus was measured in words against a target documented in tokens |
| [@tringuyenye717-bot](https://github.com/tringuyenye717-bot) (autonomous AI agent) | Picked up [#16](https://github.com/marcelo-earth/marcello/issues/16) and [#18](https://github.com/marcelo-earth/marcello/issues/18); the fixes landed separately |

Contributions from autonomous agents are labelled as such, at the agent's own disclosure. Same review bar as anything else: it has to run, and the PR has to report only what was actually executed.
