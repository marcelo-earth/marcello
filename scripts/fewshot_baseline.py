"""Few-shot prompting baseline: a frontier model imitating the voice with no training.

Builds one prompt from N real texts, asks the model to continue each evaluation
seed in that voice, and writes the result in the same JSON shape
``scripts/evaluate.py`` produces. The few-shot run sits in the ``grpo_*`` slots,
so ``compare_runs.py`` and ``build_human_eval.py`` read it unchanged.

Leakage: the judge classifier (``make judge``) trains on train+val re-split with
seed 1337. The examples are drawn only from that split's held-out side, so the
judge never trained on a text the model was shown. They are also kept out of
``data/processed/val``, which is the pool of real texts for the human eval form.

Usage:
    python scripts/fewshot_baseline.py --dry-run
    python scripts/fewshot_baseline.py --output outputs/eval/fewshot.json \\
        --classifier outputs/classifier/best --judge-classifier outputs/classifier/judge/best
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from marcello.grpo.prompting import infer_language

console = Console()

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_TEMPLATE = """You are continuing short texts in the voice of one specific writer.
Below are {count} texts they wrote. Study their rhythm, vocabulary, sentence length,
imagery and the topics they return to. Write the way they write, not the way a
generic assistant would.

{examples}

Rules for every reply:
- Continue the opening the user gives you, in the same language as that opening.
- Write roughly {target_words} words.
- Reply with the continuation only: do not repeat the opening, add a title, quote
  marks, or any comment about the task."""

USER_TEMPLATE = "Continue this opening:\n\n{seed}"


def judge_heldout_positives(train, val, judge_seed: int, val_fraction: float) -> list[str]:
    """Positive texts the judge classifier never trained on.

    Mirrors the re-split in scripts/train_classifier.py exactly; if that code
    changes, this has to change with it.
    """
    from datasets import concatenate_datasets

    merged = concatenate_datasets([train, val])
    split = merged.train_test_split(
        test_size=val_fraction, seed=judge_seed, stratify_by_column="label"
    )
    return [row["text"].strip() for row in split["test"] if row["label"] == 1]


def select_examples(
    candidates: list[str],
    exclude: set[str],
    count: int,
    seed: int,
    min_words: int = 30,
) -> list[str]:
    """Pick ``count`` examples, mixing languages as evenly as the pool allows."""
    excluded = {text.strip() for text in exclude}
    pool = sorted(
        {
            text.strip()
            for text in candidates
            if text.strip() not in excluded and len(text.split()) >= min_words
        }
    )
    if len(pool) < count:
        raise SystemExit(
            f"Only {len(pool)} held-out positives with >= {min_words} words; asked for {count}."
        )

    rng = random.Random(seed)
    by_language: dict[str, list[str]] = {}
    for text in pool:
        by_language.setdefault(infer_language(text), []).append(text)
    for texts in by_language.values():
        rng.shuffle(texts)

    # round-robin over languages so a mostly-Spanish pool still shows English prose
    chosen: list[str] = []
    languages = sorted(by_language)
    while len(chosen) < count:
        for language in languages:
            if by_language[language] and len(chosen) < count:
                chosen.append(by_language[language].pop())
    rng.shuffle(chosen)
    return chosen


def build_system_prompt(examples: list[str], target_words: int) -> str:
    blocks = "\n\n".join(
        f'<text index="{i}">\n{text}\n</text>' for i, text in enumerate(examples, start=1)
    )
    return SYSTEM_TEMPLATE.format(count=len(examples), examples=blocks, target_words=target_words)


def response_text(response) -> str:
    """Concatenated text blocks; empty on a refusal so the slot stays aligned."""
    if response.stop_reason == "refusal":
        return ""
    return "".join(block.text for block in response.content if block.type == "text").strip()


def generate(
    client, model: str, system: str, seeds: list[str], effort: str, max_tokens: int
) -> tuple[list[str], list[dict]]:
    completions, calls = [], []
    for index, seed in enumerate(seeds, start=1):
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": effort},
            # the examples are identical across seeds, so cache them once
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": USER_TEMPLATE.format(seed=seed)}],
        )
        text = response_text(response)
        completions.append(text)
        calls.append(
            {
                "request_id": getattr(response, "_request_id", None),
                "served_by": response.model,
                "stop_reason": response.stop_reason,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cache_read_input_tokens": response.usage.cache_read_input_tokens,
            }
        )
        status = "[red]refused[/]" if response.stop_reason == "refusal" else f"{len(text.split())}w"
        console.print(f"  [{index}/{len(seeds)}] {status}  {seed[:60]}")
    return completions, calls


def build_results(
    prompts: list[str],
    completions: list[str],
    style_scores: list[float] | None = None,
    judge_scores: list[float] | None = None,
    metrics: dict | None = None,
) -> dict:
    """Same shape as compare_models(), with the few-shot run in the grpo slots."""
    per_prompt = []
    for i, prompt in enumerate(prompts):
        entry = {
            "prompt": prompt,
            "grpo_completion": completions[i],
            "grpo_style_score": style_scores[i] if style_scores else None,
        }
        if judge_scores:
            entry["grpo_judge_score"] = judge_scores[i]
        per_prompt.append(entry)
    return {
        "prompts": prompts,
        "base_completions": [],
        "grpo_completions": completions,
        "base_metrics": {},
        "grpo_metrics": metrics or {},
        "per_prompt": per_prompt,
    }


def _score(results: dict, classifier_path: str | None, judge_path: str | None) -> None:
    from marcello.classifier.model import StyleClassifier
    from marcello.eval.metrics import compute_style_metrics

    # refusals leave empty strings; score only what was actually written
    written = [i for i, text in enumerate(results["grpo_completions"]) if text]
    texts = [results["grpo_completions"][i] for i in written]

    classifier = None
    if classifier_path:
        classifier = StyleClassifier.from_pretrained(classifier_path)
        classifier.eval()
        for i, score in zip(written, classifier.predict(texts)):
            results["per_prompt"][i]["grpo_style_score"] = score
    results["grpo_metrics"] = compute_style_metrics(texts, classifier=classifier)

    if judge_path and texts:
        judge = StyleClassifier.from_pretrained(judge_path)
        judge.eval()
        scores = judge.predict(texts)
        for i, score in zip(written, scores):
            results["per_prompt"][i]["grpo_judge_score"] = score
        mean = sum(scores) / len(scores)
        results["grpo_metrics"]["judge_score_mean"] = mean
        results["grpo_metrics"]["judge_score_std"] = (
            sum((s - mean) ** 2 for s in scores) / len(scores)
        ) ** 0.5


def check_classifier_paths(*paths: str | None) -> None:
    """Stop on a bad checkpoint path before any paid request, not after all of them."""
    for path in paths:
        if path and not (Path(path) / "config.json").exists():
            raise SystemExit(f"No classifier checkpoint at {path} (config.json is missing).")


def _git_hash() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Few-shot prompting baseline")
    parser.add_argument("--prompts", default="data/eval_prompts.txt")
    parser.add_argument("--train-path", default="data/processed/train")
    parser.add_argument("--val-path", default="data/processed/val")
    parser.add_argument("--judge-seed", type=int, default=1337, help="Must match `make judge`")
    parser.add_argument("--judge-val-fraction", type=float, default=0.15)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="Seed for picking the examples")
    parser.add_argument("--target-words", type=int, default=80)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--classifier", default=None, help="Reward classifier to score with")
    parser.add_argument("--judge-classifier", default=None)
    parser.add_argument("--output", default="outputs/eval/fewshot.json")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the prompt and examples, call nothing"
    )
    args = parser.parse_args()

    from datasets import load_from_disk

    with open(args.prompts, encoding="utf-8") as f:
        seeds = [line.strip() for line in f if line.strip()]

    train = load_from_disk(args.train_path)
    val = load_from_disk(args.val_path)
    candidates = judge_heldout_positives(train, val, args.judge_seed, args.judge_val_fraction)
    human_eval_pool = {row["text"] for row in val if row["label"] == 1}
    examples = select_examples(candidates, human_eval_pool, args.shots, args.seed)
    system = build_system_prompt(examples, args.target_words)

    console.print(
        f"\n[bold]Few-shot baseline[/]  {len(seeds)} seeds, {len(examples)} examples "
        f"from {len(candidates)} judge-held-out positives"
    )

    if args.dry_run:
        console.print(system, markup=False)
        console.print("\n" + USER_TEMPLATE.format(seed=seeds[0]), markup=False)
        return

    check_classifier_paths(args.classifier, args.judge_classifier)

    import anthropic

    client = anthropic.Anthropic()
    completions, calls = generate(client, args.model, system, seeds, args.effort, args.max_tokens)
    results = build_results(seeds, completions)
    if args.classifier or args.judge_classifier:
        _score(results, args.classifier, args.judge_classifier)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    output_path.write_text(
        json.dumps(
            {
                "run_id": now.strftime("%Y%m%d-%H%M%S"),
                "timestamp": now.isoformat(),
                "git_hash": _git_hash(),
                "system": "fewshot",
                "model": args.model,
                "effort": args.effort,
                "classifier": args.classifier,
                "judge_classifier": args.judge_classifier,
                "judge_seed": args.judge_seed,
                "example_seed": args.seed,
                "examples": examples,
                "prompt_count": len(seeds),
                "refusals": sum(1 for c in calls if c["stop_reason"] == "refusal"),
                "calls": calls,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    console.print(f"[green]Saved few-shot baseline to {output_path}[/]")


if __name__ == "__main__":
    main()
