"""Tests for the few-shot prompting baseline (no API calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import ClassLabel, Dataset, Features, Value

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_human_eval  # noqa: E402
import compare_runs  # noqa: E402
import fewshot_baseline  # noqa: E402

ES = "Hay algo en el silencio de la noche que me recuerda quién soy y por qué sigo aquí " * 3
EN = "There is something about building tools that makes me think about the people " * 3


def _dataset(n: int, offset: int = 0) -> Dataset:
    texts = [f"texto {offset + i} " + (ES if i % 2 else EN) for i in range(n)]
    features = Features(
        {"text": Value("string"), "label": ClassLabel(names=["generic", "marcelo"])}
    )
    return Dataset.from_dict({"text": texts, "label": [i % 2 for i in range(n)]}, features=features)


def test_heldout_positives_match_the_judge_resplit():
    train, val = _dataset(80), _dataset(20, offset=80)
    held_out = fewshot_baseline.judge_heldout_positives(train, val, 1337, 0.15)

    from datasets import concatenate_datasets

    expected = concatenate_datasets([train, val]).train_test_split(
        test_size=0.15, seed=1337, stratify_by_column="label"
    )
    judge_train = {row["text"].strip() for row in expected["train"]}
    assert held_out
    assert not set(held_out) & judge_train


def test_select_examples_excludes_short_and_excluded_texts():
    short = "demasiado corto"
    candidates = [f"{i} {ES}" for i in range(4)] + [f"{i} {EN}" for i in range(4)] + [short]
    excluded = {candidates[0]}
    chosen = fewshot_baseline.select_examples(candidates, excluded, count=4, seed=0)
    assert len(chosen) == 4
    assert short not in chosen
    assert candidates[0].strip() not in chosen


def test_select_examples_mixes_languages_and_is_deterministic():
    candidates = [f"{i} {ES}" for i in range(10)] + [f"{i} {EN}" for i in range(2)]
    first = fewshot_baseline.select_examples(candidates, set(), count=4, seed=3)
    again = fewshot_baseline.select_examples(candidates, set(), count=4, seed=3)
    assert first == again
    assert sum(1 for text in first if "building" in text) == 2


def test_select_examples_fails_loudly_when_pool_is_too_small():
    with pytest.raises(SystemExit, match="held-out positives"):
        fewshot_baseline.select_examples([ES], set(), count=5, seed=0)


def test_system_prompt_contains_every_example():
    system = fewshot_baseline.build_system_prompt(["uno", "dos"], target_words=80)
    assert '<text index="1">\nuno\n</text>' in system
    assert '<text index="2">\ndos\n</text>' in system
    assert "80 words" in system


def _response(text: str, stop_reason: str = "end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0),
    )


def test_refusal_leaves_an_empty_slot():
    assert fewshot_baseline.response_text(_response("  hola ")) == "hola"
    assert fewshot_baseline.response_text(_response("parcial", "refusal")) == ""


def test_generate_sends_one_request_per_seed_with_cached_examples():
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return _response(f"continuación {len(sent)}")

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    completions, calls = fewshot_baseline.generate(
        client, "claude-opus-5-5", "SYSTEM", ["a", "b"], effort="medium", max_tokens=100
    )
    assert completions == ["continuación 1", "continuación 2"]
    assert len(calls) == 2
    assert all(req["system"][0]["cache_control"] == {"type": "ephemeral"} for req in sent)
    assert sent[0]["system"] == sent[1]["system"]
    assert sent[1]["messages"][0]["content"].endswith("b")


def test_output_slots_into_compare_runs_and_human_eval(tmp_path):
    results = fewshot_baseline.build_results(
        ["semilla uno", "semilla dos"],
        ["texto uno", "texto dos"],
        style_scores=[0.4, 0.6],
        metrics={"style_score_mean": 0.5},
    )
    path = tmp_path / "fewshot.json"
    path.write_text(json.dumps({"run_id": "fs", "results": results}), encoding="utf-8")

    run = compare_runs.load_run(str(path))
    rows = compare_runs.compare_per_prompt(run, run)
    assert {row["prompt"]: row["score_a"] for row in rows} == {
        "semilla uno": 0.4,
        "semilla dos": 0.6,
    }
    assert compare_runs.compare_aggregate_metrics(run, run, "a", "b")[0]["grpo_a"] == 0.5

    generated = build_human_eval.load_generations(str(path), "grpo_completions")
    assert generated == ["texto uno", "texto dos"]


def test_bad_checkpoint_path_stops_before_any_request(tmp_path):
    (tmp_path / "best").mkdir()
    (tmp_path / "best" / "config.json").write_text("{}", encoding="utf-8")
    fewshot_baseline.check_classifier_paths(str(tmp_path / "best"), None)
    with pytest.raises(SystemExit, match="No classifier checkpoint"):
        fewshot_baseline.check_classifier_paths(str(tmp_path))
